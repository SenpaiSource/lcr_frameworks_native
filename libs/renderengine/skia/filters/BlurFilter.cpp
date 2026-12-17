/*
 * Copyright 2021 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS
#include "BlurFilter.h"
#include <algorithm>
#include <cmath>
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkM44.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <log/log.h>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

const SkString kEffectSource_BlurFilter_MixEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;

    half4 main(float2 xy) {
        return half4(mix(originalInput.eval(xy), blurredInput.eval(xy), mixFactor)).rgb1;
    }
)");

const SkString kEffectSource_BlurFilter_LiquidGlassEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;
    uniform float4 rect;
    uniform float4 cornerRadii;
    uniform float bevelWidth;
    uniform float refraction;
    uniform float chromatic;
    uniform float edgePow;
    uniform float vibrancy;

    half3 backdrop(float2 uv) {
        if (mixFactor <= 0.001) return originalInput.eval(uv).rgb;
        if (mixFactor >= 0.999) return blurredInput.eval(uv).rgb;
        return mix(originalInput.eval(uv).rgb, blurredInput.eval(uv).rgb, half(mixFactor));
    }

    half3 disperse(float2 at, float2 split) {
        half3 p0 = backdrop(at + split);
        half3 p1 = backdrop(at + split * 0.6667);
        half3 p2 = backdrop(at + split * 0.3333);
        half3 p3 = backdrop(at);
        half3 p4 = backdrop(at - split * 0.3333);
        half3 p5 = backdrop(at - split * 0.6667);
        half3 p6 = backdrop(at - split);
        return half3((p0.r + p1.r + p2.r) / 3.5 + p6.r / 7.0,
                     p1.g / 7.0 + (p2.g + p3.g + p4.g) / 3.5,
                     (p4.b + p5.b + p6.b) / 3.0);
    }

    half4 main(float2 xy) {
        float2 hs = (rect.zw - rect.xy) * 0.5;
        float2 c = xy - rect.xy - hs;
        float minHalf = max(min(hs.x, hs.y), 0.0);
        float r = c.y < 0.0 ? (c.x < 0.0 ? cornerRadii.x : cornerRadii.y)
                            : (c.x < 0.0 ? cornerRadii.w : cornerRadii.z);
        r = clamp(r, 0.0, minHalf);
        float2 k = abs(c) - hs + r;
        float sd = length(max(k, 0.0)) + min(max(k.x, k.y), 0.0) - r;
        float h = min(bevelWidth, minHalf * 0.5);
        half3 color;
        if (h < 1.0 || -sd >= h) {
            color = backdrop(xy);
        } else {
            float x = clamp(1.0 + min(sd, 0.0) / h, 0.0, 1.0);
            float bend = 1.0 - pow(max(1.0 - pow(x, edgePow), 0.0), 1.0 / edgePow);
            float2 q = abs(c) - hs + min(r * 1.5, minHalf);
            float2 n = (q.x >= 0.0 || q.y >= 0.0)
                ? normalize(max(q, 0.0) + 0.0001)
                : (q.x >= q.y ? float2(1.0, 0.0) : float2(0.0, 1.0));
            n *= float2(c.x < 0.0 ? -1.0 : 1.0, c.y < 0.0 ? -1.0 : 1.0);
            float2 dir = normalize(n + c / max(length(c), 0.001));
            float disp = min(bend * refraction * h / bevelWidth, minHalf + min(sd, 0.0));
            float2 at = xy - dir * disp;
            float spread = bend * chromatic * 0.3 * h;
            if (spread > 0.5) {
                color = disperse(at, dir * spread);
            } else {
                color = backdrop(at);
            }
        }
        half luma = dot(color, half3(0.2126, 0.7152, 0.0722));
        color = clamp(mix(half3(luma), color, half(vibrancy)), half3(0.0), half3(1.0));
        return half4(color, 1.0);
    }
)");

static SkMatrix getShaderTransform(const SkCanvas* canvas, const SkRect& blurRect,
                                   const float scale, const float zoomScale) {
    // 1. Apply the blur shader matrix, which scales up the blurred surface to its real size
    auto matrix = SkMatrix::Scale(scale, scale);
    // 2. Since the blurred surface has the size of the layer, we align it with the
    // top left corner of the layer position.
    matrix.postConcat(SkMatrix::Translate(blurRect.fLeft, blurRect.fTop));
    // 3. Apply the "zoom" effect as an extra scale + translate around the center of the blur.
    if (zoomScale != 1.0f) {
        matrix.postScale(zoomScale, zoomScale);
        matrix.postTranslate(
                blurRect.width() * (1 - zoomScale) / 2.0f,
                blurRect.height() * (1 - zoomScale) / 2.0f);
    }
    // 4. Finally, apply the inverse canvas matrix. The snapshot made in the BlurFilter is in the
    // original surface orientation. The inverse matrix has to be applied to align the blur
    // surface with the current orientation/position of the canvas.
    SkMatrix drawInverse;
    if (canvas != nullptr && canvas->getTotalMatrix().invert(&drawInverse)) {
        matrix.postConcat(drawInverse);
    }
    return matrix;
}

BlurFilter::BlurFilter(RuntimeEffectManager& effectManager, const float maxCrossFadeRadius)
      : mMaxCrossFadeRadius(maxCrossFadeRadius),
        mMixEffect(effectManager.mKnownEffects[kBlurFilter_MixEffect]),
        mLiquidGlassEffect(effectManager.mKnownEffects[kBlurFilter_LiquidGlassEffect]) {}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

sk_sp<SkShader> BlurFilter::makeBlurShader(const sk_sp<SkImage>& blurredImage,
                                           const SkMatrix& blurMatrix,
                                           const SkRect& /*blurRect*/) const {
    return blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                    SkSamplingOptions(SkFilterMode::kLinear, SkMipmapMode::kNone),
                                    &blurMatrix);
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha,
                                const SkRect& blurRect, sk_sp<SkImage> blurredImage,
                                sk_sp<SkImage> input,
                                const float refraction, const float bevelWidth,
                                const float chromatic, const float edgePower) {
    SFTRACE_CALL();

    if (!(blurAlpha > 0.0f)) {
        return;
    }

    SkPaint paint;
    paint.setAlphaf(blurAlpha);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    const bool useLiquidGlass = std::isfinite(refraction) && refraction > 0.0f &&
            std::isfinite(bevelWidth) && bevelWidth > 0.0f && mLiquidGlassEffect;

    if (useLiquidGlass) {
        LOG_THREAD_STATE_AND_CRASH_IF(!input);

        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
        }
        if (zoomScale != 1.0f) {
            inputMatrix.preTranslate(
                    blurRect.width() * (1 - zoomScale) / 2.0f,
                    blurRect.height() * (1 - zoomScale) / 2.0f);
            inputMatrix.preScale(zoomScale, zoomScale);
        }

        const auto originalShader =
                input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                  inputMatrix);
        sk_sp<SkShader> blurShader = originalShader;
        float mixFactor = 0.0f;
        if (blurRadius > 0 && blurredImage != nullptr) {
            auto blurMatrix = getShaderTransform(canvas, blurRect, kInverseInputScale, zoomScale);
            blurShader = makeBlurShader(blurredImage, blurMatrix, blurRect);
            mixFactor = (blurRadius < mMaxCrossFadeRadius)
                    ? (blurRadius / mMaxCrossFadeRadius)
                    : 1.0f;
        }

        const SkRect& r = effectRegion.rect();
        const float tl = (effectRegion.radii(SkRRect::kUpperLeft_Corner).fX +
                          effectRegion.radii(SkRRect::kUpperLeft_Corner).fY) *
                0.5f;
        const float tr = (effectRegion.radii(SkRRect::kUpperRight_Corner).fX +
                          effectRegion.radii(SkRRect::kUpperRight_Corner).fY) *
                0.5f;
        const float br = (effectRegion.radii(SkRRect::kLowerRight_Corner).fX +
                          effectRegion.radii(SkRRect::kLowerRight_Corner).fY) *
                0.5f;
        const float bl = (effectRegion.radii(SkRRect::kLowerLeft_Corner).fX +
                          effectRegion.radii(SkRRect::kLowerLeft_Corner).fY) *
                0.5f;

        const float animAlpha = std::clamp(blurAlpha, 0.0f, 1.0f);
        SkRuntimeShaderBuilder liquidBuilder(mLiquidGlassEffect);
        liquidBuilder.child("blurredInput") = blurShader;
        liquidBuilder.child("originalInput") = originalShader;
        liquidBuilder.uniform("mixFactor") = mixFactor;
        liquidBuilder.uniform("rect") = SkV4{r.fLeft, r.fTop, r.fRight, r.fBottom};
        liquidBuilder.uniform("cornerRadii") = SkV4{tl, tr, br, bl};
        liquidBuilder.uniform("bevelWidth") = bevelWidth;
        liquidBuilder.uniform("refraction") = refraction * animAlpha;
        liquidBuilder.uniform("chromatic") = chromatic * animAlpha;
        liquidBuilder.uniform("edgePow") =
                std::clamp(edgePower > 0.0f ? edgePower : 2.0f, 1.0f, 8.0f);
        liquidBuilder.uniform("vibrancy") = 1.0f + 0.5f * animAlpha;

        paint.setShader(liquidBuilder.makeShader());
    } else {
        if (!blurredImage) {
            return;
        }
        auto blurMatrix = getShaderTransform(canvas, blurRect, kInverseInputScale, zoomScale);
        const auto blurShader = makeBlurShader(blurredImage, blurMatrix, blurRect);

        if (blurRadius < mMaxCrossFadeRadius) {
            LOG_THREAD_STATE_AND_CRASH_IF(!input);

            // For sampling Skia's API expects the inverse of what logically seems appropriate. In this
            // case you might expect the matrix to simply be the canvas matrix.
            SkMatrix inputMatrix;
            if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
                ALOGE("matrix was unable to be inverted");
            }
            if (zoomScale != 1.0f) {
                inputMatrix.preTranslate(
                        blurRect.width() * (1 - zoomScale) / 2.0f,
                        blurRect.height() * (1 - zoomScale) / 2.0f);
                inputMatrix.preScale(zoomScale, zoomScale);
            }

            SkRuntimeShaderBuilder blurBuilder(mMixEffect);
            blurBuilder.child("blurredInput") = blurShader;
            blurBuilder.child("originalInput") =
                    input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                      inputMatrix);

            blurBuilder.uniform("mixFactor") = blurRadius / mMaxCrossFadeRadius;

            paint.setShader(blurBuilder.makeShader());
        } else {
            paint.setShader(blurShader);
        }
    }

    if (effectRegion.isRect()) {
        if (blurAlpha == 1.0f) {
            paint.setBlendMode(SkBlendMode::kSrc);
        }
        canvas->drawRect(effectRegion.rect(), paint);
    } else {
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
    }
}

} // namespace skia
} // namespace renderengine
} // namespace android
