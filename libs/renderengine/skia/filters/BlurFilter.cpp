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

    float boxSdf(float2 p, float2 b, float r) {
        float2 d = abs(p) - b + r;
        return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - r;
    }

    float rawSdf(float2 p, float2 b) {
        float r = (p.y < 0.0)
            ? ((p.x < 0.0) ? cornerRadii.x : cornerRadii.y)
            : ((p.x < 0.0) ? cornerRadii.w : cornerRadii.z);
        r = clamp(r, 0.0, min(b.x, b.y));
        return boxSdf(p, b, r);
    }

    half3 sampleBackdrop(float2 uv, float localMix) {
        if (localMix <= 0.001) {
            return originalInput.eval(uv).rgb;
        }
        if (localMix >= 0.999) {
            return blurredInput.eval(uv).rgb;
        }
        return mix(originalInput.eval(uv).rgb, blurredInput.eval(uv).rgb, half(localMix));
    }

    half4 main(float2 xy) {
        float2 size = rect.zw - rect.xy;
        if (size.x <= 0.0 || size.y <= 0.0) {
            return half4(sampleBackdrop(xy, mixFactor), half(1.0));
        }
        float2 halfSize = size * 0.5;
        float minHalf = min(halfSize.x, halfSize.y);
        if (minHalf <= 1.0 || refraction <= 0.001) {
            return half4(sampleBackdrop(xy, mixFactor), half(1.0));
        }
        float2 pos = (xy - rect.xy) - halfSize;
        float edge = min(max(bevelWidth, 1.0), minHalf);
        float d = rawSdf(pos, halfSize);
        float distIn = max(-d, 0.0);

        if (distIn >= edge) {
            return half4(sampleBackdrop(xy, mixFactor), half(1.0));
        }

        float eps = 1.5;
        float gx = rawSdf(pos + float2(eps, 0.0), halfSize)
                 - rawSdf(pos - float2(eps, 0.0), halfSize);
        float gy = rawSdf(pos + float2(0.0, eps), halfSize)
                 - rawSdf(pos - float2(0.0, eps), halfSize);
        float2 grad = float2(gx, gy);
        float gradLen = length(grad);
        float2 normal = gradLen > 0.0001 ? grad / gradLen : float2(0.0, 0.0);

        float u = clamp(1.0 - distIn / edge, 0.0, 1.0);
        float smoothU = u * u * (3.0 - 2.0 * u);
        float curve = pow(max(u, 0.0001), max(edgePow, 0.5)) * smoothU;

        float edgeScale = edge / max(bevelWidth, 1.0);
        float disp = refraction * edgeScale * curve;
        float2 offset = -normal * disp;
        float localMix = mixFactor * (1.0 - curve * 0.42);

        half3 color;
        if (chromatic > 0.001) {
            float chromaShift = clamp(chromatic, 0.0, 1.0) * 0.42;
            float2 uvR = xy + offset * (1.0 - chromaShift);
            float2 uvG = xy + offset;
            float2 uvB = xy + offset * (1.0 + chromaShift);
            color.r = sampleBackdrop(uvR, localMix).r;
            color.g = sampleBackdrop(uvG, localMix).g;
            color.b = sampleBackdrop(uvB, localMix).b;
        } else {
            color = sampleBackdrop(xy + offset, localMix);
        }

        float fresnel = pow(max(u, 0.0001), 3.0) * smoothU;
        color = clamp(color * half(1.0 + fresnel * 0.08), half3(0.0), half3(1.0));
        return half4(color, half(1.0));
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
        liquidBuilder.uniform("edgePow") = edgePower > 0.0f ? edgePower : 2.2f;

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
