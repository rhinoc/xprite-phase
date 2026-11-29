/**
 * GLSL ES 3.00 shaders for WebGL2 GPU evaluation of baked `@xprite/phase` scenes.
 * Every spatial hash, Oklab transform, erosion rule, water front, and point-light band
 * matches the CPU reference evaluator (`evaluateSceneFrame`) pixel-for-pixel.
 */

export const FULLSCREEN_VERT_SRC = `#version 300 es
precision highp float;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

const GLSL_SHARED_MATH = `
float hashU(int x, int y, int salt) {
  uint n = (uint(x) * 73856093u) ^ (uint(y) * 19349663u) ^ (uint(salt) * 83492791u);
  n = (n ^ (n >> 16u)) * 0x45d9f3bu;
  n = (n ^ (n >> 16u)) * 0x45d9f3bu;
  n = n ^ (n >> 16u);
  return (float(n) + 0.5) / 4294967296.0;
}

float smoothValueNoise2D(float x, float y, int salt) {
  float xi = floor(x);
  float yi = floor(y);
  int ix = int(xi);
  int iy = int(yi);
  float xf = x - xi;
  float yf = y - yi;
  float u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0);
  float v = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0);
  float n00 = hashU(ix, iy, salt);
  float n10 = hashU(ix + 1, iy, salt);
  float n01 = hashU(ix, iy + 1, salt);
  float n11 = hashU(ix + 1, iy + 1, salt);
  float nx0 = mix(n00, n10, u);
  float nx1 = mix(n01, n11, u);
  return mix(nx0, nx1, v);
}

float srgbToLinear(float c) {
  return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

float linearToSrgb(float c) {
  float cl = clamp(c, 0.0, 1.0);
  float enc = cl <= 0.0031308 ? 12.92 * cl : 1.055 * pow(cl, 1.0 / 2.4) - 0.055;
  return floor(clamp(enc * 255.0 + 0.5, 0.0, 255.0)) / 255.0;
}

vec3 rgbToOklab(vec3 rgb) {
  float lr = srgbToLinear(rgb.r);
  float lg = srgbToLinear(rgb.g);
  float lb = srgbToLinear(rgb.b);
  float l = pow(max(0.0, 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb), 1.0 / 3.0);
  float m = pow(max(0.0, 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb), 1.0 / 3.0);
  float s = pow(max(0.0, 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb), 1.0 / 3.0);
  return vec3(
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s
  );
}

vec3 oklabToRgb(vec3 lab) {
  float l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  float m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  float s_ = lab.x - 0.0894841775 * lab.y - 1.291485548 * lab.z;
  float l = l_ * l_ * l_;
  float m = m_ * m_ * m_;
  float s = s_ * s_ * s_;
  float lr = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  float lg = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  float lb = -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s;
  return vec3(linearToSrgb(lr), linearToSrgb(lg), linearToSrgb(lb));
}

vec3 shiftColorOklab(vec3 rgb, vec4 shift, float amount) {
  if (amount <= 0.001) return rgb;
  vec3 lab = rgbToOklab(rgb);
  float L = clamp(lab.x + shift.x * amount, 0.0, 1.0);
  float c0 = length(lab.yz);
  float cScaled = c0 * (1.0 - amount + amount * shift.y);
  vec2 curAB = c0 > 1e-5 ? (lab.yz / c0) * cScaled : vec2(0.0);
  float targetChroma = (0.048 + 0.032 * shift.w) * amount * shift.w;
  vec2 targetAB = vec2(cos(shift.z), sin(shift.z)) * targetChroma;
  float blendFactor = min(0.82, amount * shift.w * (0.45 + 0.35 * shift.w));
  return oklabToRgb(vec3(L, curAB * (1.0 - blendFactor) + targetAB));
}

vec3 quantByte(vec3 c) {
  return floor(clamp(c * 255.0 + 0.5, 0.0, 255.0)) / 255.0;
}
`;

export const LAYER_PHASE_FRAG_SRC = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uPrevColor;
uniform sampler2D uPrevNormal;
uniform sampler2D uSourceTex;
uniform sampler2D uNormalTex;
uniform sampler2D uPhaseTex;
uniform sampler2D uMetaTex;
uniform sampler2D uCouplingTex;

uniform ivec2 uSize;
uniform int uStage;
uniform float uAccumProgress;
uniform float uFrontProgress;
uniform float uQuantCool;
uniform float uTime;
uniform int uHasAnyPhase;
uniform int uPreservePalette;
uniform int uLayeredCoupling;

// Layer metadata
uniform int uLayerRole; // 0=Backdrop,1=Ground,2=Water,3=Path,4=WaterProp,5=Prop,6=Canopy
uniform vec3 uDominantOutlineColor;

// Preset uniforms
uniform int uGroundMode; // 0=Cryo,1=Foliar,2=Wet,3=Moss,4=Sand,5=Tephra,6=Petrify,7=Pyro
uniform int uPropMode;   // 0=Top,1=Foliar,2=Wet,3=Moss,4=Sand,5=Petrify,6=Pyro
uniform int uWaterMode;  // 0=Stefan,1=Litter,2=Rain,3=Mat,4=Drought,5=Magma,6=Sync
uniform int uEnableTaperedDrips;
uniform int uErodeOnFinalStage;
uniform int uErodeElevatedPaths;
uniform int uPreserveWaterBaseHue;
uniform vec4 uBaseOklabShift;
uniform vec3 uOverlayRamp[5];
uniform vec3 uWaterRamp[5];
uniform vec3 uRimColor;
uniform vec3 uOverhangColor;
uniform float uMaxShoreDistance;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outNormal;

${GLSL_SHARED_MATH}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int x = p.x;
  int y = p.y;
  int idx = y * uSize.x + x;

  vec4 prevCol = texelFetch(uPrevColor, p, 0);
  vec4 prevNrm = texelFetch(uPrevNormal, p, 0);

  vec4 meta = texelFetch(uMetaTex, p, 0);
  bool isFg = meta.r > 0.5;
  float silDist = floor(meta.g * 255.0 + 0.5) * 0.25;
  bool isElevatedPath = meta.b > 0.5;
  bool inPhaseMask = meta.a > 0.5;

  vec4 pm = texelFetch(uPhaseTex, p, 0);
  int rankByte = int(floor(pm.r * 255.0 + 0.5));
  int toneIdx = clamp(int(floor(pm.g * 255.0 + 0.5)), 0, 4);
  int flags = int(floor(pm.b * 255.0 + 0.5));
  int st = flags & 7;
  int extKind = (flags >> 4) & 7;
  int crackByte = int(floor(pm.a * 255.0 + 0.5));

  // Exterior morphology pixel (outside foreground)
  if (!isFg) {
    if (extKind != 0) {
      bool activeByRank =
        rankByte > 0
          ? (uAccumProgress >= float(rankByte) / 254.0 && uAccumProgress > 0.001)
          : (st <= uStage);
      if (activeByRank) {
        vec3 col;
        if (extKind == 1) {
          col = uDominantOutlineColor;
        } else if (extKind == 3) {
          col = (uEnableTaperedDrips != 0 && toneIdx == 4)
            ? quantByte(mix(uOverhangColor, uRimColor, 0.28))
            : uOverhangColor;
        } else {
          col = uOverlayRamp[toneIdx];
        }
        vec3 extN = extKind == 3 ? vec3(0.0, -0.3, 0.75) : vec3(0.0, 0.65, 0.75);
        outColor = vec4(col, 1.0);
        outNormal = vec4(extN * 0.5 + 0.5, 1.0);
        return;
      }
    }
    outColor = prevCol;
    outNormal = prevNrm;
    return;
  }

  bool isGround = uLayerRole == 1;
  bool isWater = uLayerRole == 2;
  bool isPath = uLayerRole == 3;
  bool isBackdrop = uLayerRole == 0;
  bool isProp = uLayerRole == 5;
  bool isGroundOrPath = isGround || isPath;
  bool isSyncWave = uWaterMode == 6;

  float rankNorm = float(rankByte) / 254.0;

  // 1. Peripheral ash-crumble erosion on dissolvable layers
  bool isDissolvable =
    (!isGroundOrPath && !isWater && !isBackdrop) ||
    (uErodeElevatedPaths != 0 && isPath && isElevatedPath);
  if (
    inPhaseMask &&
    uErodeOnFinalStage != 0 &&
    isDissolvable &&
    st > 0 &&
    rankByte < 255 &&
    uAccumProgress > 0.05
  ) {
    float deltaE = uAccumProgress - rankNorm;
    float maxErodeDist = 1.5 + max(0.0, deltaE - 0.05) * 44.0;
    if (deltaE > 0.055 && silDist <= maxErodeDist) {
      int rowCell = y >> 1;
      int brickX = (x + (rowCell & 1) * 2) >> 1;
      float diamondParity = float((x + y) & 1) * 0.012;
      float cellH = hashU(brickX, rowCell, 709);
      float erodeThresh = 0.055 + silDist * 0.015 + cellH * 0.055 + diamondParity;
      if (deltaE >= erodeThresh) {
        if (deltaE < erodeThresh + 0.030 && cellH < 0.34 && ((x + y) & 1) == 0) {
          vec3 sparkCol = deltaE < erodeThresh + 0.014 ? uRimColor : uOverlayRamp[4];
          outColor = vec4(sparkCol, 1.0);
          outNormal = prevNrm;
        } else {
          outColor = prevCol;
          outNormal = prevNrm;
        }
        return;
      }
    }
  }

  // 2. Oklab base grading + Ground contact AO
  vec4 src = texelFetch(uSourceTex, p, 0);
  vec4 cpl = texelFetch(uCouplingTex, p, 0);
  float shelter = cpl.r;
  float contactAo = cpl.g;
  bool shoreGe2 = cpl.a > 0.5;

  bool skipBaseHue = isWater && (uPreserveWaterBaseHue != 0);
  vec3 graded = src.rgb;
  if (uHasAnyPhase != 0 && uPreservePalette != 0 && !skipBaseHue && inPhaseMask) {
    float coolAmt = (uPropMode == 1 && isProp) ? uQuantCool * 0.16 : uQuantCool;
    graded = shiftColorOklab(src.rgb, uBaseOklabShift, coolAmt);
  }
  if (uLayeredCoupling != 0 && isGround && uHasAnyPhase != 0 && uQuantCool > 0.0 && inPhaseMask && contactAo > 0.0) {
    float aoMul = 1.0 - contactAo * 0.55 * uQuantCool;
    graded = quantByte(graded * aoMul);
  }

  vec3 finalRgb = graded;
  int overlayNormalKind = 0;

  // 3. Water vs Surface overlay evaluation
  if (inPhaseMask && isWater && !isSyncWave) {
    float maxD = max(1.0, uMaxShoreDistance);
    float frontScale =
      uWaterMode == 4 ? min(18.0, maxD * 0.42) :
      uWaterMode == 3 ? min(11.0, maxD * 0.36) :
      uWaterMode == 5 ? maxD * 1.48 + 4.0 :
      maxD + 2.5;
    float waterFrontProgress =
      uWaterMode == 0
        ? pow(max(0.0, (uFrontProgress - 0.22) / 0.78), 1.45)
        : uFrontProgress;
    float front = waterFrontProgress * frontScale;
    float d = (float(rankByte) / 240.0) * maxD;

    if (uWaterMode == 2) {
      // RainRipples
      if (uFrontProgress > 0.001) {
        float wetTint = min(1.0, uFrontProgress * 2.5) * 0.70;
        vec3 col = quantByte(mix(graded, uWaterRamp[1], wetTint));
        if (uFrontProgress > 0.05 && shoreGe2) {
          int cellSize = 18;
          int gx = x / cellSize;
          int gy = y / cellSize;
          float seed = hashU(gx, gy, 503);
          if (seed <= 0.32 + 0.45 * uFrontProgress) {
            int rx = gx * cellSize + 5 + int(floor(hashU(gx, gy, 509) * float(cellSize - 10)));
            int ry = gy * cellSize + 4 + int(floor(hashU(gx, gy, 521) * float(cellSize - 8)));
            int dx = x - rx;
            int dy = y - ry;
            int adx = abs(dx);
            int ady = abs(dy);
            float phase = fract(uTime * 1.15 + seed * 3.7);
            if (phase < 0.20) {
              if ((dx == 0 && dy == 0) || (adx == 1 && dy == -1)) {
                col = uWaterRamp[4];
              }
            } else if (phase < 0.52) {
              if ((adx <= 1 && ady == 1) || (adx == 2 && dy == 0)) {
                col = uWaterRamp[3];
              }
            } else if (phase < 0.80) {
              if ((adx == 3 && dy == 0) || (adx <= 1 && ady == 1)) {
                col = quantByte(mix(col, uWaterRamp[3], 0.55));
              }
            }
          }
        }
        finalRgb = col;
      }
    } else if (st > 0 && waterFrontProgress > 0.001 && d < front) {
      vec3 col = uWaterRamp[toneIdx];
      vec3 upCol = uWaterRamp[min(4, toneIdx + 1)];
      bool hasRim = uWaterMode != 1;
      float rimWidth = (uWaterMode == 4 || uWaterMode == 3) ? 0.95 : 1.15;
      bool isFrontRim = hasRim && abs(d - front) < rimWidth && d > 0.9 && waterFrontProgress < 0.97;

      if (isFrontRim) {
        col = uRimColor;
      } else if (uWaterMode == 5) {
        // MagmaCrust
        bool isCrack = crackByte > 0 && (uFrontProgress - 0.18) / 0.82 >= float(crackByte) / 250.0;
        if (isCrack) {
          col = crackByte < 92 ? uWaterRamp[4] : uWaterRamp[1];
        } else {
          float reliefAlpha = toneIdx == 3 ? 0.18 : 0.24;
          col = quantByte(mix(col, graded, reliefAlpha));
        }
      } else if (uWaterMode == 4) {
        // DroughtRecession
        if (crackByte > 0 && (uFrontProgress - 0.35) / 0.65 >= float(crackByte) / 250.0) {
          col = uWaterRamp[0];
        } else {
          col = quantByte(mix(col, graded, 0.18));
        }
      } else if (hasRim) {
        if (uWaterMode == 0) {
          // StefanFreeze
          bool isCrack =
            crackByte > 0 &&
            waterFrontProgress >= 0.36 &&
            (waterFrontProgress - 0.36) / 0.64 >= float(crackByte) / 250.0;
          if (isCrack && toneIdx <= 2) {
            col = quantByte(mix(col, uWaterRamp[0], 0.58));
          }
          float reliefAlpha = toneIdx >= 4 ? 0.06 : toneIdx == 3 ? 0.12 : 0.20;
          col = quantByte(mix(col, graded, reliefAlpha));
        } else {
          if (st > 0 && st <= max(0, uStage - 1)) {
            col = upCol;
          }
          col = quantByte(mix(col, graded, 0.20));
        }
      }

      float frontMargin = front - d;
      if (hasRim && frontMargin < 2.2 && waterFrontProgress < 0.96) {
        float blendT = clamp((frontMargin + 0.4) / 2.6, 0.25, 1.0);
        col = quantByte(mix(graded, col, blendT));
      }
      finalRgb = col;
      if (uWaterMode == 0 || uWaterMode == 5) {
        overlayNormalKind = 2;
      }
    } else if (uWaterMode == 4 && uFrontProgress > 0.01) {
      float shoreProx = max(0.0, 1.0 - max(0.0, d - front) / max(8.0, maxD * 0.45));
      float siltStreak = 0.5 + 0.5 * sin(float(x) * 0.16 + float(y) * 0.10 + uTime * 0.35);
      float turbidity = min(0.86, uFrontProgress * (0.64 + 0.24 * shoreProx + 0.08 * siltStreak));
      float curLum = dot(graded, vec3(0.299, 0.587, 0.114));
      float shade = 0.66 + 0.54 * curLum;
      vec3 target = vec3(
        min(1.0, ((uWaterRamp[0].r * 0.38 + uWaterRamp[1].r * 0.62) + 6.0 / 255.0) * shade),
        min(1.0, ((uWaterRamp[0].g * 0.38 + uWaterRamp[1].g * 0.62) + 8.0 / 255.0) * shade),
        min(1.0, (uWaterRamp[0].b * 0.55 + uWaterRamp[1].b * 0.45) * shade)
      );
      finalRgb = quantByte(mix(graded, quantByte(target), turbidity));
    } else if (uWaterMode == 3 && uFrontProgress > 0.01) {
      float shoreProx = max(0.0, 1.0 - max(0.0, d - front) / max(10.0, maxD * 0.50));
      float algaeDrift = 0.5 + 0.5 * sin(float(x) * 0.11 - float(y) * 0.08 + cos(float(x) * 0.05 + float(y) * 0.09) * 1.4 + uTime * 0.18);
      float murk = min(0.84, uFrontProgress * (0.58 + 0.24 * shoreProx + 0.08 * algaeDrift));
      float curLum = dot(graded, vec3(0.299, 0.587, 0.114));
      float shade = 0.72 + 0.56 * curLum;
      float nearMix = 0.35 * shoreProx + 0.25 * algaeDrift;
      vec3 target = vec3(
        min(1.0, (uWaterRamp[0].r * 0.45 + uWaterRamp[1].r * (0.55 - nearMix) + uWaterRamp[2].r * nearMix) * shade),
        min(1.0, (uWaterRamp[0].g * 0.40 + uWaterRamp[1].g * (0.60 - nearMix) + uWaterRamp[2].g * nearMix) * shade),
        min(1.0, (uWaterRamp[0].b * 0.45 + uWaterRamp[1].b * (0.55 - nearMix) + uWaterRamp[2].b * nearMix) * shade)
      );
      finalRgb = quantByte(mix(graded, quantByte(target), murk));
    }
  } else if (inPhaseMask && st > 0 && rankByte < 255 && uAccumProgress > 0.001) {
    bool isSyncWater = isWater && isSyncWave;
    bool isGroundOrSyncWater = isGroundOrPath || isSyncWater;
    bool isPyro = isGroundOrSyncWater ? (uGroundMode == 7) : (uPropMode == 6);
    bool isPetrify = isGroundOrSyncWater ? (uGroundMode == 6) : (uPropMode == 5);
    bool isCryo = isGroundOrPath ? (uGroundMode == 0) : (isSyncWater ? false : (uPropMode == 0));
    bool isWet = isGroundOrPath ? (uGroundMode == 2) : (isSyncWater ? false : (uPropMode == 2));
    bool isMoss = isGroundOrPath ? (uGroundMode == 3) : (isSyncWater ? false : (uPropMode == 3));

    float frostBandWidth = isPyro ? 0.075 : (isGroundOrPath ? 0.078 : 0.0);
    float delta = uAccumProgress - rankNorm;

    if (delta >= 0.0) {
      float rimThresh = isPetrify ? 0.018 : (isPyro ? (isGroundOrPath ? 0.015 : 0.022) : 0.0);
      bool isAdvRim = rimThresh > 0.0 && delta < rimThresh && uAccumProgress < 0.96;

      int effTone = toneIdx;
      if (isCryo && isGroundOrPath && delta < 0.13 && effTone == 4) {
        effTone = 3;
      }
      if (isCryo && uLayeredCoupling != 0 && isGroundOrPath) {
        float aoVal = contactAo + shelter * 0.20;
        if (aoVal > 0.24) {
          effTone = max(2, effTone - 1);
        }
      }

      vec3 col = isAdvRim
        ? uRimColor
        : (isGroundOrPath && uGroundMode == 5 && effTone == 4 && rankByte <= 22)
          ? uRimColor
          : uOverlayRamp[effTone];

      if (isCryo && isGroundOrPath && !isAdvRim && uAccumProgress < 0.96 && delta < 0.085) {
        float snowAlpha = 0.66 + 0.34 * (delta / 0.085);
        col = quantByte(mix(graded, col, snowAlpha));
      }

      if (isPyro && !isAdvRim) {
        float orangeEnd = isGroundOrPath ? 0.036 : 0.052;
        float crimsonEnd = isGroundOrPath ? 0.064 : 0.092;
        if (delta < orangeEnd) {
          col = quantByte(mix(graded, uOverlayRamp[4], 0.85));
        } else if (delta < crimsonEnd) {
          col = quantByte(mix(graded, uOverlayRamp[3], 0.82));
        } else if (effTone == 3) {
          float pulse = 0.72 + 0.28 * sin(uTime * 3.8 + float(idx % 97) * 0.35);
          vec3 bc = uOverlayRamp[3];
          col = quantByte(vec3(
            min(1.0, bc.r * pulse + 22.0 / 255.0),
            min(1.0, bc.g * pulse * 1.15),
            min(1.0, bc.b * pulse)
          ));
        } else {
          col = quantByte(mix(graded, uOverlayRamp[effTone], 0.90));
        }
      }

      if (isWet) {
        if (isGroundOrPath) {
          if (effTone == 0) {
            col = quantByte(graded * vec3(0.72, 0.74, 0.80));
          } else if (effTone >= 3) {
            float sheenAlpha = effTone == 4 ? 0.38 : 0.24;
            col = quantByte(mix(graded, col, sheenAlpha));
          } else {
            float skyW = effTone == 2 ? 0.42 : 0.26;
            float gndW = (1.0 - skyW) * 0.88;
            vec3 pCol = quantByte(graded * gndW + col * skyW);
            if (st >= 3 && effTone == 2) {
              int cellSize = 22;
              int gx = x / cellSize;
              int gy = y / cellSize;
              float seed = hashU(gx, gy, 607);
              if (seed < 0.45) {
                int rx = gx * cellSize + 5 + int(floor(hashU(gx, gy, 613) * float(cellSize - 10)));
                int ry = gy * cellSize + 5 + int(floor(hashU(gx, gy, 619) * float(cellSize - 10)));
                int dx = x - rx;
                int dy = y - ry;
                float phase = fract(uTime * 0.6 + seed * 4.1);
                if (
                  (phase < 0.22 && dx == 0 && dy == 0) ||
                  (phase >= 0.22 && phase < 0.56 && abs(dx) <= 2 && abs(dx) >= 1 && dy == 0)
                ) {
                  pCol = quantByte(mix(pCol, uOverlayRamp[4], 0.58));
                }
              }
            }
            col = pCol;
          }
        } else {
          if (effTone <= 1) {
            col = quantByte(graded * vec3(0.72, 0.74, 0.80));
          } else {
            float sheenAlpha = effTone == 4 ? 0.48 : 0.34;
            col = quantByte(mix(graded, col, sheenAlpha));
          }
        }
      } else if (isMoss) {
        float mossW = delta < 0.08 ? 0.68 : 0.82;
        col = quantByte(mix(graded, col, mossW));
      }

      finalRgb = col;
      if (isCryo || isMoss || (isGroundOrPath && uGroundMode == 4)) {
        overlayNormalKind = 1;
      }
    } else if (delta >= -frostBandWidth && (isCryo || isPyro)) {
      float bandT = (delta + frostBandWidth) / frostBandWidth;
      if (isPyro) {
        vec3 charTarget = uOverlayRamp[0];
        float cs = bandT * bandT * 0.78;
        finalRgb = quantByte(vec3(
          graded.r * (1.0 - cs * 0.78) + charTarget.r * cs * 0.45,
          graded.g * (1.0 - cs * 0.86) + charTarget.g * cs * 0.45,
          graded.b * (1.0 - cs * 0.88) + charTarget.b * cs * 0.45
        ));
      } else {
        float clumpN = smoothValueNoise2D(float(x) / 2.2, float(y) / 2.0, 701);
        float grainN = hashU(x, y, 719);
        float organicThresh = 0.56 * clumpN + 0.44 * grainN;
        if (bandT * 0.96 > organicThresh) {
          vec3 frostCol = bandT > 0.68 ? uOverlayRamp[3] : uOverlayRamp[2];
          float frostAlpha = 0.24 + bandT * 0.34;
          finalRgb = quantByte(mix(graded, frostCol, frostAlpha));
        }
      }
    }
  }

  // 4. Straight-alpha Porter-Duff composite
  float srcA = src.a;
  float dstA = prevCol.a;
  if (srcA >= 0.998 || dstA <= 0.002) {
    outColor = vec4(finalRgb, srcA);
  } else if (srcA > 0.002) {
    float outA = srcA + dstA * (1.0 - srcA);
    vec3 outRgb = dstA >= 0.998
      ? quantByte(mix(prevCol.rgb, finalRgb, srcA))
      : quantByte((finalRgb * srcA + prevCol.rgb * dstA * (1.0 - srcA)) / outA);
    float finalA = dstA >= 0.998 ? 1.0 : floor(outA * 255.0 + 0.5) / 255.0;
    outColor = vec4(outRgb, finalA);
  } else {
    outColor = prevCol;
  }

  // 5. Composited 2.5D normal
  if (srcA >= 64.0 / 255.0 || dstA < 128.0 / 255.0) {
    vec3 ln = texelFetch(uNormalTex, p, 0).rgb * 2.0 - 1.0;
    vec3 cn;
    if (overlayNormalKind == 2) {
      cn = vec3(0.0, 0.0, 1.0);
    } else if (overlayNormalKind == 1) {
      vec3 b = vec3(ln.x * 0.55, ln.y * 0.55 + 0.16, ln.z * 0.55 + 0.42);
      float bl = length(b);
      cn = bl > 1e-5 ? b / bl : vec3(0.0, 0.0, 1.0);
    } else {
      cn = ln;
    }
    outNormal = vec4(cn * 0.5 + 0.5, 1.0);
  } else {
    outNormal = prevNrm;
  }
}
`;

export const PARTICLE_VERT_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aPos;
layout(location = 1) in vec4 aColor;

uniform vec2 uSize;
out vec4 vColor;

void main() {
  vec2 ndc = ((aPos + 0.5) / uSize) * 2.0 - 1.0;
  gl_Position = vec4(ndc, 0.0, 1.0);
  gl_PointSize = 1.0;
  vColor = aColor;
}
`;

export const PARTICLE_FRAG_SRC = `#version 300 es
precision highp float;

in vec4 vColor;
layout(location = 0) out vec4 outColor;

void main() {
  outColor = vColor;
}
`;

export const PRESENT_FRAG_SRC = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uCompColor;
uniform sampler2D uCompNormal;
uniform sampler2D uOriginalTex;

uniform ivec2 uSize;
uniform float uCompareSplit; // < 0 disables split compare

uniform vec3 uPresetGlowOklab;
uniform int uFireflyCount;
uniform vec2 uFireflyPos[32];

out vec4 outColor;

${GLSL_SHARED_MATH}

void main() {
  int x = int(gl_FragCoord.x);
  int y = uSize.y - 1 - int(gl_FragCoord.y);
  ivec2 p = ivec2(x, y);

  if (uCompareSplit >= 0.0) {
    int cut = int(floor(float(uSize.x) * uCompareSplit + 0.5));
    if (x < cut) {
      outColor = texelFetch(uOriginalTex, p, 0);
      return;
    }
  }

  vec4 col = texelFetch(uCompColor, p, 0);
  if (col.a <= 0.002 || uFireflyCount == 0) {
    outColor = col;
    return;
  }

  vec3 n = texelFetch(uCompNormal, p, 0).rgb * 2.0 - 1.0;
  float bestSig = 0.0;
  for (int i = 0; i < 32; i++) {
    if (i >= uFireflyCount) break;
    float lx = uFireflyPos[i].x - float(x);
    float ly = float(y) - uFireflyPos[i].y;
    float distSq = lx * lx + ly * ly;
    if (distSq >= 16.0) continue;
    float len = sqrt(distSq + 16.0);
    float ndotl = max(0.0, (n.x * lx + n.y * ly + n.z * 4.0) / len);
    float sig = (ndotl / (1.0 + distSq / 4.0)) * 0.36;
    bestSig = max(bestSig, sig);
  }

  if (bestSig > 0.14) {
    float gain = bestSig > 0.58 ? 0.62 : (bestSig > 0.32 ? 0.36 : 0.16);
    vec3 sLab = rgbToOklab(col.rgb);
    vec3 lit = oklabToRgb(vec3(
      clamp(sLab.x + uPresetGlowOklab.x * gain * 0.28, 0.0, 1.0),
      sLab.y + uPresetGlowOklab.y * gain * 0.35,
      sLab.z + uPresetGlowOklab.z * gain * 0.35
    ));
    outColor = vec4(lit, col.a);
    return;
  }

  outColor = col;
}
`;

export const BLIT_FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform ivec2 uSize;
out vec4 outColor;
void main() {
  ivec2 p = ivec2(int(gl_FragCoord.x), uSize.y - 1 - int(gl_FragCoord.y));
  outColor = texelFetch(uTex, p, 0);
}
`;
