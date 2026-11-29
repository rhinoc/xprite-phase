import { clamp } from "@xprite/lighter";
import { rgbToOklab } from "../base/oklab-math.js";
import {
  GroundPhaseMode,
  LayerRole,
  ParticleKind,
  PropPhaseMode,
  WaterPhaseMode,
  type PhaseEvaluateOptions,
  type PixelBuffer,
  type Rgba,
  type ScenePhaseBake,
} from "../base/types/index.js";
import {
  createParticlePool,
  evaluateCollidingParticles,
  type EvaluatedParticle,
  type ParticleSeed,
} from "../dynamics/colliding-particles.js";
import {
  BLIT_FRAG_SRC,
  FULLSCREEN_VERT_SRC,
  LAYER_PHASE_FRAG_SRC,
  PARTICLE_FRAG_SRC,
  PARTICLE_VERT_SRC,
  PRESENT_FRAG_SRC,
} from "./shaders.js";

export interface PhaseWebGLRenderOptions extends PhaseEvaluateOptions {
  /**
   * Optional normalized split position in `[0, 1]` for before/after curtain comparison against
   * the original composite texture passed to `setScene(scene, original)`. Omit or pass `< 0` to disable.
   */
  readonly compareSplit?: number;
}

export interface PhaseWebGLRenderer {
  readonly width: number;
  readonly height: number;
  setScene(scene: ScenePhaseBake, original?: PixelBuffer): void;
  render(options?: PhaseWebGLRenderOptions): void;
  presentBuffer(buffer: PixelBuffer): void;
  readPixels(): PixelBuffer;
  dispose(): void;
}

const ROLE_TO_INT: Readonly<Record<LayerRole, number>> = {
  [LayerRole.Backdrop]: 0,
  [LayerRole.Ground]: 1,
  [LayerRole.Water]: 2,
  [LayerRole.Path]: 3,
  [LayerRole.WaterProp]: 4,
  [LayerRole.Prop]: 5,
  [LayerRole.Canopy]: 6,
  [LayerRole.Auto]: 5,
};

const GROUND_MODE_TO_INT: Readonly<Record<GroundPhaseMode, number>> = {
  [GroundPhaseMode.CryoBlanket]: 0,
  [GroundPhaseMode.FoliarLitter]: 1,
  [GroundPhaseMode.PorousWetFilm]: 2,
  [GroundPhaseMode.BryophyteCarpet]: 3,
  [GroundPhaseMode.AeolianSand]: 4,
  [GroundPhaseMode.TephraCaldera]: 5,
  [GroundPhaseMode.GeodesicWavefront]: 6,
  [GroundPhaseMode.PyrolysisWavefront]: 7,
};

const PROP_MODE_TO_INT: Readonly<Record<PropPhaseMode, number>> = {
  [PropPhaseMode.TopBlanket]: 0,
  [PropPhaseMode.FoliarSenescence]: 1,
  [PropPhaseMode.FresnelWetSheen]: 2,
  [PropPhaseMode.EpiphyticMoss]: 3,
  [PropPhaseMode.AeolianDrift]: 4,
  [PropPhaseMode.UpwardPetrify]: 5,
  [PropPhaseMode.UpwardPyrolysis]: 6,
};

const WATER_MODE_TO_INT: Readonly<Record<WaterPhaseMode, number>> = {
  [WaterPhaseMode.StefanFreeze]: 0,
  [WaterPhaseMode.FloatingLitter]: 1,
  [WaterPhaseMode.RainRipples]: 2,
  [WaterPhaseMode.ShorelineMat]: 3,
  [WaterPhaseMode.DroughtRecession]: 4,
  [WaterPhaseMode.MagmaCrust]: 5,
  [WaterPhaseMode.SynchronizedWavefront]: 6,
};

interface UploadedLayerTextures {
  readonly layerIdx: number;
  readonly zIndex: number;
  readonly visible: boolean;
  readonly roleInt: number;
  readonly outlineRgb: readonly [number, number, number];
  readonly sourceTex: WebGLTexture;
  readonly normalTex: WebGLTexture;
  readonly phaseTex: WebGLTexture;
  readonly metaTex: WebGLTexture;
}

interface PingPongTarget {
  readonly fbo: WebGLFramebuffer;
  readonly colorTex: WebGLTexture;
  readonly normalTex: WebGLTexture;
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error("Failed to allocate WebGL2 shader");
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) ?? "Unknown GLSL compile error";
    gl.deleteShader(shader);
    throw new Error(`WebGL2 shader compile failed: ${log}`);
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext, vertSrc: string, fragSrc: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error("Failed to allocate WebGL2 program");
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) ?? "Unknown GLSL link error";
    gl.deleteProgram(prog);
    throw new Error(`WebGL2 program link failed: ${log}`);
  }
  return prog;
}

function createNearestRgbaTexture(
  gl: WebGL2RenderingContext,
  width: number,
  height: number,
  data: Uint8Array | Uint8ClampedArray | null,
): WebGLTexture {
  const tex = gl.createTexture();
  if (!tex) throw new Error("Failed to allocate WebGL2 texture");
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA8,
    width,
    height,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    data ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : null,
  );
  return tex;
}

function updateTexture(
  gl: WebGL2RenderingContext,
  tex: WebGLTexture,
  width: number,
  height: number,
  data: Uint8Array | Uint8ClampedArray,
): void {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA8,
    width,
    height,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
  );
}

function createPingPongTarget(
  gl: WebGL2RenderingContext,
  width: number,
  height: number,
): PingPongTarget {
  const colorTex = createNearestRgbaTexture(gl, width, height, null);
  const normalTex = createNearestRgbaTexture(gl, width, height, null);
  const fbo = gl.createFramebuffer();
  if (!fbo) throw new Error("Failed to allocate WebGL2 framebuffer");
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, colorTex, 0);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, normalTex, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { fbo, colorTex, normalTex };
}

function rampToFloat32(ramp: readonly [Rgba, Rgba, Rgba, Rgba, Rgba]): Float32Array {
  const out = new Float32Array(15);
  for (let i = 0; i < 5; i++) {
    out[i * 3] = ramp[i][0] / 255;
    out[i * 3 + 1] = ramp[i][1] / 255;
    out[i * 3 + 2] = ramp[i][2] / 255;
  }
  return out;
}

/**
 * Create a WebGL2 GPU renderer for baked `@xprite/phase` scenes.
 * Uploads compact RGBA8 layer/phase/coupling textures once per `bake()`, then evaluates
 * all 8 presets, Oklab grading, water/surface animations, erosion, interleaved 2.5D particles,
 * firefly point lighting, and split-screen comparison in < 1 ms on the GPU.
 *
 * Returns `null` if WebGL2 is unavailable on the given canvas.
 */
export function createPhaseWebGLRenderer(
  canvas: HTMLCanvasElement,
): PhaseWebGLRenderer | null {
  const rawGl = canvas.getContext("webgl2", {
    alpha: true,
    antialias: false,
    depth: false,
    stencil: false,
    premultipliedAlpha: false,
    preserveDrawingBuffer: true,
  });
  if (!rawGl) return null;
  const gl: WebGL2RenderingContext = rawGl;

  const layerProg = createProgram(gl, FULLSCREEN_VERT_SRC, LAYER_PHASE_FRAG_SRC);
  const particleProg = createProgram(gl, PARTICLE_VERT_SRC, PARTICLE_FRAG_SRC);
  const presentProg = createProgram(gl, FULLSCREEN_VERT_SRC, PRESENT_FRAG_SRC);
  const blitProg = createProgram(gl, FULLSCREEN_VERT_SRC, BLIT_FRAG_SRC);

  const emptyVao = gl.createVertexArray();
  const particleVao = gl.createVertexArray();
  const particleVbo = gl.createBuffer();
  if (!emptyVao || !particleVao || !particleVbo) {
    throw new Error("Failed to allocate WebGL2 vertex state");
  }

  gl.bindVertexArray(particleVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, particleVbo);
  const FLOAT_STRIDE = 6 * 4; // x, y, r, g, b, a
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, FLOAT_STRIDE, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 4, gl.FLOAT, false, FLOAT_STRIDE, 2 * 4);
  gl.bindVertexArray(null);

  // Cache uniform locations once
  const layerLoc = {
    uPrevColor: gl.getUniformLocation(layerProg, "uPrevColor"),
    uPrevNormal: gl.getUniformLocation(layerProg, "uPrevNormal"),
    uSourceTex: gl.getUniformLocation(layerProg, "uSourceTex"),
    uNormalTex: gl.getUniformLocation(layerProg, "uNormalTex"),
    uPhaseTex: gl.getUniformLocation(layerProg, "uPhaseTex"),
    uMetaTex: gl.getUniformLocation(layerProg, "uMetaTex"),
    uCouplingTex: gl.getUniformLocation(layerProg, "uCouplingTex"),
    uSize: gl.getUniformLocation(layerProg, "uSize"),
    uStage: gl.getUniformLocation(layerProg, "uStage"),
    uAccumProgress: gl.getUniformLocation(layerProg, "uAccumProgress"),
    uFrontProgress: gl.getUniformLocation(layerProg, "uFrontProgress"),
    uQuantCool: gl.getUniformLocation(layerProg, "uQuantCool"),
    uTime: gl.getUniformLocation(layerProg, "uTime"),
    uHasAnyPhase: gl.getUniformLocation(layerProg, "uHasAnyPhase"),
    uPreservePalette: gl.getUniformLocation(layerProg, "uPreservePalette"),
    uLayeredCoupling: gl.getUniformLocation(layerProg, "uLayeredCoupling"),
    uLayerRole: gl.getUniformLocation(layerProg, "uLayerRole"),
    uDominantOutlineColor: gl.getUniformLocation(layerProg, "uDominantOutlineColor"),
    uGroundMode: gl.getUniformLocation(layerProg, "uGroundMode"),
    uPropMode: gl.getUniformLocation(layerProg, "uPropMode"),
    uWaterMode: gl.getUniformLocation(layerProg, "uWaterMode"),
    uEnableTaperedDrips: gl.getUniformLocation(layerProg, "uEnableTaperedDrips"),
    uErodeOnFinalStage: gl.getUniformLocation(layerProg, "uErodeOnFinalStage"),
    uErodeElevatedPaths: gl.getUniformLocation(layerProg, "uErodeElevatedPaths"),
    uPreserveWaterBaseHue: gl.getUniformLocation(layerProg, "uPreserveWaterBaseHue"),
    uBaseOklabShift: gl.getUniformLocation(layerProg, "uBaseOklabShift"),
    uOverlayRamp: gl.getUniformLocation(layerProg, "uOverlayRamp"),
    uWaterRamp: gl.getUniformLocation(layerProg, "uWaterRamp"),
    uRimColor: gl.getUniformLocation(layerProg, "uRimColor"),
    uOverhangColor: gl.getUniformLocation(layerProg, "uOverhangColor"),
    uMaxShoreDistance: gl.getUniformLocation(layerProg, "uMaxShoreDistance"),
  };

  const particleLoc = {
    uSize: gl.getUniformLocation(particleProg, "uSize"),
  };

  const presentLoc = {
    uCompColor: gl.getUniformLocation(presentProg, "uCompColor"),
    uCompNormal: gl.getUniformLocation(presentProg, "uCompNormal"),
    uOriginalTex: gl.getUniformLocation(presentProg, "uOriginalTex"),
    uSize: gl.getUniformLocation(presentProg, "uSize"),
    uCompareSplit: gl.getUniformLocation(presentProg, "uCompareSplit"),
    uPresetGlowOklab: gl.getUniformLocation(presentProg, "uPresetGlowOklab"),
    uFireflyCount: gl.getUniformLocation(presentProg, "uFireflyCount"),
    uFireflyPos: gl.getUniformLocation(presentProg, "uFireflyPos"),
  };

  const blitLoc = {
    uTex: gl.getUniformLocation(blitProg, "uTex"),
    uSize: gl.getUniformLocation(blitProg, "uSize"),
  };

  // Bind fixed texture unit indices once per program
  gl.useProgram(layerProg);
  gl.uniform1i(layerLoc.uPrevColor, 0);
  gl.uniform1i(layerLoc.uPrevNormal, 1);
  gl.uniform1i(layerLoc.uSourceTex, 2);
  gl.uniform1i(layerLoc.uNormalTex, 3);
  gl.uniform1i(layerLoc.uPhaseTex, 4);
  gl.uniform1i(layerLoc.uMetaTex, 5);
  gl.uniform1i(layerLoc.uCouplingTex, 6);

  gl.useProgram(presentProg);
  gl.uniform1i(presentLoc.uCompColor, 0);
  gl.uniform1i(presentLoc.uCompNormal, 1);
  gl.uniform1i(presentLoc.uOriginalTex, 2);

  gl.useProgram(blitProg);
  gl.uniform1i(blitLoc.uTex, 0);

  let width = 0;
  let height = 0;
  let currentScene: ScenePhaseBake | null = null;
  let particlePool: ParticleSeed[] = [];
  let uploadedLayers: UploadedLayerTextures[] = [];
  let couplingTex: WebGLTexture | null = null;
  let originalTex: WebGLTexture | null = null;
  let blitTex: WebGLTexture | null = null;
  let targets: [PingPongTarget, PingPongTarget] | null = null;

  // Reusable scratch buffers for uniforms & particles
  const fireflyPosArr = new Float32Array(32 * 2);
  let particleScratch = new Float32Array(2048 * 6);

  function destroyLayerTextures(): void {
    for (const ul of uploadedLayers) {
      gl.deleteTexture(ul.sourceTex);
      gl.deleteTexture(ul.normalTex);
      gl.deleteTexture(ul.phaseTex);
      gl.deleteTexture(ul.metaTex);
    }
    uploadedLayers = [];
  }

  function destroyTargets(): void {
    if (!targets) return;
    for (const t of targets) {
      gl.deleteFramebuffer(t.fbo);
      gl.deleteTexture(t.colorTex);
      gl.deleteTexture(t.normalTex);
    }
    targets = null;
  }

  function ensureCanvasAndTargets(w: number, h: number): void {
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    if (width === w && height === h && targets) return;
    destroyTargets();
    width = w;
    height = h;
    targets = [createPingPongTarget(gl, w, h), createPingPongTarget(gl, w, h)];
  }

  function appendParticleVertex(count: number, x: number, y: number, r: number, g: number, b: number, a: number): number {
    const need = (count + 1) * 6;
    if (need > particleScratch.length) {
      const grown = new Float32Array(particleScratch.length * 2);
      grown.set(particleScratch);
      particleScratch = grown;
    }
    const off = count * 6;
    particleScratch[off] = x;
    particleScratch[off + 1] = y;
    particleScratch[off + 2] = r / 255;
    particleScratch[off + 3] = g / 255;
    particleScratch[off + 4] = b / 255;
    particleScratch[off + 5] = a;
    return count + 1;
  }

  function drawParticleBatch(
    target: PingPongTarget,
    scene: ScenePhaseBake,
    batch: readonly EvaluatedParticle[],
    time: number,
  ): void {
    if (batch.length === 0) return;
    let vCount = 0;
    const kind = scene.preset.particleKind;
    for (const pt of batch) {
      if (kind === ParticleKind.Rain) {
        if (pt.size === 2) {
          const effWind = scene.windStrength <= 1e-4 ? 0 : Math.min(1, scene.windStrength / 0.35);
          const rainTiltX =
            effWind <= 1e-4 ? 0 : Math.cos((scene.windAngle * Math.PI) / 180) * 0.65 * effWind;
          for (let s = 0; s < 5; s++) {
            const px = Math.round(pt.x + rainTiltX * s);
            const py = pt.y - s;
            if (px >= 0 && px < width && py >= 0 && py < height) {
              vCount = appendParticleVertex(vCount, px, py, pt.color[0], pt.color[1], pt.color[2], 0.52 - s * 0.08);
            }
          }
        } else {
          const offsets = [
            [0, 0, 0.65],
            [-1, -1, 0.45],
            [1, -1, 0.45],
          ] as const;
          for (const [ox, oy, alpha] of offsets) {
            const px = pt.x + ox;
            const py = pt.y + oy;
            if (px >= 0 && px < width && py >= 0 && py < height) {
              vCount = appendParticleVertex(vCount, px, py, pt.color[0], pt.color[1], pt.color[2], alpha);
            }
          }
        }
      } else if (kind === ParticleKind.AutumnLeaf && pt.size === 2) {
        const orient = (pt.x + pt.y + Math.floor(time * 5.0)) % 3;
        const leafDx = orient === 0 ? 1 : orient === 1 ? -1 : 1;
        const leafDy = orient === 2 ? 0 : -1;
        if (pt.x >= 0 && pt.x < width && pt.y >= 0 && pt.y < height) {
          vCount = appendParticleVertex(vCount, pt.x, pt.y, pt.color[0], pt.color[1], pt.color[2], 1.0);
        }
        const tx = pt.x + leafDx;
        const ty = pt.y + leafDy;
        if (tx >= 0 && tx < width && ty >= 0 && ty < height) {
          vCount = appendParticleVertex(
            vCount,
            tx,
            ty,
            Math.round(pt.color[0] * 0.84),
            Math.round(pt.color[1] * 0.84),
            Math.round(pt.color[2] * 0.84),
            1.0,
          );
        }
      } else {
        for (let dy = 0; dy < pt.size; dy++) {
          for (let dx = 0; dx < pt.size; dx++) {
            const px = pt.x + dx;
            const py = pt.y + dy;
            if (px >= 0 && px < width && py >= 0 && py < height) {
              vCount = appendParticleVertex(vCount, px, py, pt.color[0], pt.color[1], pt.color[2], 1.0);
            }
          }
        }
      }
    }
    if (vCount === 0) return;

    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.viewport(0, 0, width, height);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(particleProg);
    gl.uniform2f(particleLoc.uSize, width, height);
    gl.bindVertexArray(particleVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, particleVbo);
    gl.bufferData(gl.ARRAY_BUFFER, particleScratch.subarray(0, vCount * 6), gl.STREAM_DRAW);
    gl.drawArrays(gl.POINTS, 0, vCount);
    gl.disable(gl.BLEND);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  }

  return {
    get width() {
      return width;
    },
    get height() {
      return height;
    },

    setScene(scene: ScenePhaseBake, original?: PixelBuffer): void {
      const w = scene.width;
      const h = scene.height;
      const count = w * h;
      ensureCanvasAndTargets(w, h);
      currentScene = scene;
      particlePool = createParticlePool(
        w,
        h,
        scene.layers.map((l) => l.zIndex),
      );

      // Upload shared coupling RGBA8 texture
      const cplBytes = new Uint8Array(count * 4);
      const maxShore = Math.max(1.0, scene.coupling.maxShoreDistance);
      for (let i = 0; i < count; i++) {
        const at = i * 4;
        cplBytes[at] = Math.min(255, Math.max(0, Math.round(scene.coupling.shelter[i] * 255)));
        cplBytes[at + 1] = Math.min(255, Math.max(0, Math.round(scene.coupling.contactAo[i] * 255)));
        cplBytes[at + 2] = Math.min(
          255,
          Math.max(0, Math.round((scene.coupling.shoreDistance[i] / maxShore) * 255)),
        );
        cplBytes[at + 3] = scene.coupling.shoreDistance[i] >= 2.0 ? 255 : 0;
      }
      if (!couplingTex) {
        couplingTex = createNearestRgbaTexture(gl, w, h, cplBytes);
      } else {
        updateTexture(gl, couplingTex, w, h, cplBytes);
      }

      // Upload optional original composite texture for split-compare curtain
      const origData = original && original.width === w && original.height === h
        ? original.data
        : new Uint8Array(count * 4);
      if (!originalTex) {
        originalTex = createNearestRgbaTexture(gl, w, h, origData);
      } else {
        updateTexture(gl, originalTex, w, h, origData);
      }

      // Upload per-layer textures in ascending zIndex order
      destroyLayerTextures();
      const layerOrder = scene.layers
        .map((_, idx) => idx)
        .sort((a, b) => scene.layers[a].zIndex - scene.layers[b].zIndex || a - b);

      const phaseBytes = new Uint8Array(count * 4);
      const metaBytes = new Uint8Array(count * 4);

      for (const li of layerOrder) {
        const layer = scene.layers[li];
        const bake = scene.bakes[li];
        const elevMask = bake.elevatedPathMask;
        const pMask = layer.phaseMask;
        for (let i = 0; i < count; i++) {
          const at = i * 4;
          const st = bake.stageMap[i];
          const ext = bake.extrudeKind[i];
          const effStage = st > 0 ? st : bake.extrudeStage[i];
          const effRank = st > 0 ? bake.continuousRank[i] : bake.extrudeRank[i];
          const effTone = st > 0 ? bake.toneMap[i] : bake.extrudeTone[i];
          const flags =
            (effStage & 7) |
            ((ext & 7) << 4);
          phaseBytes[at] = effRank;
          phaseBytes[at + 1] = effTone;
          phaseBytes[at + 2] = flags;
          phaseBytes[at + 3] = bake.crackMap[i];

          metaBytes[at] = layer.foreground[i] ? 255 : 0;
          metaBytes[at + 1] = Math.min(255, Math.round(layer.silhouetteDistance[i] * 4));
          metaBytes[at + 2] = elevMask && elevMask[i] === 1 ? 255 : 0;
          metaBytes[at + 3] = pMask ? (pMask[i] ? 255 : 0) : 255;
        }

        uploadedLayers.push({
          layerIdx: li,
          zIndex: layer.zIndex,
          visible: layer.visible,
          roleInt: ROLE_TO_INT[layer.role],
          outlineRgb: [
            layer.dominantOutlineColor[0] / 255,
            layer.dominantOutlineColor[1] / 255,
            layer.dominantOutlineColor[2] / 255,
          ],
          sourceTex: createNearestRgbaTexture(gl, w, h, layer.pixels.data),
          normalTex: createNearestRgbaTexture(gl, w, h, layer.normalMap.data),
          phaseTex: createNearestRgbaTexture(gl, w, h, phaseBytes),
          metaTex: createNearestRgbaTexture(gl, w, h, metaBytes),
        });
      }
    },

    render(options: PhaseWebGLRenderOptions = {}): void {
      if (!currentScene || !targets || !couplingTex || !originalTex) return;
      const scene = currentScene;
      const { preset, coupling } = scene;
      const ops = preset.operators ?? {};

      const rawStage = clamp(options.stage ?? 3, 0, 4);
      const stage = Math.round(rawStage);
      const accumProgress = rawStage / 4.0;
      const frontProgress = clamp(options.frontProgress ?? 0.78, 0, 1);
      const time = options.time ?? 0;
      const preservePalette = options.preservePalette ?? true;
      const enableParticles = options.particles ?? true;
      const hasAnyPhase = rawStage > 0 || frontProgress > 0;
      const quantCool = Math.round(accumProgress * 200) / 200;

      const particles: EvaluatedParticle[] =
        enableParticles && preset.particleKind !== ParticleKind.None
          ? evaluateCollidingParticles(particlePool, scene, time, options.loopDuration)
          : [];

      // Clear target[0]: transparent color, default upward normal (0, 0, 1) -> (0.5, 0.5, 1.0)
      let curIdx = 0;
      gl.bindFramebuffer(gl.FRAMEBUFFER, targets[curIdx].fbo);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      gl.viewport(0, 0, width, height);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
      gl.clearBufferfv(gl.COLOR, 1, [0.5, 0.5, 1.0, 1.0]);

      // Bind shared layer uniforms once
      gl.useProgram(layerProg);
      gl.uniform2i(layerLoc.uSize, width, height);
      gl.uniform1i(layerLoc.uStage, stage);
      gl.uniform1f(layerLoc.uAccumProgress, accumProgress);
      gl.uniform1f(layerLoc.uFrontProgress, frontProgress);
      gl.uniform1f(layerLoc.uQuantCool, quantCool);
      gl.uniform1f(layerLoc.uTime, time);
      gl.uniform1i(layerLoc.uHasAnyPhase, hasAnyPhase ? 1 : 0);
      gl.uniform1i(layerLoc.uPreservePalette, preservePalette ? 1 : 0);
      gl.uniform1i(layerLoc.uLayeredCoupling, scene.layeredCoupling ? 1 : 0);
      gl.uniform1i(layerLoc.uGroundMode, GROUND_MODE_TO_INT[ops.groundMode ?? GroundPhaseMode.CryoBlanket]);
      gl.uniform1i(layerLoc.uPropMode, PROP_MODE_TO_INT[ops.propMode ?? PropPhaseMode.TopBlanket]);
      gl.uniform1i(layerLoc.uWaterMode, WATER_MODE_TO_INT[ops.waterMode ?? WaterPhaseMode.StefanFreeze]);
      gl.uniform1i(layerLoc.uEnableTaperedDrips, ops.enableTaperedDrips ? 1 : 0);
      gl.uniform1i(layerLoc.uErodeOnFinalStage, preset.erodeOnFinalStage ? 1 : 0);
      gl.uniform1i(layerLoc.uErodeElevatedPaths, ops.erodeElevatedPaths ? 1 : 0);
      gl.uniform1i(layerLoc.uPreserveWaterBaseHue, ops.preserveWaterBaseHue ? 1 : 0);
      gl.uniform4f(
        layerLoc.uBaseOklabShift,
        preset.baseOklabShift[0],
        preset.baseOklabShift[1],
        preset.baseOklabShift[2],
        preset.baseOklabShift[3],
      );
      gl.uniform3fv(layerLoc.uOverlayRamp, rampToFloat32(preset.overlayRamp));
      gl.uniform3fv(layerLoc.uWaterRamp, rampToFloat32(preset.waterRamp));
      gl.uniform3f(layerLoc.uRimColor, preset.rimColor[0] / 255, preset.rimColor[1] / 255, preset.rimColor[2] / 255);
      gl.uniform3f(
        layerLoc.uOverhangColor,
        preset.overhangColor[0] / 255,
        preset.overhangColor[1] / 255,
        preset.overhangColor[2] / 255,
      );
      gl.uniform1f(layerLoc.uMaxShoreDistance, coupling.maxShoreDistance);

      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, couplingTex);

      if (uploadedLayers.length === 0) {
        drawParticleBatch(targets[curIdx], scene, particles, time);
      } else {
        const firstZ = uploadedLayers[0].zIndex;
        if (particles.length > 0) {
          const pre = particles.filter((pt) => pt.zLayer < firstZ);
          if (pre.length > 0) drawParticleBatch(targets[curIdx], scene, pre, time);
        }

        for (let oi = 0; oi < uploadedLayers.length; oi++) {
          const ul = uploadedLayers[oi];
          if (ul.visible) {
            const nextIdx = 1 - curIdx;
            const prevTarget = targets[curIdx];
            const nextTarget = targets[nextIdx];

            gl.bindFramebuffer(gl.FRAMEBUFFER, nextTarget.fbo);
            gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
            gl.viewport(0, 0, width, height);
            gl.useProgram(layerProg);

            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, prevTarget.colorTex);
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, prevTarget.normalTex);
            gl.activeTexture(gl.TEXTURE2);
            gl.bindTexture(gl.TEXTURE_2D, ul.sourceTex);
            gl.activeTexture(gl.TEXTURE3);
            gl.bindTexture(gl.TEXTURE_2D, ul.normalTex);
            gl.activeTexture(gl.TEXTURE4);
            gl.bindTexture(gl.TEXTURE_2D, ul.phaseTex);
            gl.activeTexture(gl.TEXTURE5);
            gl.bindTexture(gl.TEXTURE_2D, ul.metaTex);
            gl.activeTexture(gl.TEXTURE6);
            gl.bindTexture(gl.TEXTURE_2D, couplingTex);

            gl.uniform1i(layerLoc.uLayerRole, ul.roleInt);
            gl.uniform3f(
              layerLoc.uDominantOutlineColor,
              ul.outlineRgb[0],
              ul.outlineRgb[1],
              ul.outlineRgb[2],
            );

            gl.bindVertexArray(emptyVao);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            curIdx = nextIdx;
          }

          if (particles.length > 0) {
            const curZ = ul.zIndex;
            const nextZ = oi + 1 < uploadedLayers.length ? uploadedLayers[oi + 1].zIndex : Infinity;
            if (nextZ > curZ) {
              const between = particles.filter((pt) => pt.zLayer >= curZ && pt.zLayer < nextZ);
              if (between.length > 0) {
                drawParticleBatch(targets[curIdx], scene, between, time);
              }
            }
          }
        }
      }

      // Final present pass: 2.5D Oklab point lighting + optional split-screen compare
      let fireflyCount = 0;
      for (const pt of particles) {
        if (pt.isLightSource && fireflyCount < 32) {
          fireflyPosArr[fireflyCount * 2] = pt.x;
          fireflyPosArr[fireflyCount * 2 + 1] = pt.y;
          fireflyCount++;
        }
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, width, height);
      gl.useProgram(presentProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, targets[curIdx].colorTex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, targets[curIdx].normalTex);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, originalTex);

      gl.uniform2i(presentLoc.uSize, width, height);
      gl.uniform1f(presentLoc.uCompareSplit, options.compareSplit ?? -1.0);
      gl.uniform1i(presentLoc.uFireflyCount, fireflyCount);
      if (fireflyCount > 0) {
        const [r, g, b] = preset.glowColor;
        const [glowL, glowA, glowB] = rgbToOklab(r, g, b);
        gl.uniform3f(presentLoc.uPresetGlowOklab, glowL, glowA, glowB);
        gl.uniform2fv(presentLoc.uFireflyPos, fireflyPosArr);
      }

      gl.bindVertexArray(emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },

    presentBuffer(buffer: PixelBuffer): void {
      ensureCanvasAndTargets(buffer.width, buffer.height);
      if (!blitTex) {
        blitTex = createNearestRgbaTexture(gl, buffer.width, buffer.height, buffer.data);
      } else {
        updateTexture(gl, blitTex, buffer.width, buffer.height, buffer.data);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, buffer.width, buffer.height);
      gl.useProgram(blitProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, blitTex);
      gl.uniform2i(blitLoc.uSize, buffer.width, buffer.height);
      gl.bindVertexArray(emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },

    readPixels(): PixelBuffer {
      const raw = new Uint8Array(width * height * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, raw);
      // Flip bottom-up WebGL default framebuffer rows back to top-down PixelBuffer
      const data = new Uint8ClampedArray(width * height * 4);
      const rowBytes = width * 4;
      for (let y = 0; y < height; y++) {
        const srcRow = (height - 1 - y) * rowBytes;
        data.set(raw.subarray(srcRow, srcRow + rowBytes), y * rowBytes);
      }
      return { width, height, data };
    },

    dispose(): void {
      destroyLayerTextures();
      destroyTargets();
      if (couplingTex) gl.deleteTexture(couplingTex);
      if (originalTex) gl.deleteTexture(originalTex);
      if (blitTex) gl.deleteTexture(blitTex);
      gl.deleteBuffer(particleVbo);
      gl.deleteVertexArray(particleVao);
      gl.deleteVertexArray(emptyVao);
      gl.deleteProgram(layerProg);
      gl.deleteProgram(particleProg);
      gl.deleteProgram(presentProg);
      gl.deleteProgram(blitProg);
      currentScene = null;
    },
  };
}
