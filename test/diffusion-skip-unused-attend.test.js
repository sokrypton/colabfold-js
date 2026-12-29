// AF3 diffusion transformer: when the register-flash attention path is active
// (`flashAttend`), do not compile the unused scalar `attend` kernel, whose
// `var<workgroup> logits: array<f32, tokens>` (+ optional k_tile) exceeds
// WebGPU's 16 KiB workgroup storage floor on long sequences.
import { describe, expect, it } from "./harness.js";
import {
  Af3DiffusionTransformerGpu,
  BLOCK_ORDER,
  blockWeightOffsets,
  createDiffusionTransformerShaders,
} from "../webgpu/af3/diffusion/diffusion-transformer.js";
import { setDeviceTuning } from "../webgpu/runtime/device-profile.js";

const WGSL_TYPE_BYTES = {
  f16: 2,
  f32: 4,
  i32: 4,
  u32: 4,
  "vec2<f16>": 4,
  "vec2<f32>": 8,
  "vec2<i32>": 8,
  "vec2<u32>": 8,
  "vec3<f16>": 8,
  "vec3<f32>": 16,
  "vec4<f16>": 8,
  "vec4<f32>": 16,
  "vec4<i32>": 16,
  "vec4<u32>": 16,
};

/** Sum static `var<workgroup>` storage bytes declared in a WGSL module. */
function wgslWorkgroupBytes(code) {
  let total = 0;
  for (const match of code.matchAll(/var<workgroup>\s+\w+\s*:\s*([^;]+);/g)) {
    const spec = match[1].trim();
    const arrayMatch = spec.match(/^array<\s*([^,]+?)\s*,\s*(\d+)u?\s*>$/);
    if (arrayMatch !== null) {
      const elemBytes = WGSL_TYPE_BYTES[arrayMatch[1].trim()];
      if (elemBytes === undefined) {
        throw new Error(`unhandled workgroup array element type: ${arrayMatch[1]}`);
      }
      total += elemBytes * Number(arrayMatch[2]);
    } else {
      const scalarBytes = WGSL_TYPE_BYTES[spec];
      if (scalarBytes === undefined) {
        throw new Error(`unhandled workgroup variable type: ${spec}`);
      }
      total += scalarBytes;
    }
  }
  return total;
}

/** Mock WebGPU device enforcing `maxComputeWorkgroupStorageSize` on every compiled shader. */
function strictLimitDevice(maxComputeWorkgroupStorageSize = 16384) {
  const compiled = [];
  const device = {
    features: new Set(),
    limits: {
      maxComputeWorkgroupStorageSize,
      maxStorageBuffersPerShaderStage: 8,
    },
    adapterInfo: {},
    queue: { writeBuffer() {}, submit() {} },
    createBuffer({ label, size }) {
      const storage = new ArrayBuffer(size);
      return {
        label,
        size,
        destroy() {},
        async mapAsync() {},
        getMappedRange: () => storage,
        unmap() {},
      };
    },
    createShaderModule({ label, code }) {
      const bytes = wgslWorkgroupBytes(code);
      if (bytes > maxComputeWorkgroupStorageSize) {
        throw new Error(
          `${label}: workgroup storage ${bytes} exceeds maxComputeWorkgroupStorageSize ${maxComputeWorkgroupStorageSize}`,
        );
      }
      return { label, code, workgroupBytes: bytes };
    },
    async createComputePipelineAsync({ label, compute }) {
      compiled.push({ label, workgroupBytes: compute.module.workgroupBytes });
      return { label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: () => ({}),
    pushErrorScope() {},
    popErrorScope: async () => null,
  };
  setDeviceTuning(device, { runtimeLoopBounds: false });
  return { device, compiled };
}

function minimalWeights(overrides = {}) {
  const block = Object.fromEntries(BLOCK_ORDER.map((name) => [name, { length: 16 }]));
  return {
    channels: 768,
    condChannels: 384,
    pairChannels: 128,
    heads: 16,
    dimension: 48,
    transitionFactor: 2,
    blocksPerSuperBlock: 1,
    superBlocks: [{ blocks: [block] }],
    ...overrides,
  };
}

describe("AF3 diffusion transformer skips unused scalar attend when flashAttend is active", () => {
  it("compiles within 16 KiB workgroup storage at 800 tokens with attendStageKeys: true", async () => {
    const { device, compiled } = strictLimitDevice(16384);
    const weights = minimalWeights({ attendStageKeys: true });

    await new Af3DiffusionTransformerGpu(device, { residentWeights: false }).warm(800, weights);

    expect(compiled.some((p) => p.label.includes(":flash-attend:"))).toBe(true);
    expect(compiled.some((p) => p.label.endsWith(":attend"))).toBe(false);
  });

  it("compiles within 16 KiB workgroup storage at 4000 tokens with attendStageKeys: false", async () => {
    const { device, compiled } = strictLimitDevice(16384);
    const weights = minimalWeights({ attendStageKeys: false });

    await new Af3DiffusionTransformerGpu(device, { residentWeights: false }).warm(4000, weights);

    expect(compiled.some((p) => p.label.includes(":flash-attend:"))).toBe(true);
    expect(compiled.some((p) => p.label.endsWith(":attend"))).toBe(false);
  });

  it("still compiles scalar attend and skips flash-attend at 32 tokens (below flash crossover)", async () => {
    const { device, compiled } = strictLimitDevice(16384);
    const weights = minimalWeights({ attendStageKeys: false });

    await new Af3DiffusionTransformerGpu(device, { residentWeights: false }).warm(32, weights);

    expect(compiled.some((p) => p.label.endsWith(":attend"))).toBe(true);
    expect(compiled.some((p) => p.label.includes(":flash-attend:"))).toBe(false);
  });

  it("still compiles scalar attend when flashAttend is explicitly disabled or dimension is not a multiple of 4", async () => {
    const disabled = strictLimitDevice(16384);
    await new Af3DiffusionTransformerGpu(disabled.device, { residentWeights: false }).warm(
      128,
      minimalWeights({ flashAttend: false, attendStageKeys: false }),
    );
    expect(disabled.compiled.some((p) => p.label.endsWith(":attend"))).toBe(true);
    expect(disabled.compiled.some((p) => p.label.includes(":flash-attend:"))).toBe(false);

    const oddDim = strictLimitDevice(16384);
    await new Af3DiffusionTransformerGpu(oddDim.device, { residentWeights: false }).warm(
      128,
      minimalWeights({ heads: 128, dimension: 6, attendStageKeys: false }),
    );
    expect(oddDim.compiled.some((p) => p.label.endsWith(":attend"))).toBe(true);
    expect(oddDim.compiled.some((p) => p.label.includes(":flash-attend:"))).toBe(false);
  });

  it("createDiffusionTransformerShaders omits attend only when shape.flashAttend is true", () => {
    const offsets = blockWeightOffsets(minimalWeights().superBlocks[0].blocks[0]);
    const base = {
      tokens: 68, channels: 768, condChannels: 384, pairChannels: 128,
      heads: 16, dimension: 48, factor: 2, tile: 1, splits: 2, outTile: 1,
    };

    expect(typeof createDiffusionTransformerShaders(base, offsets).attend).toBe("string");
    expect(typeof createDiffusionTransformerShaders({ ...base, flashAttend: false }, offsets).attend).toBe("string");
    expect(createDiffusionTransformerShaders({ ...base, flashAttend: true }, offsets).attend).toBe(null);
  });
});
