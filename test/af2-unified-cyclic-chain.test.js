// AF2 unified (multimer-graph) input embedder cyclic relative-position guard:
// cyclic wrapping must only apply to same-chain pairs (never across chain breaks),
// while monomer-weights multi-chain folds (chainAware: false) keep asym_same true
// so cross-chain pairs use the +200 clipped bin rather than zeroed row 65.
import { afterEach, describe, expect, it, vi } from "./harness.js";
import { makeQueryOnlyFeatures } from "../shared/input/query-only-features.js";
import { cyclicOffset } from "../shared/af3/featurise/cyclic.js";
import { InputEmbedderGpu, residueIdentity } from "../webgpu/af2/multimer/input-embedder.js";
import { setDeviceTuning } from "../webgpu/runtime/device-profile.js";

const MAX_RELATIVE = 32;
const DUMMY_TABLES = {
  atom37ToAtom14: new Float32Array(21 * 37),
  atom37Mask: new Float32Array(21 * 37),
};

function stubWebGpuGlobals() {
  vi.stubGlobal("GPUBufferUsage", {
    MAP_READ: 0x0001,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
  });
  vi.stubGlobal("GPUMapMode", { READ: 0x0001 });
}

/** Minimal mock WebGPU device capturing compiled shader sources and uploaded buffers. */
function captureDevice() {
  const shaders = new Map();
  const uploads = new Map();
  const device = {
    features: new Set(),
    limits: {},
    queue: {
      writeBuffer(buffer, offset, data, dataOffset = 0, size) {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data, dataOffset, size)
          : new Uint8Array(data.buffer, data.byteOffset + dataOffset, size ?? data.byteLength);
        const copy = new Uint8Array(bytes.byteLength);
        copy.set(bytes);
        uploads.set(buffer.label, new Float32Array(copy.buffer));
      },
      submit() {},
    },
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
      shaders.set(label, code);
      return { label, code };
    },
    async createComputePipelineAsync({ label, compute }) {
      shaders.set(label, compute.module.code);
      return { label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => ({
        setPipeline() {},
        setBindGroup() {},
        dispatchWorkgroups() {},
        end() {},
      }),
      copyBufferToBuffer() {},
      finish: () => ({}),
    }),
    pushErrorScope() {},
    popErrorScope: async () => null,
  };
  setDeviceTuning(device, { runtimeLoopBounds: false });
  return { device, shaders, uploads };
}

function minimalWeights(pairChannels = 4, msaChannels = 4, extraMsaChannels = 4) {
  return {
    preprocess1dWeight: new Float32Array(22 * msaChannels),
    preprocess1dBias: new Float32Array(msaChannels),
    preprocessMsaWeight: new Float32Array(49 * msaChannels),
    preprocessMsaBias: new Float32Array(msaChannels),
    leftSingleWeight: new Float32Array(22 * pairChannels),
    leftSingleBias: new Float32Array(pairChannels),
    rightSingleWeight: new Float32Array(22 * pairChannels),
    rightSingleBias: new Float32Array(pairChannels),
    previousPositionWeight: new Float32Array(15 * pairChannels),
    previousPositionBias: new Float32Array(pairChannels),
    previousMsaNormScale: new Float32Array(msaChannels).fill(1),
    previousMsaNormOffset: new Float32Array(msaChannels),
    previousPairNormScale: new Float32Array(pairChannels).fill(1),
    previousPairNormOffset: new Float32Array(pairChannels),
    relativePositionWeight: new Float32Array(65 * pairChannels),
    relativePositionBias: new Float32Array(pairChannels),
    extraMsaWeight: new Float32Array(25 * extraMsaChannels),
    extraMsaBias: new Float32Array(extraMsaChannels),
  };
}

async function runEmbedderCapture(features) {
  stubWebGpuGlobals();
  const { device, shaders, uploads } = captureDevice();
  const length = features.aatype.length;
  const msaChannels = 4;
  const pairChannels = 4;
  const extraMsaChannels = 4;
  await new InputEmbedderGpu(device).run({
    ...features,
    length,
    msaSequences: 1,
    msaChannels,
    pairChannels,
    extraMsaChannels,
    previousMsaFirstRow: new Float32Array(length * msaChannels),
    previousPair: new Float32Array(length * length * pairChannels),
    previousPositions: new Float32Array(length * 37 * 3),
    weights: minimalWeights(pairChannels, msaChannels, extraMsaChannels),
  });
  return { shaders, uploads };
}

/**
 * Evaluate the pair shader's actual WGSL relative-offset and offset_row logic
 * against the captured residue_ids buffer.
 */
function evaluateCapturedPairRelative(shaderCode, residueIds, length, i, j) {
  const at = (index) => {
    if (index < 0 || index >= residueIds.length) {
      throw new RangeError(`out-of-bounds residue_ids[${index}] (buffer length ${residueIds.length})`);
    }
    return residueIds[index];
  };
  const asymSame = at(length + i) === at(length + j);
  const diff = Math.trunc(at(i)) - Math.trunc(at(j));
  const match = shaderCode.match(
    /let raw_offset = cyclic_wrap\(i32\(residue_ids\[i\]\) - i32\(residue_ids\[j\]\), (.+)\) \+ i32\(p\.max_relative\);/,
  );
  let wrapped = diff;
  if (match !== null) {
    const periodExpr = match[1].trim();
    let period;
    if (periodExpr === "i32(residue_ids[4u * p.length + j])") {
      period = Math.trunc(at(4 * length + j));
    } else if (
      periodExpr === "select(0, i32(residue_ids[4u * p.length + j]), asym_same && residue_ids[5u * p.length + i] == residue_ids[5u * p.length + j])"
    ) {
      const sameCyclicChain = at(5 * length + i) === at(5 * length + j);
      period = asymSame && sameCyclicChain ? Math.trunc(at(4 * length + j)) : 0;
    } else if (
      periodExpr === "select(0, i32(residue_ids[4u * p.length + j]), residue_ids[5u * p.length + i] == residue_ids[5u * p.length + j])"
    ) {
      period = at(5 * length + i) === at(5 * length + j) ? Math.trunc(at(4 * length + j)) : 0;
    } else if (
      periodExpr === "select(0, i32(residue_ids[4u * p.length + j]), asym_same)"
    ) {
      period = asymSame ? Math.trunc(at(4 * length + j)) : 0;
    } else {
      throw new Error(`unexpected cyclic_wrap period expression in shader: ${periodExpr}`);
    }
    wrapped = cyclicOffset(diff, period);
  }
  const rawOffset = wrapped + MAX_RELATIVE;
  const clipped = Math.max(0, Math.min(rawOffset, 2 * MAX_RELATIVE));
  const offsetRow = asymSame ? clipped : 2 * MAX_RELATIVE + 1;
  return { asymSame, wrapped, offsetRow };
}

describe("AF2 unified input embedder cyclic chain guard", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("does not wrap cross-chain pairs on monomer-weights [false, true] multi-chain folds and preserves +200 break bins", async () => {
    const [features] = makeQueryOnlyFeatures("ACDEFGHIK", DUMMY_TABLES, {
      recycles: 0,
      chainLengths: [4, 5],
      polymerCyclic: [false, true],
      chainAware: false,
    });
    const { shaders, uploads } = await runEmbedderCapture(features);
    const shader = shaders.get("multimer:embed:pair:cy") ?? shaders.get("multimer:embed:pair:cy.wgsl");
    expect(typeof shader).toBe("string");
    const ids = uploads.get("embed.residue-ids");
    const length = 9;

    // Lane 1 (asymId) must remain 0 for monomer-weights folds so cross-chain pairs do not hit zeroed row 65.
    for (let r = 0; r < length; r += 1) expect(ids[length + r]).toBe(0);

    // Cross-chain pair: linear chain 0 (res 0, idx 0) -> cyclic chain 1 (res 4, idx 204, period 5).
    // Must stay at -204 (clamped to row 0), NOT wrap mod 5 to +1 (row 33) or jump to row 65.
    const cross01 = evaluateCapturedPairRelative(shader, ids, length, 0, 4);
    expect(cross01.asymSame).toBe(true);
    expect(cross01.wrapped).toBe(-204);
    expect(cross01.offsetRow).toBe(0);

    // Reverse cross-chain pair: cyclic chain 1 (res 4, idx 204) -> linear chain 0 (res 0, idx 0).
    const cross10 = evaluateCapturedPairRelative(shader, ids, length, 4, 0);
    expect(cross10.asymSame).toBe(true);
    expect(cross10.wrapped).toBe(204);
    expect(cross10.offsetRow).toBe(64);

    // Same-chain cyclic termini: chain 1 res 4 (idx 204) vs res 8 (idx 208), period 5 -> -4 wraps to +1.
    const cyclicSame = evaluateCapturedPairRelative(shader, ids, length, 4, 8);
    expect(cyclicSame.wrapped).toBe(1);
    expect(cyclicSame.offsetRow).toBe(MAX_RELATIVE + 1);

    // Same-chain linear pair: chain 0 res 0 vs res 3, period 0 -> stays -3.
    const linearSame = evaluateCapturedPairRelative(shader, ids, length, 0, 3);
    expect(linearSame.wrapped).toBe(-3);
    expect(linearSame.offsetRow).toBe(MAX_RELATIVE - 3);
  });

  it("guards cross-chain pairs when both chains are cyclic ([true, true]) under monomer weights", async () => {
    const [features] = makeQueryOnlyFeatures("ACDEFGHIK", DUMMY_TABLES, {
      recycles: 0,
      chainLengths: [4, 5],
      polymerCyclic: [true, true],
      chainAware: false,
    });
    const { shaders, uploads } = await runEmbedderCapture(features);
    const shader = shaders.get("multimer:embed:pair:cy") ?? shaders.get("multimer:embed:pair:cy.wgsl");
    const ids = uploads.get("embed.residue-ids");
    const length = 9;

    // Cross-chain pairs must not wrap in either direction.
    expect(evaluateCapturedPairRelative(shader, ids, length, 0, 4).offsetRow).toBe(0);
    expect(evaluateCapturedPairRelative(shader, ids, length, 4, 0).offsetRow).toBe(64);

    // Both chains still wrap internally at their own periods (4 and 5).
    expect(evaluateCapturedPairRelative(shader, ids, length, 0, 3).wrapped).toBe(1);
    expect(evaluateCapturedPairRelative(shader, ids, length, 4, 8).wrapped).toBe(1);
  });

  it("still wraps a single cyclic chain", async () => {
    const [features] = makeQueryOnlyFeatures("ACDEFG", DUMMY_TABLES, {
      recycles: 0,
      chainLengths: [6],
      polymerCyclic: [true],
      chainAware: false,
    });
    const { shaders, uploads } = await runEmbedderCapture(features);
    const shader = shaders.get("multimer:embed:pair:cy") ?? shaders.get("multimer:embed:pair:cy.wgsl");
    const ids = uploads.get("embed.residue-ids");
    const length = 6;

    const termini = evaluateCapturedPairRelative(shader, ids, length, 0, 5);
    expect(termini.asymSame).toBe(true);
    expect(termini.wrapped).toBe(1);
    expect(termini.offsetRow).toBe(MAX_RELATIVE + 1);
  });

  it("guards cross-chain wrapping and routes cross-chain pairs to row 65 under multimer chainAware: true", async () => {
    const [features] = makeQueryOnlyFeatures("ACDEFGHIK", DUMMY_TABLES, {
      recycles: 0,
      chainLengths: [4, 5],
      chainSequences: ["ACDE", "FGHIK"],
      polymerCyclic: [false, true],
      chainAware: true,
    });
    const { shaders, uploads } = await runEmbedderCapture(features);
    const shader = shaders.get("multimer:embed:pair:cy") ?? shaders.get("multimer:embed:pair:cy.wgsl");
    const ids = uploads.get("embed.residue-ids");
    const length = 9;

    // Cross-chain: asym_same is false, period is 0, and offsetRow is multimer's row 65.
    const cross = evaluateCapturedPairRelative(shader, ids, length, 0, 4);
    expect(cross.asymSame).toBe(false);
    expect(cross.wrapped).toBe(0); // both chains start at residueIndex 0 under per-chain numbering
    expect(cross.offsetRow).toBe(2 * MAX_RELATIVE + 1);

    // Cross-chain with non-zero raw offset (chain 0 res 0 vs chain 1 res 4: 0 - 4 = -4) must NOT wrap to +1.
    const crossNonZero = evaluateCapturedPairRelative(shader, ids, length, 0, 8);
    expect(crossNonZero.asymSame).toBe(false);
    expect(crossNonZero.wrapped).toBe(-4);
    expect(crossNonZero.offsetRow).toBe(2 * MAX_RELATIVE + 1);

    // Same-chain cyclic termini (chain 1 res 4 idx 0 vs res 8 idx 4, period 5): wraps to +1.
    const sameCyclic = evaluateCapturedPairRelative(shader, ids, length, 4, 8);
    expect(sameCyclic.asymSame).toBe(true);
    expect(sameCyclic.wrapped).toBe(1);
    expect(sameCyclic.offsetRow).toBe(MAX_RELATIVE + 1);
  });

  it("falls back to asymId for cyclic chain identity when cyclicChain is omitted and validates lane lengths", () => {
    const ids = residueIdentity({
      length: 4,
      residueIndex: Float32Array.from([0, 1, 0, 1]),
      asymId: Float32Array.from([0, 0, 1, 1]),
      cyclicPeriod: Float32Array.from([0, 0, 2, 2]),
    });
    expect(ids.length).toBe(24);
    expect(Array.from(ids.subarray(20, 24))).toEqual([0, 0, 1, 1]);

    expect(() => residueIdentity({
      length: 4,
      residueIndex: Float32Array.from([0, 1, 2, 3]),
      cyclicPeriod: Float32Array.from([4, 4, 4, 4]),
      cyclicChain: Float32Array.from([0, 0]),
    })).toThrow(/one value per residue/);
  });
});
