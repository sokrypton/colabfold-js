import { readFileSync } from "node:fs";
import { describe, expect, it } from "./harness.js";
import { motifSlots } from "../cpu/af3/diffusion/inpaint.js";
import { buildTargetFeat as buildTargetFeatWebGpu } from "../webgpu/af3/fold.js";
import { buildTargetFeat as buildTargetFeatWebGl } from "../webgl/af3/model/fold.js";
import { ALPHAFOLD3 } from "../shared/af3/dialect.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";

function encodeAtomName(name) {
  const out = new Int32Array(4);
  for (let i = 0; i < Math.min(name.length, 4); i += 1) {
    out[i] = name.charCodeAt(i) - 32;
  }
  return out;
}

describe("AF3 motifSlots display names, GPU atomMask, and sampler override precedence", () => {
  it("resolves motifSlots using outputAsymId and displayAtomNameChars when present", () => {
    const dense = 24;
    const tokens = 2;
    const predDenseAtomMask = new Float32Array(tokens * dense);
    predDenseAtomMask[0 * dense + 0] = 1;
    predDenseAtomMask[1 * dense + 0] = 1;
    predDenseAtomMask[1 * dense + 1] = 1;
    const refAtomNameChars = new Int32Array(tokens * dense * 4);
    refAtomNameChars.set(encodeAtomName("SD"), 0);
    refAtomNameChars.set(encodeAtomName("CA"), dense * 4);
    refAtomNameChars.set(encodeAtomName("CB"), (dense + 1) * 4);
    const displayAtomNameChars = new Int32Array(tokens * dense * 4);
    displayAtomNameChars.set(encodeAtomName("SE"), 0);
    displayAtomNameChars.set(encodeAtomName("CA"), dense * 4);
    displayAtomNameChars.set(encodeAtomName("CB"), (dense + 1) * 4);

    const batch = {
      asymId: new Int32Array([1, 1]),
      outputAsymId: new Int32Array([1, 2]),
      predDenseAtomMask,
      refAtomNameChars,
      displayAtomNameChars,
    };
    const pinned = motifSlots(batch, [
      { token: 0, atom: "SE", xyz: [1, 2, 3] },
      { token: -2, atom: "CA", xyz: [4, 5, 6] },
      { token: -2, atom: "CB", xyz: [7, 8, 9] },
    ]);
    expect([...pinned.slots]).toEqual([0, dense, dense + 1]);
    expect([...pinned.xyz]).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  });

  it("uses predDenseAtomMask in WebGPU buildTargetFeat when it differs from refMask", async() => {
    const batch = featuriseProtein("AA");
    const c = 4;
    const f = 4;
    const d = 384;
    const fill = (n, v) => Float32Array.from({ length: n }, (_, i) => v * ((i % 5) + 1));
    const weights = {
      dialect: ALPHAFOLD3,
      reference: {
        channels: c,
        embedRefPos: fill(3 * c, 0.25),
        embedRefMask: fill(c, 0.1),
        embedRefElement: fill(128 * c, 0.05),
        embedRefCharge: fill(c, 0.1),
        embedRefAtomName: fill(256 * c, 0.02),
      },
      encoder: {
        channels: c,
        perTokenChannels: d,
        pairChannels: f,
        heads: 1,
        dimension: c,
        pairNormPerBlock: false,
        singleToPairCondRow: fill(c * f, 0.1),
        singleToPairCondCol: fill(c * f, 0.1),
        embedPairOffsets: fill(3 * f, 0.1),
        embedPairDistances: fill(f, 0.1),
        embedPairOffsetsValid: fill(f, 0.1),
        pairMlp1: fill(f * f, 0.05),
        pairMlp2: fill(f * f, 0.05),
        pairMlp3: fill(f * f, 0.05),
        pairInputLayerNormScale: fill(f, 1),
        pairLogitsProjection: fill(f * 1, 0.1),
        blocks: [{
          keyMaskedAtomAttention: false,
          chainedAtomLayerNorm: false,
          diffusionNoResidual: false,
          maskAtomActPerBlock: false,
          qSingleCondLayerNormScale: fill(c, 1),
          qSingleCondScaleWeights: fill(c * c, 0.1),
          qSingleCondScaleBias: fill(c, 0),
          qSingleCondBias: fill(c * c, 0.1),
          kSingleCondLayerNormScale: fill(c, 1),
          kSingleCondScaleWeights: fill(c * c, 0.1),
          kSingleCondScaleBias: fill(c, 0),
          kSingleCondBias: fill(c * c, 0.1),
          qProjection: fill(c * c, 0.1),
          qBias: fill(c, 0),
          kProjection: fill(c * c, 0.1),
          vProjection: fill(c * c, 0.1),
          gatingQuery: fill(c * c, 0.1),
          Transition2: fill(c * c, 0.1),
          AdaptiveZeroCondWeights: fill(c * c, 0.1),
          AdaptiveZeroCondBias: fill(c, 0),
          ffwSingleCondLayerNormScale: fill(c, 1),
          ffwSingleCondScaleWeights: fill(c * c, 0.1),
          ffwSingleCondScaleBias: fill(c, 0),
          ffwSingleCondBias: fill(c * c, 0.1),
          ffwTransition1: fill(c * (c * 4), 0.1),
          ffwTransition2: fill((c * 2) * c, 0.1),
          ffwAdaptiveZeroCondWeights: fill(c * c, 0.1),
          ffwAdaptiveZeroCondBias: fill(c, 0),
        }],
        projectAtomFeaturesForAggr: fill(c * d, 0.2),
      },
    };
    const full = await buildTargetFeatWebGpu(batch, weights);
    const predDenseAtomMask = new Float32Array(batch.refMask);
    for (let t = 0; t < batch.tokens; t += 1) {
      for (let a = 1; a < batch.dense; a += 1) predDenseAtomMask[t * batch.dense + a] = 0;
    }
    const maskedBatch = { ...batch, predDenseAtomMask };
    const masked = await buildTargetFeatWebGpu(maskedBatch, weights);
    expect(full.length > 0).toBe(true);
    let maxDiff = 0;
    for (let i = 0; i < full.length; i += 1) {
      expect(Number.isFinite(full[i])).toBe(true);
      expect(Number.isFinite(masked[i])).toBe(true);
      maxDiff = Math.max(maxDiff, Math.abs(full[i] - masked[i]));
    }
    expect(maxDiff > 1e-4).toBe(true);
  });

  it("uses weights.batchTensors.atomMask instead of refMask in WebGL2 buildTargetFeat", () => {
    const batch = featuriseProtein("AA");
    const c = 4;
    const f = 4;
    const d = 4;
    let nextId = 1;
    const dispatches = [];
    const makeTensor = (elements, label) => ({ id: nextId++, elements, length: elements, label });
    const exec = {
      allocate(elements, label) { return makeTensor(elements, label); },
      zeros(elements, label) { return makeTensor(elements, label); },
      upload(values, label) { return makeTensor(values.length, label); },
      read(t) { return new Float32Array(t.elements); },
      dispatch(call) { dispatches.push(call); return call.output; },
      release() {},
    };
    const wt = (n, label = "w") => makeTensor(n, label);
    const refMask = wt(batch.refMask.length, "af3.batch.ref-mask");
    const atomMask = wt(batch.refMask.length, "af3.batch.atom-mask");
    buildTargetFeatWebGl(exec, {
      batch,
      flags: { ...ALPHAFOLD3, pairNormPerBlock: false },
      weights: {
        batchTensors: {
          refPos: wt(batch.refPos.length, "refPos"),
          refMask,
          atomMask,
          refElement: wt(batch.refElement.length, "refElement"),
          refCharge: wt(batch.refCharge.length, "refCharge"),
          refAtomNameChars: wt(batch.refAtomNameChars.length, "refNames"),
          refSpaceUid: wt(batch.refSpaceUid.length, "refUid"),
          gathers: {
            tokenAtomsToQueries: { indices: wt(batch.tokenAtomsToQueries.indices.length), mask: wt(batch.tokenAtomsToQueries.mask.length) },
            queriesToKeys: { indices: wt(batch.queriesToKeys.indices.length), mask: wt(batch.queriesToKeys.mask.length) },
            queriesToTokenAtoms: { indices: wt(batch.queriesToTokenAtoms.indices.length), mask: wt(batch.queriesToTokenAtoms.mask.length) },
          },
        },
        targetFeat: {
          reference: {
            refPos: wt(3 * c),
            refMask: wt(c),
            refElement: wt(128 * c),
            refCharge: wt(c),
            refAtomNameChars: wt(256 * c),
          },
          encoder: {
            channels: c,
            perTokenChannels: d,
            pairChannels: f,
            heads: 1,
            dimension: c,
            singleToPairCondRow: wt(c * f),
            singleToPairCondCol: wt(c * f),
            embedPairOffsets: wt(3 * f),
            embedPairDistances: wt(f),
            embedPairOffsetsValid: wt(f),
            pairMlp1: wt(f * f),
            pairMlp2: wt(f * f),
            pairMlp3: wt(f * f),
            pairInputLayerNormScale: wt(f),
            pairLogitsProjection: wt(f),
            blocks: [{
              qSingleCondLayerNormScale: wt(c),
              qSingleCondScaleWeights: wt(c * c),
              qSingleCondScaleBias: wt(c),
              qSingleCondBias: wt(c * c),
              kSingleCondLayerNormScale: wt(c),
              kSingleCondScaleWeights: wt(c * c),
              kSingleCondScaleBias: wt(c),
              kSingleCondBias: wt(c * c),
              qProjection: wt(c * c),
              qBias: wt(c),
              kProjection: wt(c * c),
              vProjection: wt(c * c),
              gatingQuery: wt(c * c),
              Transition2: wt(c * c),
              AdaptiveZeroCondWeights: wt(c * c),
              AdaptiveZeroCondBias: wt(c),
              ffwSingleCondLayerNormScale: wt(c),
              ffwSingleCondScaleWeights: wt(c * c),
              ffwSingleCondScaleBias: wt(c),
              ffwSingleCondBias: wt(c * c),
              ffwTransition1: wt(c * (c * 4)),
              ffwTransition2: wt((c * 2) * c),
              ffwAdaptiveZeroCondWeights: wt(c * c),
              ffwAdaptiveZeroCondBias: wt(c),
            }],
            projectAtomFeaturesForAggr: wt(c * d),
          },
        },
      },
    });
    const usedAtomMask = dispatches.some((call) => Object.values(call.inputs ?? {}).includes(atomMask));
    expect(usedAtomMask).toBe(true);
  });

  it("places caller sampler/schedule overrides after defaults in WebGL2 and WebGPU fold paths", () => {
    const webglFold = readFileSync(new URL("../webgl/af3/model/fold.js", import.meta.url), "utf8");
    const webgpuFold = readFileSync(new URL("../webgpu/af3/fold.js", import.meta.url), "utf8");
    const glDialectIdx = webglFold.indexOf("...(weights.dialect?.sampler ?? {})");
    const glCallerIdx = webglFold.indexOf("...(call.sampler ?? {})");
    expect(glDialectIdx > 0 && glCallerIdx > glDialectIdx).toBe(true);
    expect(webglFold.includes("batch.predDenseAtomMask ?? batch.refMask")).toBe(true);
    expect(webglFold.includes("batch.outputAsymId ?? batch.asymId")).toBe(true);

    const gpuDefaultsIdx = webgpuFold.indexOf("...DIFFUSION_DEFAULTS");
    const gpuScheduleIdx = webgpuFold.indexOf("...(options.schedule ?? {})");
    expect(gpuDefaultsIdx > 0 && gpuScheduleIdx > gpuDefaultsIdx).toBe(true);
  });
});
