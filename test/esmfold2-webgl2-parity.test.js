import { describe, expect, it } from "./harness.js";
import { noiseSchedule } from "../cpu/esmfold2/sampler.js";
import { towerSingle } from "../webgl/esmc/tower.js";
import { foldEsmfold2 } from "../webgl/esmfold2/model/fold.js";
import { featuriseForEsmfold2 } from "../shared/esmfold2/featurise.js";

function makeMockExecution() {
  const dispatches = [];
  const uploads = [];
  const released = new Set();
  let nextId = 1;
  const makeTensor = (elements, label) => ({ id: nextId++, elements, length: elements, label });
  return {
    dispatches,
    uploads,
    released,
    noAttendDot4: false,
    allocate(elements, label) { return makeTensor(elements, label); },
    zeros(elements, label) { return makeTensor(elements, label); },
    upload(values, label) {
      const t = makeTensor(values.length, label);
      uploads.push({ tensor: t, values: Float32Array.from(values), label });
      return t;
    },
    read(tensor) { return new Float32Array(tensor.elements); },
    dispatch(call) { dispatches.push(call); return call.output; },
    release(tensor) { released.add(tensor); },
  };
}

function makeTowerWeights() {
  const wt = (elements, label) => ({ id: 0, elements, length: elements, label });
  const m = 8;
  const ffn = 8;
  const pair = 8;
  return {
    weights: {
      "embed/weights": wt(64 * m, "embed"),
      "final_norm/scale": wt(m, "final_norm"),
      "lm/norm/scale": wt(m, "lm_norm_s"),
      "lm/norm/offset": wt(m, "lm_norm_o"),
      "lm/projection/weights": wt(m * pair, "lm_proj"),
      "lm/downproject/weights": wt(pair * pair, "lm_down_w"),
      "lm/downproject/bias": wt(pair, "lm_down_b"),
      "lm/pair_mlp_1/weights": wt(2 * pair * pair, "pair_mlp_1_w"),
      "lm/pair_mlp_1/bias": wt(pair, "pair_mlp_1_b"),
      "lm/pair_mlp_2/weights": wt(pair * pair, "pair_mlp_2_w"),
      "lm/pair_mlp_2/bias": wt(pair, "pair_mlp_2_b"),
      "lm/pair_norm/scale": wt(pair, "pair_norm_s"),
      "lm/pair_norm/offset": wt(pair, "pair_norm_o"),
      "blocks/0/attn_norm/scale": wt(m, "b0_an_s"),
      "blocks/0/attn_norm/offset": wt(m, "b0_an_o"),
      "blocks/0/qkv/weights": wt(m * 3 * m, "b0_qkv"),
      "blocks/0/q_norm/scale": wt(m, "b0_qn"),
      "blocks/0/k_norm/scale": wt(m, "b0_kn"),
      "blocks/0/attn_out/weights": wt(m * m, "b0_ao"),
      "blocks/0/ffn_norm/scale": wt(m, "b0_fn_s"),
      "blocks/0/ffn_norm/offset": wt(m, "b0_fn_o"),
      "blocks/0/fc1/weights": wt(m * 2 * ffn, "b0_fi"),
      "blocks/0/fc2/weights": wt(ffn * m, "b0_fo"),
    },
    dims: { model: m, heads: 1, headDim: m, ffn, layers: 1, pair },
    combine: new Float32Array([0, 0]),
  };
}

describe("ESMFold2 WebGL2 parity and sampler step guard", () => {
  it("rejects non-positive and non-integer steps in noiseSchedule", () => {
    const base = { sMax: 160, sMin: 4e-4, p: 7, sigmaData: 16, maxSigma: 1000, schedule: "karras" };
    for (const bad of [0, -1, 1.5, Number.NaN]) {
      expect(() => noiseSchedule({ ...base, steps: bad })).toThrow(RangeError);
    }
    expect(noiseSchedule({ ...base, steps: 1 }).length).toBe(2);
  });

  it("applies and releases sequenceId masking in WebGL2 ESMC towerSingle", () => {
    const tower = makeTowerWeights();
    const badExec = makeMockExecution();
    expect(() => towerSingle(badExec, {
      ids: new Int32Array([0, 5, 2]),
      sequenceId: new Int32Array([0, 0]),
      weights: tower.weights,
      dims: tower.dims,
      combine: tower.combine,
      blocks: 1,
    })).toThrow(/sequence ids/);

    const exec = makeMockExecution();
    towerSingle(exec, {
      ids: new Int32Array([0, 5, 2, 0, 5, 2]),
      sequenceId: new Int32Array([0, 0, 0, 1, 1, 1]),
      weights: tower.weights,
      dims: tower.dims,
      combine: tower.combine,
      blocks: 1,
    });
    const seqUpload = exec.uploads.find((u) => u.label === "esmc.sequence-id");
    expect(seqUpload !== undefined).toBe(true);
    expect(exec.released.has(seqUpload.tensor)).toBe(true);
    const attend = exec.dispatches.find((d) => d.label.startsWith("esmc.attend:"));
    expect(attend.inputs.seqIdTex).toBe(seqUpload.tensor);
    expect(String(attend.source)).toMatch(/uniform sampler2D seqIdTex/);
    expect(String(attend.source)).toMatch(/rowSeq/);

    // Without sequenceId, shader remains unmasked
    const unmaskedExec = makeMockExecution();
    towerSingle(unmaskedExec, {
      ids: new Int32Array([0, 5, 2]),
      weights: tower.weights,
      dims: tower.dims,
      combine: tower.combine,
      blocks: 1,
    });
    const unmaskedAttend = unmaskedExec.dispatches.find((d) => d.label.startsWith("esmc.attend:"));
    expect(unmaskedAttend.inputs.seqIdTex).toBe(undefined);
    expect(String(unmaskedAttend.source).includes("seqIdTex")).toBe(false);
  });

  it("forwards lm.sequenceId and adds projected tokenBonds to confidence pairBias in foldEsmfold2", () => {
    const features = featuriseForEsmfold2("GG:GG");
    const tower = makeTowerWeights();
    const m = 8;
    const singleInputs = m + 34 + 34 + 1;
    const wt = (elements, label = "w") => ({ id: 0, elements, length: elements, label });
    const exec = makeMockExecution();
    const result = foldEsmfold2(exec, {
      features,
      shape: {
        pairChannels: m,
        atomChannels: m,
        atomHeads: 1,
        atomBlocks: 0,
        tokenChannels: m,
        tokenChannels2: m,
        singleInputs,
        transitionMultiplier: 2,
        tokenHeads: 1,
        distogramBins: 64,
        sigmaData: 16,
        rope: { base: 10000 },
      },
      tower: tower.weights,
      towerDims: tower.dims,
      towerCombine: tower.combine,
      towerBlocks: 1,
      loops: 0,
      weights: {
        featuriser: {
          relativePosition: wt(132 * m),
          tokenBonds: wt(m, "token-bonds"),
          zInit1: wt(singleInputs * m),
          zInit2: wt(singleInputs * m),
        },
        recycle: { scale: wt(m), offset: wt(m), projection: wt(m * m) },
        distogram: { weights: wt(m * 64), bias: wt(64) },
        atomEncoder: {
          atomLinear: wt(389 * m),
          atomNormScale: wt(m),
          atomNormOffset: wt(m),
          atomToToken: wt(m * m),
          blocks: [],
        },
        diffusionEncoder: {
          atomLinear: wt(389 * m),
          coordsLinear: wt(6 * m),
          atomNormScale: wt(m),
          atomNormOffset: wt(m),
          atomToToken: wt(m * m),
          blocks: [],
        },
        diffusionDecoder: {
          tokenToAtom: wt(m * m),
          normScale: wt(m),
          normOffset: wt(m),
          outputLinear: wt(m * 3),
          blocks: [],
        },
        hostFourier: { weights: new Float32Array(m), offsets: new Float32Array(m) },
        denoiser: {
          stepNormScale: wt(m),
          stepNormOffset: wt(m),
          singleToToken: wt(m * m),
          tokenNormScale: wt(m),
          tokenNormOffset: wt(m),
          tokenBlocks: [],
          conditioning: {
            zInputNormScale: wt(2 * m),
            zInputNormOffset: wt(2 * m),
            zProjection: wt(2 * m * m),
            sInputNormScale: wt(singleInputs),
            sInputNormOffset: wt(singleInputs),
            sProjection: wt(singleInputs * m),
            fourierWeights: wt(m),
            fourierOffsets: wt(m),
            noiseNormScale: wt(m),
            noiseNormOffset: wt(m),
            noiseProjection: wt(m * m),
            zTransitions: [],
            sTransitions: [],
          },
        },
        trunkBlocks: [],
        confidenceBlocks: [],
        confidence: {
          pairChannels: m,
          singleChannels: m,
          singleInputs,
          plddtBins: 50,
          paeBins: 64,
          maxAtomsPerToken: 24,
          sInputsNormScale: wt(singleInputs),
          sInputsNormOffset: wt(singleInputs),
          zNormScale: wt(m),
          zNormOffset: wt(m),
          plddtNormScale: wt(m),
          plddtNormOffset: wt(m),
          sToZ: wt(singleInputs * m),
          sToZTranspose: wt(singleInputs * m),
          sToZProdIn1: wt(singleInputs * m),
          sToZProdIn2: wt(singleInputs * m),
          sToZProdOut: wt(m * m),
          distanceEmbedding: wt(39 * m),
          boundaries: wt(38),
          poolingAttention: wt(m),
          poolingOutput: wt(m * m),
          plddtWeight: wt(24 * m * 50),
          pae: wt(m * 64),
        },
      },
    });
    expect(result.steps).toBe(11);
    const seqUpload = exec.uploads.find((u) => u.label === "esmc.sequence-id");
    expect(seqUpload !== undefined).toBe(true);
    const bondDispatch = exec.dispatches.find((d) => d.label.startsWith("ef2.confidence-pair-bias:"));
    expect(bondDispatch !== undefined).toBe(true);
    expect(bondDispatch.inputs.weightTex.label).toBe("token-bonds");
    expect(exec.released.has(bondDispatch.output)).toBe(true);
  });
});
