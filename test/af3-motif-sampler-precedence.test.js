import { readFileSync } from "node:fs";
import { describe, expect, it } from "./harness.js";
import { motifSlots } from "../cpu/af3/diffusion/inpaint.js";

function encodeAtomName(name) {
  const out = new Int32Array(4);
  for (let i = 0; i < Math.min(name.length, 4); i += 1) {
    out[i] = name.charCodeAt(i) - 32;
  }
  return out;
}

describe("AF3 motifSlots names the job's chains and atoms; a caller's sampler overrides the defaults", () => {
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

  it("places caller sampler/schedule overrides after defaults, and WebGL2 scores chains on outputAsymId as WebGPU does", () => {
    const webglFold = readFileSync(new URL("../webgl/af3/model/fold.js", import.meta.url), "utf8");
    const webgpuFold = readFileSync(new URL("../webgpu/af3/fold.js", import.meta.url), "utf8");
    const glDialectIdx = webglFold.indexOf("...(weights.dialect?.sampler ?? {})");
    const glCallerIdx = webglFold.indexOf("...(call.sampler ?? {})");
    expect(glDialectIdx > 0 && glCallerIdx > glDialectIdx).toBe(true);
    expect(webglFold.includes("chainTmInfo(scoreAsym, seqMask, centres)")).toBe(true);

    const gpuDefaultsIdx = webgpuFold.indexOf("...DIFFUSION_DEFAULTS");
    const gpuScheduleIdx = webgpuFold.indexOf("...(options.schedule ?? {})");
    expect(gpuDefaultsIdx > 0 && gpuScheduleIdx > gpuDefaultsIdx).toBe(true);
  });
});
