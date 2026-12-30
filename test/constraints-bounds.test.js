import { describe, expect, it } from "./harness.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import {
  CONTACT_CLASSES,
  applyConstraints,
  boltz2ContactTable,
  chai1RestraintTable,
} from "../shared/af3/featurise/constraints.js";
import { BOLTZ2, CHAI1, featuriserDialect } from "../shared/af3/dialect.js";

function paddedBatch(family) {
  const { batch } = af3BatchFromA3m("MK:GS", null, {
    chainKinds: ["protein", "protein"],
    ...featuriserDialect(family),
  });
  // Append one zero-mask padding token (asymId=0, residueIndex=0, refMask all 0).
  const n = batch.asymId.length;
  const dense = batch.refMask.length / n;
  const asymId = new Int32Array(n + 1);
  asymId.set(batch.asymId);
  const residueIndex = new Int32Array(n + 1);
  residueIndex.set(batch.residueIndex);
  const refMask = new Float32Array((n + 1) * dense);
  refMask.set(batch.refMask);
  return { ...batch, tokens: n + 1, dense, asymId, residueIndex, refMask };
}

function boltzWeights(C = 2) {
  return {
    fourierWeights: new Float32Array(C).fill(0.5),
    fourierBias: new Float32Array(C).fill(0.1),
    encoderWeights: new Float32Array((4 + C) * C).fill(0.25),
    encoderBias: new Float32Array(C).fill(0.05),
    unspecified: new Float32Array(C).fill(1),
    unselected: new Float32Array(C).fill(2),
  };
}

describe("constraint bounds and sentinel guards", () => {
  it("refuses negative asym and binder indices so -1 cannot match padding tokens", () => {
    const bBatch = paddedBatch(BOLTZ2);
    expect(() => applyConstraints(bBatch, [
      { kind: "contact", token1: { asym: -1, residue: 0 }, token2: { asym: 0, residue: 1 }, maxDistance: 6 },
    ], "boltz2")).toThrow(/names no token/);
    expect(() => applyConstraints(bBatch, [
      { kind: "pocket", binder: -1, contacts: [{ asym: 0, residue: 1 }], maxDistance: 6 },
    ], "boltz2")).toThrow(/binder chain -1 has no token/);

    const cBatch = paddedBatch(CHAI1);
    expect(() => applyConstraints(cBatch, [
      { kind: "pocket", binder: -1, contacts: [{ asym: 0, residue: 1 }], maxDistance: 6 },
    ], "chai1")).toThrow(/binder chain -1 has no token/);
    expect(() => applyConstraints(cBatch, [
      { kind: "contact", token1: { asym: -1, residue: 1 }, token2: { asym: 0, residue: 1 }, maxDistance: 6 },
    ], "chai1")).toThrow(/protein residues only/);
  });

  it("refuses float64 maxDistance values that underflow to 0 in float32", () => {
    const bBatch = paddedBatch(BOLTZ2);
    for (const tiny of [1e-46, Number.MIN_VALUE]) {
      expect(() => applyConstraints(bBatch, [
        { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1 }, maxDistance: tiny },
      ], "boltz2")).toThrow(/finite positive number of Angstrom a float32 holds/);
    }
    // Smallest positive float32 subnormal remains valid, and padded rows/columns carry -1 / 0.
    applyConstraints(bBatch, [
      { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1 }, maxDistance: 1.401298464324817e-45 },
    ], "boltz2");
    const n = bBatch.asymId.length;
    expect(bBatch.contactThreshold[0 * n + 2]).toBeGreaterThan(0);
    const pad = n - 1;
    for (let i = 0; i < n; i += 1) {
      expect(bBatch.contactConditioning[pad * n + i]).toBe(-1);
      expect(bBatch.contactConditioning[i * n + pad]).toBe(-1);
      expect(bBatch.contactThreshold[pad * n + i]).toBe(0);
      expect(bBatch.contactThreshold[i * n + pad]).toBe(0);
    }
  });

  it("refuses non-array and sparse constraints arrays", () => {
    const bBatch = paddedBatch(BOLTZ2);
    expect(() => applyConstraints(bBatch, "", "boltz2")).toThrow(/expected an array/);
    expect(() => applyConstraints(bBatch, { length: 0 }, "boltz2")).toThrow(/expected an array/);
    const sparse = [];
    sparse[1] = { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1 }, maxDistance: 6 };
    expect(() => applyConstraints(bBatch, sparse, "boltz2")).toThrow(/constraints\[0\]: expected constraint object/);
  });

  it("validates batch layout and ligandSpan bounds in constraintTokens", () => {
    const bBatch = paddedBatch(BOLTZ2);
    const valid = [{ kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1 }, maxDistance: 6 }];
    expect(() => applyConstraints({ ...bBatch, tokens: bBatch.tokens - 1 }, valid, "boltz2"))
      .toThrow(/batch\.tokens/);
    expect(() => applyConstraints({ ...bBatch, dense: bBatch.dense + 1 }, valid, "boltz2"))
      .toThrow(/batch\.dense/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: -1, atomNames: ["C1"] }],
    }, valid, "boltz2")).toThrow(/ligandSpan/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: bBatch.asymId.length, atomNames: ["C1"] }],
    }, valid, "boltz2")).toThrow(/ligandSpan/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: "bad",
    }, valid, "boltz2")).toThrow(/ligandSpans must be an array/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: 0, count: 1, atomNames: ["C1", "C2"] }],
    }, valid, "boltz2")).toThrow(/does not match count/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: 0, count: 2 }],
    }, valid, "boltz2")).toThrow(/missing atomNames/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: 0, count: bBatch.asymId.length + 1, atomNames: [] }],
    }, valid, "boltz2")).toThrow(/out of range/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: 0, atomNames: "C1" }],
    }, valid, "boltz2")).toThrow(/atomNames must be an array/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: 0, count: 2, atomNames: ["C1"] }],
    }, valid, "boltz2")).toThrow(/does not match count/);
    const sparseNames = [];
    sparseNames[1] = "C2";
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: 0, count: 2, atomNames: sparseNames }],
    }, valid, "boltz2")).toThrow(/non-empty string/);
    expect(() => applyConstraints({
      ...bBatch,
      ligandSpans: [{ from: 0, count: 1, atomNames: ["C1"] }],
    }, valid, "boltz2")).toThrow(/live ligand chain/);
    // Build a batch with a 2-atom ligand chain (asymId=3, residueIndex=1) + another ligand residue (residueIndex=2) + pad.
    const ligAsym = Int32Array.from([...bBatch.asymId.subarray(0, 4), 3, 3, 3, 0]);
    const ligRes = Int32Array.from([...bBatch.residueIndex.subarray(0, 4), 1, 1, 2, 0]);
    const ligMask = new Float32Array(8 * bBatch.dense);
    ligMask.set(bBatch.refMask.subarray(0, 4 * bBatch.dense), 0);
    ligMask[4 * bBatch.dense] = 1;
    ligMask[5 * bBatch.dense] = 1;
    ligMask[6 * bBatch.dense] = 1;
    const ligBatch = { ...bBatch, tokens: 8, asymId: ligAsym, residueIndex: ligRes, refMask: ligMask };
    expect(() => applyConstraints({
      ...ligBatch,
      ligandSpans: [{ from: 4, count: 2, atomNames: ["C1", "C2"] }, { from: 5, count: 1, atomNames: ["C3"] }],
    }, valid, "boltz2")).toThrow(/overlapping ligandSpan/);
    expect(() => applyConstraints({
      ...ligBatch,
      ligandSpans: [{ from: 5, count: 2, atomNames: ["C2", "C3"] }],
    }, valid, "boltz2")).toThrow(/crosses chain or residue boundary/);
    expect(() => applyConstraints({
      ...ligBatch,
      ligandSpans: [{ from: 6, count: 2, atomNames: ["C3", "C4"] }],
    }, valid, "boltz2")).toThrow(/crosses chain or residue boundary/);
    // Valid one-token ligand span (no atomNames) and valid atomised ligand span both pass.
    applyConstraints({
      ...ligBatch,
      ligandSpans: [{ from: 4, count: 2, atomNames: ["C1", "C2"] }, { from: 6, count: 1 }],
    }, valid, "boltz2");
    // Non-finite or sparse refMask entry must throw instead of silently treating NaN as a live token.
    const nanMask = new Float32Array(bBatch.refMask);
    nanMask[nanMask.length - 1] = Number.NaN;
    expect(() => applyConstraints({ ...bBatch, refMask: nanMask }, valid, "boltz2")).toThrow(/refMask/);
    const sparseMask = Array.from(bBatch.refMask);
    delete sparseMask[sparseMask.length - 1];
    expect(() => applyConstraints({ ...bBatch, refMask: sparseMask }, valid, "boltz2")).toThrow(/refMask/);
    const badLiveAsym = Int32Array.from(bBatch.asymId);
    badLiveAsym[0] = 0;
    expect(() => applyConstraints({ ...bBatch, asymId: badLiveAsym }, valid, "boltz2")).toThrow(/invalid asymId/);
    for (const coerced of ["1", true]) {
      const coercedAsym = Array.from(bBatch.asymId);
      coercedAsym[0] = coerced;
      expect(() => applyConstraints({ ...bBatch, asymId: coercedAsym }, valid, "boltz2")).toThrow(/invalid asymId/);
    }
    const badLiveRes = Array.from(bBatch.residueIndex);
    badLiveRes[0] = 1.5;
    expect(() => applyConstraints({ ...bBatch, residueIndex: badLiveRes }, valid, "boltz2")).toThrow(/invalid residueIndex/);
    const cBatch = paddedBatch(CHAI1);
    for (const badRes of [1.5, "1", 0]) {
      expect(() => applyConstraints(cBatch, [
        { kind: "contact", token1: { asym: 0, residue: badRes }, token2: { asym: 1, residue: 1 }, maxDistance: 6 },
      ], "chai1")).toThrow(/standard residues only/);
    }
    expect(() => applyConstraints({
      ...bBatch,
      refMask: new Float32Array(bBatch.refMask.length - 1),
    }, valid, "boltz2")).toThrow(/refMask/);
    expect(() => applyConstraints({
      ...bBatch,
      residueIndex: bBatch.residueIndex.subarray(0, bBatch.asymId.length - 1),
    }, valid, "boltz2")).toThrow(/residueIndex/);
  });

  it("validates boltz2ContactTable classes, square shape, threshold bounds, and weight shapes", () => {
    const w = boltzWeights(2);
    // Padding (< 0) and standard classes (0..4) remain valid on a square 2x2 plane.
    const ok = boltz2ContactTable(
      Int32Array.from([-1, CONTACT_CLASSES.UNSPECIFIED, CONTACT_CLASSES.UNSELECTED, CONTACT_CLASSES.CONTACT]),
      Float32Array.from([0, 0, 0, 6]),
      w,
    );
    expect(ok.entries).toBe(4);
    expect(Array.from(ok.table.subarray(0, 2))).toEqual([0, 0]);

    // Non-square pair plane must throw.
    expect(() => boltz2ContactTable(
      Int32Array.from([CONTACT_CLASSES.UNSELECTED, CONTACT_CLASSES.CONTACT]),
      Float32Array.from([0, 6]),
      w,
    )).toThrow(/square/);

    // Invalid class < -1, > 4, or non-integer class must throw instead of silently encoding a bad one-hot.
    expect(() => boltz2ContactTable(Int32Array.from([-2]), Float32Array.from([0]), w)).toThrow(/contact class/);
    expect(() => boltz2ContactTable(Int32Array.from([5]), Float32Array.from([6]), w)).toThrow(/contact class/);
    expect(() => boltz2ContactTable([2.5], Float32Array.from([6]), w)).toThrow(/contact class/);
    expect(() => boltz2ContactTable([Number.NaN], Float32Array.from([6]), w)).toThrow(/contact class/);

    // Short threshold or non-finite/non-positive/underflowing threshold for active restraint classes must throw.
    expect(() => boltz2ContactTable(
      Int32Array.from([CONTACT_CLASSES.UNSELECTED, CONTACT_CLASSES.UNSELECTED, CONTACT_CLASSES.UNSELECTED, CONTACT_CLASSES.CONTACT]),
      Float32Array.from([0]),
      w,
    )).toThrow(/threshold/);
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, 0, -2, 1e-46]) {
      expect(() => boltz2ContactTable(
        Int32Array.from([CONTACT_CLASSES.CONTACT]),
        [bad],
        w,
      )).toThrow(/threshold/);
    }

    // Mismatched, empty (C === 0), sparse, or non-finite encoder weights must throw.
    expect(() => boltz2ContactTable(
      Int32Array.from([CONTACT_CLASSES.CONTACT]),
      Float32Array.from([6]),
      { ...w, encoderWeights: new Float32Array(4) },
    )).toThrow(/encoderWeights/);
    expect(() => boltz2ContactTable(
      Int32Array.from([CONTACT_CLASSES.CONTACT]),
      Float32Array.from([6]),
      boltzWeights(0),
    )).toThrow(/channel width C/);
    const sparseBias = [0.1, 0.2];
    delete sparseBias[0];
    expect(() => boltz2ContactTable(
      Int32Array.from([CONTACT_CLASSES.CONTACT]),
      Float32Array.from([6]),
      { ...w, fourierBias: sparseBias },
    )).toThrow(/finite number/);
    expect(() => boltz2ContactTable(
      Int32Array.from([CONTACT_CLASSES.CONTACT]),
      Float32Array.from([6]),
      { ...w, unspecified: Float32Array.from([1, Number.NaN]) },
    )).toThrow(/finite number/);
  });

  it("validates chai1RestraintTable lengths, square shape, weight stride, and distance bounds", () => {
    expect(() => chai1RestraintTable(
      Float32Array.from([-1, 8]),
      Float32Array.from([-1]),
      new Float32Array(14 * 2),
    )).toThrow(/length mismatch/);
    expect(() => chai1RestraintTable(
      Float32Array.from([-1, 8]),
      Float32Array.from([-1, -1]),
      new Float32Array(14 * 2),
    )).toThrow(/square/);
    expect(() => chai1RestraintTable(
      Float32Array.from([-1]),
      Float32Array.from([-1]),
      new Float32Array(15),
    )).toThrow(/positive multiple of 14/);
    expect(() => chai1RestraintTable(
      Float32Array.from([-1]),
      Float32Array.from([-1]),
      new Float32Array(0),
    )).toThrow(/positive multiple of 14/);
    const sparseW = new Array(14).fill(0.1);
    delete sparseW[3];
    expect(() => chai1RestraintTable(
      Float32Array.from([-1]),
      Float32Array.from([-1]),
      sparseW,
    )).toThrow(/finite number/);
    const nanW = new Float32Array(14).fill(0.1);
    nanW[5] = Number.POSITIVE_INFINITY;
    expect(() => chai1RestraintTable(
      Float32Array.from([-1]),
      Float32Array.from([-1]),
      nanW,
    )).toThrow(/finite number/);
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, 0, -2, 1e-46]) {
      expect(() => chai1RestraintTable(
        [bad],
        Float32Array.from([-1]),
        new Float32Array(14 * 2),
      )).toThrow(/finite positive float32/);
    }
    const ok = chai1RestraintTable(
      Float32Array.from([-1, 8, -1, -1]),
      Float32Array.from([-1, -1, 10, -1]),
      new Float32Array(14 * 2).fill(0.1),
    );
    expect(ok.entries).toBe(3);
  });
});
