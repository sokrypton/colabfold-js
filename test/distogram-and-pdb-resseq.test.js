import test from "node:test";
import assert from "node:assert/strict";
import { binEdges } from "../shared/af3/trunk/distogram-bins.js";
import { binEdges as webglBinEdges } from "../webgl/af3/trunk/trunk.js";
import { pdbSlots, toPdb } from "../shared/af3/structure/pdb.js";
import { startFromPdb } from "../shared/af3/structure/warm-start.js";

test("OpenDDE 96-bin distogram edges span [2.25, 25.75] A with 24 bins <= 8.0 A", () => {
  for (const fn of [binEdges, webglBinEdges]) {
    const edges96 = fn(96);
    assert.equal(edges96.length, 95);
    assert.ok(Math.abs(edges96[0] - 2.25) < 1e-6);
    assert.ok(Math.abs(edges96[23] - 8.0) < 1e-6);
    assert.ok(Math.abs(edges96[94] - 25.75) < 1e-6);
    const count8A = Array.from(edges96).filter((e) => e <= 8.0).length;
    assert.equal(count8A, 24);

    // AF3 64-bin edges unchanged.
    const edges64 = fn(64);
    assert.equal(edges64.length, 63);
    assert.ok(Math.abs(edges64[0] - 2.3125) < 1e-6);
    assert.ok(Math.abs(edges64[62] - 21.6875) < 1e-6);
  }
});

function makeAtomNameChars(names) {
  // 4-char ASCII encoded as 64-class indices (code - 32) or raw char codes? Check pdb.js!
  const out = new Int32Array(names.length * 4);
  for (let i = 0; i < names.length; i += 1) {
    const name = names[i].padEnd(4, " ");
    for (let j = 0; j < 4; j += 1) out[i * 4 + j] = name.charCodeAt(j) - 32;
  }
  return out;
}

test("pdbSlots and startFromPdb preserve 5-digit residue numbers (>= 10000)", () => {
  const tokens = 2;
  const dense = 4;
  const names = ["N", "CA", "C", "O", "N", "CA", "C", "O"];
  const batch = {
    tokens,
    dense,
    sequence: "GG",
    predDenseAtomMask: new Uint8Array([1, 1, 1, 1, 1, 1, 1, 1]),
    refAtomNameChars: makeAtomNameChars(names),
    refElement: new Uint8Array([7, 6, 6, 8, 7, 6, 6, 8]),
    features: {
      asymId: new Int32Array([0, 0]),
      residueIndex: new Int32Array([10000, 10001]),
      aatype: new Int32Array([7, 7]),
      isProtein: new Uint8Array([1, 1]),
      isDna: new Uint8Array([0, 0]),
      isRna: new Uint8Array([0, 0]),
      isLigand: new Uint8Array([0, 0]),
    },
    bonds: [],
  };
  const slots = pdbSlots(batch);
  const resSeqs = [...new Set(slots.map((s) => s.resSeq))];
  assert.deepEqual(resSeqs, [10000, 10001]);

  const coords = new Float32Array(tokens * dense * 3);
  for (let i = 0; i < coords.length; i += 1) coords[i] = (i + 1) * 0.5;
  const pdb = toPdb(batch, coords);
  const warm = startFromPdb(batch, pdb);
  assert.equal(warm.copied, 8);
  assert.equal(warm.placed, 0);
  assert.ok(Math.abs(warm.positions[12] - coords[12]) < 1e-3);
});
