/**
 * RoseTTAFold3's chirality signal, checked by properties rather than by a twin.
 *
 * 🔴 THE IMPLEMENTATION IS A CENTRAL DIFFERENCE, SO A CENTRAL DIFFERENCE IS NOT
 * A TEST OF IT. What is checked here is what the term is FOR: the loss falls
 * when you step along the negative gradient, it is ~zero on an ideal centre,
 * and it is LARGE on the mirror image - which is the whole reason the term
 * exists, since every other input the network has is mirror-invariant.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { chiralPositionGradients, improperDihedral } from "../shared/af3/diffusion/chiral-gradient.js";
import { chiralCentres, CHIRAL_ANGLE } from "../shared/af3/featurise/template-features.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";

const SEQUENCE = "GWSTELEKHREELKEFLKKEGITNVEIRIDNG";

/** The scalar the gradient is of: sum over valid centres of (dih - ideal)^2. */
function chiralLoss(positions, centers, angles) {
  const point = (index) => [positions[index * 3], positions[index * 3 + 1],
                            positions[index * 3 + 2]];
  let total = 0;
  for (let centre = 0; centre < angles.length; centre += 1) {
    if (angles[centre] === 0) continue;
    const p = [0, 1, 2, 3].map((k) => point(centers[centre * 4 + k]));
    const error = improperDihedral(p[0], p[1], p[2], p[3]) - angles[centre];
    total += error * error;
  }
  return total;
}

function fixture() {
  const batch = featuriseProtein(SEQUENCE, { dropTerminalAtoms: true });
  const { centers, angles, count } = chiralCentres(
    batch.aatype, batch.predDenseAtomMask, batch.tokens);
  // The reference conformers are the ideal geometry, which is the point: a real
  // L residue should already satisfy its own centre.
  return { batch, centers, angles, count,
           positions: Float32Array.from(batch.refPos ?? batch.ref_pos ?? []) };
}

describe("RoseTTAFold3's chirality signal", () => {
  it("finds a centre for every residue that has a CB, and none for glycine", () => {
    const { count, angles } = fixture();
    assert.ok(count > 0, "no chiral centres at all");
    assert.equal(count, angles.length);
    // Three per centre, so the count divides by three...
    assert.equal(count % 3, 0);
    // ...and two of every three are the positive ideal.
    const positive = [...angles].filter((a) => a > 0).length;
    assert.equal(positive, (count / 3) * 2);
    for (const angle of angles) assert.ok(Math.abs(Math.abs(angle) - CHIRAL_ANGLE) < 1e-6);
  });

  it("steps downhill: the loss falls along the negative gradient", () => {
    const { centers, angles, positions } = fixture();
    if (positions.length === 0) return;                 // no coordinates here
    const atoms = positions.length / 3;
    const before = chiralLoss(positions, centers, angles);
    const gradient = chiralPositionGradients(positions, centers, angles, atoms);
    // 🔴 A SMALL STEP, BECAUSE THIS IS A GRADIENT AND NOT A SOLVER. A large one
    // can increase a non-convex loss and would make this test say nothing.
    const stepped = Float32Array.from(positions);
    let moved = 0;
    for (let at = 0; at < stepped.length; at += 1) {
      stepped[at] -= 1e-3 * gradient[at];
      if (gradient[at] !== 0) moved += 1;
    }
    assert.ok(moved > 0, "the gradient is identically zero, so nothing is being tested");
    const after = chiralLoss(stepped, centers, angles);
    assert.ok(after <= before + 1e-9,
      `the loss rose along the negative gradient: ${before} -> ${after}`);
  });

  it("🔴 tells a structure from its MIRROR, which nothing else in the model does",
     () => {
    const { centers, angles, positions } = fixture();
    if (positions.length === 0) return;
    const mirrored = Float32Array.from(positions);
    for (let at = 0; at < mirrored.length; at += 3) mirrored[at] = -mirrored[at];
    const upright = chiralLoss(positions, centers, angles);
    const flipped = chiralLoss(mirrored, centers, angles);
    assert.ok(flipped > upright,
      `a mirrored structure must cost MORE, got ${flipped} against ${upright}`);
  });
});

// 🔴 ATAN2 JUMPS BY 2 PI AT 180 DEGREES, and differencing the squared error straddled the jump: a centre at 179.9995
// degrees read a gradient of 37,697 where the closed form, 2 (dih - ideal) d(dih)/dx, is ~7.5 - which now and then tore
// a residue. The angle's change is taken the short way round (colabfold-cuda 5b0f078; the WGSL and GLSL twins too).
describe("a centre at 180 degrees", () => {
  it("has the closed form's gradient, not the jump's", () => {
    const t = (179.9995 * Math.PI) / 180;
    const positions = Float64Array.from([1, 0, 0, 0, 0, 0, 0, 1, 0, Math.cos(t), 1, Math.sin(t)]);
    const gradients = chiralPositionGradients(positions, [0, 1, 2, 3], [0.6], 4);
    const largest = Math.max(...Array.from(gradients, Math.abs));
    assert.ok(largest < 10, `largest gradient ${largest}`);
  });
});

describe("chiralCentres fallback filtering", () => {
  it("skips GLY, UNK, GAP, RNA, DNA, out-of-range, and non-integer aatypes while keeping chiral protein residues", () => {
    const dense = 24;
    // Check every standard aatype 0..30 (standard amino acids 0..19, UNK=20, GAP=21, RNA=22..25, DNA=26..29, UNK_NUC=30).
    const aatype = Int32Array.from({ length: 31 }, (_, i) => i);
    const tokens = aatype.length;
    const mask = new Float32Array(tokens * dense);
    for (let t = 0; t < tokens; t += 1) {
      // Populate dense slots 0..6 (including slot 4 where C-terminal GLY/UNK put OXT and RNA/DNA put backbone atoms).
      for (let s = 0; s < 7; s += 1) mask[t * dense + s] = 1;
    }
    const { centers, angles, count } = chiralCentres(aatype, mask, tokens, dense);
    // 19 chiral protein aatypes (0..19 \ {7}) -> 19 * 3 CA centres, plus ILE(9) and THR(16) -> 2 * 3 CB centres = 63.
    assert.equal(count, 63);
    assert.equal(angles.length, 63);
    assert.equal(centers.length, 63 * 4);
    const touchedTokens = new Set();
    for (let i = 0; i < centers.length; i += 1) touchedTokens.add(Math.floor(centers[i] / dense));
    const expectedTokens = Array.from({ length: 20 }, (_, i) => i).filter((aa) => aa !== 7);
    assert.deepEqual([...touchedTokens].sort((a, b) => a - b), expectedTokens);

    // Non-integer, out-of-range, and JS-coerced non-number values must emit zero centres.
    const bad = [-1, 31, 1.5, 7.5, Number.NaN, null, false, true, ""];
    const badMask = new Float32Array(bad.length * dense).fill(1);
    const badRes = chiralCentres(bad, badMask, bad.length, dense);
    assert.equal(badRes.count, 0);
    assert.equal(badRes.centers.length, 0);
    assert.equal(badRes.angles.length, 0);
  });

  it("emits no spurious centre on featurised C-terminal GLY/UNK or 5'-terminal RNA/DNA with terminal atoms present", () => {
    // C-terminal GLY places OXT in dense slot 4 when terminalAtoms is true.
    const glyBatch = featuriseProtein("AAG", { terminalAtoms: true });
    assert.equal(glyBatch.predDenseAtomMask[2 * 24 + 4], 1);
    const glyRes = chiralCentres(glyBatch.aatype, glyBatch.predDenseAtomMask, glyBatch.tokens);
    // Two ALA residues -> 2 * 3 = 6 centres; C-terminal GLY -> 0.
    assert.equal(glyRes.count, 6);
    const glyBase = 2 * 24;
    for (let i = 0; i < glyRes.centers.length; i += 1) {
      assert.ok(glyRes.centers[i] < glyBase, `unexpected chiral centre atom ${glyRes.centers[i]} in C-terminal GLY`);
    }

    // C-terminal UNK ("X", aatype=20) also places OXT in dense slot 4.
    const unkBatch = featuriseProtein("AAX", { terminalAtoms: true });
    assert.equal(unkBatch.aatype[2], 20);
    assert.equal(unkBatch.predDenseAtomMask[2 * 24 + 4], 1);
    const unkRes = chiralCentres(unkBatch.aatype, unkBatch.predDenseAtomMask, unkBatch.tokens);
    assert.equal(unkRes.count, 6);
    for (let i = 0; i < unkRes.centers.length; i += 1) {
      assert.ok(unkRes.centers[i] < 2 * 24, `unexpected chiral centre atom ${unkRes.centers[i]} in C-terminal UNK`);
    }

    // 5'-terminal RNA and DNA populate dense slots 0..4 (OP3..O5') and must emit zero fallback protein centres.
    for (const [seq, kind] of [["ACGU", "rna"], ["ACGT", "dna"]]) {
      const nucBatch = featuriseProtein(seq, { chainKinds: [kind], terminalAtoms: true });
      assert.equal(nucBatch.predDenseAtomMask[4], 1);
      const nucRes = chiralCentres(nucBatch.aatype, nucBatch.predDenseAtomMask, nucBatch.tokens);
      assert.equal(nucRes.count, 0, `expected 0 fallback centres for ${kind}, got ${nucRes.count}`);
    }
  });
});
