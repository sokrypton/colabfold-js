import test from "node:test";
import assert from "node:assert/strict";
import { alignToReference, designedDrift } from "../cpu/design/align.js";
import { coordinateAtoms } from "../shared/heads/superpose-pdb.js";

const fmt = (value) => value.toFixed(3).padStart(8);

function residue(chain, number, x, y = 0, z = 0) {
  const tag = `ALA ${chain}${String(number).padStart(4)}    `;
  return [
    `ATOM      1  N   ${tag}${fmt(x - 1)}${fmt(y)}${fmt(z)}  1.00  0.00           N`,
    `ATOM      2  CA  ${tag}${fmt(x)}${fmt(y)}${fmt(z)}  1.00 42.00           C`,
    `ATOM      3  C   ${tag}${fmt(x + 1)}${fmt(y)}${fmt(z)}  1.00  0.00           C`,
    `ATOM      4  O   ${tag}${fmt(x + 2)}${fmt(y)}${fmt(z)}  1.00  0.00           O`,
  ].join("\n");
}

function nucleicStrand(chain, n, shift = [0, 0, 0], turn = 0) {
  return Array.from({ length: n }, (_, i) => {
    let p = [i * 5.5 + shift[0], (i % 3) * 1.9 + shift[1], (i % 2) * 2.3 + shift[2]];
    const [c, s] = [Math.cos(turn), Math.sin(turn)];
    p = [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
    return `ATOM  ${String(i + 1).padStart(5)}  C4'   A ${chain}${String(i + 1).padStart(4)}    `
      + p.map(fmt).join("") + "  1.00  0.00           C";
  }).join("\n");
}

function samLigand(chain, x, y = 3, z = 0) {
  return [
    `HETATM   90  CA  SAM ${chain}   1    ${fmt(x)}${fmt(y)}${fmt(z)}  1.00 80.00           C`,
    `HETATM   91  SD  SAM ${chain}   1    ${fmt(x + 1.8)}${fmt(y)}${fmt(z)}  1.00 80.00           S`,
  ].join("\n");
}

const pdb = (...blocks) => `${blocks.join("\n")}\nEND\n`;

test("alignToReference leaves pdb unchanged when target polymer CA counts differ (including 4 vs 2)", () => {
  const ref = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("A", 3, 8, 0, 1),
    residue("B", 1, 50, 0, 0),
    residue("B", 2, 54, 1, 0),
    residue("B", 3, 58, 0, 1),
    residue("B", 4, 62, 2, 0),
  );
  // Cycle lost 1 target residue (4 -> 3) and was translated by +100 in Y.
  const missingOne = pdb(
    residue("A", 1, 0, 100, 0),
    residue("A", 2, 4, 101, 0),
    residue("A", 3, 8, 100, 1),
    residue("B", 1, 50, 100, 0),
    residue("B", 2, 54, 101, 0),
    residue("B", 3, 58, 100, 1),
  );
  assert.equal(alignToReference(missingOne, ref, "A"), missingOne);
  assert.throws(() => designedDrift(ref, missingOne, "A"), /target has 4 residues/);

  // Cycle lost 2 target residues (4 -> 2): must NOT fall back to fitting on A + B or A alone.
  const missingTwo = pdb(
    residue("A", 1, 0, 100, 0),
    residue("A", 2, 4, 101, 0),
    residue("A", 3, 8, 100, 1),
    residue("B", 1, 50, 100, 0),
    residue("B", 2, 54, 101, 0),
  );
  assert.equal(alignToReference(missingTwo, ref, "A"), missingTwo);
  assert.equal(alignToReference(ref, missingTwo, "A"), ref);
  assert.throws(() => designedDrift(ref, missingTwo, "A"), /target has 4 residues/);
  assert.throws(() => designedDrift(missingTwo, ref, "A"), /target has 2 residues/);
});

test("alignToReference and designedDrift reject mismatched target chain layouts with equal CA counts", () => {
  const ref = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 2, 0),
    residue("A", 3, 8, 0, 2),
    residue("B", 1, 30, 0, 0),
    residue("B", 2, 34, 1, 0),
    residue("C", 1, 40, 0, 0),
    residue("C", 2, 44, 1, 0),
  );
  // Same total target CA count (4), but B has 3 and C has 1.
  const shiftedChains = pdb(
    residue("A", 1, 0, 50, 0),
    residue("A", 2, 4, 52, 0),
    residue("A", 3, 8, 50, 2),
    residue("B", 1, 30, 50, 0),
    residue("B", 2, 34, 51, 0),
    residue("B", 3, 38, 52, 0),
    residue("C", 1, 40, 50, 0),
  );
  assert.equal(alignToReference(shiftedChains, ref, "A"), shiftedChains);
  assert.throws(() => designedDrift(ref, shiftedChains, "A"), /target chains do not match/);
});

test("alignToReference leaves monomer unchanged when polymer CA counts differ", () => {
  const ref = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("A", 3, 8, 0, 1),
    residue("A", 4, 12, 2, 0),
  );
  const shorter = pdb(
    residue("A", 1, 0, 50, 0),
    residue("A", 2, 4, 51, 0),
    residue("A", 3, 8, 50, 1),
  );
  assert.equal(alignToReference(shorter, ref, "A"), shorter);
});

test("designedDrift ignores HETATM CA atoms on other chains and on the designed chain itself", () => {
  // Designed nucleic acid strand A + SAM ligand carrying HETATM CA on both chain A and chain B.
  const before = pdb(nucleicStrand("A", 8, [0, 0, 0], 0), samLigand("A", 5, 5, 0), samLigand("B", 10, 5, 0));
  const rigidMoved = pdb(nucleicStrand("A", 8, [25, -10, 4], 0.9), samLigand("A", 30, -5, 4), samLigand("B", 35, -5, 4));
  const drift = designedDrift(before, rigidMoved, "A");
  assert.ok(drift < 1e-2, `expected rigid nucleic strand + HETATM CA ligand drift ~0, got ${drift}`);
});

test("alignToReference and designedDrift fall back to designed chain alone when both sides have <3 target CAs", () => {
  // Chain B has only 2 polymer residues, so neither side has a >=3-CA target.
  const before = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 2, 0),
    residue("A", 3, 8, 0, 2),
    residue("A", 4, 12, 3, 1),
    residue("B", 1, 30, 0, 0),
    residue("B", 2, 34, 0, 0),
  );
  // Rigid chain A shifted +20 in X, while the 2-residue B sits far away: fitting must use A alone,
  // not A+B, so aligned A matches reference A exactly.
  const moved = pdb(
    residue("A", 1, 20, 0, 0),
    residue("A", 2, 24, 2, 0),
    residue("A", 3, 28, 0, 2),
    residue("A", 4, 32, 3, 1),
    residue("B", 1, 80, 10, 0),
    residue("B", 2, 84, 10, 0),
  );
  const aligned = coordinateAtoms(alignToReference(moved, before, "A"));
  const fixed = coordinateAtoms(before);
  for (let i = 0; i < aligned.names.length; i += 1) {
    if (aligned.chains[i] !== "A" || aligned.names[i] !== "CA") continue;
    const p = aligned.points[i];
    const q = fixed.points[i];
    const d = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    assert.ok(d < 1e-2, `expected aligned A CA to match reference (got ${d} A)`);
  }
  const drift = designedDrift(before, moved, "A");
  assert.ok(drift < 1e-2, `expected monomer fallback drift ~0 for <3-CA target, got ${drift}`);
});

test("designedDrift supports an array of designed chains", () => {
  const before = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("A", 3, 8, 0, 1),
    residue("D", 1, 0, 10, 0),
    residue("D", 2, 4, 11, 0),
    residue("D", 3, 8, 10, 1),
    residue("B", 1, 50, 0, 0),
    residue("B", 2, 54, 2, 0),
    residue("B", 3, 58, 0, 2),
  );
  // Target B moved +10 in X; designed chains A and D moved +10 in X and slid +5 in Y relative to B.
  const slid = pdb(
    residue("A", 1, 10, 5, 0),
    residue("A", 2, 14, 6, 0),
    residue("A", 3, 18, 5, 1),
    residue("D", 1, 10, 15, 0),
    residue("D", 2, 14, 16, 0),
    residue("D", 3, 18, 15, 1),
    residue("B", 1, 60, 0, 0),
    residue("B", 2, 64, 2, 0),
    residue("B", 3, 68, 0, 2),
  );
  const drift = designedDrift(before, slid, ["A", "D"]);
  assert.ok(Math.abs(drift - 5) < 1e-2, `expected 5 A slide for designed=["A","D"], got ${drift}`);
});

test("alignToReference and designedDrift agree on nucleic-acid monomers and nucleic-acid targets (ignoring HETATM C4')", () => {
  // 1. Nucleic-acid monomer: alignToReference must superpose on C4' just as designedDrift does.
  const strandBefore = pdb(nucleicStrand("A", 8, [0, 0, 0], 0));
  const strandMoved = pdb(nucleicStrand("A", 8, [25, -10, 4], 0.9));
  const alignedStrand = coordinateAtoms(alignToReference(strandMoved, strandBefore, "A"));
  const fixedStrand = coordinateAtoms(strandBefore);
  for (let i = 0; i < alignedStrand.names.length; i += 1) {
    const p = alignedStrand.points[i];
    const q = fixedStrand.points[i];
    const d = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    assert.ok(d < 1e-2, `expected aligned nucleic monomer C4' to match reference (got ${d} A)`);
  }

  // 2. Protein binder A against nucleic-acid target B (+ HETATM C4' cofactor on chain L):
  //    must fit on B's polymer C4' anchors, not fall back to A or include HETATM C4'.
  const hetRibose = `HETATM   99  C4' ATP L   1    ${fmt(200)}${fmt(200)}${fmt(200)}  1.00  0.00           C`;
  const complexBefore = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("A", 3, 8, 0, 1),
    residue("A", 4, 12, 2, 0),
    nucleicStrand("B", 5, [40, 0, 0], 0),
    hetRibose,
  );
  // Binder A slid +10 A in X relative to fixed nucleic target B; entire complex also shifted +30 in Y.
  const complexSlid = pdb(
    residue("A", 1, 10, 30, 0),
    residue("A", 2, 14, 31, 0),
    residue("A", 3, 18, 30, 1),
    residue("A", 4, 22, 32, 0),
    nucleicStrand("B", 5, [40, 30, 0], 0),
    `HETATM   99  C4' ATP L   1    ${fmt(-150)}${fmt(50)}${fmt(0)}  1.00  0.00           C`,
  );
  const drift = designedDrift(complexBefore, complexSlid, "A");
  assert.ok(Math.abs(drift - 10) < 1e-2, `expected 10 A binder slide against C4' target, got ${drift}`);
  const alignedComplex = coordinateAtoms(alignToReference(complexSlid, complexBefore, "A"));
  const fixedComplex = coordinateAtoms(complexBefore);
  for (let i = 0; i < alignedComplex.names.length; i += 1) {
    if (alignedComplex.chains[i] !== "B" || alignedComplex.names[i] !== "C4'") continue;
    const p = alignedComplex.points[i];
    const q = fixedComplex.points[i];
    const d = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    assert.ok(d < 1e-2, `expected nucleic target B C4' to stay fixed after alignment (got ${d} A)`);
  }
});

test("designedDrift rejects mismatched designed chain layouts, swapped order, and CA vs C4' anchor mismatches", () => {
  // 1. Target mode: same total designed anchor count (6), but A:2,D:4 vs A:3,D:3.
  const prevTarget = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("D", 1, 0, 10, 0),
    residue("D", 2, 4, 11, 0),
    residue("D", 3, 8, 10, 1),
    residue("D", 4, 12, 12, 0),
    residue("B", 1, 50, 0, 0),
    residue("B", 2, 54, 2, 0),
    residue("B", 3, 58, 0, 2),
  );
  const nextTarget = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("A", 3, 8, 0, 1),
    residue("D", 1, 0, 10, 0),
    residue("D", 2, 4, 11, 0),
    residue("D", 3, 8, 10, 1),
    residue("B", 1, 50, 0, 0),
    residue("B", 2, 54, 2, 0),
    residue("B", 3, 58, 0, 2),
  );
  assert.throws(() => designedDrift(prevTarget, nextTarget, ["A", "D"]), /designed chains A,D do not match/);

  // 2. Monomer mode: swapped chain order (A then D vs D then A).
  const ad = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("A", 3, 8, 0, 1),
    residue("D", 1, 0, 10, 0),
    residue("D", 2, 4, 11, 0),
    residue("D", 3, 8, 10, 1),
  );
  const da = pdb(
    residue("D", 1, 0, 10, 0),
    residue("D", 2, 4, 11, 0),
    residue("D", 3, 8, 10, 1),
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("A", 3, 8, 0, 1),
  );
  assert.equal(alignToReference(da, ad, ["A", "D"]), da);
  assert.throws(() => designedDrift(ad, da, ["A", "D"]), /designed chains A,D do not match/);

  // 3. Same chain letter and count, but CA vs C4' anchor kind mismatch.
  const protA = pdb(residue("A", 1, 0, 0, 0), residue("A", 2, 4, 1, 0), residue("A", 3, 8, 0, 1));
  const naA = pdb(nucleicStrand("A", 3, [0, 0, 0], 0));
  assert.equal(alignToReference(naA, protA, "A"), naA);
  assert.throws(() => designedDrift(protA, naA, "A"), /designed chains A do not match/);

  // 4. alignToReference with omitted / null / [] designed handles whole-complex alignment and mismatch refusal.
  assert.equal(alignToReference(da, ad), da);
  assert.equal(alignToReference(da, ad, null), da);
  assert.equal(alignToReference(da, ad, []), da);

  const adShifted = pdb(
    residue("A", 1, 20, 10, 0),
    residue("A", 2, 24, 11, 0),
    residue("A", 3, 28, 10, 1),
    residue("D", 1, 20, 20, 0),
    residue("D", 2, 24, 21, 0),
    residue("D", 3, 28, 20, 1),
  );
  const fixedAd = coordinateAtoms(ad);
  for (const opt of [undefined, null, []]) {
    const alignedWhole = coordinateAtoms(alignToReference(adShifted, ad, opt));
    for (let i = 0; i < alignedWhole.names.length; i += 1) {
      if (alignedWhole.names[i] !== "CA") continue;
      const p = alignedWhole.points[i];
      const q = fixedAd.points[i];
      assert.ok(Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) < 1e-2);
    }
  }

  // 5. designedDrift rejects null / undefined / empty designed chains cleanly.
  assert.throws(() => designedDrift(ad, adShifted, undefined), /requires at least one designed chain/);
  assert.throws(() => designedDrift(ad, adShifted, null), /requires at least one designed chain/);
  assert.throws(() => designedDrift(ad, adShifted, []), /requires at least one designed chain/);
});

test("alignToReference and designedDrift agree on 1-2 anchor monomers, 1-2 anchor binders on >=3-anchor targets, 2->1 target shrink, and crystal-numbered targets", () => {
  // 1. 1- and 2-anchor monomers: neither alignToReference nor designedDrift fits <3 points.
  for (const n of [1, 2]) {
    const prev = pdb(...Array.from({ length: n }, (_, i) => residue("A", i + 1, i * 4, 0, 0)));
    const next = pdb(...Array.from({ length: n }, (_, i) => residue("A", i + 1, 20 + i * 4, 5, 0)));
    assert.equal(alignToReference(next, prev, "A"), next);
    assert.throws(() => designedDrift(prev, next, "A"), /fewer than 3 residues to align/);
  }

  // 1b. Exact 3-anchor monomer succeeds in both functions AND returns non-zero RMSD on deformation.
  const mono3Prev = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 2, 0),
    residue("A", 3, 8, 0, 2),
  );
  const mono3Deformed = pdb(
    residue("A", 1, 20, 0, 0),
    residue("A", 2, 24, 5, 0),
    residue("A", 3, 28, 0, 2),
  );
  assert.notEqual(alignToReference(mono3Deformed, mono3Prev, "A"), mono3Deformed);
  const mono3Drift = designedDrift(mono3Prev, mono3Deformed, "A");
  assert.ok(mono3Drift > 0.5 && mono3Drift < 5, `expected positive RMSD for deformed 3-anchor monomer, got ${mono3Drift}`);

  // 1c. Missing designed chain (0 anchors in both cycles) is rejected by designedDrift.
  assert.throws(
    () => designedDrift(mono3Prev, mono3Deformed, "Z"),
    /chain Z has 0 residues in the cycle before and 0 in this one/,
  );

  // 2. 1- and 2-anchor designed peptides on a >=3-anchor target succeed in both functions.
  const targetPrev = [residue("B", 1, 40, 0, 0), residue("B", 2, 44, 2, 0), residue("B", 3, 48, 0, 2)];
  const targetNext = [residue("B", 1, 60, 0, 0), residue("B", 2, 64, 2, 0), residue("B", 3, 68, 0, 2)];
  const pep1Prev = pdb(residue("A", 1, 0, 0, 0), ...targetPrev);
  const pep1Slid = pdb(residue("A", 1, 20, 6, 0), ...targetNext);
  const pep1Drift = designedDrift(pep1Prev, pep1Slid, "A");
  assert.ok(Math.abs(pep1Drift - 6) < 1e-2, `expected 6 A slide for 1-residue peptide on 3-residue target, got ${pep1Drift}`);
  assert.notEqual(alignToReference(pep1Slid, pep1Prev, "A"), pep1Slid);

  const pepPrev = pdb(residue("A", 1, 0, 0, 0), residue("A", 2, 4, 1, 0), ...targetPrev);
  const pepSlid = pdb(residue("A", 1, 20, 6, 0), residue("A", 2, 24, 7, 0), ...targetNext);
  const pepDrift = designedDrift(pepPrev, pepSlid, "A");
  assert.ok(Math.abs(pepDrift - 6) < 1e-2, `expected 6 A slide for 2-residue peptide on 3-residue target, got ${pepDrift}`);
  const pepAligned = coordinateAtoms(alignToReference(pepSlid, pepPrev, "A"));
  assert.notEqual(alignToReference(pepSlid, pepPrev, "A"), pepSlid);
  const targetFixed = coordinateAtoms(pepPrev);
  for (let i = 0; i < pepAligned.names.length; i += 1) {
    if (pepAligned.chains[i] !== "B" || pepAligned.names[i] !== "CA") continue;
    const p = pepAligned.points[i];
    const q = targetFixed.points[i];
    assert.ok(Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) < 1e-2);
  }

  // 3. One-sided 2->1 and 2->0 target shrink and 2-anchor target chain mismatch must NOT silently fall back to designed.
  const designA = [
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 2, 0),
    residue("A", 3, 8, 0, 2),
    residue("A", 4, 12, 3, 1),
  ];
  const designAMoved = [
    residue("A", 1, 20, 0, 0),
    residue("A", 2, 24, 2, 0),
    residue("A", 3, 28, 0, 2),
    residue("A", 4, 32, 3, 1),
  ];
  const twoTarget = pdb(...designA, residue("B", 1, 30, 0, 0), residue("B", 2, 34, 0, 0));
  const oneTarget = pdb(...designAMoved, residue("B", 1, 50, 0, 0));
  const zeroTarget = pdb(...designAMoved);
  const wrongChainTarget = pdb(...designAMoved, residue("C", 1, 50, 0, 0), residue("C", 2, 54, 0, 0));
  assert.equal(alignToReference(oneTarget, twoTarget, "A"), oneTarget);
  assert.equal(alignToReference(zeroTarget, twoTarget, "A"), zeroTarget);
  assert.equal(alignToReference(wrongChainTarget, twoTarget, "A"), wrongChainTarget);
  assert.throws(() => designedDrift(twoTarget, oneTarget, "A"), /target has 2 residues/);
  assert.throws(() => designedDrift(twoTarget, zeroTarget, "A"), /target has 2 residues/);
  assert.throws(() => designedDrift(twoTarget, wrongChainTarget, "A"), /target chains do not match/);

  // 4. Crystal-numbered target (e.g. residues 18..20) vs 1-based refold (residues 1..3) still aligns cleanly.
  const crystal = pdb(
    residue("A", 1, 0, 0, 0),
    residue("A", 2, 4, 1, 0),
    residue("A", 3, 8, 0, 1),
    residue("B", 18, 40, 0, 0),
    residue("B", 19, 44, 2, 0),
    residue("B", 20, 48, 0, 2),
  );
  const refoldOneBased = pdb(
    residue("A", 1, 20, 0, 0),
    residue("A", 2, 24, 1, 0),
    residue("A", 3, 28, 0, 1),
    residue("B", 1, 60, 0, 0),
    residue("B", 2, 64, 2, 0),
    residue("B", 3, 68, 0, 2),
  );
  assert.ok(designedDrift(crystal, refoldOneBased, "A") < 1e-2);
});
