import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  declaredBondLeaving,
  declaredLigandLeavingAtoms,
  glycanO1Leaving,
  leavingGroups,
} from "../shared/af3/featurise/declared-leaving.js";

function makeSugarLigand(residues = undefined, glycan = false) {
  const ligand = {
    code: "NAG",
    glycan,
    atoms: [
      { name: "C1", element: 6, leaving: false },
      { name: "O1", element: 8, leaving: true },
      { name: "C2", element: 6, leaving: false },
    ],
    bonds: [
      { from: 0, to: 1, order: 1 },
      { from: 0, to: 2, order: 1 },
    ],
  };
  if (residues !== undefined) ligand.residues = residues;
  return ligand;
}

function makeTwoLeavingLigand(residues = undefined) {
  const ligand = {
    code: "CAC",
    atoms: [
      { name: "AS", element: 33, leaving: false },
      { name: "O1", element: 8, leaving: true },
      { name: "O2", element: 8, leaving: true },
      { name: "C1", element: 6, leaving: false },
    ],
    bonds: [
      { from: 0, to: 1, order: 1 },
      { from: 0, to: 2, order: 1 },
      { from: 0, to: 3, order: 1 },
    ],
  };
  if (residues !== undefined) ligand.residues = residues;
  return ligand;
}

function makeDisaccharideLigand() {
  return {
    code: "NAG",
    atoms: [
      { name: "C1", element: 6, leaving: false },
      { name: "O1", element: 8, leaving: true },
      { name: "C2", element: 6, leaving: false },
      { name: "C1", element: 6, leaving: false },
      { name: "O1", element: 8, leaving: true },
      { name: "C2", element: 6, leaving: false },
    ],
    bonds: [
      { from: 0, to: 1, order: 1 },
      { from: 0, to: 2, order: 1 },
      { from: 3, to: 4, order: 1 },
      { from: 3, to: 5, order: 1 },
    ],
    residues: [
      { code: "NAG", from: 0, count: 3 },
      { code: "NAG", from: 3, count: 3 },
    ],
  };
}

describe("declared-leaving bounds", () => {
  it("ignores negative, non-integer, NaN, empty-string, and empty-chain polymer endpoints", () => {
    const bonds = [
      { from: { asym: -1, residue: 0, atom: "C" }, to: { asym: 0, residue: 1, atom: "N" } },
      { from: { asym: 0.5, residue: 0, atom: "C" }, to: { asym: 0, residue: 1, atom: "N" } },
      { from: { asym: NaN, residue: 0, atom: "C" }, to: { asym: 0, residue: 1, atom: "N" } },
      { from: { asym: "", residue: 4, atom: "C" }, to: { asym: 0, residue: 1, atom: "N" } },
      { from: { asym: 1, residue: 0, atom: "C" }, to: { asym: 0, residue: 1, atom: "N" } },
      { from: { asym: 2, residue: 1, atom: "P" }, to: { asym: 0, residue: 1, atom: "N" } },
    ];
    const res = declaredBondLeaving(["ACDE", "", ""], ["protein", "protein", "rna"], [], [], bonds);
    assert.deepEqual([...res.terminalDropped], []);

    // Valid C-terminal protein and 5' RNA endpoints still drop their terminal leaving atoms
    const valid = declaredBondLeaving(
      ["ACDE", "ACGU"],
      ["protein", "rna"],
      [],
      [],
      [
        { from: { asym: 0, residue: 4, atom: "C" }, to: { asym: 0, residue: 1, atom: "N" } },
        { from: { asym: 1, residue: 1, atom: "P" }, to: { asym: 1, residue: 4, atom: "O3'" } },
      ],
    );
    assert.deepEqual([...valid.terminalDropped].sort(), ["0:3", "1:0"]);
  });

  it("ignores non-integer, negative, and empty-string asym in ligand-only folds", () => {
    const badBonds = [
      { from: { asym: -1, residue: 1, atom: "C1" }, to: { asym: 0, residue: 1, atom: "C2" } },
      { from: { asym: 0.5, residue: 1, atom: "C1" }, to: { asym: 0, residue: 1, atom: "C2" } },
      { from: { asym: NaN, residue: 1, atom: "C1" }, to: { asym: 0, residue: 1, atom: "C2" } },
      { from: { asym: "", residue: 1, atom: "C1" }, to: { asym: 0, residue: 1, atom: "C2" } },
    ];
    const res = declaredBondLeaving([], [], [], [makeSugarLigand()], badBonds);
    assert.deepEqual(res.ligands[0].atoms.map((a) => a.name), ["C1", "O1", "C2"]);
    const unplaced = declaredLigandLeavingAtoms(0, [makeSugarLigand()], badBonds);
    assert.equal(unplaced[0].size, 0);
  });

  it("checks ligand residue bounds before dropping all leaving atoms when allOfBondedLigand is true", () => {
    for (const badResidue of [0, -1, 3, 1.5, NaN]) {
      const bonds = [{
        from: { asym: 0, residue: 1, atom: "ND2" },
        to: { asym: 1, residue: badResidue, atom: "C1" },
      }];
      const res = declaredBondLeaving(["ACDE"], ["protein"], [], [makeDisaccharideLigand()], bonds, true);
      assert.equal(res.ligands[0].atoms.length, 6, `allOfBondedLigand must ignore residue=${badResidue}`);
    }
    const emptyResidues = declaredBondLeaving(
      ["ACDE"],
      ["protein"],
      [],
      [makeSugarLigand([])],
      [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }],
      true,
    );
    assert.deepEqual(emptyResidues.ligands[0].atoms.map((a) => a.name), ["C1", "O1", "C2"]);

    // Valid residue on multi-part ligand still drops all leaving atoms when allOfBondedLigand is true
    const valid = declaredBondLeaving(
      ["ACDE"],
      ["protein"],
      [],
      [makeDisaccharideLigand()],
      [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 2, atom: "C1" } }],
      true,
    );
    assert.deepEqual(valid.ligands[0].atoms.map((a) => a.name), ["C1", "C2", "C1", "C2"]);
  });

  it("handles ligand.residues = null without throwing", () => {
    const bonds = [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }];
    const res = declaredBondLeaving(["ACDE"], ["protein"], [], [makeSugarLigand(null)], bonds);
    assert.deepEqual(res.ligands[0].atoms.map((a) => a.name), ["C1", "C2"]);
    const unplaced = declaredLigandLeavingAtoms(1, [makeSugarLigand(null)], bonds);
    assert.deepEqual([...unplaced[0]], [1]);
  });

  it("ignores non-integer/non-positive residue, non-string atom, nullish bond/end, and missing atom under allOfBondedLigand", () => {
    const badBonds = [
      null,
      undefined,
      { from: null, to: { asym: 1, residue: 1, atom: "C1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 0, atom: "C1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: -2, atom: "C1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1.5, atom: "C1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: NaN, atom: "C1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: 123 } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: {} } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "NO_SUCH_ATOM" } },
    ];
    // For single-part ligand, all malformed endpoints and missing atom name must leave all atoms intact even with allOfBondedLigand
    const allBad = badBonds.slice(0, 2).concat(badBonds.slice(3));
    const res = declaredBondLeaving(["ACDE"], ["protein"], [], [makeSugarLigand()], allBad, true);
    assert.deepEqual(res.ligands[0].atoms.map((a) => a.name), ["C1", "O1", "C2"]);
    const unplaced = declaredLigandLeavingAtoms(1, [makeSugarLigand()], allBad);
    assert.equal(unplaced[0].size, 0);

    // A bond with one null endpoint still processes its valid partner cleanly
    const partial = declaredBondLeaving(["ACDE"], ["protein"], [], [makeSugarLigand()], [badBonds[2]]);
    assert.deepEqual(partial.ligands[0].atoms.map((a) => a.name), ["C1", "C2"]);
  });

  it("normalizes single-part ligand residue numbers before counting bond multiplicity and preserves NUL in atom names", () => {
    const bonds = [
      { from: { asym: 0, residue: 1, atom: "SG" }, to: { asym: 1, residue: 1, atom: "AS" } },
      { from: { asym: 0, residue: 2, atom: "SG" }, to: { asym: 1, residue: 2, atom: "AS" } },
    ];
    const res = declaredBondLeaving(["CC"], ["protein"], [], [makeTwoLeavingLigand()], bonds);
    assert.deepEqual(res.ligands[0].atoms.map((a) => a.name), ["AS", "C1"]);
    const unplaced = declaredLigandLeavingAtoms(1, [makeTwoLeavingLigand()], bonds);
    assert.deepEqual([...unplaced[0]].sort((a, b) => a - b), [1, 2]);

    // Atom name containing NUL is not truncated by delimiter splitting
    const nulLigand = makeSugarLigand();
    nulLigand.atoms[0].name = "C\u00001";
    const nulRes = declaredBondLeaving(
      ["ACDE"],
      ["protein"],
      [],
      [nulLigand],
      [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C\u00001" } }],
    );
    assert.deepEqual(nulRes.ligands[0].atoms.map((a) => a.name), ["C\u00001", "C2"]);
  });

  it("validates glycanO1Leaving bond endpoints and clamps malformed residue part spans", () => {
    const badO1Bonds = [
      null,
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 0, atom: "O1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: -1, atom: "O1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1.5, atom: "O1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: NaN, atom: "O1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: "1", residue: 1, atom: "O1" } },
    ];
    // Invalid O1 endpoints must NOT protect a single-part glycan's O1 from being dropped
    const dropped = glycanO1Leaving(1, [makeSugarLigand(undefined, true)], badO1Bonds);
    assert.deepEqual(dropped[0].atoms.map((a) => a.name), ["C1", "C2"]);

    // A valid O1 endpoint protects the single-part glycan's O1
    const kept = glycanO1Leaving(
      1,
      [makeSugarLigand(undefined, true)],
      [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 5, atom: "O1" } }],
    );
    assert.deepEqual(kept[0].atoms.map((a) => a.name), ["C1", "O1", "C2"]);

    // Out-of-bounds residue part spans in glycanO1Leaving and withoutAtoms clamp safely
    const oob = makeSugarLigand([
      { code: "NAG", from: -2, count: 10, glycan: true },
      { code: "BAD", from: 1.5, count: 3, glycan: true },
      { code: "NEG", from: 0, count: -1, glycan: true },
    ]);
    const clamped = glycanO1Leaving(1, [oob], []);
    assert.deepEqual(clamped[0].atoms.map((a) => a.name), ["C1", "C2"]);
    assert.equal(clamped[0].residues[0].from, 0);
    assert.equal(clamped[0].residues[0].count, 2);
    assert.equal(clamped[0].residues[1].count, 0);
    assert.equal(clamped[0].residues[2].count, 0);

    // Multi-part glycan with partial O1 bonding keeps only the bonded part's O1 and handles nullish residues/bonds
    const disac = {
      code: "NAG",
      glycan: true,
      atoms: [
        { name: "C1", leaving: false }, { name: "O1", leaving: true }, { name: "C2", leaving: false },
        { name: "C1", leaving: false }, { name: "O1", leaving: true }, { name: "C2", leaving: false },
      ],
      residues: [
        { code: "NAG", from: 0, count: 3, glycan: true },
        { code: "NAG", from: 3, count: 3, glycan: true },
        null,
      ],
    };
    const partialDisac = glycanO1Leaving(
      1,
      [disac],
      [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "O1" } }],
    );
    assert.deepEqual(partialDisac[0].atoms.map((a) => a.name), ["C1", "O1", "C2", "C1", "C2"]);
    assert.equal(partialDisac[0].residues[0].count, 3);
    assert.equal(partialDisac[0].residues[1].from, 3);
    assert.equal(partialDisac[0].residues[1].count, 2);
    assert.equal(partialDisac[0].residues[2], null);

    // ligand.residues = null and missing/nullish ligand.bonds do not throw in glycanO1Leaving or withoutAtoms
    const noBondsSugar = {
      code: "NAG",
      glycan: true,
      atoms: [{ name: "C1", leaving: false }, { name: "O1", leaving: true }],
      residues: null,
    };
    const noBondsRes = glycanO1Leaving(1, [noBondsSugar], []);
    assert.deepEqual(noBondsRes[0].atoms.map((a) => a.name), ["C1"]);
    assert.deepEqual(noBondsRes[0].bonds, []);

    const nullBondEntry = { ...noBondsSugar, bonds: [null, { from: 0, to: 1, order: 1 }] };
    const nullBondRes = glycanO1Leaving(1, [nullBondEntry], []);
    assert.deepEqual(nullBondRes[0].atoms.map((a) => a.name), ["C1"]);
    assert.deepEqual(nullBondRes[0].bonds, []);
  });

  it("handles non-integer count, out-of-bounds/cross-part spans, self-loops, missing/nullish bonds, and modified terminals", () => {
    const lig = makeTwoLeavingLigand();
    assert.deepEqual(leavingGroups(lig, 0, lig.atoms.length, "AS", 0), []);
    assert.deepEqual(leavingGroups(lig, 0, lig.atoms.length, "AS", -1), []);
    assert.deepEqual(leavingGroups(lig, 0, lig.atoms.length, "AS", NaN), []);
    assert.deepEqual(leavingGroups(lig, 0, lig.atoms.length, "AS", 0.5), []);
    assert.deepEqual(leavingGroups(lig, 0, lig.atoms.length, "AS", 1.5), []);
    assert.deepEqual(leavingGroups(lig, 0, lig.atoms.length, "AS", "1"), []);
    assert.deepEqual(leavingGroups(lig, 0, lig.atoms.length, "AS", Infinity), []);
    assert.deepEqual(leavingGroups(lig, 0, lig.atoms.length, "AS", 2 ** 53), []);
    assert.deepEqual(leavingGroups(lig, -5, 20, "AS", 1), [1]);
    assert.deepEqual(leavingGroups(lig, 0.5, 4, "AS", 1), []);
    assert.deepEqual(leavingGroups(lig, 0, -2, "AS", 1), []);
    assert.deepEqual(leavingGroups(lig, 0, 2 ** 53, "AS", 1), []);
    assert.deepEqual(leavingGroups(lig, -(2 ** 53), 2 ** 53, "AS", 1), []);
    assert.deepEqual(leavingGroups(lig, 2 ** 53, 4, "AS", 1), []);
    assert.deepEqual(leavingGroups(lig, 1, Number.MAX_SAFE_INTEGER, "AS", 1), []);
    assert.deepEqual(leavingGroups(lig, Number.MAX_SAFE_INTEGER, 1, "AS", 1), []);
    assert.deepEqual(leavingGroups(lig, lig.atoms.length, 2, "AS", 1), []);
    assert.deepEqual(leavingGroups(null, 0, 1, "AS", 1), []);
    assert.deepEqual(leavingGroups({}, 0, 1, "AS", 1), []);
    assert.deepEqual(leavingGroups({ atoms: null }, 0, 1, "AS", 1), []);
    assert.deepEqual(leavingGroups({ atoms: lig.atoms }, 0, lig.atoms.length, "AS", 1), []);
    assert.deepEqual(leavingGroups({ atoms: lig.atoms, bonds: null }, 0, lig.atoms.length, "AS", 1), []);

    // Undefined, empty, or non-string centre must never match nullish or nameless atom slots.
    const nullAtomComp = {
      atoms: [null, { leaving: false }, { name: "", leaving: false }, { name: "O1", leaving: true }],
      bonds: [
        { from: 0, to: 3, order: 1 },
        { from: 1, to: 3, order: 1 },
        { from: 2, to: 3, order: 1 },
      ],
    };
    assert.deepEqual(leavingGroups(nullAtomComp, 0, 4, undefined, 1), []);
    assert.deepEqual(leavingGroups(nullAtomComp, 0, 4, "", 1), []);
    assert.deepEqual(leavingGroups(nullAtomComp, 0, 4, 123, 1), []);

    const badBondLig = {
      atoms: [
        { name: "AS", leaving: true },
        { name: "O1", leaving: true },
        { name: "O2", leaving: true },
      ],
      bonds: [
        null,
        undefined,
        { from: 0, to: 0, order: 1 }, // self-loop must not turn centre into its own leaving group
        { from: 0, to: 1, order: 1 },
        { from: 1, to: 2, order: 1 }, // transitive cross-part bond outside [0, 2) must not leak across parts
        { from: 0, to: 2, order: 1 }, // direct cross-part bond outside [0, 2) must not leak across parts
        { from: 0, to: 99, order: 1 },
        { from: -1, to: 0, order: 1 },
        { from: 0, to: 1.5, order: 1 },
      ],
    };
    assert.deepEqual(leavingGroups(badBondLig, 0, 2, "AS", 2), [1]);

    // withoutAtoms drops self-loops on surviving atoms when renumbering bonds.
    const selfLoopLig = {
      code: "SL",
      atoms: [
        { name: "C1", leaving: false },
        { name: "O1", leaving: true },
        { name: "C2", leaving: false },
      ],
      bonds: [
        { from: 0, to: 0, order: 1 },
        { from: 0, to: 1, order: 1 },
        { from: 0, to: 2, order: 1 },
        { from: 2, to: 2, order: 1 },
      ],
    };
    const selfLoopRes = declaredBondLeaving(
      ["A"], ["protein"], [null], [selfLoopLig, null],
      [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }],
    );
    assert.deepEqual(selfLoopRes.ligands[0].atoms.map((a) => a.name), ["C1", "C2"]);
    assert.deepEqual(selfLoopRes.ligands[0].bonds, [{ from: 0, to: 1, order: 1 }]);
    assert.equal(selfLoopRes.ligands[1], null);
    assert.equal(glycanO1Leaving(1, [null], [])[0], null);
    assert.equal(declaredLigandLeavingAtoms(1, [null], [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }])[0].size, 0);

    // Normal multi-part disaccharide through declaredBondLeaving(false) and declaredLigandLeavingAtoms:
    // bonding residue 2 at C1 drops only residue 2's O1, leaves residue 1 intact, and renumbers bonds/spans.
    const disac = makeDisaccharideLigand();
    const res2Bond = [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 2, atom: "C1" } }];
    const disacOut = declaredBondLeaving(["A"], ["protein"], [], [disac], res2Bond, false);
    assert.deepEqual(disacOut.ligands[0].atoms.map((a) => a.name), ["C1", "O1", "C2", "C1", "C2"]);
    assert.deepEqual(disacOut.ligands[0].residues, [
      { code: "NAG", from: 0, count: 3 },
      { code: "NAG", from: 3, count: 2 },
    ]);
    assert.deepEqual(disacOut.ligands[0].bonds, [
      { from: 0, to: 1, order: 1 },
      { from: 0, to: 2, order: 1 },
      { from: 3, to: 4, order: 1 },
    ]);
    assert.deepEqual([...declaredLigandLeavingAtoms(1, [disac], res2Bond)[0]], [4]);

    // Explicit 1-element ligand.residues normalizes residue numbering and null part entries do not throw
    const explicitOne = { ...makeTwoLeavingLigand(), residues: [{ code: "CAC", from: 0, count: 4 }] };
    const twoBonds = [
      { from: { asym: 0, residue: 1, atom: "SG" }, to: { asym: 1, residue: 1, atom: "AS" } },
      { from: { asym: 0, residue: 2, atom: "SG" }, to: { asym: 1, residue: 9, atom: "AS" } },
    ];
    const explicitRes = declaredBondLeaving(["CC"], ["protein"], [], [explicitOne], twoBonds);
    assert.deepEqual(explicitRes.ligands[0].atoms.map((a) => a.name), ["AS", "C1"]);

    const nullPartLig = { ...makeSugarLigand([null]) };
    const nullPartBonds = [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }];
    assert.equal(declaredBondLeaving(["ACDE"], ["protein"], [], [nullPartLig], nullPartBonds).ligands[0].atoms.length, 3);
    assert.equal(declaredLigandLeavingAtoms(1, [nullPartLig], nullPartBonds)[0].size, 0);

    // allOfBondedLigand on a multi-part ligand only triggers when the named atom exists in the named part
    const multiPart = {
      code: "MIX",
      atoms: [
        { name: "AS", leaving: false }, { name: "O1", leaving: true },
        { name: "C1", leaving: false }, { name: "O2", leaving: true },
      ],
      residues: [
        { code: "P1", from: 0, count: 2 },
        { code: "P2", from: 2, count: 2 },
      ],
    };
    const wrongPartBond = [{ from: { asym: 0, residue: 1, atom: "SG" }, to: { asym: 1, residue: 2, atom: "AS" } }];
    assert.equal(declaredBondLeaving(["A"], ["protein"], [], [multiPart], wrongPartBond, true).ligands[0].atoms.length, 4);
    const rightPartBond = [{ from: { asym: 0, residue: 1, atom: "SG" }, to: { asym: 1, residue: 1, atom: "AS" } }];
    const rightPartRes = declaredBondLeaving(["A"], ["protein"], [], [multiPart], rightPartBond, true);
    assert.deepEqual(rightPartRes.ligands[0].atoms.map((a) => a.name), ["AS", "C1"]);

    // Modified C-terminal protein residue drops OXT via leavingGroups
    const mod = {
      chain: 0,
      position: 2,
      atoms: [
        { name: "C", leaving: false },
        { name: "OXT", leaving: true },
      ],
      bonds: [{ from: 0, to: 1, order: 1 }],
    };
    const termRes = declaredBondLeaving(
      ["AA"],
      ["protein"],
      [mod],
      [],
      [{ from: { asym: 0, residue: 1, atom: "N" }, to: { asym: 0, residue: 2, atom: "C" } }],
    );
    assert.equal(termRes.terminalDropped.has("0:1"), true);

    // Missing/null ligand.atoms (with or without ligand.residues) and missing/null modification.atoms do not throw
    const noAtomsLig = { code: "NAG", glycan: true };
    const nullAtomsWithRes = { code: "NAG", atoms: null, residues: [{ from: 0, count: 3, glycan: true }] };
    const ligBond1 = [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }];
    for (const badLig of [noAtomsLig, { atoms: null }, nullAtomsWithRes]) {
      assert.equal(declaredBondLeaving(["A"], ["protein"], [], [badLig], ligBond1, false).ligands[0], badLig);
      assert.equal(declaredBondLeaving(["A"], ["protein"], [], [badLig], ligBond1, true).ligands[0], badLig);
      assert.equal(glycanO1Leaving(1, [badLig], [])[0], badLig);
      assert.equal(declaredLigandLeavingAtoms(1, [badLig], ligBond1)[0].size, 0);
    }
    const nullModAtomsRes = declaredBondLeaving(
      ["AA"],
      ["protein"],
      [{ chain: 0, position: 2, atoms: null }],
      [],
      [{ from: { asym: 0, residue: 1, atom: "N" }, to: { asym: 0, residue: 2, atom: "C" } }],
    );
    assert.equal(nullModAtomsRes.terminalDropped.size, 0);

    // Unsafe-integer bond asym / residue endpoints (2**53, 1e100) are ignored in all public callers
    const unsafeResidueBonds = [
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 2 ** 53, atom: "C1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1e100, atom: "C1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 2 ** 53, residue: 1, atom: "C1" } },
    ];
    const sugarForUnsafe = makeSugarLigand();
    assert.equal(declaredBondLeaving(["A"], ["protein"], [], [sugarForUnsafe], unsafeResidueBonds, false).ligands[0].atoms.length, 3);
    assert.equal(declaredBondLeaving(["A"], ["protein"], [], [sugarForUnsafe], unsafeResidueBonds, true).ligands[0].atoms.length, 3);
    assert.equal(declaredLigandLeavingAtoms(1, [sugarForUnsafe], unsafeResidueBonds)[0].size, 0);
    const unsafeO1Bonds = [
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 2 ** 53, atom: "O1" } },
      { from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 2 ** 53, residue: 1, atom: "O1" } },
    ];
    const unsafeO1Out = glycanO1Leaving(1, [{ ...sugarForUnsafe, glycan: true }], unsafeO1Bonds);
    assert.deepEqual(unsafeO1Out[0].atoms.map((a) => a.name), ["C1", "C2"]);
  });

  it("rejects declared self-loops, invalid chainCount, non-array inputs, NaN chain length, and handles multi-atom leaving groups", () => {
    // Polymer self-loop must not drop terminal OXT
    const polySelf = declaredBondLeaving(
      ["ACDE"],
      ["protein"],
      [],
      [],
      [{ from: { asym: 0, residue: 4, atom: "C" }, to: { asym: 0, residue: 4, atom: "C" } }],
    );
    assert.equal(polySelf.terminalDropped.size, 0);

    // Single-part ligand self-loop (both identical and differing residue numbers that normalize to 1)
    const ligSelfBonds = [
      { from: { asym: 1, residue: 1, atom: "C1" }, to: { asym: 1, residue: 1, atom: "C1" } },
      { from: { asym: 1, residue: 1, atom: "C1" }, to: { asym: 1, residue: 99, atom: "C1" } },
    ];
    const ligSelf = declaredBondLeaving(["ACDE"], ["protein"], [], [makeSugarLigand()], ligSelfBonds);
    assert.deepEqual(ligSelf.ligands[0].atoms.map((a) => a.name), ["C1", "O1", "C2"]);
    assert.equal(declaredLigandLeavingAtoms(1, [makeSugarLigand()], ligSelfBonds)[0].size, 0);

    // Multi-part ligand self-loop on residue 1 is ignored, while cross-residue bond (1 -> 2) still drops leaving atoms
    const disacSelf = declaredBondLeaving(
      ["ACDE"],
      ["protein"],
      [],
      [makeDisaccharideLigand()],
      [{ from: { asym: 1, residue: 1, atom: "C1" }, to: { asym: 1, residue: 1, atom: "C1" } }],
    );
    assert.equal(disacSelf.ligands[0].atoms.length, 6);
    const disacCross = declaredBondLeaving(
      ["ACDE"],
      ["protein"],
      [],
      [makeDisaccharideLigand()],
      [{ from: { asym: 1, residue: 1, atom: "C1" }, to: { asym: 1, residue: 2, atom: "C2" } }],
    );
    assert.deepEqual(disacCross.ligands[0].atoms.map((a) => a.name), ["C1", "C2", "C1", "O1", "C2"]);

    // Glycan O1 self-loop must NOT protect O1 from being dropped
    const glycanSelf = glycanO1Leaving(
      1,
      [makeSugarLigand(undefined, true)],
      [
        { from: { asym: 1, residue: 1, atom: "O1" }, to: { asym: 1, residue: 1, atom: "O1" } },
        { from: { asym: 1, residue: 1, atom: "O1" }, to: { asym: 1, residue: 7, atom: "O1" } },
      ],
    );
    assert.deepEqual(glycanSelf[0].atoms.map((a) => a.name), ["C1", "C2"]);

    // Invalid or overflowing chainCount must not coerce/overflow or drop/protect wrongly
    const bondedGlycan = makeSugarLigand(undefined, true);
    const glycanBond = [{ from: { asym: 1, residue: 1, atom: "O1" }, to: { asym: 0, residue: 1, atom: "ND2" } }];
    for (const badCount of ["1", NaN, -1, null, "", 1.5]) {
      const out = glycanO1Leaving(badCount, [bondedGlycan], glycanBond);
      assert.deepEqual(out[0].atoms.map((a) => a.name), ["C1", "O1", "C2"]);
      assert.equal(
        declaredLigandLeavingAtoms(
          badCount,
          [makeSugarLigand(), makeSugarLigand()],
          [{ from: { asym: 0, residue: 1, atom: "C1" }, to: { asym: 0, residue: 1, atom: "C2" } }],
        )[0].size,
        0,
      );
    }
    const maxSafeOut = glycanO1Leaving(
      Number.MAX_SAFE_INTEGER,
      [makeSugarLigand(undefined, true), makeSugarLigand(undefined, true)],
      [],
    );
    assert.deepEqual(maxSafeOut[0].atoms.map((a) => a.name), ["C1", "C2"]);
    assert.deepEqual(maxSafeOut[1].atoms.map((a) => a.name), ["C1", "O1", "C2"]);

    // Missing / null / non-array top-level inputs must not throw TypeError
    assert.deepEqual(declaredBondLeaving(null, undefined, {}, null, {}).ligands, []);
    const undefKinds = declaredBondLeaving(
      ["ACDE"],
      undefined,
      undefined,
      [],
      [{ from: { asym: 0, residue: 4, atom: "C" }, to: { asym: 0, residue: 1, atom: "N" } }],
    );
    assert.deepEqual([...undefKinds.terminalDropped], ["0:3"]);
    assert.deepEqual(glycanO1Leaving(1, null, {}), []);
    assert.deepEqual(declaredLigandLeavingAtoms(1, null, {}), []);

    // Non-integer / NaN chain length must not mark non-protein chains terminal-dropped
    const nanLen = declaredBondLeaving(
      [{ length: NaN }],
      ["rna"],
      [],
      [],
      [{ from: { asym: 0, residue: 1, atom: "P" }, to: { asym: 0, residue: 2, atom: "O3'" } }],
    );
    assert.equal(nanLen.terminalDropped.size, 0);

    // Primitive entry in ligand.residues is preserved as-is, not spread into numbered keys
    const primResLig = makeSugarLigand(["bad", { code: "NAG", from: 0, count: 3 }]);
    const primOut = declaredBondLeaving(
      ["ACDE"],
      ["protein"],
      [],
      [primResLig],
      [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 2, atom: "C1" } }],
    );
    assert.equal(primOut.ligands[0].residues[0], "bad");
    assert.deepEqual(primOut.ligands[0].residues[1], { code: "NAG", from: 0, count: 2 });

    // Multi-atom branched/cyclic leaving group DFS + duplicate bond entries + dropping all atoms of a ligand
    const branched = {
      atoms: [
        { name: "P", leaving: false },
        { name: "O1", leaving: true },
        { name: "O2", leaving: true },
        { name: "O3", leaving: true },
        { name: "O4", leaving: true },
      ],
      bonds: [
        { from: 0, to: 1, order: 1 },
        { from: 0, to: 1, order: 1 }, // duplicate bond entry
        { from: 1, to: 2, order: 1 },
        { from: 2, to: 3, order: 1 },
        { from: 3, to: 1, order: 1 }, // cycle inside leaving group
        { from: 0, to: 4, order: 1 }, // second distinct leaving group
      ],
    };
    assert.deepEqual(leavingGroups(branched, 0, 5, "P", 1).sort((a, b) => a - b), [1, 2, 3]);
    assert.deepEqual(leavingGroups(branched, 0, 5, "P", 2).sort((a, b) => a - b), [1, 2, 3, 4]);

    const allLeavingLig = {
      atoms: [
        { name: "C1", leaving: true },
        { name: "O1", leaving: true },
      ],
      bonds: [{ from: 0, to: 1, order: 1 }],
      residues: [{ code: "TST", from: 0, count: 2 }],
    };
    const droppedAll = declaredBondLeaving(
      ["A"],
      ["protein"],
      [],
      [allLeavingLig],
      [{ from: { asym: 0, residue: 1, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }],
      true,
    );
    assert.deepEqual(droppedAll.ligands[0].atoms, []);
    assert.deepEqual(droppedAll.ligands[0].bonds, []);
    assert.deepEqual(droppedAll.ligands[0].residues, [{ code: "TST", from: 0, count: 0 }]);
  });
});
