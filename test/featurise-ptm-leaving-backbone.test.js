import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";

function makeComponent(code, type, atoms, bonds) {
  return {
    code,
    type,
    parent: type.includes("RNA") ? "A" : "ALA",
    atoms: atoms.map(([name, element, leaving], i) => ({
      name,
      element,
      leaving,
      x: i * 1.5,
      y: 0,
      z: 0,
    })),
    bonds: bonds.map(([from, to]) => ({ from, to, order: 1 })),
  };
}

function spanAtomNames(batch, residue) {
  const out = new Set();
  for (const span of batch.modifiedSpans) {
    if (span.residue === residue) {
      for (const atom of span.atoms) out.add(atom.name);
    }
  }
  return out;
}

function tokenOfSpanAtom(batch, residue, name) {
  for (const span of batch.modifiedSpans) {
    if (span.residue !== residue) continue;
    if (span.oneToken) return span.from;
    const k = span.atoms.findIndex((a) => a.name === name);
    return k < 0 ? -1 : span.from + k;
  }
  return -1;
}

function bondAt(batch, i, j) {
  if (!batch.bondMatrix) return 0;
  return batch.bondMatrix[i * batch.shape.tokens + j];
}

function orderAt(batch, i, j) {
  if (!batch.bondOrderMatrix) return 0;
  return batch.bondOrderMatrix[i * batch.shape.tokens + j];
}

describe("modified-residue declared-bond leaving groups", () => {
  const mod = makeComponent(
    "M2L",
    "L-PEPTIDE LINKING",
    [
      ["N", 7, false], ["CA", 6, false], ["C", 6, false], ["O", 8, false], ["OXT", 8, true],
      ["CG", 6, false], ["OD1", 8, true], ["OD2", 8, true], ["CD", 6, false], ["OE2", 8, true],
    ],
    [[0, 1], [1, 2], [2, 3], [2, 4], [1, 5], [5, 6], [5, 7], [1, 8], [8, 9]],
  );
  const lig = makeComponent("LG1", "NON-POLYMER", [["C1", 6, false], ["C2", 6, false]], [[0, 1]]);

  it("drops one leaving group per declared bond on the same atom of a modified residue", () => {
    const batch = featuriseProtein("AAA", {
      declaredBondLeavingAtoms: true,
      modifications: [{ chain: 0, position: 2, ...mod }],
      ligands: [lig],
      bonds: [
        { from: { asym: 0, residue: 2, atom: "CG" }, to: { asym: 1, residue: 1, atom: "C1" } },
        { from: { asym: 0, residue: 2, atom: "CG" }, to: { asym: 1, residue: 1, atom: "C2" } },
      ],
    });
    const kept = spanAtomNames(batch, 1);
    assert.equal(kept.has("OXT"), false);
    assert.equal(kept.has("OD1"), false);
    assert.equal(kept.has("OD2"), false);
    assert.equal(kept.has("OE2"), true);
  });

  it("drops only the first leaving group when a single bond is declared on CG", () => {
    const batch = featuriseProtein("AAA", {
      declaredBondLeavingAtoms: true,
      modifications: [{ chain: 0, position: 2, ...mod }],
      ligands: [lig],
      bonds: [
        { from: { asym: 0, residue: 2, atom: "CG" }, to: { asym: 1, residue: 1, atom: "C1" } },
      ],
    });
    const kept = spanAtomNames(batch, 1);
    assert.equal(kept.has("OXT"), false);
    assert.equal(kept.has("OD1"), false);
    assert.equal(kept.has("OD2"), true);
    assert.equal(kept.has("OE2"), true);
  });

  it("preserves drops == false semantics for OXT-less, IAS-like, and protenixConformers residues", () => {
    const noOxt = makeComponent(
      "NOX",
      "L-PEPTIDE LINKING",
      [["N", 7, false], ["CA", 6, false], ["C", 6, false], ["CG", 6, false], ["OD1", 8, true]],
      [[0, 1], [1, 2], [1, 3], [3, 4]],
    );
    const b1 = featuriseProtein("AAA", {
      declaredBondLeavingAtoms: true,
      modifications: [{ chain: 0, position: 2, ...noOxt }],
      ligands: [lig],
      bonds: [{ from: { asym: 0, residue: 2, atom: "CG" }, to: { asym: 1, residue: 1, atom: "C1" } }],
    });
    assert.equal(spanAtomNames(b1, 1).has("OD1"), false);

    const iasLike = makeComponent(
      "ISL",
      "L-PEPTIDE LINKING",
      [["N", 7, false], ["CA", 6, false], ["C", 6, false], ["OXT", 8, false], ["CG", 6, false], ["OD1", 8, true]],
      [[0, 1], [1, 2], [2, 3], [1, 4], [4, 5]],
    );
    const b2 = featuriseProtein("AAA", {
      declaredBondLeavingAtoms: true,
      modifications: [{ chain: 0, position: 2, ...iasLike }],
      ligands: [lig],
      bonds: [{ from: { asym: 0, residue: 2, atom: "CG" }, to: { asym: 1, residue: 1, atom: "C1" } }],
    });
    assert.equal(spanAtomNames(b2, 1).has("OXT"), true);
    assert.equal(spanAtomNames(b2, 1).has("OD1"), false);

    const unflagged = makeComponent(
      "UNF",
      "L-PEPTIDE LINKING",
      [["N", 7, false], ["CA", 6, false], ["C", 6, false], ["OXT", 8, false]],
      [[0, 1], [1, 2], [2, 3]],
    );
    const b3 = featuriseProtein("AAA", {
      declaredBondLeavingAtoms: true,
      protenixConformers: true,
      modifications: [{ chain: 0, position: 2, ...unflagged }],
    });
    assert.equal(spanAtomNames(b3, 1).has("OXT"), true);
  });
});

describe("atomizedBackboneBonds with bondless residues and modelResidueNumbers gaps", () => {
  const bondlessProt = makeComponent(
    "BNP",
    "L-PEPTIDE LINKING",
    [["N", 7, false], ["CA", 6, false], ["C", 6, false], ["O", 8, false]],
    [],
  );
  const bondlessRna = makeComponent(
    "BNR",
    "RNA LINKING",
    [["P", 15, false], ["O5'", 8, false], ["C3'", 6, false], ["O3'", 8, false]],
    [],
  );
  const protWithBonds = makeComponent(
    "BWP",
    "L-PEPTIDE LINKING",
    [["N", 7, false], ["CA", 6, false], ["C", 6, false], ["O", 8, false]],
    [[0, 1], [1, 2], [2, 3]],
  );
  const rnaWithBonds = makeComponent(
    "BWR",
    "RNA LINKING",
    [["P", 15, false], ["O5'", 8, false], ["C3'", 6, false], ["O3'", 8, false]],
    [[0, 1], [1, 2], [2, 3]],
  );

  it("allocates bondMatrix and emits backbone links for bondless modified residues", () => {
    const b1 = featuriseProtein("AAA", {
      atomizedBackboneBonds: true,
      modifications: [{ chain: 0, position: 2, ...bondlessProt }],
    });
    const tokN = tokenOfSpanAtom(b1, 1, "N");
    const tokC = tokenOfSpanAtom(b1, 1, "C");
    const tokNext = b1.shape.tokens - 1;
    assert.ok(b1.bondMatrix !== undefined);
    assert.equal(bondAt(b1, 0, tokN), 1);
    assert.equal(bondAt(b1, tokN, 0), 1);
    assert.equal(orderAt(b1, 0, tokN), 1);
    assert.equal(bondAt(b1, tokC, tokNext), 1);
    assert.equal(bondAt(b1, tokNext, tokC), 1);

    const b2 = featuriseProtein("AAA", {
      atomizedBackboneBonds: true,
      modifiedAsOneToken: true,
      modifications: [{ chain: 0, position: 2, ...bondlessProt }],
    });
    assert.ok(b2.bondMatrix !== undefined);
    assert.equal(bondAt(b2, 0, 1), 1);
    assert.equal(bondAt(b2, 1, 2), 1);
    assert.equal(bondAt(b2, 1, 1), 0);

    const b3 = featuriseProtein("AAA", {
      chainKinds: ["rna"],
      atomizedBackboneBonds: true,
      modifications: [{ chain: 0, position: 2, ...bondlessRna }],
    });
    const tokP = tokenOfSpanAtom(b3, 1, "P");
    const tokO3 = tokenOfSpanAtom(b3, 1, "O3'");
    assert.ok(b3.bondMatrix !== undefined);
    assert.equal(bondAt(b3, 0, tokP), 1);
    assert.equal(bondAt(b3, tokO3, b3.shape.tokens - 1), 1);

    const b4 = featuriseProtein("AAAA", {
      atomizedBackboneBonds: "both",
      modifications: [
        { chain: 0, position: 2, ...bondlessProt },
        { chain: 0, position: 3, ...bondlessProt },
      ],
    });
    const r2C = tokenOfSpanAtom(b4, 1, "C");
    const r3N = tokenOfSpanAtom(b4, 2, "N");
    assert.ok(b4.bondMatrix !== undefined);
    assert.equal(bondAt(b4, r2C, r3N), 1);
    assert.equal(bondAt(b4, r3N, r2C), 1);
    assert.equal(bondAt(b4, 0, tokenOfSpanAtom(b4, 1, "N")), 0);

    // Controls where no backbone bond is emitted keep bondMatrix undefined.
    const bSingle = featuriseProtein("A", {
      atomizedBackboneBonds: true,
      modifications: [{ chain: 0, position: 1, ...bondlessProt }],
    });
    assert.equal(bSingle.bondMatrix, undefined);

    const bIso = featuriseProtein("AAA", {
      atomizedBackboneBonds: "both",
      modifications: [{ chain: 0, position: 2, ...bondlessProt }],
    });
    assert.equal(bIso.bondMatrix, undefined);
  });

  it("skips backbone links across modelResidueNumbers crop gaps", () => {
    const bGapBefore = featuriseProtein("AAA", {
      atomizedBackboneBonds: true,
      modifications: [{ chain: 0, position: 2, ...protWithBonds }],
      modelResidueNumbers: { 1: [1, 5, 6] },
    });
    assert.equal(bondAt(bGapBefore, 0, tokenOfSpanAtom(bGapBefore, 1, "N")), 0);
    assert.equal(bondAt(bGapBefore, tokenOfSpanAtom(bGapBefore, 1, "C"), bGapBefore.shape.tokens - 1), 1);

    const bGapAfter = featuriseProtein("AAA", {
      atomizedBackboneBonds: true,
      modifications: [{ chain: 0, position: 2, ...protWithBonds }],
      modelResidueNumbers: { 1: [1, 2, 10] },
    });
    assert.equal(bondAt(bGapAfter, 0, tokenOfSpanAtom(bGapAfter, 1, "N")), 1);
    assert.equal(bondAt(bGapAfter, tokenOfSpanAtom(bGapAfter, 1, "C"), bGapAfter.shape.tokens - 1), 0);

    const bBothGaps = featuriseProtein("AAA", {
      atomizedBackboneBonds: true,
      modifications: [{ chain: 0, position: 2, ...bondlessProt }],
      modelResidueNumbers: { 1: [1, 5, 10] },
    });
    assert.equal(bBothGaps.bondMatrix, undefined);

    const bMode2Gap = featuriseProtein("AA", {
      atomizedBackboneBonds: "both",
      modifications: [
        { chain: 0, position: 1, ...protWithBonds },
        { chain: 0, position: 2, ...protWithBonds },
      ],
      modelResidueNumbers: { 1: [1, 5] },
    });
    assert.equal(bondAt(bMode2Gap, tokenOfSpanAtom(bMode2Gap, 0, "C"), tokenOfSpanAtom(bMode2Gap, 1, "N")), 0);

    const bRnaGap = featuriseProtein("A:AAA", {
      chainKinds: ["protein", "rna"],
      atomizedBackboneBonds: true,
      modifications: [{ chain: 1, position: 2, ...rnaWithBonds }],
      modelResidueNumbers: { 2: [1, 2, 8] },
    });
    assert.equal(bondAt(bRnaGap, 1, tokenOfSpanAtom(bRnaGap, 2, "P")), 1);
    assert.equal(bondAt(bRnaGap, tokenOfSpanAtom(bRnaGap, 2, "O3'"), bRnaGap.shape.tokens - 1), 0);
  });
});
