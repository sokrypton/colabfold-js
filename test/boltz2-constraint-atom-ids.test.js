import { describe, expect, it } from "./harness.js";
import { parseContact } from "../fold/input/entities.js";
import { applyConstraints } from "../shared/af3/featurise/constraints.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { BOLTZ2, featuriserDialect } from "../shared/af3/dialect.js";

function makeBatchWithLigand(atoms, bonds = []) {
  return af3BatchFromA3m("GG", null, {
    chainKinds: ["protein"],
    ligands: [{ code: "LIG", atoms, bonds }],
    ...featuriserDialect(BOLTZ2),
  }).batch;
}

describe("Boltz-2 ligand constraints name the exact CCD atom ID (colabfold-cpp bc6eee3)", () => {
  it("preserves lowercase and 5-character ligand atom names and rejects ambiguous duplicate ligand atom names", () => {
    const batch = makeBatchWithLigand([
      { name: "Cl1", element: 17, charge: 0, x: 0, y: 0, z: 0 },
      { name: "C100A", element: 6, charge: 0, x: 1.5, y: 0, z: 0 },
    ], [{ from: 0, to: 1, order: 1 }]);

    // "C1" must NOT match "Cl1"
    expect(() => applyConstraints(batch, [
      { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1, atom: "C1" }, maxDistance: 6 },
    ], "boltz2", "boltz2")).toThrow(/names no token/);

    // "Cl1" and "C100A" must both resolve cleanly
    applyConstraints(batch, [
      { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1, atom: "Cl1" }, maxDistance: 6 },
      { kind: "contact", token1: { asym: 0, residue: 2 }, token2: { asym: 1, residue: 1, atom: "C100A" }, maxDistance: 7 },
    ], "boltz2", "boltz2");
    const n = batch.asymId.length;
    expect(batch.contactThreshold[0 * n + 2]).toBe(6);
    expect(batch.contactThreshold[1 * n + 3]).toBe(7);

    // Duplicate atom names in a ligand residue must throw an ambiguity error
    const dupBatch = makeBatchWithLigand([
      { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 },
      { name: "C1", element: 6, charge: 0, x: 1.5, y: 0, z: 0 },
    ], [{ from: 0, to: 1, order: 1 }]);
    expect(() => applyConstraints(dupBatch, [
      { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1, atom: "C1" }, maxDistance: 6 },
    ], "boltz2", "boltz2")).toThrow(/ambiguous ligand atom matches multiple tokens/);
  });

  it("keeps a page row's atom ID as typed", () => {
    expect(parseContact("A1 - B1:Cl1 @ 6").token2.atom).toBe("Cl1");
  });
});
