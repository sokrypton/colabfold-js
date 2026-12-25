import { describe, expect, it } from "./harness.js";
import { jobFromJson } from "../fold/input/job-json.js";
import { parseContact, parsePocket } from "../fold/input/entities.js";
import { applyConstraints, boltz2ContactTable } from "../shared/af3/featurise/constraints.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { BOLTZ2, featuriserDialect } from "../shared/af3/dialect.js";

function makeBatchWithLigand(atoms, bonds = []) {
  return af3BatchFromA3m("GG", null, {
    chainKinds: ["protein"],
    ligands: [{ code: "LIG", atoms, bonds }],
    ...featuriserDialect(BOLTZ2),
  }).batch;
}

describe("Boltz-2 constraint validation and ligand atom matching", () => {
  it("rejects non-finite and float32-overflow maxDistance in job JSON, text rows, applyConstraints, and boltz2ContactTable", () => {
    const baseJob = {
      name: "dist",
      modelSeeds: [1],
      sequences: [
        { protein: { id: "A", sequence: "GG" } },
        { ligand: { id: "B", smiles: "CC" } },
      ],
      constraints: [{ contact: { token1: ["A", 1], token2: ["B", 1, "C1"], maxDistance: 1e39 } }],
    };
    expect(() => jobFromJson(JSON.stringify(baseJob))).toThrow(/maxDistance/);
    expect(parseContact("A1 - B1:C1 @ 1e39")).toBe(null);
    expect(parsePocket("B: A1 @ 1e39")).toBe(null);

    const batch = makeBatchWithLigand([{ name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 }]);
    expect(() => applyConstraints(batch, [
      { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1, atom: "C1" }, maxDistance: 1e39 },
    ], "boltz2", "boltz2")).toThrow(/maxDistance/);
    expect(() => applyConstraints(batch, [
      { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1, atom: "C1" }, maxDistance: Number.POSITIVE_INFINITY },
    ], "boltz2", "boltz2")).toThrow(/maxDistance/);

    const C = 8;
    const weights = {
      fourierWeights: new Float32Array(C).fill(0.5),
      fourierBias: new Float32Array(C).fill(0.1),
      encoderWeights: new Float32Array((4 + C) * C).fill(0.2),
      encoderBias: new Float32Array(C),
      unspecified: new Float32Array(C).fill(1.0),
      unselected: new Float32Array(C).fill(2.0),
    };
    expect(() => boltz2ContactTable(
      new Int32Array([1, 4, 4, 1]),
      new Float32Array([0, 1e39, 1e39, 0]),
      weights,
    )).toThrow(/finite/);
  });

  it("rejects non-boolean force in job JSON and applyConstraints", () => {
    const raw = {
      name: "force",
      modelSeeds: [1],
      sequences: [
        { protein: { id: "A", sequence: "GG" } },
        { ligand: { id: "B", smiles: "CC" } },
      ],
      constraints: [{ contact: { token1: ["A", 1], token2: ["B", 1, "C1"], maxDistance: 6, force: "yes" } }],
    };
    expect(() => jobFromJson(JSON.stringify(raw))).toThrow(/force/);

    const batch = makeBatchWithLigand([{ name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 }]);
    expect(() => applyConstraints(batch, [
      { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 1, atom: "C1" }, maxDistance: 6, force: 1 },
    ], "boltz2", "boltz2")).toThrow(/force/);
  });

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
    ], "boltz2", "boltz2")).toThrow(/ambiguous/i);
  });
});
