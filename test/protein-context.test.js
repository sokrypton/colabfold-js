/**
 * Uncropped protein context (`proteinContext`) for Chai-1 ESM2 and ESMFold2 ESM-C
 * (twin of colabfold-cpp featurise/protein_crop_test.py).
 */
import { describe, expect, it } from "./harness.js";
import { jobFromJson, jobRequestJson } from "../fold/input/job-json.js";
import { expandEntities } from "../fold/input/entities.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { esm2Inputs } from "../shared/af3/featurise/esm2-input.js";
import { featuriseForEsmfold2, languageModelInput } from "../shared/esmfold2/featurise.js";

const openJob = (sequences) => JSON.stringify({
  name: "crop", modelSeeds: [1], sequences, dialect: "alphafold3", version: 2,
});

const SEP_COMPONENT = {
  code: "SEP",
  parent: "SER",
  atoms: [
    { name: "N", element: 7, charge: 0, x: 0, y: 0, z: 0 },
    { name: "CA", element: 6, charge: 0, x: 1.4, y: 0, z: 0 },
    { name: "C", element: 6, charge: 0, x: 2.0, y: 1.3, z: 0 },
    { name: "O", element: 8, charge: 0, x: 2.0, y: 2.4, z: 0 },
    { name: "CB", element: 6, charge: 0, x: 1.9, y: -1.1, z: 0 },
    { name: "OG", element: 8, charge: 0, x: 3.3, y: -1.1, z: 0 },
    { name: "P", element: 15, charge: 0, x: 4.1, y: -2.2, z: 0 },
  ],
  bonds: [{ from: 0, to: 1, order: 1 }, { from: 1, to: 2, order: 1 }, { from: 2, to: 3, order: 2 },
          { from: 1, to: 4, order: 1 }, { from: 4, to: 5, order: 1 }, { from: 5, to: 6, order: 1 }],
};

describe("proteinContext", () => {
  it("keeps an intact uncropped context byte-identical to no context", () => {
    const plain = expandEntities(jobFromJson(openJob([
      { protein: { id: "A", sequence: "AG" } },
    ])).entities);
    const intact = expandEntities(jobFromJson(openJob([
      { protein: { id: "A", sequence: "AG", proteinContext: { residues: ["ALA", "GLY"], indices: [0, 1] } } },
    ])).entities);

    expect(esm2Inputs(featuriseProtein(intact.sequence, intact), intact.proteinContexts))
      .toEqual(esm2Inputs(featuriseProtein(plain.sequence, plain)));
    expect(languageModelInput(featuriseForEsmfold2(intact)))
      .toEqual(languageModelInput(featuriseForEsmfold2(plain)));
  });

  it("embeds uncropped chains for ESM-C and ESM2, handling SEP, UNK, chain offsets and atomized PTMs", () => {
    const contextA = { residues: ["LYS", "ALA", "SEP", "SER", "GLY", "GLN"], indices: [1, 4] };
    const contextB = { residues: ["THR", "GLY", "ALA", "SEP"], indices: [1, 3] };
    const job = jobFromJson(openJob([
      { protein: { id: "A", sequence: "AG", proteinContext: contextA } },
      { protein: { id: "B", sequence: "GS", modifications: [{ ptmType: "SEP", ptmPosition: 2 }], proteinContext: contextB } },
    ]));
    const request = expandEntities(job.entities);
    const modifications = request.modifications.map((m) => ({ ...m, ...SEP_COMPONENT }));

    const ef2 = languageModelInput(featuriseForEsmfold2({ ...request, modifications }));
    expect([...ef2.ids]).toEqual([0, 15, 5, 24, 8, 6, 16, 2, 0, 11, 6, 5, 24, 2]);
    expect([...ef2.sequenceId]).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
    expect([...ef2.tokenToRow.slice(0, 3)]).toEqual([2, 5, 10]);
    expect(new Set(ef2.tokenToRow.slice(3))).toEqual(new Set([12]));

    const batch = featuriseProtein(request.sequence, { ...request, modifications });
    const chai = esm2Inputs(batch, request.proteinContexts);
    expect([...chai.ids]).toEqual([0, 15, 5, 8, 8, 6, 16, 2, 0, 11, 6, 5, 8, 2]);
    expect([...chai.chainLengths]).toEqual([6, 4]);
    expect([...chai.tokenRow.slice(0, 3)]).toEqual([1, 4, 7]);
    expect(new Set(chai.tokenRow.slice(3))).toEqual(new Set([9]));

    // UNK maps to X (24) in both towers.
    const unkReq = expandEntities(jobFromJson(openJob([
      { protein: { id: "A", sequence: "AG", proteinContext: { residues: ["UNK", "ALA", "UNK", "GLY"], indices: [1, 3] } } },
    ])).entities);
    expect([...languageModelInput(featuriseForEsmfold2(unkReq)).ids]).toEqual([0, 24, 5, 24, 6, 2]);
    expect([...esm2Inputs(featuriseProtein(unkReq.sequence, unkReq), unkReq.proteinContexts).ids]).toEqual([0, 24, 5, 24, 6, 2]);

    // Round-trip through jobRequestJson preserves proteinContext in the open dialect.
    const roundTripped = jobFromJson(jobRequestJson({ name: "crop", seed: 1, entities: job.entities }));
    expect(roundTripped.entities[0].proteinContext).toEqual(contextA);
    expect(roundTripped.entities[1].proteinContext).toEqual(contextB);
  });

  it("refuses malformed, out-of-order, or mismatched proteinContext", () => {
    const base = { residues: ["LYS", "ALA", "SEP", "SER", "GLY", "GLN"], indices: [1, 4] };
    const invalid = [
      null, {}, [], { ...base, extra: 1 },
      { residues: ["ALA", "bad", "GLY"], indices: [0, 2] },
      ...[[1], [-1, 4], [1, 6], [1, 1], [4, 1], [true, 4], [1, 3]].map((indices) => ({ ...base, indices })),
    ];
    for (const proteinContext of invalid) {
      expect(() => jobFromJson(openJob([
        { protein: { id: "A", sequence: "AG", proteinContext } },
      ]))).toThrow(/proteinContext/);
    }
  });
});
