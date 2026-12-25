import { describe, expect, it } from "./harness.js";
import { groupedSoftmax, systematicResample } from "../shared/bioemu2/sampler.js";
import { BioEmu2Graph } from "../shared/bioemu2/graph.js";
import { potentialSpecs } from "../shared/bioemu2/potentials.js";
import { parseSimpleYaml } from "../shared/bioemu2/potentials-yaml.js";
import { bioemu2JobFromAf3Json, featuriseBioemu2 } from "../shared/bioemu2/featurise.js";
import { x0FromPdb } from "../fold/bioemu2/model.js";

describe("BioEmu2 partial particle groups, graph numbering, potentials, and input validation", () => {
  it("handles P not divisible by group size in groupedSoftmax and systematicResample without NaN or OOB", () => {
    const w = groupedSoftmax(new Float64Array([0, 1, 0.5, 2, -1]), 3);
    expect(w.length).toBe(5);
    expect(Array.from(w).every(Number.isFinite)).toBe(true);
    expect(w[0] + w[1] + w[2]).toBeCloseTo(1, 10);
    expect(w[3] + w[4]).toBeCloseTo(1, 10);

    const idx = systematicResample(w, 3, new Float64Array([0.2, 0.7]));
    expect(idx.length).toBe(5);
    for (let i = 0; i < 3; i += 1) expect(idx[i] >= 0 && idx[i] < 3).toBe(true);
    for (let i = 3; i < 5; i += 1) expect(idx[i] >= 3 && idx[i] < 5).toBe(true);
  });

  it("checks peptide and nucleic backbone adjacency using modelPos rather than compacted residue indices", () => {
    const job = bioemu2JobFromAf3Json({
      sequences: [{ protein: { id: "A", sequence: "GG" } }],
      modelResidueNumbering: { A: [10, 50] },
      bondedAtomPairs: [[["A", 1, "C"], ["A", 2, "N"]]],
    });
    const { topology } = featuriseBioemu2(job);
    const graph = new BioEmu2Graph(topology);
    expect(graph.peptideEdges.size).toBe(0);
  });

  it("rejects negative or non-finite sigma_tolerance in BondLengthPotential / BondAnglePotential", () => {
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "bioemu.potentials.BondLengthPotential",
        parameters: { guidance_weight: 1 },
        sigma_tolerance: -0.1,
      }],
    })).toThrow(/finite nonnegative sigma_tolerance/);
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "bioemu.potentials.BondAnglePotential",
        parameters: { guidance_weight: 1 },
        sigma_tolerance: Number.NaN,
      }],
    })).toThrow(/finite nonnegative sigma_tolerance/);
  });

  it("parses YAML sequence mappings with multi-space indentation after '-'", () => {
    const doc = parseSimpleYaml("potentials:\n  -   kind: BondLengthPotential\n      sigma_tolerance: 0.5\n");
    expect(doc.potentials).toEqual([{ kind: "BondLengthPotential", sigma_tolerance: 0.5 }]);
  });

  it("validates pairedMsa query match, ligand bond residue >= 1, and known polymer chains in modelResidueNumbering", () => {
    const badMsaJob = bioemu2JobFromAf3Json({
      sequences: [
        { protein: { id: "A", sequence: "GG", pairedMsa: ">q\nAA\n>h\nGG\n" } },
        { protein: { id: "B", sequence: "AA", pairedMsa: ">q\nAA\n>h\nAA\n" } },
      ],
    });
    expect(() => featuriseBioemu2(badMsaJob)).toThrow(/query/);

    expect(() => bioemu2JobFromAf3Json({
      sequences: [{ protein: { id: "A", sequence: "GG" } }, { ligand: { id: "B", smiles: "CC" } }],
      bondedAtomPairs: [[["A", 1, "CA"], ["B", 0, "C1"]]],
    })).toThrow(/Invalid residue ID/);

    expect(() => bioemu2JobFromAf3Json({
      sequences: [{ protein: { id: "A", sequence: "GG" } }],
      modelResidueNumbering: { Z: [1, 2] },
    })).toThrow(/unknown or non-polymer chain Z/);
  });

  it("reads mmCIF starting frames in x0FromPdb", () => {
    const cif = `data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 N N . GLY A 1 1 A 1.0 2.0 3.0
ATOM 2 C CA . GLY A 1 1 A 4.0 5.0 6.0
`;
    const x0 = x0FromPdb(cif, [["A", 1, "N"], ["A", 1, "CA"]]);
    expect(Array.from(x0)).toEqual([1, 2, 3, 4, 5, 6]);
  });
});
