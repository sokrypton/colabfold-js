// What colabfold-cpp 1fd1890..9b87a90 changed in the native featuriser and the page's twin follows (colabfold-js
// featuriser-cpp-9b87a90): each case here is a behaviour LocalFold's test:featurise corpus does not reach.
import { describe, expect, it } from "./harness.js";
import { cifNumber, hasPolySeqTag, parseCIFAtoms, parseCIFPolySeq } from "../shared/input/mmcif-atoms.js";
import { coordinateAtoms } from "../shared/heads/superpose-pdb.js";
import { jobFromJson } from "../fold/input/job-json.js";
import { mergeJobAlignments, rowAlignBySpecies } from "../shared/input/chains.js";
import { canonicalSmilesBonds } from "../shared/af3/featurise/batch.js";

describe("mmCIF numbers (templates.h parseFloat, af4b0f6)", () => {
  it("drops a standard uncertainty and never joins its digits to the mantissa", () => {
    expect(cifNumber("1.23(4)")).toEqual(1.23);
    expect(cifNumber("-7.5(12)e1")).toEqual(-75);
    expect(cifNumber(" 3.25 ")).toEqual(3.25);
  });
  it("reads ? . and empty as NaN, an infinity as NaN", () => {
    for (const v of ["?", ".", "", "inf", "Infinity", "nan", "1e999"]) expect(Number.isNaN(cifNumber(v))).toEqual(true);
  });
  it("refuses a value that is not a number instead of reading its leading digits", () => {
    for (const v of ["0x10", "3.5xyz", "1(2)3", "1()", "abc"]) {
      expect(() => cifNumber(v)).toThrow(/invalid mmCIF coordinate or occupancy/);
    }
  });
  it("is what the atom reader uses", () => {
    const cif = "data_x\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      + "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      + "ATOM CA ALA A 1 1.5(2) 2.0 3.0\n";
    expect(parseCIFAtoms(cif)[0].x).toEqual(1.5);
    expect(() => parseCIFAtoms(cif.replace("1.5(2)", "0x10"))).toThrow(/invalid mmCIF coordinate or occupancy: 0x10/);
  });
});

describe("mmCIF sequence tables (templates.h hasPolySeqTag, parseCifPolySeq, af4b0f6)", () => {
  it("finds a tag line, and not one in a comment, a quoted value or a text field", () => {
    expect(hasPolySeqTag("data_x\nloop_\n_entity_poly_seq.entity_id\n")).toEqual(true);
    expect(hasPolySeqTag("data_x\nloop_ _entity_poly_seq.num\n")).toEqual(true);
    expect(hasPolySeqTag("data_x\n# _entity_poly_seq.num\n_struct.title '_entity_poly_seq.num'\n"
      + ";\n_entity_poly_seq.num\n;\n")).toEqual(false);
  });
  it("reads a loop_ that follows the sequence loop directly", () => {
    const cif = "data_x\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n1 1 ALA\n"
      + "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n2 1 GLY\n";
    const seq = parseCIFPolySeq(cif);
    expect([...seq.keys()]).toEqual(["1", "2"]);
  });
});

describe("a PDB atom with blank coordinates (templates.h chainResidues, af4b0f6)", () => {
  it("is no position, not the origin", () => {
    const line = (x) => `ATOM      1  CA  ALA A   1    ${x}  20.000  30.000  1.00 50.00           C`;
    expect(coordinateAtoms([line("  10.000"), line("        ")].join("\n")).points.length).toEqual(1);
  });
});

describe("a job's modifications (job.h, 9b87a90)", () => {
  it("refuses an object instead of a list", () => {
    const job = { name: "x", modelSeeds: [1], dialect: "alphafold3", version: 1,
      sequences: [{ protein: { id: "A", sequence: "GSSG", modifications: { ptmType: "SEP", ptmPosition: 2 } } }] };
    expect(() => jobFromJson(JSON.stringify(job))).toThrow(/modifications is not a list/);
  });
});

describe("raw species hits of unequal depth (chains.h rowAlignBySpecies, af4b0f6)", () => {
  const pa = ">query\nGWST\n>tr|A|A_HUMAN\nGWSA\n>tr|B|B_MOUSE\nGWSC\n";
  const pb = ">query\nPIAQ\n>tr|C|C_MOUSE\nPIAC\n";
  it("is paired, not refused, and the Protenix family's unmatched hits come ahead of its unpaired file", () => {
    const merged = mergeJobAlignments({ unpaired: [">query\nGWST\n>u\nGWSS\n", null], paired: [pa, pb] },
      ["GWST", "PIAQ"], ["protein", "protein"]);
    const bySpecies = merged.alignment.perChain.bySpecies;
    expect(bySpecies !== undefined).toEqual(true);
    const rows = (text) => text.split("\n").filter((l) => l !== "" && !l.startsWith(">"));
        // (row 1, the HUMAN hit, has no partner: ahead of the chain's own unpairedMsa for Protenix, after it otherwise)
    expect(rows(bySpecies.prepended.unpaired[0])).toEqual(["GWST", "GWSA", "GWST", "GWSS"]);
    expect(rows(bySpecies.appended.unpaired[0])).toEqual(["GWST", "GWSS", "GWSA"]);
  });
  it("still returns null where the depths agree and nothing is mixed", () => {
    expect(rowAlignBySpecies([], true, ["", ""], ["", ""])).toEqual(null);
  });
});

describe("declared bond atoms on a renamed SMILES ligand (batch.js canonicalSmilesBonds, af4b0f6)", () => {
  it("follow the ligand's canonical names, and leave polymer ends alone", () => {
    const ligands = [{ canonicalNames: ["C1", "O1"], atoms: [{ name: "C", element: "C" }, { name: "O", element: "O" }] }];
    const bonds = [{ from: { asym: 1, residue: 1, atom: "O" }, to: { asym: 0, residue: 2, atom: "OG" } }];
    const out = canonicalSmilesBonds(bonds, "GSSG", ligands);
    expect(out[0].from.atom).toEqual("O1");
    expect(out[0].to.atom).toEqual("OG");
  });
});
