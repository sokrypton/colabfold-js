import { describe, expect, it } from "./harness.js";
import { DIALECTS, templatePolicyFor } from "../shared/af3/dialect.js";
import {
  boltzTemplateMap, buildTemplate, gemmiMatchString, pdbSeqres, residuesFromCif,
} from "../fold/input/template-source.js";
import { packTemplateSlots } from "../fold/af3/model.js";
import { slotCodes } from "../webgl/af3/trunk/template.js";
import { boltz2TemplateFeatures } from "../shared/af3/featurise/template-features.js";

const cif = (resnames, atomRows) => [
  "data_test",
  "loop_",
  "_entity_poly_seq.entity_id",
  "_entity_poly_seq.num",
  "_entity_poly_seq.mon_id",
  ...resnames.map((r, i) => `1 ${i + 1} ${r}`),
  "loop_",
  ..."label_entity_id label_asym_id label_seq_id label_comp_id label_atom_id label_alt_id occupancy Cartn_x Cartn_y Cartn_z"
    .split(" ").map((s) => `_atom_site.${s}`),
  ...atomRows.map(([i, ...args]) => `1 A ${i} ${resnames[i - 1]} ${args.join(" ")}`),
].join("\n");

const build = (model, text, opts = {}) => buildTemplate({
  tokens: 5, query: "AGAAA", text, policy: templatePolicyFor(DIALECTS[model]), ...opts,
});

const common = [1, "N", ".", 1, 0, 0, 0];

describe("template matching, mmCIF HETATM parsing, and dialect parity", () => {
  it("handles >255 unique SEQRES residue names in gemmiMatchString and returns null on empty boltzTemplateMap", () => {
    const seqres = [
      "ALA", "CYS", "ASP", "GLU", "PHE",
      ...Array.from({ length: 260 }, (_, i) => `X${String(i).padStart(2, "0")}`),
    ];
    const mkRes = (resName, x) => ({
      resName,
      atoms: new Map([
        ["N", [x, 0, 0]],
        ["CA", [x + 1.45, 0, 0]],
        ["C", [x + 2.0, 1.4, 0]],
      ]),
    });
    const residues = ["ALA", "CYS", "ASP", "GLU", "PHE"].map((n, i) => mkRes(n, i * 3.8));
    const match = gemmiMatchString(seqres, residues);
    expect(match.startsWith("|||||")).toBe(true);

    // When all aligned residues are unresolved in the structure, boltzTemplateMap returns null
    const emptyMap = boltzTemplateMap({ chain: "A", fullSequence: ["ALA", "GLY"], residues: [] }, "AG");
    expect(emptyMap).toBe(null);
  });

  it("parses pdbSeqres with CRLF endings, blank chain IDs, and columns 19-70 only", () => {
    const pdb = [
      "SEQRES   1 A    3  ala gly ser                                        IGNORED1\r",
      "SEQRES   1      2  MET TRP                                            IGNORED2\r",
    ].join("\n");
    expect(pdbSeqres(pdb, "A")).toEqual(["ALA", "GLY", "SER"]);
    expect(pdbSeqres(pdb, "")).toEqual(["MET", "TRP"]);
  });

  it("selects partial residue altlocs per-atom except for Boltz-2 first-altloc policy", () => {
    const text = cif(["ALA"], [
      common,
      [1, "CA", "A", 0.9, 1, 0, 0],
      [1, "CA", "B", 0.1, 2, 0, 0],
      [1, "CB", "A", 0.2, 5, 0, 0],
      [1, "CB", "B", 0.8, 6, 0, 0],
    ]);
    for (const [model, expectedX] of [["alphafold3", 6], ["chai1", 6], ["protenix2", 6], ["boltz2", 5]]) {
      const { atoms } = residuesFromCif(text, "A", templatePolicyFor(DIALECTS[model])).residues[0];
      expect([atoms.get("N")[0], atoms.get("CA")[0], atoms.get("CB")[0]]).toEqual([0, 1, expectedX]);
    }
  });

  it("preserves unresolved mappings and presentChains across AF3 packed template slots and drops <=4-token AF3 chains", () => {
    const text = cif(["ALA", "GLY"], [common]);
    for (const empty of [false, true]) {
      const part = (offset) => build("alphafold3", text, {
        offset, tokens: 10, mapping: offset ? [[0, 0]] : empty ? [] : [[0, 0], [1, 1]],
      }).slot;
      const [slot] = packTemplateSlots([0, 1].map((chain) => ({ chain, slot: part(5 * chain) })));
      expect([...slotCodes({ template: slot, tokens: 10, asymId: [1, 1, 1, 1, 1, 2, 2, 2, 2, 2] })]).toEqual(
        [empty ? 21 : 0, empty ? 21 : 7, 21, 21, 21, 0, 21, 21, 21, 21],
      );
      expect(slot.atomMask.subarray(24, 48).some(Boolean)).toBe(false);
    }
    expect(build("alphafold3", cif(["ALA"], [common]), { query: "AAAA", queryTokens: 4, tokens: 4, mapping: [[0, 0]] })).toBe(null);
    expect(build("alphafold3", cif(["ALA"], [common]), { query: "AAAAA", queryTokens: 5, tokens: 5, mapping: [[0, 0]] }) !== null).toBe(true);
  });

  it("applies Protenix MSE unk_n typing and <5 mapped-atom drop", () => {
    for (const [name, type] of [["MSE", 20], ["SEP", 20], ["MET", 12]]) {
      const names = ["ALA", name];
      const text = cif(names, names.flatMap((_, i) => ["N", "CA", "C", "O", "CB"].map((a, j) => [i + 1, a, ".", 1, i + j, 0, 0])));
      const { slot } = build("protenix2", text, { mapping: [[0, 0], [1, 1]] });
      expect(slot.aatype[1]).toBe(type);
      if (type === 20) {
        expect(new Set(slot.atomPositions.filter((_, i) => i >= 72 && i < 144 && i % 3 === 0)).size).toBe(1);
      }
    }
    const four = ["N", "CA", "C", "O"].map((a, j) => [1, a, ".", 1, j, 0, 0]);
    const five = ["N", "CA", "C", "O", "CB"].map((a, j) => [1, a, ".", 1, j, 0, 0]);
    expect(build("protenix2", cif(["ALA"], four))).toBe(null);
    expect(build("protenix2", cif(["ALA"], five)) !== null).toBe(true);
  });

  it("uses float32 distance binning, identity fallback frame, and unresolved aligned restypes in boltz2TemplateFeatures", () => {
    for (const d of [3.249, 3.25, 3.251]) {
      const rows = [
        [1, "N", ".", 1, 1, 1, 1],
        [1, "CA", ".", 1, 2, 2, 2],
        [1, "C", ".", 1, 3, 2, 2],
        [1, "CB", ".", 1, 0, 0, 0],
        [3, "CB", ".", 1, d, 0, 0],
        [3, "CA", ".", 1, 14, 2, 3],
      ];
      const { slot } = build("boltz2", cif(["ALA", "GLY", "ALA"], rows), { tokens: 3, query: "AGA" });
      const f = boltz2TemplateFeatures(slot, new Float32Array(9).fill(1), 3);
      const width = f.length / 9;
      expect(f[2 * width + (d > 3.25 ? 1 : 0)]).toBe(1);
      expect([...f.slice(2 * width + 39, 2 * width + 43)]).toEqual([1, 1, 1, 0]);
      // Aligned unresolved glycine at token 1 keeps its restype one-hot (GLY=7 -> index 7+2=9)
      expect(f[width + 43 + 33 + 9]).toBe(1);
    }
  });

  it("resolves unlabelled polymer HETATM label_seq_id against _entity_poly_seq and ignores non-polymer HETATMs", () => {
    const text = [
      "data_het",
      "loop_",
      "_entity_poly_seq.entity_id",
      "_entity_poly_seq.num",
      "_entity_poly_seq.mon_id",
      "1 1 ALA",
      "1 2 MSE",
      "1 3 GLY",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_entity_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.auth_seq_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_atom_id",
      "_atom_site.label_alt_id",
      "_atom_site.occupancy",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "ATOM   1 A 1 1 ALA CA . 1 0 0 0",
      "HETATM 1 A . 2 MSE CA . 1 3.8 0 0",
      "ATOM   1 A 3 3 GLY CA . 1 7.6 0 0",
      "HETATM 2 A . 99 MSE CA . 1 20 0 0",
    ].join("\n");
    const { residues } = residuesFromCif(text, "A", templatePolicyFor(DIALECTS.alphafold3));
    expect(residues.map((r) => [r.resName, r.labelSeq])).toEqual([["ALA", 1], ["MSE", 2], ["GLY", 3]]);
  });
});
