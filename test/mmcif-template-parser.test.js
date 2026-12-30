import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { firstAtomSiteBlock, hasPolySeqTag, parseCIFAtoms, parseCIFPolySeq } from "../shared/input/mmcif-atoms.js";
import { buildTemplate, residuesFromCif, structureChains } from "../fold/input/template-source.js";
import { chosenAltLocs } from "../shared/af3/featurise/template-input.js";
import { ALPHAFOLD3, templatePolicyFor } from "../shared/af3/dialect.js";

describe("mmCIF template parser CIF 1.1 & C++ parity", () => {
  it("parses uppercase/mixed-case _atom_site and _entity_poly_seq headers and inline loop_ headers", () => {
    const cif = [
      "DATA_UPPER",
      "LOOP_ _ENTITY_POLY_SEQ.ENTITY_ID _ENTITY_POLY_SEQ.NUM _ENTITY_POLY_SEQ.MON_ID",
      "1 1 ALA",
      "1 2 GLY",
      "LOOP_ _ATOM_SITE.GROUP_PDB _ATOM_SITE.LABEL_ATOM_ID",
      "# header comment inside loop_",
      "_ATOM_SITE.LABEL_COMP_ID _ATOM_SITE.LABEL_ASYM_ID _ATOM_SITE.LABEL_ENTITY_ID _ATOM_SITE.LABEL_SEQ_ID",
      "_ATOM_SITE.CARTN_X _ATOM_SITE.CARTN_Y _ATOM_SITE.CARTN_Z",
      "ATOM CA GLY A 1 2 1.0 2.0 3.0",
      "DATA_OTHER",
      "_other.tag 1",
    ].join("\n") + "\n";

    assert.equal(firstAtomSiteBlock(cif).includes("DATA_OTHER"), false);
    assert.deepEqual(parseCIFPolySeq(cif).get("1"), [[1, "ALA"], [2, "GLY"]]);
    const atoms = parseCIFAtoms(cif);
    assert.equal(atoms.length, 1);
    assert.equal(atoms[0].name, "CA");
    assert.equal(atoms[0].resName, "GLY");
    assert.deepEqual([atoms[0].x, atoms[0].y, atoms[0].z], [1, 2, 3]);
    const res = residuesFromCif(cif, "A", templatePolicyFor(ALPHAFOLD3));
    assert.equal(res.sequence, "AG");
    assert.deepEqual(structureChains(cif), [{ chain: "A", residues: 1 }]);
    const built = buildTemplate({
      text: cif,
      chain: "A",
      query: "AG",
      tokens: 2,
      policy: templatePolicyFor(ALPHAFOLD3),
    });
    assert.equal(built.sequence, "AG");
    assert.equal(built.slot.covered, 2);
  });

  it("skips blank lines, full-line comments, and inline comments inside _atom_site and _entity_poly_seq loops", () => {
    const cif = [
      "data_c",
      "loop_",
      "_entity_poly_seq.entity_id",
      "_entity_poly_seq.num",
      "_entity_poly_seq.mon_id",
      "1 1 ALA # first residue",
      "",
      "# comment inside poly_seq",
      "1 2 GLY",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_entity_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "ATOM N ALA A 1 1 0.0 0.0 0.0 # inline comment",
      "",
      "# comment inside atom_site",
      "ATOM CA GLY A 1 2 1.5 0.0 0.0",
    ].join("\n") + "\n";

    assert.deepEqual(parseCIFPolySeq(cif).get("1"), [[1, "ALA"], [2, "GLY"]]);
    const atoms = parseCIFAtoms(cif);
    assert.deepEqual(atoms.map((a) => [a.name, a.resName, a.x]), [
      ["N", "ALA", 0],
      ["CA", "GLY", 1.5],
    ]);
  });

  it("handles multiline wrapped rows, multi-row lines, and semicolon text fields in loops", () => {
    const cif = [
      "data_wrap",
      "loop_",
      "_entity_poly_seq.entity_id",
      "_entity_poly_seq.num",
      "_entity_poly_seq.mon_id",
      "1 1",
      "ALA 1 2 GLY",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_entity_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "ATOM",
      ";CA",
      ";",
      "ALA A 1 1",
      "1.0 2.0 3.0 ATOM CB GLY A 1 2 4.0 5.0 6.0",
    ].join("\n") + "\n";

    assert.deepEqual(parseCIFPolySeq(cif).get("1"), [[1, "ALA"], [2, "GLY"]]);
    const atoms = parseCIFAtoms(cif);
    assert.deepEqual(atoms.map((a) => [a.name, a.resName, a.x, a.y, a.z]), [
      ["CA", "ALA", 1, 2, 3],
      ["CB", "GLY", 4, 5, 6],
    ]);
  });

  it("falls back from ?/. auth_* values to label_* and trims quoted whitespace in iCode/altLoc", () => {
    const cif = [
      "data_fb",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.auth_atom_id",
      "_atom_site.label_atom_id",
      "_atom_site.auth_comp_id",
      "_atom_site.label_comp_id",
      "_atom_site.auth_asym_id",
      "_atom_site.label_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.label_seq_id",
      "_atom_site.pdbx_PDB_ins_code",
      "_atom_site.label_alt_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "ATOM ? CA . ALA ? A . 5 ' ' ' ' 1.0 2.0 3.0",
    ].join("\n") + "\n";

    const [atom] = parseCIFAtoms(cif);
    assert.equal(atom.name, "CA");
    assert.equal(atom.resName, "ALA");
    assert.equal(atom.chain, "A");
    assert.equal(atom.resSeq, 5);
    assert.equal(atom.iCode, "");
    assert.equal(atom.altLoc, "");
  });

  it("drops atoms with missing Cartn_y or Cartn_z in residuesFromCif instead of keeping NaN or inventing 0", () => {
    const missingYZ = [
      "data_nan",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "ATOM N ALA A 1 1.0 ? 3.0",
      "ATOM CA ALA A 1 1.0 2.0 .",
      "ATOM C ALA A 1 1.0 2.0 3.0",
    ].join("\n") + "\n";

    const res = residuesFromCif(missingYZ, "A");
    assert.equal(res.residues.length, 1);
    assert.deepEqual([...res.residues[0].atoms.keys()], ["C"]);

    const noCoordCols = [
      "data_nocoord",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "ATOM CA ALA A 1",
    ].join("\n") + "\n";
    const [a] = parseCIFAtoms(noCoordCols);
    assert.equal(Number.isNaN(a.x), true);
    assert.equal(Number.isNaN(a.y), true);
    assert.equal(Number.isNaN(a.z), true);
    assert.equal(residuesFromCif(noCoordCols, "A").residues.length, 0);
  });

  it("rejects non-integer _entity_poly_seq.num values and does not treat loop_1/stop_1 as loop terminators", () => {
    const cif = [
      "data_num",
      "loop_",
      "_entity_poly_seq.entity_id",
      "_entity_poly_seq.num",
      "_entity_poly_seq.mon_id",
      "1 1.5 TRP",
      "1 1abc TYR",
      "1 1 ALA",
      "'loop_1' 1 GLY",
      "stop_1 2 SER",
      "'1 2' 3 VAL",
      "1 23 LEU",
    ].join("\n") + "\n";

    const seq = parseCIFPolySeq(cif);
    assert.deepEqual(seq.get("1"), [[1, "ALA"], [23, "LEU"]]);
    assert.deepEqual(seq.get("loop_1"), [[1, "GLY"]]);
    assert.deepEqual(seq.get("stop_1"), [[2, "SER"]]);
    assert.deepEqual(seq.get("1 2"), [[3, "VAL"]]);
  });

  it("never selects null in chosenAltLocs when occupancy is NaN", () => {
    const chosen = chosenAltLocs([
      { key: "1", altLoc: "B", occupancy: NaN },
      { key: "1", altLoc: "A", occupancy: NaN },
      { key: "2", altLoc: "A", occupancy: 0.4 },
      { key: "2", altLoc: "A", occupancy: NaN },
      { key: "2", altLoc: "B", occupancy: 0.1 },
    ]);
    assert.equal(chosen.get("1"), "A");
    assert.equal(chosen.get("2"), "A");
  });

  it("stops loops at mid-line unquoted CIF 1.1 terminators and finds mid-line loop_/data_ headers", () => {
    const midTag =
      "data_mid\n"
      + "loop_ _entity_poly_seq.entity_id _entity_poly_seq.num _entity_poly_seq.mon_id\n"
      + "1 1 ALA _other.a 1 GLY\n";
    assert.deepEqual([...parseCIFPolySeq(midTag).entries()], [["1", [[1, "ALA"]]]]);

    const midStop =
      "data_stop\n"
      + "loop_ _entity_poly_seq.entity_id _entity_poly_seq.num _entity_poly_seq.mon_id\n"
      + "1 1 ALA stop_ 1 2 GLY\n";
    assert.deepEqual([...parseCIFPolySeq(midStop).entries()], [["1", [[1, "ALA"]]]]);

    const midLoop =
      "data_ml\n"
      + "loop_ _entity_poly_seq.entity_id _entity_poly_seq.num _entity_poly_seq.mon_id\n"
      + ";1\n; 1 ALA loop_ _atom_site.group_PDB _atom_site.label_atom_id _atom_site.label_comp_id "
      + "_atom_site.label_asym_id _atom_site.label_seq_id _atom_site.Cartn_x _atom_site.Cartn_y _atom_site.Cartn_z\n"
      + "ATOM CA ALA A 1 1.0 2.0 3.0 _a.b 1 _c.d 2 _e.f 3 _g.h foo data_NEXT\n"
      + "_entity_poly_seq.num 99\n";
    const block = firstAtomSiteBlock(midLoop);
    assert.equal(block.includes("data_NEXT"), false);
    assert.equal(hasPolySeqTag(block), true);
    assert.deepEqual(parseCIFPolySeq(block).get("1"), [[1, "ALA"]]);
    const atoms = parseCIFAtoms(block);
    assert.equal(atoms.length, 1);
    assert.equal(atoms[0].name, "CA");
    assert.deepEqual([atoms[0].x, atoms[0].y, atoms[0].z], [1, 2, 3]);
  });

  it("handles whitespace auth_* fallback, float32 overflow, CRLF, prototype column names, and malformed text fields", () => {
    const crlfCif = [
      "data_edge",
      "loop_",
      "_atom_site.__proto__",
      "_atom_site.constructor",
      "_atom_site.group_PDB",
      "_atom_site.auth_atom_id",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "x y ATOM ' ' CA ALA A 1 1.0 2.0 3.0",
      "x y ATOM CB CB ALA A 1 1e40 2.0 3.0",
    ].join("\r\n") + "\r\n";

    const atoms = parseCIFAtoms(crlfCif);
    assert.equal(atoms.length, 2);
    assert.equal(atoms[0].name, "CA");
    const res = residuesFromCif(crlfCif, "A");
    assert.equal(res.residues.length, 1);
    assert.deepEqual([...res.residues[0].atoms.keys()], ["CA"]);

    const badPre = "data_b\n_note\n;abc\n;loop_\n_atom_site.group_PDB\n";
    assert.throws(() => parseCIFAtoms(badPre), /invalid mmCIF text field terminator/);

    const unterminatedPre = "data_u\n_note\n;abc\nstill open";
    assert.throws(() => parseCIFAtoms(unterminatedPre), /unterminated mmCIF text field/);

    const badInLoop =
      "data_bl\nloop_ _atom_site.group_PDB _atom_site.label_atom_id\nATOM\n;CA\n;extra\n";
    assert.throws(() => parseCIFAtoms(badInLoop), /invalid mmCIF text field terminator/);

    const unterminatedInLoop =
      "data_ul\nloop_ _atom_site.group_PDB _atom_site.label_atom_id\nATOM\n;CA\n";
    assert.throws(() => parseCIFAtoms(unterminatedInLoop), /unterminated mmCIF text field/);
  });
});
