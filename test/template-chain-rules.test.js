// AlphaFold 3's multi-chain template rules (af3-any-model's AF3 batch on 1BRS A + D, 2026-12-09; colabfold-cuda#5):
// a template chain is read whole (_entity_poly_seq), so an aligned residue without coordinates keeps its restype with
// no atoms; and a chain a template does not cover is zeros, not the gap. The other families keep this port's rules
// (templateResolvedOnly, templateUncoveredChainGap) until each is held to its own featuriser.
import { test } from "node:test";
import assert from "node:assert/strict";
import { residuesFromCif } from "../fold/input/template-source.js";
import { firstAtomSiteBlock, parseCIFAtoms, parseCIFPolySeq } from "../shared/input/mmcif-atoms.js";
import { slotCodes, GAP_RESTYPE } from "../webgl/af3/trunk/template.js";
import { ALPHAFOLD3, BOLTZ2, templatePolicyFor } from "../shared/af3/dialect.js";

// a three-residue entity, residue 1 (ALA) unresolved; GLY 2 and SER 3 have atoms
const CIF = `data_t
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
_entity_poly_seq.hetero
1 1 ALA n
1 2 GLY n
1 3 SER n
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N GLY A 1 2 0.0 0.0 0.0 1.0 2 A 1
ATOM 2 C CA GLY A 1 2 1.5 0.0 0.0 1.0 2 A 1
ATOM 3 N N SER A 1 3 3.0 0.0 0.0 1.0 3 A 1
ATOM 4 C CA SER A 1 3 4.5 0.0 0.0 1.0 3 A 1
#
`;

test("the entity's whole sequence is read", () => {
  assert.deepEqual(parseCIFPolySeq(CIF).get("1"), [[1, "ALA"], [2, "GLY"], [3, "SER"]]);
});

test("AF3 keeps an unresolved residue (restype, no atoms); a family reading resolved residues only does not", () => {
  const whole = residuesFromCif(CIF, "A", templatePolicyFor(ALPHAFOLD3));
  assert.equal(whole.sequence, "AGS");
  assert.deepEqual(whole.residues.map((r) => [r.labelSeq, r.atoms.size]), [[1, 0], [2, 2], [3, 2]]);
  const resolved = residuesFromCif(CIF, "A", templatePolicyFor(BOLTZ2));
  assert.equal(resolved.sequence, "GS");
});

test("a chain a template does not cover: zeros for AF3, the gap where the family keeps it", () => {
  // tokens 0-1 chain 1 (covered: restypes 0 and 7), tokens 2-3 chain 2 (no template: GAP in the slot)
  const template = { aatype: [0, 7, GAP_RESTYPE, GAP_RESTYPE], atomMask: [1, 1, 0, 0], atomPositions: new Array(12).fill(0) };
  const input = { template, tokens: 4, slot: 0, firstEmpty: 1, asymId: [1, 1, 2, 2] };
  assert.deepEqual(Array.from(slotCodes(input)), [0, 7, 0, 0]);
  assert.deepEqual(Array.from(slotCodes({ ...input, templateUncoveredChainGap: true })), [0, 7, GAP_RESTYPE, GAP_RESTYPE]);
  // a covered chain's unaligned residue stays the gap under both
  const partial = { ...template, aatype: [0, GAP_RESTYPE, GAP_RESTYPE, GAP_RESTYPE] };
  assert.deepEqual(Array.from(slotCodes({ ...input, template: partial })), [0, GAP_RESTYPE, 0, 0]);
});

// colabfold-cpp #136: a poly_seq num that is not a whole number from 1 within int32 is skipped, and a label_seq_id past
// int32 is no label position (cpp template_seqid_ub_test.cpp, cases 1 and 2)
test("sequence ids out of range are skipped, not read (colabfold-cpp #136)", () => {
  const atom = (name, comp, seq, x) => `ATOM ${name} ${comp} A 1 ${seq} ${x} 0.0 0.0`;
  const head = "loop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
    + "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n";
  const polySeq = "data_t1\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
    + "1 ? TRP\n1 3000000000 TYR\n1 0 PHE\n1 1 ALA\n1 2 GLY\n#\n" + head
    + [atom("N", "ALA", 1, 0), atom("CA", "ALA", 1, 1.4), atom("C", "ALA", 1, 2),
       atom("N", "GLY", 2, 3.3), atom("CA", "GLY", 2, 4), atom("C", "GLY", 2, 5.4)].join("\n") + "\n#\n";
  assert.deepEqual(parseCIFPolySeq(polySeq).get("1"), [[1, "ALA"], [2, "GLY"]]);
  assert.equal(residuesFromCif(polySeq, "A", templatePolicyFor(ALPHAFOLD3)).sequence, "AG");
  const far = "data_t2\n" + head + [atom("CA", "ALA", 3000000000, 0), atom("CA", "GLY", -2147483648, 1)].join("\n") + "\n#\n";
  const read = residuesFromCif(far, "A");
  assert.equal(read.residues.length, 2);
  assert.ok(read.residues.every((residue) => Number.isNaN(residue.labelSeq)));
});

// colabfold-cpp #137: the reader is templates.h's - a quoted value ends at a quote followed by whitespace, so 'C1'' is one
// value; LOOP_ is a loop in any case; only the first _atom_site loop's first model is read
test("an mmCIF row read as CIF has it (colabfold-cpp #137)", () => {
  const cif = "data_t\nLOOP_\n_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
    + "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    + "ATOM N N ALA A 1 0.0 0.0 0.0\nATOM 'C'' CA ALA A 1 1.4 0.0 0.0\nATOM C \"C\" ALA A 1 2.0 1.4 0.0\n#\n"
    + "loop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
    + "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\nATOM CA GLY B 1 5 5 5\n#\n";
  const atoms = parseCIFAtoms(cif);
  assert.deepEqual(atoms.map((atom) => atom.name), ["N", "CA", "C"]);
  assert.deepEqual(atoms.map((atom) => atom.element), ["N", "C'", "C"]);
  assert.ok(atoms.every((atom) => atom.chain === "A" && atom.resName === "ALA"));
});

// colabfold-cpp #138: a semicolon text field is skipped whole - a loop written inside one is text, not atoms - and the
// sequence tables are the data_ block's that holds the atoms, not a later entry's
test("text fields skipped, sequence tables from the atoms' own block (colabfold-cpp #138)", () => {
  const head = "loop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
    + "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n";
  const atoms = "ATOM CA GLY A 1 2 1.0 0.0 0.0\nATOM CA SER A 1 3 2.0 0.0 0.0\n#\n";
  const fake = "_struct.title\n;\n" + head + "ATOM CA TRP Z 1 1 9.0 9.0 9.0\n;\n#\n";
  assert.deepEqual(parseCIFAtoms("data_t\n" + fake + head + atoms).map((atom) => atom.resName), ["GLY", "SER"]);
  const other = "data_other\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
    + "1 1 ALA\n1 2 GLY\n1 3 SER\n#\n";
  const cif = "data_t\n" + head + atoms + other;
  assert.equal(firstAtomSiteBlock(cif), "data_t\n" + head + atoms);
  const read = residuesFromCif(cif, "A", templatePolicyFor(ALPHAFOLD3));
  assert.equal(read.sequence, "GS");
  assert.equal(read.counted, 2);
});
