import { strict as assert } from "node:assert";
import { describe, it } from "node:test";

import { loopOf, parseCcdComponent, userCcdCodes, userCcdMap } from "../shared/af3/featurise/ccd-component.js";

const MULTILINE_CCD = `data_ML1
_chem_comp.id
;ML1
;
_chem_comp.name
;A multiline
component name
;
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N 0.0 0.0 0.0
;O1
;
O 0 N 1.4 0.0 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 SING
`;

const TWO_ATOM_BASE = (charge, x2) => `data_BAD
_chem_comp.id BAD
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C ${charge} N 0.0 0.0 0.0
C2 C 0 N ${x2} 0.0 0.0
`;

describe("mmCIF multiline text blocks and numeric guards in CCD parsing", () => {
  it("parses semicolon multiline text blocks in _chem_comp and loops, and builds userCcdMap", () => {
    const parsed = parseCcdComponent(MULTILINE_CCD);
    assert.equal(parsed.code, "ML1");
    assert.deepEqual(parsed.atoms.map((a) => a.name), ["C1", "O1"]);
    assert.equal(parsed.bonds.length, 1);

    const map = userCcdMap(MULTILINE_CCD);
    assert.equal(map.has("ML1"), true);
    assert.deepEqual(userCcdCodes(MULTILINE_CCD), ["ML1"]);
  });

  it("rejects unterminated multiline mmCIF text blocks", () => {
    assert.throws(() => loopOf("data_X\n_chem_comp.name\n;unterminated\n", "_chem_comp"),
      /unterminated/i);
  });

  it("rejects non-finite and float32-overflow formal charges", () => {
    assert.throws(() => parseCcdComponent(TWO_ATOM_BASE("1e309", "1.5")), /charge/i);
    assert.throws(() => parseCcdComponent(TWO_ATOM_BASE("1e50", "1.5")), /charge/i);
    assert.throws(() => parseCcdComponent(TWO_ATOM_BASE("Infinity", "1.5")), /charge/i);
  });

  it("rejects float64-finite coordinates that overflow float32", () => {
    assert.throws(() => parseCcdComponent(TWO_ATOM_BASE("0", "1e100")), /usable x coordinate/i);
    assert.throws(() => parseCcdComponent(TWO_ATOM_BASE("0", "1e40")), /usable x coordinate/i);
  });
});
