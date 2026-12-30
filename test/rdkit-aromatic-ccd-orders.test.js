import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";
import { rdkitAromatic } from "../shared/chem/component.js";

const AROM_BENZENE_CIF = `data_AR1
_chem_comp.id AR1
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
AR1 C1 C 0  1.400  0.000 0.000
AR1 C2 C 0  0.700  1.212 0.000
AR1 C3 C 0 -0.700  1.212 0.000
AR1 C4 C 0 -1.400  0.000 0.000
AR1 C5 C 0 -0.700 -1.212 0.000
AR1 C6 C 0  0.700 -1.212 0.000
AR1 H1 H 0  2.480  0.000 0.000
AR1 H2 H 0  1.240  2.148 0.000
AR1 H3 H 0 -1.240  2.148 0.000
AR1 H4 H 0 -2.480  0.000 0.000
AR1 H5 H 0 -1.240 -2.148 0.000
AR1 H6 H 0  1.240 -2.148 0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
AR1 C1 C2 AROM Y
AR1 C2 C3 AROM Y
AR1 C3 C4 AROM Y
AR1 C4 C5 AROM Y
AR1 C5 C6 AROM Y
AR1 C6 C1 AROM Y
AR1 C1 H1 SING N
AR1 C2 H2 SING N
AR1 C3 H3 SING N
AR1 C4 H4 SING N
AR1 C5 H5 SING N
AR1 C6 H6 SING N
`;

const QUAD_BOND_CIF = `data_QD1
_chem_comp.id QD1
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
QD1 C1 C 0 0.000 0.000 0.000
QD1 C2 C 0 1.200 0.000 0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
QD1 C1 C2 QUAD N
`;

describe("rdkitAromatic CCD bond order preservation", () => {
  it("preserves AROM bond orders from CCD components", () => {
    const comp = rdkitAromatic(parseCcdComponent(AROM_BENZENE_CIF));
    assert.deepEqual(comp.bonds.map((b) => b.order), [4, 4, 4, 4, 4, 4]);
  });

  it("preserves QUAD bond orders from CCD components", () => {
    const comp = rdkitAromatic(parseCcdComponent(QUAD_BOND_CIF));
    assert.deepEqual(comp.bonds.map((b) => b.order), [4]);
  });
});
