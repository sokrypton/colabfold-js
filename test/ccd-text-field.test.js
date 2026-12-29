import { describe, expect, it } from "./harness.js";
import { loopOf, parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";

// An mmCIF `;` text field (column one, to the next such line) is ONE value. colabfold-cpp's ccd.h loopOf reads it;
// this one read its lines as rows - a loop value written that way shifted every column after it, and a text field
// under _chem_comp.name before the atom loop became atoms of its own.
const component = (name) => `data_TXT
_chem_comp.id TXT
_chem_comp.name
;
a long name
over two lines
;
_chem_comp.type NON-POLYMER
#
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
TXT ${name} C 0 0.000 0.000 0.000
TXT O1 O 0 1.430 0.000 0.000
#
`;

describe("mmCIF text fields are one value, as colabfold-cpp reads them", () => {
  it("a scalar written as a text field", () => {
    const table = loopOf(component("C1"), "_chem_comp");
    expect(table.rows[0][table.columns.indexOf("name")]).toBe("a long name\nover two lines");
    expect(table.rows[0][table.columns.indexOf("type")]).toBe("NON-POLYMER");
  });
  it("a loop value written as a text field", () => {
    const parsed = parseCcdComponent(component("\n;C1\n;\n"));
    expect(parsed.atoms.map((a) => a.name)).toEqual(["C1", "O1"]);
    expect(parsed.atoms[1].x - parsed.atoms[0].x).toBeCloseTo(1.43, 6);
  });
  it("an unterminated text field is refused", () => {
    expect(() => loopOf("_chem_comp.id X\n_chem_comp.name\n;never closed\n", "_chem_comp"))
      .toThrow(/_chem_comp has an unterminated mmCIF text field/);
  });
});
