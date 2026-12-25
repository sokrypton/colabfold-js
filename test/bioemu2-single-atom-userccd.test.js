import { describe, expect, it } from "./harness.js";
import { bioemu2JobFromAf3Json, featuriseBioemu2 } from "../shared/bioemu2/featurise.js";
import { fetchComponents } from "../shared/bioemu2/inputs.js";

const ION_NO_COORDS = `data_ION
_chem_comp.id ION
_chem_comp_atom.comp_id ION
_chem_comp_atom.atom_id MG
_chem_comp_atom.type_symbol MG
_chem_comp_atom.charge 2
_chem_comp_atom.pdbx_leaving_atom_flag N
_chem_comp_atom.model_Cartn_x ?
_chem_comp_atom.model_Cartn_y ?
_chem_comp_atom.model_Cartn_z ?
_chem_comp_atom.pdbx_model_Cartn_x_ideal ?
_chem_comp_atom.pdbx_model_Cartn_y_ideal ?
_chem_comp_atom.pdbx_model_Cartn_z_ideal ?
#
`;

describe("BioEmu2 single-atom no-coords and inline userCCD", () => {
  it("places a single heavy atom with '?' coordinates at the origin", () => {
    const job = bioemu2JobFromAf3Json({
      sequences: [{ protein: { id: "A", sequence: "GG" } }, { ligand: { id: "B", ccdCodes: ["ION"] } }],
    });
    const { features, atomKeys } = featuriseBioemu2(job, { ccd: (code) => (code === "ION" ? ION_NO_COORDS : undefined) });
    const idx = atomKeys.findIndex(([c, , name]) => c === "B" && name === "MG");
    expect(idx).toBeGreaterThan(-1);
    expect(Array.from(features.template_coords.slice(idx * 3, idx * 3 + 3))).toEqual([0, 0, 0]);
  });

  it("carries inline userCCD onto the job and resolves it in fetchComponents without network", async () => {
    const raw = {
      sequences: [{ protein: { id: "A", sequence: "GG" } }, { ligand: { id: "B", ccdCodes: ["ION"] } }],
      userCCD: ION_NO_COORDS,
    };
    const job = bioemu2JobFromAf3Json(raw);
    expect(job.userCcd).toBe(ION_NO_COORDS);
    const lookup = await fetchComponents(job);
    expect(lookup("ION")).toBe(ION_NO_COORDS);
    const { atomKeys } = featuriseBioemu2(job, { ccd: lookup });
    expect(atomKeys.some(([c, , name]) => c === "B" && name === "MG")).toBe(true);
    expect(() => bioemu2JobFromAf3Json({ ...raw, userCCD: 42 })).toThrow(/userCCD is mmCIF text/);
  });
});
