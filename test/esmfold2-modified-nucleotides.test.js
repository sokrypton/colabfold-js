import { describe, expect, it } from "./harness.js";
import { parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";
import { featuriseForEsmfold2 } from "../shared/esmfold2/featurise.js";

// Minimal modified nucleotide CCDs carrying a leaving 5' OP3 atom and non-zero 3D conformer coords.
const MOD_NUC_CIF = (code, parent) => `data_${code}
_chem_comp.id ${code}
_chem_comp.type "RNA LINKING"
_chem_comp.mon_nstd_parent_comp_id ${parent}
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
P   P 0 N  0.0  0.0  0.0
OP1 O 0 N  1.5  0.0  0.0
OP2 O 0 N  0.0  1.5  0.0
OP3 O 0 Y -1.5  0.0  0.0
O5' O 0 N  0.0  0.0  1.5
C5' C 0 N  1.0  1.0  1.5
C1' C 0 N  2.5  1.0  1.5
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
P OP1 DOUB
P OP2 SING
P OP3 SING
P O5' SING
O5' C5' SING
C5' C1' SING
`;

function atomNamesOf(esm) {
  const names = [];
  for (let a = 0; a < esm.liveAtoms; a += 1) {
    let s = "";
    for (let c = 0; c < 4; c += 1) {
      const v = esm.refAtomNameChars[a * 4 + c];
      if (v > 0) s += String.fromCharCode(v + 32);
    }
    names.push(s.trim());
  }
  return names;
}

describe("ESMFold2 modified nucleotide leaving atoms and refPos", () => {
  it("drops 5' OP3 on 3'-terminal modified RNA and DNA while keeping OP3 on a lone 1-residue nucleotide", () => {
    const omg = parseCcdComponent(MOD_NUC_CIF("OMG", "G"));
    const rna3 = featuriseForEsmfold2({
      sequence: "ACUG",
      chainKinds: ["rna"],
      modifications: [{ chain: 0, position: 4, ...omg }],
    });
    expect(atomNamesOf(rna3).includes("OP3")).toBe(false);

    const di = parseCcdComponent(MOD_NUC_CIF("DI", "?"));
    const dna3 = featuriseForEsmfold2({
      sequence: "ACTG",
      chainKinds: ["dna"],
      modifications: [{ chain: 0, position: 4, ...di }],
    });
    expect(atomNamesOf(dna3).includes("OP3")).toBe(false);

    const rnaSingle = featuriseForEsmfold2({
      sequence: "G",
      chainKinds: ["rna"],
      modifications: [{ chain: 0, position: 1, ...omg }],
    });
    expect(atomNamesOf(rnaSingle).includes("OP3")).toBe(true);
  });

  it("preserves conformer refPos on atomised modified nucleotides with unknown parent while still zeroing standard N/DN", () => {
    const inosine = parseCcdComponent(MOD_NUC_CIF("I", "?"));
    const esm = featuriseForEsmfold2({
      sequence: "ACNU",
      chainKinds: ["rna"],
      modifications: [{ chain: 0, position: 3, ...inosine }],
    });
    const modSpan = esm.batch.modifiedSpans[0];
    let maxAbs = 0;
    for (let a = 0; a < esm.liveAtoms; a += 1) {
      const tok = esm.atomToToken[a];
      if (tok >= modSpan.from && tok < modSpan.from + modSpan.count) {
        maxAbs = Math.max(maxAbs, Math.abs(esm.refPos[a * 3]), Math.abs(esm.refPos[a * 3 + 1]), Math.abs(esm.refPos[a * 3 + 2]));
      }
    }
    expect(maxAbs).toBeGreaterThan(0.5);

    // Unatomised standard unknown nucleotide 'N' must still keep zeroed refPos
    const stdUnk = featuriseForEsmfold2({ sequence: "ACNU", chainKinds: ["rna"] });
    let unkMax = 0;
    for (let a = 0; a < stdUnk.liveAtoms; a += 1) {
      if (stdUnk.atomToToken[a] === 2) {
        unkMax = Math.max(unkMax, Math.abs(stdUnk.refPos[a * 3]), Math.abs(stdUnk.refPos[a * 3 + 1]), Math.abs(stdUnk.refPos[a * 3 + 2]));
      }
    }
    expect(unkMax).toBe(0);
  });
});
