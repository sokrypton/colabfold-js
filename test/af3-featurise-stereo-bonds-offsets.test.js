import { describe, expect, it } from "./harness.js";
import { componentStereoCentres, featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";
import { STANDARD_COMPONENTS } from "../shared/af3/featurise/standard-components.js";
import { OPENBIND0, PROTENIX2, ROSETTAFOLD3 } from "../shared/af3/dialect.js";

function decodeAtomName(chars, slot) {
  let out = "";
  for (let i = 0; i < 4; i += 1) {
    const code = chars[slot * 4 + i];
    if (code > 0) out += String.fromCharCode(code + 32);
  }
  return out;
}

describe("AF3 featurise stereo centres, multi-residue nonMetal, bond guards, and freeResidue offsets", () => {
  it("treats deuterium D as hydrogen and uses -|charge| for charged carbon in componentStereoCentres", () => {
    // Deuterated chiral carbon C(F)(Cl)(Br)(D) with 3D tetrahedral geometry:
    // if D is not treated as H in heavyOnly, implicit H gets added on top of explicit D,
    // turning a 4-coordinate chiral centre into a 5-coordinate non-chiral centre.
    const deuteratedGraph = {
      names: ["C1", "F1", "CL1", "BR1", "D1"],
      elements: ["C", "F", "CL", "BR", "D"],
      charges: [0, 0, 0, 0, 0],
      conformer: [[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]],
      bonds: [
        ["C1", "F1", "SING"],
        ["C1", "CL1", "SING"],
        ["C1", "BR1", "SING"],
        ["C1", "D1", "SING"],
      ],
    };
    const deuteratedAtoms = [
      { name: "C1", x: 0, y: 0, z: 0 },
      { name: "F1", x: 1, y: 1, z: 1 },
      { name: "CL1", x: -1, y: -1, z: 1 },
      { name: "BR1", x: -1, y: 1, z: -1 },
    ];
    expect(componentStereoCentres(deuteratedGraph, deuteratedAtoms, 0, 4)[0]).toBe(true);

    // Heavy-only carbocation [C+](F)(Cl)(=O): valence is 4 and charge +1 lowers carbon valence to 3,
    // so 0 implicit H (3 neighbours, not chiral). With `shift = atom.charge` (+1), carbon got valence 5
    // -> 1 bogus implicit H -> 4 neighbours -> falsely marked chiral.
    const carbocationGraph = {
      names: ["C1", "F1", "CL1", "O1"],
      elements: ["C", "F", "CL", "O"],
      charges: [1, 0, 0, 0],
      conformer: [[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1]],
      bonds: [
        ["C1", "F1", "SING"],
        ["C1", "CL1", "SING"],
        ["C1", "O1", "DOUB"],
      ],
    };
    const carbocationAtoms = [
      { name: "C1", x: 0, y: 0, z: 0 },
      { name: "F1", x: 1, y: 1, z: 1 },
      { name: "CL1", x: -1, y: -1, z: 1 },
      { name: "O1", x: -1, y: 1, z: -1 },
    ];
    expect(componentStereoCentres(carbocationGraph, carbocationAtoms, 0, 4)[0]).toBe(false);
  });

  it("checks the addressed residue in nonMetal() for multi-residue ligands under OpenBind-0", () => {
    // Residue 1 has atom X1 = Zn (metal), residue 2 has atom X1 = C (non-metal).
    // Bonding protein residue 1 to ligand residue 2's X1 (carbon) must atomise the protein residue
    // and retain the covalent bond; searching from atom 0 wrongly saw residue 1's Zn!
    const multiLigand = {
      code: "MLG",
      atoms: [
        { name: "X1", element: 30, charge: 2, x: 0, y: 0, z: 0, leaving: false },
        { name: "X1", element: 6, charge: 0, x: 3, y: 0, z: 0, leaving: false },
      ],
      bonds: [],
      residues: [
        { code: "ZN", from: 0, count: 1 },
        { code: "CAR", from: 1, count: 1 },
      ],
    };
    const batch = featuriseProtein("AA", {
      ...OPENBIND0,
      ligands: [multiLigand],
      bonds: [{ from: { asym: 0, residue: 1, atom: "CB" }, to: { asym: 1, residue: 2, atom: "X1" } }],
    });
    // Protein residue 1 (ALA, 5 heavy atoms) must be atomised: 5 + 1 (res 2) + 2 (ligand) = 8 tokens.
    expect(batch.tokens).toBe(8);
  });

  it("refuses explicit non-backbone bonds between adjacent polymer residues on covalent bonds in Protenix", () => {
    expect(() => featuriseProtein("CC", {
      ...PROTENIX2,
      bonds: [{ from: { asym: 0, residue: 1, atom: "SG" }, to: { asym: 0, residue: 2, atom: "SG" } }],
    })).toThrow(/non-backbone bond between adjacent polymer residues/);
  });

  it("allocates bondMatrix for zero-internal-bond modified residues when atomizedBackboneBonds is enabled", () => {
    const singleAtomMod = {
      chain: 0,
      position: 2,
      code: "MOD",
      oneLetter: "X",
      type: "L-PEPTIDE LINKING",
      atoms: [
        { name: "N", element: 7, charge: 0, x: 0, y: 0, z: 0, leaving: false },
        { name: "C", element: 6, charge: 0, x: 2, y: 0, z: 0, leaving: false },
      ],
      bonds: [],
    };
    const batch = featuriseProtein("AAA", {
      ...ROSETTAFOLD3,
      modifications: [singleAtomMod],
    });
    expect(batch.bondMatrix !== undefined).toBe(true);
    // Token 0 (ALA 1) linked to token 1 (MOD N); token 2 (MOD C) linked to token 3 (ALA 3).
    expect(batch.bondMatrix[0 * batch.tokens + 1]).toBe(1);
    expect(batch.bondMatrix[2 * batch.tokens + 3]).toBe(1);
  });

  it("uses ligandStart[k] offsets in restore and unresolvedLeavingAtoms when a free standard CCD residue precedes another ligand", () => {
    const freeAla = parseCcdComponent(STANDARD_COMPONENTS.ALA);
    const secondLig = {
      code: "LIG",
      atoms: [
        { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0, leaving: false },
        { name: "O1", element: 8, charge: 0, x: 1.4, y: 0, z: 0, leaving: true },
      ],
      bonds: [{ from: 0, to: 1, order: 1 }],
    };
    // With ccdRestype (Protenix), freeAla takes 1 token (index 2), so secondLig starts at token 3 (not 2 + 6 = 8!).
    // With elementAtomNames + unresolvedLeavingAtoms, restore and unresolvedMask must index token 3, not token 8.
    const batch = featuriseProtein("AA", {
      ...PROTENIX2,
      declaredBondLeavingAtoms: false,
      elementAtomNames: true,
      unresolvedLeavingAtoms: true,
      keepLigandLeavingAtoms: true,
      ligands: [freeAla, secondLig],
      bonds: [{ from: { asym: 0, residue: 1, atom: "CB" }, to: { asym: 2, residue: 1, atom: "C1" } }],
    });
    // Tokens: 2 polymer + 1 freeAla + 2 secondLig = 5 tokens.
    expect(batch.tokens).toBe(5);
    // Display name on secondLig atom 0 (token 3, slot 0) must be restored to "C1" (not left as element name "C").
    expect(decodeAtomName(batch.displayAtomNameChars, 3 * batch.dense)).toBe("C1");
    // Leaving atom O1 on secondLig (token 4, slot 0) must be masked out in predDenseAtomMask.
    expect(batch.predDenseAtomMask[4 * batch.dense]).toBe(0);
  });
});
