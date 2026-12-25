import { readFileSync } from "node:fs";
import { describe, expect, it } from "./harness.js";
import { DIALECTS, featuriserDialect } from "../shared/af3/dialect.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { af3BatchFromA3m, canonicallyNamedLigand } from "../shared/af3/featurise/batch.js";
import { parseCcdComponent, ligandChain } from "../shared/af3/featurise/ccd-component.js";
import { applyConstraints } from "../shared/af3/featurise/constraints.js";
import {
  applyBoltzMsa, applyProtenixMsa, applyRf3Msa, boltzChainMsa,
} from "../shared/af3/featurise/family-msa.js";
import {
  chosenAltLocs, identityMap, templateSlot, templateSlotAtom37,
} from "../shared/af3/featurise/template-input.js";
import { residuesFromCif } from "../fold/input/template-source.js";
import {
  AF3_DENSE, boltz2TemplateFeatures, multichainMaskFor, rosettafold3TemplateFeatures, templateGeometry,
} from "../shared/af3/featurise/template-features.js";
import { smilesComponent } from "../shared/chem/component.js";
import { parseSmiles } from "../shared/chem/smiles.js";
import { parseCIFAtoms, parseCIFPolySeq } from "../shared/input/mmcif-atoms.js";
import { parseA3m, unixLineEnds } from "../shared/input/a3m.js";
import { makeA3mFeatures } from "../shared/input/a3m-features.js";
import { makeQueryOnlyFeatures } from "../shared/input/query-only-features.js";
import {
  deduplicateUnpairedAgainstPaired, mergeRowAlignedChainA3ms, mergeUnpairedChainA3ms,
  pairA3msBySpecies, splitComplexA3mByChain,
} from "../shared/input/chains.js";
import { jobFromJson, jobInputJson } from "../fold/input/job-json.js";
import {
  featuriseForEsmfold2, languageModelInput, tokeniseForEsmc,
} from "../shared/esmfold2/featurise.js";
import { representativeAtoms } from "../shared/esmfold2/representative-atoms.js";
import {
  bioemu2JobFromAf3Json, featuriseBioemu2, parseContacts,
} from "../shared/bioemu2/featurise.js";
import { splitA3mByChains } from "../shared/bioemu2/inputs.js";
import { parseSimpleYaml } from "../shared/bioemu2/potentials-yaml.js";
import { potentialSpecs } from "../shared/bioemu2/potentials.js";
import { groupedSoftmax, schedule, systematicResample } from "../shared/bioemu2/sampler.js";
import { buildBatch } from "../shared/rfd4p/pipeline/index.js";
import { evaluateSelection } from "../shared/rfd4p/conditions.js";
import {
  parseAtomSiteCif, processSampleToAtoms, toCifString, toPdbString,
} from "../shared/rfd4p/output.js";

const loadCcdText = (code) => readFileSync(
  new URL(`../tools/fixtures/ccd/${code}.cif`, import.meta.url),
  "utf8",
);
const loadCcd = (code) => parseCcdComponent(loadCcdText(code));

const MSE_CIF = `data_MSE
_chem_comp.id MSE
_chem_comp.type 'L-PEPTIDE LINKING'
_chem_comp.mon_nstd_parent_comp_id MET
_chem_comp.one_letter_code M
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
MSE N   N  0 N  0.000  0.000  0.000
MSE CA  C  0 N  1.458  0.000  0.000
MSE C   C  0 N  2.009  1.420  0.000
MSE O   O  0 N  1.251  2.390  0.000
MSE CB  C  0 N  1.988 -0.773 -1.212
MSE CG  C  0 N  3.504 -0.822 -1.244
MSE SE  SE 0 N  4.120 -1.780 -2.820
MSE CE  C  0 N  6.030 -1.610 -2.510
MSE OXT O  0 Y  3.340  1.540  0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
MSE N  CA  SING
MSE CA C   SING
MSE C  O   DOUB
MSE CA CB  SING
MSE CB CG  SING
MSE CG SE  SING
MSE SE CE  SING
MSE C  OXT SING
`;

const HARD_ANNOTATED_MMCIF = `data_hard_redteam
_entry.id HARD
_struct.title
;Multi-line title with 'quotes' and "double quotes"
spanning lines with symbols # and ; inside
;
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 SEP
1 3 CYS
1 4 GLY
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM   1  N  N   . ALA A 1 1 ?  0.000  0.000  0.000 1.00 20.0 -5 A 1
ATOM   2  C  CA  . ALA A 1 1 ?  1.458  0.000  0.000 1.00 20.0 -5 A 1
ATOM   3  C  C   . ALA A 1 1 ?  2.009  1.420  0.000 1.00 20.0 -5 A 1
ATOM   4  O  O   . ALA A 1 1 ?  1.251  2.390  0.000 1.00 20.0 -5 A 1
ATOM   5  C  CB  A ALA A 1 1 ?  1.988 -0.773 -1.212 0.70 20.0 -5 A 1
ATOM   6  C  CB  B ALA A 1 1 ?  1.999 -0.800  1.200 0.30 22.0 -5 A 1
HETATM 7  N  N   . SEP A 1 2 ?  3.330  1.520  0.000 1.00 18.0 -4 A 1
HETATM 8  C  CA  . SEP A 1 2 ?  4.010  2.810  0.000 1.00 18.0 -4 A 1
HETATM 9  C  C   . SEP A 1 2 ?  5.520  2.650  0.000 1.00 18.0 -4 A 1
HETATM 10 O  O   . SEP A 1 2 ?  6.040  1.540  0.000 1.00 18.0 -4 A 1
HETATM 11 C  CB  . SEP A 1 2 ?  3.560  3.620  1.210 1.00 18.0 -4 A 1
HETATM 12 O  OG  . SEP A 1 2 ?  4.120  4.910  1.210 1.00 18.0 -4 A 1
HETATM 13 P  P   . SEP A 1 2 ?  3.600  5.980  2.300 1.00 18.0 -4 A 1
ATOM   14 N  N   . CYS A 1 3 ?  6.200  3.790  0.000 1.00 15.0  0 A 1
ATOM   15 C  CA  . CYS A 1 3 ?  7.650  3.820  0.000 1.00 15.0  0 A 1
ATOM   16 C  C   . CYS A 1 3 ?  8.180  5.240  0.000 1.00 15.0  0 A 1
ATOM   17 O  O   . CYS A 1 3 ?  7.420  6.210  0.000 1.00 15.0  0 A 1
ATOM   18 C  CB  . CYS A 1 3 ?  8.200  3.050 -1.210 1.00 15.0  0 A 1
ATOM   19 S  SG  . CYS A 1 3 ?  9.990  3.050 -1.250 1.00 15.0  0 A 1
ATOM   20 N  N   . GLY A 1 4 ?  9.500  5.350  0.000 1.00 14.0 10 A 1
ATOM   21 C  CA  . GLY A 1 4 ? 10.170  6.640  0.000 1.00 14.0 10 A 1
ATOM   22 C  C   . GLY A 1 4 ? 11.680  6.490  0.000 1.00 14.0 10 A 1
ATOM   23 O  O   . GLY A 1 4 ? 12.200  5.380  0.000 1.00 14.0 10 A 1
HETATM 24 C  "C1'" . NAG B 2 . ? 15.000 0.000 0.000 1.00 25.0 101 B 1
HETATM 25 O  "O4'" . NAG B 2 . ? 16.400 0.000 0.000 1.00 25.0 101 B 1
HETATM 26 ZN ZN  . ZN  C 3 . ? 11.500 3.050 -1.250 1.00 12.0 201 C 1
ATOM   27 N  N   . ALA A 1 1 ? 99.000 99.000 99.000 1.00 99.0 -5 A 2
`;

const AF2_TABLES = {
  atom37ToAtom14: new Float32Array(21 * 37),
  atom37Mask: new Float32Array(21 * 37).fill(1),
};

function allFinite(arr) {
  for (let i = 0; i < arr.length; i += 1) {
    if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

describe("Hard red-team regression suite across all model families", () => {
  it("featurises a hard hetero-complex (protein + DNA + RNA + PTMs + branched glycan + SMILES + covalent bond + metal) across all 9 AF3 dialects", async() => {
    const sep = loadCcd("SEP");
    const tpo = loadCcd("TPO");
    const ptr = loadCcd("PTR");
    const mse = parseCcdComponent(MSE_CIF);
    const nag = loadCcd("NAG");
    const bma = loadCcd("BMA");
    const mg = loadCcd("MG");
    const smilesLig = await smilesComponent("CC(=O)N[C@@H](C)C(=O)[O-]", { code: "SML" });
    const glycan = ligandChain([nag, nag, bma]);

    const dialectNames = Object.keys(DIALECTS);
    expect(dialectNames.sort()).toEqual([
      "alphafold3", "boltz2", "chai1", "intellifold2", "mol1",
      "openbind0", "opendde", "protenix2", "rosettafold3",
    ]);

    for (const name of dialectNames) {
      const dialect = DIALECTS[name];
      const featOpts = featuriserDialect(dialect);
      const baseMods = [
        { chain: 0, position: 2, ...sep },
        { chain: 0, position: 4, ...tpo },
        { chain: 0, position: 6, ...ptr },
      ];
      if (featOpts.mseResidue !== null) {
        baseMods.push({ chain: 0, position: 7, ...mse });
      }
      const metalLinks = featOpts.declaredPolymerBonds === "ligand" ? [] : [
        { from: { asym: 0, residue: 3, atom: "SG" }, to: { asym: 5, residue: 1, atom: "MG" } },
      ];
      const batch = featuriseProtein("ASCTNYMG:ACGT:AUGC", {
        ...featOpts,
        chainKinds: ["protein", "dna", "rna"],
        modifications: baseMods,
        ligands: [glycan, smilesLig, mg],
        bonds: [
          { from: { asym: 0, residue: 5, atom: "ND2" }, to: { asym: 3, residue: 1, atom: "C1" } },
          { from: { asym: 3, residue: 1, atom: "O4" }, to: { asym: 3, residue: 2, atom: "C1" } },
          { from: { asym: 3, residue: 2, atom: "O4" }, to: { asym: 3, residue: 3, atom: "C1" } },
        ],
        coordinationBonds: metalLinks,
      });

      expect(batch.tokens > 40).toBe(true);
      expect(batch.dense).toBe(24);
      expect(allFinite(batch.refPos)).toBe(true);
      expect(allFinite(batch.refMask)).toBe(true);
      expect(allFinite(batch.predDenseAtomMask)).toBe(true);
      expect(batch.isDna.some((v) => v === 1)).toBe(true);
      expect(batch.isRna.some((v) => v === 1)).toBe(true);
      expect(batch.isLigand.some((v) => v === 1)).toBe(true);
      expect(batch.isModified.some((v) => v === 1)).toBe(true);
      expect(batch.bondMatrix !== undefined).toBe(true);
    }
  });

  it("applies Boltz-2 and Chai-1 contact/pocket constraints on hetero-complex batches", async() => {
    const lig = await smilesComponent("c1ccccc1O", { code: "PHN" });
    for (const family of ["boltz2", "chai1"]) {
      const dialect = DIALECTS[family];
      const batch = featuriseProtein("ACDEF:GHIK", {
        ...featuriserDialect(dialect),
        ligands: [lig],
      });
      const out = applyConstraints(batch, [
        { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 1, residue: 2 }, maxDistance: 6.5 },
        { kind: "pocket", binder: 2, contacts: [{ asym: 0, residue: 3 }], maxDistance: 5.0 },
      ], family, family);
      expect(out !== undefined).toBe(true);
    }
  });

  it("parses hard annotated mmCIFs (negative auth_seq_id, altlocs, missing fields, multiline blocks, HETATM, quoted names, multi-model) and builds AF2/AF3/RF3/Boltz-2 templates", () => {
    const atoms = parseCIFAtoms(HARD_ANNOTATED_MMCIF);
    // Model 2 (id 27) must be excluded; all 26 atoms of model 1 parsed.
    expect(atoms.length).toBe(26);
    expect(atoms[0].resSeq).toBe(-5);
    expect(atoms[0].altLoc).toBe("");
    expect(atoms[4].altLoc).toBe("A");
    expect(atoms[5].altLoc).toBe("B");
    expect(atoms[23].name).toBe("C1'");
    expect(atoms[24].name).toBe("O4'");
    expect(atoms[25].element).toBe("ZN");

    const polySeq = parseCIFPolySeq(HARD_ANNOTATED_MMCIF);
    expect(polySeq.get("1")).toEqual([[1, "ALA"], [2, "SEP"], [3, "CYS"], [4, "GLY"]]);

    // Altloc occupancy selection picks conformer A (0.70) over B (0.30).
    const chosen = chosenAltLocs(
      atoms.filter((a) => a.chain === "A").map((a) => ({
        key: `${a.resSeq}${a.iCode}`,
        altLoc: a.altLoc,
        occupancy: a.occupancy,
      })),
    );
    expect(chosen.get("-5")).toBe("A");

    // Template extraction & geometry across AF3, RF3, Boltz-2, and AF2 (atom37).
    const structure = residuesFromCif(HARD_ANNOTATED_MMCIF, "A");
    expect(structure.residues.length).toBe(4);
    const map = identityMap(structure);
    const slotAf3 = templateSlot({ structure, tokens: 4, map });
    const asymId = new Int32Array([1, 1, 1, 1]);
    const mask2d = multichainMaskFor(asymId, 4);

    const geom = templateGeometry(slotAf3, mask2d, 4, AF3_DENSE);
    expect(allFinite(geom.distogram)).toBe(true);
    expect(allFinite(geom.unitVector)).toBe(true);

    const rf3Feat = rosettafold3TemplateFeatures(slotAf3, mask2d, 4);
    expect(allFinite(rf3Feat)).toBe(true);

    const boltzFeat = boltz2TemplateFeatures(slotAf3, mask2d, 4);
    expect(allFinite(boltzFeat)).toBe(true);

    const slotAf2 = templateSlotAtom37({ structure, tokens: 4, map });
    expect(slotAf2.atomPositions.length).toBe(4 * 37 * 3);
    expect(allFinite(slotAf2.atomPositions)).toBe(true);
  });

  it("generates valid 3D conformers for hard SMILES (enantiomers, cis/trans, aromatic/Kekule, formal charges, deuterium, salts)", async() => {
    // Enantiomer pair must both embed with finite coordinates and opposite handedness.
    const rAla = await smilesComponent("N[C@H](C)C(=O)O", { code: "DAL" });
    const sAla = await smilesComponent("N[C@@H](C)C(=O)O", { code: "LAL" });
    expect(rAla.atoms.length).toBe(6);
    expect(sAla.atoms.length).toBe(6);
    const signedVol = (comp) => {
      const [n, c, me, co] = [comp.atoms[0], comp.atoms[1], comp.atoms[2], comp.atoms[3]];
      const ax = n.x - c.x, ay = n.y - c.y, az = n.z - c.z;
      const bx = me.x - c.x, by = me.y - c.y, bz = me.z - c.z;
      const cx = co.x - c.x, cy = co.y - c.y, cz = co.z - c.z;
      return ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
    };
    expect(Math.sign(signedVol(rAla))).toBe(-Math.sign(signedVol(sAla)));

    // Explicit deuterium merges cleanly into host heavy atom count.
    const dMethanol = parseSmiles("[2H]C([2H])([2H])O");
    expect(dMethanol.atoms.length).toBe(2);

    // Kekule vs aromatic caffeine match atom/bond counts.
    const arom = await smilesComponent("Cn1cnc2c1c(=O)n(C)c(=O)n2C", { code: "CF1" });
    const kek = await smilesComponent("CN1C=NC2=C1C(=O)N(C)C(=O)N2C", { code: "CF2" });
    expect(arom.atoms.length).toBe(kek.atoms.length);
    expect(arom.bonds.length).toBe(kek.bonds.length);

    // Cis/trans alkenes & charged salt fragment embed cleanly and deterministically.
    const cis = await smilesComponent("C/C=C\\C", { code: "CIS" });
    const trans = await smilesComponent("C/C=C/C", { code: "TRN" });
    const distEndToEnd = (comp) => {
      const a = comp.atoms[0], b = comp.atoms[3];
      return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
    };
    expect(distEndToEnd(trans) > distEndToEnd(cis)).toBe(true);

    const salt = await smilesComponent("[NH3+]CC(=O)[O-].[Na+]", { code: "SLT" });
    expect(salt.atoms.length).toBe(6);
    const named = canonicallyNamedLigand(salt);
    expect(named.atoms.every((a) => typeof a.name === "string" && a.name.length > 0)).toBe(true);
  });

  it("handles MSA/A3M edge cases across AF2 (monomer + multimer) and AF3/Boltz-2/RF3/Protenix", () => {
    const a3mChainA = unixLineEnds(
      ">query_A\r\nACDEF\r\n>tr|P00001|A_ECOLI OS=Escherichia coli OX=83333\r\nAcCD-F\r\n>tr|P00002|A_YEAST OS=Saccharomyces cerevisiae OX=559292\r\n-----",
    );
    const a3mChainB = unixLineEnds(
      ">query_B\nGHIK\n>tr|Q00001|B_ECOLI OS=Escherichia coli OX=83333\nGhhH-K\n>unpaired_only\nGHMK\n",
    );

    const parsedA = parseA3m(a3mChainA);
    expect(parsedA.sequences.length).toBe(3);
    expect(parsedA.sequences[1]).toBe("ACD-F");
    expect(parsedA.deletionMatrix[1][1]).toBe(1);

    // Species pairing & unpaired deduplication.
    const mergedPaired = pairA3msBySpecies([a3mChainA, a3mChainB]);
    expect(parseA3m(mergedPaired).sequences.length).toBe(2);
    const mergedUnpaired = mergeUnpairedChainA3ms([a3mChainA, a3mChainB]);
    const deduped = deduplicateUnpairedAgainstPaired(mergedUnpaired, mergedPaired);
    expect(deduped.length > 0).toBe(true);

    // Split complex A3M back into per-chain A3Ms and verify row-aligned merge round-trip.
    const pairedChains = splitComplexA3mByChain(mergedPaired, [5, 4]);
    expect(pairedChains.length).toBe(2);
    expect(parseA3m(pairedChains[0]).sequences[0]).toBe("ACDEF");
    expect(parseA3m(pairedChains[1]).sequences[0]).toBe("GHIK");
    const reMerged = mergeRowAlignedChainA3ms(pairedChains);
    expect(parseA3m(reMerged).sequences.length).toBe(2);

    // AF2 monomer & multimer A3M and query-only features.
    const af2Mono = makeA3mFeatures(a3mChainA, AF2_TABLES, { recycles: 1, randomSeed: 7 });
    expect(af2Mono[0].aatype.length).toBe(5);
    expect(allFinite(af2Mono[0].msaFeatures)).toBe(true);

    const af2Multi = makeQueryOnlyFeatures("ACDEFGHIK", AF2_TABLES, {
      recycles: 1,
      randomSeed: 7,
      chainAware: true,
      chainLengths: [5, 4],
    });
    expect(af2Multi[0].aatype.length).toBe(9);
    expect(af2Multi[0].asymId[0] !== af2Multi[0].asymId[5]).toBe(true);

    // AF3, Boltz-2, RF3, and Protenix MSA application on the same heteromer.
    const af3Result = af3BatchFromA3m("ACDEF:GHIK", { paired: mergedPaired, unpaired: deduped });
    expect(af3Result.batch.tokens).toBe(9);
    expect(allFinite(af3Result.batch.profile)).toBe(true);

    const boltzBatch = featuriseProtein("ACDEF:GHIK", featuriserDialect(DIALECTS.boltz2));
    applyBoltzMsa(boltzBatch, [
      boltzChainMsa(pairedChains[0], a3mChainA),
      boltzChainMsa(pairedChains[1], a3mChainB),
    ]);
    expect(allFinite(boltzBatch.profile)).toBe(true);

    const rf3Batch = featuriseProtein("ACDEF:GHIK", featuriserDialect(DIALECTS.rosettafold3));
    applyRf3Msa(rf3Batch, ["ACDEF", "GHIK"], ["protein", "protein"], pairedChains, [a3mChainA, a3mChainB]);
    expect(allFinite(rf3Batch.profile)).toBe(true);

    const protenixBatch = featuriseProtein("ACDEF:GHIK", featuriserDialect(DIALECTS.protenix2));
    applyProtenixMsa(protenixBatch, [
      { paired: pairedChains[0], unpaired: a3mChainA },
      { paired: pairedChains[1], unpaired: a3mChainB },
    ]);
    expect(allFinite(protenixBatch.profile)).toBe(true);
  });

  it("exercises ESMFold2 featurisation on hetero-complexes with PTMs, RNA, SMILES ligand, glycan, and covalent bond", async() => {
    const sep = loadCcd("SEP");
    const ptr = loadCcd("PTR");
    const nag = loadCcd("NAG");
    const sml = await smilesComponent("CC(O)C(=O)O", { code: "LAC" });

    const features = featuriseForEsmfold2({
      sequence: "ASCTNY:AUGC",
      chainKinds: ["protein", "rna"],
      modifications: [
        { chain: 0, position: 2, ...sep },
        { chain: 0, position: 6, ...ptr },
      ],
      ligands: [nag, sml],
      bonds: [
        { from: { asym: 0, residue: 5, atom: "ND2" }, to: { asym: 2, residue: 1, atom: "C1" } },
      ],
    });

    expect(features.tokens > 20).toBe(true);
    expect(allFinite(features.refPos)).toBe(true);
    expect(tokeniseForEsmc("ASCTNY").length).toBe(6);
    const lmInput = languageModelInput(features);
    expect(lmInput.ids.length > 0).toBe(true);
    const reps = representativeAtoms(features, features.tokens);
    expect(reps.length).toBe(features.tokens);
  });

  it("exercises BioEmu2 job parsing, featurisation, heteromer A3M splitting, contacts, YAML potentials, and SMC sampler", () => {
    const entities = [
      { type: "ligand", value: "GOL" },
      { type: "protein", value: "ACDEF" },
      { type: "protein", value: "GHIK" },
    ];
    const jsonText = jobInputJson({ name: "bioemu2-hard", seed: 11, entities });
    const parsedJob = jobFromJson(jsonText);
    expect(parsedJob.entities.length).toBe(3);

    const job = bioemu2JobFromAf3Json(JSON.parse(jsonText));
    const { features, atomKeys } = featuriseBioemu2(job, { ccd: loadCcdText });
    expect(atomKeys[0][0]).toBe("A");
    expect(features.asym_id.length).toBe(6 + 5 + 4);

    const [a3mA, a3mB] = splitA3mByChains(">q\nACDEFGHIK\n>h\nAcCDEFG-IK\n", [5, 4]);
    expect(a3mA.includes("AcCDEF")).toBe(true);
    expect(a3mB.includes("G-IK")).toBe(true);

    const contacts = parseContacts([
      { token1: { asym_id: "B", res_id: 1 }, token2: { asym_id: "C", res_id: 2 }, max_distance: 8.0 },
    ]);
    expect(contacts.length).toBe(1);

    const yaml = readFileSync(
      new URL("../tools/fixtures/bioemu2/potentials/bonds-and-clashes.yaml", import.meta.url),
      "utf8",
    );
    const specs = potentialSpecs(parseSimpleYaml(yaml));
    expect(specs.length >= 1).toBe(true);

    const sched = schedule(10);
    expect(sched.length).toBe(11);
    const w = groupedSoftmax(new Float64Array([0.1, 0.5, -0.2, 0.3]), 2);
    expect(Math.abs((w[0] + w[1]) - 1) < 1e-6).toBe(true);
    expect(Math.abs((w[2] + w[3]) - 1) < 1e-6).toBe(true);
    const idx = systematicResample(w, 2, new Float64Array([0.25, 0.75]));
    expect(idx.length).toBe(4);
  });

  it("exercises RFD4p pipeline on a hard annotated mmCIF (negative numbering, altlocs, multi-chain protein + ligand + Zn) and CIF/PDB round-trip", () => {
    const parsed = parseAtomSiteCif(HARD_ANNOTATED_MMCIF);
    expect(parsed.length).toBe(27);

    const res = buildBatch(HARD_ANNOTATED_MMCIF, { seed: 42 });
    expect(res.n > 0).toBe(true);
    expect(res.atoms.coord.length > 0).toBe(true);
    for (const [key, tensor] of Object.entries(res.batch)) {
      if (tensor?.data && (tensor.dtype === "float32" || tensor.dtype === "float64")) {
        expect(allFinite(tensor.data)).toBe(true, `non-finite value in RFD4p batch.${key}`);
      }
    }

    const n = res.n;
    const coors = new Float32Array(n * 37 * 3);
    const atomMask = new Uint8Array(n * 37);
    const residueType = new Int32Array(n).fill(1);
    for (let i = 0; i < n; i += 1) {
      for (const s of [0, 1, 2, 3, 4]) {
        atomMask[i * 37 + s] = 1;
        coors[(i * 37 + s) * 3 + 0] = i * 3.8 + s * 0.5;
      }
    }
    const structure = processSampleToAtoms({
      coors,
      atomMask,
      residueType,
      paddingMask: res.batch.padding_mask.data,
      insertionLogits: new Float32Array(n * n),
      inputAtoms: res.atoms,
      batch: res.batch,
    });
    const selAtoms = structure.atoms.map((a) => ({
      chain_id: a.chainId,
      res_name: a.resName,
      res_id: a.resId,
      atom_name: a.atomName,
    }));
    const sel = evaluateSelection(selAtoms, "A/*/*/*");
    expect(sel.some(Boolean)).toBe(true);

    const cifOut = toCifString(structure);
    expect(cifOut.includes("_atom_site.Cartn_x")).toBe(true);
    const pdbOut = toPdbString(structure);
    expect(pdbOut.includes("ATOM")).toBe(true);
  });
});
