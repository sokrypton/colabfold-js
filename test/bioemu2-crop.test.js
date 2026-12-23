import { readFileSync } from "node:fs";
import { describe, expect, it } from "./harness.js";
import { jobFromJson } from "../fold/input/job-json.js";
import { bioemu2JobFromAf3Json, featuriseBioemu2 } from "../shared/bioemu2/featurise.js";
import { BioEmu2Graph } from "../shared/bioemu2/graph.js";
import { checkPhysicality } from "../shared/bioemu2/physicality.js";

/**
 * 🔴 A CROP'S GAPS ARE NOT PEPTIDE BONDS. A job's `modelResidueNumbering` (colabfold-cpp's prepare-input) gives each
 * residue of a cropped chain its model position; a gap in it is a deleted stretch. residue_index steps over it, and
 * no C-N or O3'-P link is inferred (graph.js: the steering tables' bonds), expected or measured (physicality.js)
 * across one - colabfold-cpp's featurise/bioemu2_crop_test.cpp and colabfold-jax's test_crop_gaps_physicality are
 * the same case. The page does not fold a crop: its job reader refuses one rather than join the pieces.
 */
const ccd = (code) => readFileSync(new URL(`../tools/fixtures/ccd/${code}.cif`, import.meta.url), "utf8");
const KEPT = [2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 19];
const job = (numbering) => ({
  sequences: [{ protein: { id: "A", sequence: "GGGGGGGGGGG" } }, { protein: { id: "B", sequence: "GGGGG" } },
              { dna: { id: "C", sequence: "ACGTA" } }],
  ...(numbering ? { modelResidueNumbering: { A: KEPT, C: [1, 2, 5, 6, 7] } } : {}),
});

// an ideal, fully extended glycine backbone of n residues, shifted by `shift` along y
function extended(n, shift) {
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => { const l = Math.hypot(...a); return a.map((v) => v / l); };
  const place = (a, b, c, length, angle, torsion) => {
    const t = angle * Math.PI / 180;
    const x = torsion * Math.PI / 180;
    const bc = unit(sub(c, b));
    const nv = unit(cross(sub(b, a), bc));
    const m = cross(nv, bc);
    const d = [-length * Math.cos(t), length * Math.sin(t) * Math.cos(x), length * Math.sin(t) * Math.sin(x)];
    return [0, 1, 2].map((i) => c[i] + d[0] * bc[i] + d[1] * m[i] + d[2] * nv[i]);
  };
  const t = 111.2 * Math.PI / 180;
  let N = [0, shift, 0];
  let CA = [1.458, shift, 0];
  let C = [1.458 - 1.525 * Math.cos(t), shift + 1.525 * Math.sin(t), 0];
  const out = [];
  for (let r = 0; r < n; r += 1) {
    out.push({ N, CA, C, O: place(N, CA, C, 1.231, 120.5, 0) });
    const next = place(N, CA, C, 1.329, 116.2, 180);
    const nextCa = place(CA, C, next, 1.458, 121.7, 180);
    C = place(C, next, nextCa, 1.525, 111.2, 180);
    N = next;
    CA = nextCa;
  }
  return out;
}

describe("a cropped BioEmu2 job", () => {
  for (const cropped of [false, true]) {
    it(`${cropped ? "keeps" : "has no"} gaps in residue_index, the bond graph and the physicality report`, () => {
      const { features, atomKeys, topology } = featuriseBioemu2(bioemu2JobFromAf3Json(job(cropped)), { ccd });
      expect(Array.from(features.residue_index)).toEqual(cropped
        ? [0, 1, 2, 3, 8, 9, 10, 11, 15, 16, 17, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22]
        : Array.from({ length: 21 }, (_, i) => i));
      expect(topology.modelResidueIdx !== undefined).toBe(cropped);
      const { bonds } = new BioEmu2Graph(topology);
      const { names, residueIdx } = topology;
      const across = (x, y) => bonds.filter(([a, b]) => residueIdx[a] !== residueIdx[b]
        && ((names[a] === x && names[b] === y) || (names[a] === y && names[b] === x))).length;
      expect(across("C", "N")).toBe(cropped ? 12 : 14);
      expect(across("O3'", "P")).toBe(cropped ? 3 : 4);
      // the WHOLE chain's coordinates, the deleted residues left out: a link across a gap is a C-N of 14-19 A
      const wholeA = extended(19, 0);
      const wholeB = extended(5, 30);
      const coords = Float64Array.from(atomKeys.flatMap(([chain, r, name], i) => (chain === "A"
        ? wholeA[KEPT[r - 1] - 1][name] : chain === "B" ? wholeB[r - 1][name] : [100 + 2 * i, 100, 100])));
      const [report] = checkPhysicality(topology, bonds, [coords], "no_violations", []);
      expect(report.stats.bad_bonds_backbone).toBe(cropped ? 0 : 2);
      expect(report.stats.bonds_mismatch).toBe(0);
      expect(report.ok).toBe(cropped);
      if (cropped) {
        // a link across the gap is an unexpected bond; a lost real one, a missing bond
        const at = (chain, r, name) => atomKeys.findIndex((k) => k[0] === chain && k[1] === r && k[2] === name);
        const extra = [...bonds, [at("A", 4, "C"), at("A", 5, "N")]];
        expect(checkPhysicality(topology, extra, [coords], "no_violations", [])[0].stats.bonds_mismatch).toBe(1);
        const lost = bonds.filter(([a, b]) => !(a === at("A", 1, "C") && b === at("A", 2, "N")));
        expect(checkPhysicality(topology, lost, [coords], "no_violations", [])[0].stats.bonds_mismatch).toBe(1);
      }
    });
  }

  it("refuses a numbering colabfold-cpp refuses, in its words", () => {
    const with_ = (numbering) => () => bioemu2JobFromAf3Json({ ...job(false), modelResidueNumbering: numbering });
    expect(with_({ A: [1, 2] })).toThrow(/modelResidueNumbering length differs from sequence for A/);
    expect(with_({ A: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10] })).toThrow(/modelResidueNumbering must contain increasing integers in 1\.\.99999/);
    expect(with_({ A: [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] })).toThrow(/modelResidueNumbering must contain increasing integers in 1\.\.99999/);
    expect(with_({ A: [1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] })).toThrow(/modelResidueNumbering must contain integers/);
    expect(with_([1])).toThrow(/modelResidueNumbering must map chain IDs to residue numbers/);
  });

  it("is refused by the page's job reader, where a numbering without a gap is not", () => {
    const text = (numbering) => JSON.stringify({ dialect: "alphafold3", version: 2, modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: "GGGGG" } }], modelResidueNumbering: numbering });
    expect(() => jobFromJson(text({ A: [1, 2, 5, 6, 7] }))).toThrow(/modelResidueNumbering crops chain A \(model position 2 then 5\)/);
    expect(jobFromJson(text({ A: [3, 4, 5, 6, 7] })).entities.length).toBe(1);
  });
});
