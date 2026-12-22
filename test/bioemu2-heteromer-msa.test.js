import { describe, expect, it } from "./harness.js";
import { bioemu2JobFromAf3Json, featuriseBioemu2, GAP } from "../shared/bioemu2/featurise.js";

/**
 * A heteromer's MSA is stock BioEmu2's paired assembly (bioemu2/msa/colabfold.py tokenize_msa) whatever the paired
 * alignment holds: a chain with no paired rows makes the paired depth 0, so the query row is followed by every chain's
 * own unpaired rows, the shorter chains gapped. Before, a heteromer with no paired MSA fell to the homomer path, lined
 * the chains' rows up by index and cut them to the shallowest chain (here: the query alone).
 */
const noCcd = () => { throw new Error("unexpected CCD lookup"); };
const A = ">q\nACDEF\n>h1\nACDEG\n>h2\nACDEH\n>h3\nACDEI\n>h4\nACDEK\n";
const job = (pairedA, pairedB) => bioemu2JobFromAf3Json({
  name: "heteromer", modelSeeds: [1],
  sequences: [
    { protein: { id: "A", sequence: "ACDEF", unpairedMsa: A, pairedMsa: pairedA, templates: [] } },
    { protein: { id: "B", sequence: "GHP", unpairedMsa: "", pairedMsa: pairedB, templates: [] } },
  ],
});
const T = 8;
const rows = (features) => features.msa.length / T;

describe("a BioEmu2 heteromer's MSA", () => {
  for (const [what, pairedA] of [["with no paired alignment", ""], ["with paired rows on one chain only", ">q\nACDEF\n>p1\nACDEW\n>p2\nACDEY\n"]]) {
    it(`keeps every unpaired row ${what}, the other chain gapped`, () => {
      const { features } = featuriseBioemu2(job(pairedA, ""), { ccd: noCcd });
      expect(rows(features)).toBe(5);
      for (let t = 0; t < T; t += 1) expect(features.msa_paired[t]).toBe(1);
      for (let s = 1; s < 5; s += 1) {
        for (let t = 0; t < T; t += 1) {
          expect(features.msa_paired[s * T + t]).toBe(0);
          expect(features.msa[s * T + t] === GAP).toBe(t >= 5);
        }
      }
    });
  }

  it("puts the paired rows first when every chain has them", () => {
    const { features } = featuriseBioemu2(job(">q\nACDEF\n>p1\nACDEW\n>p2\nACDEY\n", ">q\nGHP\n>p1\nGHW\n>p2\nGHY\n"),
                                          { ccd: noCcd });
    expect(rows(features)).toBe(7);
    for (let s = 0; s < 3; s += 1) for (let t = 0; t < T; t += 1) expect(features.msa_paired[s * T + t]).toBe(1);
    for (let s = 3; s < 7; s += 1) for (let t = 0; t < T; t += 1) expect(features.msa_paired[s * T + t]).toBe(0);
  });
});
