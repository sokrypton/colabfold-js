import test from "node:test";
import assert from "node:assert/strict";

import { featuriseBioemu2, bioemu2JobFromAf3Json } from "../shared/bioemu2/featurise.js";
import { splitA3mByChains } from "../shared/bioemu2/inputs.js";

function assertMsaEqual(a, b) {
  assert.equal(a.msaRows, b.msaRows, "msaRows");
  for (const key of ["msa", "msa_paired", "deletion_value", "has_deletion", "deletion_mean", "profile", "msa_mask"]) {
    assert.deepEqual(a.features[key], b.features[key], `mismatch in ${key}`);
  }
}

test("monomer A3M with Stockholm '.' padding matches dot-free A3M", () => {
  const a3mDot = [
    ">q", "A..CDEF",
    ">h1", "A..cdCDEF",
    ">h2", "Acd..CDEF",
    ">h3", "Ac.dCDEF",
    ">h4", "..A....C-EF..",
    ">h5", "---...--",
    ">h6", "ab..ACDEF",
    ">h7", "Acd.-DEF",
    ">h8", "ACDEFcd..",
  ].join("\n") + "\n";
  const a3mClean = [
    ">q", "ACDEF",
    ">h1", "AcdCDEF",
    ">h2", "AcdCDEF",
    ">h3", "AcdCDEF",
    ">h4", "AC-EF",
    ">h5", "-----",
    ">h6", "abACDEF",
    ">h7", "Acd-DEF",
    ">h8", "ACDEFcd",
  ].join("\n") + "\n";

  const fDot = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "dot",
    modelSeeds: [1],
    sequences: [{ protein: { id: "A", sequence: "ACDEF", unpairedMsa: a3mDot } }],
  }));
  const fClean = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "clean",
    modelSeeds: [1],
    sequences: [{ protein: { id: "A", sequence: "ACDEF", unpairedMsa: a3mClean } }],
  }));
  assertMsaEqual(fDot, fClean);
});

test("heteromer paired + unpaired A3M with '.' padding filters all-gap/dot rows and deduplicates query", () => {
  const fDot = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "het_dot",
    modelSeeds: [1],
    sequences: [
      {
        protein: {
          id: "A",
          sequence: "ACDEF",
          pairedMsa: ">q\nA..CDEF\n>p1\nA..C-EF\n>allgap\n---...--\n",
          unpairedMsa: ">q\nA..CDEF\n>u1\nAc.dCDEF\n",
        },
      },
      {
        protein: {
          id: "B",
          sequence: "GHP",
          pairedMsa: ">q\nG.HP\n>p1\nG.a-P\n>allgap\n-.-.\n",
          unpairedMsa: ">q\nG.HP\n>u1\nG..HP\n",
        },
      },
    ],
  }));
  const fClean = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "het_clean",
    modelSeeds: [1],
    sequences: [
      {
        protein: {
          id: "A",
          sequence: "ACDEF",
          pairedMsa: ">q\nACDEF\n>p1\nAC-EF\n>allgap\n-----\n",
          unpairedMsa: ">q\nACDEF\n>u1\nAcdCDEF\n",
        },
      },
      {
        protein: {
          id: "B",
          sequence: "GHP",
          pairedMsa: ">q\nGHP\n>p1\nGa-P\n>allgap\n---\n",
          unpairedMsa: ">q\nGHP\n>u1\nGHP\n",
        },
      },
    ],
  }));
  assert.equal(fDot.msaRows, 3);
  assertMsaEqual(fDot, fClean);
});

test("splitA3mByChains skips '.' padding so chain column boundaries stay aligned", () => {
  const mergedDot = [
    ">q", "A..CDEF..GHP",
    ">h1", "A..cdCDEF..G.ab.HP",
    ">h2", "...A..C-EF...G..H-..",
    ">allgap", "---...-----..",
  ].join("\n") + "\n";
  const mergedClean = [
    ">q", "ACDEFGHP",
    ">h1", "AcdCDEFGabHP",
    ">h2", "AC-EFGH-",
    ">allgap", "--------",
  ].join("\n") + "\n";

  const [aDot, bDot] = splitA3mByChains(mergedDot, [5, 3]);
  const [aClean, bClean] = splitA3mByChains(mergedClean, [5, 3]);

  const fDot = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "split_dot",
    modelSeeds: [1],
    sequences: [
      { protein: { id: "A", sequence: "ACDEF", unpairedMsa: aDot, pairedMsa: aDot } },
      { protein: { id: "B", sequence: "GHP", unpairedMsa: bDot, pairedMsa: bDot } },
    ],
  }));
  const fClean = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "split_clean",
    modelSeeds: [1],
    sequences: [
      { protein: { id: "A", sequence: "ACDEF", unpairedMsa: aClean, pairedMsa: aClean } },
      { protein: { id: "B", sequence: "GHP", unpairedMsa: bClean, pairedMsa: bClean } },
    ],
  }));
  assertMsaEqual(fDot, fClean);
});

test("invalid MSA characters alongside '.' are still rejected", () => {
  assert.throws(
    () => featuriseBioemu2(bioemu2JobFromAf3Json({
      name: "bad",
      modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: "ACDEF", unpairedMsa: ">q\nACDEF\n>bad\nA..*DEF\n" } }],
    })),
    /is not an MSA residue/,
  );
});
