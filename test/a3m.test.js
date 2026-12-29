import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { describe, expect, it } from "./harness.js";
import { blankChainColumns, parseA3m } from "../shared/input/a3m.js";
import { mergeRowAlignedChainA3ms, mergeUnpairedChainA3ms } from "../shared/input/chains.js";

describe("A3M parser", () => {
  it("parses the uploaded homolog-rich alignment", async() => {
    const text = await readFile(resolve("tools/fixtures/test.a3m"), "utf8");
    const alignment = parseA3m(text);
    expect(alignment.depth).toBe(8076);
    expect(alignment.length).toBe(59);
    expect(alignment.query).toBe("PIAQIHILEGRSDEQKETLIREVSEAISRSLDAPLTSVRVIITEMAKGHFGIGGELASK");
    expect(alignment.deletionMatrix[0]).toEqual(new Array(59).fill(0));
  });

  it("accepts a query-only alignment", () => {
    const alignment = parseA3m(">query\nACDEFGHIK\n");
    expect(alignment.depth).toBe(1);
    expect(alignment.query).toBe("ACDEFGHIK");
  });

  it("removes lowercase insertions and records their counts", () => {
    const alignment = parseA3m(">query\nACDE\n>hit\nAcgC-E\n");
    expect(alignment.sequences).toEqual(["ACDE", "AC-E"]);
    expect(alignment.deletionMatrix).toEqual([
      [0, 0, 0, 0],
      [0, 2, 0, 0],
    ]);
  });

  it("supports multiline FASTA records and comments", () => {
    const alignment = parseA3m("# metadata\n>query\nAC\nDE\n>hit\nAC\n-E\n");
    expect(alignment.sequences).toEqual(["ACDE", "AC-E"]);
  });

  it("rejects rows with inconsistent aligned lengths", () => {
    expect(() => parseA3m(">query\nACDE\n>bad\nACD\n")).toThrow(/aligned length 3; expected 4/);
  });

  // 🔴 A ROW LONGER THAN ONE CHUNK. The residues are assembled from a code
  // buffer in blocks of 4096, because spreading a whole row into
  // String.fromCharCode's arguments blows the stack on a long enough one - and
  // a3m rows are not bounded by anything this module controls. A row that
  // straddles the boundary is the case the chunking exists for.
  it("assembles a row longer than the chunk it is built in", () => {
    const query = "AC".repeat(3000);                              // 6000 residues
    const alignment = parseA3m(`>query\n${query}\n>hit\n${query}\n`);
    expect(alignment.length).toEqual(6000);
    expect(alignment.sequences[0]).toEqual(query);
    expect(alignment.sequences[1]).toEqual(query);
  });

  it("rejects a residue outside the aligned alphabet", () => {
    expect(() => parseA3m(">query\nACDE\n>bad\nAC*E\n"))
      .toThrow(/invalid residue "\*"/);
    // ...including one past the code table's end, which is a separate branch.
    expect(() => parseA3m(">query\nACDE\n>bad\nAC\u00c5E\n"))
      .toThrow(/invalid residue/);
  });

  it("resolves UniRef's ambiguity letters as AF2 and AF3 do, in the raw row too", () => {
    // B and Z to the acid, U to cysteine, J and O to unknown - a real UniRef90 search carries them, and AF3's own
    // pipeline jobs were refused on a "B"
    const alignment = parseA3m(">query\nACDEFG\n>hit\nBZUJOa-\n");
    expect(alignment.sequences[1]).toEqual("DECXX-");
    expect(alignment.rawSequences[1]).toEqual("DECXXa-");
    expect(alignment.deletionMatrix[1]).toEqual([0, 0, 0, 0, 0, 1]);
    // a nucleic alignment's letters are its caller's to read
    expect(parseA3m(">q\nACGU\n>r\nBCGU\n", { anyLetter: true }).sequences[1]).toEqual("BCGU");
  });

  it("ignores Stockholm/Infernal dot insertion-column gaps without counting them as insertions", () => {
    const alignment = parseA3m(">query\nAC..DE\n>hit1\nAc.gC-E..\n>hit2\n..AC..DE\n");
    expect(alignment.query).toEqual("ACDE");
    expect(alignment.sequences).toEqual(["ACDE", "AC-E", "ACDE"]);
    expect(alignment.deletionMatrix).toEqual([
      [0, 0, 0, 0],
      [0, 2, 0, 0],
      [0, 0, 0, 0],
    ]);
    expect(parseA3m(">q\nAC.GU\n>r\nA..C-U\n", { anyLetter: true }).sequences[1]).toEqual("AC-U");
  });

  it("strips trailing lowercase insertions even when followed by Stockholm dots across chain boundaries", () => {
    const paired = mergeRowAlignedChainA3ms([
      ">q1\nACDE\n>h1\nACDEab..\n",
      ">q2\nFGHI\n>h2\nFGHIcd..\n",
    ]);
    const parsedPaired = parseA3m(paired);
    expect(parsedPaired.sequences[1]).toEqual("ACDEFGHI");
    // Trailing `ab..` on chain 1 must not spill into chain 2's first column deletion count; last chain's tail stays (dots normalized).
    expect(parsedPaired.deletionMatrix[1]).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
    expect(parsedPaired.rawSequences[1]).toEqual("ACDEFGHIcd");

    const merged = mergeUnpairedChainA3ms([
      ">q1\nACDE\n>h1\nACDEab..\n",
      ">q2\nFGHI\n>h2\nFGHIcd..\n",
    ]);
    const parsed = parseA3m(merged);
    expect(parsed.sequences[2]).toEqual("ACDE----");
    // Trailing `ab..` on chain 1 must not spill into chain 2's first column deletion count.
    expect(parsed.deletionMatrix[2]).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
    expect(parsed.rawSequences[2]).toEqual("ACDE----");
    // All-dot query or all-dot hit row must still be rejected cleanly.
    expect(() => parseA3m(">q\n....\n")).toThrow();
    expect(() => parseA3m(">q\nACDE\n>h\n....\n")).toThrow();
  });

  it("handles Stockholm dots consistently across Protenix, Boltz-2, Chai-1, and BioEmu2 chain splitting", async () => {
    const { boltzChainMsa } = await import("../shared/af3/featurise/family-msa.js");
    const { chaiServerTable } = await import("../shared/af3/featurise/chai-pool.js");
    const { af3BatchFromA3m } = await import("../shared/af3/featurise/batch.js");
    const { mergeJobAlignments } = await import("../shared/input/chains.js");
    const { splitA3mByChains } = await import("../shared/bioemu2/inputs.js");

    const dottedA3m = ">q\nAC..DEF\n>h1\nA.c.C-EF\n>h2\nACDEF\n";
    const { alignment } = mergeJobAlignments(
      { unpaired: [dottedA3m], paired: [null] },
      ["ACDEF"],
      ["protein"],
    );
    const { batch: pxBatch } = af3BatchFromA3m("ACDEF", alignment, { familyMsa: "protenix", protenixUnpairedMsa: true });
    // h2 duplicates q once '.' is ignored, so Protenix keeps only query + q + h1 (3 rows) and counts only 'c' (del=1 at col 1).
    expect(pxBatch.sequences).toEqual(3);
    expect(Array.from(pxBatch.deletionMatrix.subarray(0, 5))).toEqual([0, 0, 0, 0, 0]);
    expect(Array.from(pxBatch.deletionMatrix.subarray(5, 10))).toEqual([0, 0, 0, 0, 0]);
    expect(Array.from(pxBatch.deletionMatrix.subarray(10, 15))).toEqual([0, 1, 0, 0, 0]);
    expect(Array.from(pxBatch.deletionMean)).toEqual([0, 0.5, 0, 0, 0]);

    // Boltz-2: all-gap row with dots is skipped; dot-differing duplicate is deduplicated.
    const boltzRows = boltzChainMsa(">q\nAC..DEF\n>gap\n--..---\n", ">q\nACDEF\n>dup\nA.C.D.E.F\n>h1\nA-DEF\n");
    expect(boltzRows.length).toEqual(2);

    // Chai-1: all-gap row with dots is skipped; unpaired duplicate differing only in dots is not duplicated.
    const chaiRows = chaiServerTable(">q\nAC..DEF\n>gap\n--..---\n", ">q\nACDEF\n>dup\nACDEF\n>h1\nA-DEF\n");
    expect(chaiRows.map((r) => r.seq)).toEqual(["ACDEF", "A-DEF"]);

    // Merged paired A3M emits dot-free raw rows so downstream splitA3mByChains preserves chain boundaries.
    const mergedPaired = mergeRowAlignedChainA3ms([
      ">q1\nAC..DE\n>h1\nAC..DE\n",
      ">q2\nFGHI\n>h2\nFGHI\n",
    ]);
    const split = splitA3mByChains(mergedPaired, [4, 4]);
    expect(parseA3m(split[0]).sequences).toEqual(["ACDE", "ACDE"]);
    expect(parseA3m(split[1]).sequences).toEqual(["FGHI", "FGHI"]);
  });
});

describe("an alignment with one chain's columns blanked", () => {
  // 🔴 THE PER-CHAIN "NO ALIGNMENT" REACHED THE SEARCH PATH ONLY. Each
  // searched chain has its own a3m, so turning one off there is a
  // substitution; a pasted or uploaded alignment is ONE text over the
  // concatenated chains and the setting did nothing at all - an existing job
  // with an alignment in the box folded with it however the entity rows were
  // set. Reported that way.
  const chains = ["AAAA", "CCCC"];
  const a3m = [">q", "AAAACCCC", ">h1", "AAAAccGGGG", ">h2", "WWWWYYYY"].join("\n");

  it("gaps the chain that is off and leaves the other alone", () => {
    const out = blankChainColumns(a3m, chains, [false, true]).split("\n");
    expect(out[1]).toBe("AAAACCCC");            // the query stands: it is what the chain IS
    expect(out[3]).toBe("AAAA----");
    expect(out[5]).toBe("WWWW----");
  });

  it("counts columns on the uppercase and the dashes, never the insertions", () => {
    // 🔴 AN INSERTION IS NOT A COLUMN. `cc` sits before column 4, which is
    // the SECOND chain's first - so blanking the FIRST chain keeps it, and
    // counting it as a column would slide the span and blank the wrong
    // residues on every row that has an insertion in it.
    const out = blankChainColumns(a3m, chains, [true, false]).split("\n");
    expect(out[3]).toBe("----ccGGGG");
    expect(out[5]).toBe("----YYYY");
  });

  it("is the identity when every chain wants its alignment", () => {
    expect(blankChainColumns(a3m, chains, [false, false])).toBe(a3m);
    expect(blankChainColumns(a3m, chains, [])).toBe(a3m);
  });

  it("does not count Stockholm dots as aligned columns when blanking chains", () => {
    const dotted = [">q", "AAAACCCC", ">h1", "AA..AA.c.GGGG", ">h2", "..WWWWYYYY"].join("\n");
    const firstOff = blankChainColumns(dotted, chains, [true, false]).split("\n");
    expect(firstOff[3]).toBe("----.c.GGGG");
    expect(firstOff[5]).toBe("----YYYY");
    const secondOff = blankChainColumns(dotted, chains, [false, true]).split("\n");
    expect(secondOff[3]).toBe("AA..AA----");
    expect(secondOff[5]).toBe("..WWWW----");
  });
});
