import { describe, expect, it } from "./harness.js";
import {
  colabFoldChainTexts,
  colabFoldComplex,
  spreadOverCopies,
} from "../shared/af3/featurise/colabfold-a3m.js";
import { parseA3m } from "../shared/input/a3m.js";

const A = "ACDEFG";
const B = "KLMN";

const UNPAIRED_DIRECT = [
  "#6,4\t2,1",
  ">101", A + "----",
  ">u1", "ACDEFA" + "----",
  ">102", "------" + B,
  ">u2", "------" + "KLAN",
].join("\n") + "\n";

const UNPAIRED_WITH_QUERY = [
  "#6,4\t2,1",
  ">query", A + B,
  ">101", A + "----",
  ">u1", "ACDEFA" + "----",
  ">102", "------" + B,
  ">u2", "------" + "KLAN",
].join("\n") + "\n";

const PAIRED_AND_UNPAIRED = [
  "#6,4\t2,1",
  ">101\t102", A + B,
  ">p1", "ACDEFA" + "KLMQ",
  ">p2", "------" + "KLMA",
  ">101", A + "----",
  ">u1", "ACDqEFG" + "----",
  ">102", "------" + B,
  ">u2", "------" + "KLAN",
].join("\n") + "\n";

describe("ColabFold complex A3M unpaired copies", () => {
  it("strips cross-chain gap rows and leading gap row in unpaired-only A2B", () => {
    const out = colabFoldChainTexts(UNPAIRED_DIRECT, [A, A, B]);
    expect(out.pairedA3ms).toBe(null);
    expect(out.chainA3ms).toHaveLength(3);
    expect(out.chainA3ms[0]).toBe(out.chainA3ms[1]);

    const parsedA = parseA3m(out.chainA3ms[0]);
    const parsedB = parseA3m(out.chainA3ms[2]);
    expect(parsedA.query).toBe(A);
    expect(parsedA.sequences).toEqual([A, "ACDEFA"]);
    expect(parsedB.query).toBe(B);
    expect(parsedB.sequences).toEqual([B, "KLAN"]);
    expect(out.chainA3ms[2].startsWith(">102\n")).toBe(true);
  });

  it("strips cross-chain gap rows in unpaired-only A2B with a combined query row", () => {
    const out = colabFoldChainTexts(UNPAIRED_WITH_QUERY, [A, A, B]);
    expect(out.pairedA3ms).toBe(null);
    expect(out.chainA3ms).toHaveLength(3);
    expect(out.chainA3ms[0]).toBe(out.chainA3ms[1]);

    const parsedA = parseA3m(out.chainA3ms[0]);
    const parsedB = parseA3m(out.chainA3ms[2]);
    expect(parsedA.query).toBe(A);
    expect(parsedA.sequences).toEqual([A, A, "ACDEFA"]);
    expect(parsedB.query).toBe(B);
    expect(parsedB.sequences).toEqual([B, B, "KLAN"]);
    expect(out.chainA3ms.every((text) =>
      !parseA3m(text).sequences.some((row) => /^-+$/.test(row)))).toBe(true);
  });

  it("falls back to the chain's own query when an unpaired-only A2B file has no rows for chain B", () => {
    const onlyA = ["#6,4\t2,1", ">101", A + "----", ">u1", "ACDEFA" + "----"].join("\n") + "\n";
    const out = colabFoldChainTexts(onlyA, [A, A, B]);
    expect(out.pairedA3ms).toBe(null);
    expect(parseA3m(out.chainA3ms[0]).sequences).toEqual([A, "ACDEFA"]);
    expect(parseA3m(out.chainA3ms[2]).query).toBe(B);
    expect(parseA3m(out.chainA3ms[2]).sequences).toEqual([B]);
  });

  it("preserves gap rows in paired MSAs while stripping them in unpaired MSAs for A2B", () => {
    const out = colabFoldChainTexts(PAIRED_AND_UNPAIRED, [A, A, B]);
    expect(out.pairedA3ms).toHaveLength(3);
    expect(out.pairedA3ms[0]).toBe(out.pairedA3ms[1]);
    expect(out.pairedA3ms.map((text) => parseA3m(text).sequences)).toEqual([
      [A, "ACDEFA", "------"],
      [A, "ACDEFA", "------"],
      [B, "KLMQ", "KLMA"],
    ]);
    expect(out.chainA3ms).toHaveLength(3);
    expect(out.chainA3ms[0]).toBe(out.chainA3ms[1]);
    expect(parseA3m(out.chainA3ms[0]).query).toBe(A);
    expect(parseA3m(out.chainA3ms[2]).query).toBe(B);
    expect(out.chainA3ms.every((text) =>
      !parseA3m(text).sequences.some((row) => /^-+$/.test(row)))).toBe(true);
  });

  it("preserves paired gap rows for paired-only A2B without an unpaired block", () => {
    const pairedOnly = [
      "#6,4\t2,1",
      ">101\t102", A + B,
      ">p1", "ACDEFA" + "KLMQ",
      ">p2", "------" + "KLMA",
    ].join("\n") + "\n";
    const out = colabFoldChainTexts(pairedOnly, [A, A, B]);
    expect(out.pairedA3ms.map((text) => parseA3m(text).sequences)).toEqual([
      [A, "ACDEFA", "------"],
      [A, "ACDEFA", "------"],
      [B, "KLMQ", "KLMA"],
    ]);
    expect(out.chainA3ms.map((text) => parseA3m(text).sequences)).toEqual([[A], [A], [B]]);
  });

  it("handles homomers (A2) and no-copy heterodimers (A1B1)", () => {
    const homomer = ["#6\t2", ">101", A, ">u1", "ACDEFA"].join("\n") + "\n";
    const a2 = colabFoldChainTexts(homomer, [A, A]);
    expect(a2.pairedA3ms).toBe(null);
    expect(a2.chainA3ms).toHaveLength(2);
    expect(a2.chainA3ms[0]).toBe(a2.chainA3ms[1]);
    expect(parseA3m(a2.chainA3ms[0]).sequences).toEqual([A, "ACDEFA"]);

    // Unpaired-only without copies returns null so caller uses its merged reader
    expect(colabFoldComplex(UNPAIRED_DIRECT, [A, B])).toBe(null);
    expect(colabFoldChainTexts(UNPAIRED_DIRECT, [A, B])).toBe(null);

    // Paired + unpaired without copies keeps paired gap rows and strips unpaired gap rows
    const a1b1 = colabFoldChainTexts(PAIRED_AND_UNPAIRED, [A, B]);
    expect(a1b1.pairedA3ms.map((text) => parseA3m(text).sequences)).toEqual([
      [A, "ACDEFA", "------"],
      [B, "KLMQ", "KLMA"],
    ]);
    expect(a1b1.chainA3ms.every((text) =>
      !parseA3m(text).sequences.some((row) => /^-+$/.test(row)))).toBe(true);
  });

  it("respects keepGapRows explicitly in spreadOverCopies", () => {
    const pairedBlock = [
      "#6,4\t2,1",
      ">101\t102", A + B,
      ">p1", "ACDEFA" + "KLMQ",
      ">p2", "------" + "KLMA",
    ].join("\n") + "\n";
    const kept = spreadOverCopies([pairedBlock], [A, B], [A, A, B], true);
    expect(parseA3m(kept[0]).sequences).toEqual([A, "ACDEFA", "------"]);
    expect(parseA3m(kept[2]).sequences).toEqual([B, "KLMQ", "KLMA"]);

    const stripped = spreadOverCopies([UNPAIRED_DIRECT], [A, B], [A, A, B], false);
    expect(parseA3m(stripped[0]).sequences).toEqual([A, "ACDEFA"]);
    expect(parseA3m(stripped[2]).sequences).toEqual([B, "KLAN"]);
  });
});
