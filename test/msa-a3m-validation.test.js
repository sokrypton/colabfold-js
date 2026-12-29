import { describe, expect, it } from "./harness.js";
import { makeA3mFeatures } from "../shared/input/a3m-features.js";
import { blankChainColumns } from "../shared/input/a3m.js";
import { AlphaFoldFixture } from "../shared/bundles/alphafold-fixture.js";
import { FileTensorStore } from "../shared/bundles/tensor-store.js";

describe("A3M feature option validation, blankChainColumns", () => {
  it("rejects invalid recycles, maxMsaSequences, maxExtraSequences, and maskFraction in makeA3mFeatures", async() => {
    const fixture = AlphaFoldFixture.fromStore(
      await FileTensorStore.open("test/fixtures/evoformer/model1-query-59-stack/manifest.json"),
    );
    const tables = await fixture.queryOnlyFeatureTables();
    const a3m = ">q\nACDEF\n>h1\nACDEG\n";
    for (const opts of [
      { recycles: -1 },
      { recycles: 1.5 },
      { recycles: Number.NaN },
      { maxMsaSequences: 0 },
      { maxMsaSequences: -4 },
      { maxMsaSequences: 2.5 },
      { maxExtraSequences: -1 },
      { maxExtraSequences: 0.5 },
      { maskFraction: -0.1 },
      { maskFraction: 1.1 },
      { maskFraction: Number.NaN },
      { maskFraction: Number.POSITIVE_INFINITY },
      { maskFraction: "0.15" },
    ]) {
      expect(() => makeA3mFeatures(a3m, tables, opts)).toThrow(RangeError);
    }
    const ok = makeA3mFeatures(a3m, tables, { recycles: 0, maxMsaSequences: 2, maxExtraSequences: 0, maskFraction: 0 });
    expect(ok.length).toBe(1);
  });

  it("handles wrapped multiline records, comments, and CRLF whitespace in blankChainColumns", () => {
    const a3m = [
      "#4,4\t1,1",
      ">q",
      "ACDE",
      "FGHI",
      ">h1",
      "AaCD",
      "EFgHIJ\r",
    ].join("\n");
    const out = blankChainColumns(a3m, ["ACDE", "FGHI"], [false, true]);
    const lines = out.split("\n");
    expect(lines[0]).toBe("#4,4\t1,1");
    expect(lines[2]).toBe("ACDE");
    expect(lines[3]).toBe("FGHI");
    expect(lines[5]).toBe("AaCD");
    // Column 3 ('E') belongs to chain 0; columns 4..7 ('F','H','I','J') and insertion 'g' belong to blanked chain 1
    expect(lines[6]).toBe("E----\r");
  });
});
