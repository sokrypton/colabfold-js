import { describe, expect, it } from "./harness.js";
import { confidenceJson } from "../fold/output/prediction-results.js";
import { buildFoldArchive, summaryConfidencesJson } from "../fold/output/fold-archive.js";

const monomerPlddt = Float32Array.of(90, 85);

describe("null and non-finite ipTM export handling", () => {
  it("omits iptm and does not deflate ranking scores when monomer iptm is null (JSON round-trip of NaN)", () => {
    const roundTripped = JSON.parse(JSON.stringify({
      ptm: 0.85,
      iptm: Number.NaN,
      meanPlddt: 87.5,
    }));
    expect(roundTripped.iptm).toBe(null);

    const conf = JSON.parse(confidenceJson("AC", {
      ...roundTripped,
      plddt: monomerPlddt,
    }));
    expect(conf.ptm).toBe(0.85);
    expect("iptm" in conf).toBe(false);
    expect("ranking_confidence" in conf).toBe(false);

    const summary = JSON.parse(summaryConfidencesJson({
      confidence: { ...roundTripped, plddt: monomerPlddt },
      chainLengths: [2],
      tokenChainIds: ["A", "A"],
    }));
    expect(summary.ptm).toBe(0.85);
    expect("iptm" in summary).toBe(false);
    expect(summary.ranking_score).toBe(0.85);
  });

  it("omits iptm for NaN, undefined, empty string, and infinities", () => {
    for (const badIptm of [Number.NaN, undefined, "", Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const conf = JSON.parse(confidenceJson("AC", {
        plddt: monomerPlddt,
        meanPlddt: 87.5,
        ptm: 0.85,
        iptm: badIptm,
      }));
      expect("iptm" in conf).toBe(false);
      expect("ranking_confidence" in conf).toBe(false);

      const summary = JSON.parse(summaryConfidencesJson({
        confidence: { plddt: monomerPlddt, meanPlddt: 87.5, ptm: 0.85, iptm: badIptm },
        chainLengths: [2],
        tokenChainIds: ["A", "A"],
      }));
      expect("iptm" in summary).toBe(false);
      expect(summary.ranking_score).toBe(0.85);
    }
  });

  it("still emits valid multimer iptm === 0", () => {
    const conf = JSON.parse(confidenceJson("AC", {
      plddt: monomerPlddt,
      meanPlddt: 87.5,
      ptm: 0.85,
      iptm: 0,
    }));
    expect(conf.iptm).toBe(0);
    expect(conf.ranking_confidence).toBeCloseTo(0.17, 6);

    const summary = JSON.parse(summaryConfidencesJson({
      confidence: { plddt: monomerPlddt, meanPlddt: 87.5, ptm: 0.85, iptm: 0 },
      chainLengths: [1, 1],
      tokenChainIds: ["A", "B"],
    }));
    expect(summary.iptm).toBe(0);
    expect(summary.ranking_score).toBe(0.17);
  });

  it("emits valid multimer iptm === 0.72 and computes ranking scores cleanly", () => {
    const conf = JSON.parse(confidenceJson("AC", {
      plddt: monomerPlddt,
      meanPlddt: 87.5,
      ptm: 0.85,
      iptm: 0.72,
    }));
    expect(conf.iptm).toBe(0.72);
    expect(conf.ranking_confidence).toBeCloseTo(0.8 * 0.72 + 0.2 * 0.85, 6);

    const summary = JSON.parse(summaryConfidencesJson({
      confidence: { plddt: monomerPlddt, meanPlddt: 87.5, ptm: 0.85, iptm: 0.72 },
      chainLengths: [1, 1],
      tokenChainIds: ["A", "B"],
    }));
    expect(summary.iptm).toBe(0.72);
    expect(summary.ptm).toBe(0.85);
    expect(summary.ranking_score).toBe(0.75);
  });

  it("does not coerce null ptm, multimerScore, meanPlddt, or per-chain scores to 0", () => {
    const summary = JSON.parse(summaryConfidencesJson({
      confidence: {
        ptm: null,
        iptm: null,
        multimerScore: null,
        meanPlddt: null,
        plddt: null,
        chainPtm: { 1: 0.9, 2: null },
        chainIptm: { 1: null, 2: 0.42 },
        chainPairIptm: { "1|2": null },
      },
      chainLengths: [1, 1],
      tokenChainIds: ["A", "B"],
    }));
    expect("ptm" in summary).toBe(false);
    expect("iptm" in summary).toBe(false);
    expect("ranking_score" in summary).toBe(false);
    expect("mean_plddt" in summary).toBe(false);
    expect("fraction_disordered" in summary).toBe(false);
    expect(summary.chain_ptm).toEqual([0.9, null]);
    expect(summary.chain_iptm).toEqual([null, 0.42]);
    expect(summary.chain_pair_iptm).toEqual([[0.9, null], [null, null]]);

    // Null multimerScore with valid ptm falls back to ptm rather than 0
    const monoFallback = JSON.parse(summaryConfidencesJson({
      confidence: { ptm: 0.85, iptm: null, multimerScore: null },
      chainLengths: [2],
      tokenChainIds: ["A", "A"],
    }));
    expect(monoFallback.ranking_score).toBe(0.85);

    // Null confidence fields from a headless worker build a valid archive
    const pdb = "ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00 50.00           C\nEND\n";
    const files = buildFoldArchive({
      stem: "null_headless",
      model: "BioEmu2",
      settings: {},
      entities: [{ type: "protein", value: "A", copies: 1 }],
      prediction: {
        pdb,
        chainLengths: [1],
        confidence: { plddt: null, ptm: null, iptm: null, predictedAlignedError: null },
      },
    });
    expect(files.has("null_headless_summary_confidences_0.json")).toBe(false);
    expect(files.has("null_headless_full_data_0.json")).toBe(true);
  });
});
