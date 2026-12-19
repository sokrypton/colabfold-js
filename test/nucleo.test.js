/**
 * Nucleo (`nucleo1`, `nucleo_post_casp` v1.0.3, Apache 2.0) unit tests:
 * dialect flags, entity splitting (`entityKey: "chain"`), unknown nucleotide C1' rep atom,
 * dialect-scoped RNA & protein MSA merging, US-align RNA d0 & `ptm_rna`, template-free
 * loader cross-checks, and refusal on user-supplied templates.
 *
 * Runs purely on CPU with zero weight downloads.
 */
import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  ALPHAFOLD3, DIALECTS, NUCLEO1, PROTENIX2, dialectFor, featuriserDialect,
} from "../shared/af3/dialect.js";
import { createConfidenceShaders } from "../webgpu/af3/confidence/confidence.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { applyNucleoMsa, applyProtenixMsa } from "../shared/af3/featurise/family-msa.js";
import { mergeJobAlignments, mergeRowAlignedChainA3ms } from "../shared/input/chains.js";
import { templateWeights } from "../shared/af3/weights/weights.js";
import {
  af3TmScores, chainTmInfo, interfaceTmTerm, tmPerBinFor, tmScoreD0, tmScoreRnaD0, tmTermsFromLogits,
} from "../shared/heads/tm-score.js";
import { confidenceJson } from "../fold/output/prediction-results.js";
import { foldAf3 } from "../fold/af3/model.js";

const MG_ION = {
  code: "MG",
  atoms: [{ name: "MG", element: 12, charge: 2, x: 0, y: 0, z: 0 }],
  bonds: [],
};

const SMALL_LIGAND = {
  code: "TST",
  atoms: [
    { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 },
    { name: "O1", element: 8, charge: 0, x: 1.4, y: 0, z: 0 },
    { name: "N1", element: 7, charge: 0, x: 2.1, y: 1.2, z: 0 },
  ],
  bonds: [{ from: 0, to: 1, order: 1 }, { from: 1, to: 2, order: 1 }],
};

describe("nucleo1 dialect and aliases", () => {
  it("resolves nucleo1 and nucleo_post_casp, and refuses bare nucleo", () => {
    assert.equal(dialectFor("nucleo1"), NUCLEO1);
    assert.equal(dialectFor("nucleo_post_casp"), NUCLEO1);
    assert.throws(() => dialectFor("nucleo"), /no AF3 dialect/);
  });

  it("carries verified overrides over PROTENIX2 and nulls leftover template flags", () => {
    assert.equal(NUCLEO1.pairInitFromSingle, true);
    assert.equal(NUCLEO1.recycleMcDropout, null);
    assert.equal(NUCLEO1.recycleMcDropoutOdds, null);
    assert.equal(NUCLEO1.entityKey, "chain");
    assert.equal(NUCLEO1.familyMsa, "nucleo");
    assert.equal(NUCLEO1.protenixUnpairedMsa, false);
    assert.equal(NUCLEO1.nucleicUnknownRepC1, true);
    assert.equal(NUCLEO1.rnaPtm, true);
    assert.equal(NUCLEO1.defaultRecycles, 9);
    assert.equal(NUCLEO1.defaultSteps, 200);
    assert.equal(NUCLEO1.noTemplateEmbedder, true);
    assert.equal(NUCLEO1.fusedTemplateEmbedder, false);
    assert.equal(NUCLEO1.fusedTemplateLayout, null);
    assert.equal(NUCLEO1.emptyTemplateAatype, null);
    assert.equal(NUCLEO1.emptyTemplateRestypeColumns, null);
    assert.equal(NUCLEO1.templateMeanOverAllSlots, false);
    assert.equal(NUCLEO1.templateResolvedOnly, false);
    assert.equal(NUCLEO1.templateUncoveredChainGap, false);
    assert.equal(NUCLEO1.protenixTemplateSlots, false);
    assert.equal(NUCLEO1.templateModified, null);
    // Inherited Protenix conventions stay intact
    assert.equal(NUCLEO1.swapTransposedBias, true);
    assert.equal(NUCLEO1.preSymmetrisedPde, true);
    assert.equal(NUCLEO1.protenixScores, true);
    assert.equal(NUCLEO1.padSingleCondUnknownDna, true);
    assert.equal(NUCLEO1.msaNativeSample, true);
  });

  it("gates rnaPtm strictly to NUCLEO1 and preserves undefined calls for non-Nucleo dialects", () => {
    for (const [name, dialect] of Object.entries(DIALECTS)) {
      if (name === "nucleo1") {
        assert.equal(dialect.rnaPtm, true);
        assert.equal(undefined ?? dialect.defaultSteps ?? undefined, 200);
      } else {
        assert.equal(dialect.rnaPtm, false, `${name} must not enable rnaPtm`);
        assert.equal(undefined ?? dialect.defaultSteps ?? undefined, undefined,
          `${name} must resolve default calls to undefined, not null`);
      }
    }
    // Single-variant confidence shader: hasRnaTm=false adds no RNA code/blank line,
    // and hasRnaTm=true is independent of RNA length (no compile-time RNA_TM_PER_BIN table).
    const baseShape = {
      tokens: 16, pairChannels: 128, singleChannels: 384, targetFeatWidth: 447, dense: 24,
      preSymmetrisedPde: true, confidenceCaDgram: false, absentTerms: false, contactTable: false,
    };
    const offsets = {
      logitsLnScale: 0, logitsLnOffset: 128, paeLogitsLnScale: 256, paeLogitsLnOffset: 384,
      leftHalfDistanceLogits: 512, paeLogits: 1024, plddtLnScale: 1536, plddtLnOffset: 1920,
      resolvedLnScale: 2304, resolvedLnOffset: 2688, plddtLogits: 3072, experimentallyResolvedLogits: 4096,
      leftTargetFeat: 0, rightTargetFeat: 0, distogramFeat: 0, distanceFeat: 0,
    };
    const off = createConfidenceShaders({ ...baseShape, hasRnaTm: false }, offsets, offsets, 1e-5, "population", null);
    const on = createConfidenceShaders({ ...baseShape, hasRnaTm: true }, offsets, offsets, 1e-5, "population", null);
    assert.equal(off.pairHeads.includes("tm_rna"), false);
    assert.equal(off.pairHeads.includes("RNA_TM_PER_BIN"), false);
    assert.equal(off.pairHeads.includes("const TM_PER_BIN = array<f32, 64>(") && !off.pairHeads.includes(");\n\nconst W_LN_SCALE"), true,
      "non-RNA pairHeads shader must not inject a blank line before W_LN_SCALE");
    assert.equal(on.pairHeads.includes("rna_d0_sq"), true);
    assert.equal(on.pairHeads.includes("RNA_TM_PER_BIN"), false);
  });
});

describe("nucleo1 featurisation (entityKey, unknown N/DN, DNA, ligands, modified bases)", () => {
  it("splits identical polymer chains into distinct entities while keeping identical ligands grouped", () => {
    const batch = featuriseProtein("GGCCAAUU:GGCCAAUU", {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna", "rna"],
      ligands: [MG_ION, MG_ION, SMALL_LIGAND],
    });
    // Chain 0 (tokens 0..7) and Chain 1 (tokens 8..15) have identical RNA sequences
    // yet must receive distinct entity_id and sym_id = 1 (1-based JS convention).
    assert.notEqual(batch.entityId[0], batch.entityId[8]);
    assert.equal(batch.symId[0], 1);
    assert.equal(batch.symId[8], 1);
    // The two MG ions (tokens 16 and 17) stay grouped in one entity with sym_id 1 and 2.
    assert.equal(batch.entityId[16], batch.entityId[17]);
    assert.equal(batch.symId[16], 1);
    assert.equal(batch.symId[17], 2);
    // The non-ion ligand (tokens 18..20) gets its own entity.
    assert.notEqual(batch.entityId[18], batch.entityId[16]);
    assert.equal(batch.entityId[18], batch.entityId[20]);
  });

  it("throws on an unknown entityKey instead of silently falling through", () => {
    assert.throws(
      () => featuriseProtein("GGCC", { chainKinds: ["rna"], entityKey: "bogus" }),
      /unknown entityKey/,
    );
  });

  it("uses C1' as representative atom for unknown N/DN under NUCLEO1 and keeps AF3/PROTENIX2 unchanged", () => {
    const nucRna = featuriseProtein("ANUG", { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] });
    const pxRna = featuriseProtein("ANUG", { ...featuriserDialect(PROTENIX2), chainKinds: ["rna"] });
    const nucDna = featuriseProtein("ANTG", { ...featuriserDialect(NUCLEO1), chainKinds: ["dna"] });
    const af3Dna = featuriseProtein("ANTG", { ...featuriserDialect(ALPHAFOLD3), chainKinds: ["dna"] });
    // Token 1 is internal N (C1' is slot 12 in RNA_CONFORMERS, slot 11 in DNA_CONFORMERS; P is slot 1).
    const slotOf = (b, tok) => Number(b.tokenAtomsToPseudoBeta.indices[tok]) - tok * b.dense;
    assert.equal(slotOf(nucRna, 1), 12, "NUCLEO1 RNA N rep atom must be C1' (slot 12)");
    assert.equal(slotOf(pxRna, 1), 1, "PROTENIX2 RNA N rep atom stays P (slot 1)");
    assert.equal(slotOf(nucDna, 1), 11, "NUCLEO1 DNA N rep atom must be C1' (slot 11)");
    assert.equal(slotOf(af3Dna, 1), 1, "AF3 DNA N rep atom stays P (slot 1)");
  });

  it("forwards nucleicUnknownRepC1 through af3BatchFromA3m for 5', internal, and 3' N/DN tokens", () => {
    const dna = "NACGNTACGTN";
    const rna = "NACGNUACGUN";
    const both = `${dna}:${rna}`;
    const slotOf = (b, tok) => Number(b.tokenAtomsToPseudoBeta.indices[tok]) - tok * b.dense;

    // Single DNA chain, single RNA chain, and combined DNA:RNA via af3BatchFromA3m (no A3M)
    for (const [name, dialect, dnaSlots, rnaSlots] of [
      ["NUCLEO1", NUCLEO1, [11, 11, 11], [12, 12, 12]],
      ["PROTENIX2", PROTENIX2, [0, 1, 1], [0, 1, 1]],
      ["ALPHAFOLD3", ALPHAFOLD3, [0, 1, 1], [0, 1, 1]],
    ]) {
      const bDna = af3BatchFromA3m(dna, null, { ...featuriserDialect(dialect), chainKinds: ["dna"] }).batch;
      const bRna = af3BatchFromA3m(rna, null, { ...featuriserDialect(dialect), chainKinds: ["rna"] }).batch;
      const bBoth = af3BatchFromA3m(both, null, { ...featuriserDialect(dialect), chainKinds: ["dna", "rna"] }).batch;

      assert.deepEqual([0, 4, 10].map((t) => slotOf(bDna, t)), dnaSlots, `${name} DNA N slots via af3BatchFromA3m`);
      assert.deepEqual([0, 4, 10].map((t) => slotOf(bRna, t)), rnaSlots, `${name} RNA N slots via af3BatchFromA3m`);
      assert.deepEqual(
        [0, 4, 10, 11, 15, 21].map((t) => slotOf(bBoth, t)),
        [...dnaSlots, ...rnaSlots],
        `${name} combined DNA:RNA N slots via af3BatchFromA3m`,
      );
    }

    // A3M-backed af3BatchFromA3m with msaColumnKinds preserves the exact same rep-atom selection
    const rnaA3m = `>query\n${rna}\n>hom1\nNACGAUACGUN\n`;
    const job = mergeJobAlignments({ unpaired: [null, rnaA3m], paired: [null, null] }, [dna, rna], ["dna", "rna"]);
    for (const [name, dialect, expected] of [
      ["NUCLEO1", NUCLEO1, [11, 11, 11, 12, 12, 12]],
      ["PROTENIX2", PROTENIX2, [0, 1, 1, 0, 1, 1]],
      ["ALPHAFOLD3", ALPHAFOLD3, [0, 1, 1, 0, 1, 1]],
    ]) {
      const bA3m = af3BatchFromA3m(both, job.alignment, {
        ...featuriserDialect(dialect),
        chainKinds: ["dna", "rna"],
        msaColumnKinds: job.msaColumnKinds,
      }).batch;
      assert.deepEqual(
        [0, 4, 10, 11, 15, 21].map((t) => slotOf(bA3m, t)),
        expected,
        `${name} A3M-backed DNA:RNA N slots via af3BatchFromA3m`,
      );
    }
  });

  it("featurises DNA and modified nucleotides cleanly under NUCLEO1", () => {
    const psu = {
      code: "PSU",
      chain: 0,
      position: 1,
      atoms: [
        { name: "P", element: 15, charge: 0, x: 0, y: 0, z: 0 },
        { name: "O5'", element: 8, charge: 0, x: 1.5, y: 0, z: 0 },
        { name: "C5'", element: 6, charge: 0, x: 2.5, y: 1.0, z: 0 },
        { name: "C4'", element: 6, charge: 0, x: 3.5, y: 0.5, z: 1.0 },
        { name: "O4'", element: 8, charge: 0, x: 4.5, y: 1.5, z: 1.0 },
        { name: "C1'", element: 6, charge: 0, x: 5.5, y: 0.5, z: 1.5 },
      ],
      bonds: [{ from: 0, to: 1, order: 1 }, { from: 1, to: 2, order: 1 }],
    };
    const batch = featuriseProtein("GUG:ATCG", {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna", "dna"],
      modifications: [psu],
    });
    // 2 unmodified RNA residues (G, G) + 6 atomised PSU tokens + 4 DNA residues (A, T, C, G) = 12 tokens.
    assert.equal(batch.tokens, 12, "G + 6-atom PSU + G + 4 DNA must produce exactly 12 tokens");
    assert.deepEqual(Array.from(batch.isRna), [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(batch.isDna), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]);
  });
});

describe("dialect-scoped Nucleo MSA handling (RNA-only + single-protein paired merge)", () => {
  it("processes RNA-only A3M alignments under NUCLEO1 without changing PROTENIX2", () => {
    const seq = "GGGAAACCCUUU";
    const a3m = ">query\nGGGAAACCCUUU\n>hom1\nGGGA-ACCCUUU\n>hom1_dup\nGGGA-ACCCUUU\n>hom2\nGGGAAGCCCUUU\n";
    const nuc = af3BatchFromA3m(seq, a3m, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      msaColumnKinds: Array(seq.length).fill("rna"),
    }).batch;
    const px = af3BatchFromA3m(seq, a3m, {
      ...featuriserDialect(PROTENIX2),
      chainKinds: ["rna"],
      msaColumnKinds: Array(seq.length).fill("rna"),
    }).batch;
    // Nucleo triggers applyNucleoMsa on RNA-only jobs and deduplicates hom1_dup:
    // 1 paired query placeholder + 3 unique unpaired rows = 4 rows; gap at pos 4 has frequency 1/3.
    assert.equal(nuc.sequences, 4);
    assert.equal(nuc.pairedRows, 1);
    assert.ok(Math.abs(nuc.profile[4 * 31 + 21] - 1 / 3) < 1e-6);
    assert.ok(Math.abs(nuc.profile[5 * 31 + 23] - 1 / 3) < 1e-6, "G (AF3 code 23) at pos 5 has 1/3 frequency");
    // Protenix-2 keeps its shipped behavior (applyProtenixMsa returns false on RNA-only, so hom1_dup stays: 5 rows, 1/2 gap freq).
    const testBatch = featuriseProtein(seq, { ...featuriserDialect(PROTENIX2), chainKinds: ["rna"] });
    assert.equal(applyProtenixMsa(testBatch, [{ sequence: seq, kind: "rna", paired: "", unpaired: a3m }]), false);
    assert.equal(px.sequences, 5);
    assert.ok(Math.abs(px.profile[4 * 31 + 21] - 0.5) < 1e-6);
  });

  it("merges paired rows AFTER unpaired rows on single-protein / homomer targets, and never on heteromers", () => {
    const seqA = "ACDEFGHIKLMN";
    const seqB = "QRSTVWYACDEF";
    const unpairedA = `>q\n${seqA}\n>u1\nACDEFGHIKLMQ\n`;
    const pairedA = `>q\n${seqA}\n>p1\nACDEFGHIKLMR\n`;
    const unpairedB = `>q\n${seqB}\n>ub1\nQRSTVWYACDEG\n`;
    const pairedB = `>q\n${seqB}\n>pb1\nQRSTVWYACDEH\n`;

    // 1) Single protein: Nucleo puts unpaired FIRST (u1 then p1); Protenix puts paired FIRST (p1 then u1).
    const bNucSingle = featuriseProtein(seqA, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bNucSingle, [{ sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA }]), true);
    const bPxSingle = featuriseProtein(seqA, featuriserDialect(PROTENIX2));
    assert.equal(applyProtenixMsa(bPxSingle, [{ sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA }]), true);
    // Row 0 is query (N=2), Row 1 is unpaired query or u1/p1 (pairedRows=1 is query row).
    // Last token index = 11: Q=5, R=1 in AA order ARNDCQEGHILKMFPSTWYV.
    // Check row 2 (first non-query unpaired row): Nucleo has u1 (Q=5), Protenix has p1 (R=1)!
    assert.equal(bNucSingle.msa[2 * 12 + 11], 5, "Nucleo single-protein merge puts unpaired row u1 (Q) before paired p1 (R)");
    assert.equal(bNucSingle.msa[3 * 12 + 11], 1, "Nucleo single-protein merge appends paired row p1 (R) after u1");
    assert.equal(bPxSingle.msa[2 * 12 + 11], 1, "Protenix msa_pair_as_unpair puts paired row p1 (R) first");
    assert.equal(bPxSingle.msa[3 * 12 + 11], 5, "Protenix puts unpaired row u1 (Q) after paired p1");

    // 2) Protein heteromer: Nucleo keeps paired rows OUT of unpaired profile; Protenix mixes paired into unpaired profile!
    const bNucHet = featuriseProtein(`${seqA}:${seqB}`, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bNucHet, [
      { sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA },
      { sequence: seqB, kind: "protein", paired: pairedB, unpaired: unpairedB },
    ]), true);
    const bPxHet = featuriseProtein(`${seqA}:${seqB}`, featuriserDialect(PROTENIX2));
    assert.equal(applyProtenixMsa(bPxHet, [
      { sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA },
      { sequence: seqB, kind: "protein", paired: pairedB, unpaired: unpairedB },
    ]), true);
    // Under Nucleo, unpaired profile for chain A token 11 sees ONLY [N, Q] -> R (index 1) has prob 0.0!
    // Under Protenix, msa_pair_as_unpair mixed p1 (R) into unpaired -> R has prob 1/3!
    assert.equal(bNucHet.profile[11 * 31 + 1], 0, "Nucleo heteromer profile excludes paired-only row R");
    assert.ok(Math.abs(bPxHet.profile[11 * 31 + 1] - 1 / 3) < 1e-6, "Protenix heteromer profile includes paired row R");

    // 3) Misfit paired MSA on single protein is safely ignored by Nucleo (not merged).
    const bMisfit = featuriseProtein(seqA, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bMisfit, [
      { sequence: seqA, kind: "protein", paired: ">wrong\nAAAAAAAAAAAA\n>p1\nACDEFGHIKLMR\n", unpaired: unpairedA },
    ]), true);
    assert.equal(bMisfit.profile[11 * 31 + 1], 0, "misfit paired block is not merged");
  });

  it("throws loudly when an RNA or mixed alignment is passed to af3BatchFromA3m without msaColumnKinds", () => {
    const rna = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC";
    const prot = "MKKVLLVAGSTGIGKAAAKL";
    const rnaA3m = `>q\n${rna}\n>h1\nAGCGUACUGCCGUGGAAACACGGCAGUACGCU\n`;
    const protA3m = `>q\n${prot}\n>u1\nAKKVLLVAGSTGIGKAAAKL\n`;
    const mergedBoth = mergeRowAlignedChainA3ms([rnaA3m, protA3m], { anyLetter: true });

    // Pure RNA without msaColumnKinds must throw instead of silently ignoring RNA rows.
    assert.throws(
      () => af3BatchFromA3m(rna, rnaA3m, { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] }),
      /wrong aligned length|msaColumnKinds/,
    );
    // Merged RNA+protein alignment without msaColumnKinds must throw instead of shifting columns.
    assert.throws(
      () => af3BatchFromA3m(`${rna}:${prot}`, mergedBoth, { ...featuriserDialect(NUCLEO1), chainKinds: ["rna", "protein"] }),
      /wrong aligned length|msaColumnKinds/,
    );
    // Protein-only alignment on a protein+RNA or protein+ligand job without msaColumnKinds still works.
    const ok = af3BatchFromA3m(`${rna}:${prot}`, protA3m, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna", "protein"],
    }).batch;
    assert.equal(ok.sequences, 3);
    const okLig = af3BatchFromA3m(prot, protA3m, {
      ...featuriserDialect(NUCLEO1), ligands: [MG_ION],
    }).batch;
    assert.equal(okLig.sequences, 3);
  });

  it("deduplicates paired blocks and species-pairs unequal-depth UniProt heteromers as upstream Nucleo does", () => {
    const protA = "MKKVLLVAGSTGIGKAAAKL";
    const protB = "ACDEFGHIKLMNPQRSTVWY";
    const rna = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC";
    const unpA = `>q\n${protA}\n>u1\nMKKVLIVAGSTGIGKAAARL\n`;
    const unpB = `>q\n${protB}\n>b1\nACDEFGHIKLMNPQRSTVWA\n`;
    const unpR = `>q\n${rna}\n>r1\nAGCGUACUGCCGUGGAAACACGGCAGUACGCU\n`;

    // Case 15b: duplicate paired rows per chain are deduplicated (first occurrence wins) before species pairing -> 4 rows.
    const dupPairA = `>q\n${protA}\n>sp|P12345|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n>sp|P12346|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n>sp|P12347|A_MOUSE\nWKKVLLVAGSTGIGKAAAKL\n`;
    const dupPairB = `>q\n${protB}\n>sp|Q12345|B_HUMAN\nACDEFGHIKLMNPQRSTVWF\n>sp|Q12346|B_HUMAN\nACDEFGHIKLMNPQRSTVWF\n>sp|Q12347|B_MOUSE\nACDEFGHIKLMNPQRSTVWG\n`;
    const job15b = mergeJobAlignments(
      { unpaired: [unpA, unpB, unpR], paired: [dupPairA, dupPairB, null] },
      [protA, protB, rna],
      ["protein", "protein", "rna"],
    );
    const b15b = af3BatchFromA3m(`${protA}:${protB}:${rna}`, job15b.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein", "rna"], msaColumnKinds: job15b.msaColumnKinds,
    }).batch;
    assert.equal(b15b.sequences, 4, "duplicate paired rows must deduplicate to 4 total rows");
    assert.equal(b15b.pairedRows, 3);
    assert.equal(b15b.msa[1 * b15b.tokens + 0], 0);  // row 1: A_HUMAN (A=0)
    assert.equal(b15b.msa[2 * b15b.tokens + 0], 17); // row 2: A_MOUSE (W=17)

    // Case 16b: unequal depths (4 vs 3) and reversed species order with single-chain MOUSE -> 4 rows, MOUSE dropped.
    const unalPairA = `>q\n${protA}\n>sp|P12345|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n>sp|P12346|A_MOUSE\nWKKVLLVAGSTGIGKAAAKL\n>sp|P12347|A_ECOLI\nFKKVLLVAGSTGIGKAAAKL\n`;
    const unalPairB = `>q\n${protB}\n>sp|Q12345|B_ECOLI\nACDEFGHIKLMNPQRSTVWF\n>sp|Q12346|B_HUMAN\nACDEFGHIKLMNPQRSTVWG\n`;
    const job16b = mergeJobAlignments(
      { unpaired: [unpA, unpB, unpR], paired: [unalPairA, unalPairB, null] },
      [protA, protB, rna],
      ["protein", "protein", "rna"],
    );
    const b16b = af3BatchFromA3m(`${protA}:${protB}:${rna}`, job16b.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein", "rna"], msaColumnKinds: job16b.msaColumnKinds,
    }).batch;
    assert.equal(b16b.sequences, 4, "unmatched MOUSE must be dropped, not pushed into unpaired");
    assert.equal(b16b.pairedRows, 3);
    // Row 1: HUMAN (log(1)+log(2) < log(3)+log(1)): chain A pos 0 = A (0), chain B pos 19 = G (7)
    assert.equal(b16b.msa[1 * b16b.tokens + 0], 0);
    assert.equal(b16b.msa[1 * b16b.tokens + 39], 7);
    // Row 2: ECOLI: chain A pos 0 = F (13), chain B pos 19 = F (13)
    assert.equal(b16b.msa[2 * b16b.tokens + 0], 13);
    assert.equal(b16b.msa[2 * b16b.tokens + 39], 13);
  });

  it("handles Stockholm '.' markers and trimmed trailing insertions consistently under NUCLEO1", () => {
    const rna = "GGCGUACU";
    const dotA3m = `>q\n${rna}\n>h_dot\nGG.CG..UACU\n>h_ins\nAGaCGUACU\n`;
    const bDirect = af3BatchFromA3m(rna, dotA3m, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], msaColumnKinds: Array(rna.length).fill("rna"),
    }).batch;
    const jobDot = mergeJobAlignments({ unpaired: [dotA3m], paired: [null] }, [rna], ["rna"]);
    const bJob = af3BatchFromA3m(rna, jobDot.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], msaColumnKinds: jobDot.msaColumnKinds,
    }).batch;
    assert.equal(bDirect.sequences, 4);
    assert.deepEqual(Array.from(bDirect.deletionMatrix), Array.from(bJob.deletionMatrix));
    // Matches upstream Nucleo MSACore.sequences_to_array: row 2 (h_dot) has del [0,0,1,0,2,0,0,0]
    assert.deepEqual(Array.from(bDirect.deletionMatrix.slice(2 * 8, 3 * 8)), [0, 0, 1, 0, 2, 0, 0, 0]);

    // Trailing lowercase insertions and '.' pads on chain 1 must not bleed onto chain 2 col 0 via mergeRowAlignedChainA3ms.
    const c1 = ">q\nGGCGACGA\n>h1\nUGCGACGAuuu\n>h2\nCGCGACGA..\n";
    const c2 = ">q\nCCAUGGCA\n>k1\nUCAUGGCA\n>k2\nGCAUGGCA\n";
    const merged = mergeRowAlignedChainA3ms([c1, c2], { anyLetter: true });
    const bNoBleed = af3BatchFromA3m("GGCGACGA:CCAUGGCA", merged, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna", "rna"], msaColumnKinds: Array(16).fill("rna"),
    }).batch;
    for (let r = 0; r < bNoBleed.sequences; r += 1) {
      assert.equal(bNoBleed.deletionMatrix[r * 16 + 8], 0, `row ${r} chain 2 col 0 must have 0 deletions`);
    }
  });
});

describe("US-align RNA d0 and ptm_rna (parity with Nucleo tests/test_ptm_rna.py)", () => {
  it("matches upstream calculate_normalization_rna exact values", () => {
    assert.deepEqual(
      [5, 12, 16, 20, 24, 29].map(tmScoreRnaD0),
      [0.3, 0.4, 0.5, 0.6, 0.7, 0.7],
    );
    assert.ok(Math.abs(tmScoreRnaD0(100) - (0.6 * Math.sqrt(99.5) - 2.5)) < 1e-12);
  });

  it("matches sub-matrix RNA pTM on mixed RNA+protein logits and keeps chainTmInfo/interfaceTmTerm intact", () => {
    const n = 10;
    const k = 6; // first 6 tokens RNA, last 4 protein
    const bins = 64;
    const centres = Float64Array.from({ length: bins }, (_, b) => (32 / bins) * (b + 0.5));
    // Deterministic pseudo-random logits
    const logits = new Float32Array(n * n * bins);
    for (let idx = 0; idx < logits.length; idx += 1) {
      logits[idx] = Math.sin(idx * 0.13 + 0.7) * 2.0;
    }
    const asymId = Int32Array.from({ length: n }, (_, i) => (i < k ? 1 : 2));
    const seqMask = Float32Array.from({ length: n }, () => 1);
    const isRna = Float32Array.from({ length: n }, (_, i) => (i < k ? 1 : 0));
    const frame = Uint8Array.from({ length: n }, () => 1);

    const info = chainTmInfo(asymId, seqMask, centres);
    // interfaceTmTerm must remain valid on unmodified chainTmInfo layout
    const ifaceRef = interfaceTmTerm(logits, n, info);

    const terms = tmTermsFromLogits(
      logits, n,
      tmPerBinFor(centres, tmScoreD0(n)),
      info,
      tmPerBinFor(centres, tmScoreRnaD0(k)),
    );
    assert.equal(terms.interface.length, ifaceRef.length);
    for (let i = 0; i < ifaceRef.length; i += 1) {
      assert.ok(Math.abs(terms.interface[i] - ifaceRef[i]) < 1e-6);
    }

    const mixed = af3TmScores({
      tmAdjusted: terms.adjusted, tmInterface: terms.interface, tmRna: terms.rna,
      isRna, tokens: n, asymId, seqMask, frame,
    });

    // Compare against scoring ONLY the k x k RNA sub-matrix directly with RNA d0(k)
    const subLogits = new Float32Array(k * k * bins);
    for (let i = 0; i < k; i += 1) {
      for (let j = 0; j < k; j += 1) {
        subLogits.set(
          logits.subarray((i * n + j) * bins, (i * n + j + 1) * bins),
          (i * k + j) * bins,
        );
      }
    }
    const subTerms = tmTermsFromLogits(
      subLogits, k,
      tmPerBinFor(centres, tmScoreRnaD0(k)),
      chainTmInfo(asymId.subarray(0, k), seqMask.subarray(0, k), centres),
    );
    const subScores = af3TmScores({
      tmAdjusted: subTerms.adjusted, tmInterface: subTerms.interface,
      tokens: k, asymId: asymId.subarray(0, k), seqMask: seqMask.subarray(0, k),
      frame: frame.subarray(0, k),
    });
    assert.ok(Number.isFinite(mixed.ptmRna));
    assert.ok(Math.abs(mixed.ptmRna - subScores.ptm) < 1e-12,
      `mixed ptmRna (${mixed.ptmRna}) must equal RNA sub-matrix ptm (${subScores.ptm})`);
    assert.notEqual(mixed.ptm, mixed.ptmRna, "protein-d0 global pTM and RNA-d0 ptmRna must diverge");

    // Protein-only omits ptmRna (undefined, deliberate divergence from upstream 0.0)
    const protOnly = af3TmScores({
      tmAdjusted: terms.adjusted, tmInterface: terms.interface,
      tokens: n, asymId, seqMask, frame,
    });
    assert.equal(protOnly.ptmRna, undefined);

    // confidenceJson writes ptm_rna only when present and finite
    const withRna = JSON.parse(confidenceJson("GGGGAA", { plddt: [80, 81, 82, 83, 84, 85], meanPlddt: 82.5, ptm: 0.7, ptmRna: mixed.ptmRna }));
    const withoutRna = JSON.parse(confidenceJson("ACDEFG", { plddt: [80, 81, 82, 83, 84, 85], meanPlddt: 82.5, ptm: 0.7 }));
    assert.equal(withRna.ptm_rna, mixed.ptmRna);
    assert.equal("ptm_rna" in withoutRna, false);
  });
});

describe("template-free bundle loader and template refusal", () => {
  it("returns null for template-free bundles under NUCLEO1 and throws on dialect/bundle mismatch", async () => {
    const emptyStore = { manifest: { tensors: {} } };
    const fusedStore = { manifest: { tensors: { "diffuser/evoformer/template_embedding/a_proj/weights": { shape: [108, 64] } } } };

    assert.equal(await templateWeights(emptyStore, NUCLEO1, { shapesOnly: true }), null);
    await assert.rejects(
      () => templateWeights(emptyStore, PROTENIX2, { shapesOnly: true }),
      /carries no template embedder/,
    );
    await assert.rejects(
      () => templateWeights(fusedStore, NUCLEO1, { shapesOnly: true }),
      /carries a template embedder and its dialect says noTemplateEmbedder/,
    );
  });

  it("refuses user-supplied templates in foldAf3 when dialect declares noTemplateEmbedder", async () => {
    await assert.rejects(
      () => foldAf3({
        sequence: "GGGAAACCC",
        chainKinds: ["rna"],
        templates: [{ text: "ATOM ...", chain: 0 }],
        weights: { trunk: { dialect: NUCLEO1 } },
        onStatus: () => {},
        onProgress: () => {},
      }),
      /has no template embedder/,
    );
  });
});
