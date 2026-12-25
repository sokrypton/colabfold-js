/**
 * OpenDDE-v2 dialect/MSA/template semantics and CPU/WebGL template parity.
 */
import { strict as assert } from "node:assert";
import { describe, it } from "node:test";

import {
  ALPHAFOLD3, DIALECTS, DIALECT_VARIANTS, OPENBIND0, OPENDDE, OPENDDE_V2,
  dialectFor, featuriserDialect, templatePolicyFor,
} from "../shared/af3/dialect.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import {
  isNucleicOf, maskUnknownTemplateSlot, unknownMaskedTokens,
} from "../shared/af3/featurise/template-input.js";
import { templateEmbedding } from "../cpu/af3/trunk/template.js";
import { slotCodes, slotGeometry } from "../webgl/af3/trunk/template.js";

/** Minimal 0-block template weights whose post-LayerNorm per-slot output uniquely identifies each aatype code. */
function probeTemplateWeights(channels = 4, pairChannels = 4) {
  // Zero-mean per-code vectors: row[j] = [c_j, -c_j, 0, 0], col[i] = [0, 0, 10, -10].
  // After LayerNorm, channel 0 is c_j / sqrt((c_j^2 + 100) / 2), strictly monotonic in code.
  const emb2 = new Float32Array(31 * channels);
  const emb3 = new Float32Array(31 * channels);
  for (let code = 0; code < 31; code += 1) {
    emb2[code * channels] = code + 1;
    emb2[code * channels + 1] = -(code + 1);
    emb3[code * channels + 2] = 10;
    emb3[code * channels + 3] = -10;
  }
  const zeros = (n) => new Float32Array(n);
  const ones = (n) => new Float32Array(n).fill(1);
  const outLinear = new Float32Array(channels * pairChannels);
  for (let c = 0; c < Math.min(channels, pairChannels); c += 1) outLinear[c * pairChannels + c] = 1;
  return {
    channels,
    queryChannels: pairChannels,
    queryEmbeddingNormScale: zeros(pairChannels),
    queryEmbeddingNormOffset: zeros(pairChannels),
    templatePairEmbedding8: zeros(pairChannels * channels),
    templatePairEmbedding2: emb2,
    templatePairEmbedding3: emb3,
    // Geometry projections: mark unitVector.x (emb4) strongly on channel 3 so a real backbone frame
    // (OPENBIND0 geometrySlot 20->0) is unmistakably distinct from UNK's degenerate [0,0,0] frame.
    templatePairEmbedding0: zeros(39 * channels),
    templatePairEmbedding1: zeros(channels),
    templatePairEmbedding4: Float32Array.from([0, 0, 0, 40]),
    templatePairEmbedding5: zeros(channels),
    templatePairEmbedding6: zeros(channels),
    templatePairEmbedding7: zeros(channels),
    blocks: [],
    outputLayerNormScale: ones(channels),
    outputLayerNormOffset: zeros(channels),
    outputLinear: outLinear,
  };
}

function expectedCodeChannel0(code) {
  const c = code + 1;
  return c / Math.sqrt((c * c + 100) / 2 + 1e-5);
}

function makeSlot(tokens, aatype, coordsByToken = {}) {
  const dense = 24;
  const atomMask = new Float32Array(tokens * dense);
  const atomPositions = new Float32Array(tokens * dense * 3);
  for (const [tStr, atoms] of Object.entries(coordsByToken)) {
    const t = Number(tStr);
    for (const [slotIdx, xyz] of Object.entries(atoms)) {
      const a = Number(slotIdx);
      atomMask[t * dense + a] = 1;
      atomPositions[(t * dense + a) * 3] = xyz[0];
      atomPositions[(t * dense + a) * 3 + 1] = xyz[1];
      atomPositions[(t * dense + a) * 3 + 2] = xyz[2];
    }
  }
  return { aatype: Int32Array.from(aatype), atomMask, atomPositions };
}

describe("opendde_v2 dialect", () => {
  it("resolves opendde_v2 through DIALECT_VARIANTS without adding a 10th base family to DIALECTS", () => {
    assert.equal(Object.keys(DIALECTS).length, 9);
    assert.equal("opendde_v2" in DIALECTS, false);
    assert.equal(DIALECT_VARIANTS.opendde_v2, OPENDDE_V2);
    assert.equal(dialectFor("opendde_v2"), OPENDDE_V2);
    assert.equal(OPENDDE_V2.emptyTemplateGapAll, true);
    assert.equal(OPENDDE_V2.unknownMasked, true);
    assert.equal(OPENDDE_V2.ccdUnknownResidue, false);
    assert.equal(OPENDDE.ccdUnknownResidue, true);
    const feat = featuriserDialect(OPENDDE_V2);
    assert.equal(feat.restypeQueryWithoutMsa, true);
    assert.equal(feat.unknownMasked, true);
    assert.equal(feat.ccdUnknownResidue, false);
    assert.equal(templatePolicyFor(OPENDDE_V2).frameEpsilon, 1e-6);
  });

  it("clears MSA rows, deletions and profile at unknown polymer tokens while keeping DNA slot 31 remap", () => {
    // 3 chains: protein AX, RNA AN, DNA AN -> tokens 0:A, 1:X(20), 2:A(RNA), 3:N(RNA 30), 4:DA, 5:DN(30)
    const a3m = ">q\nAXANAN\n>h1\nAaaaGAGAG\n>h2\nACACAG\n";
    const { batch } = af3BatchFromA3m("AX:AN:AN", a3m, {
      ...featuriserDialect(OPENDDE_V2),
      chainKinds: ["protein", "rna", "dna"],
      msaColumnKinds: ["protein", "protein", "rna", "rna", "dna", "dna"],
    });
    const masked = unknownMaskedTokens(batch);
    assert.deepEqual(masked, [1, 3, 5]);
    const depth = batch.msa.length / batch.tokens;
    const width = batch.profile.length / batch.tokens;
    // Query row keeps each masked token's unknown code (DNA unknown remapped to 31 after clearUnknownMsa)
    assert.equal(batch.msa[1], 20);
    assert.equal(batch.msa[3], 30);
    assert.equal(batch.msa[5], 31);
    for (const t of masked) {
      assert.equal(batch.deletionMean[t], 0);
      for (let row = 0; row < depth; row += 1) {
        const at = row * batch.tokens + t;
        assert.equal(batch.deletionMatrix[at], 0);
        if (row > 0) assert.equal(batch.msa[at], 21);
      }
      // Profile at masked token has probability on the query code (20 or 30, before DN->31) and GAP (21)
      const qCode = batch.aatype[t];
      assert.ok(batch.profile[t * width + qCode] > 0);
      assert.ok(batch.profile[t * width + 21] > 0);
      let sum = 0;
      for (let k = 0; k < width; k += 1) {
        sum += batch.profile[t * width + k];
        if (k !== qCode && k !== 21) assert.equal(batch.profile[t * width + k], 0);
      }
      assert.ok(Math.abs(sum - 1) < 1e-6);
    }
  });

  it("refuses a free UNK/N/DN ligand under opendde_v2 but allows a bonded one", () => {
    const unk = {
      code: "UNK",
      atoms: [{ name: "CA", element: 6, charge: 0, x: 0, y: 0, z: 0 }],
      bonds: [],
    };
    assert.throws(
      () => af3BatchFromA3m("AA", null, { ...featuriserDialect(OPENDDE_V2), ligands: [unk] }),
      /opendde_v2 takes no free UNK ligand yet/,
    );
    // Bonded UNK is accepted
    const bonded = af3BatchFromA3m("AA", null, {
      ...featuriserDialect(OPENDDE_V2),
      ligands: [unk],
      bonds: [{ from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 1, residue: 1, atom: "CA" } }],
    });
    assert.equal(bonded.batch.tokens, 3);
    // Base opendde allows free UNK
    const base = af3BatchFromA3m("AA", null, { ...featuriserDialect(OPENDDE), ligands: [unk] });
    assert.equal(base.batch.tokens, 3);

    // mmCIF-derived UNK modification on X must be stripped so opendde_v2 keeps X as one masked token (not atomized)
    const a3m = ">q\nACXDE\n>h1\nACRDE\n>h2\nACDDE\n";
    const masked = af3BatchFromA3m("ACXDE", a3m, {
      ...featuriserDialect(OPENDDE_V2),
      modifications: [{ chain: 0, position: 3, ...unk }],
    });
    assert.equal(masked.batch.tokens, 5);
    assert.equal(masked.batch.isModified[2], 0);
    assert.deepEqual(unknownMaskedTokens(masked.batch), [2]);
    const depth = masked.batch.msa.length / masked.batch.tokens;
    assert.ok(depth >= 3, `expected >= 3 MSA rows, got ${depth}`);
    assert.equal(masked.batch.msa[2], 20);
    for (let r = 1; r < depth; r += 1) assert.equal(masked.batch.msa[r * 5 + 2], 21);
  });
});

describe("opendde_v2 and CPU/WebGL template parity", () => {
  it("applies emptyTemplateGapAll and unknownMasked identically on WebGL slotCodes/slotGeometry", () => {
    // 4 tokens: protein A (0), protein X (1), RNA A (2), RNA N (3)
    const unknownMasked = [1, 3];
    const isNucleic = new Uint8Array([0, 0, 1, 1]);
    // No real templates: every empty slot gets GAP (21), except masked protein token -> UNK (20)
    for (let slot = 0; slot < 4; slot += 1) {
      const codes = slotCodes({
        template: null, tokens: 4, slot, firstEmpty: 0,
        emptyTemplateAatype: OPENDDE_V2.emptyTemplateAatype,
        emptyTemplateGapAll: OPENDDE_V2.emptyTemplateGapAll,
        protenixTemplateSlots: OPENDDE_V2.protenixTemplateSlots,
        unknownMasked, isNucleic,
      });
      assert.deepEqual(Array.from(codes), [21, 20, 21, 21]);
    }
    // With a real template in slot 0: empty slots 1..3 get 0 except masked protein -> 20
    const emptyAfterReal = slotCodes({
      template: null, tokens: 4, slot: 1, firstEmpty: 1,
      emptyTemplateAatype: OPENDDE_V2.emptyTemplateAatype,
      emptyTemplateGapAll: OPENDDE_V2.emptyTemplateGapAll,
      protenixTemplateSlots: OPENDDE_V2.protenixTemplateSlots,
      unknownMasked, isNucleic,
    });
    assert.deepEqual(Array.from(emptyAfterReal), [0, 20, 0, 0]);
    // Real slot: atoms zeroed at masked tokens (1 and 3); masked protein restype -> 20, nucleic keeps template code
    const real = makeSlot(4, [0, 7, 22, 24], {
      0: { 0: [0, 0, 0], 1: [1.5, 0, 0], 2: [2.5, 1, 0], 4: [1.5, -1, 1] },
      1: { 0: [3, 0, 0], 1: [4.5, 0, 0], 2: [5.5, 1, 0], 4: [4.5, -1, 1] },
      3: { 0: [6, 0, 0], 1: [7.5, 0, 0], 2: [8.5, 1, 0] },
    });
    const realCodes = slotCodes({
      template: real, tokens: 4, slot: 0, firstEmpty: 1,
      templateUncoveredChainGap: OPENDDE_V2.templateUncoveredChainGap,
      unknownMasked, isNucleic,
    });
    assert.deepEqual(Array.from(realCodes), [0, 20, 22, 24]);
    const maskedSlot = maskUnknownTemplateSlot(real, unknownMasked, isNucleic);
    assert.equal(maskedSlot.atomMask.slice(24, 48).every((v) => v === 0), true);
    assert.equal(maskedSlot.atomMask.slice(72, 96).every((v) => v === 0), true);
    assert.equal(maskedSlot.atomMask[0], 1);
    // slotGeometry sees zeroed masked atoms (no pseudo-beta / backbone mask on token 1)
    const geom = slotGeometry({
      template: real, tokens: 4, asymId: Int32Array.from([1, 1, 2, 2]),
      unknownMasked, isNucleic, policy: templatePolicyFor(OPENDDE_V2),
    });
    assert.ok(geom instanceof Float32Array);
    // Pair (0, 1) has pseudo-beta mask (offset 1) = 0 and backbone mask (offset 5) = 0 because token 1 was masked out
    const pair01 = (0 * 4 + 1) * 6;
    assert.equal(geom[pair01 + 1], 0);
    assert.equal(geom[pair01 + 5], 0);
  });

  it("matches WebGL on CPU templateEmbedding for emptyTemplateGapAll, unknownMasked, protenixSlotPadding, templateUncoveredChainGap, and geometrySlot", () => {
    const tokens = 4;
    const weights = probeTemplateWeights(4, 4);
    const pair = new Float32Array(tokens * tokens * 4);
    const pairMask = new Float32Array(tokens * tokens).fill(1);
    const asymId = Int32Array.from([1, 1, 2, 2]);
    const unknownMasked = [1, 3];
    const isNucleic = new Uint8Array([0, 0, 1, 1]);
    const approx = (actual, code) => assert.ok(Math.abs(actual - expectedCodeChannel0(code)) < 1e-4,
      `expected ${actual} ~= ${expectedCodeChannel0(code)} (code ${code})`);

    // 1. emptyTemplateGapAll: OPENDDE_V2 gives GAP (21) to all 4 empty slots; OPENDDE gives GAP to slot 0 and 0 to slots 1..3
    const v2Slots = [];
    templateEmbedding({ tokens, pair, pairMask, templates: 4, asymId, unknownMasked, isNucleic,
      onSlot: (s, act) => v2Slots.push(Float32Array.from(act)) }, weights, OPENDDE_V2);
    assert.equal(v2Slots.length, 4);
    for (let s = 1; s < 4; s += 1) assert.deepEqual(v2Slots[s], v2Slots[0]);
    approx(v2Slots[0][(0 * tokens + 0) * 4], 21);
    approx(v2Slots[0][(0 * tokens + 1) * 4], 20);
    approx(v2Slots[0][(0 * tokens + 3) * 4], 21); // nucleic masked token stays GAP (21)

    const v1Slots = [];
    templateEmbedding({ tokens, pair, pairMask, templates: 4, asymId,
      onSlot: (s, act) => v1Slots.push(Float32Array.from(act)) }, weights, OPENDDE);
    approx(v1Slots[0][0], 21); // slot 0 = GAP (21)
    approx(v1Slots[1][0], 0);  // slot 1 = 0

    // 2. protenixSlotPadding + templateUncoveredChainGap:
    // Slot 0 covers chain 1 only; slot 1 covers chain 1 only.
    const t0 = makeSlot(4, [0, 7, 21, 21]);
    const t1 = makeSlot(4, [2, 3, 21, 21]);
    const ddeSlots = [];
    templateEmbedding({ tokens, pair, pairMask, templates: 4, slots: [t0, t1], asymId,
      onSlot: (s, act) => ddeSlots.push(Float32Array.from(act)) }, weights, OPENDDE);
    // Slot 0 keeps GAP (21) on uncovered chain 2 (templateUncoveredChainGap: true)
    approx(ddeSlots[0][(0 * tokens + 2) * 4], 21);
    // Slot 1 zeroes uncovered chain 2 (0) via protenixSlotPadding
    approx(ddeSlots[1][(0 * tokens + 2) * 4], 0);
    // Empty slot 2 after real slots is 0 via protenixTemplateSlots
    approx(ddeSlots[2][(0 * tokens + 0) * 4], 0);

    const af3Slots = [];
    templateEmbedding({ tokens, pair, pairMask, templates: 4, slots: [t0], asymId,
      onSlot: (s, act) => af3Slots.push(Float32Array.from(act)) }, weights, ALPHAFOLD3);
    // AF3 has templateUncoveredChainGap: false -> uncovered chain 2 reads 0 even in slot 0
    approx(af3Slots[0][(0 * tokens + 2) * 4], 0);

    // 3. geometrySlot (OPENBIND0 modified: "unk_restype"):
    // Two tokens with aatype = 20 (UNK) carrying N(0), CA(1), C(2), CB(4) in ALA slots.
    const unkBackbone = makeSlot(2, [20, 20], {
      0: { 0: [0, 0, 0], 1: [1.45, 0, 0], 2: [2.4, 1.1, 0], 4: [1.45, -1.0, 1.1] },
      1: { 0: [4, 0, 0], 1: [5.45, 0, 0], 2: [6.4, 1.1, 0], 4: [5.45, -1.0, 1.1] },
    });
    const pair2 = new Float32Array(2 * 2 * 4);
    const mask2 = new Float32Array(2 * 2).fill(1);
    const asym2 = Int32Array.from([1, 1]);
    const obSlots = [];
    templateEmbedding({ tokens: 2, pair: pair2, pairMask: mask2, asymId: asym2, templates: 1, slots: [unkBackbone],
      onSlot: (s, act) => obSlots.push(Float32Array.from(act)) }, weights, OPENBIND0);
    const af3UnkSlots = [];
    templateEmbedding({ tokens: 2, pair: pair2, pairMask: mask2, asymId: asym2, templates: 1, slots: [unkBackbone],
      onSlot: (s, act) => af3UnkSlots.push(Float32Array.from(act)) }, weights, ALPHAFOLD3);
    // Under OPENBIND0 geometrySlot maps UNK(20)->ALA(0) so backbone frame [2,1,0] yields a non-zero unit vector
    // on pair (0, 1) (index 1, channel 3 -> offset 7); under ALPHAFOLD3 UNK uses degenerate [0,0,0] so unitVector = 0.
    assert.ok(obSlots[0][1 * 4 + 3] > 0.3);
    assert.ok(af3UnkSlots[0][1 * 4 + 3] < -0.5);
  });

  it("isNucleicOf mirrors isRna || isDna on a featurised batch", () => {
    const { batch } = af3BatchFromA3m("A:A:A", null, {
      ...featuriserDialect(OPENDDE_V2),
      chainKinds: ["protein", "rna", "dna"],
    });
    assert.deepEqual(Array.from(isNucleicOf(batch)), [0, 1, 1]);
  });
});
