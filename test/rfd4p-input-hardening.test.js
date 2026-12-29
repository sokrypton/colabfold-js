import test from 'node:test';
import assert from 'node:assert/strict';

import { toCifString, toPdbString } from '../shared/rfd4p/output.js';
import { parseCifBlock } from '../shared/rfd4p/pipeline/cif.js';
import { parseConditionSpecYaml } from '../shared/rfd4p/pipeline/spec.js';
import { COND, pairFeatures, trunkSeqFeatures } from '../shared/rfd4p/features.js';

function baseAtom(overrides = {}) {
  return {
    serial: 1,
    atomName: 'CA',
    resName: 'ALA',
    chainId: 'A',
    resId: 1,
    x: 1.0,
    y: 2.0,
    z: 3.0,
    occupancy: 1.0,
    bFactor: 0.0,
    element: 'C',
    ...overrides,
  };
}

test('output: toCifString rejects non-finite coordinates and formats large f64 half-to-even accurately', () => {
  assert.throws(() => toCifString([baseAtom({ x: Number.NaN })]), /finite/i);
  assert.throws(() => toCifString([baseAtom({ y: Number.POSITIVE_INFINITY })]), /finite/i);
  assert.throws(() => toCifString([baseAtom({ z: Number.NEGATIVE_INFINITY })]), /finite/i);

  // Large f64 coordinate (> 2^24 where Math.fround drops fractional digits)
  const cif = toCifString([baseAtom({ x: 100000000.123, y: -0.0001, z: 1.0015 })]);
  assert.match(cif, /100000000\.123\s+0\.000\s+1\.002/);
});

test('output: toPdbString rejects non-finite or out-of-range coordinates and clamps occupancy/bFactor column width', () => {
  assert.throws(() => toPdbString([baseAtom({ x: Number.NaN })]), /finite/i);
  assert.throws(() => toPdbString([baseAtom({ y: Number.POSITIVE_INFINITY })]), /finite/i);
  assert.throws(() => toPdbString([baseAtom({ x: 10000.0 })]), /exceeds fixed-width PDB range/i);
  assert.throws(() => toPdbString([baseAtom({ z: -1000.0 })]), /exceeds fixed-width PDB range/i);

  const pdb = toPdbString([baseAtom({ occupancy: 12345.67, bFactor: -500.25 })]);
  const atomLine = pdb.split('\n').find((l) => l.startsWith('ATOM  '));
  assert.ok(atomLine, 'expected ATOM line');
  // Fixed-width PDB occupancy (cols 55-60, 0-based 54..60) and bFactor (cols 61-66, 0-based 60..66)
  assert.equal(atomLine.slice(54, 60), '999.99');
  assert.equal(atomLine.slice(60, 66), '-99.99');
});

test('cif: parseCifBlock handles multiline/unclosed semicolon text, case-insensitive data_ blocks, and quoted data_ values', () => {
  const validMultiline = [
    'DATA_first',
    '_entry.id TEST',
    '_note.text',
    ';line one',
    'line two',
    ';',
    '_tag.val \'data_foo\'',
    'loop_',
    '_tbl.a',
    '_tbl.b',
    '\'data_foo\' row1',
    'row2 \'DATA_bar\'',
    'Data_second',
    '_entry.id SECOND',
    '_extra.tag LEAKED',
  ].join('\n');
  const parsedValid = parseCifBlock(validMultiline);
  assert.deepEqual(parsedValid.entry?.id, ['TEST']);
  assert.deepEqual(parsedValid.note?.text, ['line one\nline two']);
  assert.deepEqual(parsedValid.tag?.val, ['data_foo']);
  assert.deepEqual(parsedValid.tbl?.a, ['data_foo', 'row2']);
  assert.deepEqual(parsedValid.tbl?.b, ['row1', 'DATA_bar']);
  assert.equal(parsedValid.extra, undefined);

  const unclosed = [
    'data_first',
    '_entry.id TEST',
    '_note.text',
    ';unclosed comment line',
    '_cell.length_a 42.5',
  ].join('\n');
  const parsedUnclosed = parseCifBlock(unclosed);
  assert.deepEqual(parsedUnclosed.entry?.id, ['TEST']);
  assert.deepEqual(parsedUnclosed.cell?.length_a, ['42.5']);

  const multiBlock = [
    'data_first',
    '_entry.id FIRST',
    'data_second',
    '_entry.id SECOND',
    '_extra.tag LEAKED',
  ].join('\n');
  const parsedMulti = parseCifBlock(multiBlock);
  assert.deepEqual(parsedMulti.entry?.id, ['FIRST']);
  assert.equal(parsedMulti.extra, undefined);
});

test('spec: parseConditionSpecYaml handles escaped quotes/comments, single-char quotes, scientific floats, and trailing backslashes', () => {
  const yaml = [
    'label: "keep \\" # inside quotes" # trailing comment',
    'quote_char: "',
    'sci_val: 1e-5',
    'dot_val: .5',
    'items: ["a\\\\", "b"]',
  ].join('\n');
  const parsed = parseConditionSpecYaml(yaml);
  assert.equal(parsed.label, 'keep " # inside quotes');
  assert.equal(parsed.quote_char, '"');
  assert.equal(parsed.sci_val, 1e-5);
  assert.equal(parsed.dot_val, 0.5);
  assert.deepEqual(parsed.items, ['a\\', 'b']);

  const withFollowing = parseConditionSpecYaml('items: ["a\\\\", "b"]\nafter: 1');
  assert.deepEqual(withFollowing, { items: ['a\\', 'b'], after: 1 });

  assert.deepEqual(parseConditionSpecYaml('"k\\\\": 1'), { 'k\\': 1 });
  assert.deepEqual(parseConditionSpecYaml('m: {"a\\\\": 1, "b": 2}'), { m: { 'a\\': 1, b: 2 } });
});

test('features: trunkSeqFeatures sanitizes Infinity and NaN in cond_a37coors_nm, cond_a37coors_internal_nm, atom_charge, and atomic_element', () => {
  const n = 2;
  const crd = new Float32Array(n * 37 * 3).fill(Number.NaN);
  // Token 0 atom 0: partial Infinity (must be treated as unknown, not emit Infinity)
  crd[0] = 10.0;
  crd[1] = Number.POSITIVE_INFINITY;
  crd[2] = 5.0;
  // Token 1 atom 0: fully finite (must emit [1, 2, 3] and mask 1)
  crd[37 * 3 + 0] = 10.0;
  crd[37 * 3 + 1] = 20.0;
  crd[37 * 3 + 2] = 30.0;

  const ic = new Float32Array(n * 37 * 3);
  ic[0] = Number.POSITIVE_INFINITY;
  const grp = new Int32Array(n * 37).fill(-1);
  grp[0] = 2; // relative group (neither UNKNOWN=-1 nor ABSOLUTE=0)

  const charge = new Float32Array(n * 37);
  charge[1] = Number.NaN;
  const element = new Float32Array(n * 37);
  element[1] = Number.NaN;

  const embCharge = new Float32Array(11 * 16).fill(1.0);
  const embElem = new Float32Array(128 * 16).fill(2.0);
  const weights = {
    'p.feat_creators.2.embedding.weight': { data: embCharge, shape: [11, 16] },
    'p.feat_creators.3.embedding.weight': { data: embElem, shape: [128, 16] },
  };
  const batch = {
    padding_mask: new Uint8Array([1, 1]),
    atom37_mask: new Uint8Array(n * 37).fill(1),
    token_type: new Int32Array([3, 3]), // TOKEN_TYPE_ATOMIZED = 3
    [COND.CRD]: crd,
    [COND.INTCRD]: ic,
    [COND.CRDGRP]: grp,
    charge,
    element,
  };
  const res = trunkSeqFeatures(batch, {
    n,
    xt: { bb_ca: new Float32Array(n * 3), local_latents: new Float32Array(n * 32) },
    feats: ['cond_a37coors_nm', 'cond_a37coors_internal_nm', 'atom_charge', 'atomic_element'],
    weights,
    prefix: 'p',
  });
  assert.ok(Array.from(res.data).every(Number.isFinite), 'all trunkSeqFeatures outputs must be finite');
  // Token 0 atom 0 in cond_a37coors_nm must be masked as unknown (mask=0)
  assert.equal(res.data[111], 0);
  // Token 1 atom 0 in cond_a37coors_nm must be valid with scaled coords [1, 2, 3] and mask=1
  const row1 = res.dim;
  assert.equal(res.data[row1 + 0], 1);
  assert.equal(res.data[row1 + 1], 2);
  assert.equal(res.data[row1 + 2], 3);
  assert.equal(res.data[row1 + 111], 1);
});

test('features: pairFeatures validates dist.dim, handles dim<=2, keys cache on dist/feats, and supports dist.dim > 255', () => {
  const n = 2;
  const batch = {
    padding_mask: new Uint8Array([1, 1]),
    token_idx: new Int32Array([0, 1]),
    molecule_iid: new Int32Array([0, 0]),
  };
  const ca0 = new Float32Array([0, 0, 0, 1.0, 0, 0]);
  const ca1 = new Float32Array([0, 0, 0, 0.2, 0, 0]);

  // Invalid dist.dim must throw RangeError
  assert.throws(
    () => pairFeatures(batch, { n, caNm: ca0, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 0, min: 0.1, max: 3 } }),
    RangeError,
  );

  // dist.dim = 1 must place every valid pair into bin 0 without NaN limits
  const d1 = pairFeatures(batch, { n, caNm: ca0, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 1, min: 0.5, max: 2.5 } });
  assert.equal(d1.dim, 1);
  assert.deepEqual(Array.from(d1.data), [1, 1, 1, 1]);

  // dist.dim = 2 must not produce NaN limits (r=1.0 > min=0.5 -> bin 1, r=0.0 <= 0.5 -> bin 0)
  const d2 = pairFeatures(batch, { n, caNm: ca0, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 2, min: 0.5, max: 2.5 } });
  assert.equal(d2.data[0 * 2 + 0], 1, 'self pair r=0 should land in bin 0');
  assert.equal(d2.data[1 * 2 + 1], 1, 'pair r=1.0 > 0.5 should land in bin 1');

  // ca_coors_nm_pair_dists with skipPairDists: true must set distOffset=0 and leave bins zeroed
  const skipCache = {};
  const skipped = pairFeatures(batch, {
    n,
    caNm: ca0,
    feats: ['ca_coors_nm_pair_dists'],
    dist: { dim: 4, min: 0.1, max: 2.0 },
    skipPairDists: true,
    cache: skipCache,
  });
  assert.equal(skipped.distOffset, 0);
  const skippedSum = skipped.data.reduce((acc, v) => acc + v, 0);
  assert.equal(skippedSum, 0);
  assert.equal(skipCache.prevBins, undefined);

  // Cache must invalidate when dist.min/max changes (same n and stride)
  const cache = {};
  const cA = pairFeatures(batch, { n, caNm: ca0, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 4, min: 0.1, max: 0.5 }, cache });
  const cAFirst = Float32Array.from(cA.data);
  const cB = pairFeatures(batch, { n, caNm: ca0, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 4, min: 2.0, max: 5.0 }, cache });
  const cBFresh = pairFeatures(batch, { n, caNm: ca0, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 4, min: 2.0, max: 5.0 } });
  assert.deepEqual(Array.from(cB.data), Array.from(cBFresh.data));
  assert.notDeepEqual(Array.from(cAFirst), Array.from(cB.data));

  // prevBins > 255 must clear previous bin > 255 properly on cached update
  const cacheBig = {};
  pairFeatures(batch, { n, caNm: ca0, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 300, min: 0.0, max: 0.5 }, cache: cacheBig });
  const bigUpdated = pairFeatures(batch, { n, caNm: ca1, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 300, min: 0.0, max: 0.5 }, cache: cacheBig });
  const bigFresh = pairFeatures(batch, { n, caNm: ca1, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 300, min: 0.0, max: 0.5 } });
  assert.deepEqual(Array.from(bigUpdated.data), Array.from(bigFresh.data));
});
