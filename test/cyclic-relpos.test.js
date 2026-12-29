// A head-to-tail cyclic chain's relative position on every page backend: the integer wrap the kernels compile against
// the host's cyclicOffset, the features that carry each residue's period, and - the half that keeps every other fold
// bit-identical - that a fold with no cyclic chain compiles exactly the source it did before.
import { test } from "node:test";
import assert from "node:assert/strict";
import { cyclicOffset, glslWithCyclic, hasCyclic, wgslWithCyclic } from "../shared/af3/featurise/cyclic.js";
import { cyclicChainFeatures } from "../shared/input/query-only-features.js";
import { relativePositionBins } from "../cpu/esmfold2/pair-features.js";
import { relativeEncodingSource, tokenIdentity, identityIsCyclic } from "../webgl/af3/trunk/embedder.js";
import { rawRelativeSource } from "../webgl/af3/diffusion/conditioning.js";
import { relativeEncodingSource as ef2Relative } from "../webgl/esmfold2/pair-features.js";
import { relativeSource as bioemu2Relative } from "../webgl/bioemu2/sequence.js";
import { pairEmbedSource } from "../webgl/af2/evoformer/input-embedder.js";

// The kernels' integer form (cyclic.js WRAP_WGSL / WRAP_GLSL), written out in JS with truncating division.
function kernelWrap(d, p) {
  if (p <= 0) return d;
  const a = Math.abs(d);
  let q = Math.trunc(a / p);
  const r = a - q * p;
  if (2 * r > p || (2 * r === p && (q & 1) === 1)) q += 1;
  return d >= 0 ? a - q * p : -(a - q * p);
}

test("the kernels' integer wrap is the host's cyclicOffset (round half to even)", () => {
  for (let p = 1; p < 40; p += 1) {
    for (let d = -90; d <= 90; d += 1) assert.equal(kernelWrap(d, p) + 0, cyclicOffset(d, p) + 0, `d ${d} p ${p}`);
  }
});

test("a chain's period and chain index, absent unless a chain is cyclic", () => {
  assert.equal(cyclicChainFeatures(5, [2, 3], [false, false]), null);
  assert.equal(cyclicChainFeatures(5, [2, 3], undefined), null);
  const { period, chain } = cyclicChainFeatures(5, [2, 3], [false, true]);
  assert.deepEqual([...period], [0, 0, 3, 3, 3]);
  assert.deepEqual([...chain], [0, 0, 1, 1, 1]);
  assert.deepEqual([...cyclicChainFeatures(4, undefined, [true]).period], [4, 4, 4, 4]);
  assert.throws(() => cyclicChainFeatures(5, [2, 3], [true]), /2 chains/);
});

test("ESMFold2's residue bins wrap within a cyclic chain and nowhere else", () => {
  const n = 6;
  const features = {
    residueIndex: Int32Array.from([0, 1, 2, 3, 0, 1]), tokenIndex: Int32Array.from([0, 1, 2, 3, 4, 5]),
    asymId: Int32Array.from([1, 1, 1, 1, 2, 2]), entityId: Int32Array.from([1, 1, 1, 1, 2, 2]),
    symId: Int32Array.from([1, 1, 1, 1, 1, 1]),
  };
  const linear = relativePositionBins(features, n);
  const cyclic = relativePositionBins({ ...features, cyclicPeriod: Int32Array.from([4, 4, 4, 4, 0, 0]) }, n);
  assert.notDeepEqual(linear, cyclic);
  const plain = relativePositionBins({ ...features, cyclicPeriod: Int32Array.from([0, 0, 0, 0, 0, 0]) }, n);
  assert.deepEqual(linear, plain);
});

test("a fold with no cyclic chain compiles the same WebGL sources; a cyclic one wraps exactly the residue offset", () => {
  const code = (x) => (typeof x === "string" ? x : x.code);
  const pairs = [
    [relativeEncodingSource(9, 128), relativeEncodingSource(9, 128, true)],
    [rawRelativeSource(9, 139), rawRelativeSource(9, 139, true)],
    [ef2Relative(9, 128), ef2Relative(9, 128, true)],
    [bioemu2Relative(9), bioemu2Relative(9, true)],
    [pairEmbedSource({ length: 9, targetChannels: 22, pairChannels: 128, chains: false }),
      pairEmbedSource({ length: 9, targetChannels: 22, pairChannels: 128, chains: false, cyclic: true })],
    [pairEmbedSource({ length: 9, targetChannels: 22, pairChannels: 128, chains: true }),
      pairEmbedSource({ length: 9, targetChannels: 22, pairChannels: 128, chains: true, cyclic: true })],
  ];
  for (const [linear, cyclic] of pairs) {
    assert.ok(!code(linear).includes("cyclicWrap"));
    // the helper's definition and exactly one use
    assert.equal(code(cyclic).match(/cyclicWrap\(/g).length, 2);
  }
});

test("the WebGL AF3 identity carries the period lane only for a cyclic fold", () => {
  const features = {
    residueIndex: [0, 1, 2], tokenIndex: [0, 1, 2], asymId: [1, 1, 1], entityId: [1, 1, 1], symId: [1, 1, 1],
  };
  assert.equal(tokenIdentity(features, 3).length, 15);
  assert.equal(tokenIdentity({ ...features, cyclicPeriod: [0, 0, 0] }, 3).length, 15);
  const cyclic = tokenIdentity({ ...features, cyclicPeriod: [3, 3, 3] }, 3);
  assert.equal(cyclic.length, 18);
  assert.ok(identityIsCyclic({ elements: cyclic.length }, 3));
  assert.ok(!hasCyclic([0, 0]) && hasCyclic([0, 2]));
});

test("the source helpers refuse a kernel that no longer computes what they wrap", () => {
  assert.throws(() => wgslWithCyclic("fn a() {}", { anchor: "fn a() {}", finds: ["x - y"], period: "1" }), /no longer computes/);
  assert.throws(() => glslWithCyclic("int a;", { anchor: "int b;", finds: ["int a"], period: "1" }), /no longer has/);
});
