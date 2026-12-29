// A head-to-tail cyclic chain's relative position on every page backend: the integer wrap the kernels compile against
// the host's cyclicOffset, the features that carry each residue's period, and - the half that keeps every other fold
// bit-identical - that a fold with no cyclic chain compiles exactly the source it did before.
import { test } from "node:test";
import assert from "node:assert/strict";
import { cyclicOffset, glslWithCyclic, hasCyclic, wgslWithCyclic } from "../shared/af3/featurise/cyclic.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { ROSETTAFOLD3, featuriserDialect } from "../shared/af3/dialect.js";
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

// The saved job carries the cyclic chains back: a page's archive and the job it hands the native worker are written
// by jobRequestJson / jobInputJson, and the server dialect has no cyclic field - so such a job is written open, each
// cyclic entry `cyclic: true`, and reads back to the same rows (the same chains cyclic, the same chains linear).
import { jobFromJson, jobInputJson, jobRequestJson } from "../fold/input/job-json.js";
import { expandEntities } from "../fold/input/entities.js";

test("a cyclic job round-trips through the archive and the worker's job", () => {
  const job = JSON.stringify({ name: "kalata", modelSeeds: [1], dialect: "alphafold3", version: 1,
    sequences: [{ protein: { id: "A", sequence: "GLPVCGETCVGGTCNTPGCTCSWPVCTRN", cyclic: true } },
                { protein: { id: "B", sequence: "GWSTELEKHREELKEFLKKEGITLGFTNAEKQEQAQKLGLGKKVSPELLIKAFAILKK" } },
                { rna: { id: "C", sequence: "GGACUUCGG" } }],
    cyclicChains: ["C"] });
  const read = jobFromJson(job);
  assert.deepEqual(expandEntities(read.entities).polymerCyclic, [true, false, true]);
  for (const written of [jobInputJson({ name: "k", seed: 1, entities: read.entities }),
                         jobRequestJson({ name: "k", seed: 1, entities: read.entities })]) {
    const parsed = JSON.parse(written);
    const top = Array.isArray(parsed) ? parsed[0] : parsed;
    assert.notEqual(top.dialect, "alphafoldserver", "the server dialect would drop the cyclic flag");
    assert.deepEqual(expandEntities(jobFromJson(written).entities).polymerCyclic, [true, false, true]);
  }
  // ...and a job with nothing cyclic is written exactly as before: the server dialect, no `cyclic` key
  const linear = jobFromJson(JSON.stringify({ name: "l", modelSeeds: [1], dialect: "alphafold3", version: 1,
    sequences: [{ protein: { id: "A", sequence: "GLPVCGETCVGG" } }] }));
  const server = jobRequestJson({ name: "l", seed: 1, entities: linear.entities });
  assert.equal(JSON.parse(server)[0].dialect, "alphafoldserver");
  assert.equal(server.includes("cyclic"), false);
  assert.equal(expandEntities(linear.entities).polymerCyclic, undefined);
});

const MINI_LIGAND = {
  code: "LIG",
  atoms: [
    { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 },
    { name: "O1", element: 8, charge: 0, x: 1.4, y: 0, z: 0 },
  ],
  bonds: [{ from: 0, to: 1, order: 1 }],
};

test("RF3 cyclicPeriod indexes polymerCyclic by outputAsymId under non-alphabetical chainIds", () => {
  const { batch } = af3BatchFromA3m("ACDEF:GHIK", null, {
    ...featuriserDialect(ROSETTAFOLD3),
    chainKinds: ["protein", "protein"],
    chainIds: ["B", "A"],
    polymerCyclic: [true, false],
  });
  // RF3 ranks asymId alphabetically ("A_1" -> 1, "B_1" -> 2), while outputAsymId keeps job chain order.
  assert.deepEqual([...batch.asymId], [2, 2, 2, 2, 2, 1, 1, 1, 1]);
  assert.deepEqual([...batch.outputAsymId], [1, 1, 1, 1, 1, 2, 2, 2, 2]);
  assert.deepEqual([...batch.features.cyclicPeriod], [5, 5, 5, 5, 5, 0, 0, 0, 0]);
});

test("RF3 cyclicPeriod keeps full residue period (5, not 4 or token count) on covalently bonded cyclic protein + ligand", () => {
  const { batch } = af3BatchFromA3m("ACDEC", null, {
    ...featuriserDialect(ROSETTAFOLD3),
    chainKinds: ["protein"],
    chainIds: ["A", "B"],
    ligands: [MINI_LIGAND],
    bonds: [{ from: { asym: 0, residue: 5, atom: "SG" }, to: { asym: 1, residue: 1, atom: "C1" }, order: 1 }],
    polymerCyclic: [true],
  });
  // Residue 5 (CYS) is atomized into multiple tokens and moved to the ligand's model asymId,
  // while outputAsymId keeps all protein tokens on chain 1 and ligand tokens on chain 2.
  const proteinTokens = [];
  const ligandTokens = [];
  for (let t = 0; t < batch.outputAsymId.length; t += 1) {
    if (batch.outputAsymId[t] === 1) proteinTokens.push(t);
    else ligandTokens.push(t);
  }
  assert.ok(proteinTokens.length > 5, "residue 5 should be atomized into multiple tokens");
  assert.equal(ligandTokens.length, 2);
  // Atomized residue 5 moved into the ligand's model asymId
  assert.equal(batch.asymId[proteinTokens[4]], batch.asymId[ligandTokens[0]]);
  // Period is the 5 distinct residues of chain 1 (not 4, not proteinTokens.length), and 0 on ligand tokens
  for (const t of proteinTokens) assert.equal(batch.features.cyclicPeriod[t], 5);
  for (const t of ligandTokens) assert.equal(batch.features.cyclicPeriod[t], 0);
});

test("RF3 cyclicPeriod ignores merged covalently bonded ligands ranked ahead of a cyclic protein", () => {
  const { batch } = af3BatchFromA3m("ACDEF", null, {
    ...featuriserDialect(ROSETTAFOLD3),
    chainKinds: ["protein"],
    chainIds: ["C", "B", "A"],
    ligands: [MINI_LIGAND, MINI_LIGAND],
    bonds: [{ from: { asym: 1, residue: 1, atom: "C1" }, to: { asym: 2, residue: 1, atom: "C1" }, order: 1 }],
    polymerCyclic: [true],
  });
  // Merged ligand unit "A_1,B_1" ranks ahead of "C_1", so ligands hold asymId 1 and protein holds asymId 2.
  assert.deepEqual([...batch.asymId], [2, 2, 2, 2, 2, 1, 1, 1, 1]);
  assert.deepEqual([...batch.outputAsymId], [1, 1, 1, 1, 1, 2, 2, 3, 3]);
  assert.deepEqual([...batch.features.cyclicPeriod], [5, 5, 5, 5, 5, 0, 0, 0, 0]);
});
