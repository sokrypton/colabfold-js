import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pdbSlots, toPdb } from "../shared/af3/structure/pdb.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { parseCcdComponent, ligandChain } from "../shared/af3/featurise/ccd-component.js";

function makeAtomNameChars(names) {
  const out = new Int32Array(names.length * 4);
  for (let i = 0; i < names.length; i += 1) {
    const name = names[i].padEnd(4, " ");
    for (let j = 0; j < 4; j += 1) out[i * 4 + j] = name.charCodeAt(j) - 32;
  }
  return out;
}

function makeOneTokenBatch({ predMask, bonds, standard = false, adjacentHet = false }) {
  const tokens = 3;
  const dense = 4;
  const names = [
    "N", "CA", "C", "O", // token 0: GLY or adjacent HETATM span
    "N", "CA", "CB", "OG", // token 1: SEP (oneToken modified)
    "N", "CA", "C", "O", // token 2: GLY or adjacent HETATM span
  ];
  const elements = new Uint8Array([
    7, 6, 6, 8,
    7, 6, 6, 8,
    7, 6, 6, 8,
  ]);
  const modifiedSpans = [];
  if (adjacentHet) {
    modifiedSpans.push({ from: 0, count: 1, code: "TPO", residue: 0, oneToken: true, bonds: [] });
  }
  modifiedSpans.push({
    from: 1,
    count: 1,
    code: "SEP",
    residue: 1,
    oneToken: true,
    ...(standard ? { standard: true } : {}),
    bonds,
  });
  if (adjacentHet) {
    modifiedSpans.push({ from: 2, count: 1, code: "PTR", residue: 2, oneToken: true, bonds: [] });
  }
  return {
    tokens,
    dense,
    sequence: "GSG",
    asymId: new Int32Array([1, 1, 1]),
    predDenseAtomMask: new Uint8Array(predMask),
    refAtomNameChars: makeAtomNameChars(names),
    refElement: elements,
    features: {
      asymId: new Int32Array([1, 1, 1]),
      residueIndex: new Int32Array([1, 2, 3]),
      aatype: new Int32Array([7, 20, 7]),
      isProtein: new Uint8Array([1, 1, 1]),
      isDna: new Uint8Array([0, 0, 0]),
      isRna: new Uint8Array([0, 0, 0]),
      isLigand: new Uint8Array([0, 0, 0]),
    },
    modifiedSpans,
    ligandSpans: [],
  };
}

function makeMultiTokenLigandBatch({ predMask, ligandBonds, extraLigandSpans = [] }) {
  const tokens = 4;
  const dense = 2;
  const names = [
    "C1", "", // token 0: preceding HETATM ligand A
    "C2", "", // token 1: target ligand B atom 0
    "O2", "", // token 2: target ligand B atom 1
    "C3", "", // token 3: following HETATM ligand C
  ];
  const elements = new Uint8Array([6, 0, 6, 0, 8, 0, 6, 0]);
  return {
    tokens,
    dense,
    sequence: "",
    asymId: new Int32Array([1, 2, 2, 3]),
    predDenseAtomMask: new Uint8Array(predMask),
    refAtomNameChars: makeAtomNameChars(names),
    refElement: elements,
    features: {
      asymId: new Int32Array([1, 2, 2, 3]),
      residueIndex: new Int32Array([1, 1, 1, 1]),
      aatype: new Int32Array([20, 20, 20, 20]),
      isProtein: new Uint8Array([0, 0, 0, 0]),
      isDna: new Uint8Array([0, 0, 0, 0]),
      isRna: new Uint8Array([0, 0, 0, 0]),
      isLigand: new Uint8Array([1, 1, 1, 1]),
    },
    modifiedSpans: [],
    ligandSpans: [
      { from: 0, count: 1, code: "LGA", bonds: [] },
      { from: 1, count: 2, code: "LGB", bonds: ligandBonds },
      { from: 3, count: 1, code: "LGC", bonds: [] },
      ...extraLigandSpans,
    ],
  };
}

/** Exact directed CONECT partner lists without Set-collapsing duplicates. */
function parseDirectedConect(pdb) {
  const byAtom = new Map();
  for (const line of pdb.split("\n")) {
    if (!line.startsWith("CONECT")) continue;
    const nums = [];
    for (let pos = 6; pos + 5 <= line.length; pos += 5) {
      const s = line.slice(pos, pos + 5).trim();
      if (s) nums.push(Number.parseInt(s, 10));
    }
    const [src, ...dsts] = nums;
    if (!byAtom.has(src)) byAtom.set(src, []);
    byAtom.get(src).push(...dsts);
  }
  return Object.fromEntries([...byAtom.entries()].sort((a, b) => a[0] - b[0]));
}

function conectLineCountsFor(pdb, serial) {
  const counts = [];
  for (const line of pdb.split("\n")) {
    if (!line.startsWith("CONECT")) continue;
    const nums = [];
    for (let pos = 6; pos + 5 <= line.length; pos += 5) {
      const s = line.slice(pos, pos + 5).trim();
      if (s) nums.push(Number.parseInt(s, 10));
    }
    if (nums[0] === serial) counts.push(nums.length - 1);
  }
  return counts;
}

function serialsByResAndAtom(pdb) {
  const map = new Map();
  for (const line of pdb.split("\n")) {
    if (!line.startsWith("ATOM  ") && !line.startsWith("HETATM")) continue;
    const serial = Number.parseInt(line.slice(6, 11), 10);
    const atom = line.slice(12, 16).trim();
    const resSeq = Number.parseInt(line.slice(22, 27), 10);
    map.set(`${resSeq}:${atom}`, serial);
  }
  return map;
}

test("oneToken CONECT skips masked slot 0 instead of emitting serial 0", () => {
  const batch = makeOneTokenBatch({
    predMask: [
      1, 1, 1, 1, // token 0: serials 1..4
      0, 1, 1, 1, // token 1 (SEP): slot 0 masked, emitted serials 5 (CA), 6 (CB), 7 (OG)
      1, 1, 1, 1, // token 2: serials 8..11
    ],
    bonds: [
      { from: 0, to: 1 },
      { from: 1, to: 2 },
      { from: 2, to: 3 },
    ],
  });
  const coords = new Float32Array(batch.tokens * batch.dense * 3);
  const pdb = toPdb(batch, coords);
  const serials = serialsByResAndAtom(pdb);
  assert.equal(serials.get("2:CA"), 5);
  assert.equal(serials.get("2:CB"), 6);
  assert.equal(serials.get("2:OG"), 7);
  // Only bonds between emitted atoms (5-6 and 6-7); never serial 0 or token 0 atoms.
  assert.deepEqual(parseDirectedConect(pdb), { 5: [6], 6: [5, 7], 7: [6] });
});

test("oneToken CONECT uses emitted slot serials when an intermediate slot is masked and emits nothing when all slots are masked", () => {
  const batch = makeOneTokenBatch({
    predMask: [
      1, 1, 1, 1, // token 0: serials 1..4
      1, 0, 1, 1, // token 1 (SEP): slot 1 masked -> N=5, CB=6, OG=7
      1, 1, 1, 1, // token 2: N=8..O=11
    ],
    bonds: [
      { from: 0, to: 1 },
      { from: 1, to: 2 },
      { from: 2, to: 3 },
    ],
  });
  const coords = new Float32Array(batch.tokens * batch.dense * 3);
  const pdb = toPdb(batch, coords);
  const serials = serialsByResAndAtom(pdb);
  assert.equal(serials.get("2:N"), 5);
  assert.equal(serials.get("2:CB"), 6);
  assert.equal(serials.get("2:OG"), 7);
  assert.equal(serials.get("3:N"), 8);
  // Must bond CB(6)-OG(7), not shifted 7-8 into the next residue!
  assert.deepEqual(parseDirectedConect(pdb), { 6: [7], 7: [6] });

  // All slots masked on the oneToken residue -> zero CONECT lines.
  const allMasked = makeOneTokenBatch({
    adjacentHet: true,
    predMask: [
      1, 1, 1, 1,
      0, 0, 0, 0,
      1, 1, 1, 1,
    ],
    bonds: [{ from: 0, to: 1 }, { from: 1, to: 2 }],
  });
  assert.deepEqual(parseDirectedConect(toPdb(allMasked, coords)), {});
});

test("oneToken CONECT rejects out-of-range, non-integer, null, self, duplicate, and standard-span bonds even next to HETATM spans", () => {
  const batch = makeOneTokenBatch({
    adjacentHet: true,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [
      null,
      { from: -1, to: 0 }, // would land on token 0 slot 3 (serial 4) without bond.from < 0 guard
      { from: 0, to: -1 }, // would land on token 0 slot 3 (serial 4) without bond.to < 0 guard
      { from: 4, to: 0 }, // would land on token 2 slot 0 (serial 9) without bond.from >= dense guard
      { from: 0, to: 4 }, // would land on token 2 slot 0 (serial 9) without bond.to >= dense guard
      { from: 0.5, to: 1 },
      { from: 0, to: 1.5 },
      { from: Number.NaN, to: 1 },
      { from: undefined, to: 1 },
      { from: "0", to: 1 },
      { from: 1, to: 1 },
      { from: 0, to: 1 },
      { from: 0, to: 1 },
      { from: 1, to: 0 },
    ],
  });
  const coords = new Float32Array(batch.tokens * batch.dense * 3);
  // Exact single directed edge 5 <-> 6, no leaks to adjacent HETATM serials 4 or 9, no duplicate entries.
  assert.deepEqual(parseDirectedConect(toPdb(batch, coords)), { 5: [6], 6: [5] });

  const stdBatch = makeOneTokenBatch({
    adjacentHet: true,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [{ from: 0, to: 1 }, { from: -1, to: 0 }, { from: 0, to: 4 }],
    standard: true,
  });
  const stdPdb = toPdb(stdBatch, coords);
  assert.deepEqual(parseDirectedConect(stdPdb), {});
  // Token 1 (residue 2) is a standard atomised residue -> must be emitted as ATOM, not HETATM.
  const tok1Lines = stdPdb.split("\n").filter((l) => (l.startsWith("ATOM  ") || l.startsWith("HETATM")) && l.slice(22, 26).trim() === "2");
  assert.equal(tok1Lines.length, 4);
  assert.ok(tok1Lines.every((l) => l.startsWith("ATOM  ") && l.slice(17, 20) === "SER"));
  // Adjacent HETATM tokens (TPO at token 0 and PTR at token 2) must remain emitted as HETATM (no loop-bound over-claim).
  const stdHetLines = stdPdb.split("\n").filter((l) => l.startsWith("HETATM"));
  assert.ok(stdHetLines.some((l) => l.slice(17, 20) === "TPO"));
  assert.ok(stdHetLines.some((l) => l.slice(17, 20) === "PTR"));

  // Shuffled partner bond insertion order must emit numerically sorted partner serials on CONECT lines
  // (including across a decimal digit boundary like 9 vs 10, catching lexicographic .sort() bugs).
  const shuffledBatch = makeOneTokenBatch({
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [{ from: 0, to: 3 }, { from: 0, to: 1 }, { from: 0, to: 2 }],
  });
  // Place a 4-atom one-token span at token 2 (serials 9, 10, 11, 12) bonded 12->10, 12->9, 12->11.
  shuffledBatch.modifiedSpans.push({
    from: 2,
    count: 1,
    code: "PTR",
    oneToken: true,
    bonds: [{ from: 3, to: 1 }, { from: 3, to: 0 }, { from: 3, to: 2 }],
  });
  const shuffledConect = toPdb(shuffledBatch, coords).split("\n").filter((l) => l.startsWith("CONECT"));
  assert.deepEqual(shuffledConect, [
    "CONECT    5    6    7    8",
    "CONECT    6    5",
    "CONECT    7    5",
    "CONECT    8    5",
    "CONECT    9   12",
    "CONECT   10   12",
    "CONECT   11   12",
    "CONECT   12    9   10   11",
  ]);

  // Malformed standard/oneToken spans (non-string, blank, newline code, or non-boolean flags)
  // must NOT claim tokens or suppress a valid ligand span at the same token.
  const malformedStdBatch = makeOneTokenBatch({
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [],
  });
  malformedStdBatch.modifiedSpans = [
    { from: 1, count: 1, standard: true, code: null },
    { from: 1, count: 1, standard: true, code: 123 },
    { from: 1, count: 1, standard: true, code: "" },
    { from: 1, count: 1, standard: true, code: "   " },
    { from: 1, count: 1, standard: true, code: "   BAD" },
    { from: 1, count: 1, standard: true, code: "A\nB" },
    { from: 1, count: 1, standard: true, code: "A\rB" },
    { from: 1, count: 1, standard: true, code: "A\x00B" },
    { from: 1, count: 1, standard: true, code: "A\x1fB" },
    { from: 1, count: 1, standard: true, code: "A\x7fB" },
    { from: 1, count: 1, standard: true, code: "ABC\n" },
    { from: 1, count: 1, standard: true, code: "AéB" },
    { from: 1, count: 1, standard: true, code: "A\u2028B" },
    { from: 1, count: 1, standard: "true", code: "SER" },
    { from: 1, count: 1, standard: null, code: "SER" },
    { from: 1, count: 1, oneToken: "true", code: "BAD", bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: 1, oneToken: 1, code: "BAD", bonds: [{ from: 0, to: 2 }] },
    { from: 1, count: 1, oneToken: null, code: "BAD", bonds: [{ from: 0, to: 2 }] },
  ];
  malformedStdBatch.ligandSpans = [
    { from: 0, count: 1, code: "ALA", standard: true, bonds: [{ from: 0, to: 1 }] },
    { from: 0, count: 1, code: "SUP", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: 1, code: "  A", oneToken: true, standard: false, bonds: [{ from: 0, to: 1 }] },
    { from: 2, count: 1, code: "M2L", oneToken: false, standard: false, bonds: [] },
  ];
  const malformedStdPdb = toPdb(malformedStdBatch, coords);
  const supLines = malformedStdPdb.split("\n").filter((l) => l.startsWith("HETATM") && l.slice(17, 20) === "SUP");
  const rightJustLines = malformedStdPdb.split("\n").filter((l) => l.startsWith("HETATM") && l.slice(17, 20) === "  A");
  const m2lLines = malformedStdPdb.split("\n").filter((l) => l.startsWith("HETATM") && l.slice(17, 20) === "M2L");
  assert.equal(supLines.length, 0, "standard:true span in ligandSpans must reserve token 0");
  assert.equal(rightJustLines.length, 4, "valid right-justified 3-char code '  A' must emit HETATM");
  assert.equal(m2lLines.length, 4);
  assert.deepEqual(parseDirectedConect(malformedStdPdb), { 5: [6], 6: [5] });
});

test("multi-token ligand and modified-residue CONECT reject out-of-range, non-integer, null, self, and duplicate bonds", () => {
  const batch = makeMultiTokenLigandBatch({
    predMask: [1, 0, 1, 0, 1, 0, 1, 0], // serials: LGA=1, LGB=(2, 3), LGC=4
    ligandBonds: [
      null,
      { from: -1, to: 0 }, // would hit LGA (serial 1) without bond.from < 0 guard
      { from: 0, to: -1 }, // would hit LGA (serial 1) without bond.to < 0 guard
      { from: 2, to: 1 }, // would hit LGC (serial 4) without bond.from >= span.count guard
      { from: 1, to: 2 }, // would hit LGC (serial 4) without bond.to >= span.count guard
      { from: 0.5, to: 1 },
      { from: 0, to: 1.5 },
      { from: 0, to: 0 },
      { from: 0, to: 1 },
      { from: 1, to: 0 },
    ],
  });
  const coords = new Float32Array(batch.tokens * batch.dense * 3);
  assert.deepEqual(parseDirectedConect(toPdb(batch, coords)), { 2: [3], 3: [2] });

  // Multi-token modifiedSpans (oneToken !== true) with masked intermediate token skips masked bonds.
  const modMulti = {
    tokens: 3,
    dense: 2,
    sequence: "X",
    asymId: new Int32Array([1, 1, 1]),
    residueOfToken: new Int32Array([0, 0, 0]),
    predDenseAtomMask: new Uint8Array([1, 0, 0, 0, 1, 0]), // token 0 -> serial 1, token 1 masked, token 2 -> serial 2
    refAtomNameChars: makeAtomNameChars(["N", "", "CA", "", "C", ""]),
    refElement: new Uint8Array([7, 0, 6, 0, 6, 0]),
    features: {
      asymId: new Int32Array([1, 1, 1]),
      residueIndex: new Int32Array([1, 1, 1]),
      aatype: new Int32Array([20, 20, 20]),
      isProtein: new Uint8Array([1, 1, 1]),
      isDna: new Uint8Array([0, 0, 0]),
      isRna: new Uint8Array([0, 0, 0]),
      isLigand: new Uint8Array([0, 0, 0]),
    },
    modifiedSpans: [{
      from: 0,
      count: 3,
      code: "SEP",
      bonds: [{ from: 0, to: 1 }, { from: 1, to: 2 }, { from: 0, to: 2 }],
    }],
    ligandSpans: [],
  };
  const coordsMod = new Float32Array(modMulti.tokens * modMulti.dense * 3);
  assert.deepEqual(parseDirectedConect(toPdb(modMulti, coordsMod)), { 1: [2], 2: [1] });
});

test("isolated non-integer float endpoints (Number.EPSILON) and malformed span bounds/counts emit zero CONECT lines", () => {
  // For oneToken (span.from * dense + bond.from), Number.EPSILON rounds to an
  // integer slot key in float64 (4 + Number.EPSILON === 4), while 0.25/1.25
  // test non-integer fractional endpoints.
  const oneTokFrac = makeOneTokenBatch({
    adjacentHet: true,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [
      { from: 0.25, to: 1 },
      { from: 0, to: 1.25 },
      { from: Number.EPSILON, to: 1 },
      { from: 0, to: 1 + Number.EPSILON },
    ],
  });
  const coords1 = new Float32Array(oneTokFrac.tokens * oneTokFrac.dense * 3);
  assert.deepEqual(parseDirectedConect(toPdb(oneTokFrac, coords1)), {});

  // For multi-token (dense = 2), bond.from = 0.5 gives (span.from + 0.5) * 2 = integer slot!
  // Make slot 1 emitted on token 1 so removing Number.isInteger actually emits a bogus CONECT!
  const multiFrac = makeMultiTokenLigandBatch({
    predMask: [1, 1, 1, 1, 1, 1, 1, 1],
    ligandBonds: [
      { from: 0.5, to: 1 },
      { from: 0, to: 0.5 },
      { from: Number.EPSILON, to: 1 },
      { from: 0, to: 1 + Number.EPSILON },
    ],
  });
  const coords2 = new Float32Array(multiFrac.tokens * multiFrac.dense * 3);
  assert.deepEqual(parseDirectedConect(toPdb(multiFrac, coords2)), {});

  // Malformed multi-token spans must be rejected consistently across both
  // componentOf (HETATM residue names) and CONECT — tested on BOTH occupied
  // batches and completely unclaimed standard polymer batches so the overlap
  // guard cannot mask individual validation guards.
  const badMultiSpans = [
    null,
    { from: 1, count: undefined, code: "BAD", bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: Number.NaN, code: "BAD", bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: 0, code: "BAD", bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: 1.5, code: "BAD", bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: "2", code: "BAD", bonds: [{ from: 0, to: 1 }] },
    { from: 0.5, count: 2, code: "BAD", bonds: [{ from: 0, to: 1 }] },
    { from: "1", count: 2, code: "BAD", bonds: [{ from: 0, to: 1 }] },
    { from: -1, count: 3, code: "BAD", bonds: [{ from: 1, to: 2 }] }, // token 0 <-> token 1 if unguarded
    { from: 2, count: 3, code: "BAD", bonds: [{ from: 0, to: 1 }] }, // starts in-bounds on unclaimed tokens 2..3, overflows tokens=4
    { from: 1, count: 4, code: "BAD", bonds: [{ from: 0, to: 1 }] }, // span.from + span.count > tokens
    { from: 4, count: 1, code: "BAD", bonds: [{ from: 0, to: 1 }] }, // span.from >= tokens
    { from: 1, count: 2, code: 123, bonds: [{ from: 0, to: 1 }] }, // non-string code
    { from: 1, count: 2, code: null, bonds: [{ from: 0, to: 1 }] }, // null code
  ];
  for (const badSpan of badMultiSpans) {
    const malformed = makeMultiTokenLigandBatch({
      predMask: [1, 1, 1, 1, 1, 1, 1, 1],
      ligandBonds: [],
      extraLigandSpans: [badSpan],
    });
    const pdb = toPdb(malformed, coords2);
    assert.deepEqual(
      parseDirectedConect(pdb),
      {},
      `malformed span ${JSON.stringify(badSpan)} must not emit CONECT`,
    );
    assert.ok(!pdb.includes("BAD"), `malformed span ${JSON.stringify(badSpan)} must not overwrite componentOf`);
    assert.ok(pdb.includes("LGA") && pdb.includes("LGB") && pdb.includes("LGC"));

    // Unclaimed batch: no prior valid spans exist, so every guard in pdb.js is exercised directly.
    const unclaimed = makeMultiTokenLigandBatch({
      predMask: [1, 1, 1, 1, 1, 1, 1, 1],
      ligandBonds: [],
    });
    unclaimed.ligandSpans = [badSpan];
    unclaimed.modifiedSpans = [];
    const pdbUnclaimed = toPdb(unclaimed, coords2);
    assert.deepEqual(
      parseDirectedConect(pdbUnclaimed),
      {},
      `unclaimed malformed span ${JSON.stringify(badSpan)} must not emit CONECT`,
    );
    assert.ok(
      !pdbUnclaimed.includes("HETATM"),
      `unclaimed malformed span ${JSON.stringify(badSpan)} must not emit HETATM`,
    );
  }

  // Malformed oneToken spans (null, non-integer/out-of-range from, count !== 1,
  // non-string code) must be rejected consistently across componentOf and CONECT,
  // tested on BOTH occupied and unclaimed batches.
  const badOneTokSpans = [
    null,
    { from: 1, count: 0, code: "BAD", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: undefined, code: "BAD", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: 2, code: "BAD", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: 0.25, count: 1, code: "BAD", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: 0.5, count: 1, code: "BAD", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: "0", count: 1, code: "BAD", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: -1, count: 1, code: "BAD", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: 3, count: 1, code: "BAD", oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: 1, code: null, oneToken: true, bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: 1, code: 123, oneToken: true, bonds: [{ from: 0, to: 1 }] },
  ];
  for (const badOneTok of badOneTokSpans) {
    const batch = makeOneTokenBatch({
      adjacentHet: true,
      predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
      bonds: [],
    });
    batch.modifiedSpans.push(badOneTok);
    const pdb = toPdb(batch, coords1);
    assert.deepEqual(
      parseDirectedConect(pdb),
      {},
      `malformed oneToken span ${JSON.stringify(badOneTok)} must not emit CONECT`,
    );
    assert.ok(!pdb.includes("BAD"), `malformed oneToken span ${JSON.stringify(badOneTok)} must not overwrite componentOf`);
    assert.ok(pdb.includes("TPO") && pdb.includes("SEP") && pdb.includes("PTR"));

    const unclaimed = makeOneTokenBatch({
      adjacentHet: false,
      predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
      bonds: [],
    });
    unclaimed.modifiedSpans = [badOneTok];
    unclaimed.ligandSpans = [];
    const pdbUnclaimed = toPdb(unclaimed, coords1);
    assert.deepEqual(
      parseDirectedConect(pdbUnclaimed),
      {},
      `unclaimed malformed oneToken span ${JSON.stringify(badOneTok)} must not emit CONECT`,
    );
    assert.ok(
      !pdbUnclaimed.includes("HETATM"),
      `unclaimed malformed oneToken span ${JSON.stringify(badOneTok)} must not emit HETATM`,
    );
  }
});

test("overlapping spans (including partial offset>0 and standard:true reservations) are ignored and non-array collections do not throw", () => {
  const batch = makeOneTokenBatch({
    adjacentHet: true,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [{ from: 0, to: 1 }],
  });
  // Overlapping single-token span tries to hijack token 1 (SEP).
  batch.ligandSpans.push({
    from: 1,
    count: 1,
    code: "OVL",
    bonds: [{ from: 0, to: 1 }],
  });
  const coords = new Float32Array(batch.tokens * batch.dense * 3);
  const pdb = toPdb(batch, coords);
  assert.ok(!pdb.includes("OVL"));
  assert.ok(pdb.includes("TPO") && pdb.includes("SEP") && pdb.includes("PTR"));
  // Only SEP's own internal bond (serials 5 <-> 6) should be emitted.
  assert.deepEqual(parseDirectedConect(pdb), { 5: [6], 6: [5] });

  // Partial overlap where span.from (token 0) is unclaimed, tokens 0..1 share chain/residue,
  // and offset=1 (token 1) collides with SEP.
  const partialBatch = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [{ from: 0, to: 1 }],
  });
  partialBatch.features.residueIndex = new Int32Array([1, 1, 2]);
  partialBatch.ligandSpans.push({
    from: 0,
    count: 2,
    code: "OVL",
    bonds: [{ from: 0, to: 1 }],
  });
  const partialPdb = toPdb(partialBatch, coords);
  assert.ok(!partialPdb.includes("OVL"));
  assert.ok(partialPdb.split("\n").some((l) => l.startsWith("ATOM  ") && l.slice(17, 20) === "GLY"));
  assert.ok(partialPdb.split("\n").some((l) => l.startsWith("HETATM") && l.slice(17, 20) === "SEP"));
  assert.deepEqual(parseDirectedConect(partialPdb), { 5: [6], 6: [5] });

  // A standard: true modified span reserves its token(s) so an overlapping ligandSpan cannot hijack them,
  // including multi-token standard spans at from === 0 and boundary spans ending at from + count === tokens.
  const stdOverlap = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [{ from: 0, to: 1 }],
    standard: true,
  });
  stdOverlap.features.residueIndex = new Int32Array([1, 1, 2]);
  stdOverlap.residueOfToken = new Int32Array([0, 0, 1]);
  stdOverlap.modifiedSpans = [
    { from: 0, count: 2, code: "SER", standard: true },
    { from: 2, count: 1, code: "GLY", standard: true },
  ];
  stdOverlap.ligandSpans = [
    { from: 0, count: 1, code: "OV0", bonds: [] },
    { from: 1, count: 1, code: "OV1", bonds: [] },
    { from: 2, count: 1, code: "OV2", bonds: [] },
  ];
  const stdOverlapPdb = toPdb(stdOverlap, coords);
  assert.ok(!stdOverlapPdb.includes("OV0"));
  assert.ok(!stdOverlapPdb.includes("OV1"));
  assert.ok(!stdOverlapPdb.includes("OV2"));
  assert.ok(!stdOverlapPdb.includes("HETATM"));
  assert.deepEqual(parseDirectedConect(stdOverlapPdb), {});

  // Malformed standard: true spans must NOT claim tokens or block valid ligands.
  const malformedStd = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [],
    standard: true,
  });
  malformedStd.modifiedSpans = [
    { from: null, count: 1, code: "BAD", standard: true },
    { from: -1, count: 2, code: "BAD", standard: true },
    { from: 0, count: 1.5, code: "BAD", standard: true },
    { from: 1, count: 5, code: "BAD", standard: true },
    { from: 0, count: 2, oneToken: true, code: "BAD", standard: true },
  ];
  malformedStd.ligandSpans = [
    { from: 0, count: 1, code: "LG0", bonds: [] },
    { from: 1, count: 1, code: "LG1", bonds: [] },
    { from: 2, count: 1, code: "LG2", bonds: [] },
  ];
  const malformedStdPdb = toPdb(malformedStd, coords);
  assert.ok(malformedStdPdb.includes("LG0"));
  assert.ok(malformedStdPdb.includes("LG1"));
  assert.ok(malformedStdPdb.includes("LG2"));

  // Multi-token HETATM span within one component reserves every offset > 0 so a later overlapping
  // span cannot hijack token 1, and asymmetric reversed bond { from: span.count - 1, to: 0 } emits sorted CONECT lines.
  const multiOverlap = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1],
    bonds: [],
  });
  multiOverlap.asymId = new Int32Array([1, 1, 2]);
  multiOverlap.features.asymId = new Int32Array([1, 1, 2]);
  multiOverlap.features.residueIndex = new Int32Array([1, 1, 1]);
  multiOverlap.residueOfToken = new Int32Array([-1, -1, 0]);
  multiOverlap.modifiedSpans = [];
  multiOverlap.ligandSpans = [
    { from: 0, count: 2, code: "LGB", bonds: [{ from: 1, to: 0 }] },
    { from: 1, count: 1, code: "OVL", bonds: [] },
  ];
  const multiOverlapPdb = toPdb(multiOverlap, coords);
  assert.ok(multiOverlapPdb.includes("LGB"));
  assert.ok(!multiOverlapPdb.includes("OVL"));
  assert.deepEqual(
    multiOverlapPdb.split("\n").filter((l) => l.startsWith("CONECT")),
    ["CONECT    1    2", "CONECT    2    1"],
  );

  // Multi-token spans crossing residueIndex, chain (asymId), or residueOfToken boundaries are rejected
  // (neither relabeled HETATM, emitting cross-boundary CONECT, nor reserving tokens when standard: true).
  const crossRes = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [],
  });
  crossRes.modifiedSpans = [
    { from: 0, count: 2, code: "BAD", standard: true, bonds: [] },
  ];
  crossRes.ligandSpans = [
    { from: 0, count: 2, code: "XRS", bonds: [{ from: 0, to: 1 }] },
    { from: 1, count: 1, code: "OK1", bonds: [] },
  ];
  const crossResPdb = toPdb(crossRes, coords);
  assert.ok(!crossResPdb.includes("XRS"));
  assert.ok(crossResPdb.includes("OK1"));
  assert.deepEqual(parseDirectedConect(crossResPdb), {});

  const crossChain = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1],
    bonds: [],
  });
  crossChain.asymId = new Int32Array([1, 2, 2]);
  crossChain.features.asymId = new Int32Array([1, 2, 2]);
  crossChain.features.residueIndex = new Int32Array([1, 1, 2]);
  crossChain.residueOfToken = new Int32Array([-1, -1, 0]);
  crossChain.modifiedSpans = [];
  crossChain.ligandSpans = [
    { from: 0, count: 2, code: "XCH", bonds: [{ from: 0, to: 1 }] },
  ];
  const crossChainPdb = toPdb(crossChain, coords);
  assert.ok(!crossChainPdb.includes("XCH"));
  assert.deepEqual(parseDirectedConect(crossChainPdb), {});

  const crossResOfTok = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1],
    bonds: [],
  });
  crossResOfTok.asymId = new Int32Array([1, 1, 2]);
  crossResOfTok.features.asymId = new Int32Array([1, 1, 2]);
  crossResOfTok.features.residueIndex = new Int32Array([1, 1, 1]);
  crossResOfTok.residueOfToken = new Int32Array([0, -1, 1]);
  crossResOfTok.modifiedSpans = [];
  crossResOfTok.ligandSpans = [
    { from: 0, count: 2, code: "XRT", bonds: [{ from: 0, to: 1 }] },
  ];
  const crossResOfTokPdb = toPdb(crossResOfTok, coords);
  assert.ok(!crossResOfTokPdb.includes("XRT"));
  assert.deepEqual(parseDirectedConect(crossResOfTokPdb), {});

  // Asymmetric oneToken bond with bond.from === dense - 1 and bond.to === 0 (no reverse duplicate)
  // verifies upper-bound on bond.from, lower-bound on bond.to, and source-serial sorting.
  const asymOneToken = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [
      { from: 3, to: 0 },
      { from: 2, to: 1 },
    ],
  });
  const asymPdb = toPdb(asymOneToken, coords);
  assert.deepEqual(
    asymPdb.split("\n").filter((l) => l.startsWith("CONECT")),
    [
      "CONECT    5    8",
      "CONECT    6    7",
      "CONECT    7    6",
      "CONECT    8    5",
    ],
  );

  // Non-iterable non-array modifiedSpans / ligandSpans / bonds must not throw.
  const oddCollections = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [],
  });
  oddCollections.modifiedSpans[0].bonds = 42;
  oddCollections.ligandSpans = { bad: true };
  const coordsOdd = new Float32Array(oddCollections.tokens * oddCollections.dense * 3);
  const pdbOdd = toPdb(oddCollections, coordsOdd);
  assert.ok(pdbOdd.includes("SEP"));
  assert.deepEqual(parseDirectedConect(pdbOdd), {});

  const oddMod = makeOneTokenBatch({
    adjacentHet: false,
    predMask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    bonds: [],
  });
  oddMod.modifiedSpans = { bad: true };
  const pdbOddMod = toPdb(oddMod, coordsOdd);
  assert.deepEqual(parseDirectedConect(pdbOddMod), {});
});

test("oneToken CONECT chunks >4 unique neighbors across continuation lines [4, 2], preserves PDB_TEMPLATES cache, and wraps serials past 99,999", () => {
  const dense = 7;
  const names = ["C0", "C1", "C2", "C3", "C4", "C5", "C6"];
  const batch = {
    tokens: 1,
    dense,
    sequence: "X",
    asymId: new Int32Array([1]),
    predDenseAtomMask: new Uint8Array([1, 1, 1, 1, 1, 1, 1]),
    refAtomNameChars: makeAtomNameChars(names),
    refElement: new Uint8Array([6, 6, 6, 6, 6, 6, 6]),
    features: {
      asymId: new Int32Array([1]),
      residueIndex: new Int32Array([1]),
      aatype: new Int32Array([20]),
      isProtein: new Uint8Array([1]),
      isDna: new Uint8Array([0]),
      isRna: new Uint8Array([0]),
      isLigand: new Uint8Array([0]),
    },
    modifiedSpans: [{
      from: 0,
      count: 1,
      code: "HEX",
      residue: 0,
      oneToken: true,
      bonds: [
        { from: 0, to: 6 },
        { from: 0, to: 2 },
        { from: 0, to: 5 },
        { from: 0, to: 1 },
        { from: 0, to: 4 },
        { from: 0, to: 3 },
        { from: 1, to: 0 }, // duplicate reverse
        { from: 0, to: 2 }, // duplicate forward
      ],
    }],
    ligandSpans: [],
  };
  const coords = new Float32Array(dense * 3);
  const pdb = toPdb(batch, coords);
  const rawConect = pdb.split("\n").filter((l) => l.startsWith("CONECT"));
  assert.deepEqual(rawConect, [
    "CONECT    1    2    3    4    5",
    "CONECT    1    6    7",
    "CONECT    2    1",
    "CONECT    3    1",
    "CONECT    4    1",
    "CONECT    5    1",
    "CONECT    6    1",
    "CONECT    7    1",
  ]);
  assert.deepEqual(conectLineCountsFor(pdb, 1), [4, 2]);
  assert.deepEqual(parseDirectedConect(pdb), {
    1: [2, 3, 4, 5, 6, 7],
    2: [1],
    3: [1],
    4: [1],
    5: [1],
    6: [1],
    7: [1],
  });

  // Repeated toPdb call on the same batch reuses PDB_TEMPLATES cache (observable even if
  // modifiedSpans is cleared afterwards), while distinct chainIds options get separate cache entries.
  const savedModifiedSpans = batch.modifiedSpans;
  batch.modifiedSpans = [];
  const coords2 = new Float32Array(dense * 3).fill(1.5);
  const pdbCached = toPdb(batch, coords2);
  assert.deepEqual(
    pdbCached.split("\n").filter((l) => l.startsWith("CONECT")),
    rawConect,
  );
  batch.modifiedSpans = savedModifiedSpans;
  const pdbCustomChain = toPdb(batch, coords2, undefined, { chainIds: ["Z"] });
  assert.ok(pdbCustomChain.split("\n").some((l) => l.startsWith("HETATM") && l[21] === "Z"));
  assert.deepEqual(
    pdbCustomChain.split("\n").filter((l) => l.startsWith("CONECT")),
    rawConect,
  );

  // Serial wrap past 99,999 keeps CONECT columns fixed-width (serial % 100000).
  const nTokensWrap = 99999; // tokens 0..99997 (1 atom each -> serials 1..99998), token 99998 (2 atoms -> serials 99999, 100000 -> 0)
  const wrapDense = 2;
  const wrapMask = new Uint8Array(nTokensWrap * wrapDense);
  for (let t = 0; t < nTokensWrap - 1; t += 1) wrapMask[t * wrapDense] = 1;
  wrapMask[(nTokensWrap - 1) * wrapDense] = 1;
  wrapMask[(nTokensWrap - 1) * wrapDense + 1] = 1;
  const wrapNames = new Uint8Array(nTokensWrap * wrapDense * 4);
  for (let i = 0; i < nTokensWrap * wrapDense; i += 1) {
    wrapNames[i * 4] = 67 - 32; // 'C' (refAtomNameChars stores ASCII - 32)
    wrapNames[i * 4 + 1] = 65 - 32; // 'A'
  }
  const wrapElem = new Uint8Array(nTokensWrap * wrapDense).fill(6);
  const wrapAsym = new Int32Array(nTokensWrap).fill(1);
  const wrapRes = new Int32Array(nTokensWrap);
  for (let t = 0; t < nTokensWrap; t += 1) wrapRes[t] = (t % 9999) + 1;
  const wrapBatch = {
    tokens: nTokensWrap,
    dense: wrapDense,
    sequence: "A".repeat(nTokensWrap),
    asymId: wrapAsym,
    predDenseAtomMask: wrapMask,
    refAtomNameChars: wrapNames,
    refElement: wrapElem,
    features: {
      asymId: wrapAsym,
      residueIndex: wrapRes,
      aatype: new Int32Array(nTokensWrap),
      isProtein: new Uint8Array(nTokensWrap).fill(1),
      isDna: new Uint8Array(nTokensWrap),
      isRna: new Uint8Array(nTokensWrap),
      isLigand: new Uint8Array(nTokensWrap),
    },
    modifiedSpans: [{
      from: nTokensWrap - 1,
      count: 1,
      code: "SEP",
      oneToken: true,
      bonds: [{ from: 0, to: 1 }],
    }],
    ligandSpans: [],
  };
  const wrapPdb = toPdb(wrapBatch, new Float32Array(nTokensWrap * wrapDense * 3));
  const wrapConect = wrapPdb.split("\n").filter((l) => l.startsWith("CONECT"));
  assert.deepEqual(wrapConect, [
    "CONECT99999    0",
    "CONECT    099999",
  ]);
});

test("end-to-end featuriseProtein modifiedAsOneToken: true emits exact CCD atom-name CONECT for SEP and truncated >24-atom ATP", () => {
  for (const [fixture, code, expectTruncated] of [["SEP.cif", "SEP", false], ["ATP.cif", "ATP", true]]) {
    const comp = parseCcdComponent(
      readFileSync(new URL(`../tools/fixtures/ccd/${fixture}`, import.meta.url), "utf8"),
    );
    const warn = console.warn;
    console.warn = () => {};
    let batch;
    try {
      batch = featuriseProtein("GSG", {
        modifications: [{ chain: 0, position: 2, ...comp }],
        modifiedAsOneToken: true,
      });
    } finally {
      console.warn = warn;
    }
    const pdb = toPdb(batch, batch.refPos);
    const serialToHetName = new Map();
    const atomSerials = new Set();
    for (const line of pdb.split("\n")) {
      if (line.startsWith("HETATM")) {
        assert.equal(line.slice(17, 20).trim(), code);
        serialToHetName.set(Number(line.slice(6, 11)), line.slice(12, 16).trim());
      } else if (line.startsWith("ATOM  ")) {
        atomSerials.add(Number(line.slice(6, 11)));
      }
    }
    if (expectTruncated) {
      assert.ok(comp.atoms.length > batch.dense, `${code} fixture must exceed dense=${batch.dense}`);
      assert.equal(serialToHetName.size, batch.dense, `${code} must truncate HETATM emission to dense=${batch.dense}`);
    } else {
      assert.ok(serialToHetName.size > 0 && serialToHetName.size <= batch.dense);
    }
    // Independently derive expected retained atom set and atom-name bond graph from the parsed CCD fixture (not span.bonds).
    const emittedNames = new Set(serialToHetName.values());
    const expectedRetainedNames = new Set(
      comp.atoms.filter((a) => !a.leaving).slice(0, batch.dense).map((a) => a.name.trim()),
    );
    assert.deepEqual(
      [...emittedNames].sort(),
      [...expectedRetainedNames].sort(),
      `${code} emitted HETATM atom set must match expected retained CCD heavy atoms`,
    );
    const expectedNameAdj = new Map();
    let droppedCcdBonds = 0;
    for (const bond of comp.bonds) {
      const aName = comp.atoms[bond.from].name.trim();
      const bName = comp.atoms[bond.to].name.trim();
      if (!emittedNames.has(aName) || !emittedNames.has(bName) || aName === bName) {
        droppedCcdBonds += 1;
        continue;
      }
      if (!expectedNameAdj.has(aName)) expectedNameAdj.set(aName, new Set());
      if (!expectedNameAdj.has(bName)) expectedNameAdj.set(bName, new Set());
      expectedNameAdj.get(aName).add(bName);
      expectedNameAdj.get(bName).add(aName);
    }
    if (expectTruncated) {
      assert.ok(droppedCcdBonds > 0, `${code} truncation past dense must drop at least one CCD bond`);
    }
    const adj = parseDirectedConect(pdb);
    const actualNameAdj = new Map();
    for (const [kStr, targets] of Object.entries(adj)) {
      const a = Number(kStr);
      assert.ok(serialToHetName.has(a) && !atomSerials.has(a), `${code} CONECT source ${a} must be HETATM`);
      const aName = serialToHetName.get(a);
      actualNameAdj.set(
        aName,
        targets.map((b) => {
          assert.ok(serialToHetName.has(b) && !atomSerials.has(b), `${code} CONECT target ${b} must be HETATM`);
          return serialToHetName.get(b);
        }).sort(),
      );
    }
    const expectedSorted = new Map(
      [...expectedNameAdj].map(([k, set]) => [k, [...set].sort()]),
    );
    assert.ok(actualNameAdj.size > 0, `${code} must emit intra-residue CONECT lines`);
    assert.deepEqual(
      Object.fromEntries([...actualNameAdj].sort()),
      Object.fromEntries([...expectedSorted].sort()),
      `${code} CONECT atom-name adjacency must match CCD fixture bonds on retained atoms`,
    );
  }
});

test("isValidSpan tolerates nullable/empty asymId and residueOfToken, handles sparse chainIds and null-asym links, enforces outputAsymId precedence, and matches real ligandChain CCD graphs", () => {
  // 1) residueOfToken: null and asymId: null with a valid multi-token ligand span and options.links must not throw TypeError.
  for (const asymId of [new Int32Array([1, 1]), null]) {
    const nullBatch = {
      tokens: 2,
      dense: 2,
      sequence: "",
      asymId,
      residueOfToken: null,
      predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
      refAtomNameChars: makeAtomNameChars(["C1", "", "O1", ""]),
      refElement: new Uint8Array([6, 0, 8, 0]),
      features: { residueIndex: new Int32Array([1, 1]) },
      modifiedSpans: [],
      ligandSpans: [{ from: 0, count: 2, code: "GOL", bonds: [{ from: 0, to: 1 }] }],
    };
    const pdb = toPdb(nullBatch, new Float32Array(2 * 2 * 3), undefined, {
      links: [{ from: { asym: 0, residue: 1, atom: "C1" }, to: { asym: 0, residue: 1, atom: "O1" } }],
    });
    assert.deepEqual(parseDirectedConect(pdb), { 1: [2], 2: [1] });
    assert.equal(pdb.split("\n").filter((l) => l.startsWith("LINK")).length, 1);
    for (const line of pdb.split("\n").filter((l) => l.startsWith("HETATM"))) {
      assert.equal(line[21], "A");
    }
    // Sparse chainIds (hole at index 0) must not emit literal "undefined" in column 22.
    const sparseChainIds = [];
    sparseChainIds[1] = "Z";
    const sparsePdb = toPdb(nullBatch, new Float32Array(2 * 2 * 3), undefined, { chainIds: sparseChainIds });
    assert.ok(!sparsePdb.includes("undefined"), "sparse chainIds must fall back to positional chain letters");
    for (const line of sparsePdb.split("\n").filter((l) => l.startsWith("HETATM"))) {
      assert.equal(line[21], "A");
    }
  }

  // 2) Empty asymId or empty residueOfToken rejects the span and never emits literal "undefined" in the PDB chain column.
  const emptyAsymBatch = {
    tokens: 2,
    dense: 2,
    sequence: "GG",
    asymId: new Int32Array(0),
    residueOfToken: new Int32Array([0, 0]),
    predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
    refAtomNameChars: makeAtomNameChars(["C1", "", "O1", ""]),
    refElement: new Uint8Array([6, 0, 8, 0]),
    features: { residueIndex: new Int32Array([1, 1]) },
    modifiedSpans: [],
    ligandSpans: [{ from: 0, count: 2, code: "GOL", bonds: [{ from: 0, to: 1 }] }],
  };
  const emptyAsymPdb = toPdb(emptyAsymBatch, new Float32Array(2 * 2 * 3), undefined, {
    links: [{ from: { asym: 0, residue: 1, atom: "C1" }, to: { asym: 0, residue: 1, atom: "O1" } }],
  });
  assert.ok(!emptyAsymPdb.includes("undefined"), "empty asymId must not emit literal undefined in PDB records");
  assert.deepEqual(parseDirectedConect(emptyAsymPdb), {});
  assert.equal(emptyAsymPdb.split("\n").filter((l) => l.startsWith("LINK")).length, 1);

  const emptyResOfTokBatch = {
    ...emptyAsymBatch,
    asymId: new Int32Array([1, 1]),
    residueOfToken: new Int32Array(0),
  };
  const emptyResOfTokPdb = toPdb(emptyResOfTokBatch, new Float32Array(2 * 2 * 3));
  assert.equal(emptyResOfTokPdb.split("\n").filter((l) => l.startsWith("HETATM")).length, 0);
  assert.deepEqual(parseDirectedConect(emptyResOfTokPdb), {});

  // 3) outputAsymId takes precedence over asymId in both directions (reject cross-output-chain, accept merged-output-chain).
  const rejectMergedBatch = {
    tokens: 2,
    dense: 2,
    sequence: "GG",
    asymId: new Int32Array([1, 1]),
    outputAsymId: new Int32Array([1, 2]),
    residueOfToken: new Int32Array([0, 0]),
    predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
    refAtomNameChars: new Int32Array(2 * 2 * 4),
    refElement: new Uint8Array([6, 0, 8, 0]),
    features: { residueIndex: new Int32Array([1, 1]) },
    modifiedSpans: [],
    ligandSpans: [{ from: 0, count: 2, code: "GOL", bonds: [{ from: 0, to: 1 }] }],
  };
  const rejectMergedPdb = toPdb(rejectMergedBatch, new Float32Array(2 * 2 * 3));
  assert.deepEqual(parseDirectedConect(rejectMergedPdb), {});
  assert.equal(rejectMergedPdb.split("\n").filter((l) => l.startsWith("HETATM")).length, 0);

  const acceptMergedBatch = {
    ...rejectMergedBatch,
    asymId: new Int32Array([1, 2]),
    outputAsymId: new Int32Array([1, 1]),
  };
  const acceptMergedPdb = toPdb(acceptMergedBatch, new Float32Array(2 * 2 * 3));
  assert.deepEqual(parseDirectedConect(acceptMergedPdb), { 1: [2], 2: [1] });
  assert.equal(acceptMergedPdb.split("\n").filter((l) => l.startsWith("HETATM")).length, 2);

  // 4) Real end-to-end featuriseProtein with multi-component ligandChain (NAG + BMA) matches exact per-component CCD bond graphs.
  const nag = parseCcdComponent(readFileSync(new URL("../tools/fixtures/ccd/NAG.cif", import.meta.url), "utf8"));
  const bma = parseCcdComponent(readFileSync(new URL("../tools/fixtures/ccd/BMA.cif", import.meta.url), "utf8"));
  const glycanBatch = featuriseProtein("GG", { ligands: [ligandChain([nag, bma])] });
  const glycanPdb = toPdb(glycanBatch, glycanBatch.refPos);
  const hetByRes = new Map();
  const serialToInfo = new Map();
  for (const line of glycanPdb.split("\n")) {
    if (!line.startsWith("HETATM")) continue;
    const serial = Number(line.slice(6, 11));
    const resName = line.slice(17, 20).trim();
    const atomName = line.slice(12, 16).trim();
    const key = `${line[21]}:${resName}:${line.slice(22, 26).trim()}`;
    if (!hetByRes.has(key)) hetByRes.set(key, new Map());
    hetByRes.get(key).set(serial, atomName);
    serialToInfo.set(serial, { key, resName, atomName });
  }
  const resKeys = [...hetByRes.keys()];
  assert.equal(resKeys.length, 2, "ligandChain([NAG, BMA]) must emit two distinct HETATM residue spans");
  const glycanAdj = parseDirectedConect(glycanPdb);
  const actualByRes = new Map(resKeys.map((rk) => [rk, new Map()]));
  for (const [kStr, targets] of Object.entries(glycanAdj)) {
    const a = Number(kStr);
    const infoA = serialToInfo.get(a);
    assert.ok(infoA !== undefined, `CONECT source ${a} must belong to a HETATM component`);
    const names = [];
    for (const b of targets) {
      const infoB = serialToInfo.get(b);
      assert.ok(infoB !== undefined && infoB.key === infoA.key, `CONECT ${a}-${b} must stay within component ${infoA.key}`);
      names.push(infoB.atomName);
    }
    actualByRes.get(infoA.key).set(infoA.atomName, names.sort());
  }
  for (const [comp, code] of [[nag, "NAG"], [bma, "BMA"]]) {
    const rk = resKeys.find((k) => k.split(":")[1] === code);
    assert.ok(rk !== undefined, `expected ${code} HETATM component in ligandChain([NAG, BMA])`);
    const emittedNames = new Set(hetByRes.get(rk).values());
    const expectedRetainedNames = new Set(comp.atoms.filter((a) => !a.leaving).map((a) => a.name.trim()));
    assert.deepEqual(
      [...emittedNames].sort(),
      [...expectedRetainedNames].sort(),
      `${code} emitted HETATM atom set must match expected CCD heavy atoms`,
    );
    const expectedAdj = new Map();
    for (const bond of comp.bonds) {
      const aName = comp.atoms[bond.from].name.trim();
      const bName = comp.atoms[bond.to].name.trim();
      if (!emittedNames.has(aName) || !emittedNames.has(bName) || aName === bName) continue;
      if (!expectedAdj.has(aName)) expectedAdj.set(aName, new Set());
      if (!expectedAdj.has(bName)) expectedAdj.set(bName, new Set());
      expectedAdj.get(aName).add(bName);
      expectedAdj.get(bName).add(aName);
    }
    assert.deepEqual(
      Object.fromEntries([...actualByRes.get(rk)].sort()),
      Object.fromEntries([...expectedAdj].map(([k, set]) => [k, [...set].sort()]).sort()),
      `${code} CONECT atom-name adjacency must match CCD fixture bonds`,
    );
  }
});

test("toPdb/pdbSlots validate required residueIndex, reject non-printable/non-string chainIds, and normalize chain ids consistently across ATOM/TER/LINK", () => {
  // 1) Missing, null, empty, truncated, sparse, or non-integer residueIndex is rejected before emission and LINK lookup.
  const sparseRes = [];
  sparseRes[1] = 2;
  const badResidueCases = [
    { label: "missing features", features: undefined, error: TypeError },
    { label: "null features", features: null, error: TypeError },
    { label: "null residueIndex", features: { residueIndex: null }, error: TypeError },
    { label: "empty residueIndex", features: { residueIndex: new Int32Array(0) }, error: RangeError },
    { label: "truncated residueIndex", features: { residueIndex: new Int32Array([1]) }, error: RangeError },
    { label: "sparse residueIndex", features: { residueIndex: sparseRes }, error: RangeError },
    { label: "null entry in residueIndex", features: { residueIndex: [1, null] }, error: RangeError },
    { label: "NaN entry in residueIndex", features: { residueIndex: [1, Number.NaN] }, error: RangeError },
    { label: "float entry in residueIndex", features: { residueIndex: [1, 1.5] }, error: RangeError },
    { label: "string entry in residueIndex", features: { residueIndex: ["1", "2"] }, error: RangeError },
  ];
  for (const { label, features, error } of badResidueCases) {
    const badBatch = {
      tokens: 2,
      dense: 2,
      sequence: "GG",
      asymId: new Int32Array([1, 1]),
      predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
      refAtomNameChars: makeAtomNameChars(["CA", "", "CA", ""]),
      refElement: new Uint8Array([6, 0, 6, 0]),
      features,
      modifiedSpans: [],
      ligandSpans: [],
    };
    assert.throws(
      () => toPdb(badBatch, new Float32Array(2 * 2 * 3), undefined, {
        links: [{ from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 0, residue: 2, atom: "CA" } }],
      }),
      error,
      `toPdb must reject ${label}`,
    );
    assert.throws(() => pdbSlots(badBatch), error, `pdbSlots must reject ${label}`);
  }

  // 2) Non-string, empty, multi-char, whitespace, control-char, and non-ASCII chainIds fall back to positional chain letters.
  const chainBatch = {
    tokens: 2,
    dense: 2,
    sequence: "GG",
    asymId: new Int32Array([1, 2]),
    predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
    refAtomNameChars: makeAtomNameChars(["CA", "", "CA", ""]),
    refElement: new Uint8Array([6, 0, 6, 0]),
    features: { residueIndex: new Int32Array([1, 1]) },
    modifiedSpans: [],
    ligandSpans: [],
  };
  const coords = new Float32Array(2 * 2 * 3);
  const badChainIdsList = [
    [1, "Z"],
    [null, "Z"],
    ["", "Z"],
    ["AA", "Z"],
    [" ", "Z"],
    ["\n", "Z"],
    ["\r", "Z"],
    ["\x00", "Z"],
    ["\x1f", "Z"],
    ["\x7f", "Z"],
    ["é", "Z"],
  ];
  for (const chainIds of badChainIdsList) {
    const pdb = toPdb(chainBatch, coords, undefined, { chainIds });
    const atomLines = pdb.split("\n").filter((l) => l.startsWith("ATOM  "));
    assert.equal(atomLines.length, 2, `bad chainIds ${JSON.stringify(chainIds)} must not split PDB lines`);
    assert.deepEqual(
      atomLines.map((l) => l[21]),
      ["A", "B"],
      `bad chainIds ${JSON.stringify(chainIds)} must fall back to positional letters A, B`,
    );
  }

  // 3) Malformed outputAsymId: [0, 1] and truncated asymId: [1] normalize consistently across ATOM, TER, and LINK
  // (both tokens map to chain A / asym 0 with NO spurious TER between them), while invalid raw asym 0 rejects HETATM spans.
  for (const override of [
    { outputAsymId: new Int32Array([0, 1]), asymId: new Int32Array([1, 1]) },
    { asymId: new Int32Array([1]) },
    { asymId: [Number.NaN, Number.NaN] },
  ]) {
    const normBatch = {
      tokens: 2,
      dense: 2,
      sequence: "GG",
      ...override,
      residueOfToken: new Int32Array([0, 0]),
      predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
      refAtomNameChars: makeAtomNameChars(["C1", "", "O1", ""]),
      refElement: new Uint8Array([6, 0, 8, 0]),
      features: { residueIndex: new Int32Array([1, 1]) },
      modifiedSpans: [],
      ligandSpans: [{ from: 0, count: 2, code: "GOL", bonds: [{ from: 0, to: 1 }] }],
    };
    const pdb = toPdb(normBatch, coords, undefined, {
      links: [{ from: { asym: 0, residue: 1, atom: "C1" }, to: { asym: 0, residue: 1, atom: "O1" } }],
    });
    const lines = pdb.split("\n");
    const atomLines = lines.filter((l) => l.startsWith("ATOM  ") || l.startsWith("HETATM"));
    assert.equal(atomLines.length, 2);
    assert.deepEqual(atomLines.map((l) => l[21]), ["A", "A"]);
    assert.equal(lines.filter((l) => l === "TER").length, 0, "normalized same-chain tokens must not emit a spurious TER");
    assert.equal(lines.filter((l) => l.startsWith("LINK")).length, 1);
    assert.equal(lines.filter((l) => l.startsWith("HETATM")).length, 0, "malformed raw asymId span must be rejected");
    assert.deepEqual(parseDirectedConect(pdb), {});
  }

  // 4) Cache-hit consistency: mutating batch.features.residueIndex, batch.tokens, or batch.dense after
  //    warming PDB_TEMPLATES must still throw, mutating outputAsymId must not desynchronize cached LINK
  //    lookups, and non-array / nullish options.links entries are handled safely without throwing.
  const cachedBatch = {
    tokens: 2,
    dense: 2,
    sequence: "GG",
    asymId: new Int32Array([1, 2]),
    outputAsymId: new Int32Array([1, 2]),
    residueOfToken: new Int32Array([0, 0]),
    predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
    refAtomNameChars: makeAtomNameChars(["CA", "", "CA", ""]),
    refElement: new Uint8Array([6, 0, 6, 0]),
    features: { residueIndex: new Int32Array([1, 1]) },
    modifiedSpans: [],
    ligandSpans: [],
  };
  const linkOpt = {
    links: [null, undefined, { from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 1, residue: 1, atom: "CA" } }],
  };
  const pdbWarm = toPdb(cachedBatch, coords, undefined, linkOpt);
  assert.equal(pdbWarm.split("\n").filter((l) => l.startsWith("LINK")).length, 1);
  // Non-array options.links (e.g. number or object) must not throw.
  assert.equal(toPdb(cachedBatch, coords, undefined, { links: "bad" }).split("\n").filter((l) => l.startsWith("LINK")).length, 0);
  // Mutating outputAsymId on a cached batch keeps LINK aligned with the cached template's chain columns.
  cachedBatch.outputAsymId = new Int32Array([2, 1]);
  const pdbMutAsym = toPdb(cachedBatch, coords, undefined, linkOpt);
  const mutLink = pdbMutAsym.split("\n").find((l) => l.startsWith("LINK"));
  assert.ok(mutLink, "cached template LINK must still resolve using cached record.asym");
  assert.equal(mutLink[21], "A");
  assert.equal(mutLink[51], "B");
  // Mutating residueIndex, tokens, or dense on a cached batch must still trigger boundary validation,
  // and mutating dimensions (e.g. dense 2 -> 0) or residueIndex values must invalidate the cached template.
  cachedBatch.features.residueIndex = [1, 1.5];
  assert.throws(() => toPdb(cachedBatch, coords), RangeError);
  cachedBatch.features.residueIndex = [1, 100000];
  assert.throws(() => toPdb(cachedBatch, coords), RangeError);
  cachedBatch.features.residueIndex = [1, 123456789];
  assert.throws(() => toPdb(cachedBatch, coords), RangeError);
  cachedBatch.features.residueIndex = [1, -10000];
  assert.throws(() => toPdb(cachedBatch, coords), RangeError);
  cachedBatch.features.residueIndex = [1, 1e21];
  assert.throws(() => toPdb(cachedBatch, coords), RangeError);
  cachedBatch.features = {};
  assert.throws(() => toPdb(cachedBatch, coords), TypeError);
  // 5-column boundaries (-9999 and 99999) fit in cols 23-27 and round-trip through pdbSlots & LINK.
  cachedBatch.outputAsymId = new Int32Array([1, 2]);
  cachedBatch.features = { residueIndex: new Int32Array([-9999, 99999]) };
  const pdbBoundary = toPdb(cachedBatch, coords, undefined, {
    links: [{ from: { asym: 0, residue: -9999, atom: "CA" }, to: { asym: 1, residue: 99999, atom: "CA" } }],
  });
  const boundaryAtoms = pdbBoundary.split("\n").filter((l) => l.startsWith("ATOM  "));
  assert.equal(boundaryAtoms.length, 2);
  assert.equal(boundaryAtoms[0].slice(22, 30), "-9999   ");
  assert.equal(boundaryAtoms[1].slice(22, 30), "99999   ");
  assert.deepEqual(pdbSlots(cachedBatch).map((s) => s.resSeq), [-9999, 99999]);
  assert.equal(pdbBoundary.split("\n").filter((l) => l.startsWith("LINK")).length, 1);
  // Mutating batch.dense to 0 after warming PDB_TEMPLATES invalidates the cached template so empty coords do not crash.
  cachedBatch.dense = 0;
  const pdbZeroDense = toPdb(cachedBatch, new Float32Array(0));
  assert.equal(pdbZeroDense.split("\n").filter((l) => l.startsWith("ATOM  ") || l.startsWith("HETATM")).length, 0);
  cachedBatch.dense = -1;
  assert.throws(() => toPdb(cachedBatch, coords), RangeError);
  cachedBatch.dense = 2;
  cachedBatch.tokens = -1;
  assert.throws(() => toPdb(cachedBatch, coords), RangeError);
  cachedBatch.tokens = 1e21;
  assert.throws(() => toPdb(cachedBatch, coords), RangeError);

  // Single-pass chainIds validation prevents TOCTOU getter mutation injecting control characters.
  cachedBatch.tokens = 2;
  cachedBatch.features = { residueIndex: new Int32Array([1, 1]) };
  let reads = 0;
  const mutatingChainIds = ["A"];
  Object.defineProperty(mutatingChainIds, 1, {
    enumerable: true,
    get() {
      reads += 1;
      return reads === 1 ? "Z" : "\n";
    },
  });
  mutatingChainIds.length = 2;
  const pdbGetter = toPdb(cachedBatch, coords, undefined, { chainIds: mutatingChainIds });
  assert.equal(reads, 1, "chainIds elements must be read at most once");
  assert.deepEqual(
    pdbGetter.split("\n").filter((l) => l.startsWith("ATOM  ")).map((l) => l[21]),
    ["A", "Z"],
  );

  // 5) Unsafe integers (1e20, MAX_SAFE_INTEGER + 1) in asymId / outputAsymId / residueOfToken
  //    must reject malformed HETATM spans consistently with token normalization.
  for (const unsafeVal of [1e20, Number.MAX_SAFE_INTEGER + 1]) {
    const unsafeAsymBatch = {
      tokens: 2,
      dense: 2,
      sequence: "GG",
      asymId: [unsafeVal, unsafeVal],
      features: { residueIndex: new Int32Array([1, 1]) },
      predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
      refAtomNameChars: makeAtomNameChars(["C1", "", "C2", ""]),
      refElement: new Int32Array([6, 0, 6, 0]),
      ligandSpans: [{ from: 0, count: 2, code: "LIG", bonds: [{ from: 0, to: 1 }] }],
    };
    const unsafeAsymPdb = toPdb(unsafeAsymBatch, coords);
    assert.equal(unsafeAsymPdb.split("\n").filter((l) => l.startsWith("HETATM")).length, 0);
    assert.equal(unsafeAsymPdb.split("\n").filter((l) => l.startsWith("CONECT")).length, 0);
    assert.deepEqual(
      unsafeAsymPdb.split("\n").filter((l) => l.startsWith("ATOM  ")).map((l) => l[21]),
      ["A", "A"],
    );

    const unsafeResOfBatch = {
      tokens: 2,
      dense: 2,
      sequence: "GG",
      asymId: new Int32Array([1, 1]),
      residueOfToken: [unsafeVal, unsafeVal],
      features: { residueIndex: new Int32Array([1, 1]) },
      predDenseAtomMask: new Uint8Array([1, 0, 1, 0]),
      refAtomNameChars: makeAtomNameChars(["C1", "", "C2", ""]),
      refElement: new Int32Array([6, 0, 6, 0]),
      ligandSpans: [{ from: 0, count: 2, code: "LIG", bonds: [{ from: 0, to: 1 }] }],
    };
    const unsafeResOfPdb = toPdb(unsafeResOfBatch, coords);
    assert.equal(unsafeResOfPdb.split("\n").filter((l) => l.startsWith("HETATM")).length, 0);
    assert.equal(unsafeResOfPdb.split("\n").filter((l) => l.startsWith("CONECT")).length, 0);
  }

  // 6) Single-pass getter snapshots prevent TOCTOU across residueIndex (miss + lazy cache miss),
  //    chains/asymId, span fields (code/oneToken/from/count), and bond fields (from/to).
  let resIdxReads0 = 0;
  let resIdxReads1 = 0;
  const mutResIdx = [];
  Object.defineProperty(mutResIdx, 0, {
    enumerable: true,
    get() {
      resIdxReads0 += 1;
      return resIdxReads0 === 1 ? 1 : 123456789;
    },
  });
  Object.defineProperty(mutResIdx, 1, {
    enumerable: true,
    get() {
      resIdxReads1 += 1;
      return resIdxReads1 === 1 ? 1 : 987654321;
    },
  });
  mutResIdx.length = 2;

  let asymReads0 = 0;
  const mutAsym = [];
  Object.defineProperty(mutAsym, 0, {
    enumerable: true,
    get() {
      asymReads0 += 1;
      return asymReads0 === 1 ? 1 : 2;
    },
  });
  mutAsym[1] = 1;

  let codeReads = 0;
  let bondFromReads = 0;
  const mutBond = { to: 1 };
  Object.defineProperty(mutBond, "from", {
    enumerable: true,
    get() {
      bondFromReads += 1;
      return bondFromReads === 1 ? 0 : -1;
    },
  });
  const mutSpan = { from: 1, count: 1, oneToken: true, bonds: [mutBond] };
  Object.defineProperty(mutSpan, "code", {
    enumerable: true,
    get() {
      codeReads += 1;
      return codeReads === 1 ? "SEP" : "A\nB";
    },
  });

  const toctouBatch = {
    tokens: 2,
    dense: 2,
    sequence: "GG",
    asymId: mutAsym,
    features: { residueIndex: mutResIdx },
    predDenseAtomMask: new Uint8Array([1, 1, 1, 1]),
    refAtomNameChars: makeAtomNameChars(["CA", "CB", "CA", "CB"]),
    refElement: new Int32Array([6, 6, 6, 6]),
    modifiedSpans: [mutSpan],
  };
  const toctouCoords = new Float32Array(2 * 2 * 3);
  const toctouPdb = toPdb(toctouBatch, toctouCoords, undefined, {
    links: [{ from: { asym: 0, residue: 1, atom: "CA" }, to: { asym: 0, residue: 1, atom: "CB" } }],
  });
  assert.equal(resIdxReads0, 1, "residueIndex[0] must be read exactly once on cache miss");
  assert.equal(resIdxReads1, 1, "residueIndex[1] must be read exactly once on cache miss");
  assert.equal(asymReads0, 1, "asymId[0] must be read exactly once");
  assert.equal(codeReads, 1, "span.code must be read exactly once");
  assert.equal(bondFromReads, 1, "bond.from must be read exactly once");
  const toctouLines = toctouPdb.split("\n").filter((l) => l.startsWith("ATOM  ") || l.startsWith("HETATM"));
  assert.equal(toctouLines.length, 4, "TOCTOU span.code must not inject newlines");
  assert.ok(toctouLines.every((l) => l.slice(22, 30) === "   1    " && l[21] === "A"));
  assert.deepEqual(parseDirectedConect(toctouPdb), { 3: [4], 4: [3] });

  // Warm cache hit followed by lazy cache miss on token 1 must still snapshot token 1 once without re-reading token 0.
  let lazyReads0 = 0;
  let lazyReads1 = 0;
  const lazyResIdx = [];
  Object.defineProperty(lazyResIdx, 0, {
    enumerable: true,
    get() {
      lazyReads0 += 1;
      return lazyReads0 === 1 ? 1 : 999999;
    },
  });
  Object.defineProperty(lazyResIdx, 1, {
    enumerable: true,
    get() {
      lazyReads1 += 1;
      return lazyReads1 === 1 ? 2 : 999999;
    },
  });
  lazyResIdx.length = 2;
  toctouBatch.asymId = new Int32Array([1, 1]);
  toctouBatch.modifiedSpans = [];
  toctouBatch.features = { residueIndex: lazyResIdx };
  const lazyPdb = toPdb(toctouBatch, toctouCoords);
  assert.equal(lazyReads0, 1, "residueIndex[0] must be read once on lazy cache miss");
  assert.equal(lazyReads1, 1, "residueIndex[1] must be read once on lazy cache miss");
  assert.deepEqual(
    lazyPdb.split("\n").filter((l) => l.startsWith("ATOM  ")).map((l) => l.slice(22, 27).trim()),
    ["1", "1", "2", "2"],
  );

  // 7) TOCTOU on batch.modifiedSpans / batch.ligandSpans, options.links[*].{from,to}.atom,
  //    remaining span/bond fields, chainIds.length, and invalid residueOfToken objects.
  let modSpansReads = 0;
  let ligSpansReads = 0;
  let spanOneTokenReads = 0;
  let spanStandardReads = 0;
  let spanFromReads = 0;
  let spanCountReads = 0;
  let spanBondsReads = 0;
  let bondToReads = 0;
  const fullMutBond = { from: 0 };
  Object.defineProperty(fullMutBond, "to", {
    enumerable: true,
    get() {
      bondToReads += 1;
      return bondToReads === 1 ? 1 : 99;
    },
  });
  const fullMutSpan = { code: "SEP" };
  Object.defineProperty(fullMutSpan, "oneToken", {
    enumerable: true,
    get() {
      spanOneTokenReads += 1;
      return spanOneTokenReads === 1 ? true : false;
    },
  });
  Object.defineProperty(fullMutSpan, "standard", {
    enumerable: true,
    get() {
      spanStandardReads += 1;
      return spanStandardReads === 1 ? false : true;
    },
  });
  Object.defineProperty(fullMutSpan, "from", {
    enumerable: true,
    get() {
      spanFromReads += 1;
      return spanFromReads === 1 ? 1 : 0;
    },
  });
  Object.defineProperty(fullMutSpan, "count", {
    enumerable: true,
    get() {
      spanCountReads += 1;
      return spanCountReads === 1 ? 1 : 2;
    },
  });
  Object.defineProperty(fullMutSpan, "bonds", {
    enumerable: true,
    get() {
      spanBondsReads += 1;
      return spanBondsReads === 1 ? [fullMutBond] : null;
    },
  });

  const collectionToctouBatch = {
    tokens: 2,
    dense: 2,
    sequence: "GG",
    asymId: new Int32Array([1, 1]),
    features: { residueIndex: new Int32Array([1, 2]) },
    predDenseAtomMask: new Uint8Array([1, 1, 1, 1]),
    refAtomNameChars: makeAtomNameChars(["CA", "CB", "CA", "CB"]),
    refElement: new Int32Array([6, 6, 6, 6]),
  };
  Object.defineProperty(collectionToctouBatch, "modifiedSpans", {
    enumerable: true,
    get() {
      modSpansReads += 1;
      return modSpansReads === 1 ? [fullMutSpan] : { bad: true };
    },
  });
  Object.defineProperty(collectionToctouBatch, "ligandSpans", {
    enumerable: true,
    get() {
      ligSpansReads += 1;
      return ligSpansReads === 1 ? [] : null;
    },
  });

  let chainIdsLenReads = 0;
  const mutChainIds = new Proxy(["X", "Y"], {
    get(target, prop, receiver) {
      if (prop === "length") {
        chainIdsLenReads += 1;
        return chainIdsLenReads === 1 ? 2 : 0;
      }
      return Reflect.get(target, prop, receiver);
    },
  });
  const colPdb = toPdb(collectionToctouBatch, toctouCoords, undefined, { chainIds: mutChainIds });
  assert.equal(modSpansReads, 1, "batch.modifiedSpans must be read once");
  assert.equal(ligSpansReads, 1, "batch.ligandSpans must be read once");
  assert.equal(spanOneTokenReads, 1, "span.oneToken must be read once");
  assert.equal(spanStandardReads, 1, "span.standard must be read once");
  assert.equal(spanFromReads, 1, "span.from must be read once");
  assert.equal(spanCountReads, 1, "span.count must be read once");
  assert.equal(spanBondsReads, 1, "span.bonds must be read once");
  assert.equal(bondToReads, 1, "bond.to must be read once");
  assert.equal(chainIdsLenReads, 1, "chainIds.length must be read once");
  assert.ok(colPdb.split("\n").filter((l) => l.startsWith("HETATM")).every((l) => l[21] === "X"));
  assert.deepEqual(parseDirectedConect(colPdb), { 3: [4], 4: [3] });

  // link.from.atom / link.to.atom TOCTOU + blank-name record exclusion + Symbol safety.
  let linkFromAtomReads = 0;
  let linkToAtomReads = 0;
  const mutLinkFrom = { asym: 0, residue: 1 };
  Object.defineProperty(mutLinkFrom, "atom", {
    enumerable: true,
    get() {
      linkFromAtomReads += 1;
      return linkFromAtomReads === 1 ? "CA" : "";
    },
  });
  const mutLinkTo = { asym: 1, residue: 1 };
  Object.defineProperty(mutLinkTo, "atom", {
    enumerable: true,
    get() {
      linkToAtomReads += 1;
      return linkToAtomReads === 1 ? "CA" : "";
    },
  });
  const blankNameBatch = {
    tokens: 2,
    dense: 1,
    sequence: "GG",
    asymId: new Int32Array([1, 2]),
    features: { residueIndex: new Int32Array([1, 1]) },
    predDenseAtomMask: new Uint8Array([1, 1]),
    refAtomNameChars: new Int32Array(2 * 4),
    refElement: new Int32Array([6, 6]),
  };
  const blankLinkPdb = toPdb(blankNameBatch, new Float32Array(6), undefined, {
    links: [
      { from: mutLinkFrom, to: mutLinkTo },
      { from: { asym: 0, residue: 1, atom: Symbol("a") }, to: { asym: 1, residue: 1, atom: "CA" } },
      { from: { asym: Symbol("x"), residue: 1, atom: "CA" }, to: { asym: 1, residue: 1, atom: "CA" } },
    ],
  });
  assert.equal(linkFromAtomReads, 1, "link.from.atom must be read once");
  assert.equal(linkToAtomReads, 1, "link.to.atom must be read once");
  assert.equal(blankLinkPdb.split("\n").filter((l) => l.startsWith("LINK")).length, 0);

  // Invalid non-safe-integer residueOfToken entries (Object.create(null), mutating toString, string "0")
  // must not throw TypeError, invoke toString, split residue names across atoms, or coerce "0" to sequence[0].
  let toStringCalls = 0;
  const evilRes = {
    toString() {
      toStringCalls += 1;
      return toStringCalls === 1 ? "0" : "1";
    },
  };
  const badResOfTokenBatch = {
    tokens: 3,
    dense: 2,
    sequence: "AGV",
    asymId: new Int32Array([1, 1, 1]),
    residueOfToken: [Object.create(null), evilRes, "0"],
    features: { residueIndex: new Int32Array([1, 2, 3]) },
    predDenseAtomMask: new Uint8Array([1, 1, 1, 1, 1, 1]),
    refAtomNameChars: makeAtomNameChars(["N", "CA", "N", "CA", "N", "CA"]),
    refElement: new Int32Array([7, 6, 7, 6, 7, 6]),
  };
  const badResPdb = toPdb(badResOfTokenBatch, new Float32Array(3 * 2 * 3));
  assert.equal(toStringCalls, 0, "invalid residueOfToken object must never have toString() invoked");
  assert.deepEqual(
    badResPdb.split("\n").filter((l) => l.startsWith("ATOM  ")).map((l) => l.slice(17, 20)),
    ["UNK", "UNK", "UNK", "UNK", "UNK", "UNK"],
  );

  // 8) tokens * dense overflow, valid tokens cache invalidation, tokens === 0, dense === 0, Symbol RangeError.
  assert.throws(
    () => toPdb(
      { tokens: 2, dense: Number.MAX_SAFE_INTEGER, sequence: "GG", features: { residueIndex: [1, 2] } },
      new Float32Array(0),
    ),
    RangeError,
  );
  assert.throws(
    () => toPdb({ tokens: Symbol("t"), dense: 1, sequence: "", features: { residueIndex: [] } }, new Float32Array(0)),
    RangeError,
  );
  const shrinkBatch = {
    tokens: 2,
    dense: 1,
    sequence: "AG",
    asymId: new Int32Array([1, 1]),
    features: { residueIndex: new Int32Array([1, 2]) },
    predDenseAtomMask: new Uint8Array([1, 1]),
    refAtomNameChars: makeAtomNameChars(["CA", "CA"]),
    refElement: new Int32Array([6, 6]),
  };
  assert.equal(toPdb(shrinkBatch, new Float32Array(6)).split("\n").filter((l) => l.startsWith("ATOM  ")).length, 2);
  shrinkBatch.tokens = 1;
  assert.equal(toPdb(shrinkBatch, new Float32Array(3)).split("\n").filter((l) => l.startsWith("ATOM  ")).length, 1);

  const emptyTokBatch = {
    tokens: 0,
    dense: 2,
    sequence: "",
    features: { residueIndex: new Int32Array(0) },
    predDenseAtomMask: new Uint8Array(0),
    refAtomNameChars: new Int32Array(0),
    refElement: new Int32Array(0),
  };
  assert.equal(toPdb(emptyTokBatch, new Float32Array(0)), "END");
  assert.deepEqual(pdbSlots(emptyTokBatch), []);

  const zeroDenseBatch = {
    tokens: 2,
    dense: 0,
    sequence: "GG",
    asymId: new Int32Array([1, 1]),
    features: { residueIndex: new Int32Array([1, 1]) },
    predDenseAtomMask: new Uint8Array(0),
    refAtomNameChars: new Int32Array(0),
    refElement: new Int32Array(0),
    ligandSpans: [{ from: 0, count: 2, code: "LIG", bonds: [{ from: 0, to: 1 }] }],
  };
  assert.equal(toPdb(zeroDenseBatch, new Float32Array(0)), "END");
  assert.deepEqual(pdbSlots(zeroDenseBatch), []);
});
