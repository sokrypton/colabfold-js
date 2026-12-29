// steerTokens must resolve binder and contact chains using batch.outputAsymId ?? batch.asymId so RF3's
// alphabetical asymId re-ranking, ligand unit merging, and ligand-bonded polymer residue reassignment do not
// misaddress or lose steered chains and residues.
import { test } from "node:test";
import assert from "node:assert/strict";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { ROSETTAFOLD3, featuriserDialect } from "../shared/af3/dialect.js";
import { steerTokens } from "../fold/af3/model.js";

const MINI_LIGAND = {
  code: "LIG",
  atoms: [
    { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 },
    { name: "O1", element: 8, charge: 0, x: 1.4, y: 0, z: 0 },
  ],
  bonds: [{ from: 0, to: 1, order: 1 }],
};

test("steerTokens resolves original chain order under RF3 non-alphabetical chainIds", () => {
  const { batch } = af3BatchFromA3m("ACDEF:GHIK", null, {
    ...featuriserDialect(ROSETTAFOLD3),
    chainKinds: ["protein", "protein"],
    chainIds: ["B", "A"],
  });
  const steered = steerTokens(batch, {
    binder: 0,
    contacts: [{ asym: 1, residue: 2 }],
    weight: 2.0,
    cutoff: 8.0,
  });
  assert.deepEqual(steered.binder, [0, 1, 2, 3, 4]);
  assert.deepEqual(steered.pocket, [6]);
  assert.equal(steered.weight, 2.0);
  assert.equal(steered.cutoff, 8.0);
});

test("steerTokens keeps covalently bonded protein residue on chain 0 and ligand on chain 1 under RF3", () => {
  const { batch } = af3BatchFromA3m("ACDEC", null, {
    ...featuriserDialect(ROSETTAFOLD3),
    chainKinds: ["protein"],
    chainIds: ["A", "B"],
    ligands: [MINI_LIGAND],
    bonds: [{ from: { asym: 0, residue: 5, atom: "SG" }, to: { asym: 1, residue: 1, atom: "C1" }, order: 1 }],
  });
  const expectedPocket = [];
  const expectedBinder = [];
  for (let t = 0; t < batch.outputAsymId.length; t += 1) {
    if (batch.outputAsymId[t] === 1 && batch.residueIndex[t] === 5) expectedPocket.push(t);
    if (batch.outputAsymId[t] === 2) expectedBinder.push(t);
  }
  assert.ok(expectedPocket.length > 1, "bonded CYS residue should be atomized");
  assert.equal(expectedBinder.length, 2);

  const steered = steerTokens(batch, {
    binder: 1,
    contacts: [{ asym: 0, residue: 5 }],
    weight: 1.5,
  });
  assert.deepEqual(steered.binder, expectedBinder);
  assert.deepEqual(steered.pocket, expectedPocket);
});

test("steerTokens addresses each of two covalently bonded ligands independently under RF3", () => {
  const { batch } = af3BatchFromA3m("ACDEF", null, {
    ...featuriserDialect(ROSETTAFOLD3),
    chainKinds: ["protein"],
    chainIds: ["A", "B", "C"],
    ligands: [MINI_LIGAND, MINI_LIGAND],
    bonds: [{ from: { asym: 1, residue: 1, atom: "C1" }, to: { asym: 2, residue: 1, atom: "C1" }, order: 1 }],
  });
  // Both ligands share model asymId 2 after merging, while outputAsymId keeps them as chains 2 and 3.
  assert.deepEqual([...batch.asymId], [1, 1, 1, 1, 1, 2, 2, 2, 2]);
  assert.deepEqual([...batch.outputAsymId], [1, 1, 1, 1, 1, 2, 2, 3, 3]);

  const steered = steerTokens(batch, {
    binder: 2,
    contacts: [{ asym: 0, residue: 3 }],
    weight: 1.0,
  });
  assert.deepEqual(steered.binder, [7, 8]);
  assert.deepEqual(steered.pocket, [2]);
});

test("steerTokens falls back to batch.asymId when outputAsymId is absent", () => {
  const batch = {
    asymId: Int32Array.from([1, 1, 2, 2]),
    residueIndex: Int32Array.from([1, 2, 1, 2]),
  };
  const steered = steerTokens(batch, {
    binder: 1,
    contacts: [{ asym: 0, residue: 2 }],
    weight: 1.0,
  });
  assert.deepEqual(steered.binder, [2, 3]);
  assert.deepEqual(steered.pocket, [1]);
});
