// BioEmu2 is told a chain is a ring by its head-to-tail bond, not by a wrapped residue offset (bioemu2RingBonds): the
// cyclic job's features are the linear job's with that bond declared, its residue indices untouched, and the bond is
// one more declared bond for the physicality report and the structure's LINK records.
import { test } from "node:test";
import assert from "node:assert/strict";
import { bioemu2DeclaredBonds, bioemu2JobFromAf3Json, bioemu2RingBonds, featuriseBioemu2 } from "../shared/bioemu2/featurise.js";

const SFTI = "GRCTKSIPPICFPD";
const job = (entry, extra = {}) => bioemu2JobFromAf3Json({ name: "t", modelSeeds: [1], dialect: "alphafold3", version: 3,
  sequences: [entry], ...extra });

test("a cyclic chain is the linear chain with its ring bond declared", () => {
  const ring = job({ protein: { id: "A", sequence: SFTI, cyclic: true } });
  const bonded = job({ protein: { id: "A", sequence: SFTI } }, { bondedAtomPairs: [[["A", SFTI.length, "C"], ["A", 1, "N"]]] });
  const linear = job({ protein: { id: "A", sequence: SFTI } });
  assert.deepEqual(bioemu2RingBonds(ring), [[["A", SFTI.length, "C"], ["A", 1, "N"]]]);
  const f = featuriseBioemu2(ring);
  const g = featuriseBioemu2(bonded);
  assert.equal(f.features.cyclic_period, undefined);
  assert.deepEqual([...f.features.residue_index], [...featuriseBioemu2(linear).features.residue_index]);
  assert.deepEqual([...f.features.token_bonds], [...g.features.token_bonds]);
  assert.equal(f.features.token_bonds[SFTI.length - 1], 1);
  assert.equal(featuriseBioemu2(linear).features.token_bonds.reduce((a, b) => a + b, 0), 0);
  assert.deepEqual(f.topology.bondIndex, g.topology.bondIndex);
  assert.deepEqual(bioemu2DeclaredBonds(ring), bioemu2RingBonds(ring));
  assert.deepEqual(bioemu2DeclaredBonds(linear), []);
});

test("a nucleic ring is O3' to P; a one-residue ring is refused", () => {
  const rna = job({ rna: { id: "B", sequence: "GGAC" } }, { cyclicChains: ["B"] });
  assert.deepEqual(bioemu2RingBonds(rna), [[["B", 4, "O3'"], ["B", 1, "P"]]]);
  featuriseBioemu2(rna);
  assert.throws(() => featuriseBioemu2(job({ protein: { id: "A", sequence: "G", cyclic: true } })), /has one residue; a ring needs two/);
});
