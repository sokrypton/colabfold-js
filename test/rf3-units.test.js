// RoseTTAFold3's units numbered as stock rc-foundry 1.0.0 / atomworks 3.0.4 numbers them (encoding.py): asym_id is
// the rank of a unit's pn_unit_iid among every unit's, sym_id its rank within its entity, both by the iid AS TEXT -
// and a residue moves into a ligand's unit only for a polymer-ligand bond (flag_and_reassign_covalent_modifications).
// Every expected value below was read off stock's own pipeline on the same job; colabfold-cpp
// featurise/af3_bond_policy_test.py holds the native twin to the same numbers.
import { strict as assert } from "node:assert";
import { it } from "node:test";

import { dialectFor, featuriserDialect } from "../shared/af3/dialect.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";

const RF3 = featuriserDialect(dialectFor("rosettafold3"));
const LIGAND = { code: "LIG", atoms: [{ name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 }], bonds: [] };

// each chain's (asym, sym), read at its first token by its ORIGINAL chain
function units(batch, count) {
  return Array.from({ length: count }, (_, c) => {
    const t = Array.from(batch.outputAsymId).indexOf(c + 1);
    return [batch.asymId[t], batch.symId[t]];
  });
}

it("numbers a homodimer's copies by their ids as text, not by job order", () => {
  for (const [ids, want] of [[["B", "A"], [[2, 2], [1, 1]]], [["A", "B"], [[1, 1], [2, 2]]],
                             [["C", "A", "B"], [[3, 3], [1, 1], [2, 2]]], [["AA", "B", "A"], [[1, 1], [3, 3], [2, 2]]]]) {
    const batch = featuriseProtein(ids.map(() => "MKCLLAG").join(":"), { ...RF3, chainIds: ids });
    assert.deepEqual(units(batch, ids.length), want, ids.join(","));
  }
});

it("numbers a ligand's copies by their ids too, and a bonded residue joins the ligand's unit", () => {
  const free = featuriseProtein("MKCLLAG", { ...RF3, ligands: [LIGAND, LIGAND], chainIds: ["A", "M", "L"] });
  assert.deepEqual(units(free, 3), [[1, 1], [3, 2], [2, 1]]);
  for (const reverse of [false, true]) {
    const ends = [{ asym: 0, residue: 3, atom: "SG" }, { asym: 2, residue: 1, atom: "C1" }];
    const [from, to] = reverse ? [ends[1], ends[0]] : ends;
    const batch = featuriseProtein("MKCLLAG", { ...RF3, ligands: [LIGAND, LIGAND], chainIds: ["A", "M", "L"],
                                                bonds: [{ from, to }] });
    const cys = Array.from(batch.residueIndex).findIndex((r, t) => batch.residueOfToken[t] >= 0 && r === 3);
    const l = Array.from(batch.outputAsymId).indexOf(3);
    assert.equal(batch.asymId[cys], batch.asymId[l], "the cysteine moved into L's unit");
    assert.equal(batch.symId[cys], 2, "a second copy of the protein's entity, under L_1");
  }
});

it("names the chains of a --sequence input A, B, ... as atomworks does", () => {
  const batch = featuriseProtein("GSA:GSHM:GSA", RF3);
  assert.deepEqual(units(batch, 3), [[1, 1], [2, 1], [3, 2]]);
});
