import test from "node:test";
import assert from "node:assert/strict";

import { featuriseBioemu2, bioemu2JobFromAf3Json } from "../shared/bioemu2/featurise.js";
import { BioEmu2Graph } from "../shared/bioemu2/graph.js";
import { steeringTables } from "../shared/bioemu2/steering-tables.js";

const SYNTHETIC_STEREO = {
  bonds: {
    ALA: { C_CA: [1.525, 0.021], CA_N: [1.458, 0.019], C_O: [1.231, 0.020], CA_CB: [1.521, 0.033] },
    GLY: { C_CA: [1.516, 0.018], CA_N: [1.451, 0.016], C_O: [1.231, 0.020] },
    PRO: { C_CA: [1.525, 0.021], CA_N: [1.466, 0.015], C_O: [1.231, 0.020], CD_N: [1.473, 0.014] },
    A: { "C3'_O3'": [1.422, 0.018], "O5'_P": [1.593, 0.015], OP1_P: [1.485, 0.012], OP2_P: [1.485, 0.012] },
    DA: { "C3'_O3'": [1.422, 0.018], "O5'_P": [1.593, 0.015], OP1_P: [1.485, 0.012], OP2_P: [1.485, 0.012] },
  },
  angles: {
    ALA: { C_CA_N: [111.2, 2.8], CA_C_O: [120.8, 1.7] },
    GLY: { C_CA_N: [112.5, 2.9], CA_C_O: [120.8, 1.7] },
    PRO: { C_CA_N: [111.8, 2.5], CA_C_O: [120.8, 1.7], CA_N_CD: [112.0, 2.0] },
    A: { "C3'_O3'_P": [120.0, 2.5] },
    DA: { "C3'_O3'_P": [120.0, 2.5] },
  },
  link_bonds: {
    PEPTIDE: { C_N: [1.329, 0.014] },
    GLY: { C_N: [1.326, 0.012] },
    PRO_TRANS: { C_N: [1.341, 0.016] },
    PRO_CIS: { C_N: [1.338, 0.018] },
    NA: { "O3'_P": [1.607, 0.012] },
  },
  link_angles: {
    PEPTIDE: { CA_C_N: [116.2, 2.0], C_N_CA: [121.7, 1.8], N_C_O: [123.0, 1.6] },
    GLY: { CA_C_N: [116.4, 2.1], C_N_CA: [120.6, 1.7], N_C_O: [123.2, 1.5] },
    PRO_TRANS: { CA_C_N: [116.9, 1.5], C_N_CA: [119.3, 1.5], C_N_CD: [126.9, 1.5], N_C_O: [122.0, 1.4] },
    PRO_CIS: { CA_C_N: [117.5, 2.2], C_N_CA: [124.0, 2.0], C_N_CD: [121.0, 2.0], N_C_O: [121.5, 1.8] },
    NA: {
      "C3'_O3'_P": [120.2, 2.3],
      "O3'_P_O5'": [104.0, 1.9],
      "O3'_P_OP1": [108.3, 1.6],
      "O3'_P_OP2": [108.3, 1.6],
    },
  },
};

function atomIdx(atomKeys, chain, res, atom) {
  const idx = atomKeys.findIndex(([c, r, a]) => c === chain && r === res && a === atom);
  assert.ok(idx >= 0, `atom ${chain}:${res}:${atom} not found`);
  return idx;
}

function findBondRef(tables, a, b) {
  const u = Math.min(a, b);
  const v = Math.max(a, b);
  const [idx0, idx1] = tables.bond_index;
  let found = null;
  let hits = 0;
  for (let k = 0; k < idx0.length; k += 1) {
    if (idx0[k] === u && idx1[k] === v) {
      found = tables.bond_ref[k];
      hits += 1;
    }
  }
  assert.ok(hits <= 1, `duplicate bond_index entry for (${u}, ${v})`);
  return found;
}

function findAngleRef(tables, oi, c, ok) {
  const lo = Math.min(oi, ok);
  const hi = Math.max(oi, ok);
  const [idx0, idx1, idx2] = tables.angle_index;
  let found = null;
  let hits = 0;
  for (let k = 0; k < idx0.length; k += 1) {
    if (idx0[k] === lo && idx1[k] === hi && idx2[k] === c) {
      found = tables.angle_ref[k];
      hits += 1;
    }
  }
  assert.ok(hits <= 1, `duplicate angle_index entry for (${lo}, ${hi}, ${c})`);
  return found;
}

function assertCloseTriple(got, want, label) {
  assert.ok(got !== null, `${label}: missing entry`);
  for (let i = 0; i < 3; i += 1) {
    assert.ok(Math.abs(got[i] - want[i]) < 1e-4, `${label}[${i}]: got ${got[i]}, want ${want[i]}`);
  }
}

test("cyclic peptide ring-closure bond and angles use peptide link references (ALA, GLY, PRO, X)", () => {
  const cases = [
    ["ALA", "AAAA", [1.329, 1.329, 0.014], [116.2, 116.2, 2.0], [121.7, 121.7, 1.8], [123.0, 123.0, 1.6]],
    ["GLY", "GAAA", [1.326, 1.326, 0.012], [116.4, 116.4, 2.1], [120.6, 120.6, 1.7], [123.2, 123.2, 1.5]],
    ["PRO", "PAAA", [1.341, 1.341, 0.016], [116.9, 116.9, 1.5], [119.3, 119.3, 1.5], [122.0, 122.0, 1.4]],
    ["UNK_PROT", "XAAA", [1.326, 1.341, 0.018], [116.2, 117.5, 2.2], [119.3, 124.0, 2.0], [121.5, 123.2, 1.8]],
  ];
  for (const [label, seq, wantCn, wantCaCn, wantCnCa, wantOCn] of cases) {
    const job = bioemu2JobFromAf3Json({
      name: `cyclic_${label}`,
      modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: seq, cyclic: true } }],
    });
    const { features, atomKeys, topology } = featuriseBioemu2(job);
    const g = new BioEmu2Graph(topology);
    const firstN = atomIdx(atomKeys, "A", 1, "N");
    const firstCA = atomIdx(atomKeys, "A", 1, "CA");
    const lastCA = atomIdx(atomKeys, "A", seq.length, "CA");
    const lastC = atomIdx(atomKeys, "A", seq.length, "C");
    const lastO = atomIdx(atomKeys, "A", seq.length, "O");

    assert.equal(g.peptideFollowingResidue(lastC, firstN), label);
    const tables = steeringTables(
      topology,
      SYNTHETIC_STEREO,
      { asymId: features.asym_id, entityId: features.entity_id },
      { ligandTables: {} },
    );
    assertCloseTriple(findBondRef(tables, lastC, firstN), wantCn, `${label} C-N`);
    assertCloseTriple(findAngleRef(tables, lastCA, lastC, firstN), wantCaCn, `${label} CA-C-N`);
    if (label !== "UNK_PROT") {
      assertCloseTriple(findAngleRef(tables, lastC, firstN, firstCA), wantCnCa, `${label} C-N-CA`);
    }
    assertCloseTriple(findAngleRef(tables, lastO, lastC, firstN), wantOCn, `${label} O-C-N`);
    if (label === "PRO") {
      const firstCD = atomIdx(atomKeys, "A", 1, "CD");
      assertCloseTriple(findAngleRef(tables, lastC, firstN, firstCD), [126.9, 126.9, 1.5], "PRO C-N-CD");
    }
  }
});

test("cyclic RNA and DNA ring-closure bonds use NA link references", () => {
  for (const kind of ["rna", "dna"]) {
    const job = bioemu2JobFromAf3Json({
      name: `cyclic_${kind}`,
      modelSeeds: [1],
      sequences: [{ [kind]: { id: "R", sequence: "AAAA", cyclic: true } }],
    });
    const { features, atomKeys, topology } = featuriseBioemu2(job);
    const g = new BioEmu2Graph(topology);
    const firstP = atomIdx(atomKeys, "R", 1, "P");
    const firstO5 = atomIdx(atomKeys, "R", 1, "O5'");
    const firstOP1 = atomIdx(atomKeys, "R", 1, "OP1");
    const lastC3 = atomIdx(atomKeys, "R", 4, "C3'");
    const lastO3 = atomIdx(atomKeys, "R", 4, "O3'");

    assert.equal(g.isNaLinkBond(lastO3, firstP), true);
    assert.equal(g.isNaLinkBond(firstP, lastO3), true);
    const tables = steeringTables(
      topology,
      SYNTHETIC_STEREO,
      { asymId: features.asym_id, entityId: features.entity_id },
      { ligandTables: {} },
    );
    assertCloseTriple(findBondRef(tables, lastO3, firstP), [1.607, 1.607, 0.012], `${kind} O3'-P`);
    assertCloseTriple(findAngleRef(tables, lastC3, lastO3, firstP), [120.2, 120.2, 2.3], `${kind} C3'-O3'-P`);
    assertCloseTriple(findAngleRef(tables, lastO3, firstP, firstO5), [104.0, 104.0, 1.9], `${kind} O3'-P-O5'`);
    assertCloseTriple(findAngleRef(tables, lastO3, firstP, firstOP1), [108.3, 108.3, 1.6], `${kind} O3'-P-OP1`);
  }
});

test("negative controls: internal, reversed, inter-chain, and L==1 bonds stay fallback", () => {
  const internal = featuriseBioemu2(
    bioemu2JobFromAf3Json({
      name: "internal",
      modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: "AAAAAA" } }],
      bondedAtomPairs: [[["A", 2, "C"], ["A", 5, "N"]]],
    }),
  );
  const gInt = new BioEmu2Graph(internal.topology);
  assert.equal(
    gInt.peptideFollowingResidue(atomIdx(internal.atomKeys, "A", 2, "C"), atomIdx(internal.atomKeys, "A", 5, "N")),
    null,
  );

  const reversed = featuriseBioemu2(
    bioemu2JobFromAf3Json({
      name: "reversed",
      modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: "AAAAAA" } }],
      bondedAtomPairs: [[["A", 1, "C"], ["A", 6, "N"]]],
    }),
  );
  const gRev = new BioEmu2Graph(reversed.topology);
  const c1 = atomIdx(reversed.atomKeys, "A", 1, "C");
  const n6 = atomIdx(reversed.atomKeys, "A", 6, "N");
  assert.equal(gRev.peptideFollowingResidue(c1, n6), null);
  const revTables = steeringTables(
    reversed.topology,
    SYNTHETIC_STEREO,
    { asymId: reversed.features.asym_id, entityId: reversed.features.entity_id },
    { ligandTables: {} },
  );
  assertCloseTriple(findBondRef(revTables, c1, n6), [1.1, 2.2, 0.03], "reversed protein fallback");

  const rnaRev = featuriseBioemu2(
    bioemu2JobFromAf3Json({
      name: "rna_rev",
      modelSeeds: [1],
      sequences: [{ rna: { id: "R", sequence: "AAAAAA" } }],
      bondedAtomPairs: [[["R", 1, "O3'"], ["R", 6, "P"]]],
    }),
  );
  const gRnaRev = new BioEmu2Graph(rnaRev.topology);
  assert.equal(
    gRnaRev.isNaLinkBond(atomIdx(rnaRev.atomKeys, "R", 1, "O3'"), atomIdx(rnaRev.atomKeys, "R", 6, "P")),
    false,
  );

  const inter = featuriseBioemu2(
    bioemu2JobFromAf3Json({
      name: "inter",
      modelSeeds: [1],
      sequences: [
        { protein: { id: "A", sequence: "AAAA" } },
        { protein: { id: "B", sequence: "AAAA" } },
      ],
      bondedAtomPairs: [[["A", 4, "C"], ["B", 1, "N"]]],
    }),
  );
  const gInter = new BioEmu2Graph(inter.topology);
  assert.equal(
    gInter.peptideFollowingResidue(atomIdx(inter.atomKeys, "A", 4, "C"), atomIdx(inter.atomKeys, "B", 1, "N")),
    null,
  );

  const single = featuriseBioemu2(
    bioemu2JobFromAf3Json({
      name: "single",
      modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: "A" } }],
    }),
  );
  const gSingle = new BioEmu2Graph(single.topology);
  assert.equal(gSingle.peptideEdges.size, 0);

  // L == 2 and L == 3 cyclic rings vs linear unbonded pairs (protein and RNA).
  for (const seq of ["AA", "AAA"]) {
    const cycP = featuriseBioemu2(bioemu2JobFromAf3Json({
      name: `cyc_p_${seq.length}`,
      modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: seq, cyclic: true } }],
    }));
    const gCycP = new BioEmu2Graph(cycP.topology);
    assert.equal(
      gCycP.peptideFollowingResidue(atomIdx(cycP.atomKeys, "A", seq.length, "C"), atomIdx(cycP.atomKeys, "A", 1, "N")),
      "ALA",
    );

    const cycR = featuriseBioemu2(bioemu2JobFromAf3Json({
      name: `cyc_r_${seq.length}`,
      modelSeeds: [1],
      sequences: [{ rna: { id: "R", sequence: seq, cyclic: true } }],
    }));
    const gCycR = new BioEmu2Graph(cycR.topology);
    assert.equal(
      gCycR.isNaLinkBond(atomIdx(cycR.atomKeys, "R", seq.length, "O3'"), atomIdx(cycR.atomKeys, "R", 1, "P")),
      true,
    );

    // Linear RNA: unbonded reversed-adjacent (res 2 O3' -- res 1 P) must NOT pass isNaLinkBond.
    const linR = featuriseBioemu2(bioemu2JobFromAf3Json({
      name: `lin_r_${seq.length}`,
      modelSeeds: [1],
      sequences: [{ rna: { id: "R", sequence: seq } }],
    }));
    const gLinR = new BioEmu2Graph(linR.topology);
    assert.equal(
      gLinR.isNaLinkBond(atomIdx(linR.atomKeys, "R", 2, "O3'"), atomIdx(linR.atomKeys, "R", 1, "P")),
      false,
    );
  }

  // Wrong-direction adjacent declared bonds on L == 4 linear protein and RNA must stay rejected.
  const adjRevP = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "adj_rev_p",
    modelSeeds: [1],
    sequences: [{ protein: { id: "A", sequence: "AAAA" } }],
    bondedAtomPairs: [[["A", 2, "C"], ["A", 1, "N"]]],
  }));
  const gAdjRevP = new BioEmu2Graph(adjRevP.topology);
  assert.equal(
    gAdjRevP.peptideFollowingResidue(atomIdx(adjRevP.atomKeys, "A", 2, "C"), atomIdx(adjRevP.atomKeys, "A", 1, "N")),
    null,
  );

  const adjRevR = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "adj_rev_r",
    modelSeeds: [1],
    sequences: [{ rna: { id: "R", sequence: "AAAA" } }],
    bondedAtomPairs: [[["R", 2, "O3'"], ["R", 1, "P"]]],
  }));
  const gAdjRevR = new BioEmu2Graph(adjRevR.topology);
  assert.equal(
    gAdjRevR.isNaLinkBond(atomIdx(adjRevR.atomKeys, "R", 2, "O3'"), atomIdx(adjRevR.atomKeys, "R", 1, "P")),
    false,
  );

  // Multi-chain job: chain A linear, chain B cyclic (with GLY N-terminus).
  const mc = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "multichain",
    modelSeeds: [1],
    sequences: [
      { protein: { id: "A", sequence: "AAAA" } },
      { protein: { id: "B", sequence: "GAAA", cyclic: true } },
    ],
  }));
  const gMc = new BioEmu2Graph(mc.topology);
  assert.equal(
    gMc.peptideFollowingResidue(atomIdx(mc.atomKeys, "A", 4, "C"), atomIdx(mc.atomKeys, "A", 1, "N")),
    null,
  );
  assert.equal(
    gMc.peptideFollowingResidue(atomIdx(mc.atomKeys, "B", 4, "C"), atomIdx(mc.atomKeys, "B", 1, "N")),
    "GLY",
  );

  // Ordinary X at tail (C-terminal) residue of a cyclic peptide pools C-N and C-N-CA across peptide contexts.
  const tailX = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "tail_x",
    modelSeeds: [1],
    sequences: [{ protein: { id: "A", sequence: "AAAX", cyclic: true } }],
  }));
  const gTailX = new BioEmu2Graph(tailX.topology);
  const txC = atomIdx(tailX.atomKeys, "A", 4, "C");
  const txN = atomIdx(tailX.atomKeys, "A", 1, "N");
  const txCA = atomIdx(tailX.atomKeys, "A", 1, "CA");
  assert.equal(gTailX.peptideFollowingResidue(txC, txN), "ALA");
  const txTables = steeringTables(
    tailX.topology,
    SYNTHETIC_STEREO,
    { asymId: tailX.features.asym_id, entityId: tailX.features.entity_id },
    { ligandTables: {} },
  );
  assertCloseTriple(findBondRef(txTables, txC, txN), [1.326, 1.341, 0.018], "tail X C-N");
  assertCloseTriple(findAngleRef(txTables, txC, txN, txCA), [119.3, 124.0, 2.0], "tail X C-N-CA");

  // Duplicate ring bond (cyclic: true AND explicit bondedAtomPairs) must emit exactly one bond_index entry.
  const dup = featuriseBioemu2(bioemu2JobFromAf3Json({
    name: "dup_ring",
    modelSeeds: [1],
    sequences: [{ protein: { id: "A", sequence: "AAAA", cyclic: true } }],
    bondedAtomPairs: [[["A", 4, "C"], ["A", 1, "N"]]],
  }));
  const dupTables = steeringTables(
    dup.topology,
    SYNTHETIC_STEREO,
    { asymId: dup.features.asym_id, entityId: dup.features.entity_id },
    { ligandTables: {} },
  );
  assertCloseTriple(
    findBondRef(dupTables, atomIdx(dup.atomKeys, "A", 4, "C"), atomIdx(dup.atomKeys, "A", 1, "N")),
    [1.329, 1.329, 0.014],
    "duplicate ring bond deduplicated",
  );

  // Negative atomAsym sentinel (-1) is ignored by chainResSpan and cyclic recognition.
  const negTopo = { ...dup.topology, atomAsym: dup.topology.atomAsym.map(() => -1) };
  const gNeg = new BioEmu2Graph(negTopo);
  assert.equal(
    gNeg.peptideFollowingResidue(atomIdx(dup.atomKeys, "A", 4, "C"), atomIdx(dup.atomKeys, "A", 1, "N")),
    null,
  );
});
