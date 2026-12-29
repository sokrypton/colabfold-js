// Regression tests for MPNN mmCIF/PDB parser parity and neighborGraph grid bounds.
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  parseAtoms, parseCIFAtoms, parseCIFModres, parsePDBAtoms, structureFromText,
} from "../cpu/design/mpnn/pdb.js";
import { neighborGraph, dist } from "../cpu/design/mpnn/features.js";

describe("MPNN mmCIF/PDB parser parity", () => {
  it("parses wrapped CIF rows, inline comments, semicolon fields, auth->label fallback, uppercase DATA_, and dot occupancy", () => {
    const cif = [
      "DATA_FIRST",
      "loop_",
      "_ATOM_SITE.group_PDB",
      "_atom_site.id",
      "_atom_site.type_symbol",
      "_atom_site.label_atom_id",
      "_atom_site.label_alt_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.pdbx_PDB_model_num",
      "ATOM 1 C \"C1'\" . DA A 1 . ?",
      "  1.0(2) 2.0 3.0 . 1 # inline comment",
      "ATOM 2 C CA . ALA A 2 A 2 ? 5.0 6.0 0.0 1",
      "ATOM 3 C",
      ";C#1",
      "; . ALA A 3 A 3 4.0 5.0 6.0 0.0 1 # explicit zero occupancy",
      "ATOM 4 C CA . GLY A 4 A 4 7.0 8.0 9.0 1.0 2",
      "DATA_SECOND",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.type_symbol",
      "ATOM CA GLY B 1 9.0 8.0 7.0 C",
    ].join("\n") + "\n";

    const atoms = parseCIFAtoms(cif);
    const viaDetect = parseAtoms(cif).atoms;
    assert.deepEqual(viaDetect, atoms);
    assert.equal(atoms.length, 2);
    assert.equal(atoms[0].name, "C1'");
    assert.equal(atoms[0].chain, "A");
    assert.equal(atoms[0].resSeq, 1);
    assert.equal(atoms[0].x, 1.0);
    assert.equal(atoms[0].occupancy, 1);
    assert.equal(atoms[1].name, "C#1");
    assert.equal(atoms[1].resSeq, 3);
    assert.equal(atoms[1].occupancy, 0);
  });

  it("defaults blank PDB occupancy to 1, preserves explicit 0.00, and skips non-finite PDB coordinates", () => {
    const pdb = [
      "ENDMDL",
      "ATOM      1  CA  ALA A   1       1.000   2.000   3.000",
      "ATOM      2  CA  GLY A   2       4.000   5.000",
      "ATOM      3  CA  VAL A   3       bad     2.000   3.000  1.00 50.00           C",
      "ATOM      4  CA  SER A   4       7.000   8.000   9.000  0.00 50.00           C",
      "ENDMDL",
      "ATOM      5  CA  LEU A   5      10.000  11.000  12.000  1.00 50.00           C",
      "END",
    ].join("\n") + "\n";
    const atoms = parsePDBAtoms(pdb);
    assert.equal(atoms.length, 2);
    assert.equal(atoms[0].resName, "ALA");
    assert.equal(atoms[0].occupancy, 1);
    assert.equal(atoms[1].resName, "SER");
    assert.equal(atoms[1].occupancy, 0);
  });

  it("strips inline # comments outside quotes and ignores semicolon text fields in parseCIFModres", () => {
    const kv = [
      "DATA_KV",
      "_chem_comp.name",
      ";",
      "_chem_comp.id FAKE",
      "_chem_comp.mon_nstd_parent_comp_id ALA",
      ";",
      "_CHEM_COMP.ID MSE # inline comment",
      "_CHEM_COMP.MON_NSTD_PARENT_COMP_ID MET # parent",
    ].join("\n") + "\n";
    const kvMod = parseCIFModres(kv);
    assert.equal(kvMod.get("MSE"), "MET");
    assert.equal(kvMod.has("FAKE"), false);

    const looped = [
      "DATA_LOOP",
      "LOOP_ # comment",
      "_PDBX_STRUCT_MOD_RESIDUE.details",
      "_pdbx_struct_mod_residue.comp_id",
      "_pdbx_struct_mod_residue.parent_comp_id",
      '"note # inside quotes" SEP SER # trailing comment',
      ". TPO THR # second row",
    ].join("\n") + "\n";
    const modres = parseCIFModres(looped);
    assert.equal(modres.get("SEP"), "SER");
    assert.equal(modres.get("TPO"), "THR");
  });

  it("produces identical structureFromText tensors for equivalent PDB and mmCIF inputs", () => {
    const pdb = [
      "MODRES 1TST XYZ A    2  ALA  CUSTOM",
      "ATOM      1  N   ALA A   1       0.000   0.000   0.000",
      "ATOM      2  CA  ALA A   1       1.458   0.000   0.000",
      "ATOM      3  C   ALA A   1       2.009   1.420   0.000",
      "ATOM      4  O   ALA A   1       1.251   2.390   0.000",
      "HETATM    5  N   XYZ A   2       3.300   1.500   0.000",
      "HETATM    6  CA  XYZ A   2       4.000   2.800   0.000",
      "HETATM    7  C   XYZ A   2       5.500   2.700   0.000",
      "HETATM    8  O   XYZ A   2       6.100   1.600   0.000",
      "HETATM    9  FE  HEM B 101      10.000  11.000  12.000",
      "END",
    ].join("\n") + "\n";

    const cif = [
      "DATA_PARITY",
      "LOOP_",
      "_pdbx_struct_mod_residue.comp_id",
      "_pdbx_struct_mod_residue.parent_comp_id",
      "XYZ ALA # custom modified residue",
      "LOOP_",
      "_ATOM_SITE.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.type_symbol",
      "ATOM N ALA A 1 . ? 0.000 0.000 0.000 . N",
      "ATOM CA ALA A 1 . ? 1.458 0.000 0.000 . C",
      "ATOM C ALA A 1 . ? 2.009 1.420 0.000 . C",
      "ATOM O ALA A 1 . ? 1.251 2.390 0.000 . O",
      "HETATM N XYZ A 2 A 2 3.300 1.500 0.000 ? N",
      "HETATM CA XYZ A 2 A 2 4.000 2.800 0.000 ? C",
      "HETATM C XYZ A 2 A 2 5.500 2.700 0.000 ? C",
      "HETATM O XYZ A 2 A 2 6.100 1.600 0.000 ? O",
      "HETATM FE HEM B 101 B 101 10.000 11.000 12.000 . FE",
    ].join("\n") + "\n";

    const fromPdb = structureFromText(pdb);
    const fromCif = structureFromText(cif);
    assert.equal(fromPdb.L, 2);
    assert.equal(fromCif.L, 2);
    assert.equal(fromCif.sequence, fromPdb.sequence);
    assert.deepEqual(Array.from(fromCif.X), Array.from(fromPdb.X));
    assert.deepEqual(Array.from(fromCif.mask), Array.from(fromPdb.mask));
    assert.deepEqual(Array.from(fromCif.S), Array.from(fromPdb.S));
    assert.deepEqual(fromCif.chainIds, fromPdb.chainIds);
    assert.deepEqual(Array.from(fromCif.resSeq), Array.from(fromPdb.resSeq));
    assert.deepEqual(Array.from(fromCif.ligandXyz), Array.from(fromPdb.ligandXyz));
    assert.deepEqual(fromCif.ligandElements, fromPdb.ligandElements);
  });

  it("matches altloc selection between PDB col 17 and mmCIF label_alt_id (including zero-occ A + nonzero B)", () => {
    const pdb = [
      "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
      "ATOM      2  CA AALA A   1       9.999   9.999   9.999  0.00 20.00           C",
      "ATOM      3  CA BALA A   1       1.458   0.000   0.000  0.50 20.00           C",
      "ATOM      4  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C",
      "ATOM      5  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O",
      "ATOM      6  N   GLY A   2       3.300   1.500   0.000  1.00 20.00           N",
      "ATOM      7  CA AGLY A   2       4.000   2.800   0.000  0.60 20.00           C",
      "ATOM      8  CA BGLY A   2       8.888   8.888   8.888  0.40 20.00           C",
      "ATOM      9  C   GLY A   2       5.500   2.700   0.000  1.00 20.00           C",
      "ATOM     10  O   GLY A   2       6.100   1.600   0.000  1.00 20.00           O",
      "END",
    ].join("\n") + "\n";

    const cif = [
      "data_altloc",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_alt_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.type_symbol",
      "ATOM N  . ALA A 1 0.000 0.000 0.000 1.00 N",
      "ATOM CA A ALA A 1 9.999 9.999 9.999 0.00 C",
      "ATOM CA B ALA A 1 1.458 0.000 0.000 0.50 C",
      "ATOM C  . ALA A 1 2.009 1.420 0.000 1.00 C",
      "ATOM O  . ALA A 1 1.251 2.390 0.000 1.00 O",
      "ATOM N  ? GLY A 2 3.300 1.500 0.000 1.00 N",
      "ATOM CA A GLY A 2 4.000 2.800 0.000 0.60 C",
      "ATOM CA B GLY A 2 8.888 8.888 8.888 0.40 C",
      "ATOM C  . GLY A 2 5.500 2.700 0.000 1.00 C",
      "ATOM O  . GLY A 2 6.100 1.600 0.000 1.00 O",
    ].join("\n") + "\n";

    const pdbAtoms = parsePDBAtoms(pdb);
    const cifAtoms = parseCIFAtoms(cif);
    assert.deepEqual(cifAtoms.map((a) => a.altLoc), pdbAtoms.map((a) => a.altLoc));
    assert.deepEqual(cifAtoms.map((a) => a.altLoc), ["", "A", "B", "", "", "", "A", "B", "", ""]);

    const fromPdb = structureFromText(pdb);
    const fromCif = structureFromText(cif);
    assert.deepEqual(Array.from(fromCif.X), Array.from(fromPdb.X));
    assert.deepEqual(Array.from(fromCif.mask), Array.from(fromPdb.mask));
    // Residue 1 CA must come from altloc B (1.458, 0, 0), residue 2 CA from altloc A (4.0, 2.8, 0).
    assert.equal(fromCif.X[3], Math.fround(1.458));
    assert.equal(fromCif.X[12 + 3], Math.fround(4.0));
    assert.equal(fromCif.X[12 + 4], Math.fround(2.8));
  });

  it("handles CIF 1.1 tokenization, comments, wrapped/semicolon rows, STAR terminators, and multi-block isolation in parseCIFModres", () => {
    const complexLoop = [
      "DATA_MOD",
      "loop_",
      "_pdbx_struct_mod_residue.details",
      "_pdbx_struct_mod_residue.comp_id",
      "_pdbx_struct_mod_residue.parent_comp_id",
      "# comment-only line before first row",
      "'2'-O-METHYLCYTIDINE' OMC C",
      "# comment-only line between rows",
      "",
      "loop_1 A' A",
      ";multiline",
      "description",
      ";",
      "  SEP",
      "  SER",
      "stop_",
      "IGNORED1 FAKE1 ALA",
    ].join("\n") + "\n";

    const m1 = parseCIFModres(complexLoop);
    assert.equal(m1.get("OMC"), "C");
    assert.equal(m1.get("A'"), "A");
    assert.equal(m1.get("SEP"), "SER");
    assert.equal(m1.has("FAKE1"), false);

    // Verify save_ and global_ also terminate modres loops.
    for (const term of ["save_frame", "save_", "global_"]) {
      const cif = [
        "data_term",
        "loop_",
        "_chem_comp.id",
        "_chem_comp.mon_nstd_parent_comp_id",
        "PSU U",
        term,
        "BAD ALA",
      ].join("\n") + "\n";
      const m = parseCIFModres(cif);
      assert.equal(m.get("PSU"), "U");
      assert.equal(m.has("BAD"), false, `${term} should terminate loop`);
    }

    // Multi-block isolation without _atom_site: DATA_FIRST wins and single-row tags flush per block.
    const twoBlocksNoAtoms = [
      "# leading comment before DATA_FIRST",
      "DATA_FIRST",
      "_chem_comp.id MSE",
      "_chem_comp.mon_nstd_parent_comp_id MET",
      "DATA_SECOND",
      "_chem_comp.id MSE",
      "_chem_comp.mon_nstd_parent_comp_id ALA",
      "_chem_comp.id EXTRA",
      "_chem_comp.mon_nstd_parent_comp_id GLY",
    ].join("\n") + "\n";
    const mNoAtoms = parseCIFModres(twoBlocksNoAtoms);
    assert.equal(mNoAtoms.get("MSE"), "MET");
    assert.equal(mNoAtoms.has("EXTRA"), false);

    // Multi-block isolation with _atom_site in DATA_FIRST vs DATA_SECOND.
    const twoBlocksFirstAtoms = [
      "DATA_FIRST",
      "_chem_comp.id MSE",
      "_chem_comp.mon_nstd_parent_comp_id MET",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "ATOM CA 1.0 2.0 3.0",
      "DATA_SECOND",
      "loop_",
      "_chem_comp.id",
      "_chem_comp.mon_nstd_parent_comp_id",
      "MSE ALA",
      "XYZ GLY",
    ].join("\n") + "\n";
    const mFirstAtoms = parseCIFModres(twoBlocksFirstAtoms);
    assert.equal(mFirstAtoms.get("MSE"), "MET");
    assert.equal(mFirstAtoms.has("XYZ"), false);

    // Multi-block isolation when _atom_site only appears in DATA_SECOND.
    const twoBlocksSecondAtoms = [
      "DATA_META",
      "_chem_comp.id META",
      "_chem_comp.mon_nstd_parent_comp_id ALA",
      "DATA_SECOND",
      "_chem_comp.id MSE",
      "_chem_comp.mon_nstd_parent_comp_id MET",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "ATOM CA 1.0 2.0 3.0",
    ].join("\n") + "\n";
    const mSecondAtoms = parseCIFModres(twoBlocksSecondAtoms);
    assert.equal(mSecondAtoms.get("MSE"), "MET");
    assert.equal(mSecondAtoms.has("META"), false);
  });

  it("parses strict CIF numbers (1.0(2)e2 -> 100), rejects malformed 1.0xyz/0x10, handles '; loop_' and lowercase hetatm", () => {
    const cif = [
      "data_nums",
      "_struct.title",
      ";some title",
      "; loop_",
      "_atom_site.group_PDB",
      "_atom_site.label_atom_id",
      "_atom_site.label_comp_id",
      "_atom_site.label_asym_id",
      "_atom_site.label_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.type_symbol",
      "hetatm CA ALA A 1 1.0(2)e2 -2.5(1)E+1 3.0e1(4) 0.5(1)e0 C",
      "ATOM CA GLY A 2 1.0xyz 2.0 3.0 1.0 C",
      "ATOM CA VAL A 3 0x10 2.0 3.0 1.0 C",
      "ATOM CA SER A 4 4.0 5.0 6.0 1.0xyz C",
    ].join("\n") + "\n";

    const atoms = parseCIFAtoms(cif);
    assert.equal(atoms.length, 2);
    assert.equal(atoms[0].hetero, true);
    assert.equal(atoms[0].resName, "ALA");
    assert.equal(atoms[0].x, 100);
    assert.equal(atoms[0].y, -25);
    assert.equal(atoms[0].z, 30);
    assert.equal(atoms[0].occupancy, 0.5);
    assert.equal(atoms[1].resName, "SER");
    assert.equal(atoms[1].occupancy, 0);
  });
});

function bruteNeighborGraph(CA, mask, L, topK) {
  const K = Math.min(topK, L);
  const EIdx = new Int32Array(L * K);
  const DNeighbors = new Float32Array(L * K);
  const row = new Float32Array(L);
  const order = Array.from({ length: L }, (_, j) => j);

  for (let i = 0; i < L; i += 1) {
    let rowMax = 0;
    for (let j = 0; j < L; j += 1) {
      const m = mask[i] * mask[j];
      const d = m === 0 ? 0 : dist(CA, i * 3, CA, j * 3);
      row[j] = d;
      if (d > rowMax) rowMax = d;
    }
    for (let j = 0; j < L; j += 1) {
      if (mask[i] * mask[j] === 0) row[j] += rowMax;
    }
    order.sort((a, b) => (row[a] - row[b]) || (a - b));
    for (let k = 0; k < K; k += 1) {
      EIdx[i * K + k] = order[k];
      DNeighbors[i * K + k] = row[order[k]];
    }
  }
  return { EIdx, DNeighbors, K };
}

describe("MPNN neighborGraph grid bounds and NaN fallback", () => {
  it("handles distant coplanar atoms without OOM and never leaks sentinel EIdx on NaN coords", () => {
    const L = 12;
    const K = 4;
    const caCoplanar = new Float32Array(L * 3);
    const mask = new Float32Array(L).fill(1);
    for (let i = 0; i < L; i += 1) {
      caCoplanar[i * 3] = i === L - 1 ? 1e7 : i * 3.8;
      caCoplanar[i * 3 + 1] = i === L - 2 ? 1e7 : i % 2;
      caCoplanar[i * 3 + 2] = 0;
    }
    const g1 = neighborGraph(caCoplanar, mask, L, K);
    assert.equal(g1.EIdx.length, L * K);
    assert.ok(g1.EIdx.every((idx) => idx >= 0 && idx < L));

    const caNaN = new Float32Array(L * 3);
    for (let i = 0; i < L; i += 1) caNaN[i * 3] = i * 3.8;
    caNaN[3 * 3] = NaN;
    const g2 = neighborGraph(caNaN, mask, L, K);
    for (let i = 0; i < g2.EIdx.length; i += 1) {
      assert.ok(g2.EIdx[i] >= 0 && g2.EIdx[i] < L, `invalid EIdx ${g2.EIdx[i]}`);
    }
  });

  it("matches brute-force exact sweep bit-for-bit on coplanar and extended grids", () => {
    const cases = [];

    // 1. Coplanar 8x8 regular grid on z=0 (exact distance ties + masked sites, exercises buildGrid).
    {
      const L = 64;
      const CA = new Float32Array(L * 3);
      const mask = new Float32Array(L).fill(1);
      for (let i = 0; i < L; i += 1) {
        CA[i * 3] = (i % 8) * 3.8;
        CA[i * 3 + 1] = Math.floor(i / 8) * 3.8;
        CA[i * 3 + 2] = 0;
        if (i % 13 === 0) mask[i] = 0;
      }
      cases.push({ name: "coplanar 8x8 grid", CA, mask, L, K: 8 });
    }

    // 2. Extended skewed coplanar chain (high aspect ratio x >> y, z=0).
    {
      const L = 48;
      const CA = new Float32Array(L * 3);
      const mask = new Float32Array(L).fill(1);
      for (let i = 0; i < L; i += 1) {
        CA[i * 3] = i * 8.5 + (i % 3) * 0.25;
        CA[i * 3 + 1] = (i % 4) * 1.5;
        CA[i * 3 + 2] = 0;
        if (i === 5 || i === 29) mask[i] = 0;
      }
      cases.push({ name: "extended skewed coplanar chain", CA, mask, L, K: 8 });
    }

    // 3. Distant coplanar coordinates triggering grid cell-cap fallback.
    {
      const L = 20;
      const CA = new Float32Array(L * 3);
      const mask = new Float32Array(L).fill(1);
      for (let i = 0; i < L; i += 1) {
        CA[i * 3] = i === L - 1 ? 1e7 : (i % 5) * 3.8;
        CA[i * 3 + 1] = i === L - 2 ? 1e7 : Math.floor(i / 5) * 3.8;
        CA[i * 3 + 2] = 0;
        if (i === 3 || i === 11) mask[i] = 0;
      }
      cases.push({ name: "distant coplanar fallback", CA, mask, L, K: 6 });
    }

    for (const tc of cases) {
      const got = neighborGraph(tc.CA, tc.mask, tc.L, tc.K);
      const ref = bruteNeighborGraph(tc.CA, tc.mask, tc.L, tc.K);
      assert.equal(got.K, ref.K, `${tc.name}: K mismatch`);
      assert.deepEqual(Array.from(got.EIdx), Array.from(ref.EIdx), `${tc.name}: EIdx mismatch`);
      assert.deepEqual(
        Array.from(got.DNeighbors),
        Array.from(ref.DNeighbors),
        `${tc.name}: DNeighbors mismatch`,
      );
    }
  });
});
