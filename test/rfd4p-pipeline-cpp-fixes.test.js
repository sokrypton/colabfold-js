// The featuriser fixes colabfold-cpp's rfd4p featuriser (sokrypton/colabfold-cpp PR #8) found
// against upstream RFD4-Proteina / AtomWorks, held here on this port's own pipeline.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildBatch } from '../shared/rfd4p/pipeline/index.js';
import { buildAtomArrayFromConditionSpec, parseConditionSpecYaml } from '../shared/rfd4p/pipeline/spec.js';
import { realizeExpandableSegments } from '../shared/rfd4p/pipeline/transforms.js';
import { BOND_TYPE, CHAIN_TYPE, parseCifToAtomArray } from '../shared/rfd4p/pipeline/cif.js';
import { ensureStereochemistryAnnotations } from '../shared/rfd4p/pipeline/chirality.js';

const EXAMPLES = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../shared/rfd4p/examples');
const example = (name) => fs.readFileSync(path.join(EXAMPLES, name));

/** `chain+res_id:group` for each residue, in order. */
function residueGroups(atoms) {
  const g = atoms.annotations['condition_index-group_1_token'];
  const out = new Map();
  for (let i = 0; i < atoms.nAtoms; i++) out.set(`${atoms.chain_id[i]}${atoms.res_id[i]}`, g[i]);
  return out;
}

test('YAML: a list at its key\'s own indent is read, and the keys after it kept (cpp 5def06f)', () => {
  const indented = parseConditionSpecYaml([
    'contig: A1-10,/0,20-20',
    'conditions:',
    '  C_HOT:',
    '    selections:',
    '      - "sel(\'A/*/3/*\')"',
    '      - "sel(\'A/*/5/*\')"',
    '  C_SEQ: none',
  ].join('\n'));
  const pyyaml = parseConditionSpecYaml([
    '---',
    'contig: A1-10,/0,20-20',
    'conditions:',
    '  C_HOT:',
    '    selections:',
    '    - "sel(\'A/*/3/*\')"',
    '    - "sel(\'A/*/5/*\')"',
    '  C_SEQ: none',
  ].join('\n'));
  assert.deepEqual(pyyaml, indented);
  assert.equal(pyyaml.conditions.C_HOT.selections.length, 2);
  assert.equal(pyyaml.conditions.C_SEQ, 'none');
});

test('YAML: a line the subset does not read is refused, not dropped with all after it (cpp 5def06f)', () => {
  assert.throws(
    () => parseConditionSpecYaml(['contig: A1-10,', '  /0,20-20', 'conditions: {}'].join('\n')),
    /Unsupported YAML at/
  );
});

/** Five one-atom residues of chain A, the third a sentinel for a new segment of `len` residues. */
function ringWithSentinel(bonds) {
  const n = 5;
  return {
    nAtoms: n,
    res_name: Array(n).fill('ALA'), atom_name: Array(n).fill('CA'), element: Array(n).fill('C'),
    chain_id: Array(n).fill('A'), chain_iid: Array(n).fill('A'), res_id: [1, 2, 3, 4, 5],
    auth_seq_id: [1, 2, 3, 4, 5], ins_code: Array(n).fill(''), occupancy: Array(n).fill(1),
    coord: [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]],
    is_polymer: Array(n).fill(true), chain_type: Array(n).fill(6),
    bonds,
    annotations: {
      annotation_expsegmin_1_residue: [-1, -1, 3, -1, -1],
      annotation_expsegmax_1_residue: [-1, -1, 3, -1, -1],
    },
  };
}

test('a bond across a new segment is kept, and an extra one to it goes to its first residue (cpp 721a016)', () => {
  // A head-to-tail closure (0-4) spans the sentinel at 2.
  const ring = realizeExpandableSegments(ringWithSentinel([[0, 1, 1], [1, 2, 1], [2, 3, 1], [3, 4, 1], [0, 4, 1]]), {
    segmentLengths: [3],
  });
  assert.equal(ring.nAtoms, 7);
  assert.deepEqual(ring.bonds.map(([u, v]) => [u, v]), [[0, 1], [0, 6], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]);
  // A second bond from the sentinel past its nearest next neighbour (2-4 beside 2-3) lands on the first new residue.
  const extra = realizeExpandableSegments(ringWithSentinel([[0, 1, 1], [1, 2, 1], [2, 3, 1], [2, 4, 1], [3, 4, 1]]), {
    segmentLengths: [3],
  });
  assert.deepEqual(extra.bonds.map(([u, v]) => [u, v]), [[0, 1], [1, 2], [2, 3], [2, 6], [3, 4], [4, 5], [5, 6]]);
});

test('C_IDX: false keeps an annotated input\'s own index groups, and C_IDXGRP is applied (cpp 3dc6db1)', () => {
  const inputCif = example('motif_unidx_1prw.cif.zst');
  const annotated = (conditions) =>
    buildAtomArrayFromConditionSpec({ input: 'x', input_as_annotated_cif: true, conditions }, { inputCif });
  const own = residueGroups(annotated(undefined));
  assert.deepEqual(new Set(own.values()), new Set([0, 1, 2]));
  // A C_IDX: false entry (here selecting nothing) used to recompute every group from the defaults, merging
  // the input's two unindexed motifs into one.
  const kept = residueGroups(annotated({ C_IDX: { false: [{ select: "sel('B')", group: 'g' }] } }));
  assert.deepEqual(kept, own);
  // C_IDXGRP was stored as text and never read: the selected atoms take the group, the rest keep theirs.
  const regrouped = residueGroups(annotated({ C_IDXGRP: { 3: [{ select: "sel('A/*/[21-25]')" }] } }));
  for (const [res, group] of own) {
    const r = Number(res.slice(1));
    assert.equal(regrouped.get(res), r >= 21 && r <= 25 ? 3 : group, res);
  }
  assert.throws(() => annotated({ C_IDXGRP: { x: [{ select: "sel('A/*/21')" }] } }), /takes a group number/);
});

test('a misshapen condition is refused, not dropped; empty ones are accepted (cpp c34c2b0)', () => {
  const inputCif = example('motif_idx_1prw.cif.zst');
  const build = (conditions) => buildAtomArrayFromConditionSpec({ input: 'x', contig: 'A16-35', conditions }, { inputCif });
  for (const conditions of [
    true,
    'C_HOT',
    { C_HOT: true },
    { C_HOT: ['sel(\'A\')'] },
    { C_HOT: { true: "sel('A/*/20')" } },
    { C_SEQ_PROB_XYZ: { 0.5: [{ select: "sel('A/*/20')" }] } },
  ]) {
    assert.throws(() => build(conditions), /write a condition as|Unrecognized Condition/, JSON.stringify(conditions));
  }
  for (const conditions of [false, '', null, [], {}, { C_HOT: null }, { C_HOT: {} }, { C_HOT: { true: [] } }]) {
    assert.doesNotThrow(() => build(conditions), JSON.stringify(conditions));
  }
  const prob = build({ C_SEQ_PROB_ALA: { 0.5: [{ select: "sel('A/*/20')" }] } });
  assert.ok(prob.annotations['condition_sequence-probability-ALA_1_residue'].some((v) => v === 0.5));
});

/** A one-model mmCIF from `_atom_site` rows (`group id type atom comp asym entity seq auth_seq auth_asym x y z`). */
function miniCif(rows, { head = '', extraColumns = [] } = {}) {
  const cols = ['group_PDB', 'id', 'type_symbol', 'label_atom_id', 'label_comp_id', 'label_asym_id', 'label_entity_id',
    'label_seq_id', 'auth_seq_id', 'auth_asym_id', 'Cartn_x', 'Cartn_y', 'Cartn_z', 'occupancy', 'B_iso_or_equiv',
    'pdbx_PDB_model_num', ...extraColumns];
  return ['data_x', head, 'loop_', ...cols.map((c) => `_atom_site.${c}`), ...rows, ''].join('\n');
}

test('a chain is typed by its entity, not by an author chain id looked up with a label id (cpp 5025afe)', () => {
  // Label A (protein, author B) and label B (DNA, author A): the ids cross.
  const head = [
    'loop_', '_entity.id', '_entity.type', '1 polymer', '2 polymer',
    'loop_', '_entity_poly.entity_id', '_entity_poly.type', '_entity_poly.pdbx_strand_id',
    '1 polypeptide(L) B', '2 polydeoxyribonucleotide A',
  ].join('\n');
  const atoms = parseCifToAtomArray(miniCif([
    'ATOM 1 N N ALA A 1 1 1 B 0 0 0 1 0 1',
    'ATOM 2 C CA ALA A 1 1 1 B 1.4 0 0 1 0 1',
    'ATOM 3 P P DA B 2 1 1 A 9 0 0 1 0 1',
  ], { head }));
  assert.deepEqual(atoms.chain_id, ['A', 'A', 'B']);
  assert.deepEqual(atoms.chain_type, [CHAIN_TYPE.POLYPEPTIDE_L, CHAIN_TYPE.POLYPEPTIDE_L, CHAIN_TYPE.DNA]);
});

const GLY_ROWS = [
  'ATOM 1 N N GLY A 1 1 1 A 0 0 0 1 0 1',
  'ATOM 2 C CA GLY A 1 1 1 A 1.46 0 0 1 0 1',
  'ATOM 3 C C GLY A 1 1 1 A 2.0 1.4 0 1 0 1',
  'ATOM 4 O O GLY A 1 1 1 A 1.3 2.4 0 1 0 1',
];

test('the older mask_hotspot/pistack/hydrophobic columns are read when the newer ones are absent (cpp 1aba579)', () => {
  const extra = ['mask_hotspot_1_atom', 'mask_pistack_1_atom', 'mask_hydrophobic_1_atom'];
  const flags = ['True False . 0', 'False True False 0', 'False False True 1', '. . . 0'];
  const rows = GLY_ROWS.map((r, i) => `${r} ${flags[i].split(' ').slice(0, 3).join(' ')}`);
  const atoms = parseCifToAtomArray(miniCif(rows, { extraColumns: extra }));
  assert.deepEqual(atoms.annotations.condition_hotspot_1_atom, [true, false, false, false]);
  assert.deepEqual(atoms.annotations.condition_pistack_1_atom, [false, true, false, false]);
  assert.deepEqual(atoms.annotations.condition_hydrophobic_1_atom, [false, false, true, false]);
  // The newer column wins where both are present.
  const both = parseCifToAtomArray(miniCif(GLY_ROWS.map((r, i) => `${r} ${i === 0} ${i === 3}`), {
    extraColumns: ['mask_hotspot_1_atom', 'condition_hotspot_1_atom'],
  }));
  assert.deepEqual(both.annotations.condition_hotspot_1_atom, [false, false, false, true]);
});

test('a one-value condition stored as a loop of its own is read (cpp a2bbe9d)', () => {
  const cif = miniCif(GLY_ROWS) + [
    'loop_', '_condition_secondary-structure_1_residue.idx0', '_condition_secondary-structure_1_residue.val0',
    '0 1', '1 1', '2 1', '3 1',
    'loop_', '_condition_rasa-binned_1_atom.idx0', '_condition_rasa-binned_1_atom.val0',
    '1 2', '',
  ].join('\n');
  const atoms = parseCifToAtomArray(cif);
  assert.deepEqual(atoms.annotations['condition_secondary-structure_1_residue'], [1, 1, 1, 1]);
  assert.deepEqual(atoms.annotations['condition_rasa-binned_1_atom'], [0, 2, 0, 0]);
});

test('an annotated input\'s atomize column gives a marked standard residue one token per atom (cpp 7ed60db)', () => {
  const residues = [['GLY', ['N', 'CA', 'C', 'O']], ['ALA', ['N', 'CA', 'C', 'O', 'CB']], ['GLY', ['N', 'CA', 'C', 'O']]];
  const cifWith = (marked) => {
    const rows = [];
    let k = 0;
    residues.forEach(([name, atomNames], r) => atomNames.forEach((an, j) => rows.push(
      `ATOM ${++k} ${an[0]} ${an} ${name} A 1 ${r + 1} ${r + 1} A ${(r * 3.8 + j * 0.7).toFixed(3)} ${(j % 2) * 1.2} ` +
      `${j === 4 ? 1.5 : 0} 1 0 1 ${r === marked ? 'True' : 'False'}`)));
    return miniCif(rows, { extraColumns: ['atomize'] });
  };
  const plain = buildBatch(cifWith(-1), { seed: 0 });
  assert.equal(plain.n, 3);
  const marked = buildBatch(cifWith(1), { seed: 0 });
  assert.equal(marked.n, 1 + 5 + 1);
  assert.deepEqual(marked.atoms.atomize, [false, false, false, false, true, true, true, true, true, false, false, false, false]);
});

/** One ligand residue: atoms as [element, atomic number, [x, y, z]], bonds as [i, j, type]. */
function ligand(atomList, bonds) {
  const n = atomList.length;
  return {
    nAtoms: n, bonds,
    res_name: Array(n).fill('LIG'), chain_id: Array(n).fill('L'), res_id: Array(n).fill(1), ins_code: Array(n).fill(''),
    atom_name: atomList.map(([el], i) => `${el}${i}`), element: atomList.map(([el]) => el),
    atomic_number: atomList.map(([, z]) => z), charge: Array(n).fill(0), is_aromatic: Array(n).fill(false),
    is_polymer: Array(n).fill(false), coord: atomList.map(([, , xyz]) => xyz), annotations: {},
  };
}

test('a sulfoxide is a stereocentre, and a double bond in a small ring has no E/Z (cpp 6b38c4b)', () => {
  const { SINGLE, DOUBLE } = BOND_TYPE;
  // Methyl ethyl sulfoxide, pyramidal at S: S(=O)(CH3)(CH2CH3).
  const sulfoxide = ligand([
    ['S', 16, [0, 0, 0]], ['O', 8, [0, 0, 1.5]], ['C', 6, [1.6, 0, -0.5]], ['C', 6, [-0.8, 1.4, -0.5]],
    ['C', 6, [-0.8, 2.8, 0.1]],
  ], [[0, 1, DOUBLE], [0, 2, SINGLE], [0, 3, SINGLE], [3, 4, SINGLE]]);
  assert.notEqual(ensureStereochemistryAnnotations(sulfoxide).chiralType[0], 0);
  // Cyclohexene: C0=C1 in a six-membered ring.
  const ring = [];
  for (let k = 0; k < 6; k++) ring.push(['C', 6, [1.4 * Math.cos(k * Math.PI / 3), 1.4 * Math.sin(k * Math.PI / 3), 0]]);
  const cyclohexene = ligand(ring, [[0, 1, DOUBLE], [1, 2, SINGLE], [2, 3, SINGLE], [3, 4, SINGLE], [4, 5, SINGLE], [5, 0, SINGLE]]);
  assert.ok(!ensureStereochemistryAnnotations(cyclohexene).stereogenicBondAtoms.some(Boolean));
  // 2-butene, open-chain, still has one.
  const butene = ligand([['C', 6, [0, 0, 0]], ['C', 6, [1.5, 0, 0]], ['C', 6, [2.2, 1.2, 0]], ['C', 6, [3.7, 1.2, 0]]],
    [[0, 1, SINGLE], [1, 2, DOUBLE], [2, 3, SINGLE]]);
  assert.deepEqual(ensureStereochemistryAnnotations(butene).stereogenicBondAtoms, [false, true, true, false]);
});

test('C_CRDGRP merging two groups with saved targets clears them for one new frame (cpp 961cd6d)', () => {
  const rows = [];
  let k = 0;
  for (let r = 1; r <= 4; r++) {
    for (const [an, el] of [['N', 'N'], ['CA', 'C'], ['C', 'C'], ['O', 'O']]) {
      rows.push(`ATOM ${++k} ${el} ${an} GLY A 1 ${r} ${r} A ${(r * 3.8 + k * 0.3).toFixed(2)} ${k % 3} 0 1 0 1`);
    }
  }
  const input = () => {
    const atoms = parseCifToAtomArray(miniCif(rows));
    // Residues 1-2 in group 1 and 3-4 in group 2, each with targets saved in its own frame.
    atoms.annotations.condition_CoordinateGroup_1_atom = atoms.res_id.map((r) => (r <= 2 ? 1 : 2));
    atoms.annotations.condition_InternalCoordinate_1_atom = atoms.coord.map((c, i) => [c[0] + (i < 8 ? 100 : -100), c[1], c[2]]);
    return atoms;
  };
  const build = (conditions) => buildAtomArrayFromConditionSpec({ input: input(), input_as_annotated_cif: true, conditions })
    .annotations.condition_InternalCoordinate_1_atom;
  // Merged: neither frame survives, so materializeInternalCoords derives one from the structure.
  assert.ok(build({ C_CRDGRP: { 1: [{ select: "sel('A/*/[1-4]')" }] } }).every((t) => t.every(Number.isNaN)));
  // A group named again with the same members keeps its targets; the other is untouched.
  const same = build({ C_CRDGRP: { 1: [{ select: "sel('A/*/[1-2]')" }] } });
  assert.ok(same.every((t) => t.every(Number.isFinite)));
});
