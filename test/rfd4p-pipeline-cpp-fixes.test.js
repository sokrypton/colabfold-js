// The featuriser fixes colabfold-cpp's rfd4p featuriser (sokrypton/colabfold-cpp PR #8) found
// against upstream RFD4-Proteina / AtomWorks, held here on this port's own pipeline.
import test from 'node:test';
import assert from 'node:assert/strict';

import { parseConditionSpecYaml } from '../shared/rfd4p/pipeline/spec.js';
import { realizeExpandableSegments } from '../shared/rfd4p/pipeline/transforms.js';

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
