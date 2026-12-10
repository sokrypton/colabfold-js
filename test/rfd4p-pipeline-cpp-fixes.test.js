// The featuriser fixes colabfold-cpp's rfd4p featuriser (sokrypton/colabfold-cpp PR #8) found
// against upstream RFD4-Proteina / AtomWorks, held here on this port's own pipeline.
import test from 'node:test';
import assert from 'node:assert/strict';

import { parseConditionSpecYaml } from '../shared/rfd4p/pipeline/spec.js';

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
