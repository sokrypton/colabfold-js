import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { parseSimpleYaml } from "../shared/bioemu2/potentials-yaml.js";

describe("parseSimpleYaml edge cases", () => {
  it("parses a flow mapping as a sequence item", () => {
    const parsed = parseSimpleYaml("potentials:\n  - {guidance_weight: 0.3, buffer: 0.2}\n");
    assert.deepEqual(parsed, {
      potentials: [{ guidance_weight: 0.3, buffer: 0.2 }],
    });
  });

  it("aligns sequence mapping continuation keys when extra spaces follow '-'", () => {
    const parsed = parseSimpleYaml("potentials:\n  -   _target_: Foo\n      sigma: 1.0\n");
    assert.deepEqual(parsed, {
      potentials: [{ _target_: "Foo", sigma: 1.0 }],
    });
  });

  it("refuses nested flow collections inside flow lists", () => {
    assert.throws(() => parseSimpleYaml("thresholds: [[1]]\n"), /nested flow/);
    assert.throws(() => parseSimpleYaml("thresholds: [{a: 1}]\n"), /nested flow/);
  });

  it("does not collapse a single quote character into an empty string", () => {
    assert.deepEqual(parseSimpleYaml('name: "\n'), { name: '"' });
    assert.deepEqual(parseSimpleYaml("name: '\n"), { name: "'" });
  });
});
