/**
 * RoseTTAFold3's stereocentres of a CCD component (componentStereoCentres) against stock atomworks 3.0.4
 * (ccd_code_to_rdkit_with_conformers + get_chiral_centers(tetrahedral_only=True), seeds 1, 2, 3, 42 and 1234):
 *   - a heme's iron is no centre - atomworks tags it at no seed, where a metal's tag read off the dictionary's
 *     conformer made it one;
 *   - cobalamin's carbons are centres although its valences are ones RDKit refuses as written - atomworks rescues the
 *     sanitisation, and the component lost every centre while a refusal there emptied it; its cobalt is not one
 *     here, though atomworks tags it at 5 of 5 seeds (chlorophyll's magnesium too, CLA 5 of 5, a heme's iron at none):
 *     atomworks reads the metal's geometry off its own bundled dictionary or embedding, which the RCSB's coordinates
 *     do not reproduce (84 of 101 metal atoms against "never"'s 85), so no metal is a centre here - the known
 *     disagreement is pinned below, so a rule that tracks stock can replace it knowingly;
 *   - EH3's ring cis/trans atoms (a chiral tag and no CIP code) are centres, as every stereogenic tag is to atomworks.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";
import { componentStereoCentres } from "../shared/af3/featurise/featurise.js";

const centres = (code) => {
  const { graph } = parseCcdComponent(readFileSync(new URL(`../tools/fixtures/ccd/${code}.cif`, import.meta.url), "utf8"));
  const atoms = graph.names.map((name) => ({ name }));
  const marked = componentStereoCentres(graph, atoms, 0, atoms.length);
  return atoms.filter((_, i) => marked[i]).map((a) => a.name).sort();
};

describe("rosettafold3's stereocentres of a CCD component, as stock atomworks finds them", () => {
  it("a heme's iron is not a centre", () => {
    assert.deepEqual(centres("HEM"), []);
  });
  it("cobalamin keeps its carbon centres, and its cobalt is not one", () => {
    assert.deepEqual(centres("B12"),
      ["C1", "C13", "C17", "C18", "C19", "C1R", "C2", "C2P", "C2R", "C3", "C3R", "C4R", "C7", "C8"]);
  });
  it("chlorophyll's carbons are centres, and - the known disagreement - its magnesium is not", () => {
    // (stock at seeds 1, 2, 3, 42 and 1234: C13 C2A C3A C8 CBD and MG, every seed)
    assert.deepEqual(centres("CLA"), ["C13", "C2A", "C3A", "C8", "CBD"]);
  });
  it("a ring cis/trans atom is a centre", () => {
    assert.deepEqual(centres("EH3"), ["C24", "C27"]);
  });
});
