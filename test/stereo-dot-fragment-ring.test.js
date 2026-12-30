import { describe, it } from "node:test";
import { strict as assert } from "node:assert";

import { adjacency, parseSmiles } from "../shared/chem/smiles.js";
import { chiralCentres, writtenNeighbourOrder } from "../shared/chem/stereo.js";
import { rdkitView } from "../shared/chem/rdkit-view.js";
import { signedVolume } from "../shared/chem/conformer.js";
import { smilesComponent } from "../shared/chem/component.js";

async function elementSignedVolume(smiles, elements) {
  const component = await smilesComponent(smiles, { code: "TST", seed: 1 });
  const points = elements.map((el) => {
    const atom = component.atoms.find((a) => a.element === el);
    assert.ok(atom, `missing element ${el} in ${smiles}`);
    return atom;
  });
  const coords = new Float64Array(points.length * 3);
  points.forEach((a, i) => {
    coords[i * 3] = a.x;
    coords[i * 3 + 1] = a.y;
    coords[i * 3 + 2] = a.z;
  });
  return signedVolume(coords, 0, 1, 2, 3);
}

function heavyChiralTag(smiles) {
  const view = rdkitView(smiles);
  const tagged = view.atoms.slice(0, view.heavyCount).filter((a) => a.tag !== 0);
  assert.equal(tagged.length, 1, `expected 1 chiral centre in ${smiles}`);
  return tagged[0].tag;
}

describe("writtenNeighbourOrder for chiral centres opening '.' fragments with ring closures", () => {
  it("places bracket implicit H first when a '.'-fragment centre leads with a ring closure to an earlier atom", () => {
    const g = parseSmiles("F1.[C@H]1(Cl)Br");
    const order = writtenNeighbourOrder(g, adjacency(g), 1);
    assert.deepEqual(
      order.map((e) => (e === "H" ? "H" : g.atoms[e].symbol)),
      ["H", "F", "CL", "BR"],
    );

    const gTwoRings = parseSmiles("F1.I2.[C@H]12Cl");
    const orderTwo = writtenNeighbourOrder(gTwoRings, adjacency(gTwoRings), 2);
    assert.deepEqual(
      orderTwo.map((e) => (e === "H" ? "H" : gTwoRings.atoms[e].symbol)),
      ["H", "F", "I", "CL"],
    );

    const gCloseOpen = parseSmiles("F1.[C@H]12Cl.I2");
    const orderCloseOpen = writtenNeighbourOrder(gCloseOpen, adjacency(gCloseOpen), 1);
    assert.deepEqual(
      orderCloseOpen.map((e) => (e === "H" ? "H" : gCloseOpen.atoms[e].symbol)),
      ["H", "F", "I", "CL"],
    );

    // Explicit bond symbol on the ring closure (either end) is still a ring closure, not a preceding chain bond.
    for (const smi of ["F-1.[C@H]1(Cl)Br", "F1.[C@H]-1(Cl)Br"]) {
      const ge = parseSmiles(smi);
      assert.deepEqual(
        writtenNeighbourOrder(ge, adjacency(ge), 1).map((e) => (e === "H" ? "H" : ge.atoms[e].symbol)),
        ["H", "F", "CL", "BR"],
      );
    }
  });

  it("keeps bracket implicit H second when a non-ring preceding atom is followed by a ring closure", () => {
    const gChain = parseSmiles("F1.C[C@H]1(Cl)");
    assert.deepEqual(
      writtenNeighbourOrder(gChain, adjacency(gChain), 2).map((e) => (e === "H" ? "H" : gChain.atoms[e].symbol)),
      ["C", "H", "F", "CL"],
    );

    const gBranch = parseSmiles("F1.C([C@H]1Cl)Br");
    assert.deepEqual(
      writtenNeighbourOrder(gBranch, adjacency(gBranch), 2).map((e) => (e === "H" ? "H" : gBranch.atoms[e].symbol)),
      ["C", "H", "F", "CL"],
    );

    // Normal in-chain ring closure without '.' still puts H after the preceding backbone atom.
    const gNormalRing = parseSmiles("O1CC[C@H]1F");
    assert.deepEqual(
      writtenNeighbourOrder(gNormalRing, adjacency(gNormalRing), 3).map((e) => (e === "H" ? "H" : gNormalRing.atoms[e].symbol)),
      ["C", "H", "O", "F"],
    );
  });

  it("matches RDKit chiral tags across '.'-fragment ring closures and non-ring controls", () => {
    // CHI_CW = 1, CHI_CCW = 2 (verified against RDKit 2026.03.6).
    const expected = [
      ["F1.[C@H]1(Cl)Br", 1],
      ["[C@H](F)(Cl)Br", 1],
      ["F1.[C@@H]1(Cl)Br", 2],
      ["[C@@H](F)(Cl)Br", 2],
      ["F1.I2.[C@H]12Cl", 1],
      ["[C@H](F)(I)Cl", 1],
      ["F1.Cl2.Br3.[C@H]123", 1],
      ["F1.Cl2.Br3.[C@H]321", 2],
      ["F1.[C@H]12Cl.I2", 1],
      ["F1.[C@H]21Cl.I2", 2],
      ["F1.C[C@H]1(Cl)", 1],
      ["C[C@H](F)(Cl)", 2],
      ["C1.[P@H]1CC", 1],
      ["C1.[P@H]12.CC2", 2],
      ["C1.[P@H]21.CC2", 1],
      ["F1.C(Br)[C@H]1Cl", 1],
      ["F1.C(Br)[C@@H]1Cl", 2],
    ];
    for (const [smiles, tag] of expected) {
      assert.equal(heavyChiralTag(smiles), tag, `rdkitView tag mismatch for ${smiles}`);
    }
  });

  it("embeds '.'-fragment ring-closure enantiomers with the same 3D handedness as their connected equivalents", async () => {
    const elements = [6, 9, 17, 35]; // C, F, Cl, Br
    const vDotAt = await elementSignedVolume("F1.[C@H]1(Cl)Br", elements);
    const vRefAt = await elementSignedVolume("[C@H](F)(Cl)Br", elements);
    const vDotAtAt = await elementSignedVolume("F1.[C@@H]1(Cl)Br", elements);
    const vRefAtAt = await elementSignedVolume("[C@@H](F)(Cl)Br", elements);

    assert.ok(Math.abs(vDotAt) > 0.1 && Math.abs(vRefAt) > 0.1);
    assert.ok(Math.abs(vDotAtAt) > 0.1 && Math.abs(vRefAtAt) > 0.1);
    assert.equal(Math.sign(vDotAt), Math.sign(vRefAt), "F1.[C@H]1(Cl)Br must match [C@H](F)(Cl)Br");
    assert.equal(Math.sign(vDotAtAt), Math.sign(vRefAtAt), "F1.[C@@H]1(Cl)Br must match [C@@H](F)(Cl)Br");
    assert.equal(Math.sign(vDotAt), -Math.sign(vDotAtAt), "@ and @@ must embed as opposite enantiomers");

    const cDot = chiralCentres(parseSmiles("F1.[C@H]1(Cl)Br"));
    assert.equal(cDot.length, 1);
    assert.deepEqual(cDot[0].neighbours, [1, 0, 2, 3]);
  });
});
