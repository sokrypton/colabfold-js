// smilesTemplates maps inchiRoundTrip's `trip.order` (indices into parseSmiles with rdkitHydrogens: true) onto
// smilesComponent's atoms (indices into parseSmiles with rdkitHydrogens: false). When the SMILES carries an explicit
// hydrogen that RDKit keeps as an atom (such as a stereo-defining `[H]/` on a double bond) or keeps in both graphs
// (`[H+]`, `[H][H]`), indexing component.atoms directly by trip.order shifts off by the dropped hydrogens and either
// throws or assigns coordinates from the wrong atom.
import { test } from "node:test";
import assert from "node:assert/strict";
import { smilesTemplates } from "../shared/bioemu2/inputs.js";
import { inchiRoundTrip } from "../shared/chem/inchi-roundtrip.js";

function dist(coords, i, j) {
  const dx = coords[i * 3] - coords[j * 3];
  const dy = coords[i * 3 + 1] - coords[j * 3 + 1];
  const dz = coords[i * 3 + 2] - coords[j * 3 + 2];
  return Math.hypot(dx, dy, dz);
}

async function assertTemplateConsistent(smiles) {
  const templates = await smilesTemplates({ chains: [{ id: "A", kind: "ligand", smiles }] });
  const tpl = templates.A;
  const trip = inchiRoundTrip(smiles);

  assert.deepEqual(tpl.names, trip.bioemu2.names, `${smiles}: names`);
  assert.deepEqual(tpl.element, trip.bioemu2.element, `${smiles}: elements`);
  assert.deepEqual(tpl.charge, trip.bioemu2.charge, `${smiles}: charges`);
  assert.deepEqual(tpl.bonds, trip.bioemu2.bonds, `${smiles}: bonds`);

  const n = tpl.element.length;
  assert.equal(tpl.coords.length, n * 3, `${smiles}: coord length`);
  if (n === 0) return tpl;

  const mean = [0, 0, 0];
  for (let i = 0; i < n; i += 1) {
    for (let d = 0; d < 3; d += 1) {
      const v = tpl.coords[i * 3 + d];
      assert.ok(Number.isFinite(v), `${smiles}: coord[${i}][${d}] finite`);
      mean[d] += v / n;
    }
  }
  for (let d = 0; d < 3; d += 1) {
    assert.ok(Math.abs(mean[d]) < 1e-4, `${smiles}: mean[${d}] centered, got ${mean[d]}`);
  }

  const bonded = new Set();
  for (const [u, v] of tpl.bonds) {
    const a = Math.min(u, v);
    const b = Math.max(u, v);
    bonded.add(`${a}:${b}`);
    const d = dist(tpl.coords, u, v);
    assert.ok(d >= 1.1 && d <= 1.75, `${smiles}: bonded pair (${u},${v}) distance ${d} outside covalent range`);
  }
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      if (bonded.has(`${i}:${j}`)) continue;
      const d = dist(tpl.coords, i, j);
      assert.ok(d >= 1.9, `${smiles}: non-bonded pair (${i},${j}) distance ${d} too short (misaligned coords)`);
    }
  }
  return tpl;
}

test("smilesTemplates maps stereo-defining [H] SMILES onto the exact heavy atoms and coordinates", async () => {
  for (const smiles of [
    "[H]/N=C/c1ccccc1",
    "CC(=N/[H])C",
    "[H]/C=C/F",
    "[H]/C=C/C",
  ]) {
    await assertTemplateConsistent(smiles);
  }
});

test("smilesTemplates handles charged and isolated hydrogens alongside stereo [H]", async () => {
  await assertTemplateConsistent("[H+].CCO");
  await assertTemplateConsistent("[H+].[H]/C=C/F");
  await assertTemplateConsistent("[H][H].CCO");

  const h2 = await assertTemplateConsistent("[H][H]");
  assert.deepEqual(h2.element, []);
  assert.equal(h2.coords.length, 0);
});

test("smilesTemplates loudly refuses isotope-labelled hydrogen SMILES via inchiRoundTrip", async () => {
  await assert.rejects(
    () => smilesTemplates({ chains: [{ id: "A", kind: "ligand", smiles: "[2H]C=C" }] }),
    /isotopes are not ported/,
  );
});
