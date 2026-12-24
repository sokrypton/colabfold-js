// colabfold-cpp #134 (inchi_stereo0d_phosphine_test.cpp): a chiral secondary phosphine or arsine - two heavy neighbours
// and a bracket H - has no tetrahedral stereo0D entry, where it had one two neighbours long and the round trip died
// reading past it; an ordinary chiral carbon keeps its stereo layer.
import { test } from "node:test";
import assert from "node:assert/strict";
import { inchiLayers, inchiRoundTrip } from "../shared/chem/inchi-roundtrip.js";

test("a secondary phosphine's or arsine's round trip (colabfold-cpp #134)", () => {
  for (const smiles of ["C[P@H]CC", "C[P@@H]CC", "C[As@H]CC"]) {
    assert.equal(inchiLayers(smiles).components.length, 1, smiles);
    const trip = inchiRoundTrip(smiles);
    assert.equal(trip.atoms.length, 4, smiles);
    assert.equal(trip.bioemu2.names.length, 4, smiles);
  }
  const alanine = inchiLayers("C[C@H](N)C(=O)O");
  assert.equal(alanine.components.length, 1);
  assert.equal(alanine.components[0].stereoCentres.length, 1);
});
