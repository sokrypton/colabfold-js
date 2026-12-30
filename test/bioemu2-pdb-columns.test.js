import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { bioemu2Pdb } from "../shared/bioemu2/structure.js";

describe("bioemu2Pdb fixed-width PDB columns", () => {
  it("keeps coordinate columns and LINK alignment for 5-digit residue numbers and long atom names", () => {
    const atomKeys = [
      ["A", 10000, "CA"],
      ["B", 10001, "C1234"],
    ];
    const topology = {
      labels: ["ALA", "LIG"],
      molType: [0, 3],
      element: [6, 6],
    };
    const coords = new Float32Array([1.234, 2.345, 3.456, 4.567, 5.678, 6.789]);
    const pdb = bioemu2Pdb(atomKeys, topology, coords, {
      links: [[["A", 10000, "CA"], ["B", 10001, "C1234"]]],
    });
    const lines = pdb.trimEnd().split("\n");
    const linkLines = lines.filter((l) => l.startsWith("LINK"));
    assert.equal(linkLines.length, 1);
    const atoms = lines.filter((l) => l.startsWith("ATOM") || l.startsWith("HETATM"));
    assert.equal(atoms.length, 2);
    assert.equal(atoms[0][21], "A");
    assert.equal(atoms[0].slice(22, 27), "10000");
    assert.equal(atoms[0].slice(30, 38), "   1.234");
    assert.equal(atoms[0].slice(38, 46), "   2.345");
    assert.equal(atoms[0].slice(46, 54), "   3.456");
    assert.equal(atoms[1][21], "B");
    assert.equal(atoms[1].slice(12, 16), "C123");
    assert.equal(atoms[1].slice(30, 38), "   4.567");
    assert.equal(atoms[1].slice(38, 46), "   5.678");
    assert.equal(atoms[1].slice(46, 54), "   6.789");
  });

  it("wraps serial numbers at 100000 so columns and LINK records remain valid", () => {
    const n = 100000;
    const atomKeys = new Array(n);
    const labels = new Array(n).fill("ALA");
    const molType = new Uint8Array(n);
    const element = new Uint8Array(n).fill(6);
    const coords = new Float32Array(n * 3);
    for (let i = 0; i < n - 1; i += 1) atomKeys[i] = ["A", i + 1, "CA"];
    atomKeys[n - 1] = ["B", 1, "SG"];
    coords[(n - 1) * 3] = 7.125;
    coords[(n - 1) * 3 + 1] = 8.250;
    coords[(n - 1) * 3 + 2] = 9.375;

    const pdb = bioemu2Pdb(atomKeys, { labels, molType, element }, coords, {
      links: [[["A", 1, "CA"], ["B", 1, "SG"]]],
    });
    const lines = pdb.trimEnd().split("\n");
    const linkLines = lines.filter((l) => l.startsWith("LINK"));
    assert.equal(linkLines.length, 1);
    const lastAtom = lines.findLast((l) => l.startsWith("ATOM") || l.startsWith("HETATM"));
    assert.equal(lastAtom.slice(6, 11), "    0");
    assert.equal(lastAtom[21], "B");
    assert.equal(lastAtom.slice(30, 38), "   7.125");
    assert.equal(lastAtom.slice(38, 46), "   8.250");
    assert.equal(lastAtom.slice(46, 54), "   9.375");
  });
});
