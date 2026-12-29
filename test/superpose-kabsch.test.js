// Regression tests for proper SO(3) Kabsch superposition, TM-score NaN propagation, and PDB superposition NaN safety.
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { superpose as gpuSuperpose } from "../tools/gpu/superpose.js";
import { reduceTmScore, tokenFrameMask } from "../shared/heads/tm-score.js";
import { superposePdbOnto } from "../fold/output/pdb-superpose.js";
import { alphaCarbons, coordinateAtoms } from "../shared/heads/superpose-pdb.js";

function det3FromPlace(place) {
  const o = place([0, 0, 0]);
  const c0 = place([1, 0, 0]).map((v, i) => v - o[i]);
  const c1 = place([0, 1, 0]).map((v, i) => v - o[i]);
  const c2 = place([0, 0, 1]).map((v, i) => v - o[i]);
  return c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
    - c1[0] * (c0[1] * c2[2] - c0[2] * c2[1])
    + c2[0] * (c0[1] * c1[2] - c0[2] * c1[1]);
}

describe("tools/gpu/superpose.js proper SO(3) Kabsch, d0 floor, scaling, and NaN propagation", () => {
  it("enforces det(R) = +1 and pins exact RMSD and TM-score on a chiral mirror cloud", () => {
    const truth = [[0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 1, 5], [-2, 3, -1]];
    const mirror = truth.map(([x, y, z]) => [x, y, -z]);
    const res = gpuSuperpose(mirror, truth);

    // Exact proper SO(3) Kabsch solution (independent SVD ground truth):
    // det(R) = +1, rmsd = 1.9932824658675874, d0 = 0.5, tm = 0.1852013441935808.
    assert.ok(Math.abs(det3FromPlace(res.place) - 1) < 1e-12, `expected det(R) = +1, got ${det3FromPlace(res.place)}`);
    assert.equal(res.d0, 0.5);
    assert.ok(Math.abs(res.rmsd - 1.9932824658675874) < 1e-12, `expected rmsd 1.9932824658675874, got ${res.rmsd}`);
    assert.ok(Math.abs(res.tm - 0.1852013441935808) < 1e-12, `expected tm 0.1852013441935808, got ${res.tm}`);
  });

  it("stays finite on planar and collinear clouds and enforces d0 >= 0.5 for short chains", () => {
    for (const [label, pts] of [
      ["planar", [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]],
      ["collinear", [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]],
    ]) {
      const shifted = pts.map(([x, y, z]) => [x + 10, y - 5, z + 2]);
      const res = gpuSuperpose(shifted, pts);
      assert.ok(Number.isFinite(res.rmsd), `${label} rmsd finite`);
      assert.ok(res.rmsd < 1e-12, `${label} rmsd near zero`);
      assert.equal(res.d0, 0.5, `${label} d0 floor`);
      assert.ok(Math.abs(res.tm - 1) < 1e-12, `${label} tm=1`);
      assert.ok(Math.abs(det3FromPlace(res.place) - 1) < 1e-12, `${label} det(R)=+1`);
    }
    for (const n of [5, 16, 17, 18, 19]) {
      const pts = Array.from({ length: n }, (_, i) => [i * 1.5, (i % 3) * 2.0, (i % 2) * 1.0]);
      const res = gpuSuperpose(pts, pts);
      assert.ok(res.d0 >= 0.5, `n=${n} d0=${res.d0}`);
    }
  });

  it("scales 1e160 coordinate clouds without overflow while preserving NaN propagation in rmsd and tm", () => {
    const scale = 1e160;
    const base = [[0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 1, 5]];
    const target = base.map(([x, y, z]) => [x * scale, y * scale, z * scale]);
    // 90-degree proper rotation around Z: (x, y, z) -> (-y, x, z)
    const model = target.map(([x, y, z]) => [-y, x, z]);
    const res = gpuSuperpose(model, target);
    assert.ok(Number.isFinite(res.rmsd), `expected finite rmsd, got ${res.rmsd}`);
    assert.ok(res.rmsd < 1e-12 * scale, `expected near-zero relative rmsd, got ${res.rmsd}`);
    assert.ok(Number.isFinite(res.tm) && res.tm >= 0 && res.tm <= 1, `expected finite tm in [0, 1], got ${res.tm}`);

    // NaN coordinates must still propagate into rmsd and tm (including mixed NaN + Infinity).
    const withNan = [[NaN, 0, 0], [3, 0, 0], [0, 4, 0], [1, 1, 5]];
    const resNan = gpuSuperpose(withNan, base);
    assert.ok(Number.isNaN(resNan.rmsd), `expected NaN rmsd, got ${resNan.rmsd}`);
    assert.ok(Number.isNaN(resNan.tm), `expected NaN tm, got ${resNan.tm}`);

    const withNanAndInf = [[NaN, 0, 0], [Infinity, 0, 0], [0, 4, 0], [1, 1, 5]];
    const resMix = gpuSuperpose(withNanAndInf, base);
    assert.ok(Number.isNaN(resMix.rmsd), `expected NaN rmsd on NaN+Inf, got ${resMix.rmsd}`);
    assert.ok(Number.isNaN(resMix.tm), `expected NaN tm on NaN+Inf, got ${resMix.tm}`);

    // Mixing NaN with an overflowing 1e308 difference must propagate NaN instead of Math.hypot returning Infinity.
    const resNanOverflow = gpuSuperpose(
      [[0, 1e308, 0], [0, -1e308, 0]],
      [[NaN, -1e308, 0], [0, 1e308, 0]],
    );
    assert.ok(Number.isNaN(resNanOverflow.rmsd), `expected NaN rmsd on NaN+1e308 overflow, got ${resNanOverflow.rmsd}`);
    assert.ok(Number.isNaN(resNanOverflow.tm), `expected NaN tm on NaN+1e308 overflow, got ${resNanOverflow.tm}`);
    assert.ok(resNanOverflow.deviations.every(Number.isNaN), "every deviation should be NaN");
  });

  it("converges on equal-diagonal anisotropic needle clouds rotated 90 degrees around the long axis", () => {
    for (const L of [2e6, 1e7]) {
      const truth = [[-L, 0, 0], [L, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
      // 90-degree proper rotation around X: (x, y, z) -> (x, -z, y)
      const model = truth.map(([x, y, z]) => [x, -z, y]);
      const res = gpuSuperpose(model, truth);
      assert.ok(Math.abs(det3FromPlace(res.place) - 1) < 1e-12, `L=${L} expected det(R) = +1, got ${det3FromPlace(res.place)}`);
      assert.ok(res.rmsd < 1e-12, `L=${L} expected rmsd < 1e-12, got ${res.rmsd}`);
      assert.ok(res.tm > 0.999999999999, `L=${L} expected tm > 0.999999999999, got ${res.tm}`);
    }
  });

  it("handles empty pairs (n === 0) and subnormal-scale (1e-315) coordinate clouds", () => {
    const empty = gpuSuperpose([], []);
    assert.equal(empty.pairs, 0);
    assert.deepEqual(empty.deviations, []);
    assert.ok(Number.isNaN(empty.rmsd));
    assert.ok(Number.isNaN(empty.tm));
    assert.equal(empty.d0, 0.5);
    assert.deepEqual(empty.place([1, 2, 3]), [1, 2, 3]);

    const nullFiltered = gpuSuperpose([null, [1, 2, 3]], [[1, 2, 3], null]);
    assert.equal(nullFiltered.pairs, 0);
    assert.ok(Number.isNaN(nullFiltered.rmsd));
    assert.ok(Number.isNaN(nullFiltered.tm));

    const scale = 1e-315;
    const base = [[0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 1, 5]];
    const target = base.map(([x, y, z]) => [x * scale, y * scale, z * scale]);
    const model = target.map(([x, y, z]) => [-y, x, z]);
    const sub = gpuSuperpose(model, target);
    assert.ok(Math.abs(det3FromPlace(sub.place) - 1) < 1e-12, `subnormal det(R)=${det3FromPlace(sub.place)}`);
    // Verify the recovered rotation actually maps (-y, x, z) -> (x, y, z), i.e. (0, 1, 0) -> (1, 0, 0).
    const origin = sub.place([0, 0, 0]);
    const rotatedY = sub.place([0, 1, 0]).map((v, i) => v - origin[i]);
    assert.ok(Math.hypot(rotatedY[0] - 1, rotatedY[1], rotatedY[2]) < 1e-12, `expected R*[0,1,0]=[1,0,0], got ${rotatedY}`);
    assert.ok(Number.isFinite(sub.rmsd) && sub.rmsd <= 1e-6 * scale, `expected subnormal rmsd <= 1e-6*scale, got ${sub.rmsd}`);
    assert.ok(Number.isFinite(sub.tm) && Math.abs(sub.tm - 1) < 1e-12, `expected subnormal tm=1, got ${sub.tm}`);
  });
});

describe("shared/heads/tm-score.js NaN propagation and ligand frame mask", () => {
  it("propagates NaN in reduceTmScore instead of silently dropping corrupted anchor rows", () => {
    const term = new Float32Array([NaN, 0.5, 0.5, 0.8]);
    const score = reduceTmScore(term, 2, () => true);
    assert.ok(Number.isNaN(score), `expected NaN, got ${score}`);
  });

  it("zeroes tokenFrameMask for dead ligand atoms (refMask=0) and non-finite refPos", () => {
    const dead = tokenFrameMask({
      tokens: 3,
      dense: 1,
      isLigand: new Float32Array([1, 1, 1]),
      asymId: new Int32Array([1, 1, 1]),
      residueIndex: new Int32Array([0, 0, 0]),
      refPos: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
      refMask: new Float32Array([1, 1, 0]),
    });
    assert.deepEqual(Array.from(dead), [0, 0, 0]);

    const nonFinite = tokenFrameMask({
      tokens: 3,
      dense: 1,
      isLigand: new Float32Array([1, 1, 1]),
      asymId: new Int32Array([1, 1, 1]),
      residueIndex: new Int32Array([0, 0, 0]),
      refPos: new Float32Array([1, 0, 0, 0, 1, 0, NaN, 0, 1]),
      refMask: new Float32Array([1, 1, 1]),
    });
    assert.deepEqual(Array.from(nonFinite), [0, 0, 0]);
  });
});

describe("fold/output/pdb-superpose.js truncated ATOM NaN guard, record filtering, multi-model, and anisotropy", () => {
  const mk = (i, x, y, z) =>
    `ATOM  ${String(i).padStart(5)}  CA  ALA A${String(i).padStart(4)}    ${x.toFixed(3).padStart(8)}${y.toFixed(3).padStart(8)}${z.toFixed(3).padStart(8)}  1.00  0.00           C`;

  it("leaves PDB unchanged instead of poisoning every atom to NaN on truncated ATOM lines", () => {
    const ref = [mk(1, 0, 0, 0), mk(2, 3, 0, 0), mk(3, 0, 4, 0)].join("\n");
    const bad = [mk(1, 0, 0, 0), "ATOM      2  CA  ALA A   2", mk(3, 0, 4, 0)].join("\n");
    const out = superposePdbOnto(bad, ref);
    assert.equal(out, bad);
    assert.ok(!out.includes("NaN"));
  });

  it("ignores non-6-char ATOMS lines and stops at ENDMDL for multi-model PDBs", () => {
    const ref = [mk(1, 0, 0, 0), mk(2, 3, 0, 0), mk(3, 0, 4, 0)].join("\n");
    const fakeLine = "ATOMS     9  CA  ALA A   9      99.000  99.000  99.000  1.00  0.00           C";
    const model2Line = mk(4, 50, 60, 70);
    const shifted = [
      "MODEL        1",
      fakeLine,
      mk(1, 10, -5, 2),
      mk(2, 13, -5, 2),
      mk(3, 10, -1, 2),
      "ENDMDL",
      "MODEL        2",
      model2Line,
      "ENDMDL",
    ].join("\n");
    const out = superposePdbOnto(shifted, ref);
    const outLines = out.split("\n");
    assert.equal(outLines[1], fakeLine);
    assert.equal(outLines[2], mk(1, 0, 0, 0));
    assert.equal(outLines[3], mk(2, 3, 0, 0));
    assert.equal(outLines[4], mk(3, 0, 4, 0));
    assert.equal(outLines[7], model2Line);
  });

  it("accurately aligns an equal-diagonal anisotropic PDB needle cloud rotated 90 degrees around its long axis", () => {
    // Aspect ratio 4000 / 0.001 = 4e6 => normalized Horn off-diagonal is ~1.25e-13 (off^2 ~ 1.6e-26 < 1e-24).
    const pts = [
      [0, 0, 0],
      [8000, 0, 0],
      [4000, 0.001, 0],
      [4000, -0.001, 0],
      [4000, 0, 0.001],
      [4000, 0, -0.001],
    ];
    const ref = pts.map(([x, y, z], i) => mk(i + 1, x, y, z)).join("\n");
    // Rotate 90 degrees around X about the cloud center (4000, 0, 0): (x, y, z) -> (x, -z, y)
    const rotated = pts.map(([x, y, z], i) => mk(i + 1, x, -z, y)).join("\n");
    const out = superposePdbOnto(rotated, ref);
    const aligned = coordinateAtoms(out).points;
    assert.equal(aligned.length, pts.length);
    for (let i = 0; i < pts.length; i += 1) {
      for (let d = 0; d < 3; d += 1) {
        assert.ok(Math.abs(aligned[i][d] - pts[i][d]) < 1e-6, `atom ${i} dim ${d}: expected ${pts[i][d]}, got ${aligned[i][d]}`);
      }
    }
  });
});

describe("shared/heads/superpose-pdb.js alphaCarbons polymer filter", () => {
  it("excludes non-polymer HETATM CA (calcium ion and SAM ligand) while keeping polymer modified HETATM CA (MSE)", () => {
    const pdb = [
      "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C",
      "HETATM    2  CA  MSE A   2       3.800   0.000   0.000  1.00 50.00           C",
      "HETATM    3 CA    CA A 101      10.000   0.000   0.000  1.00 20.00          CA",
      "HETATM    4  CA  SAM A 201      15.000   1.000   2.000  1.00 20.00           C",
      "END",
    ].join("\n");
    const atoms = coordinateAtoms(pdb);
    const cas = alphaCarbons(atoms, (c) => c === "A");
    assert.deepEqual(cas.map((i) => atoms.residueNames[i]), ["ALA", "MSE"]);
  });

  it("still works with minimal { names, chains } input without hetero or residueNames", () => {
    const cas = alphaCarbons(
      { names: ["N", "CA", "C", "CA"], chains: ["A", "A", "A", "B"] },
      (c) => c === "A",
    );
    assert.deepEqual(cas, [1]);
  });
});
