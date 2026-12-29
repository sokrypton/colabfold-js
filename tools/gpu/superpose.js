/**
 * Superposing a model on a crystal, and the two numbers that come out of it.
 *
 * 🔴 PROPER SO(3) ROTATION BY HORN'S 4x4 QUATERNION KABSCH (cyclic Jacobi).
 * Previous 3x3 normal-equations / Newton polar iterations could accept improper
 * reflections (det(R) = -1) on chiral mirror clouds or diverge to NaN on planar
 * and collinear point sets. Extracting the leading unit eigenvector of Horn's
 * symmetric 4x4 Davenport/Kabsch matrix guarantees det(R) = +1 and stays
 * finite on degenerate clouds; displacements are pre-scaled before forming the
 * covariance so extreme-magnitude clouds (e.g. 1e160) never overflow.
 *
 * 🔴 AND `superposeInto` EXISTS FOR COMPLEXES. Fitting each chain separately
 * reports two perfect chains that are nowhere near each other as a perfect
 * answer, so a complex is fitted ONCE over every chain together and each chain
 * is then scored in that shared frame - which is what `place` is for.
 */

// Top eigenvector of a symmetric 4x4 matrix by cyclic Jacobi (Horn's closed-form Kabsch).
// Unit quaternion -> proper SO(3) rotation with det(R) = +1, immune to rank-deficient clouds.
function topEigenvector4(a) {
  const m = a.map((row) => row.slice());
  const v = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  for (let sweep = 0; sweep < 50; sweep += 1) {
    let rotated = false;
    for (let p = 0; p < 4; p += 1) {
      for (let q = p + 1; q < 4; q += 1) {
        const mpq = m[p][q];
        const diff = m[q][q] - m[p][p];
        if (Math.abs(mpq) < 1e-300 || Math.abs(mpq) <= 1e-16 * Math.abs(diff)) continue;
        rotated = true;
        const theta = diff / (2 * mpq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.hypot(theta, 1));
        const c = 1 / Math.hypot(t, 1);
        const s = t * c;
        const tau = s / (1 + c);
        const h = t * mpq;
        m[p][p] -= h;
        m[q][q] += h;
        m[p][q] = 0;
        m[q][p] = 0;
        for (let k = 0; k < 4; k += 1) {
          if (k === p || k === q) continue;
          const mkp = m[k][p];
          const mkq = m[k][q];
          m[k][p] = m[p][k] = mkp - s * (mkq + tau * mkp);
          m[k][q] = m[q][k] = mkq + s * (mkp - tau * mkq);
        }
        for (let k = 0; k < 4; k += 1) {
          const vkp = v[k][p];
          const vkq = v[k][q];
          v[k][p] = vkp - s * (vkq + tau * vkp);
          v[k][q] = vkq + s * (vkp - tau * vkq);
        }
      }
    }
    if (!rotated) break;
  }
  let best = 0;
  for (let k = 1; k < 4; k += 1) if (m[k][k] > m[best][best]) best = k;
  const q = [v[0][best], v[1][best], v[2][best], v[3][best]];
  const norm = Math.hypot(...q);
  return norm > 0 ? q.map((val) => val / norm) : [1, 0, 0, 0];
}

function properRotation(covariance) {
  let scale = 0;
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) scale = Math.max(scale, Math.abs(covariance[i][j]));
  }
  if (!(scale > 0) || !Number.isFinite(scale)) {
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = covariance.map((row) => row.map((v) => v / scale));
  const [w, x, y, z] = topEigenvector4([
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ]);
  return [
    [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
  ];
}

export function superpose(model, truth) {
  const pairs = model.map((p, i) => [p, truth[i]]).filter(([a, b]) => a && b);
  const n = pairs.length;
  const d0 = Math.max(0.5, 1.24 * Math.cbrt(Math.max(n, 19) - 15) - 1.8);
  if (n === 0) {
    return { rmsd: Number.NaN, tm: Number.NaN, pairs: 0, deviations: [], place: (p) => [...p], d0 };
  }
  const centre = (which) => {
    const c = [0, 0, 0];
    for (const pair of pairs) for (let d = 0; d < 3; d += 1) c[d] += pair[which][d] / n;
    return c;
  };
  const cm = centre(0);
  const ct = centre(1);
  let maxM = 0;
  let maxT = 0;
  for (const [a, b] of pairs) {
    for (let d = 0; d < 3; d += 1) {
      maxM = Math.max(maxM, Math.abs(a[d] - cm[d]));
      maxT = Math.max(maxT, Math.abs(b[d] - ct[d]));
    }
  }
  const covariance = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  if (maxM > 0 && Number.isFinite(maxM) && maxT > 0 && Number.isFinite(maxT)) {
    for (const [a, b] of pairs) {
      for (let i = 0; i < 3; i += 1) {
        const ai = (a[i] - cm[i]) / maxM;
        for (let j = 0; j < 3; j += 1) covariance[i][j] += ai * ((b[j] - ct[j]) / maxT);
      }
    }
  }
  const rotation = properRotation(covariance);
  const place = (p) => {
    const dx = p[0] - cm[0];
    const dy = p[1] - cm[1];
    const dz = p[2] - cm[2];
    return [
      rotation[0][0] * dx + rotation[0][1] * dy + rotation[0][2] * dz + ct[0],
      rotation[1][0] * dx + rotation[1][1] * dy + rotation[1][2] * dz + ct[1],
      rotation[2][0] * dx + rotation[2][1] * dy + rotation[2][2] * dz + ct[2],
    ];
  };
  let tm = 0;
  let maxDev = 0;
  const deviations = [];
  for (const [a, b] of pairs) {
    const moved = place(a);
    const dx = moved[0] - b[0];
    const dy = moved[1] - b[1];
    const dz = moved[2] - b[2];
    const dev = Number.isNaN(dx) || Number.isNaN(dy) || Number.isNaN(dz)
      ? Number.NaN
      : Math.hypot(dx, dy, dz);
    deviations.push(dev);
    maxDev = Math.max(maxDev, dev);
    const ratio = dev / d0;
    tm += 1 / (1 + ratio * ratio);
  }
  let rmsd = 0;
  if (maxDev > 0 && Number.isFinite(maxDev)) {
    let scaledSq = 0;
    for (const dev of deviations) {
      const s = dev / maxDev;
      scaledSq += s * s;
    }
    rmsd = maxDev * Math.sqrt(scaledSq / n);
  } else if (!Number.isFinite(maxDev)) {
    rmsd = maxDev;
  }
  return { rmsd, tm: tm / n, pairs: n, deviations,
           // The fitted transform, so a caller can score SUBSETS of the same
           // pairing in this one frame - see the note above on complexes.
           place,
           d0 };
}

/**
 * RMSD and TM over a SLICE of an already-fitted pairing.
 *
 * `d0` is the whole complex's, deliberately: TM-score's length term is a
 * property of the target being scored, and re-deriving it per chain would make
 * a two-chain complex's per-chain numbers incomparable with its total.
 */
export function scoreSlice(model, truth, place, d0, from, count) {
  let squared = 0;
  let tm = 0;
  let n = 0;
  for (let at = from; at < from + count; at += 1) {
    const a = model[at];
    const b = truth[at];
    if (!a || !b) continue;
    const moved = place(a);
    const d2 = [0, 1, 2].reduce((s, i) => s + (moved[i] - b[i]) ** 2, 0);
    squared += d2;
    tm += 1 / (1 + d2 / (d0 * d0));
    n += 1;
  }
  return n === 0 ? null : { residues: n, rmsd: Math.sqrt(squared / n), tm: tm / n };
}

/**
 * The model's alpha carbons, one per token, in token order - `null` where a
 * token has no CA slot (a ligand, a nucleotide).
 *
 * 🔴 IT FINDS THE SLOT BY NAME AND THE NAME IS PACKED FOUR CHARACTERS TO A
 * TOKEN, offset by 32. Every caller that wanted a CA had written this loop
 * again; `fold-opendde.js` had it inline and the first complex scorer copied
 * it. A batch's dense slot count is `batch.dense` and it is NOT four - the
 * slot a CA lands in differs by residue.
 */
export function modelAlphaCarbons(batch, positions) {
  const out = [];
  for (let token = 0; token < batch.tokens; token += 1) {
    let slot = -1;
    for (let s = 0; s < batch.dense; s += 1) {
      const base = (token * batch.dense + s) * 4;
      const name = [0, 1, 2, 3].map((c) => {
        const v = batch.refAtomNameChars[base + c];
        return v > 0 ? String.fromCharCode(v + 32) : "";
      }).join("");
      if (name === "CA") { slot = s; break; }
    }
    out.push(slot < 0 ? null : [
      positions[(token * batch.dense + slot) * 3],
      positions[(token * batch.dense + slot) * 3 + 1],
      positions[(token * batch.dense + slot) * 3 + 2]]);
  }
  return out;
}

/**
 * Every relabelling of INTERCHANGEABLE chains, as arrays mapping a model chain
 * slot to the truth chain it should be scored against.
 *
 * 🔴 A HOMODIMER'S CHAINS ARE INTERCHANGEABLE AND A SCORE THAT IGNORES THAT IS
 * WRONG, NOT CONSERVATIVE. 5CAJ's A and B are the same 261-residue sequence, so
 * a perfect prediction with the two labels the other way round superposes as a
 * total failure - and the tool would report a placement defect that is not
 * there. AlphaFold 3 does this itself and calls it chain permutation alignment.
 *
 * 🔴 AND ONLY IDENTICAL SEQUENCES MAY SWAP. Permuting two DIFFERENT chains is
 * not a relabelling, it is a different answer, and taking the best over those
 * would let a scorer report a fold that put the wrong protein in the right
 * place as correct.
 *
 * @param {string[]} sequences one per chain, in model order
 * @param {{limit?: number}} [options] refuse above this many assignments
 * @returns {number[][]} each is `assignment[modelSlot] = truthSlot`; the first
 *   is always the identity, so a caller can report the unpermuted score beside
 *   the best one.
 */
export function chainAssignments(sequences, options = {}) {
  const limit = options.limit ?? 720;
  const groups = new Map();
  sequences.forEach((sequence, index) => {
    if (!groups.has(sequence)) groups.set(sequence, []);
    groups.get(sequence).push(index);
  });
  const permutationsOf = (items) => (items.length <= 1 ? [items]
    : items.flatMap((item, index) => permutationsOf(
      [...items.slice(0, index), ...items.slice(index + 1)]).map((rest) => [item, ...rest])));
  let assignments = [[]];
  for (const [, members] of groups) {
    const orders = permutationsOf(members);
    // 🔴 CHECKED AS IT GROWS, NOT AT THE END. Eight identical chains is 40,320
    // assignments and enumerating them to find out is the hang this refuses.
    if (assignments.length * orders.length > limit) {
      throw new Error(`${assignments.length * orders.length} chain permutations to try;`
        + ` this scorer enumerates them and refuses above ${limit}`);
    }
    assignments = assignments.flatMap((partial) => orders.map((order) => {
      const next = [...partial];
      members.forEach((slot, index) => { next[slot] = order[index]; });
      return next;
    }));
  }
  return assignments;
}
