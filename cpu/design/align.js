/**
 * align.js
 * --------
 * Put every cycle of a run in the same place, so the play bar shows the design
 * moving rather than the camera.
 *
 * 🔴 A FOLD HAS NO FRAME OF REFERENCE. Each cycle is an independent prediction,
 * so its coordinates sit wherever the model put them: played back, a design
 * tumbles through space and the thing that actually changed - a loop closing, a
 * helix straightening - is invisible underneath the tumbling.
 *
 * 🔴 ALIGNED ON THE TARGET, NOT ON EVERYTHING. The target is in every cycle and
 * nothing designed it, so holding it still is what makes the binder the only
 * thing that moves. Superposing the whole complex averages the two and the
 * target drifts to meet the binder, which is the opposite of what the viewer is
 * for. With no target - a monomer design - there is nothing to hold but itself,
 * and the whole chain is the reference.
 *
 * Pure: PDB strings in, a PDB string out. It is in `cpu/` because nothing here
 * touches a GPU or a DOM, and `test/design-align.test.js` holds it.
 */
import { superimposeCoords3D } from "../../shared/rfd4p/output.js";
import { coordinateAtoms, rewriteCoordinates } from "../../shared/heads/superpose-pdb.js";

/**
 * Polymer backbone anchors (`CA` for protein, `C4'` for nucleic acids), excluding HETATM records.
 *
 * 🔴 A LIGAND CAN HAVE AN ATOM CALLED CA (or C4' on a ribose cofactor like ATP/SAM). SAM's
 * methionine half does, so a small-molecule binder's "other chains" offered one alpha carbon -
 * the ligand's - and the refold was left unfitted, drawn in the fold's own frame beside a design
 * it matched to 0.5 A. HETATM records never hold a fit.
 */
function polymerAnchors(atoms, wanted) {
  const indices = [];
  for (let index = 0; index < atoms.names.length; index += 1) {
    if (atoms.hetero[index]) continue;
    const name = atoms.names[index];
    if ((name === "CA" || name === "C4'") && wanted(atoms.chains[index])) indices.push(index);
  }
  return indices;
}

function normalizeDesigned(designed) {
  if (designed == null) return [];
  return Array.isArray(designed) ? designed : [designed];
}

function sameAnchors(moving, movingIndices, fixed, fixedIndices) {
  if (movingIndices.length !== fixedIndices.length) return false;
  // Matches chain and anchor atom kind (CA vs C4') in order; residue numbers are
  // intentionally not required to match because refoldOverlay aligns 1-based
  // refolds onto crystal-numbered designs.
  for (let index = 0; index < movingIndices.length; index += 1) {
    const m = movingIndices[index];
    const f = fixedIndices[index];
    if (moving.chains[m] !== fixed.chains[f] || moving.names[m] !== fixed.names[f]) return false;
  }
  return true;
}

/**
 * Choose which polymer backbone anchors (`CA` / `C4'`) to fit `moving` onto `fixed` with.
 *
 * When `designed` is given and neither side has >= 3 non-designed polymer anchors — and the
 * non-designed target anchors still match between cycles (including empty on both sides for
 * monomers / ligand-only targets) — fall back to the designed chain(s) alone so viewer
 * alignment and `designedDrift` use the same set. Any mismatched or shrunk target stays in
 * target mode so both functions reject the broken frame rather than silently re-fitting.
 */
function selectFit(moving, fixed, designed) {
  const held = normalizeDesigned(designed);
  const onto = (chain) => !held.includes(chain);
  const movingTarget = polymerAnchors(moving, onto);
  const fixedTarget = polymerAnchors(fixed, onto);

  // 🔴 A MONOMER DESIGN HAS NOTHING ELSE TO HOLD, so it is fitted on itself.
  // That still removes the tumbling, which is the point; what it cannot do is
  // show the chain moving relative to something, because there is nothing.
  // 🔴 FEWER THAN THREE IS NOTHING TOO, not only zero: a fit on one or two atoms
  // is no fit, and the frame was then left as the fold made it.
  if (held.length > 0 && movingTarget.length < 3 && fixedTarget.length < 3
      && sameAnchors(moving, movingTarget, fixed, fixedTarget)) {
    const onDesigned = (chain) => held.includes(chain);
    return {
      mode: "designed",
      movingIndices: polymerAnchors(moving, onDesigned),
      fixedIndices: polymerAnchors(fixed, onDesigned),
    };
  }
  return { mode: "target", movingIndices: movingTarget, fixedIndices: fixedTarget };
}

function fitTransform(moving, fixed, movingIndices, fixedIndices) {
  const count = movingIndices.length;
  const movingCa = new Float32Array(count * 3);
  const fixedCa = new Float32Array(count * 3);
  for (let index = 0; index < count; index += 1) {
    const from = moving.points[movingIndices[index]];
    const to = fixed.points[fixedIndices[index]];
    movingCa[index * 3] = from[0];
    movingCa[index * 3 + 1] = from[1];
    movingCa[index * 3 + 2] = from[2];
    fixedCa[index * 3] = to[0];
    fixedCa[index * 3 + 1] = to[1];
    fixedCa[index * 3 + 2] = to[2];
  }
  return superimposeCoords3D(fixedCa, movingCa);
}

function applyTransform(point, { rotation, fixedCenter, mobileCenter }) {
  const x = point[0] - mobileCenter[0];
  const y = point[1] - mobileCenter[1];
  const z = point[2] - mobileCenter[2];
  return [
    rotation[0] * x + rotation[1] * y + rotation[2] * z + fixedCenter[0],
    rotation[3] * x + rotation[4] * y + rotation[5] * z + fixedCenter[1],
    rotation[6] * x + rotation[7] * y + rotation[8] * z + fixedCenter[2],
  ];
}

/**
 * `pdb` moved onto `reference`, by whichever chains they share besides `designed`.
 *
 * @param {string} pdb the cycle to move
 * @param {string} reference the cycle to move it onto - the first, normally
 * @param {string|string[]} [designed] the chain(s) being designed, which are NOT used to fit
 * @returns {string} the same PDB with every coordinate rewritten, or the input
 *   unchanged when there is nothing to fit on
 */
export function alignToReference(pdb, reference, designed) {
  const moving = coordinateAtoms(pdb);
  const fixed = coordinateAtoms(reference);
  const { movingIndices, fixedIndices } = selectFit(moving, fixed, designed);

  // 🔴 AND A FIT NEEDS THE SAME ATOMS ON BOTH SIDES. A cycle whose target lost a
  // residue would otherwise be fitted on a different set and land anywhere; the
  // frame is left where it is instead, which looks like a jump and IS one.
  if (movingIndices.length < 3 || !sameAnchors(moving, movingIndices, fixed, fixedIndices)) return pdb;

  const transform = fitTransform(moving, fixed, movingIndices, fixedIndices);

  // 🔴 EVERY ATOM MOVES, NOT ONLY THE ONES FITTED ON. The transform is found
  // from the target's alpha carbons and applied to the whole file - the binder
  // included, which is the half nobody fitted and the half worth watching.
  const moved = moving.points.map((point) => applyTransform(point, transform));

  return rewriteCoordinates(moving, moved);
}

/**
 * How far the designed chain moved between two cycles, IN THE TARGET'S FRAME: the C-alpha RMSD after
 * `alignToReference` has fitted everything but it - so a binder that kept its shape and slid round
 * its target counts the slide.
 *
 * 🔴 THE FIRST MEASURE SUPERPOSED THE BINDER ON ITSELF (2026-10-28), which measures its SHAPE only:
 * the viewer, fitted on the target, showed a binder wandering across its target while the Moved
 * column read 1-2 A. A monomer has nothing else to fit on and is measured on itself, as the viewer
 * fits it.
 *
 * @param {string} previous the cycle before
 * @param {string} pdb this cycle
 * @param {string|string[]} designed the designed chain(s)
 * @returns {number} angstroms
 */
export function designedDrift(previous, pdb, designed) {
  const moving = coordinateAtoms(pdb);
  const fixed = coordinateAtoms(previous);
  const held = normalizeDesigned(designed);
  if (held.length === 0) {
    throw new Error("designedDrift requires at least one designed chain");
  }
  const label = held.join(",");
  const onDesigned = (chain) => held.includes(chain);
  const a = polymerAnchors(moving, onDesigned);
  const b = polymerAnchors(fixed, onDesigned);
  if (a.length !== b.length || a.length === 0) {
    throw new Error(`chain ${label} has ${b.length} residues in the cycle before and ${a.length} in this one`);
  }
  if (!sameAnchors(moving, a, fixed, b)) {
    throw new Error(`designed chains ${label} do not match between cycles`);
  }
  const { mode, movingIndices, fixedIndices } = selectFit(moving, fixed, held);
  if (mode === "designed") {
    if (a.length < 3) {
      throw new Error(`chain ${label} has fewer than 3 residues to align (${a.length})`);
    }
    // ...a monomer (or matching <3-anchor target): on itself, as alignToReference fits it
    return fitTransform(moving, fixed, a, b).rmsd;
  }
  if (movingIndices.length !== fixedIndices.length) {
    throw new Error(`target has ${fixedIndices.length} residues in the cycle before and ${movingIndices.length} in this one`);
  }
  if (!sameAnchors(moving, movingIndices, fixed, fixedIndices)) {
    throw new Error("target chains do not match between cycles");
  }
  const transform = fitTransform(moving, fixed, movingIndices, fixedIndices);
  let sum = 0;
  for (let k = 0; k < a.length; k += 1) {
    const p = applyTransform(moving.points[a[k]], transform);
    const q = fixed.points[b[k]];
    sum += (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
  }
  return Math.sqrt(sum / a.length);
}
