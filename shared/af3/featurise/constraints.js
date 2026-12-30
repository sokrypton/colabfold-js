/**
 * Pocket and contact constraints as the two families trained on them read them: boltz2's contact conditioning and
 * chai-1's two distance restraints. af3-any-model's `constraints` input (docs/input.md there, model_features.py
 * _boltz2_constraints and _chai1_constraints), built on the FINISHED batch - after every featurisation rewrite - from
 * each token's chain, residue and atom names, as af3-any-model's `_constraint_tokens` reads its token-atom layout.
 *
 * A constraint here is RESOLVED: its chains are asym numbers in the featuriser's order (polymer chains first, then
 * each ligand, from 0 - the numbering `bondedAtomPairs` already reaches featuriseProtein in), not the job's letters.
 *
 *   { kind: "pocket", binder: <asym>, contacts: [{asym, residue, atom?}, ...], maxDistance }
 *   { kind: "contact", token1: {asym, residue, atom?}, token2: {...}, maxDistance }
 *
 * 🔴 NOTHING IS DROPPED. chai-lab logs a restraint it cannot place and then drops EVERY restraint of the job; boltz
 * raises. Both raise here, as af3-any-model does, with the constraint's index.
 */

/** boltz's contact classes (featurizerv2.py), the one-hot's order. */
export const CONTACT_CLASSES = Object.freeze({
  UNSPECIFIED: 0, UNSELECTED: 1, "POCKET>BINDER": 2, "BINDER>POCKET": 3, CONTACT: 4,
});

/** Which families read constraints, and as what. */
export const CONSTRAINT_FAMILIES = Object.freeze({ boltz2: "boltz2", chai1: "chai1" });

const PROTEIN_LETTERS = "ARNDCQEGHILKMFPSTWYVX";
const MAX_F32 = 3.4028234663852886e38;

/** True when `d` is a finite positive number representable without underflow or overflow in float32. */
function isValidFloat32Distance(d) {
  return typeof d === "number" && Number.isFinite(d) && d > 0 && d <= MAX_F32 && Math.fround(d) > 0;
}

/**
 * Per token: [asym (0-based), residue, exact ligand atom ID or ""]; asym -1 for padding. A ligand token is named by
 * the full CCD atom ID its span records (af3-any-model model_features.py reads the layout's): decoding the four model
 * characters collapses distinct IDs - lower case, and names past four characters (colabfold-cpp bc6eee3).
 */
function constraintTokens(batch) {
  const tokens = batch.asymId.length;
  if (batch.tokens !== undefined && batch.tokens !== tokens) {
    throw new Error(`constraintTokens: batch.tokens (${batch.tokens}) does not match asymId length (${tokens})`);
  }
  if (batch.residueIndex.length !== tokens) {
    throw new Error(`constraintTokens: residueIndex length (${batch.residueIndex.length}) does not match asymId length (${tokens})`);
  }
  if (tokens > 0 ? (batch.refMask.length === 0 || batch.refMask.length % tokens !== 0) : batch.refMask.length !== 0) {
    throw new Error(`constraintTokens: refMask length (${batch.refMask.length}) does not match token count (${tokens})`);
  }
  const dense = tokens === 0 ? 0 : batch.refMask.length / tokens;
  if (batch.dense !== undefined && tokens > 0 && batch.dense !== dense) {
    throw new Error(`constraintTokens: refMask stride (${dense}) does not match batch.dense (${batch.dense})`);
  }
  const out = [];
  for (let t = 0; t < tokens; t += 1) {
    let live = false;
    for (let slot = 0; slot < dense; slot += 1) {
      const m = batch.refMask[t * dense + slot];
      if (typeof m !== "number" || !Number.isFinite(m)) {
        throw new Error(`constraintTokens: refMask[${t * dense + slot}] (${m}) must be a finite number`);
      }
      if (m !== 0) live = true;
    }
    const rawAsym = batch.asymId[t];
    if (live && (!Number.isInteger(rawAsym) || rawAsym < 1)) {
      throw new Error(`constraintTokens: live token ${t} has invalid asymId (${rawAsym})`);
    }
    const asym = live ? rawAsym - 1 : -1;
    const residue = batch.residueIndex[t];
    if (live && !Number.isInteger(residue)) {
      throw new Error(`constraintTokens: live token ${t} has invalid residueIndex (${residue})`);
    }
    out.push([asym, residue, ""]);
  }
  const nPoly = polymerChains(batch);
  const ligandOwned = new Uint8Array(tokens);
  if (batch.ligandSpans !== undefined && batch.ligandSpans !== null && !Array.isArray(batch.ligandSpans)) {
    throw new Error("constraintTokens: ligandSpans must be an array");
  }
  for (const span of batch.ligandSpans ?? []) {
    if (!span || typeof span !== "object") {
      throw new Error("constraintTokens: ligandSpan must be an object");
    }
    const hasNames = span.atomNames !== undefined;
    const names = hasNames ? span.atomNames : [];
    if (!Array.isArray(names)) {
      throw new Error("constraintTokens: ligandSpan atomNames must be an array");
    }
    if (!Number.isInteger(span.from) || span.from < 0) {
      throw new Error(`constraintTokens: ligandSpan from (${span.from}) must be a non-negative integer`);
    }
    const hasCount = span.count !== undefined;
    if (hasCount && (!Number.isInteger(span.count) || span.count < 0)) {
      throw new Error(`constraintTokens: ligandSpan count (${span.count}) must be a non-negative integer`);
    }
    const extent = hasCount ? span.count : names.length;
    if (span.from + extent > tokens) {
      throw new Error(`constraintTokens: ligandSpan [${span.from}, ${span.from + extent}) out of range [0, ${tokens})`);
    }
    if (hasCount && hasNames && names.length !== span.count) {
      throw new Error(`constraintTokens: ligandSpan atomNames length (${names.length}) does not match count (${span.count})`);
    }
    if (!hasNames && extent > 1) {
      throw new Error(`constraintTokens: multi-token ligandSpan (count ${extent}) is missing atomNames`);
    }
    for (let k = 0; k < names.length; k += 1) {
      if (!(k in names) || typeof names[k] !== "string" || names[k] === "") {
        throw new Error(`constraintTokens: ligandSpan atomNames[${k}] must be a non-empty string`);
      }
    }
    if (extent > 0) {
      const [spanAsym, spanRes] = out[span.from];
      if (spanAsym < nPoly) {
        throw new Error(`constraintTokens: ligandSpan at token ${span.from} does not target a live ligand chain`);
      }
      for (let k = 0; k < extent; k += 1) {
        const t = span.from + k;
        if (ligandOwned[t]) {
          throw new Error(`constraintTokens: overlapping ligandSpan at token ${t}`);
        }
        if (out[t][0] !== spanAsym || out[t][1] !== spanRes) {
          throw new Error(`constraintTokens: ligandSpan token ${t} crosses chain or residue boundary`);
        }
        ligandOwned[t] = 1;
      }
      for (let k = 0; k < names.length; k += 1) out[span.from + k][2] = names[k];
    }
  }
  return out;
}

const polymerChains = (batch) => (batch.chains ?? batch.chainLengths).length;
const describe = (end) => `[${end.asym}, ${end.residue}${end.atom === undefined ? "" : `, ${end.atom}`}]`;

function binderTokens(tokens, binder, where) {
  const hit = [];
  if (Number.isInteger(binder) && binder >= 0) {
    tokens.forEach(([asym], t) => { if (asym === binder) hit.push(t); });
  }
  if (hit.length === 0) throw new Error(`${where} pocket: binder chain ${binder} has no token`);
  return hit;
}

/** boltz's token_spec_to_ids: a polymer residue is every token of it, a ligand atom its one token. */
function boltzTokens(tokens, batch, end, where) {
  if (!end || typeof end !== "object") throw new Error(`${where}: missing token endpoint`);
  if (!Number.isInteger(end.asym) || end.asym < 0) {
    throw new Error(`${where} ${describe(end)} names no token of the input`);
  }
  const ligand = end.asym >= polymerChains(batch);
  const hasAtom = end.atom !== undefined && end.atom !== null && end.atom !== "";
  if (ligand && !hasAtom) throw new Error(`${where} ${describe(end)}: a ligand token is named by its atom`);
  if (!ligand && hasAtom) {
    throw new Error(`${where} ${describe(end)}: boltz2 conditions polymer residues, not atoms`);
  }
  const hit = [];
  tokens.forEach(([asym, residue, atom], t) => {
    if (asym === end.asym && residue === end.residue && (!ligand || atom === end.atom)) hit.push(t);
  });
  if (hit.length === 0) throw new Error(`${where} ${describe(end)} names no token of the input`);
  if (ligand && hit.length > 1) {
    throw new Error(`${where} ${describe(end)}: ambiguous ligand atom matches multiple tokens`);
  }
  return hit;
}

function checkCommon(constraint, where) {
  const d = constraint.maxDistance;
  // (written as float32: past its largest, or underflowing to 0, a bound becomes inf or 0 - colabfold-cpp constraints.h)
  if (!isValidFloat32Distance(d)) {
    throw new Error(`${where}: maxDistance must be a finite positive number of Angstrom a float32 holds`);
  }
  if (constraint.force === true) {
    throw new Error(`${where}: force (steering the sampler toward the constraint) is not implemented;`
      + " drop it to condition the network only");
  }
}

/**
 * boltz-2's contact_conditioning and contact_threshold (featurizerv2.py process_token_features, inference branch):
 * every pair UNSELECTED; a pocket marks [binder, pocket] BINDER>POCKET and [pocket, binder] POCKET>BINDER at its
 * distance, for every token of each pocket residue; then a contact marks CONTACT both ways between the FIRST token
 * each end names. Later writes win. All UNSELECTED becomes all UNSPECIFIED. Padded rows/columns carry -1 and 0
 * (af3-any-model model_features.py).
 */
function boltz2Features(batch, constraints) {
  const tokens = constraintTokens(batch);
  const n = tokens.length;
  const classes = new Int32Array(n * n).fill(CONTACT_CLASSES.UNSELECTED);
  const threshold = new Float32Array(n * n);
  const set = (i, j, cls, d) => { classes[i * n + j] = cls; threshold[i * n + j] = d; };
  const pockets = [];
  const contacts = [];
  for (let k = 0; k < constraints.length; k += 1) {
    const c = constraints[k];
    if (c.kind === "pocket") pockets.push([k, c]);
    else if (c.kind === "contact") contacts.push([k, c]);
  }
  for (const [k, c] of pockets) {
    const binder = binderTokens(tokens, c.binder, `constraints[${k}]`);
    for (const end of c.contacts) {
      for (const t of boltzTokens(tokens, batch, end, `constraints[${k}] pocket`)) {
        for (const b of binder) {
          set(b, t, CONTACT_CLASSES["BINDER>POCKET"], c.maxDistance);
          set(t, b, CONTACT_CLASSES["POCKET>BINDER"], c.maxDistance);
        }
      }
    }
  }
  for (const [k, c] of contacts) {
    const i = boltzTokens(tokens, batch, c.token1, `constraints[${k}] token1`)[0];
    const j = boltzTokens(tokens, batch, c.token2, `constraints[${k}] token2`)[0];
    set(i, j, CONTACT_CLASSES.CONTACT, c.maxDistance);
    set(j, i, CONTACT_CLASSES.CONTACT, c.maxDistance);
  }
  if (classes.every((cls) => cls === CONTACT_CLASSES.UNSELECTED)) classes.fill(CONTACT_CLASSES.UNSPECIFIED);
  const padded = [];
  for (let i = 0; i < n; i += 1) if (tokens[i][0] < 0) padded.push(i);
  for (const p of padded) {
    for (let j = 0; j < n; j += 1) {
      set(p, j, -1, 0);
      set(j, p, -1, 0);
    }
  }
  return { contactConditioning: classes, contactThreshold: threshold };
}

/**
 * chai-1's TokenDistanceRestraint and TokenPairPocketRestraint (generators/token_dist_restraint.py,
 * token_pair_pocket_restraint.py): distances, -1 where none. A contact sets [token1, token2] only - NOT symmetric -,
 * a pocket [pocket residue, every token of the binder chain]. Each end a standard protein residue of exactly one
 * token; a ligand only as a pocket's binder.
 */
function chai1Features(batch, constraints) {
  const tokens = constraintTokens(batch);
  const n = tokens.length;
  const kinds = batch.chainKinds ?? [];
  const sequences = batch.chains ?? [];
  const residue = (end, where) => {
    if (!end || typeof end !== "object") throw new Error(`${where}: missing token endpoint`);
    if (end.atom !== undefined && end.atom !== null && end.atom !== "") {
      throw new Error(`${where} ${describe(end)}: chai1 conditions residues, not atoms`);
    }
    if (!Number.isInteger(end.asym) || end.asym < 0 || end.asym >= polymerChains(batch)
        || (kinds[end.asym] ?? "protein") !== "protein") {
      throw new Error(`${where} ${describe(end)}: chai1 restrains protein residues only (a ligand only as a binder)`);
    }
    if (!Number.isInteger(end.residue) || end.residue < 1) {
      throw new Error(`${where} ${describe(end)}: chai1 restrains standard residues only`);
    }
    const letter = (sequences[end.asym] ?? "")[end.residue - 1];
    if (letter === undefined || !PROTEIN_LETTERS.includes(letter)) {
      throw new Error(`${where} ${describe(end)}: chai1 restrains standard residues only`);
    }
    const hit = [];
    tokens.forEach(([asym, res], t) => { if (asym === end.asym && res === end.residue) hit.push(t); });
    if (hit.length !== 1) {
      throw new Error(`${where} ${describe(end)}: chai1 wants a residue of exactly one token, found ${hit.length}`);
    }
    return hit[0];
  };
  const contact = new Float32Array(n * n).fill(-1);
  const pocket = new Float32Array(n * n).fill(-1);
  for (let k = 0; k < constraints.length; k += 1) {
    const c = constraints[k];
    if (c.kind === "contact") {
      const i = residue(c.token1, `constraints[${k}] token1`);
      const j = residue(c.token2, `constraints[${k}] token2`);
      contact[i * n + j] = c.maxDistance;
    } else {
      const binder = binderTokens(tokens, c.binder, `constraints[${k}]`);
      for (const end of c.contacts) {
        const t = residue(end, `constraints[${k}] pocket`);
        for (const b of binder) pocket[t * n + b] = c.maxDistance;
      }
    }
  }
  return { tokenDistanceRestraint: contact, tokenPairPocketRestraint: pocket };
}

/**
 * The constraint features `family` reads, written onto `batch`. A family that was not trained on constraints
 * refuses them rather than folding as if there were none.
 *
 * @param {object} batch featuriseProtein's batch
 * @param {Array} constraints resolved constraints (see the header)
 * @param {?string} family a CONSTRAINT_FAMILIES value, or null for a model trained with neither
 * @param {string} [model] the model's name, for the refusal
 */
export function applyConstraints(batch, constraints, family, model = "this model") {
  if (constraints === undefined || constraints === null) return batch;
  if (!Array.isArray(constraints)) {
    throw new Error("constraints: expected an array of constraint objects");
  }
  if (constraints.length === 0) return batch;
  if (family !== "boltz2" && family !== "chai1") {
    throw new Error(`${model} was not trained with pocket or contact conditioning and cannot honour the job's`
      + " constraints; boltz2 and chai1 take pocket and contact constraints");
  }
  for (let k = 0; k < constraints.length; k += 1) {
    const c = constraints[k];
    if (!c || typeof c !== "object") throw new Error(`constraints[${k}]: expected constraint object`);
    if (c.kind !== "pocket" && c.kind !== "contact") throw new Error(`constraints[${k}]: kind ${c.kind}`);
    checkCommon(c, `constraints[${k}]`);
    if (c.kind === "pocket" && (!Array.isArray(c.contacts) || c.contacts.length === 0)) {
      throw new Error(`constraints[${k}]: a pocket needs at least one contact residue`);
    }
  }
  Object.assign(batch, family === "boltz2" ? boltz2Features(batch, constraints) : chai1Features(batch, constraints));
  return batch;
}

/**
 * The per-pair term a constraint adds, as a small table and an index into it: every pair's term depends only on its
 * (class, distance) - boltz2 - or (contact distance, pocket distance) - chai-1 -, so the distinct ones are a handful
 * of vectors and the device adds `table[index[pair]]`. Built on the host from the site's own weights; a 128-wide
 * linear over a few rows, which no profile here would see.
 *
 * boltz2 (af3-any-model evoformer.boltz2_contact_conditioning): UNSPECIFIED and UNSELECTED bypass the encoder for a
 * learned constant each; a restraint class runs it, `encoder([onehot(class - 2), tn, cos(2 pi (tn W_f + b_f))])` with
 * tn = (d - 4) / 16. The term REPLACES the unspecified constant every boltz2 pair carries today, so the table's
 * entries are whole terms, not differences.
 *
 * @param {Int32Array} classes n x n
 * @param {Float32Array} threshold n x n
 * @param {{fourierWeights, fourierBias, encoderWeights, encoderBias, unspecified, unselected}} w one site's weights:
 *   fourier (1, C) and (C), encoder (3 + 1 + C, C) row-major [in][out] and (C), the two constants (C)
 * @returns {{index: Float32Array, table: Float32Array, entries: number}}
 */
function checkFiniteNumbers(values, where) {
  if (!values || typeof values.length !== "number") {
    throw new Error(`${where}: expected a numeric array`);
  }
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i];
    if (!(i in values) || typeof v !== "number" || !Number.isFinite(v)) {
      throw new Error(`${where}[${i}] (${v}) must be a finite number`);
    }
  }
}

export function boltz2ContactTable(classes, threshold, w) {
  if (!w || typeof w !== "object" || !w.unspecified || typeof w.unspecified.length !== "number") {
    throw new Error("boltz2ContactTable: missing contact conditioning weights");
  }
  const C = w.unspecified.length;
  if (!Number.isInteger(C) || C <= 0) {
    throw new Error(`boltz2ContactTable: channel width C (${C}) must be a positive integer`);
  }
  if (!w.unselected || w.unselected.length !== C) {
    throw new Error(`boltz2ContactTable: unselected length (${w.unselected?.length}) != ${C}`);
  }
  if (!w.fourierWeights || !w.fourierBias || !w.encoderBias
      || w.fourierWeights.length !== C || w.fourierBias.length !== C || w.encoderBias.length !== C) {
    throw new Error(`boltz2ContactTable: Fourier/encoder bias length mismatch for C=${C}`);
  }
  if (!w.encoderWeights || w.encoderWeights.length !== (4 + C) * C) {
    throw new Error(`boltz2ContactTable: encoderWeights length (${w.encoderWeights?.length}) != ${(4 + C) * C}`);
  }
  checkFiniteNumbers(w.unspecified, "boltz2ContactTable: unspecified");
  checkFiniteNumbers(w.unselected, "boltz2ContactTable: unselected");
  checkFiniteNumbers(w.fourierWeights, "boltz2ContactTable: fourierWeights");
  checkFiniteNumbers(w.fourierBias, "boltz2ContactTable: fourierBias");
  checkFiniteNumbers(w.encoderBias, "boltz2ContactTable: encoderBias");
  checkFiniteNumbers(w.encoderWeights, "boltz2ContactTable: encoderWeights");
  const side = Math.round(Math.sqrt(classes.length));
  if (side * side !== classes.length) {
    throw new Error(`boltz2ContactTable: classes length (${classes.length}) must be a square n*n pair plane`);
  }
  if (threshold !== undefined && threshold !== null && threshold.length !== classes.length) {
    throw new Error(`boltz2ContactTable: threshold length (${threshold.length}) != classes length (${classes.length})`);
  }
  const keys = new Map();
  const index = new Float32Array(classes.length);
  const rows = [];
  for (let p = 0; p < classes.length; p += 1) {
    const cls = classes[p];
    if (!Number.isInteger(cls) || cls < -1 || cls > CONTACT_CLASSES.CONTACT) {
      throw new Error(`boltz2ContactTable: unexpected contact class ${cls}`);
    }
    let d = 0;
    if (cls >= 2) {
      if (!threshold) {
        throw new Error(`boltz2ContactTable: missing threshold plane for active contact class ${cls}`);
      }
      d = threshold[p];
      if (!isValidFloat32Distance(d)) {
        throw new Error(`boltz2ContactTable: active contact threshold must be a finite positive float32 (${d})`);
      }
    }
    const key = `${cls}:${d}`;
    let at = keys.get(key);
    if (at === undefined) { at = rows.length; keys.set(key, at); rows.push([cls, d]); }
    index[p] = at;
  }
  const table = new Float32Array(rows.length * C);
  rows.forEach(([cls, d], r) => {
    const out = table.subarray(r * C, (r + 1) * C);
    if (cls < 0) return;                                          // padding: a zero one-hot, no term
    if (cls === CONTACT_CLASSES.UNSPECIFIED) { out.set(w.unspecified); return; }
    if (cls === CONTACT_CLASSES.UNSELECTED) { out.set(w.unselected); return; }
    const tn = (d - 4) / 16;
    const x = new Float64Array(3 + 1 + C);
    x[cls - 2] = 1;
    x[3] = tn;
    for (let k = 0; k < C; k += 1) x[4 + k] = Math.cos(2 * Math.PI * (tn * w.fourierWeights[k] + w.fourierBias[k]));
    for (let c = 0; c < C; c += 1) {
      let sum = w.encoderBias[c];
      for (let k = 0; k < x.length; k += 1) if (x[k] !== 0) sum += x[k] * w.encoderWeights[k * C + c];
      out[c] = sum;
    }
  });
  return { index, table, entries: rows.length };
}

/**
 * chai-1's restraint columns (af3-any-model evoformer.chai1_restraint_feature) through `chai1_restraint_trunk`
 * (14, C): each restraint an RBF over 6 radii, exp(-min(((r - d) / sigma)^2, 16)) zeroed where it clamps, times
 * (1 - mask), then the mask column minus its no-restraint value - so a pair with neither restraint adds exactly zero
 * and is table row 0. Contact radii 6..30 A, pocket 6..20 A; sigma the spacing.
 *
 * @param {Float32Array} contact n x n, -1 where none
 * @param {Float32Array} pocket n x n, -1 where none
 * @param {Float32Array} weights (14, C) row-major
 */
export function chai1RestraintTable(contact, pocket, weights) {
  if (contact.length !== pocket.length) {
    throw new Error(`chai1RestraintTable: contact (${contact.length}) and pocket (${pocket.length}) length mismatch`);
  }
  const side = Math.round(Math.sqrt(contact.length));
  if (side * side !== contact.length) {
    throw new Error(`chai1RestraintTable: restraint length (${contact.length}) must be a square n*n pair plane`);
  }
  if (!weights || typeof weights.length !== "number" || weights.length === 0 || weights.length % 14 !== 0) {
    throw new Error(`chai1RestraintTable: weights length (${weights?.length}) must be a positive multiple of 14`);
  }
  checkFiniteNumbers(weights, "chai1RestraintTable: weights");
  const C = weights.length / 14;
  const rbf = (d, lo, hi) => {
    const out = new Float64Array(7);
    if (d === -1) return out;                                     // mask 1: rbf zeroed, mask column 1 - 1 = 0
    const sigma = (hi - lo) / 5;
    for (let k = 0; k < 6; k += 1) {
      const x = Math.min(((lo + k * sigma - d) / sigma) ** 2, 16);
      out[k] = x === 16 ? 0 : Math.exp(-x);
    }
    out[6] = -1;                                                  // mask 0, minus the no-restraint 1
    return out;
  };
  const keys = new Map([["-1:-1", 0]]);
  const rows = [[-1, -1]];
  const index = new Float32Array(contact.length);
  for (let p = 0; p < contact.length; p += 1) {
    const dc = contact[p];
    const dp = pocket[p];
    if ((dc !== -1 && !isValidFloat32Distance(dc)) || (dp !== -1 && !isValidFloat32Distance(dp))) {
      throw new Error(`chai1RestraintTable: restraint distances must be -1 or finite positive float32 (${dc}, ${dp})`);
    }
    const key = `${dc}:${dp}`;
    let at = keys.get(key);
    if (at === undefined) { at = rows.length; keys.set(key, at); rows.push([dc, dp]); }
    index[p] = at;
  }
  const table = new Float32Array(rows.length * C);
  rows.forEach(([dc, dp], r) => {
    if (r === 0) return;
    const f = [...rbf(dc, 6, 30), ...rbf(dp, 6, 20)];
    for (let c = 0; c < C; c += 1) {
      let sum = 0;
      for (let k = 0; k < 14; k += 1) sum += f[k] * weights[k * C + c];
      table[r * C + c] = sum;
    }
  });
  return { index, table, entries: rows.length };
}
