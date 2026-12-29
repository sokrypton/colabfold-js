/**
 * Head-to-tail cyclic chains: colabfold-jax's cyclic_period (model_features.py), each token its chain's period.
 *
 * A cyclic chain's relative-position offset i - j wraps modulo its period before clipping,
 *   d - p * round(d / p)   (p of token j, round half to even - jnp.round, torch.round),
 * so its termini read as neighbours. The period is the chain's RESIDUE count (its distinct residue indices), not
 * its token count: an atomised residue is many tokens at one index. 0 is "not cyclic", and a batch with no cyclic
 * chain carries no period at all. colabfold-cpp featurise/cyclic.h is the twin, byte for byte.
 */

/**
 * @param {ArrayLike<number>} chainOfToken each token's polymer chain (0-based, chains' order), or -1
 * @param {ArrayLike<number>} residueIndex
 * @param {boolean[]|undefined} cyclic one a polymer chain
 * @returns {Int32Array|null} null when nothing is cyclic
 */
export function cyclicPeriods(chainOfToken, residueIndex, cyclic) {
  if (!cyclic?.includes(true)) return null;
  const residues = cyclic.map(() => new Set());
  for (let t = 0; t < chainOfToken.length; t += 1) {
    const c = chainOfToken[t];
    if (c >= 0 && c < cyclic.length && cyclic[c]) residues[c].add(residueIndex[t]);
  }
  const period = new Int32Array(chainOfToken.length);
  for (let t = 0; t < chainOfToken.length; t += 1) {
    const c = chainOfToken[t];
    if (c >= 0 && c < cyclic.length && cyclic[c]) period[t] = residues[c].size;
  }
  return period;
}

/** Round half to even, as jnp.round and C's nearbyint. */
function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** The wrapped offset of one pair (the kernels write the same expression). */
export function cyclicOffset(d, period) {
  return period > 0 ? d - period * roundHalfEven(d / period) : d;
}

/** True when a feature set carries a cyclic chain (a period above zero somewhere). */
export function hasCyclic(period) {
  if (period === undefined || period === null) return false;
  for (let t = 0; t < period.length; t += 1) if (period[t] > 0) return true;
  return false;
}

// The kernels' form, in integers: round half to even of d / p as floor division and a remainder, on |d| (half to even
// is symmetric), so no shading language's division of a negative or f32 rounding at an exact half can differ from jax.
const WRAP_WGSL = `
// a head-to-tail cyclic chain's residue offset, wrapped at its period p (colabfold-jax: d - p * round(d / p), round
// half to even) - shared/af3/featurise/cyclic.js
fn cyclic_wrap(d: i32, p: i32) -> i32 {
  if (p <= 0) { return d; }
  let a = abs(d);
  var q = a / p;
  let r = a - q * p;
  if (2 * r > p || (2 * r == p && (q & 1) == 1)) { q = q + 1; }
  return select(-(a - q * p), a - q * p, d >= 0);
}`;
const WRAP_GLSL = `
// a head-to-tail cyclic chain's residue offset, wrapped at its period p (colabfold-jax: d - p * round(d / p), round
// half to even) - shared/af3/featurise/cyclic.js
int cyclicWrap(int d, int p) {
  if (p <= 0) return d;
  int a = abs(d);
  int q = a / p;
  int r = a - q * p;
  if (2 * r > p || (2 * r == p && (q - 2 * (q / 2)) == 1)) q += 1;
  int w = a - q * p;
  return d >= 0 ? w : -w;
}`;

/** `source` with every `find` wrapped as cyclic_wrap(find, period) and the helpers put after `anchor`. */
function wrapSource(source, anchor, finds, wrapOf, helpers) {
  if (!source.includes(anchor)) throw new Error(`cyclic: the kernel no longer has ${anchor}`);
  let out = source;
  for (const find of finds) {
    if (!out.includes(find)) throw new Error(`cyclic: the kernel no longer computes ${find}`);
    out = out.split(find).join(wrapOf(find));
  }
  return out.replace(anchor, `${anchor}\n${helpers}`);
}

/**
 * A WGSL kernel's relative encoding made to wrap: each `find` (a residue offset of tokens i and j) wrapped at the
 * period `periodOf` reads for token j, `periodFn` (the period accessor) and the wrap put after `anchor`. Only a fold
 * with a cyclic chain compiles this, so every other fold keeps its exact source.
 */
export function wgslWithCyclic(source, { anchor, finds, period, periodFn = "" }) {
  return wrapSource(source, anchor, finds, (find) => `cyclic_wrap(${find}, ${period})`, `${periodFn}${WRAP_WGSL}`);
}

/** The GLSL twin of wgslWithCyclic. */
export function glslWithCyclic(source, { anchor, finds, period, periodFn = "" }) {
  return wrapSource(source, anchor, finds, (find) => `cyclicWrap(${find}, ${period})`, `${periodFn}${WRAP_GLSL}`);
}
