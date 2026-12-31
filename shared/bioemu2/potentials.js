/**
 * BioEmu2's steering potentials: energies and their gradients, on the host.
 *
 * A transcription of af3-any-model's network/bioemu2_steering.py energy() and
 * its parameter schedules (bioemu2 @7846769's potentials.get_default_potentials
 * and denoising/steering), with the GRADIENT written out by hand where JAX
 * takes jax.grad - the samplers in sampler.js descend it. Held to that port's
 * own energies and jax.grad by tools/check-bioemu2-potentials.js.
 *
 * Coordinates are one particle at a time, Float64Array(nPad * 3), angstrom.
 * `tables` is steeringTables() then hostTables() for the active specs.
 */
import { froundChecked, geometryBounds, snapshotRefRow, typedArrayMeta } from "./steering-tables.js";

export const SIGMA_DATA = 16.0;
export const SIGMA_MIN = 0.0004;
export const SIGMA_MAX = 160.0;
export const RHO = 7;

const INT32_MAX = 0x7fffffff;
const fmtVal = (v) => {
  try {
    return String(v);
  } catch {
    try {
      return Object.prototype.toString.call(v);
    } catch {
      return `<${typeof v}>`;
    }
  }
};
const hasOwnEnum = (obj, key) => Object.prototype.propertyIsEnumerable.call(obj, key);
const defineOwn = (obj, key, value) => Object.defineProperty(obj, key, {
  value,
  enumerable: true,
  writable: true,
  configurable: true,
});
const isPlainMapping = (v) => {
  if (v === null || typeof v !== "object" || Array.isArray(v)) return false;
  const proto = Object.getPrototypeOf(v);
  return proto === Object.prototype || proto === null;
};
const denseArray = (arr, what) => {
  const len = arr.length;
  if (typeof len !== "number" || !Number.isInteger(len) || len < 0 || len > 0xffffffff) {
    throw new Error(`${what} must have a valid length`);
  }
  const out = new Array(len);
  for (let i = 0; i < len; i += 1) {
    if (!Object.hasOwn(arr, i)) throw new Error(`${what} must not be sparse`);
    defineOwn(out, i, arr[i]);
  }
  if (arr.length !== len) throw new Error(`${what} length changed during read`);
  return out;
};
const finiteNumber = (v, what) => {
  if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`${what} must be a finite number`);
  return v;
};

const ldexp2 = (m, e) => {
  if (m === 0) return 0;
  let val = m;
  let exp = e;
  while (exp > 1023) {
    val *= 2 ** 1023;
    exp -= 1023;
    if (!Number.isFinite(val)) return val;
  }
  while (exp < -1022) {
    val *= 2 ** -1022;
    exp += 1022;
    if (val === 0) return 0;
  }
  return val * (2 ** exp);
};

const F64_BUF = new ArrayBuffer(8);
const F64_VIEW = new Float64Array(F64_BUF);
const U64_VIEW = new BigUint64Array(F64_BUF);
const LN2_640 = 0xb17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2be7b876206debac98559552fb4afa1b10ed2eae35c138214427573b291169b8253e96ca16224ae8c51acbda11317c387fn;
const floatToExact = (x) => {
  if (x === 0) return [0n, 0];
  F64_VIEW[0] = x;
  const bits = U64_VIEW[0];
  const sign = (bits >> 63n) ? -1n : 1n;
  const expBits = Number((bits >> 52n) & 0x7ffn);
  const frac = bits & 0xfffffffffffffn;
  if (expBits === 0) return [sign * frac, -1074];
  return [sign * (0x10000000000000n | frac), expBits - 1075];
};
const bigBitLen = (n) => {
  if (n === 0n) return 0;
  const hex = n.toString(16);
  const top = parseInt(hex[0], 16);
  return (hex.length - 1) * 4 + (32 - Math.clz32(top));
};
const exactRatioToFloat = (num, den, eScale) => {
  if (num === 0n) return 0;
  if (den < 0n) {
    num = -num;
    den = -den;
  }
  const neg = num < 0n;
  const aNum = neg ? -num : num;
  let k = bigBitLen(aNum) - bigBitLen(den);
  const cmpScaled = (shift) => (shift >= 0 ? (aNum - (den << BigInt(shift))) : ((aNum << BigInt(-shift)) - den));
  if (cmpScaled(k) < 0n) k -= 1;
  const kTotal = k + eScale;
  if (kTotal > 1023) return neg ? -Infinity : Infinity;
  if (kTotal < -1075) return 0;
  const targetExp = kTotal >= -1022 ? (kTotal - 52) : -1074;
  const shift = eScale - targetExp;
  let q;
  let r;
  let d;
  if (shift >= 0) {
    const sNum = aNum << BigInt(shift);
    q = sNum / den;
    r = sNum % den;
    d = den;
  } else {
    d = den << BigInt(-shift);
    q = aNum / d;
    r = aNum % d;
  }
  const twoR = r << 1n;
  if (twoR > d || (twoR === d && (q & 1n) === 1n)) q += 1n;
  const res = ldexp2(Number(q), targetExp);
  return res === 0 ? 0 : (neg ? -res : res);
};
const exactLinear = (startT, endT, startVal, endVal, t) => {
  const [msT, esT] = floatToExact(startT);
  const [meT, eeT] = floatToExact(endT);
  const [mt, et] = floatToExact(t);
  const [msV, esV] = floatToExact(startVal);
  const [meV, eeV] = floatToExact(endVal);
  const eTime = Math.min(esT, eeT, et);
  const sT = msT << BigInt(esT - eTime);
  const eT = meT << BigInt(eeT - eTime);
  const tt = mt << BigInt(et - eTime);
  const eVal = Math.min(esV, eeV);
  const sV = msV << BigInt(esV - eVal);
  const eV = meV << BigInt(eeV - eVal);
  const num = sV * (tt - eT) + eV * (sT - tt);
  const den = sT - eT;
  return exactRatioToFloat(num, den, eVal);
};

const bigAbs = (m) => (m < 0n ? -m : m);
const bigTopExp = (m, e) => (m === 0n ? -1e9 : bigBitLen(bigAbs(m)) + e);
const bigRound = (m, e, P) => {
  if (m === 0n) return [0n, 0];
  const neg = m < 0n;
  const am = neg ? -m : m;
  const bl = bigBitLen(am);
  if (bl <= P) return [m, e];
  const sh = bl - P;
  let q = am >> BigInt(sh);
  const rem = am & ((1n << BigInt(sh)) - 1n);
  const half = 1n << BigInt(sh - 1);
  if (rem > half || (rem === half && (q & 1n) === 1n)) q += 1n;
  return [neg ? -q : q, e + sh];
};
const bigAddExact = (a, b) => {
  const [m1, e1] = a;
  const [m2, e2] = b;
  if (m1 === 0n) return b;
  if (m2 === 0n) return a;
  if (e1 >= e2) return [(m1 << BigInt(e1 - e2)) + m2, e2];
  return [m1 + (m2 << BigInt(e2 - e1)), e1];
};
const bigAddApprox = (a, b, P) => {
  const [m1, e1] = a;
  const [m2, e2] = b;
  if (m1 === 0n) return bigRound(m2, e2, P);
  if (m2 === 0n) return bigRound(m1, e1, P);
  const t1 = bigTopExp(m1, e1);
  const t2 = bigTopExp(m2, e2);
  if (t1 - t2 > P + 32) return bigRound(m1, e1, P);
  if (t2 - t1 > P + 32) return bigRound(m2, e2, P);
  const [sm, se] = bigAddExact(a, b);
  return bigRound(sm, se, P);
};
const bigMul = (a, b, P = 0) => {
  const [m1, e1] = a;
  const [m2, e2] = b;
  if (m1 === 0n || m2 === 0n) return [0n, 0];
  const m = m1 * m2;
  const e = e1 + e2;
  return P > 0 ? bigRound(m, e, P) : [m, e];
};
const bigDivInt = (a, d, P) => {
  const [m, e] = a;
  if (m === 0n) return [0n, 0];
  const neg = m < 0n;
  const am = neg ? -m : m;
  const sh = P + bigBitLen(d) - bigBitLen(am) + 2;
  const q = sh >= 0 ? ((am << BigInt(sh)) / d) : (am / (d << BigInt(-sh)));
  return bigRound(neg ? -q : q, e - sh, P);
};
const bigGe2200 = ([m, e]) => {
  if (m <= 0n) return false;
  const top = bigTopExp(m, e);
  if (top >= 13) return true;
  if (top <= 11) return false;
  return (e >= 0 ? (m << BigInt(e)) : (m >> BigInt(-e))) >= 2200n;
};
const expNegSmall = (xPair, P) => {
  let term = bigDivInt(bigMul(xPair, xPair, P), 2n, P);
  let rest = term;
  for (let n = 3n; n <= 160n; n += 1n) {
    term = bigDivInt(bigMul([-term[0], term[1]], xPair, P), n, P);
    rest = bigAddApprox(rest, term, P);
    if (bigTopExp(term[0], term[1]) < bigTopExp(rest[0], rest[1]) - P - 8) break;
  }
  const oneM = bigAddApprox(xPair, [-rest[0], rest[1]], P);
  return [rest, oneM];
};
const expNegLarge = (xPair, P) => {
  const [mx, ex] = xPair;
  const drop = Math.max(0, bigBitLen(mx) - 53);
  const xf = ldexp2(Number(mx >> BigInt(drop)), ex + drop);
  const k = Math.round(xf / Math.LN2);
  const r = bigAddApprox(xPair, [-BigInt(k) * LN2_640, -640], P + 16);
  let acc = [1n << BigInt(P), -P];
  let term = acc;
  const negR = [-r[0], r[1]];
  for (let n = 1n; n <= 160n; n += 1n) {
    term = bigDivInt(bigMul(term, negR, P + 16), n, P + 16);
    acc = bigAddApprox(acc, term, P + 16);
    if (bigTopExp(term[0], term[1]) < -P - 12) break;
  }
  return bigRound(acc[0], acc[1] - k, P);
};
const expOppSignExact = (start, end, alpha, t) => {
  if (Math.abs(alpha) <= 0.5) {
    const fb = floatToExact(start);
    const fo = floatToExact(end);
    const fa = floatToExact(alpha);
    const fs = floatToExact(t);
    const fdiff = bigAddExact(fo, [-fb[0], fb[1]]);
    const t1 = bigAddExact(fb, bigMul(fdiff, fs));
    const fs2 = bigMul(fs, fs);
    const c2 = bigAddExact(fb, bigMul(fdiff, fs2));
    const t2 = bigMul([fa[0], fa[1] - 1], c2);
    const s12 = bigAddExact(t1, t2);
    const precisions = [192, 512, 1280, 2560];
    for (let pi = 0; pi < precisions.length; pi += 1) {
      const P = precisions[pi];
      let num = s12;
      let topE = bigTopExp(s12[0], s12[1]);
      let apow = bigMul(fa, fa, P);
      let spow = bigRound(fs2[0], fs2[1], P);
      let fact = 2n;
      let den = bigAddApprox([1n, 0], [fa[0], fa[1] - 1], P);
      for (let n = 3n; n <= 400n; n += 1n) {
        fact *= n;
        spow = bigMul(spow, fs, P);
        const cn = bigAddApprox(fb, bigMul(fdiff, spow, P), P);
        const coeff = bigDivInt(apow, fact, P);
        const tn = bigMul(coeff, cn, P);
        if (tn[0] !== 0n) {
          const te = bigTopExp(tn[0], tn[1]);
          if (te > topE) topE = te;
          if (num[0] === 0n || te >= bigTopExp(num[0], num[1]) - P - 32) {
            num = bigAddExact(num, tn);
          }
        }
        den = bigAddApprox(den, coeff, P);
        const cTop = bigTopExp(coeff[0], coeff[1]);
        const tDone = tn[0] === 0n || (num[0] !== 0n && bigTopExp(tn[0], tn[1]) < bigTopExp(num[0], num[1]) - 80);
        if (tDone && cTop < -80) break;
        apow = bigMul(apow, fa, P);
      }
      if (num[0] === 0n) {
        if (pi < precisions.length - 1) continue;
        return 0;
      }
      if (topE - bigTopExp(num[0], num[1]) <= P - 80 || pi === precisions.length - 1) {
        return exactRatioToFloat(num[0], den[0], num[1] - den[1]);
      }
    }
    return 0;
  }
  const A = Math.abs(alpha);
  const fA = floatToExact(A);
  const ft = floatToExact(t);
  const f1mt = bigAddExact([1n, 0], [-ft[0], ft[1]]);
  const B0 = alpha > 0 ? start : end;
  const B1 = alpha > 0 ? end : start;
  const fp = alpha > 0 ? bigMul(fA, f1mt) : bigMul(fA, ft);
  const fq = alpha > 0 ? bigMul(fA, ft) : bigMul(fA, f1mt);
  if (bigGe2200(fp)) return B0;
  const fB0 = floatToExact(B0);
  const fB1 = floatToExact(B1);
  const qHuge = bigGe2200(fq);
  const aHuge = bigGe2200(fA);
  const fpSmall = bigTopExp(fp[0], fp[1]) <= -4;
  const fqSmall = !qHuge && bigTopExp(fq[0], fq[1]) <= -4;
  const precisions = [256, 576];
  for (let pi = 0; pi < precisions.length; pi += 1) {
    const P = precisions[pi];
    const den = aHuge ? [1n, 0] : (() => {
      const eA = expNegLarge(fA, P);
      return bigAddApprox([1n, 0], [-eA[0], eA[1]], P);
    })();
    let num;
    let topE;
    if (fpSmall) {
      const [restP, oneMEp] = expNegSmall(fp, P);
      const eq = qHuge ? [0n, 0] : expNegLarge(fq, P);
      const s0 = bigAddExact(bigMul(fB0, fp), fB1);
      const t1 = bigMul([-fB0[0], fB0[1]], restP, P);
      const t2 = bigMul([-fB1[0], fB1[1]], oneMEp, P);
      const t3 = qHuge ? [0n, 0] : bigMul([-fB1[0], fB1[1]], eq, P);
      const t4 = qHuge ? [0n, 0] : bigMul(bigMul(fB1, oneMEp, P), eq, P);
      num = bigAddExact(s0, bigAddExact(bigAddExact(t1, t2), bigAddExact(t3, t4)));
      topE = Math.max(
        bigTopExp(t1[0], t1[1]),
        bigTopExp(t2[0], t2[1]),
        bigTopExp(t3[0], t3[1]),
        bigTopExp(t4[0], t4[1]),
      );
    } else if (fqSmall) {
      const ep = expNegLarge(fp, P);
      const [, oneMEq] = expNegSmall(fq, P);
      const t1 = bigMul([-fB0[0], fB0[1]], ep, P);
      const t2 = bigMul(bigMul(fB1, ep, P), oneMEq, P);
      num = bigAddExact(fB0, bigAddExact(t1, t2));
      topE = Math.max(bigTopExp(t1[0], t1[1]), bigTopExp(t2[0], t2[1]));
    } else {
      const ep = expNegLarge(fp, P);
      const eq = qHuge ? [0n, 0] : expNegLarge(fq, P);
      const fDiff = bigAddExact(fB1, [-fB0[0], fB0[1]]);
      const t1 = bigMul(fDiff, ep, P);
      const t2 = qHuge ? [0n, 0] : bigMul([-fB1[0], fB1[1]], bigMul(ep, eq, P), P);
      num = bigAddExact(fB0, bigAddExact(t1, t2));
      topE = Math.max(bigTopExp(t1[0], t1[1]), bigTopExp(t2[0], t2[1]));
    }
    if (num[0] === 0n) {
      if (pi < precisions.length - 1) continue;
      return 0;
    }
    if (topE - bigTopExp(num[0], num[1]) <= P - 80 || pi === precisions.length - 1) {
      return exactRatioToFloat(num[0], den[0], num[1] - den[1]);
    }
  }
  return 0;
};

const lerpBounded = (base, other, ratio) => {
  if (base === other) return base;
  const diff = other - base;
  if (Number.isFinite(diff)) {
    const r = base + diff * ratio;
    if (Number.isFinite(r)) return r;
  }
  const diffHalf = other * 0.5 - base * 0.5;
  const step = diffHalf * ratio;
  const r2 = (base + step) + step;
  return Number.isFinite(r2) ? r2 : base * (1 - ratio) + other * ratio;
};

const logScaledDelta = (base, other, logRatio) => {
  if (base === other) return 0;
  const diff = other - base;
  if (Number.isFinite(diff)) {
    return Math.sign(diff) * Math.exp(Math.log(Math.abs(diff)) + logRatio);
  }
  const diffHalf = other * 0.5 - base * 0.5;
  return Math.sign(diffHalf) * Math.exp(Math.log(Math.abs(diffHalf)) + Math.LN2 + logRatio);
};

export const exponential = (start, end, alpha) => (t) => {
  if (
    typeof t !== "number" || typeof start !== "number" || typeof end !== "number" || typeof alpha !== "number" ||
    Number.isNaN(start) || Number.isNaN(end) || Number.isNaN(alpha) || Number.isNaN(t)
  ) {
    return NaN;
  }
  if (t <= 0) return start;
  if (t >= 1) return end;
  if (start === end) return start;
  if (!Number.isFinite(alpha)) {
    return alpha > 0 ? (Number.isFinite(end) ? start : NaN) : (Number.isFinite(start) ? end : NaN);
  }
  if (!Number.isFinite(start) || !Number.isFinite(end)) return start + end;
  if (alpha === 0) return exactLinear(1, 0, end, start, t);
  const lo = Math.min(start, end);
  const hi = Math.max(start, end);
  const oppSign = (start > 0 && end < 0) || (start < 0 && end > 0);
  const maxEnd = Math.max(Math.abs(start), Math.abs(end));
  if (Math.abs(alpha) >= 1e-2) {
    const at = alpha * t;
    const denom = Math.expm1(alpha);
    if (Number.isFinite(denom) && denom !== 0 && Math.abs(at) >= 1e-300) {
      const numExp = Math.expm1(at);
      const rawDiff = end - start;
      if (Number.isFinite(numExp) && Number.isFinite(rawDiff)) {
        const rawProd = rawDiff * numExp;
        if (Number.isFinite(rawProd) && Math.abs(rawProd) >= 1e-300) {
          const direct = start + rawProd / denom;
          const minDirect = oppSign ? 0.25 * maxEnd : 1e-2 * maxEnd;
          if (Number.isFinite(direct) && direct >= lo && direct <= hi && Math.abs(direct) >= minDirect) {
            return direct;
          }
        }
      }
    }
  }
  if (oppSign || ((start === 0 || end === 0) && (maxEnd < 1e-300 || t < 1e-300 || 1 - t < 1e-300))) {
    const res = expOppSignExact(start, end, alpha, t);
    return res === 0 ? 0 : Math.min(hi, Math.max(lo, res));
  }
  let useStart;
  if (Math.abs(alpha) < 1e-8) {
    useStart = t <= 0.5;
  } else if (alpha > 0) {
    useStart = 2 * Math.exp(alpha * (t - 1)) <= 1 + Math.exp(-alpha);
  } else {
    useStart = 2 * Math.exp(alpha * t) >= 1 + Math.exp(alpha);
  }
  const base = useStart ? start : end;
  const other = useStart ? end : start;
  const a = useStart ? alpha : -alpha;
  const s = useStart ? t : 1 - t;
  const oneMinusS = useStart ? 1 - t : t;
  if (Math.abs(a) < 1e-2) {
    const a2 = a * a;
    const u = s * oneMinusS;
    const c = -0.5 * a * oneMinusS * (
      1
      - (a * (1 - 2 * s)) / 6
      - (a2 * u) / 12
      + (a2 * a * (1 - 2 * s) * (3 * u + 1)) / 360
      + (a2 * a2 * u * (2 * u + 1)) / 720
    );
    if (s >= 1e-300) {
      const w = s * (1 + c);
      if (w >= 1e-300) return lerpBounded(base, other, w);
    }
    return base + logScaledDelta(base, other, Math.log(s) + Math.log1p(c));
  }
  if (a > 0) {
    const e1 = -a * oneMinusS;
    const at = a * s;
    const numScale = at >= 1e-300 ? -Math.expm1(-at) : 0;
    const denScale = -Math.expm1(-a);
    if (e1 >= -700 && numScale > 0) {
      const w = (Math.exp(e1) * numScale) / denScale;
      if (w >= 1e-300) return lerpBounded(base, other, w);
    }
    const logNum = numScale > 0 ? Math.log(numScale) : Math.log(a) + Math.log(s);
    const logW = e1 + logNum - Math.log(denScale);
    return base + logScaledDelta(base, other, logW);
  }
  const at = a * s;
  const num = -at >= 1e-300 ? -Math.expm1(at) : 0;
  const den = -Math.expm1(a);
  if (num > 0) {
    const w = num / den;
    if (w >= 1e-300) return lerpBounded(base, other, w);
  }
  const logNum = num > 0 ? Math.log(num) : Math.log(-a) + Math.log(s);
  return base + logScaledDelta(base, other, logNum - Math.log(den));
};
export const piecewise = (thresholds, values) => {
  if (!Array.isArray(thresholds) || !Array.isArray(values)) {
    throw new Error("PiecewiseStepFunction needs values.length === thresholds.length + 1");
  }
  const ts = denseArray(thresholds, "PiecewiseStepFunction.thresholds").map(
    (v) => finiteNumber(v, "PiecewiseStepFunction.thresholds"),
  );
  const vs = denseArray(values, "PiecewiseStepFunction.values").map(
    (v) => finiteNumber(v, "PiecewiseStepFunction.values"),
  );
  if (vs.length !== ts.length + 1) {
    throw new Error("PiecewiseStepFunction needs values.length === thresholds.length + 1");
  }
  return (t) => {
    if (typeof t !== "number" || Number.isNaN(t)) return NaN;
    let i = 0;
    while (i < ts.length && t > ts[i]) i += 1;
    return vs[i];
  };
};
export const linear = (startT, endT, startVal, endVal) => (t) => {
  if (
    typeof t !== "number" || typeof startT !== "number" || typeof endT !== "number" ||
    typeof startVal !== "number" || typeof endVal !== "number" ||
    Number.isNaN(startT) || Number.isNaN(endT) || Number.isNaN(startVal) || Number.isNaN(endVal) || Number.isNaN(t)
  ) {
    return NaN;
  }
  if (t > startT || t < endT) return 0.0;
  if (startT === endT) return startVal;
  if (!Number.isFinite(startT) || !Number.isFinite(endT)) {
    if (t === startT) return startVal;
    if (t === endT) return endVal;
    if (!Number.isFinite(startT) && !Number.isFinite(endT)) return NaN;
    return Number.isFinite(startT)
      ? (Number.isFinite(endVal) ? startVal : NaN)
      : (Number.isFinite(startVal) ? endVal : NaN);
  }
  if (t === startT) return startVal;
  if (t === endT) return endVal;
  if (startVal === endVal) return startVal;
  if (!Number.isFinite(startVal) || !Number.isFinite(endVal)) {
    return startVal + endVal;
  }
  return exactLinear(startT, endT, startVal, endVal, t);
};

/** get_default_potentials, as specs: [type, {parameter: value or schedule}, {constructor argument: value}]. */
export const DEFAULT_SPECS = Object.freeze([
  ["SymmetricChainCOMPotential", { guidance_interval: 4, guidance_weight: 0.5, resampling_weight: 0.5,
                                   buffer: exponential(1.0, 5.0, -2.0) }, {}],
  ["InterChainVDWOverlapPotential", { guidance_interval: 5, guidance_weight: piecewise([0.4], [0.125, 0.0]),
                                      resampling_weight: piecewise([0.6], [0.01, 0.0]), buffer: 0.225 }, {}],
  ["PoseBustersPotential", { guidance_interval: 1, guidance_weight: 0.10, resampling_weight: 0.1,
                             bond_buffer: 0.20, angle_buffer: 0.20, clash_buffer: 0.15 }, {}],
  ["ChiralAtomPotential", { guidance_interval: 1, guidance_weight: 0.20, resampling_weight: 1.0, buffer: 0.52360 }, {}],
  ["StereoBondPotential", { guidance_interval: 1, guidance_weight: 0.10, resampling_weight: 1.0, buffer: 0.52360 }, {}],
  ["PlanarBondPotential", { guidance_interval: 1, guidance_weight: 0.10, resampling_weight: 1.0, buffer: 0.26180 }, {}],
  ["IntraChainVDWOverlapPotential", { guidance_interval: 5, guidance_weight: piecewise([0.4], [0.125, 0.0]),
                                      resampling_weight: piecewise([0.6], [0.01, 0.0]), buffer: 0.225 }, {}],
  ["PolymerLocalClashPotential", { guidance_interval: 1, guidance_weight: piecewise([0.4], [0.125, 0.0]),
                                   resampling_weight: 0.1, minimum_distance: 2.0 }, {}],
  ["BondLengthPotential", { guidance_interval: 1, guidance_weight: 0.05, resampling_weight: 0.1 },
   { sigma_tolerance: 10.0 }],
  ["BondAnglePotential", { guidance_interval: 1, guidance_weight: 0.05, resampling_weight: 0.1 },
   { sigma_tolerance: 10.0 }],
]);
export const TYPES = Object.freeze(DEFAULT_SPECS.map(([kind]) => kind));
export const PARAMS = Object.freeze(["buffer", "bond_buffer", "angle_buffer", "clash_buffer", "minimum_distance"]);
const REQUIRED = {
  SymmetricChainCOMPotential: ["buffer"], InterChainVDWOverlapPotential: ["buffer"],
  IntraChainVDWOverlapPotential: ["buffer"], PoseBustersPotential: ["bond_buffer", "angle_buffer", "clash_buffer"],
  ChiralAtomPotential: ["buffer"], StereoBondPotential: ["buffer"], PlanarBondPotential: ["buffer"],
  PolymerLocalClashPotential: ["minimum_distance"],
};
const scheduleArg = (obj, name, key) => {
  if (!hasOwnEnum(obj, key)) throw new Error(`${name} needs ${key}`);
  return finiteNumber(obj[key], `${name}.${key}`);
};
const scheduleList = (obj, name, key) => {
  if (!hasOwnEnum(obj, key)) throw new Error(`${name} needs a list ${key}`);
  const list = obj[key];
  if (!Array.isArray(list)) throw new Error(`${name} needs a list ${key}`);
  return list;
};
const SCHEDULE_KEYS = {
  ExponentialInterpolation: ["start", "end", "alpha"],
  PiecewiseStepFunction: ["thresholds", "values"],
  LinearInterpolation: ["start_t", "end_t", "start_val", "end_val"],
};
const SCHEDULES = {
  ExponentialInterpolation: (a) => exponential(
    scheduleArg(a, "ExponentialInterpolation", "start"),
    scheduleArg(a, "ExponentialInterpolation", "end"),
    scheduleArg(a, "ExponentialInterpolation", "alpha"),
  ),
  PiecewiseStepFunction: (a) => piecewise(
    scheduleList(a, "PiecewiseStepFunction", "thresholds"),
    scheduleList(a, "PiecewiseStepFunction", "values"),
  ),
  LinearInterpolation: (a) => linear(
    scheduleArg(a, "LinearInterpolation", "start_t"),
    scheduleArg(a, "LinearInterpolation", "end_t"),
    scheduleArg(a, "LinearInterpolation", "start_val"),
    scheduleArg(a, "LinearInterpolation", "end_val"),
  ),
};

/**
 * Potentials from a BioEmu2 `--potentials` file, already parsed (YAML or JSON):
 * {potentials: [{_target_: ...potentials.<Type>, sigma_tolerance?, parameters:
 * {name: value or {_target_: ...<Schedule>, ...}}}]}. Replaces the defaults.
 * Only BioEmu2's own potential and schedule classes can be named.
 */
export function potentialSpecs(raw) {
  if (!isPlainMapping(raw) || !hasOwnEnum(raw, "potentials")) throw new Error("no potentials: list");
  const rawPotentials = raw.potentials;
  if (!Array.isArray(rawPotentials)) throw new Error("the potentials list is empty; use the edm sampler");
  const entries = denseArray(rawPotentials, "potentials");
  if (!entries.length) throw new Error("the potentials list is empty; use the edm sampler");
  return entries.map((entry) => {
    if (!isPlainMapping(entry)) throw new Error("each potential entry must be a mapping");
    const entryKeys = Object.keys(entry);
    const entryKeySet = new Set(entryKeys);
    const target = hasOwnEnum(entry, "_target_") ? entry._target_ : null;
    if (typeof target !== "string" || !target.trim()) throw new Error("a potential without _target_");
    const kind = target.split(".").pop();
    if (!TYPES.includes(kind)) throw new Error(`${kind} is not one of BioEmu2's ported potentials ${TYPES}`);
    const extraBefore = entryKeys.filter((k) => k !== "_target_" && k !== "parameters" && k !== "sigma_tolerance");
    if (extraBefore.length) throw new Error(`${kind} takes no ${extraBefore}`);
    const checkEntryKeys = () => {
      const curKeys = Object.keys(entry);
      const extraNow = curKeys.filter((k) => k !== "_target_" && k !== "parameters" && k !== "sigma_tolerance");
      if (extraNow.length) throw new Error(`${kind} takes no ${extraNow}`);
      if (curKeys.length !== entryKeys.length || curKeys.some((k) => !entryKeySet.has(k))) {
        throw new Error(`${kind} keys mutated during validation`);
      }
    };
    checkEntryKeys();
    const rawParameters = hasOwnEnum(entry, "parameters") ? entry.parameters : null;
    if (rawParameters !== null && rawParameters !== undefined && !isPlainMapping(rawParameters)) {
      throw new Error(`${kind} parameters must be a mapping`);
    }
    const params = {};
    const paramKeys = rawParameters ? Object.keys(rawParameters) : [];
    for (const k of paramKeys) {
      if (!hasOwnEnum(rawParameters, k)) {
        throw new Error(`${kind} parameter ${k} was removed during validation`);
      }
      const v = rawParameters[k];
      let resolved;
      if (isPlainMapping(v)) {
        const scheduleKeys = Object.keys(v);
        const scheduleKeySet = new Set(scheduleKeys);
        const schedule = hasOwnEnum(v, "_target_") ? v._target_ : null;
        const name = typeof schedule === "string" && schedule.trim() ? schedule.split(".").pop() : "";
        if (!Object.hasOwn(SCHEDULES, name)) throw new Error(`unknown schedule ${name}`);
        const allowed = SCHEDULE_KEYS[name];
        const extra = scheduleKeys.filter((sk) => sk !== "_target_" && !allowed.includes(sk));
        if (extra.length) throw new Error(`${name} takes no ${extra}`);
        const midKeys = Object.keys(v);
        if (midKeys.length !== scheduleKeys.length || midKeys.some((sk) => !scheduleKeySet.has(sk))) {
          throw new Error(`${name} keys mutated during validation`);
        }
        resolved = SCHEDULES[name](v);
        const afterKeys = Object.keys(v);
        if (afterKeys.length !== scheduleKeys.length || afterKeys.some((sk) => !scheduleKeySet.has(sk))) {
          throw new Error(`${name} keys mutated during validation`);
        }
      } else {
        const val = finiteNumber(v, `${kind}.${k}`);
        if (k === "guidance_interval") {
          const tr = Math.trunc(val);
          if (tr < 1 || tr > INT32_MAX) {
            throw new Error(`${kind}.guidance_interval must be >= 1 and <= ${INT32_MAX}`);
          }
        }
        resolved = val;
      }
      defineOwn(params, k, resolved);
    }
    if (rawParameters) {
      const paramKeysAfter = Object.keys(rawParameters);
      if (paramKeysAfter.length !== paramKeys.length || paramKeysAfter.some((k) => !Object.hasOwn(params, k))) {
        throw new Error(`${kind} parameters mutated during validation`);
      }
    }
    for (const need of (Object.hasOwn(REQUIRED, kind) ? REQUIRED[kind] : [])) {
      if (!Object.hasOwn(params, need)) throw new Error(`${kind} needs parameters[${need}]`);
    }
    const hasTol = hasOwnEnum(entry, "sigma_tolerance");
    if ((kind === "BondLengthPotential" || kind === "BondAnglePotential") && !hasTol) {
      throw new Error(`${kind} needs sigma_tolerance`);
    }
    const rest = {};
    if (hasTol) {
      const tol = finiteNumber(entry.sigma_tolerance, "sigma_tolerance");
      if (!(tol >= 0)) throw new Error("sigma_tolerance must be a finite nonnegative float32");
      froundChecked(tol, "sigma_tolerance");
      defineOwn(rest, "sigma_tolerance", tol);
    }
    checkEntryKeys();
    return [kind, params, rest];
  });
}

const resolve = (v, t) => (typeof v === "function" ? v(t) : v);
const ownParam = (p, k, fallback) => {
  if (!hasOwnEnum(p, k)) return fallback;
  const v = p[k];
  return v !== undefined ? v : fallback;
};
const clonePlainMapping = (obj) => {
  const keys = Object.keys(obj);
  const out = {};
  for (const k of keys) {
    if (!hasOwnEnum(obj, k)) {
      throw new Error(`mapping mutated during snapshot: missing key ${k}`);
    }
    defineOwn(out, k, obj[k]);
  }
  const after = Object.keys(obj);
  if (after.length !== keys.length || after.some((k) => !Object.hasOwn(out, k))) {
    throw new Error("mapping mutated during snapshot");
  }
  return out;
};
export const snapshotSpecs = (specs) => {
  if (!Array.isArray(specs)) throw new Error("specs must be an array");
  return denseArray(specs, "specs").map((entry, idx) => {
    if (!Array.isArray(entry)) {
      throw new Error(`specs[${idx}] must be a [kind, parameters, ...] tuple`);
    }
    const tuple = denseArray(entry, `specs[${idx}]`);
    if (tuple.length < 2) {
      throw new Error(`specs[${idx}] must be a [kind, parameters, ...] tuple`);
    }
    const [kind, p] = tuple;
    if (typeof kind !== "string" || !kind.trim()) {
      throw new Error(`specs[${idx}] kind must be a non-empty string`);
    }
    if (!isPlainMapping(p)) {
      throw new Error(`specs[${idx}] parameters must be a mapping`);
    }
    tuple[1] = clonePlainMapping(p);
    if (tuple.length > 2 && isPlainMapping(tuple[2])) {
      tuple[2] = clonePlainMapping(tuple[2]);
    }
    return tuple;
  });
};

/** Every spec's resolved parameters at normalised time t (absent ones NaN), and the sampler weights. */
export function stepParameters(t, specs = DEFAULT_SPECS) {
  const snap = snapshotSpecs(specs);
  const out = {};
  defineOwn(out, "guidance_weight", snap.map(([kind, p]) => froundChecked(
    resolve(ownParam(p, "guidance_weight", 0.0), t),
    `${kind}.guidance_weight`,
  )));
  defineOwn(out, "resampling_weight", snap.map(([kind, p]) => froundChecked(
    resolve(ownParam(p, "resampling_weight", 1.0), t),
    `${kind}.resampling_weight`,
  )));
  for (const k of PARAMS) {
    defineOwn(out, k, snap.map(([kind, p]) => {
      const raw = ownParam(p, k, undefined);
      return raw !== undefined ? froundChecked(resolve(raw, t), `${kind}.${k}`) : NaN;
    }));
  }
  return out;
}

export function guidanceInterval(t, specs = DEFAULT_SPECS, prm = null, step = 0) {
  const snap = snapshotSpecs(specs);
  let weights = null;
  if (prm !== null && prm !== undefined) {
    if (!isPlainMapping(prm) || !hasOwnEnum(prm, "guidance_weight")) {
      throw new Error("prm.guidance_weight must be an array");
    }
    const rawWeights = prm.guidance_weight;
    if (!Array.isArray(rawWeights)) {
      throw new Error("prm.guidance_weight must be an array");
    }
    weights = denseArray(rawWeights, "prm.guidance_weight").map(
      (w, idx) => finiteNumber(w, `prm.guidance_weight[${idx}]`),
    );
    if (weights.length !== snap.length) {
      throw new Error("prm.guidance_weight length must match specs length");
    }
  }
  const hasPrm = weights !== null;
  return snap.map(([kind, p], i) => {
    if (hasPrm && weights[i] === 0) return 0;
    const raw = ownParam(p, "guidance_interval", 1);
    const value = resolve(raw, t);
    const interval = typeof value === "number" && Number.isFinite(value) ? Math.trunc(value) : NaN;
    if (!Number.isFinite(interval) || interval < 1 || interval > INT32_MAX) {
      throw new Error(
        `${kind}: invalid guidance_interval ${fmtVal(value)}${hasPrm ? ` at step ${fmtVal(step)}` : ""} (t=${fmtVal(t)})`,
      );
    }
    return interval;
  });
}

/**
 * host_tables: the planar impropers, the chain-pair filter, and each
 * Bond/Angle spec's bounds at its own sigma_tolerance.
 */
const snapshotInt32Row = (row, what) => {
  const ta = typedArrayMeta(row);
  if (ta !== null) {
    if (ta.detached) throw new Error(`${what} must not be backed by a detached or out-of-bounds buffer`);
    const len = ta.length;
    const out = new Int32Array(len);
    if (ta.tag === "Int32Array") {
      for (let i = 0; i < len; i += 1) out[i] = row[i];
      return out;
    }
    for (let i = 0; i < len; i += 1) {
      const v = row[i];
      if (typeof v !== "number" || !Number.isInteger(v) || v < -0x80000000 || v > INT32_MAX) {
        throw new Error(`${what}[${i}] must be a valid int32`);
      }
      out[i] = v;
    }
    return out;
  }
  if (!Array.isArray(row)) {
    throw new Error(`${what} must be an array or typed array`);
  }
  const src = denseArray(row, what);
  const len = src.length;
  const out = new Int32Array(len);
  for (let i = 0; i < len; i += 1) {
    const v = src[i];
    if (typeof v !== "number" || !Number.isInteger(v) || v < -0x80000000 || v > INT32_MAX) {
      throw new Error(`${what}[${i}] must be a valid int32`);
    }
    out[i] = v;
  }
  return out;
};

export function hostTables(tables, specs = DEFAULT_SPECS) {
  if (!isPlainMapping(tables)) throw new Error("tables must be a mapping");
  const t = { ...tables };
  const rawPadMask = hasOwnEnum(t, "atom_pad_mask") ? t.atom_pad_mask : undefined;
  let nAtoms = null;
  if (rawPadMask !== undefined) {
    const padTa = typedArrayMeta(rawPadMask);
    if (padTa !== null) {
      if (padTa.detached) {
        throw new Error("tables.atom_pad_mask must not be backed by a detached or out-of-bounds buffer");
      }
      if (padTa.tag === "BigInt64Array" || padTa.tag === "BigUint64Array") {
        throw new Error("tables.atom_pad_mask must not be a BigInt typed array");
      }
      const len = padTa.length;
      const snapMask = new Uint8Array(len);
      for (let i = 0; i < len; i += 1) {
        const v = rawPadMask[i];
        if (!Number.isFinite(v)) throw new Error(`tables.atom_pad_mask[${i}] must be finite`);
        snapMask[i] = v ? 1 : 0;
      }
      defineOwn(t, "atom_pad_mask", snapMask);
      nAtoms = len;
    } else if (Array.isArray(rawPadMask)) {
      const srcMask = denseArray(rawPadMask, "tables.atom_pad_mask");
      const len = srcMask.length;
      const snapMask = new Uint8Array(len);
      for (let i = 0; i < len; i += 1) {
        const v = srcMask[i];
        if (typeof v !== "boolean" && (typeof v !== "number" || !Number.isFinite(v))) {
          throw new Error(`tables.atom_pad_mask[${i}] must be a boolean or finite number`);
        }
        snapMask[i] = v ? 1 : 0;
      }
      defineOwn(t, "atom_pad_mask", snapMask);
      nAtoms = len;
    } else {
      throw new Error("tables.atom_pad_mask must be an array or typed array");
    }
  }
  const rawPlanar = hasOwnEnum(t, "planar_bond_index") && t.planar_bond_index !== undefined
    ? t.planar_bond_index
    : [];
  if (!Array.isArray(rawPlanar)) throw new Error("tables.planar_bond_index must be an array");
  const planarSnap = denseArray(rawPlanar, "tables.planar_bond_index");
  if (planarSnap.length !== 0 && planarSnap.length !== 6) {
    throw new Error("tables.planar_bond_index must be empty or have 6 rows");
  }
  const planarRows = planarSnap.length === 6
    ? planarSnap.map((row, r) => snapshotInt32Row(row, `tables.planar_bond_index[${r}]`))
    : null;
  const K = planarRows ? planarRows[0].length : 0;
  if (planarRows) {
    for (let r = 1; r < 6; r += 1) {
      if (planarRows[r].length !== K) {
        throw new Error("tables.planar_bond_index rows must have equal length");
      }
    }
    for (let r = 0; r < 6; r += 1) {
      const row = planarRows[r];
      for (let k = 0; k < K; k += 1) {
        const idx = row[k];
        if (idx < 0 || (nAtoms !== null && idx >= nAtoms)) {
          throw new Error("tables.planar_bond_index contains out-of-bounds atom index");
        }
      }
    }
  }
  // pb[:, imp].swapaxes(0, 1).reshape(4, -1), imp = [[1, 2, 3, 0], [4, 5, 0, 3]].T: row r, column 2k + m is
  // planar atom imp[r][m] of bond k - the two impropers of a bond side by side
  const improper = [[1, 4], [2, 5], [3, 0], [0, 3]];
  defineOwn(t, "planar_improper_index", [0, 1, 2, 3].map((r) => {
    const out = new Int32Array(2 * K);
    for (let k = 0; k < K; k += 1) for (let m = 0; m < 2; m += 1) out[2 * k + m] = planarRows[improper[r][m]][k];
    return out;
  }));
  const rawSym = hasOwnEnum(t, "symmetric_chain_index") && t.symmetric_chain_index !== undefined
    ? t.symmetric_chain_index
    : [];
  if (!Array.isArray(rawSym)) throw new Error("tables.symmetric_chain_index must be an array");
  const symSnap = denseArray(rawSym, "tables.symmetric_chain_index");
  if (symSnap.length !== 0 && symSnap.length !== 2) {
    throw new Error("tables.symmetric_chain_index must be empty or have 2 rows");
  }
  const rawChainSizes = hasOwnEnum(t, "chain_sizes") && t.chain_sizes !== undefined ? t.chain_sizes : [];
  const chainSizes = snapshotInt32Row(rawChainSizes, "tables.chain_sizes");
  defineOwn(t, "chain_sizes", chainSizes);
  const big = new Uint8Array(chainSizes.length);
  for (let i = 0; i < chainSizes.length; i += 1) {
    if (chainSizes[i] < 0) throw new Error(`tables.chain_sizes[${i}] must be nonnegative`);
    big[i] = chainSizes[i] > 1 ? 1 : 0;
  }
  let symPairs;
  if (symSnap.length === 2) {
    const s0 = snapshotInt32Row(symSnap[0], "tables.symmetric_chain_index[0]");
    const s1 = snapshotInt32Row(symSnap[1], "tables.symmetric_chain_index[1]");
    if (s0.length !== s1.length) {
      throw new Error("tables.symmetric_chain_index rows must have equal length");
    }
    const kept0 = new Int32Array(s0.length);
    const kept1 = new Int32Array(s0.length);
    let nKept = 0;
    for (let k = 0; k < s0.length; k += 1) {
      const a = s0[k];
      const b = s1[k];
      if (a < 0 || a >= big.length || b < 0 || b >= big.length) {
        throw new Error("tables.symmetric_chain_index contains out-of-bounds chain index");
      }
      if (big[a] && big[b]) {
        kept0[nKept] = a;
        kept1[nKept] = b;
        nKept += 1;
      }
    }
    symPairs = [kept0.slice(0, nKept), kept1.slice(0, nKept)];
  } else {
    symPairs = [new Int32Array(0), new Int32Array(0)];
  }
  defineOwn(t, "symmetric_chain_pairs", symPairs);
  const snap = snapshotSpecs(specs);
  const refCache = Object.create(null);
  snap.forEach((tuple, i) => {
    const kind = tuple[0];
    if (kind === "BondLengthPotential" || kind === "BondAnglePotential") {
      const args = tuple.length > 2 ? tuple[2] : undefined;
      if (!isPlainMapping(args) || !hasOwnEnum(args, "sigma_tolerance")) {
        throw new Error(`${kind} needs sigma_tolerance`);
      }
      const tol = args.sigma_tolerance;
      if (typeof tol !== "number" || !Number.isFinite(tol) || !(tol >= 0)) {
        throw new Error("sigma_tolerance must be a finite nonnegative float32");
      }
      froundChecked(tol, "sigma_tolerance");
      const isAngle = kind === "BondAnglePotential";
      const refName = isAngle ? "angle_ref" : "bond_ref";
      let refs = refCache[refName];
      if (refs === undefined) {
        const rawRefs = hasOwnEnum(t, refName) ? t[refName] : undefined;
        if (!Array.isArray(rawRefs)) throw new Error(`tables.${refName} must be an array`);
        refs = denseArray(rawRefs, `tables.${refName}`).map(snapshotRefRow);
        refCache[refName] = refs;
      }
      const b = refs.map((r) => geometryBounds(r, tol, isAngle));
      const prefix = isAngle ? "angle" : "bond";
      defineOwn(t, `${prefix}_lower.${i}`, Float32Array.from(b, (x) => x[0]));
      defineOwn(t, `${prefix}_upper.${i}`, Float32Array.from(b, (x) => x[1]));
    }
  });
  for (const k of ["bond_lower", "bond_upper", "angle_lower", "angle_upper", "bond_ref", "angle_ref"]) delete t[k];
  return t;
}

// --- geometry with gradients ---------------------------------------------------------------

const sub = (c, i, j) => [c[i * 3] - c[j * 3], c[i * 3 + 1] - c[j * 3 + 1], c[i * 3 + 2] - c[j * 3 + 2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const addTo = (g, i, v, s = 1) => { if (!g) return; g[i * 3] += v[0] * s; g[i * 3 + 1] += v[1] * s; g[i * 3 + 2] += v[2] * s; };
/** d flat_bottom / dv: -1 below, +1 above, 0 inside (relu's zero subgradient). */
const flatBottom = (v, lo, hi) => [Math.max(lo - v, 0) + Math.max(v - hi, 0), v < lo ? -1 : v > hi ? 1 : 0];

/** |c_i - c_j| (torch.linalg.norm: zero subgradient at zero); gradient scaled by `g` into grad. */
function distance(c, i, j, grad, g) {
  const r = sub(c, i, j);
  const s = dot(r, r);
  const d = s > 0 ? Math.sqrt(s) : 0;
  if (grad && g !== 0 && d > 0) { addTo(grad, i, r, g / d); addTo(grad, j, r, -g / d); }
  return d;
}

/** The dihedral of (i, j, k, l) as the vendor's _dihedral, and its gradient times g. */
function dihedral(c, i, j, k, l, grad, gFn) {
  const rij = sub(c, i, j);
  const rkj = sub(c, k, j);
  const rkl = sub(c, k, l);
  const n1 = cross(rij, rkj);
  const n2 = cross(rkj, rkl);
  const m = cross(n1, n2);
  const L = Math.sqrt(dot(rkj, rkj));
  const sin = dot(rkj, m) / L;
  const cos = dot(n1, n2);
  const theta = Math.atan2(sin, cos);
  const g = gFn ? gFn(theta) : 0;
  if (grad && g !== 0) {
    const denom = sin * sin + cos * cos;
    const gs = (g * cos) / denom;
    const gc = (-g * sin) / denom;
    let gn1 = scale(n2, gc);
    let gn2 = scale(n1, gc);
    let grkj = [m[0] * gs / L, m[1] * gs / L, m[2] * gs / L];
    const proj = (gs * dot(rkj, m)) / (L * L * L);
    grkj = [grkj[0] - proj * rkj[0], grkj[1] - proj * rkj[1], grkj[2] - proj * rkj[2]];
    const gm = scale(rkj, gs / L);
    const a = cross(n2, gm);
    const b = cross(gm, n1);
    gn1 = [gn1[0] + a[0], gn1[1] + a[1], gn1[2] + a[2]];
    gn2 = [gn2[0] + b[0], gn2[1] + b[1], gn2[2] + b[2]];
    const grij = cross(rkj, gn1);
    const t1 = cross(gn1, rij);
    const t2 = cross(rkl, gn2);
    grkj = [grkj[0] + t1[0] + t2[0], grkj[1] + t1[1] + t2[1], grkj[2] + t1[2] + t2[2]];
    const grkl = cross(gn2, rkj);
    addTo(grad, i, grij); addTo(grad, j, grij, -1);
    addTo(grad, k, grkj); addTo(grad, j, grkj, -1);
    addTo(grad, k, grkl); addTo(grad, l, grkl, -1);
  }
  return theta;
}

/** The angle at the third index (vendor _angle, eps 1e-6), and its gradient times g. */
function angle(c, i, j, centre, grad, gFn, eps = 1e-6) {
  const a = sub(c, i, centre);
  const b = sub(c, j, centre);
  const la = Math.sqrt(dot(a, a));
  const lb = Math.sqrt(dot(b, b));
  const na = Math.max(la, eps);
  const nb = Math.max(lb, eps);
  const ua = scale(a, 1 / na);
  const ub = scale(b, 1 / nb);
  const raw = dot(ua, ub);
  const clipped = Math.min(Math.max(raw, -1 + eps), 1 - eps);
  const theta = Math.acos(clipped);
  const g = gFn ? gFn(theta) : 0;
  if (grad && g !== 0 && raw > -1 + eps && raw < 1 - eps) {
    const gd = -g / Math.sqrt(1 - clipped * clipped);
    const back = (u, other, len, n) => {
      const gu = scale(other, gd);
      if (len > eps) { const p = dot(u, gu); return scale([gu[0] - u[0] * p, gu[1] - u[1] * p, gu[2] - u[2] * p], 1 / n); }
      return scale(gu, 1 / n);
    };
    const ga = back(ua, ub, la, na);
    const gb = back(ub, ua, lb, nb);
    addTo(grad, i, ga); addTo(grad, centre, ga, -1);
    addTo(grad, j, gb); addTo(grad, centre, gb, -1);
  }
  return theta;
}

/** relu(minimum - sqrt(|d|^2 + 1e-12)) and its gradient times g. */
function overlapPair(c, i, j, minimum, grad, g) {
  const r = sub(c, i, j);
  const d = Math.sqrt(dot(r, r) + 1e-12);
  const e = minimum - d;
  if (e <= 0) return 0;
  if (grad && g !== 0) { addTo(grad, i, r, -g / d); addTo(grad, j, r, g / d); }
  return e;
}

/**
 * Spec `i` of type `kind`: one particle's energy at the step's parameters `p`
 * (this spec's resolved values), with its gradient times `weight` added into
 * `grad` when given.
 */
export function energy(kind, i, c, t, p, grad = null, weight = 1) {
  const nPad = t.atom_pad_mask.length;
  const radius = t.atom_vdw_radius;
  const chain = t.atom_chain_id;
  const f = Math.fround;
  let total = 0;
  if (kind === "SymmetricChainCOMPotential") {
    const [ia, ib] = t.symmetric_chain_pairs;
    if (!ia.length) return 0;
    const nChain = t.chain_sizes.length;
    const com = new Float64Array(nChain * 3);
    const count = new Float64Array(nChain);
    for (let a = 0; a < nPad; a += 1) {
      if (!t.atom_pad_mask[a]) continue;
      count[chain[a]] += 1;
      for (let x = 0; x < 3; x += 1) com[chain[a] * 3 + x] += c[a * 3 + x];
    }
    for (let k = 0; k < nChain; k += 1) for (let x = 0; x < 3; x += 1) com[k * 3 + x] /= Math.max(count[k], 1);
    const gcom = new Float64Array(nChain * 3);
    for (let k = 0; k < ia.length; k += 1) {
      const d = distance(com, ia[k], ib[k], gcom, 0);
      if (p.buffer - d > 0) {
        total += p.buffer - d;
        if (grad && d > 0) distance(com, ia[k], ib[k], gcom, -weight);
      }
    }
    if (grad) {
      for (let a = 0; a < nPad; a += 1) {
        if (!t.atom_pad_mask[a]) continue;
        const k = chain[a];
        for (let x = 0; x < 3; x += 1) grad[a * 3 + x] += gcom[k * 3 + x] / Math.max(count[k], 1);
      }
    }
    return total;
  }
  if (kind === "InterChainVDWOverlapPotential" || kind === "IntraChainVDWOverlapPotential") {
    const same = kind === "IntraChainVDWOverlapPotential";
    const eligible = same ? t.polymer_steric_atom_mask : t.interchain_steric_atom_mask;
    const keys = new Set(same ? t.polymer_bonded_pair_key : t.interchain_bonded_pair_key);
    const s = 1.0 - p.buffer;
    for (let a = 0; a < nPad; a += 1) {
      if (!eligible[a]) continue;
      for (let b = a + 1; b < nPad; b += 1) {
        if (!eligible[b] || (chain[a] === chain[b]) !== same || keys.has(a * nPad + b)) continue;
        total += overlapPair(c, a, b, (radius[a] + radius[b]) * s, grad, weight);
      }
    }
    return total;
  }
  if (kind === "PoseBustersPotential") {
    const idx = t.rdkit_bounds_index;
    if (!idx.length || !idx[0].length) return 0;
    const bb = f(p.bond_buffer);
    const ab = f(p.angle_buffer);
    const cb = f(p.clash_buffer);
    const mb = Math.min(bb, ab);
    for (let k = 0; k < idx[0].length; k += 1) {
      const bond = !!t.rdkit_bounds_bond_mask[k];
      const ang = !!t.rdkit_bounds_angle_mask[k];
      const lo0 = f(t.rdkit_lower_bounds[k]);
      const hi0 = f(t.rdkit_upper_bounds[k]);
      const buffer = bond && !ang ? bb : !bond && ang ? ab : bond && ang ? mb : cb;
      const lo = f(lo0 * f(1 - buffer));
      const hi = bond || ang ? f(hi0 * f(1 + buffer)) : Infinity;
      const d = distance(c, idx[0][k], idx[1][k], null, 0);
      const [e, de] = flatBottom(d, lo, hi);
      total += e;
      if (grad && de) distance(c, idx[0][k], idx[1][k], grad, de * weight);
    }
    return total;
  }
  if (kind === "ChiralAtomPotential" || kind === "StereoBondPotential" || kind === "PlanarBondPotential") {
    const idx = kind === "ChiralAtomPotential" ? t.chiral_atom_index
      : kind === "StereoBondPotential" ? t.stereo_bond_index : t.planar_improper_index;
    if (!idx.length || !idx[0].length) return 0;
    const b = f(p.buffer);
    for (let k = 0; k < idx[0].length; k += 1) {
      let lo;
      let hi;
      let absolute = false;
      if (kind === "ChiralAtomPotential") {
        const o = !!t.chiral_atom_orientations[k];
        lo = o ? b : -Infinity;
        hi = o ? Infinity : -b;
      } else if (kind === "StereoBondPotential") {
        const o = !!t.stereo_bond_orientations[k];
        lo = o ? f(Math.fround(Math.PI) - b) : -Infinity;
        hi = o ? Infinity : b;
        absolute = true;
      } else {
        lo = -Infinity;
        hi = b;
        absolute = true;
      }
      let energyHere = 0;
      dihedral(c, idx[0][k], idx[1][k], idx[2][k], idx[3][k], grad, (theta) => {
        const v = absolute ? Math.abs(theta) : theta;
        const [e, de] = flatBottom(v, lo, hi);
        energyHere = e;
        return de * weight * (absolute ? Math.sign(theta) : 1);
      });
      total += energyHere;
    }
    return total;
  }
  if (kind === "PolymerLocalClashPotential") {
    const idx = t.polymer_local_clash_index;
    if (!idx[0].length) return 0;
    for (let k = 0; k < idx[0].length; k += 1) total += overlapPair(c, idx[0][k], idx[1][k], p.minimum_distance, grad, weight);
    return total;
  }
  if (kind === "BondLengthPotential") {
    const idx = t.bond_index;
    const lo = t[`bond_lower.${i}`];
    const hi = t[`bond_upper.${i}`];
    for (let k = 0; k < idx[0].length; k += 1) {
      const d = distance(c, idx[0][k], idx[1][k], null, 0);
      const [e, de] = flatBottom(d, lo[k], hi[k]);
      total += e;
      if (grad && de) distance(c, idx[0][k], idx[1][k], grad, de * weight);
    }
    return total;
  }
  if (kind === "BondAnglePotential") {
    const idx = t.angle_index;
    const lo = t[`angle_lower.${i}`];
    const hi = t[`angle_upper.${i}`];
    for (let k = 0; k < idx[0].length; k += 1) {
      let e = 0;
      angle(c, idx[0][k], idx[1][k], idx[2][k], grad, (theta) => { const [v, de] = flatBottom(theta, lo[k], hi[k]); e = v; return de * weight; });
      total += e;
    }
    return total;
  }
  throw new Error(kind);
}

/** Every spec's energy of one particle; `weights` (per spec) scale the gradient added into `grad`. */
export function energies(c, t, p, specs = DEFAULT_SPECS, grad = null, weights = null) {
  const snap = snapshotSpecs(specs);
  return snap.map(([kind], i) => {
    const w = weights ? weights[i] : 1;
    const at = {};
    for (const k of PARAMS) defineOwn(at, k, p[k][i]);
    return energy(kind, i, c, t, at, grad && w !== 0 ? grad : null, w);
  });
}
