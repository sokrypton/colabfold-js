import test from 'node:test';
import assert from 'node:assert/strict';

import { pairFeatures } from '../shared/rfd4p/features.js';
import { Rfd4pEngine } from '../webgpu/rfd4p/engine.js';

function makeMockGpuDevice({ subgroups = true, f16 = true } = {}) {
  const features = new Set();
  if (subgroups) features.add('subgroups');
  if (f16) features.add('shader-f16');
  return {
    features,
    adapterInfo: subgroups ? { subgroupMinSize: 32, subgroupMaxSize: 32 } : {},
    limits: {
      maxStorageBufferBindingSize: 2 * 1024 * 1024 * 1024,
      minStorageBufferOffsetAlignment: 256,
      maxComputeWorkgroupStorageSize: 32768,
    },
    createBuffer(desc) {
      return { ...desc, destroy() {} };
    },
    createShaderModule({ label, code }) {
      return { label, code };
    },
    async createComputePipelineAsync({ label, compute }) {
      return { label, shader: compute.module, getBindGroupLayout() { return {}; } };
    },
    createBindGroup(desc) {
      return { ...desc };
    },
    queue: { writeBuffer() {} },
  };
}

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);
const f2u = (x) => { f32View[0] = x; return u32View[0]; };
const u2f = (u) => { u32View[0] = u >>> 0; return f32View[0]; };

// Exact u32 mirror of the WGSL binary64 integer-emulated pairDist3 helpers
function _add64(a, b) {
  const lo = (a[1] + b[1]) >>> 0;
  const c = lo < a[1] ? 1 : 0;
  return [(a[0] + b[0] + c) >>> 0, lo];
}
function _sub64(a, b) {
  const lo = (a[1] - b[1]) >>> 0;
  const bw = a[1] < b[1] ? 1 : 0;
  return [(a[0] - b[0] - bw) >>> 0, lo];
}
function _mul32to64(a, b) {
  const a0 = a & 0xffff; const a1 = a >>> 16;
  const b0 = b & 0xffff; const b1 = b >>> 16;
  const p00 = (a0 * b0) >>> 0; const p01 = (a0 * b1) >>> 0;
  const p10 = (a1 * b0) >>> 0; const p11 = (a1 * b1) >>> 0;
  const mid = (p01 + p10) >>> 0;
  const mc = mid < p01 ? 0x10000 : 0;
  const lo = (p00 + ((mid << 16) >>> 0)) >>> 0;
  const lc = lo < p00 ? 1 : 0;
  return [(p11 + (mid >>> 16) + mc + lc) >>> 0, lo];
}
function _shl64(v, s) {
  if (s === 0) return [v[0], v[1]];
  if (s < 32) return [((v[0] << s) | (v[1] >>> (32 - s))) >>> 0, (v[1] << s) >>> 0];
  if (s < 64) return [(v[1] << (s - 32)) >>> 0, 0];
  return [0, 0];
}
function _shr64Sticky(v, s) {
  if (s === 0) return [v[0], v[1], 0];
  if (s < 32) {
    const st = (v[1] & (((1 << s) - 1) >>> 0)) !== 0 ? 1 : 0;
    return [v[0] >>> s, ((v[0] << (32 - s)) | (v[1] >>> s)) >>> 0, st];
  }
  if (s < 64) {
    const s2 = s - 32;
    const st = v[1] !== 0 || (s2 > 0 && (v[0] & (((1 << s2) - 1) >>> 0)) !== 0) ? 1 : 0;
    return [0, v[0] >>> s2, st];
  }
  return [0, 0, (v[0] !== 0 || v[1] !== 0) ? 1 : 0];
}
function _f32ToF64(u) {
  const sign = (u & 0x80000000) >>> 0;
  const e = (u >>> 23) & 0xff;
  const m = u & 0x7fffff;
  if (e === 0) {
    if (m === 0) return [sign, 0];
    const sh = Math.clz32(m) - 8;
    const mn = ((m << sh) & 0x7fffff) >>> 0;
    const e64 = (897 - sh) >>> 0;
    return [(sign | (e64 << 20) | (mn >>> 3)) >>> 0, (mn << 29) >>> 0];
  }
  if (e === 255) return [(sign | 0x7ff00000 | (m >>> 3)) >>> 0, (m << 29) >>> 0];
  const e64 = (e + 896) >>> 0;
  return [(sign | (e64 << 20) | (m >>> 3)) >>> 0, (m << 29) >>> 0];
}
function _f64Pack(sign, expIn, mIn, rbit, sticky) {
  let m = mIn;
  let exp = expIn;
  if (rbit !== 0 && (sticky !== 0 || (m[1] & 1) !== 0)) {
    m = _add64(m, [0, 1]);
    if (m[0] === 0x00200000) { m = [0x00100000, 0]; exp += 1; }
  }
  if (exp >= 2047) return [(sign | 0x7ff00000) >>> 0, 0];
  if (exp <= 0) return [sign >>> 0, 0];
  return [(sign | ((exp >>> 0) << 20) | (m[0] & 0xfffff)) >>> 0, m[1]];
}
function _f64Add(a, b) {
  const sa = (a[0] & 0x80000000) >>> 0; const sb = (b[0] & 0x80000000) >>> 0;
  const ea = (a[0] >>> 20) & 0x7ff; const eb = (b[0] >>> 20) & 0x7ff;
  const maHi = a[0] & 0xfffff; const maLo = a[1];
  const mbHi = b[0] & 0xfffff; const mbLo = b[1];
  if (ea === 2047 || eb === 2047) {
    if (ea === 2047 && (maHi !== 0 || maLo !== 0)) return [0x7ff80000, 0];
    if (eb === 2047 && (mbHi !== 0 || mbLo !== 0)) return [0x7ff80000, 0];
    if (ea === 2047 && eb === 2047 && sa !== sb) return [0x7ff80000, 0];
    return ea === 2047 ? a : b;
  }
  if (ea === 0 && maHi === 0 && maLo === 0) {
    if (eb === 0 && mbHi === 0 && mbLo === 0) return [(sa & sb) >>> 0, 0];
    return b;
  }
  if (eb === 0 && mbHi === 0 && mbLo === 0) return a;
  const aGt = ea > eb || (ea === eb && (maHi > mbHi || (maHi === mbHi && maLo >= mbLo)));
  const sA = aGt ? sa : sb; const sB = aGt ? sb : sa;
  const eA = aGt ? ea : eb; const eB = aGt ? eb : ea;
  const mA = [(aGt ? maHi : mbHi) | 0x00100000, aGt ? maLo : mbLo];
  const mB = [(aGt ? mbHi : maHi) | 0x00100000, aGt ? mbLo : maLo];
  const diff = eA - eB;
  if (sA === sB) {
    const aS = _shl64(mA, 2);
    const bS = _shr64Sticky(_shl64(mB, 2), diff);
    let r = _add64(aS, [bS[0], bS[1]]);
    let st = bS[2];
    let exp = eA;
    if ((r[0] & 0x00800000) !== 0) {
      st |= r[1] & 1;
      const sh = _shr64Sticky(r, 1);
      r = [sh[0], sh[1]];
      exp += 1;
    }
    const rbit = (r[1] >>> 1) & 1;
    const sticky = (r[1] & 1) | st;
    const sh2 = _shr64Sticky(r, 2);
    return _f64Pack(sA, exp, [sh2[0], sh2[1]], rbit, sticky);
  }
  if (diff === 0 && mA[0] === mB[0] && mA[1] === mB[1]) return [0, 0];
  const aS = _shl64(mA, 3);
  const bS = _shr64Sticky(_shl64(mB, 3), diff);
  const bAdj = [bS[0], (bS[1] | bS[2]) >>> 0];
  let r = _sub64(aS, bAdj);
  const lz = r[0] !== 0 ? Math.clz32(r[0]) : 32 + Math.clz32(r[1]);
  let exp = eA;
  if (lz > 8) {
    const sh = lz - 8;
    r = _shl64(r, sh);
    exp -= sh;
  }
  const rbit = (r[1] >>> 2) & 1;
  const sticky = (r[1] & 3) !== 0 ? 1 : 0;
  const sh3 = _shr64Sticky(r, 3);
  return _f64Pack(sA, exp, [sh3[0], sh3[1]], rbit, sticky);
}
function _f64Sub(a, b) {
  return _f64Add(a, [(b[0] ^ 0x80000000) >>> 0, b[1]]);
}
function _f64Sq(a) {
  const e = (a[0] >>> 20) & 0x7ff;
  const mHi = a[0] & 0xfffff; const mLo = a[1];
  if (e === 2047) return (mHi !== 0 || mLo !== 0) ? [0x7ff80000, 0] : [0x7ff00000, 0];
  if (e === 0 && mHi === 0 && mLo === 0) return [0, 0];
  const ah = (mHi | 0x00100000) >>> 0; const al = mLo;
  const ll = _mul32to64(al, al);
  const hl = _mul32to64(ah, al);
  const hh = _mul32to64(ah, ah);
  const dhl = [((hl[0] << 1) | (hl[1] >>> 31)) >>> 0, (hl[1] << 1) >>> 0];
  const t1 = _add64([0, ll[0]], dhl);
  const top = _add64(hh, [0, t1[0]]);
  const w3 = top[0]; const w2 = top[1]; const w1 = t1[1];
  let exp = 2 * e - 1023;
  let m; let rbit; let sticky;
  if ((w3 & 0x200) !== 0) {
    exp += 1;
    m = [((w3 << 11) | (w2 >>> 21)) >>> 0, ((w2 << 11) | (w1 >>> 21)) >>> 0];
    rbit = (w1 >>> 20) & 1;
    sticky = ((w1 & 0xfffff) !== 0 || ll[1] !== 0) ? 1 : 0;
  } else {
    m = [((w3 << 12) | (w2 >>> 20)) >>> 0, ((w2 << 12) | (w1 >>> 20)) >>> 0];
    rbit = (w1 >>> 19) & 1;
    sticky = ((w1 & 0x7ffff) !== 0 || ll[1] !== 0) ? 1 : 0;
  }
  return _f64Pack(0, exp, m, rbit, sticky);
}
function _f64ToF32Bits(a) {
  const sign = (a[0] & 0x80000000) >>> 0;
  const e = (a[0] >>> 20) & 0x7ff;
  const mHi = a[0] & 0xfffff; const mLo = a[1];
  if (e === 2047) return (mHi !== 0 || mLo !== 0) ? 0x7fc00000 : ((sign | 0x7f800000) >>> 0);
  if (e === 0 && mHi === 0 && mLo === 0) return sign;
  const exp32 = e - 896;
  if (exp32 >= 255) return (sign | 0x7f800000) >>> 0;
  const m = [(mHi | 0x00100000) >>> 0, mLo];
  if (exp32 > 0) {
    let mant = ((m[0] << 3) | (m[1] >>> 29)) >>> 0;
    const rbit = (m[1] >>> 28) & 1;
    const sticky = (m[1] & 0x0fffffff) !== 0 ? 1 : 0;
    let outExp = exp32;
    if (rbit !== 0 && (sticky !== 0 || (mant & 1) !== 0)) {
      mant = (mant + 1) >>> 0;
      if (mant === 0x1000000) { mant = 0x800000; outExp += 1; }
    }
    if (outExp >= 255) return (sign | 0x7f800000) >>> 0;
    return (sign | ((outExp >>> 0) << 23) | (mant & 0x7fffff)) >>> 0;
  }
  const sh = 30 - exp32;
  if (sh > 53) return sign;
  const shifted = _shr64Sticky(m, sh - 1);
  let mant = shifted[1] >>> 1;
  const rbit = shifted[1] & 1;
  if (rbit !== 0 && (shifted[2] !== 0 || (mant & 1) !== 0)) mant = (mant + 1) >>> 0;
  if (mant === 0x800000) return (sign | 0x00800000) >>> 0;
  return (sign | mant) >>> 0;
}
function _f32SqrtExact(u) {
  if (u === 0 || (u & 0x7f800000) === 0x7f800000) return u2f(u);
  const e = (u >>> 23) & 0xff;
  let m; let E;
  if (e === 0) {
    const lz = Math.clz32(u);
    m = (u << (lz - 8)) >>> 0;
    E = -118 - lz;
  } else {
    m = ((u & 0x7fffff) | 0x800000) >>> 0;
    E = e - 127;
  }
  if ((E & 1) !== 0) { m = (m << 1) >>> 0; E -= 1; }
  const ah = m >>> 7;
  const al = (m << 25) >>> 0;
  let q = 0x1000000;
  for (let bit = 0x800000; bit !== 0; bit >>>= 1) {
    const cand = (q | bit) >>> 0;
    const cc = _mul32to64(cand, cand);
    if (cc[0] < ah || (cc[0] === ah && cc[1] <= al)) q = cand;
  }
  let mant = ((q >>> 1) + (q & 1)) >>> 0;
  let outExp = (E >> 1) + 127;
  if (mant === 0x1000000) { mant = 0x800000; outExp += 1; }
  return u2f((((outExp >>> 0) << 23) | (mant & 0x7fffff)) >>> 0);
}
function wgslPairDist3(ix, iy, iz, jx, jy, jz) {
  const dx = _f64Sub(_f32ToF64(f2u(ix)), _f32ToF64(f2u(jx)));
  const dy = _f64Sub(_f32ToF64(f2u(iy)), _f32ToF64(f2u(jy)));
  const dz = _f64Sub(_f32ToF64(f2u(iz)), _f32ToF64(f2u(jz)));
  const sq = _f64Add(_f64Add(_f64Sq(dx), _f64Sq(dy)), _f64Sq(dz));
  return _f32SqrtExact(_f64ToF32Bits(sq));
}

function cpuPairBin(p0, p1, dist) {
  const pf = pairFeatures(
    { padding_mask: new Uint8Array([1, 1]) },
    { n: 2, caNm: new Float32Array([...p0, ...p1]), feats: ['xt_bb_ca_pair_dists'], dist },
  );
  for (let b = 0; b < dist.dim; b += 1) {
    if (pf.data[dist.dim + b] === 1) return b;
  }
  return -1;
}

test('WebGPU pairToBias zInitAda emits exact binary64 pairDist3 and bit-exact CPU _distLim table', async () => {
  const dev = makeMockGpuDevice();
  const eng = new Rfd4pEngine(dev);
  const step = await eng.pairToBias({
    z: eng.buffer('z', 4 * 384),
    wBias: eng.weight('wb', new Float32Array(12 * 384), true),
    bias: eng.buffer('b', 12 * 4),
    rows: 4,
    nn: 4,
    zInitAda: {
      wLnBins: eng.weight('wln', new Float32Array(31 * 384), false),
      gb: eng.buffer('gb', 2 * 384),
      zStatic: eng.buffer('zs', 4 * 384),
      seqF: eng.buffer('sf', 2 * 16),
      n: 2,
      seqStride: 16,
    },
  });
  const code = step.pipeline.shader.code;

  // Must use exact binary64 integer emulation without hardware fma or f32 coordinate pre-subtraction
  assert.doesNotMatch(code, /\bfma\(/);
  assert.doesNotMatch(code, /seqF\[ri_0\] - seqF\[rj_0\]/);
  assert.doesNotMatch(code, /0\.1 \+ \(2\.9 \* f32\(lane\)\) \/ 28\.0/);
  assert.match(code, /fn _f32ToF64\(/);
  assert.match(code, /fn _f64Sub\(/);
  assert.match(code, /fn _f64Sq\(/);
  assert.match(code, /fn _f64Add\(/);
  assert.match(code, /fn _f64ToF32Bits\(/);
  assert.match(code, /fn _f32SqrtExact\(/);
  assert.match(code, /fn pairDist3\(/);
  assert.match(code, /pairDist3\(seqF\[ri_0\], seqF\[ri_0 \+ 1u\], seqF\[ri_0 \+ 2u\], seqF\[rj_0\], seqF\[rj_0 \+ 1u\], seqF\[rj_0 \+ 2u\]\)/);

  // Extract emitted _distLim literals and verify bit-for-bit equality against CPU pairFeatures limits
  const limMatch = code.match(/var<private> _distLim: array<f32, 29> = array<f32, 29>\((.+)\);/);
  assert.ok(limMatch, 'must emit exact 29-element _distLim table');
  const emittedLimits = limMatch[1].split(',').map((s) => {
    const m = s.trim().match(/^f32\((.+)\)$/);
    assert.ok(m, `unexpected limit literal ${s}`);
    return Math.fround(Number(m[1]));
  });
  assert.equal(emittedLimits.length, 29);
  const cpuLimits = new Float32Array(29);
  for (let k = 0; k < 29; k += 1) cpuLimits[k] = 0.1 + ((3.0 - 0.1) * k) / 28;
  for (let k = 0; k < 29; k += 1) {
    assert.equal(f2u(emittedLimits[k]), f2u(cpuLimits[k]), `_distLim[${k}] must match CPU Float32Array bit-for-bit`);
  }

  // Verify stock {min:0.1, max:3.0, dim:30} boundary counterexamples:
  // 1) All 29 limit boundaries at exact limit and +1 ULP (13 of these diverged with f32 limit arithmetic)
  // 2) f32 subtraction rounding divergence at k=0: ix=f32(0.1), jx=-2^-28 (f32 dx > 0.1, f64 dx^2 rounds back to 0.1^2)
  const stockDist = { min: 0.1, max: 3.0, dim: 30 };
  const stockCases = [
    [[Math.fround(0.1), 0, 0], [-(2 ** -28), 0, 0], 0],
  ];
  for (let k = 0; k < 29; k += 1) {
    stockCases.push([[0, 0, 0], [cpuLimits[k], 0, 0], k]);
    stockCases.push([[0, 0, 0], [u2f(f2u(cpuLimits[k]) + 1), 0, 0], k + 1]);
  }
  for (const [p0, p1, expectedBin] of stockCases) {
    const r = wgslPairDist3(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
    let gpuBin = 0;
    for (let k = 0; k < emittedLimits.length; k += 1) {
      if (emittedLimits[k] < r) gpuBin = k + 1;
    }
    const cpuBin = cpuPairBin(p0, p1, stockDist);
    assert.equal(cpuBin, expectedBin);
    assert.equal(gpuBin, cpuBin, `stock bin mismatch for ${JSON.stringify([p0, p1])}`);
  }
});

test('pairDist3 binary64 integer emulation matches CPU Math.fround(Math.sqrt(Math.fround(sq))) bit-for-bit', () => {
  // Four boundary counterexamples on {min: 0, max: 1, dim: 27} (subnormal, FMA-sensitive, cancellation, rounding)
  const dist27 = { min: 0, max: 1, dim: 27 };
  const lim27 = new Float32Array(26);
  for (let k = 0; k < 26; k += 1) lim27[k] = (1 * k) / 25;
  const boundaryCases = [
    [[0, 0, 0], [0.00005, 0.2, 0], 5],
    [[0, 0, 0], [u2f(0x3e4ccccd), u2f(0x3877af59), u2f(0x3680004d)], 6],
    [[0, 0, 0], [2 ** -75, 2 ** -75, 2 ** -75], 1],
    [[Math.fround(0.2), 0, 0], [-(2 ** -27), 0, 0], 5],
  ];
  for (const [p0, p1, expectedBin] of boundaryCases) {
    const a = new Float32Array(p0);
    const b = new Float32Array(p1);
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    const cpuR = Math.fround(Math.sqrt(Math.fround(dx * dx + dy * dy + dz * dz)));
    const gpuR = wgslPairDist3(a[0], a[1], a[2], b[0], b[1], b[2]);
    assert.equal(f2u(gpuR), f2u(cpuR), `distance bits mismatch for ${JSON.stringify([p0, p1])}`);
    let gpuBin = 0;
    for (let k = 0; k < lim27.length; k += 1) if (lim27[k] < gpuR) gpuBin = k + 1;
    assert.equal(cpuPairBin(p0, p1, dist27), expectedBin);
    assert.equal(gpuBin, expectedBin);
  }

  // Deterministic fuzz across normal, tiny, subnormal, and cancellation pairs: 0 ULP tolerance
  let state = 0x12345678;
  const nextU32 = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state;
  };
  const scales = [1, 1e-3, 1e-18, 2 ** -75, 1e10];
  for (let i = 0; i < 500; i += 1) {
    const sc = scales[i % scales.length];
    const coords = new Float32Array(6);
    for (let c = 0; c < 6; c += 1) {
      coords[c] = ((nextU32() / 0xffffffff) * 2 - 1) * sc;
    }
    const dx = coords[0] - coords[3];
    const dy = coords[1] - coords[4];
    const dz = coords[2] - coords[5];
    const cpuR = Math.fround(Math.sqrt(Math.fround(dx * dx + dy * dy + dz * dz)));
    const gpuR = wgslPairDist3(coords[0], coords[1], coords[2], coords[3], coords[4], coords[5]);
    assert.equal(f2u(gpuR), f2u(cpuR), `fuzz mismatch at i=${i}`);
  }
});
