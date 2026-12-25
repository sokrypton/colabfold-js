/**
 * A small WebGPU op library for RFD4-Proteina: every op is RECORDED once (pipeline, bind group, uniform block)
 * and replayed, so a sampling step allocates nothing. Patterned on LocalFold's BioEmu2 recorder
 * (`../localfold/webgpu/bioemu2/ops.js`, whose tiled GEMM this adapts).
 *
 * Activations are float32. Weights are float32, or float16 packed two to a u32 (`half`), unpacked with the core
 * `unpack2x16float` (or staged as `f16` in workgroup memory when `shader-f16` is available).
 *
 * Every kernel that folds its workgroup index (`wid.x + wid.y * 65535u`) guards it against the real count before
 * touching a buffer (AGENTS.md).
 */

import { compilerText } from '../runtime/wgsl-compat.js';

const MAX_X = 65535;
const STORAGE = 0x80;
const COPY_SRC = 0x4;
const COPY_DST = 0x8;
const UNIFORM = 0x40;
const MAP_READ = 0x1;

/** Fold `groups` workgroups into (x, y) under the per-dimension limit. */
export function fold2(groups) {
  if (groups <= MAX_X) return [Math.max(groups, 1), 1];
  return [MAX_X, Math.ceil(groups / MAX_X)];
}

/**
 * C = alpha * A . B^T (+ bias) [act] (+ C), over (b0, b1) batches, every operand addressed by strides.
 * A (m, k) at offA + b0 sA0 + b1 sA1 + m sAm + k sAk; B (n, k) likewise; C (m, n) likewise.
 * 64 x 128 tile, 256 lanes of 4 x 8 (two vec4s per row), K in steps of 16, vec4 shared-memory panels
 * padded to 17 and 33 vec4s per k-row to eliminate shared-memory bank conflicts.
 * `half` B: float16 packed along k (sBk = 1, even offsets); `b16`: B panel staged as vec4<f16>.
 */
function gemmSource(half, b16 = false, pair = null, gate = false, aF16 = false, cF16 = false, gF16 = false, fullK = false, vecEpilogue = false, addOnly = false, gSigm = true, hasAlpha = false, hasBias = false, actType = 0, acc = false, inLn = false, variant = null, vecA = false, vecB = false, noSubgroups = false, bF16 = aF16) {
  const rows = [0, 1, 2, 3];
  const EA = aF16 ? 'f16' : 'f32';
  const EB = b16 ? 'f16' : 'f32';
  // Elementwise B type is tracked independently of A; packed (`half`) B is read as words.
  const EBelem = bF16 ? 'f16' : 'f32';
  const isBase = Boolean(variant?.baseline);
  const useShufTa2 = Boolean(!isBase && !noSubgroups && (variant?.shufTa2 ?? true) && vecA);
  const useShufTa = useShufTa2;
  const useVecB = Boolean(!isBase && !noSubgroups && (variant?.vecB ?? true) && vecB && half);
  const usePrefA = Boolean(!isBase && (variant?.prefAll ?? true) && useShufTa && useVecB && b16);
  const usePrefB = Boolean(!isBase && (variant?.prefAll ?? true) && useVecB && b16);
  const EC = (vecEpilogue || pair?.cVec4) ? ((pair?.cF16 ?? cF16) ? 'vec2<u32>' : 'vec4<f32>') : ((pair?.cF16 ?? cF16) ? 'f16' : 'f32');
  const EG = vecEpilogue ? (gF16 ? 'vec2<u32>' : 'vec4<f32>') : (gF16 ? 'f16' : 'f32');
  const useF16 = b16 || aF16 || bF16 || cF16 || gF16 || Boolean(pair?.cF16);
  const useSubgroups = (inLn && !noSubgroups) || useShufTa || useVecB;
  return `${useF16 ? 'enable f16;\n' : ''}${useSubgroups ? 'enable subgroups;\n' : ''}
struct P { m: u32, n: u32, k: u32, b1: u32,
  offA: u32, sA0: u32, sA1: u32, sAm: u32, sAk: u32,
  offB: u32, sB0: u32, sB1: u32, sBn: u32, sBk: u32,
  offC: u32, sC0: u32, sC1: u32, sCm: u32, sCn: u32,
  bias: u32, act: u32, accumulate: u32, alpha: f32, batches: u32,
  gOff: u32, gStride: u32, gSigm: u32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<${useShufTa ? `vec4<${EA}>` : EA}>;
@group(0) @binding(2) var<storage, read> b: array<${useVecB ? 'vec4<u32>' : (half ? 'u32' : EBelem)}>;
@group(0) @binding(3) var<storage, read_write> c: array<${EC}>;
@group(0) @binding(4) var<storage, read> bias: array<${vecEpilogue ? 'vec4<f32>' : 'f32'}>;
${gate ? `@group(0) @binding(5) var<storage, read> gsc: array<${EG}>;` : ''}
${vecEpilogue && (cF16 || gF16) ? `fn unpack4f16(u: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(vec4<f16>(bitcast<vec2<f16>>(u.x), bitcast<vec2<f16>>(u.y)));
}
fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
${pair ? `${pair.decls ?? ''}
fn bRow(v: u32) -> u32 { ${pair.bRow ?? 'return v;'} }
${pair.body}` : 'fn bRow(v: u32) -> u32 { return v; }'}
var<workgroup> ta: array<vec4<${EB}>, ${16 * 17}>;
var<workgroup> tb: array<vec4<${EB}>, ${16 * 33}>;
${inLn && noSubgroups ? 'var<workgroup> lnRed: array<vec4<f32>, 128>;' : ''}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let tilesN = (p.n + 127u) / 128u;
  let tilesM = (p.m + 63u) / 64u;
  let flat = wid.x + wid.y * 65535u;
  ${pair || !hasBias ? '_ = bias[0];' : ''}
  let batch = flat / (tilesN * tilesM);
  let inBatch = batch < p.batches;
  let tile = flat % (tilesN * tilesM);
  let m0 = (tile / tilesN) * 64u;
  let n0 = (tile % tilesN) * 128u;
  let b0 = batch / p.b1;
  let b1 = batch % p.b1;
  let baseA = p.offA + b0 * p.sA0 + b1 * p.sA1;
  let baseB = p.offB + b0 * p.sB0 + b1 * p.sB1;
  let tm4 = li / 16u;
  let tx = li % 16u;
  let tm = tm4 * 4u;
  let tn0 = tx * 4u;
  let tn1 = tn0 + 64u;
  var acc_0_0 = vec4<f32>(0.0); var acc_0_1 = vec4<f32>(0.0);
  var acc_1_0 = vec4<f32>(0.0); var acc_1_1 = vec4<f32>(0.0);
  var acc_2_0 = vec4<f32>(0.0); var acc_2_1 = vec4<f32>(0.0);
  var acc_3_0 = vec4<f32>(0.0); var acc_3_1 = vec4<f32>(0.0);
  ${inLn ? 'var sumA = vec4<f32>(0.0);\n  var sqSumA = vec4<f32>(0.0);' : ''}
  ${useShufTa2 ? `let rSubA = tx & 3u;
  let kSubA4 = tx >> 2u;
  let rowA = m0 + tm + rSubA;
  let aValid = inBatch && (rowA < p.m);
  let aBase4 = (baseA + min(rowA, p.m - 1u) * p.sAm) / 4u + kSubA4;
  let taWrite = tx * 17u + tm4;` : `let kkA = li % 16u;
  let r4A = li / 16u;
  let rowA0 = m0 + r4A * 4u;
  let aBase0 = baseA + rowA0 * p.sAm + kkA * p.sAk;
  let fullA = rowA0 + 3u < p.m;
  let taWrite = kkA * 17u + r4A;`}
  ${useVecB ? `let r4B = li / 8u;
  let kHalfB = (li / 4u) & 1u;
  let rSubB = li & 3u;
  let rowB = n0 + r4B * 4u + rSubB;
  let bValid = inBatch && (rowB < p.n);
  let bBase8 = (baseB + bRow(min(rowB, p.n - 1u)) * p.sBn) / 8u + kHalfB;
  let kkB = kHalfB * 8u + rSubB * 2u;
  let tbWrite0 = kkB * 33u + r4B;` : half ? `let kkB = (li % 8u) * 2u;
  let r4B = li / 8u;
  let rowB0 = n0 + r4B * 4u;
  let bRowBase = baseB + bRow(rowB0) * p.sBn;
  let sBnHalf = p.sBn / 2u;
  let bBase0 = (bRowBase + kkB) / 2u;
  let fullB = rowB0 + 3u < p.n;
  let tbWrite0 = kkB * 33u + r4B;
  let tbWrite1 = (kkB + 1u) * 33u + r4B;` : ''}
  ${usePrefA ? `var aPref = select(vec4<${EA}>(0.0), a[aBase4], aValid);` : ''}
  ${usePrefB ? `var bPref = select(vec4<u32>(0u), b[bBase8], bValid);` : ''}
  for (var k0 = 0u; k0 < p.k; k0 += 16u) {
    ${fullK ? '' : 'let fullK = inBatch && (k0 + 16u <= p.k);'}
    ${useShufTa ? `{
      let aVec = ${usePrefA ? 'aPref' : `select(vec4<${EA}>(0.0), a[aBase4 + k0 / 4u], aValid)`};
      let av = vec4<${EB}>(aVec);
      let s0 = select(vec2<${EB}>(av.x, av.z), vec2<${EB}>(av.y, av.w), (rSubA & 1u) == 0u);
      let q0 = subgroupShuffleXor(s0, 1u);
      let t = select(vec4<${EB}>(av.x, q0.x, av.z, q0.y), vec4<${EB}>(q0.x, av.y, q0.y, av.w), (rSubA & 1u) != 0u);
      let s1 = select(t.xy, t.zw, (rSubA & 2u) == 0u);
      let q1 = subgroupShuffleXor(s1, 2u);
      let u = select(vec4<${EB}>(t.xy, q1), vec4<${EB}>(q1, t.zw), (rSubA & 2u) != 0u);
      ${inLn ? 'let vf = vec4<f32>(u); sumA += vf; sqSumA += vf * vf;' : ''}
      ta[taWrite] = u;
    }` : `{
      var v = vec4<${EB}>(0.0);
      if (${fullK ? 'inBatch' : 'fullK || (inBatch && k0 + kkA < p.k)'}) {
        let aOff = aBase0 + k0${fullK ? '' : ' * p.sAk'};
        if (fullA) {
          v = vec4<${EB}>(${EB}(a[aOff]), ${EB}(a[aOff + p.sAm]), ${EB}(a[aOff + 2u * p.sAm]), ${EB}(a[aOff + 3u * p.sAm]));
        } else {
          if (rowA0 < p.m) { v.x = ${EB}(a[aOff]); }
          if (rowA0 + 1u < p.m) { v.y = ${EB}(a[aOff + p.sAm]); }
          if (rowA0 + 2u < p.m) { v.z = ${EB}(a[aOff + 2u * p.sAm]); }
          if (rowA0 + 3u < p.m) { v.w = ${EB}(a[aOff + 3u * p.sAm]); }
        }
      }
      ${inLn ? 'let vf = vec4<f32>(v); sumA += vf; sqSumA += vf * vf;' : ''}
      ta[taWrite] = v;
    }`}
    ${useVecB ? `{
      let w = ${usePrefB ? 'bPref' : `select(vec4<u32>(0u), b[bBase8 + k0 / 8u], bValid)`};
      let s0 = select(vec2<u32>(w.x, w.z), vec2<u32>(w.y, w.w), (rSubB & 1u) == 0u);
      let q0 = subgroupShuffleXor(s0, 1u);
      let t = select(vec4<u32>(w.x, q0.x, w.z, q0.y), vec4<u32>(q0.x, w.y, q0.y, w.w), (rSubB & 1u) != 0u);
      let s1 = select(t.xy, t.zw, (rSubB & 2u) == 0u);
      let q1 = subgroupShuffleXor(s1, 2u);
      let u = select(vec4<u32>(t.xy, q1), vec4<u32>(q1, t.zw), (rSubB & 2u) != 0u);
      ${b16 ? `let p0 = bitcast<vec2<f16>>(u.x);
      let p1 = bitcast<vec2<f16>>(u.y);
      let p2 = bitcast<vec2<f16>>(u.z);
      let p3 = bitcast<vec2<f16>>(u.w);
      tb[tbWrite0] = vec4<f16>(p0.x, p1.x, p2.x, p3.x);
      tb[tbWrite0 + 33u] = vec4<f16>(p0.y, p1.y, p2.y, p3.y);` : `let p0 = unpack2x16float(u.x);
      let p1 = unpack2x16float(u.y);
      let p2 = unpack2x16float(u.z);
      let p3 = unpack2x16float(u.w);
      tb[tbWrite0] = vec4<f32>(p0.x, p1.x, p2.x, p3.x);
      tb[tbWrite0 + 33u] = vec4<f32>(p0.y, p1.y, p2.y, p3.y);`}
    }` : half ? `{
      var lo = vec4<${EB}>(0.0);
      var hi = vec4<${EB}>(0.0);
      if (${fullK ? 'inBatch' : 'fullK'}) {
        let bOff = bBase0 + (k0 / 2u);
        ${b16 ? `if (fullB) {
          let p0 = bitcast<vec2<f16>>(b[bOff]);
          let p1 = bitcast<vec2<f16>>(b[bOff + sBnHalf]);
          let p2 = bitcast<vec2<f16>>(b[bOff + 2u * sBnHalf]);
          let p3 = bitcast<vec2<f16>>(b[bOff + 3u * sBnHalf]);
          lo = vec4<f16>(p0.x, p1.x, p2.x, p3.x);
          hi = vec4<f16>(p0.y, p1.y, p2.y, p3.y);
        } else {
          if (rowB0 < p.n) { let p0 = bitcast<vec2<f16>>(b[bOff]); lo.x = p0.x; hi.x = p0.y; }
          if (rowB0 + 1u < p.n) { let p1 = bitcast<vec2<f16>>(b[bOff + sBnHalf]); lo.y = p1.x; hi.y = p1.y; }
          if (rowB0 + 2u < p.n) { let p2 = bitcast<vec2<f16>>(b[bOff + 2u * sBnHalf]); lo.z = p2.x; hi.z = p2.y; }
          if (rowB0 + 3u < p.n) { let p3 = bitcast<vec2<f16>>(b[bOff + 3u * sBnHalf]); lo.w = p3.x; hi.w = p3.y; }
        }` : `if (fullB) {
          let p0 = unpack2x16float(b[bOff]);
          let p1 = unpack2x16float(b[bOff + sBnHalf]);
          let p2 = unpack2x16float(b[bOff + 2u * sBnHalf]);
          let p3 = unpack2x16float(b[bOff + 3u * sBnHalf]);
          lo = vec4<f32>(p0.x, p1.x, p2.x, p3.x);
          hi = vec4<f32>(p0.y, p1.y, p2.y, p3.y);
        } else {
          if (rowB0 < p.n) { let p0 = unpack2x16float(b[bOff]); lo.x = p0.x; hi.x = p0.y; }
          if (rowB0 + 1u < p.n) { let p1 = unpack2x16float(b[bOff + sBnHalf]); lo.y = p1.x; hi.y = p1.y; }
          if (rowB0 + 2u < p.n) { let p2 = unpack2x16float(b[bOff + 2u * sBnHalf]); lo.z = p2.x; hi.z = p2.y; }
          if (rowB0 + 3u < p.n) { let p3 = unpack2x16float(b[bOff + 3u * sBnHalf]); lo.w = p3.x; hi.w = p3.y; }
        }`}
      }${fullK ? '' : ` else if (inBatch && k0 + kkB < p.k) {
        let hasHi = k0 + kkB + 1u < p.k;
        let bOff = bBase0 + (k0 / 2u);
        ${b16 ? `if (fullB) {
          let p0 = bitcast<vec2<f16>>(b[bOff]);
          let p1 = bitcast<vec2<f16>>(b[bOff + sBnHalf]);
          let p2 = bitcast<vec2<f16>>(b[bOff + 2u * sBnHalf]);
          let p3 = bitcast<vec2<f16>>(b[bOff + 3u * sBnHalf]);
          lo = vec4<f16>(p0.x, p1.x, p2.x, p3.x);
          if (hasHi) { hi = vec4<f16>(p0.y, p1.y, p2.y, p3.y); }
        } else {
          if (rowB0 < p.n) { let p0 = bitcast<vec2<f16>>(b[bOff]); lo.x = p0.x; if (hasHi) { hi.x = p0.y; } }
          if (rowB0 + 1u < p.n) { let p1 = bitcast<vec2<f16>>(b[bOff + sBnHalf]); lo.y = p1.x; if (hasHi) { hi.y = p1.y; } }
          if (rowB0 + 2u < p.n) { let p2 = bitcast<vec2<f16>>(b[bOff + 2u * sBnHalf]); lo.z = p2.x; if (hasHi) { hi.z = p2.y; } }
          if (rowB0 + 3u < p.n) { let p3 = bitcast<vec2<f16>>(b[bOff + 3u * sBnHalf]); lo.w = p3.x; if (hasHi) { hi.w = p3.y; } }
        }` : `if (fullB) {
          let p0 = unpack2x16float(b[bOff]);
          let p1 = unpack2x16float(b[bOff + sBnHalf]);
          let p2 = unpack2x16float(b[bOff + 2u * sBnHalf]);
          let p3 = unpack2x16float(b[bOff + 3u * sBnHalf]);
          lo = vec4<f32>(p0.x, p1.x, p2.x, p3.x);
          if (hasHi) { hi = vec4<f32>(p0.y, p1.y, p2.y, p3.y); }
        } else {
          if (rowB0 < p.n) { let p0 = unpack2x16float(b[bOff]); lo.x = p0.x; if (hasHi) { hi.x = p0.y; } }
          if (rowB0 + 1u < p.n) { let p1 = unpack2x16float(b[bOff + sBnHalf]); lo.y = p1.x; if (hasHi) { hi.y = p1.y; } }
          if (rowB0 + 2u < p.n) { let p2 = unpack2x16float(b[bOff + 2u * sBnHalf]); lo.z = p2.x; if (hasHi) { hi.z = p2.y; } }
          if (rowB0 + 3u < p.n) { let p3 = unpack2x16float(b[bOff + 3u * sBnHalf]); lo.w = p3.x; if (hasHi) { hi.w = p3.y; } }
        }`}
      }`}
      tb[tbWrite0] = lo;
      tb[tbWrite1] = hi;
    }` : `for (var e = 0u; e < 2u; e += 1u) {
      let slot = li + e * 256u;
      let kk = slot % 16u;
      let r4 = slot / 16u;
      let k = k0 + kk;
      var v = vec4<f32>(0.0);
      if (${fullK ? 'inBatch' : 'inBatch && k < p.k'}) {
        let row0 = n0 + r4 * 4u;
        let bAddr0 = baseB + bRow(row0) * p.sBn + k * p.sBk;
        if (row0 + 3u < p.n) {
          v = vec4<f32>(f32(b[bAddr0]), f32(b[bAddr0 + p.sBn]), f32(b[bAddr0 + 2u * p.sBn]), f32(b[bAddr0 + 3u * p.sBn]));
        } else {
          if (row0 < p.n) { v.x = f32(b[bAddr0]); }
          if (row0 + 1u < p.n) { v.y = f32(b[bAddr0 + p.sBn]); }
          if (row0 + 2u < p.n) { v.z = f32(b[bAddr0 + 2u * p.sBn]); }
          if (row0 + 3u < p.n) { v.w = f32(b[bAddr0 + 3u * p.sBn]); }
        }
      }
      tb[kk * 33u + r4] = vec4<${EB}>(v);
    }`}
    workgroupBarrier();
    ${Array.from({ length: 16 }, (_, kk) => `{
      let av = vec4<f32>(ta[${kk * 17}u + tm4]);
      let bv0 = vec4<f32>(tb[${kk * 33}u + tx]);
      let bv1 = vec4<f32>(tb[${kk * 33 + 16}u + tx]);
      acc_0_0 = fma(vec4<f32>(av.x), bv0, acc_0_0); acc_0_1 = fma(vec4<f32>(av.x), bv1, acc_0_1);
      acc_1_0 = fma(vec4<f32>(av.y), bv0, acc_1_0); acc_1_1 = fma(vec4<f32>(av.y), bv1, acc_1_1);
      acc_2_0 = fma(vec4<f32>(av.z), bv0, acc_2_0); acc_2_1 = fma(vec4<f32>(av.z), bv1, acc_2_1);
      acc_3_0 = fma(vec4<f32>(av.w), bv0, acc_3_0); acc_3_1 = fma(vec4<f32>(av.w), bv1, acc_3_1);
    }`).join('\n    ')}
    ${usePrefA || usePrefB ? `{
      let nextK = k0 + 16u;
      let hasNext = nextK < p.k;
      ${usePrefA ? `aPref = select(vec4<${EA}>(0.0), a[aBase4 + nextK / 4u], aValid && hasNext);` : ''}
      ${usePrefB ? `bPref = select(vec4<u32>(0u), b[bBase8 + nextK / 8u], bValid && hasNext);` : ''}
    }` : ''}
    workgroupBarrier();
  }
  ${inLn ? (noSubgroups ? `if (tx >= 8u) { lnRed[tm4 * 8u + (tx - 8u)] = sumA; }
  workgroupBarrier();
  if (tx < 8u) { lnRed[tm4 * 8u + tx] = sumA + lnRed[tm4 * 8u + tx]; }
  workgroupBarrier();
  if (tx < 4u) { lnRed[tm4 * 8u + tx] += lnRed[tm4 * 8u + tx + 4u]; }
  workgroupBarrier();
  if (tx < 2u) { lnRed[tm4 * 8u + tx] += lnRed[tm4 * 8u + tx + 2u]; }
  workgroupBarrier();
  if (tx == 0u) { lnRed[tm4 * 8u] += lnRed[tm4 * 8u + 1u]; }
  workgroupBarrier();
  sumA = lnRed[tm4 * 8u];
  workgroupBarrier();
  if (tx >= 8u) { lnRed[tm4 * 8u + (tx - 8u)] = sqSumA; }
  workgroupBarrier();
  if (tx < 8u) { lnRed[tm4 * 8u + tx] = sqSumA + lnRed[tm4 * 8u + tx]; }
  workgroupBarrier();
  if (tx < 4u) { lnRed[tm4 * 8u + tx] += lnRed[tm4 * 8u + tx + 4u]; }
  workgroupBarrier();
  if (tx < 2u) { lnRed[tm4 * 8u + tx] += lnRed[tm4 * 8u + tx + 2u]; }
  workgroupBarrier();
  if (tx == 0u) { lnRed[tm4 * 8u] += lnRed[tm4 * 8u + 1u]; }
  workgroupBarrier();
  sqSumA = lnRed[tm4 * 8u];
  let invK = 1.0 / f32(p.k);
  let mean4 = sumA * invK;
  let invStd4 = inverseSqrt(max(sqSumA * invK - mean4 * mean4, vec4<f32>(0.0)) + vec4<f32>(1e-5));` : `sumA += subgroupShuffleXor(sumA, 1u);
  sumA += subgroupShuffleXor(sumA, 2u);
  sumA += subgroupShuffleXor(sumA, 4u);
  sumA += subgroupShuffleXor(sumA, 8u);
  sqSumA += subgroupShuffleXor(sqSumA, 1u);
  sqSumA += subgroupShuffleXor(sqSumA, 2u);
  sqSumA += subgroupShuffleXor(sqSumA, 4u);
  sqSumA += subgroupShuffleXor(sqSumA, 8u);
  let invK = 1.0 / f32(p.k);
  let mean4 = sumA * invK;
  let invStd4 = inverseSqrt(max(sqSumA * invK - mean4 * mean4, vec4<f32>(0.0)) + vec4<f32>(1e-5));`) : ''}
  ${pair?.epilogueBody ? `${pair.epilogueBody}\n  return;` : pair ? `if (!inBatch) { return; }
  ${rows.map((i) => `{
    let m = m0 + tm + ${i}u;
    if (m < p.m) { pairOut(m, n0, tn0, acc_${i}_0 * p.alpha, acc_${i}_1 * p.alpha); }
  }`).join('\n  ')}` : vecEpilogue ? `if (!inBatch) { return; }
  let baseC4 = (p.offC + b0 * p.sC0 + b1 * p.sC1) / 4u;
  let sCm4 = p.sCm / 4u;
  let col0 = n0 + tn0;
  let col1 = n0 + tn1;
  let valid0 = col0 < p.n;
  let valid1 = col1 < p.n;
  ${hasBias ? `let bVal0 = select(vec4<f32>(0.0), bias[(b0 * p.n + col0) / 4u], valid0);
  let bVal1 = select(vec4<f32>(0.0), bias[(b0 * p.n + col1) / 4u], valid1);` : ''}
  ${inLn ? `let wSum0 = select(vec4<f32>(0.0), bias[(p.n + col0) / 4u], valid0);
  let wSum1 = select(vec4<f32>(0.0), bias[(p.n + col1) / 4u], valid1);` : ''}
  ${gate ? `let baseG4 = (p.gOff + b0 * p.sC0 + b1 * p.sC1) / 4u;
  let gStride4 = p.gStride / 4u;` : ''}
  ${rows.map((i) => `{
    let m = m0 + tm + ${i}u;
    if (m < p.m) {
      let rowC4 = baseC4 + m * sCm4;
      ${[0, 1].map((h) => `if (valid${h}) {
        ${inLn ? `var v = (acc_${i}_${h} - mean4[${i}] * wSum${h}) * invStd4[${i}]${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ` + bVal${h}` : ''};` : `var v = acc_${i}_${h}${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ` + bVal${h}` : ''};`}
        ${actType === 1 ? 'v = max(v, vec4<f32>(0.0));' : actType === 2 ? 'v = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v));' : ''}
        let at4 = rowC4 + (col${h} / 4u);
        ${gate ? `let gv = ${gF16 ? `unpack4f16(gsc[baseG4 + m * gStride4 + (col${h} / 4u)])` : `gsc[baseG4 + m * gStride4 + (col${h} / 4u)]`};
        ${addOnly ? 'var res = v + gv;' : gSigm ? 'var res = v / (vec4<f32>(1.0) + exp(-gv));' : 'var res = v * gv;'}
        ${!addOnly && acc ? `res += ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'};` : ''}
        c[at4] = ${cF16 ? 'pack4f16(res)' : 'res'};` : `${acc ? `v += ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'};` : ''}
        c[at4] = ${cF16 ? 'pack4f16(v)' : 'v'};`}
      }`).join('\n      ')}
    }
  }`).join('\n  ')}` : `if (!inBatch) { return; }
  let baseC = p.offC + b0 * p.sC0 + b1 * p.sC1;
  ${rows.map((i) => `{
    let m = m0 + tm + ${i}u;
    if (m < p.m) {
      let r0 = acc_${i}_0${hasAlpha ? ' * p.alpha' : ''};
      let r1 = acc_${i}_1${hasAlpha ? ' * p.alpha' : ''};
      let rowC = baseC + m * p.sCm;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((j) => {
        const nExpr = j < 4 ? `n0 + tn0 + ${j}u` : `n0 + tn1 + ${j - 4}u`;
        const valExpr = j < 4 ? `r0.${'xyzw'[j]}` : `r1.${'xyzw'[j - 4]}`;
        return `{
        let n = ${nExpr};
        if (n < p.n) {
          var v = ${valExpr}${hasBias ? ' + bias[b0 * p.n + n]' : ''};
          ${actType === 1 ? 'v = max(v, 0.0);' : actType === 2 ? 'v = 1.0 / (1.0 + exp(-v));' : ''}
          let at = rowC + n * p.sCn;
          ${gate ? `let gv = f32(gsc[p.gOff + b0 * p.sC0 + b1 * p.sC1 + m * p.gStride + n]);
          ${addOnly ? `c[at] = ${EC}(v + gv);` : `let gf = ${gSigm ? '1.0 / (1.0 + exp(-gv))' : 'gv'};
          var vg = v * gf;
          ${acc ? 'vg += f32(c[at]);' : ''}
          c[at] = ${EC}(vg);`}` : `${acc ? 'v += f32(c[at]);' : ''}
          c[at] = ${EC}(v);`}
        }
      }`;
      }).join('\n      ')}
    }
  }`).join('\n  ')}`}
}`;
}

/**
 * Per-row LayerNorm statistics, vec2(mean, 1/std), of `rows` rows of `k` values (f16 packed eight a vec4<u32>, or f32
 * four a vec4<f32>), sums about each row's first value; for `gemmDirectSource`'s `lnStats`. A thread a row.
 */
function rowStatsSource(aF16) {
  return `
struct P { m: u32, k: u32, sAm: u32, offA: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<${aF16 ? 'vec4<u32>' : 'vec4<f32>'}>;
@group(0) @binding(2) var<storage, read_write> st: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let r = (wid.x + wid.y * 65535u) * 64u + li;
  let live = r < p.m;
  if (!live) { return; }
  let base = (p.offA + r * p.sAm) / ${aF16 ? 8 : 4}u;
  ${aF16 ? 'let k0 = unpack2x16float(a[base].x).x;' : 'let k0 = a[base].x;'}
  var s1 = vec4<f32>(0.0);
  var s2 = vec4<f32>(0.0);
  for (var k = 0u; k < p.k / ${aF16 ? 8 : 4}u; k++) {
    ${aF16 ? `let u = a[base + k];
    let lo = vec4<f32>(unpack2x16float(u.x), unpack2x16float(u.y)) - vec4<f32>(k0);
    let hi = vec4<f32>(unpack2x16float(u.z), unpack2x16float(u.w)) - vec4<f32>(k0);
    s1 += lo + hi;
    s2 += lo * lo + hi * hi;` : `let v = a[base + k] - vec4<f32>(k0);
    s1 += v;
    s2 += v * v;`}
  }
  let inv = 1.0 / f32(p.k);
  let m1 = dot(s1, vec4<f32>(1.0)) * inv;
  let m2 = dot(s2, vec4<f32>(1.0)) * inv;
  st[r] = vec2<f32>(k0 + m1, inverseSqrt(max(m2 - m1 * m1, 0.0) + 1e-5));
}`;
}

/**
 * The stock GEMM without workgroup staging ("direct", `gemmVariant.direct`): each thread computes 4 rows x 8 columns
 * (columns tn0..tn0+3 and tn0+64..tn0+67 of a 128-column tile, as `gemmSource`, so its epilogues and `pairOut` read the
 * same accumulators) from packed-f16 weights and A read straight from memory, eight k a load, no barriers. A workgroup
 * is 64 row quads x 4 column groups (256 rows x 32 columns): neighbouring threads share both operands' rows in cache,
 * which is what pays (a 256-thread workgroup as a flat run of columns ran at half the rate). Half weights, unit-stride
 * rows, K a multiple of 8. Pair epilogues: `pairOut` ones, and `triProjG`'s transposed aT/bT/gz (`triAB`).
 */
function gemmDirectSource({ pair = null, gate = false, aF16 = false, cF16 = false, gF16 = false, vecEpilogue = false,
  addOnly = false, gSigm = true, hasAlpha = false, hasBias = false, actType = 0, acc = false, inLn = false, triAB = null, tr = 64, lnStats = false }) {
  // `lnStats`: the input norm's mean and 1/std per row from a statistics pass (`rowStatsSource`, binding 5) rather than
  // gathered in the k loop (WebGL2's arrangement: the loop then runs as a plain GEMM's).
  if (lnStats && (!inLn || gate)) throw new Error('gemmDirectSource: lnStats is for an input norm without a gate');
  // `tr` row quads x `cg` column groups a workgroup (64 x 4 for the pair GEMMs; shorter for few rows).
  const cg = 256 / tr;
  const rows = [0, 1, 2, 3];
  const EC = (vecEpilogue || pair?.cVec4) ? ((pair?.cF16 ?? cF16) ? 'vec2<u32>' : 'vec4<f32>') : ((pair?.cF16 ?? cF16) ? 'f16' : 'f32');
  const EG = vecEpilogue ? (gF16 ? 'vec2<u32>' : 'vec4<f32>') : (gF16 ? 'f16' : 'f32');
  const useF16 = cF16 || gF16 || Boolean(pair?.cF16) || Boolean(triAB?.f16Out);
  const ld = (i) => (aF16
    ? `let xu${i} = a[aRow${i} + k8]; let xl${i} = vec4<f32>(unpack2x16float(xu${i}.x), unpack2x16float(xu${i}.y)); let xh${i} = vec4<f32>(unpack2x16float(xu${i}.z), unpack2x16float(xu${i}.w));`
    : `let xl${i} = a[aRow${i} + 2u * k8]; let xh${i} = a[aRow${i} + 2u * k8 + 1u];`);
  const wl = (j) => `let w${j} = b[bRow${j} + k8];`;
  const lo = (j) => `vec4<f32>(unpack2x16float(w${j}.x), unpack2x16float(w${j}.y))`;
  const hi = (j) => `vec4<f32>(unpack2x16float(w${j}.z), unpack2x16float(w${j}.w))`;
  const vecEpi = `if (!inBatch) { return; }
  let baseC4 = (p.offC + b0 * p.sC0 + b1 * p.sC1) / 4u;
  let sCm4 = p.sCm / 4u;
  let col0 = n0 + tn0;
  let col1 = n0 + tn1;
  let valid0 = col0 < p.n;
  let valid1 = col1 < p.n;
  ${hasBias ? `let bVal0 = select(vec4<f32>(0.0), bias[(b0 * p.n + col0) / 4u], valid0);
  let bVal1 = select(vec4<f32>(0.0), bias[(b0 * p.n + col1) / 4u], valid1);` : ''}
  ${inLn ? `let wSum0 = select(vec4<f32>(0.0), bias[(p.n + col0) / 4u], valid0);
  let wSum1 = select(vec4<f32>(0.0), bias[(p.n + col1) / 4u], valid1);` : ''}
  ${gate ? `let baseG4 = (p.gOff + b0 * p.sC0 + b1 * p.sC1) / 4u;
  let gStride4 = p.gStride / 4u;` : ''}
  ${rows.map((i) => `{
    let m = m0 + tm + ${i}u;
    if (m < p.m) {
      let rowC4 = baseC4 + m * sCm4;
      ${[0, 1].map((h) => `if (valid${h}) {
        ${inLn ? `var v = (acc_${i}_${h} - mean4[${i}] * wSum${h}) * invStd4[${i}]${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ` + bVal${h}` : ''};` : `var v = acc_${i}_${h}${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ` + bVal${h}` : ''};`}
        ${actType === 1 ? 'v = max(v, vec4<f32>(0.0));' : actType === 2 ? 'v = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v));' : ''}
        let at4 = rowC4 + (col${h} / 4u);
        ${gate ? `let gv = ${gF16 ? `unpack4f16(gsc[baseG4 + m * gStride4 + (col${h} / 4u)])` : `gsc[baseG4 + m * gStride4 + (col${h} / 4u)]`};
        ${addOnly ? 'var res = v + gv;' : gSigm ? 'var res = v / (vec4<f32>(1.0) + exp(-gv));' : 'var res = v * gv;'}
        ${!addOnly && acc ? `res += ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'};` : ''}
        c[at4] = ${cF16 ? 'pack4f16(res)' : 'res'};` : `${acc ? `v += ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'};` : ''}
        c[at4] = ${cF16 ? 'pack4f16(v)' : 'v'};`}
      }`).join('\n      ')}
    }
  }`).join('\n  ')}`;
  const t = triAB?.f16Out ? 'f16' : 'f32';
  const g4 = (v) => (triAB?.f16Out ? `vec2<u32>(bitcast<u32>(vec2<f16>(${v}.xy)), bitcast<u32>(vec2<f16>(${v}.zw)))` : v);
  const triT = triAB?.T ?? 256;
  const triP = triAB?.P ?? 384;
  const triAbCols = 4 * triT;
  const triACols = 2 * triT;
  const triP4 = triP / 4;
  const triSilu = triAB?.gate === 'silu';
  const triGate4 = (v) => (triSilu ? `((${v}) / (vec4<f32>(1.0) + exp(-(${v}))))` : `(vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-(${v}))))`);
  const triEpi = triAB && `if (!inBatch) { return; }
  ${hasBias ? `let b0c = n0 + tx * 4u;
  let bVal0 = vec4<f32>(bias[b0c], bias[b0c + 1u], bias[b0c + 2u], bias[b0c + 3u]);
  let bVal1 = vec4<f32>(bias[b0c + 64u], bias[b0c + 65u], bias[b0c + 66u], bias[b0c + 67u]);` : ''}
  if (n0 >= ${triAbCols}u) {
    let nColOff4 = (n0 - ${triAbCols}u) / 4u + tx;
    ${rows.map((i) => `{
      let mRow = m0 + tm + ${i}u;
      if (mRow < p.m) {
        let g0 = ${triGate4(hasBias ? `acc_${i}_0 + bVal0` : `acc_${i}_0`)};
        let g1 = ${triGate4(hasBias ? `acc_${i}_1 + bVal1` : `acc_${i}_1`)};
        let mOut = select(mRow, (mRow % p.pad0) * p.pad0 + (mRow / p.pad0), p.pad0 != 0u);
        let base4 = mOut * ${triP4}u + nColOff4;
        if (nColOff4 < ${triP4}u) { gz[base4] = ${g4('g0')}; }
        if (nColOff4 + 16u < ${triP4}u) { gz[base4 + 16u] = ${g4('g1')}; }
      }
    }`).join('\n    ')}
    return;
  }
  // a and b, channel-major (channel n0 / 2 + tx * 4 + j of aT below 2*T columns, of bT above), transposed here: each
  // thread holds four channels of four rows.
  let isA = n0 < ${triACols}u;
  let ch0 = select((n0 - ${triACols}u) / 2u, n0 / 2u, isA) + tx * 4u;
  ${rows.map((i) => `{
    let m = m0 + tm + ${i}u;
    if (m < p.m) {
      let y = (${hasBias ? `acc_${i}_0 + bVal0` : `acc_${i}_0`}) * ${triGate4(hasBias ? `acc_${i}_1 + bVal1` : `acc_${i}_1`)};
      let mg = m + p.offC;
      let mPad = select(mg, (mg / p.sCn) * p.sCm + (mg % p.sCn), p.sCm != p.sCn);
      if (isA) {
        c[ch0 * p.sC0 + mPad] = ${t}(y.x); c[(ch0 + 1u) * p.sC0 + mPad] = ${t}(y.y);
        c[(ch0 + 2u) * p.sC0 + mPad] = ${t}(y.z); c[(ch0 + 3u) * p.sC0 + mPad] = ${t}(y.w);
      } else {
        bT[ch0 * p.sC0 + mPad] = ${t}(y.x); bT[(ch0 + 1u) * p.sC0 + mPad] = ${t}(y.y);
        bT[(ch0 + 2u) * p.sC0 + mPad] = ${t}(y.z); bT[(ch0 + 3u) * p.sC0 + mPad] = ${t}(y.w);
      }
    }
  }`).join('\n  ')}`;
  return `${useF16 ? 'enable f16;\n' : ''}
struct P { m: u32, n: u32, k: u32, b1: u32,
  offA: u32, sA0: u32, sA1: u32, sAm: u32, sAk: u32,
  offB: u32, sB0: u32, sB1: u32, sBn: u32, sBk: u32,
  offC: u32, sC0: u32, sC1: u32, sCm: u32, sCn: u32,
  bias: u32, act: u32, accumulate: u32, alpha: f32, batches: u32,
  gOff: u32, gStride: u32, gSigm: u32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<${aF16 ? 'vec4<u32>' : 'vec4<f32>'}>;
@group(0) @binding(2) var<storage, read> b: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> c: array<${EC}>;
@group(0) @binding(4) var<storage, read> bias: array<${vecEpilogue ? 'vec4<f32>' : 'f32'}>;
${gate ? `@group(0) @binding(5) var<storage, read> gsc: array<${EG}>;` : ''}
${lnStats ? '@group(0) @binding(5) var<storage, read> lnst: array<vec2<f32>>;' : ''}
${vecEpilogue && (cF16 || gF16) ? `fn unpack4f16(u: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(vec4<f16>(bitcast<vec2<f16>>(u.x), bitcast<vec2<f16>>(u.y)));
}
fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
${pair ? `${pair.decls ?? ''}
fn bRow(v: u32) -> u32 { ${pair.bRow ?? 'return v;'} }
${pair.body ?? ''}` : 'fn bRow(v: u32) -> u32 { return v; }'}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let tilesN = (p.n + 127u) / 128u;
  let tilesM = (p.m + ${4 * tr - 1}u) / ${4 * tr}u;
  let flat = wid.x + wid.y * 65535u;
  ${pair || !hasBias ? '_ = bias[0];' : ''}
  let per = tilesM * tilesN * ${16 / cg}u;
  let batch = flat / per;
  let inBatch = batch < p.batches;
  let bat = min(batch, p.batches - 1u);
  let rem = flat % per;
  let sub = rem % ${16 / cg}u;
  let rest = rem / ${16 / cg}u;
  let n0 = (rest % tilesN) * 128u;
  let m0 = (rest / tilesN) * ${4 * tr}u;
  let b0 = bat / p.b1;
  let b1 = bat % p.b1;
  let baseA = p.offA + b0 * p.sA0 + b1 * p.sA1;
  let baseB = p.offB + b0 * p.sB0 + b1 * p.sB1;
  let tm4 = li / ${cg}u;
  let tx = sub * ${cg}u + li % ${cg}u;
  let tm = tm4 * 4u;
  let tn0 = tx * 4u;
  let tn1 = tn0 + 64u;
  ${rows.map((i) => `let aRow${i} = (baseA + min(m0 + tm + ${i}u, p.m - 1u) * p.sAm) / ${aF16 ? 8 : 4}u;`).join('\n  ')}
  ${[0, 1, 2, 3, 4, 5, 6, 7].map((j) => `let bRow${j} = (baseB + bRow(min(n0 + ${j < 4 ? 'tn0' : 'tn1'} + ${j % 4}u, p.n - 1u)) * p.sBn) / 8u;`).join('\n  ')}
  var acc_0_0 = vec4<f32>(0.0); var acc_0_1 = vec4<f32>(0.0);
  var acc_1_0 = vec4<f32>(0.0); var acc_1_1 = vec4<f32>(0.0);
  var acc_2_0 = vec4<f32>(0.0); var acc_2_1 = vec4<f32>(0.0);
  var acc_3_0 = vec4<f32>(0.0); var acc_3_1 = vec4<f32>(0.0);
  ${inLn && !lnStats ? 'var sumA = vec4<f32>(0.0);\n  var sqSumA = vec4<f32>(0.0);' : ''}
  for (var k8 = 0u; k8 < p.k / 8u; k8++) {
    ${[0, 1, 2, 3, 4, 5, 6, 7].map(wl).join(' ')}
    let wla = mat4x4<f32>(${[0, 1, 2, 3].map(lo).join(', ')});
    let wha = mat4x4<f32>(${[0, 1, 2, 3].map(hi).join(', ')});
    let wlb = mat4x4<f32>(${[4, 5, 6, 7].map(lo).join(', ')});
    let whb = mat4x4<f32>(${[4, 5, 6, 7].map(hi).join(', ')});
    ${rows.map((i) => `{
      ${ld(i)}
      acc_${i}_0 += xl${i} * wla + xh${i} * wha;
      acc_${i}_1 += xl${i} * wlb + xh${i} * whb;
      ${inLn && !lnStats ? `let s${i} = xl${i} + xh${i}; let q${i} = xl${i} * xl${i} + xh${i} * xh${i};
      sumA[${i}] += s${i}.x + s${i}.y + s${i}.z + s${i}.w; sqSumA[${i}] += q${i}.x + q${i}.y + q${i}.z + q${i}.w;` : ''}
    }`).join('\n    ')}
  }
  ${inLn && lnStats ? `${rows.map((i) => `let st${i} = lnst[min(m0 + tm + ${i}u, p.m - 1u)];`).join(' ')}
  let mean4 = vec4<f32>(st0.x, st1.x, st2.x, st3.x);
  let invStd4 = vec4<f32>(st0.y, st1.y, st2.y, st3.y);` : inLn ? `let invK = 1.0 / f32(p.k);
  let mean4 = sumA * invK;
  let invStd4 = inverseSqrt(max(sqSumA * invK - mean4 * mean4, vec4<f32>(0.0)) + vec4<f32>(1e-5));` : ''}
  ${triEpi || (pair ? `if (!inBatch) { return; }
  ${rows.map((i) => `{
    let m = m0 + tm + ${i}u;
    if (m < p.m) { pairOut(m, n0, tn0, acc_${i}_0${hasAlpha ? ' * p.alpha' : ''}, acc_${i}_1${hasAlpha ? ' * p.alpha' : ''}); }
  }`).join('\n  ')}` : vecEpi)}
}`;
}

/**
 * Zero-barrier subgroup GEMV for `m in {1, 2}` and `k = K128 * 128` (`vec4<f32>` A, `vec2<u32>` packed `f16` B).
 * Each subgroup of 32 lanes computes 4 output columns (`16` columns per 128-thread workgroup).
 */
function gemvSource(mRows, K128, hasGate = false, addOnly = false, gSigm = true, hasAlpha = false, hasBias = false, actType = 0, hasAcc = false, inNorm = '') {
  const sIdx = Array.from({ length: K128 }, (_, s) => s);
  const hasNormW = inNorm === 'rmsPre';
  return `enable f16;
enable subgroups;
struct P { m: u32, n: u32, k: u32, b1: u32,
  offA: u32, sA0: u32, sA1: u32, sAm: u32, sAk: u32,
  offB: u32, sB0: u32, sB1: u32, sBn: u32, sBk: u32,
  offC: u32, sC0: u32, sC1: u32, sCm: u32, sCn: u32,
  bias: u32, act: u32, accumulate: u32, alpha: f32, batches: u32,
  gOff: u32, gStride: u32, gSigm: u32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> c: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
${hasGate ? '@group(0) @binding(5) var<storage, read> gsc: array<vec4<f32>>;' : ''}
${hasNormW ? `@group(0) @binding(${hasGate ? 6 : 5}) var<storage, read> wNorm: array<vec4<f32>>;` : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let wg = wid.x + wid.y * 65535u;
  let gpb = (p.n + 15u) / 16u;
  let batchRaw = wg / gpb;
  let warp = li / 32u;
  let lane = li % 32u;
  let col4 = (wg % gpb) * 4u + warp;
  let col0 = col4 * 4u;
  let live = (batchRaw < p.batches) && (col0 < p.n);
  let batch = min(batchRaw, p.batches - 1u);
  let cCol0 = min(col0, p.n - 4u);
  let b0 = batch / p.b1;
  let b1 = batch % p.b1;
  let baseA0 = (p.offA + b0 * p.sA0 + b1 * p.sA1) / 4u + lane;
  ${mRows === 2 ? 'let baseA1 = baseA0 + (p.sAm / 4u);' : ''}
  ${sIdx.map((s) => `var a0_${s} = a[baseA0 + ${s * 32}u];`).join('\n  ')}
  ${mRows === 2 ? sIdx.map((s) => `var a1_${s} = a[baseA1 + ${s * 32}u];`).join('\n  ') : ''}
  ${inNorm === 'rmsCond' ? `let q0 = ${sIdx.map((s) => `a0_${s} * a0_${s}`).join(' + ')};
  let inv0 = inverseSqrt(r32Add(q0.x + q0.y + q0.z + q0.w) / ${K128 * 128}.0 + 1e-5);
  ${mRows === 2 ? `let q1 = ${sIdx.map((s) => `a1_${s} * a1_${s}`).join(' + ')};
  let inv1 = inverseSqrt(r32Add(q1.x + q1.y + q1.z + q1.w) / ${K128 * 128}.0 + 1e-5);` : ''}
  if (b0 % 3u < 2u) {
    ${sIdx.map((s) => `a0_${s} *= inv0;`).join(' ')}
    ${mRows === 2 ? sIdx.map((s) => `a1_${s} *= inv1;`).join(' ') : ''}
  }` : inNorm === 'lnCond' ? `let s0 = ${sIdx.map((s) => `a0_${s}`).join(' + ')};
  let mean0 = r32Add(s0.x + s0.y + s0.z + s0.w) / ${K128 * 128}.0;
  ${sIdx.map((s) => `let dm0_${s} = a0_${s} - vec4<f32>(mean0);`).join('\n  ')}
  let q0 = ${sIdx.map((s) => `dm0_${s} * dm0_${s}`).join(' + ')};
  let inv0 = inverseSqrt(r32Add(q0.x + q0.y + q0.z + q0.w) / ${K128 * 128}.0 + 1e-5);
  ${mRows === 2 ? `let s1 = ${sIdx.map((s) => `a1_${s}`).join(' + ')};
  let mean1 = r32Add(s1.x + s1.y + s1.z + s1.w) / ${K128 * 128}.0;
  ${sIdx.map((s) => `let dm1_${s} = a1_${s} - vec4<f32>(mean1);`).join('\n  ')}
  let q1 = ${sIdx.map((s) => `dm1_${s} * dm1_${s}`).join(' + ')};
  let inv1 = inverseSqrt(r32Add(q1.x + q1.y + q1.z + q1.w) / ${K128 * 128}.0 + 1e-5);` : ''}
  if (b0 % 3u < 2u) {
    ${sIdx.map((s) => `a0_${s} = dm0_${s} * inv0;`).join(' ')}
    ${mRows === 2 ? sIdx.map((s) => `a1_${s} = dm1_${s} * inv1;`).join(' ') : ''}
  }` : inNorm === 'rmsPre' ? `let q0 = ${sIdx.map((s) => `a0_${s} * a0_${s}`).join(' + ')};
  let inv0 = inverseSqrt(r32Add(q0.x + q0.y + q0.z + q0.w) / ${K128 * 128}.0 + 1e-5);
  ${sIdx.map((s) => `a0_${s} = a0_${s} * inv0 * wNorm[lane + ${s * 32}u];`).join('\n  ')}
  let q2 = ${sIdx.map((s) => `a0_${s} * a0_${s}`).join(' + ')};
  let inv2 = inverseSqrt(r32Add(q2.x + q2.y + q2.z + q2.w) / ${K128 * 128}.0 + 1e-5);
  ${sIdx.map((s) => `a0_${s} *= inv2;`).join(' ')}${mRows === 2 ? `
  let q1 = ${sIdx.map((s) => `a1_${s} * a1_${s}`).join(' + ')};
  let inv1 = inverseSqrt(r32Add(q1.x + q1.y + q1.z + q1.w) / ${K128 * 128}.0 + 1e-5);
  ${sIdx.map((s) => `a1_${s} = a1_${s} * inv1 * wNorm[lane + ${s * 32}u];`).join('\n  ')}
  let q3 = ${sIdx.map((s) => `a1_${s} * a1_${s}`).join(' + ')};
  let inv3 = inverseSqrt(r32Add(q3.x + q3.y + q3.z + q3.w) / ${K128 * 128}.0 + 1e-5);
  ${sIdx.map((s) => `a1_${s} *= inv3;`).join(' ')}` : ''}` : ''}
  let sBn4 = p.sBn / 4u;
  let baseB = (p.offB + b0 * p.sB0 + b1 * p.sB1) / 4u + cCol0 * sBn4 + lane;
  ${[0, 1, 2, 3].map((j) => {
    const bOff = j === 0 ? 'baseB' : `baseB + ${j}u * sBn4`;
    return `var sum0_${j} = 0.0;
  ${mRows === 2 ? `var sum1_${j} = 0.0;` : ''}
  ${sIdx.map((s) => `{
    let w = vec4<f32>(bitcast<vec4<f16>>(b[${bOff} + ${s * 32}u]));
    sum0_${j} += dot(a0_${s}, w);
    ${mRows === 2 ? `sum1_${j} += dot(a1_${s}, w);` : ''}
  }`).join('\n  ')}
  let d0_${j} = r32Add(sum0_${j});
  ${mRows === 2 ? `let d1_${j} = r32Add(sum1_${j});` : ''}`;
  }).join('\n  ')}
  ${!hasBias ? '_ = bias[0];' : ''}
  if (!live) { return; }
  if (lane != 0u) { return; }
  let baseC0 = (p.offC + b0 * p.sC0 + b1 * p.sC1) / 4u + col4;
  ${hasBias ? 'let bv = bias[(b0 * p.n) / 4u + col4];' : ''}
  var v0 = vec4<f32>(d0_0, d0_1, d0_2, d0_3)${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bv' : ''};
  ${actType === 1 ? 'v0 = max(v0, vec4<f32>(0.0));' : actType === 2 ? 'v0 = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v0));' : ''}
  ${hasGate ? `{
    let gv0 = gsc[(p.gOff + b0 * p.sC0 + b1 * p.sC1) / 4u + col4];
    ${addOnly ? 'v0 = v0 + gv0;' : gSigm ? 'v0 = v0 / (vec4<f32>(1.0) + exp(-gv0));' : 'v0 = v0 * gv0;'}
  }` : ''}
  ${hasAcc ? 'v0 += c[baseC0];' : ''}
  c[baseC0] = v0;
  ${mRows === 2 ? `let baseC1 = baseC0 + (p.sCm / 4u);
  var v1 = vec4<f32>(d1_0, d1_1, d1_2, d1_3)${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bv' : ''};
  ${actType === 1 ? 'v1 = max(v1, vec4<f32>(0.0));' : actType === 2 ? 'v1 = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v1));' : ''}
  ${hasGate ? `{
    let gv1 = gsc[(p.gOff + b0 * p.sC0 + b1 * p.sC1 + p.gStride) / 4u + col4];
    ${addOnly ? 'v1 = v1 + gv1;' : gSigm ? 'v1 = v1 / (vec4<f32>(1.0) + exp(-gv1));' : 'v1 = v1 * gv1;'}
  }` : ''}
  ${hasAcc ? 'v1 += c[baseC1];' : ''}
  c[baseC1] = v1;` : ''}
}`;
}

function swigluGemvSource(mRows, K128, inner) {
  const sIdx = Array.from({ length: K128 }, (_, s) => s);
  return `enable f16;
enable subgroups;
struct P { m: u32, inner: u32, k: u32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> c: array<vec4<f32>>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let wg = wid.x + wid.y * 65535u;
  let warp = li / 32u;
  let lane = li % 32u;
  let col4 = wg * 4u + warp;
  let col0 = col4 * 4u;
  let live = col0 < p.inner;
  let cCol0 = min(col0, ${inner - 4}u);
  ${sIdx.map((s) => `let a0_${s} = a[lane + ${s * 32}u];`).join('\n  ')}
  ${mRows === 2 ? sIdx.map((s) => `let a1_${s} = a[${K128 * 32}u + lane + ${s * 32}u];`).join('\n  ') : ''}
  let bVal0 = cCol0 * ${K128 * 32}u + lane;
  let bGate0 = (cCol0 + ${inner}u) * ${K128 * 32}u + lane;
  ${[0, 1, 2, 3].map((j) => `var sv0_${j} = 0.0; var sg0_${j} = 0.0;
  ${mRows === 2 ? `var sv1_${j} = 0.0; var sg1_${j} = 0.0;` : ''}
  ${sIdx.map((s) => `{
    let wv = vec4<f32>(bitcast<vec4<f16>>(b[bVal0 + ${(j * K128 + s) * 32}u]));
    let wg_v = vec4<f32>(bitcast<vec4<f16>>(b[bGate0 + ${(j * K128 + s) * 32}u]));
    sv0_${j} += dot(a0_${s}, wv);
    sg0_${j} += dot(a0_${s}, wg_v);
    ${mRows === 2 ? `sv1_${j} += dot(a1_${s}, wv);
    sg1_${j} += dot(a1_${s}, wg_v);` : ''}
  }`).join('\n  ')}
  let dv0_${j} = r32Add(sv0_${j});
  let dg0_${j} = r32Add(sg0_${j});
  ${mRows === 2 ? `let dv1_${j} = r32Add(sv1_${j});
  let dg1_${j} = r32Add(sg1_${j});` : ''}`).join('\n  ')}
  if (!live) { return; }
  if (lane != 0u) { return; }
  let v0 = vec4<f32>(dv0_0, dv0_1, dv0_2, dv0_3);
  let g0 = vec4<f32>(dg0_0, dg0_1, dg0_2, dg0_3);
  c[col4] = (g0 / (vec4<f32>(1.0) + exp(-g0))) * v0;
  ${mRows === 2 ? `let v1 = vec4<f32>(dv1_0, dv1_1, dv1_2, dv1_3);
  let g1 = vec4<f32>(dg1_0, dg1_1, dg1_2, dg1_3);
  c[${inner / 4}u + col4] = (g1 / (vec4<f32>(1.0) + exp(-g1))) * v1;` : ''}
}`;
}

/**
 * Small-M GEMM: 32 x 64 tile, 256 lanes of 2 x 4 (one vec4 per row), K in steps of 16.
 * Used when `m * batches <= 512` to give 4x more workgroups and higher SM occupancy on token-track projections.
 */
function gemmSmallSource(half, b16 = false, gate = false, aF16 = false, cF16 = false, gF16 = false, bF16 = aF16) {
  const rows = [0, 1];
  const EA = aF16 ? 'f16' : 'f32';
  const EB = b16 ? 'f16' : 'f32';
  // Elementwise B type is tracked independently of A; packed (`half`) B is read as words.
  const EBelem = bF16 ? 'f16' : 'f32';
  const EC = cF16 ? 'f16' : 'f32';
  const EG = gF16 ? 'f16' : 'f32';
  const useF16 = b16 || aF16 || bF16 || cF16 || gF16;
  return `${useF16 ? 'enable f16;\n' : ''}
struct P { m: u32, n: u32, k: u32, b1: u32,
  offA: u32, sA0: u32, sA1: u32, sAm: u32, sAk: u32,
  offB: u32, sB0: u32, sB1: u32, sBn: u32, sBk: u32,
  offC: u32, sC0: u32, sC1: u32, sCm: u32, sCn: u32,
  bias: u32, act: u32, accumulate: u32, alpha: f32, batches: u32,
  gOff: u32, gStride: u32, gSigm: u32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<${EA}>;
@group(0) @binding(2) var<storage, read> b: array<${half ? 'u32' : EBelem}>;
@group(0) @binding(3) var<storage, read_write> c: array<${EC}>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
${gate ? `@group(0) @binding(5) var<storage, read> gsc: array<${EG}>;` : ''}
var<workgroup> ta: array<vec4<${EB}>, 144>;
var<workgroup> tb: array<vec4<${EB}>, 272>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let tilesN = (p.n + 63u) / 64u;
  let tilesM = (p.m + 31u) / 32u;
  let flat = wid.x + wid.y * 65535u;
  let batch = flat / (tilesN * tilesM);
  let inBatch = batch < p.batches;
  let tile = flat % (tilesN * tilesM);
  let m0 = (tile / tilesN) * 32u;
  let n0 = (tile % tilesN) * 64u;
  let b0 = batch / p.b1;
  let b1 = batch % p.b1;
  let baseA = p.offA + b0 * p.sA0 + b1 * p.sA1;
  let baseB = p.offB + b0 * p.sB0 + b1 * p.sB1;
  let tm4 = li / 16u;
  let tx = li % 16u;
  let tm = tm4 * 2u;
  let tn0 = tx * 4u;
  let r4Read = tm4 / 2u;
  let hiPair = (tm4 & 1u) == 1u;
  var acc_0 = vec4<f32>(0.0);
  var acc_1 = vec4<f32>(0.0);
  let kkA = li % 16u;
  let r4A = li / 16u;
  let rowA0 = m0 + r4A * 4u;
  let aBase0 = baseA + rowA0 * p.sAm + kkA * p.sAk;
  let fullA = rowA0 + 3u < p.m;
  let taWrite = kkA * 9u + r4A;
  ${half ? `let kkB = (li % 8u) * 2u;
  let r4B = li / 8u;
  let rowB0 = n0 + r4B * 4u;
  let bRowBase = baseB + rowB0 * p.sBn;
  let sBnHalf = p.sBn / 2u;
  let bBase0 = (bRowBase + kkB) / 2u;
  let fullB = rowB0 + 3u < p.n;
  let tbWrite0 = kkB * 17u + r4B;
  let tbWrite1 = (kkB + 1u) * 17u + r4B;` : `let kkB = li % 16u;
  let r4B = li / 16u;
  let rowB0 = n0 + r4B * 4u;
  let bBase0 = baseB + rowB0 * p.sBn + kkB * p.sBk;
  let fullB = rowB0 + 3u < p.n;
  let tbWrite = kkB * 17u + r4B;`}
  for (var k0 = 0u; k0 < p.k; k0 += 16u) {
    let fullK = inBatch && (k0 + 16u <= p.k);
    if (li < 128u) {
      var v = vec4<${EB}>(0.0);
      if (fullK || (inBatch && k0 + kkA < p.k)) {
        let aOff = aBase0 + k0 * p.sAk;
        if (fullA) {
          v = vec4<${EB}>(${EB}(a[aOff]), ${EB}(a[aOff + p.sAm]), ${EB}(a[aOff + 2u * p.sAm]), ${EB}(a[aOff + 3u * p.sAm]));
        } else {
          if (rowA0 < p.m) { v.x = ${EB}(a[aOff]); }
          if (rowA0 + 1u < p.m) { v.y = ${EB}(a[aOff + p.sAm]); }
          if (rowA0 + 2u < p.m) { v.z = ${EB}(a[aOff + 2u * p.sAm]); }
          if (rowA0 + 3u < p.m) { v.w = ${EB}(a[aOff + 3u * p.sAm]); }
        }
      }
      ta[taWrite] = v;
    }
    ${half ? `if (li < 128u) {
      var lo = vec4<${EB}>(0.0);
      var hi = vec4<${EB}>(0.0);
      if (fullK) {
        let bOff = bBase0 + (k0 / 2u);
        ${b16 ? `if (fullB) {
          let p0 = bitcast<vec2<f16>>(b[bOff]);
          let p1 = bitcast<vec2<f16>>(b[bOff + sBnHalf]);
          let p2 = bitcast<vec2<f16>>(b[bOff + 2u * sBnHalf]);
          let p3 = bitcast<vec2<f16>>(b[bOff + 3u * sBnHalf]);
          lo = vec4<f16>(p0.x, p1.x, p2.x, p3.x);
          hi = vec4<f16>(p0.y, p1.y, p2.y, p3.y);
        } else {
          if (rowB0 < p.n) { let p0 = bitcast<vec2<f16>>(b[bOff]); lo.x = p0.x; hi.x = p0.y; }
          if (rowB0 + 1u < p.n) { let p1 = bitcast<vec2<f16>>(b[bOff + sBnHalf]); lo.y = p1.x; hi.y = p1.y; }
          if (rowB0 + 2u < p.n) { let p2 = bitcast<vec2<f16>>(b[bOff + 2u * sBnHalf]); lo.z = p2.x; hi.z = p2.y; }
          if (rowB0 + 3u < p.n) { let p3 = bitcast<vec2<f16>>(b[bOff + 3u * sBnHalf]); lo.w = p3.x; hi.w = p3.y; }
        }` : `if (fullB) {
          let p0 = unpack2x16float(b[bOff]);
          let p1 = unpack2x16float(b[bOff + sBnHalf]);
          let p2 = unpack2x16float(b[bOff + 2u * sBnHalf]);
          let p3 = unpack2x16float(b[bOff + 3u * sBnHalf]);
          lo = vec4<f32>(p0.x, p1.x, p2.x, p3.x);
          hi = vec4<f32>(p0.y, p1.y, p2.y, p3.y);
        } else {
          if (rowB0 < p.n) { let p0 = unpack2x16float(b[bOff]); lo.x = p0.x; hi.x = p0.y; }
          if (rowB0 + 1u < p.n) { let p1 = unpack2x16float(b[bOff + sBnHalf]); lo.y = p1.x; hi.y = p1.y; }
          if (rowB0 + 2u < p.n) { let p2 = unpack2x16float(b[bOff + 2u * sBnHalf]); lo.z = p2.x; hi.z = p2.y; }
          if (rowB0 + 3u < p.n) { let p3 = unpack2x16float(b[bOff + 3u * sBnHalf]); lo.w = p3.x; hi.w = p3.y; }
        }`}
      } else if (inBatch && k0 + kkB < p.k) {
        let hasHi = k0 + kkB + 1u < p.k;
        let bOff = bBase0 + (k0 / 2u);
        ${b16 ? `if (fullB) {
          let p0 = bitcast<vec2<f16>>(b[bOff]);
          let p1 = bitcast<vec2<f16>>(b[bOff + sBnHalf]);
          let p2 = bitcast<vec2<f16>>(b[bOff + 2u * sBnHalf]);
          let p3 = bitcast<vec2<f16>>(b[bOff + 3u * sBnHalf]);
          lo = vec4<f16>(p0.x, p1.x, p2.x, p3.x);
          if (hasHi) { hi = vec4<f16>(p0.y, p1.y, p2.y, p3.y); }
        } else {
          if (rowB0 < p.n) { let p0 = bitcast<vec2<f16>>(b[bOff]); lo.x = p0.x; if (hasHi) { hi.x = p0.y; } }
          if (rowB0 + 1u < p.n) { let p1 = bitcast<vec2<f16>>(b[bOff + sBnHalf]); lo.y = p1.x; if (hasHi) { hi.y = p1.y; } }
          if (rowB0 + 2u < p.n) { let p2 = bitcast<vec2<f16>>(b[bOff + 2u * sBnHalf]); lo.z = p2.x; if (hasHi) { hi.z = p2.y; } }
          if (rowB0 + 3u < p.n) { let p3 = bitcast<vec2<f16>>(b[bOff + 3u * sBnHalf]); lo.w = p3.x; if (hasHi) { hi.w = p3.y; } }
        }` : `if (fullB) {
          let p0 = unpack2x16float(b[bOff]);
          let p1 = unpack2x16float(b[bOff + sBnHalf]);
          let p2 = unpack2x16float(b[bOff + 2u * sBnHalf]);
          let p3 = unpack2x16float(b[bOff + 3u * sBnHalf]);
          lo = vec4<f32>(p0.x, p1.x, p2.x, p3.x);
          if (hasHi) { hi = vec4<f32>(p0.y, p1.y, p2.y, p3.y); }
        } else {
          if (rowB0 < p.n) { let p0 = unpack2x16float(b[bOff]); lo.x = p0.x; if (hasHi) { hi.x = p0.y; } }
          if (rowB0 + 1u < p.n) { let p1 = unpack2x16float(b[bOff + sBnHalf]); lo.y = p1.x; if (hasHi) { hi.y = p1.y; } }
          if (rowB0 + 2u < p.n) { let p2 = unpack2x16float(b[bOff + 2u * sBnHalf]); lo.z = p2.x; if (hasHi) { hi.z = p2.y; } }
          if (rowB0 + 3u < p.n) { let p3 = unpack2x16float(b[bOff + 3u * sBnHalf]); lo.w = p3.x; if (hasHi) { hi.w = p3.y; } }
        }`}
      }
      tb[tbWrite0] = lo;
      tb[tbWrite1] = hi;
    }` : `{
      var v = vec4<f32>(0.0);
      if (fullK || (inBatch && k0 + kkB < p.k)) {
        let bOff = k0 * p.sBk;
        let bAddr0 = bBase0 + bOff;
        if (fullB) {
          v = vec4<f32>(f32(b[bAddr0]), f32(b[bAddr0 + p.sBn]), f32(b[bAddr0 + 2u * p.sBn]), f32(b[bAddr0 + 3u * p.sBn]));
        } else {
          if (rowB0 < p.n) { v.x = f32(b[bAddr0]); }
          if (rowB0 + 1u < p.n) { v.y = f32(b[bAddr0 + p.sBn]); }
          if (rowB0 + 2u < p.n) { v.z = f32(b[bAddr0 + 2u * p.sBn]); }
          if (rowB0 + 3u < p.n) { v.w = f32(b[bAddr0 + 3u * p.sBn]); }
        }
      }
      tb[tbWrite] = vec4<${EB}>(v);
    }`}
    workgroupBarrier();
    ${Array.from({ length: 16 }, (_, kk) => `{
      let av4 = vec4<f32>(ta[${kk * 9}u + r4Read]);
      let a0 = select(av4.x, av4.z, hiPair);
      let a1 = select(av4.y, av4.w, hiPair);
      let bv = vec4<f32>(tb[${kk * 17}u + tx]);
      acc_0 = fma(vec4<f32>(a0), bv, acc_0);
      acc_1 = fma(vec4<f32>(a1), bv, acc_1);
    }`).join('\n    ')}
    workgroupBarrier();
  }
  if (!inBatch) { return; }
  let baseC = p.offC + b0 * p.sC0 + b1 * p.sC1;
  ${rows.map((i) => `{
    let m = m0 + tm + ${i}u;
    if (m < p.m) {
      let r0 = acc_${i} * p.alpha;
      let rowC = baseC + m * p.sCm;
      ${[0, 1, 2, 3].map((j) => `{
        let n = n0 + tn0 + ${j}u;
        if (n < p.n) {
          var v = r0.${'xyzw'[j]};
          if (p.bias != 0u) { v += bias[b0 * p.n + n]; }
          if (p.act == 1u) { v = max(v, 0.0); }
          if (p.act == 2u) { v = 1.0 / (1.0 + exp(-v)); }
          let at = rowC + n * p.sCn;
          ${gate ? `let gv = f32(gsc[p.gOff + b0 * p.sC0 + b1 * p.sC1 + m * p.gStride + n]);
          if (p.gSigm == 2u) {
            c[at] = ${EC}(v + gv);
          } else {
            let gf = select(gv, 1.0 / (1.0 + exp(-gv)), p.gSigm != 0u);
            var vg = v * gf;
            if (p.accumulate != 0u) { vg += f32(c[at]); }
            c[at] = ${EC}(vg);
          }` : `if (p.accumulate != 0u) { v += f32(c[at]); }
          c[at] = ${EC}(v);`}
        }
      }`).join('\n      ')}
    }
  }`).join('\n  ')}
}`;
}

/**
 * Tensor Core (`chromium_experimental_subgroup_matrix`) `tileM x 128` GEMM (`SGY = 1, SGX = 8`, 256 threads).
 * Supports `tileM = 64` (4 row blocks per subgroup) and `tileM = 32` (2 row blocks per subgroup), as well as
 * packed `u32` (`vec2<f16>`) weights (`half = true`) and float32 activation `b` (`half = false`).
 */
function gemmSubmatSource(pair = null, gate = false, half = true, tileM = 64, vecIO = false, aF16 = false, gF16 = false, cF16 = false, addOnly = false, gSigm = true, hasAlpha = false, hasBias = false, actType = 0, acc = false, vecB = vecIO, vecEpilogue = false, inLn = false, sm8 = false, bF16 = aF16) {
  const numBlocks = tileM / 16;
  const blocks = Array.from({ length: numBlocks }, (_, i) => i);
  const numPairs = tileM / 32;
  const pairs = Array.from({ length: numPairs }, (_, i) => i);
  const aPerThread = tileM / 16;
  const aThreadsPerRow = 16 / aPerThread;
  const colSplit = typeof pair?.colMajorStore === 'number' ? pair.colMajorStore : (pair?.colMajorStore === 'cond1024' ? 1024 : 0);
  const sm8f32 = sm8 && !colSplit && !addOnly && actType !== 1 && (!gate || gSigm) && !(!pair && aF16 && cF16 && !acc);
  const stType = sm8f32 ? 'f32' : 'f16';
  const aVecType = aPerThread === 4 ? `vec4<${stType}>` : `vec2<${stType}>`;
  const cType = (pair?.cF16 || cF16) ? 'f16' : 'f32';
  const scType = sm8 && !sm8f32 ? 'f16' : 'f32';
  const stA = sm8 ? 'scratch' : 'staged_a';
  const stB = sm8 ? 'scratch' : 'staged_b';
  const aBaseOff = sm8 ? '2048u + ' : '';
  const lnOff = 2048 + tileM * 24;
  const scratchSize = sm8 && (!pair || pair.singleBlockBody) ? (inLn && sm8f32 ? lnOff + tileM * 2 : Math.max(lnOff, 2176)) : 4352;
  const mmaTile = sm8
    ? [0, 8].map((ks) => `{
      let right0 = subgroupMatrixLoad<subgroup_matrix_right<${stType}, 8, 8>>(&${stB}, sg * 256u + ${ks}u, true, 16u);
      let right1 = subgroupMatrixLoad<subgroup_matrix_right<${stType}, 8, 8>>(&${stB}, sg * 256u + ${128 + ks}u, true, 16u);
      ${blocks.map((i) => `{
        let left0 = subgroupMatrixLoad<subgroup_matrix_left<${stType}, 8, 8>>(&${stA}, ${2048 + i * 384 + ks}u, false, 24u);
        let left1 = subgroupMatrixLoad<subgroup_matrix_left<${stType}, 8, 8>>(&${stA}, ${2048 + i * 384 + 192 + ks}u, false, 24u);
        mAcc_${i}_00 = subgroupMatrixMultiplyAccumulate(left0, right0, mAcc_${i}_00);
        mAcc_${i}_01 = subgroupMatrixMultiplyAccumulate(left0, right1, mAcc_${i}_01);
        mAcc_${i}_10 = subgroupMatrixMultiplyAccumulate(left1, right0, mAcc_${i}_10);
        mAcc_${i}_11 = subgroupMatrixMultiplyAccumulate(left1, right1, mAcc_${i}_11);
      }`).join('\n      ')}
    }`).join('\n    ')
    : `let right = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&staged_b, sg * 256u, true, 16u);
    ${blocks.map((i) => `{
      let left = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&staged_a, ${i * 384}u, false, 24u);
      mAcc_${i} = subgroupMatrixMultiplyAccumulate(left, right, mAcc_${i});
    }`).join('\n    ')}`;
  const stageNext = `${tileM === 32 ? 'if (li < 128u) {' : '{'}
      ${aF16 ? `let av = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_a.x), bitcast<vec2<f16>>(next_a.y)));` : `let av = vec4<${stType}>(next_a);`}
      ${inLn ? 'let af = vec4<f32>(av); sumA += af.x + af.y + af.z + af.w; sqSumA += dot(af, af);' : ''}
      ${stA}[aWrite] = av.x;
      ${stA}[aWrite + 1u] = av.y;
      ${stA}[aWrite + 2u] = av.z;
      ${stA}[aWrite + 3u] = av.w;
    }
    {
      let p0 = ${sm8f32 ? 'unpack2x16float(next_b.x)' : 'bitcast<vec2<f16>>(next_b.x)'};
      let p1 = ${sm8f32 ? 'unpack2x16float(next_b.y)' : 'bitcast<vec2<f16>>(next_b.y)'};
      let p2 = ${sm8f32 ? 'unpack2x16float(next_b.z)' : 'bitcast<vec2<f16>>(next_b.z)'};
      let p3 = ${sm8f32 ? 'unpack2x16float(next_b.w)' : 'bitcast<vec2<f16>>(next_b.w)'};
      ${stB}[bDst] = p0.x;
      ${stB}[bDst + 1u] = p0.y;
      ${stB}[bDst + 2u] = p1.x;
      ${stB}[bDst + 3u] = p1.y;
      ${stB}[bDst + 4u] = p2.x;
      ${stB}[bDst + 5u] = p2.y;
      ${stB}[bDst + 6u] = p3.x;
      ${stB}[bDst + 7u] = p3.y;
    }`;
  const storeMat16 = (i, base, colMajor, stride) => {
    if (!sm8) {
      return `subgroupMatrixStore(&scratch, ${base}, mAcc_${i}, ${colMajor}, ${stride}u);`;
    }
    if (colMajor) {
      return `subgroupMatrixStore(&scratch, ${base}, mAcc_${i}_00, true, ${stride}u);
    subgroupMatrixStore(&scratch, ${base} + ${8 * stride}u, mAcc_${i}_01, true, ${stride}u);
    subgroupMatrixStore(&scratch, ${base} + 8u, mAcc_${i}_10, true, ${stride}u);
    subgroupMatrixStore(&scratch, ${base} + ${8 * stride + 8}u, mAcc_${i}_11, true, ${stride}u);`;
    }
    return `subgroupMatrixStore(&scratch, ${base}, mAcc_${i}_00, false, ${stride}u);
    subgroupMatrixStore(&scratch, ${base} + 8u, mAcc_${i}_01, false, ${stride}u);
    subgroupMatrixStore(&scratch, ${base} + ${8 * stride}u, mAcc_${i}_10, false, ${stride}u);
    subgroupMatrixStore(&scratch, ${base} + ${8 * stride + 8}u, mAcc_${i}_11, false, ${stride}u);`;
  };
  return `enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
struct P { m: u32, n: u32, k: u32, b1: u32,
  offA: u32, sA0: u32, sA1: u32, sAm: u32, sAk: u32,
  offB: u32, sB0: u32, sB1: u32, sBn: u32, sBk: u32,
  offC: u32, sC0: u32, sC1: u32, sCm: u32, sCn: u32,
  bias: u32, act: u32, accumulate: u32, alpha: f32, batches: u32,
  gOff: u32, gStride: u32, gSigm: u32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<${vecIO ? (aF16 ? 'vec2<u32>' : 'vec4<f32>') : (aF16 ? 'f16' : 'f32')}>;
@group(0) @binding(2) var<storage, read> b: array<${vecB ? 'vec4<u32>' : (half ? 'u32' : (bF16 ? 'f16' : 'f32'))}>;
@group(0) @binding(3) var<storage, read_write> c: array<${vecEpilogue ? (cF16 ? 'vec2<u32>' : 'vec4<f32>') : (pair?.cVec4 ? (cF16 ? 'vec2<u32>' : 'vec4<f32>') : cType)}>;
@group(0) @binding(4) var<storage, read> bias: array<${vecEpilogue ? 'vec4<f32>' : 'f32'}>;
${gate ? `@group(0) @binding(5) var<storage, read> gsc: array<${vecEpilogue ? (gF16 ? 'vec2<u32>' : 'vec4<f32>') : (gF16 ? 'f16' : 'f32')}>;` : ''}
${vecEpilogue && (cF16 || gF16) ? `fn unpack4f16(u: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(vec4<f16>(bitcast<vec2<f16>>(u.x), bitcast<vec2<f16>>(u.y)));
}
fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
${pair ? `${pair.decls ?? ''}
fn bRow(v: u32) -> u32 { ${pair.bRow ?? 'return v;'} }
${pair.body}` : 'fn bRow(v: u32) -> u32 { return v; }'}
${sm8 ? '' : `var<workgroup> staged_a: array<f16, ${tileM * 24}>;
var<workgroup> staged_b: array<f16, 2048>;`}
var<workgroup> scratch: array<${scType}, ${scratchSize}>;
${inLn && sm8 && !sm8f32 ? `var<workgroup> lnStat: array<f32, ${tileM * 2}>;` : ''}
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
  @builtin(subgroup_id) sg: u32
) {
  let tilesN = (p.n + 127u) / 128u;
  let tilesM = (p.m + ${tileM - 1}u) / ${tileM}u;
  let flat = wid.x + wid.y * 65535u;
  ${pair ? '_ = bias[0];' : ''}
  let batch = flat / (tilesN * tilesM);
  let inBatch = batch < p.batches;
  let batchClamped = min(batch, p.batches - 1u);
  let tile = flat % (tilesN * tilesM);
  let m0 = (tile / tilesN) * ${tileM}u;
  let n0 = (tile % tilesN) * 128u;
  let b0 = batchClamped / p.b1;
  let b1 = batchClamped % p.b1;
  let baseA = p.offA + b0 * p.sA0 + b1 * p.sA1;
  let baseB = p.offB + b0 * p.sB0 + b1 * p.sB1;

  ${vecIO ? `let rA = li / 4u;
  let kA4 = li % 4u;
  let rowA = min(m0 + rA, p.m - 1u);
  let aRowBase4 = (baseA + rowA * p.sAm) / 4u + kA4;
  let aWrite = ${aBaseOff}rA * 24u + kA4 * 4u;` : `let rA = li / ${aThreadsPerRow}u;
  let kA = (li % ${aThreadsPerRow}u) * ${aPerThread}u;
  let rowA = m0 + rA;
  let aValid = inBatch && (rowA < p.m);
  let aRowBase = baseA + rowA * p.sAm;
  let aWrite = ${aBaseOff}rA * 24u + kA;`}

  let cB = li / 2u;
  let kkB = (li & 1u) * 8u;
  let rowB = ${vecB ? 'min(n0 + cB, p.n - 1u)' : 'n0 + cB'};
  ${vecB ? '' : 'let bValid = inBatch && (rowB < p.n);'}
  ${vecB
    ? 'let bRowBase8 = (baseB + bRow(rowB) * p.sBn) / 8u + (li & 1u);'
    : (half ? 'let bRowBase = (baseB + bRow(rowB) * p.sBn + kkB) / 2u;' : 'let bRowBase = baseB + bRow(rowB) * p.sBn;')}

  ${blocks.map((i) => sm8
    ? `var mAcc_${i}_00 = subgroup_matrix_result<${stType}, 8, 8>();
  var mAcc_${i}_01 = subgroup_matrix_result<${stType}, 8, 8>();
  var mAcc_${i}_10 = subgroup_matrix_result<${stType}, 8, 8>();
  var mAcc_${i}_11 = subgroup_matrix_result<${stType}, 8, 8>();`
    : `var mAcc_${i} = subgroup_matrix_result<f32, 16, 16>();`).join('\n  ')}

  let bDst = li * 8u;
  ${inLn ? 'var sumA = 0.0;\n  var sqSumA = 0.0;' : ''}
  ${vecIO ? `var next_a = ${aF16 ? 'vec2<u32>(0u)' : 'vec4<f32>(0.0)'};` : `var next_a = ${aVecType}(0.0);`}
  ${vecB ? 'var next_b = vec4<u32>(0u);' : `var next_p0 = vec2<${stType}>(0.0);
  var next_p1 = vec2<${stType}>(0.0);
  var next_p2 = vec2<${stType}>(0.0);
  var next_p3 = vec2<${stType}>(0.0);`}
  {
    ${vecIO ? `${tileM === 32 ? 'if (li < 128u) {' : '{'}
      let a0 = a[aRowBase4];
      ${aF16 ? `let av = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(a0.x), bitcast<vec2<f16>>(a0.y)));` : `let av = vec4<${stType}>(a0);`}
      ${inLn ? 'let af = vec4<f32>(av); sumA += af.x + af.y + af.z + af.w; sqSumA += dot(af, af);' : ''}
      ${stA}[aWrite] = av.x;
      ${stA}[aWrite + 1u] = av.y;
      ${stA}[aWrite + 2u] = av.z;
      ${stA}[aWrite + 3u] = av.w;
    }` : `let fullK0 = 16u <= p.k;
    if (aValid) {
      ${aPerThread === 4 ? `if (fullK0 || kA + 3u < p.k) {
        let aAddr = aRowBase + kA * p.sAk;
        next_a = vec4<${stType}>(${stType}(a[aAddr]), ${stType}(a[aAddr + p.sAk]), ${stType}(a[aAddr + 2u * p.sAk]), ${stType}(a[aAddr + 3u * p.sAk]));
      } else {
        if (kA < p.k) { next_a.x = ${stType}(a[aRowBase + kA * p.sAk]); }
        if (kA + 1u < p.k) { next_a.y = ${stType}(a[aRowBase + (kA + 1u) * p.sAk]); }
        if (kA + 2u < p.k) { next_a.z = ${stType}(a[aRowBase + (kA + 2u) * p.sAk]); }
      }` : `if (fullK0 || kA + 1u < p.k) {
        let aAddr = aRowBase + kA * p.sAk;
        next_a = vec2<${stType}>(${stType}(a[aAddr]), ${stType}(a[aAddr + p.sAk]));
      } else {
        if (kA < p.k) { next_a.x = ${stType}(a[aRowBase + kA * p.sAk]); }
      }`}
    }
    ${stA}[aWrite] = next_a.x;
    ${stA}[aWrite + 1u] = next_a.y;
    ${aPerThread === 4 ? `${stA}[aWrite + 2u] = next_a.z;
    ${stA}[aWrite + 3u] = next_a.w;` : ''}`}
    ${vecB ? `{
      let w4 = b[bRowBase8];
      let p0 = ${sm8f32 ? 'unpack2x16float(w4.x)' : 'bitcast<vec2<f16>>(w4.x)'};
      let p1 = ${sm8f32 ? 'unpack2x16float(w4.y)' : 'bitcast<vec2<f16>>(w4.y)'};
      let p2 = ${sm8f32 ? 'unpack2x16float(w4.z)' : 'bitcast<vec2<f16>>(w4.z)'};
      let p3 = ${sm8f32 ? 'unpack2x16float(w4.w)' : 'bitcast<vec2<f16>>(w4.w)'};
      ${stB}[bDst] = p0.x;
      ${stB}[bDst + 1u] = p0.y;
      ${stB}[bDst + 2u] = p1.x;
      ${stB}[bDst + 3u] = p1.y;
      ${stB}[bDst + 4u] = p2.x;
      ${stB}[bDst + 5u] = p2.y;
      ${stB}[bDst + 6u] = p3.x;
      ${stB}[bDst + 7u] = p3.y;
    }` : `if (bValid) {
      ${half ? `if (fullK0) {
        next_p0 = ${sm8f32 ? 'unpack2x16float(b[bRowBase])' : 'bitcast<vec2<f16>>(b[bRowBase])'};
        next_p1 = ${sm8f32 ? 'unpack2x16float(b[bRowBase + 1u])' : 'bitcast<vec2<f16>>(b[bRowBase + 1u])'};
        next_p2 = ${sm8f32 ? 'unpack2x16float(b[bRowBase + 2u])' : 'bitcast<vec2<f16>>(b[bRowBase + 2u])'};
        next_p3 = ${sm8f32 ? 'unpack2x16float(b[bRowBase + 3u])' : 'bitcast<vec2<f16>>(b[bRowBase + 3u])'};
      } else {
        if (kkB < p.k) { let t = ${sm8f32 ? 'unpack2x16float(b[bRowBase])' : 'bitcast<vec2<f16>>(b[bRowBase])'}; next_p0.x = t.x; if (kkB + 1u < p.k) { next_p0.y = t.y; } }
        if (kkB + 2u < p.k) { let t = ${sm8f32 ? 'unpack2x16float(b[bRowBase + 1u])' : 'bitcast<vec2<f16>>(b[bRowBase + 1u])'}; next_p1.x = t.x; if (kkB + 3u < p.k) { next_p1.y = t.y; } }
        if (kkB + 4u < p.k) { let t = ${sm8f32 ? 'unpack2x16float(b[bRowBase + 2u])' : 'bitcast<vec2<f16>>(b[bRowBase + 2u])'}; next_p2.x = t.x; if (kkB + 5u < p.k) { next_p2.y = t.y; } }
        if (kkB + 6u < p.k) { let t = ${sm8f32 ? 'unpack2x16float(b[bRowBase + 3u])' : 'bitcast<vec2<f16>>(b[bRowBase + 3u])'}; next_p3.x = t.x; if (kkB + 7u < p.k) { next_p3.y = t.y; } }
      }` : `let bOff = bRowBase + kkB * p.sBk;
      if (fullK0 || kkB + 7u < p.k) {
        next_p0 = vec2<${stType}>(${stType}(b[bOff]), ${stType}(b[bOff + p.sBk]));
        next_p1 = vec2<${stType}>(${stType}(b[bOff + 2u * p.sBk]), ${stType}(b[bOff + 3u * p.sBk]));
        next_p2 = vec2<${stType}>(${stType}(b[bOff + 4u * p.sBk]), ${stType}(b[bOff + 5u * p.sBk]));
        next_p3 = vec2<${stType}>(${stType}(b[bOff + 6u * p.sBk]), ${stType}(b[bOff + 7u * p.sBk]));
      } else {
        if (kkB < p.k) { next_p0.x = ${stType}(b[bOff]); }
        if (kkB + 1u < p.k) { next_p0.y = ${stType}(b[bOff + p.sBk]); }
        if (kkB + 2u < p.k) { next_p1.x = ${stType}(b[bOff + 2u * p.sBk]); }
        if (kkB + 3u < p.k) { next_p1.y = ${stType}(b[bOff + 3u * p.sBk]); }
        if (kkB + 4u < p.k) { next_p2.x = ${stType}(b[bOff + 4u * p.sBk]); }
        if (kkB + 5u < p.k) { next_p2.y = ${stType}(b[bOff + 5u * p.sBk]); }
        if (kkB + 6u < p.k) { next_p3.x = ${stType}(b[bOff + 6u * p.sBk]); }
        if (kkB + 7u < p.k) { next_p3.y = ${stType}(b[bOff + 7u * p.sBk]); }
      }`}
    }
    ${stB}[bDst] = next_p0.x;
    ${stB}[bDst + 1u] = next_p0.y;
    ${stB}[bDst + 2u] = next_p1.x;
    ${stB}[bDst + 3u] = next_p1.y;
    ${stB}[bDst + 4u] = next_p2.x;
    ${stB}[bDst + 5u] = next_p2.y;
    ${stB}[bDst + 6u] = next_p3.x;
    ${stB}[bDst + 7u] = next_p3.y;`}
  }
  workgroupBarrier();

  ${vecIO && vecB ? `for (var kNext = 16u; kNext < p.k; kNext += 16u) {
    next_a = a[aRowBase4 + kNext / 4u];
    next_b = b[bRowBase8 + kNext / 8u];
    ${mmaTile}
    workgroupBarrier();
    ${stageNext}
    workgroupBarrier();
  }
  ${mmaTile}
  workgroupBarrier();` : `for (var k0 = 0u; k0 < p.k; k0 += 16u) {
    let kNext = k0 + 16u;
    let hasNext = kNext < p.k;
    if (hasNext) {
      ${vecIO ? `next_a = a[aRowBase4 + kNext / 4u];` : `let fullK = kNext + 16u <= p.k;
      next_a = ${aVecType}(0.0);
      if (aValid) {
        let k = kNext + kA;
        ${aPerThread === 4 ? `if (fullK || k + 3u < p.k) {
          let aAddr = aRowBase + k * p.sAk;
          next_a = vec4<${stType}>(${stType}(a[aAddr]), ${stType}(a[aAddr + p.sAk]), ${stType}(a[aAddr + 2u * p.sAk]), ${stType}(a[aAddr + 3u * p.sAk]));
        } else {
          if (k < p.k) { next_a.x = ${stType}(a[aRowBase + k * p.sAk]); }
          if (k + 1u < p.k) { next_a.y = ${stType}(a[aRowBase + (k + 1u) * p.sAk]); }
          if (k + 2u < p.k) { next_a.z = ${stType}(a[aRowBase + (k + 2u) * p.sAk]); }
        }` : `if (fullK || k + 1u < p.k) {
          let aAddr = aRowBase + k * p.sAk;
          next_a = vec2<${stType}>(${stType}(a[aAddr]), ${stType}(a[aAddr + p.sAk]));
        } else {
          if (k < p.k) { next_a.x = ${stType}(a[aRowBase + k * p.sAk]); }
        }`}
      }`}
      ${vecB ? `next_b = b[bRowBase8 + kNext / 8u];` : `next_p0 = vec2<${stType}>(0.0);
      next_p1 = vec2<${stType}>(0.0);
      next_p2 = vec2<${stType}>(0.0);
      next_p3 = vec2<${stType}>(0.0);
      if (bValid) {
        ${half ? `let bOff = bRowBase + kNext / 2u;
        if (fullK) {
          next_p0 = ${sm8f32 ? 'unpack2x16float(b[bOff])' : 'bitcast<vec2<f16>>(b[bOff])'};
          next_p1 = ${sm8f32 ? 'unpack2x16float(b[bOff + 1u])' : 'bitcast<vec2<f16>>(b[bOff + 1u])'};
          next_p2 = ${sm8f32 ? 'unpack2x16float(b[bOff + 2u])' : 'bitcast<vec2<f16>>(b[bOff + 2u])'};
          next_p3 = ${sm8f32 ? 'unpack2x16float(b[bOff + 3u])' : 'bitcast<vec2<f16>>(b[bOff + 3u])'};
        } else {
          let k = kNext + kkB;
          if (k < p.k) { let t = ${sm8f32 ? 'unpack2x16float(b[bOff])' : 'bitcast<vec2<f16>>(b[bOff])'}; next_p0.x = t.x; if (k + 1u < p.k) { next_p0.y = t.y; } }
          if (k + 2u < p.k) { let t = ${sm8f32 ? 'unpack2x16float(b[bOff + 1u])' : 'bitcast<vec2<f16>>(b[bOff + 1u])'}; next_p1.x = t.x; if (k + 3u < p.k) { next_p1.y = t.y; } }
          if (k + 4u < p.k) { let t = ${sm8f32 ? 'unpack2x16float(b[bOff + 2u])' : 'bitcast<vec2<f16>>(b[bOff + 2u])'}; next_p2.x = t.x; if (k + 5u < p.k) { next_p2.y = t.y; } }
          if (k + 6u < p.k) { let t = ${sm8f32 ? 'unpack2x16float(b[bOff + 3u])' : 'bitcast<vec2<f16>>(b[bOff + 3u])'}; next_p3.x = t.x; if (k + 7u < p.k) { next_p3.y = t.y; } }
        }` : `let k = kNext + kkB;
        let bOff = bRowBase + k * p.sBk;
        if (fullK || k + 7u < p.k) {
          next_p0 = vec2<${stType}>(${stType}(b[bOff]), ${stType}(b[bOff + p.sBk]));
          next_p1 = vec2<${stType}>(${stType}(b[bOff + 2u * p.sBk]), ${stType}(b[bOff + 3u * p.sBk]));
          next_p2 = vec2<${stType}>(${stType}(b[bOff + 4u * p.sBk]), ${stType}(b[bOff + 5u * p.sBk]));
          next_p3 = vec2<${stType}>(${stType}(b[bOff + 6u * p.sBk]), ${stType}(b[bOff + 7u * p.sBk]));
        } else {
          if (k < p.k) { next_p0.x = ${stType}(b[bOff]); }
          if (k + 1u < p.k) { next_p0.y = ${stType}(b[bOff + p.sBk]); }
          if (k + 2u < p.k) { next_p1.x = ${stType}(b[bOff + 2u * p.sBk]); }
          if (k + 3u < p.k) { next_p1.y = ${stType}(b[bOff + 3u * p.sBk]); }
          if (k + 4u < p.k) { next_p2.x = ${stType}(b[bOff + 4u * p.sBk]); }
          if (k + 5u < p.k) { next_p2.y = ${stType}(b[bOff + 5u * p.sBk]); }
          if (k + 6u < p.k) { next_p3.x = ${stType}(b[bOff + 6u * p.sBk]); }
          if (k + 7u < p.k) { next_p3.y = ${stType}(b[bOff + 7u * p.sBk]); }
        }`}
      }`}
    }
    ${mmaTile}
    workgroupBarrier();
    if (hasNext) {
      ${vecIO ? `${tileM === 32 ? 'if (li < 128u) {' : '{'}
        ${aF16 ? `let av = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_a.x), bitcast<vec2<f16>>(next_a.y)));` : `let av = vec4<${stType}>(next_a);`}
        ${inLn ? 'let af = vec4<f32>(av); sumA += af.x + af.y + af.z + af.w; sqSumA += dot(af, af);' : ''}
        ${stA}[aWrite] = av.x;
        ${stA}[aWrite + 1u] = av.y;
        ${stA}[aWrite + 2u] = av.z;
        ${stA}[aWrite + 3u] = av.w;
      }` : `${stA}[aWrite] = next_a.x;
      ${stA}[aWrite + 1u] = next_a.y;
      ${aPerThread === 4 ? `${stA}[aWrite + 2u] = next_a.z;
      ${stA}[aWrite + 3u] = next_a.w;` : ''}`}
      ${vecB ? `{
        let p0 = ${sm8f32 ? 'unpack2x16float(next_b.x)' : 'bitcast<vec2<f16>>(next_b.x)'};
        let p1 = ${sm8f32 ? 'unpack2x16float(next_b.y)' : 'bitcast<vec2<f16>>(next_b.y)'};
        let p2 = ${sm8f32 ? 'unpack2x16float(next_b.z)' : 'bitcast<vec2<f16>>(next_b.z)'};
        let p3 = ${sm8f32 ? 'unpack2x16float(next_b.w)' : 'bitcast<vec2<f16>>(next_b.w)'};
        ${stB}[bDst] = p0.x;
        ${stB}[bDst + 1u] = p0.y;
        ${stB}[bDst + 2u] = p1.x;
        ${stB}[bDst + 3u] = p1.y;
        ${stB}[bDst + 4u] = p2.x;
        ${stB}[bDst + 5u] = p2.y;
        ${stB}[bDst + 6u] = p3.x;
        ${stB}[bDst + 7u] = p3.y;
      }` : `${stB}[bDst] = next_p0.x;
      ${stB}[bDst + 1u] = next_p0.y;
      ${stB}[bDst + 2u] = next_p1.x;
      ${stB}[bDst + 3u] = next_p1.y;
      ${stB}[bDst + 4u] = next_p2.x;
      ${stB}[bDst + 5u] = next_p2.y;
      ${stB}[bDst + 6u] = next_p3.x;
      ${stB}[bDst + 7u] = next_p3.y;`}
    }
    workgroupBarrier();
  }`}
  ${inLn ? `{
    sumA += subgroupShuffleXor(sumA, 1u);
    sumA += subgroupShuffleXor(sumA, 2u);
    sqSumA += subgroupShuffleXor(sqSumA, 1u);
    sqSumA += subgroupShuffleXor(sqSumA, 2u);
    if (kA4 == 0u && rA < ${tileM}u) {
      let invK = 1.0 / f32(p.k);
      let mean = sumA * invK;
      let invStd = inverseSqrt(max(sqSumA * invK - mean * mean, 0.0) + 1e-5);
      ${sm8 && !sm8f32 ? `lnStat[rA * 2u] = mean;
      lnStat[rA * 2u + 1u] = invStd;` : `let scIdx = ${sm8f32
        ? `${lnOff}u + rA * 2u`
        : colSplit
          ? `select((rA / 4u) * 136u + 128u + (rA % 4u) * 2u, rA * 34u + 32u, n0 < ${colSplit}u)`
          : '(rA / 4u) * 136u + 128u + (rA % 4u) * 2u'};
      scratch[scIdx] = mean;
      scratch[scIdx + 1u] = invStd;`}
    }
  }` : ''}
  ${vecEpilogue ? `let rE = li / 32u;
  let c4 = li % 32u;
  let nCol = n0 + c4 * 4u;
  let colValid = inBatch && (nCol < p.n);
  let baseC = p.offC + b0 * p.sC0 + b1 * p.sC1;
  ${!hasBias ? '_ = bias[0];' : `var bVal4 = vec4<f32>(0.0);
  ${inLn ? 'var wSum4 = vec4<f32>(0.0);' : ''}
  if (colValid) {
    bVal4 = bias[(b0 * p.n + nCol) / 4u];
    ${inLn ? 'wSum4 = bias[(p.n + nCol) / 4u];' : ''}
  }`}` : `let rBase = li / 64u;
  let col = li % 64u;
  let baseC = p.offC + b0 * p.sC0 + b1 * p.sC1;
  ${pair || !hasBias ? '_ = bias[0];' : `var bVal0 = 0.0;
  var bVal1 = 0.0;
  if (inBatch) {
    if (n0 + col < p.n) { bVal0 = bias[b0 * p.n + n0 + col]; }
    if (n0 + col + 64u < p.n) { bVal1 = bias[b0 * p.n + n0 + col + 64u]; }
  }`}`}
  ${sm8 && (!pair || pair.singleBlockBody) ? blocks.map((bIdx) => {
    const storeCode = colSplit
      ? `if (n0 < ${colSplit}u) {
    ${storeMat16(bIdx, 'sg * 288u', true, 18)}
  } else {
    ${storeMat16(bIdx, 'sg * 16u', false, 136)}
  }`
      : storeMat16(bIdx, 'sg * 16u', false, 136);
    return `${storeCode}
  workgroupBarrier();
  ${bIdx + 1 === numBlocks ? 'if (!inBatch) { return; }\n  {' : 'if (inBatch) {'}
    ${pair?.singleBlockBody ? pair.singleBlockBody(bIdx) : vecEpilogue ? `{
      if (colValid) {
        ${[0, 1].map((s) => `{
          let rLocal = ${bIdx * 16 + s * 8}u + rE;
          let m = m0 + rLocal;
          if (m < p.m) {
            let sb = (rE + ${s * 8}u) * 136u + c4 * 4u;
            let raw4 = vec4<f32>(f32(scratch[sb]), f32(scratch[sb + 1u]), f32(scratch[sb + 2u]), f32(scratch[sb + 3u]));
            ${inLn ? (sm8 && !sm8f32
              ? `let v4 = (raw4 - lnStat[rLocal * 2u] * wSum4) * lnStat[rLocal * 2u + 1u]${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bVal4' : ''};`
              : `let scIdx = ${lnOff}u + rLocal * 2u;
            let v4 = (raw4 - f32(scratch[scIdx]) * wSum4) * f32(scratch[scIdx + 1u])${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bVal4' : ''};`) : `let v4 = raw4${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bVal4' : ''};`}
            let v = ${actType === 1 ? 'max(v4, vec4<f32>(0.0))' : actType === 2 ? 'vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v4))' : 'v4'};
            let at4 = (baseC + m * p.sCm + nCol) / 4u;
            ${gate ? `let gv = ${gF16 ? 'unpack4f16(gsc[(p.gOff + m * p.gStride + nCol) / 4u])' : 'gsc[(p.gOff + m * p.gStride + nCol) / 4u]'};
            ${addOnly ? 'let res = v + gv;' : gSigm ? `let res = ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'} + v / (vec4<f32>(1.0) + exp(-gv));` : `let res = ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'} + v * gv;`}
            c[at4] = ${cF16 ? 'pack4f16(res)' : 'res'};` : acc ? `let res = ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'} + v;
            c[at4] = ${cF16 ? 'pack4f16(res)' : 'res'};` : `c[at4] = ${cF16 ? 'pack4f16(v)' : 'v'};`}
          }
        }`).join('\n        ')}
      }
    }` : `{
      ${[0, 1, 2, 3].map((s) => `let sb_${s} = (rBase + ${s * 4}u) * 136u + col;
      let v0_${s} = f32(scratch[sb_${s}])${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bVal0' : ''};
      let v1_${s} = f32(scratch[sb_${s} + 64u])${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bVal1' : ''};`).join('\n      ')}
      ${[0, 1, 2, 3].map((s) => `{
        let m = m0 + ${bIdx * 16 + s * 4}u + rBase;
        if (m < p.m) {
          let v0 = v0_${s};
          let v1 = v1_${s};
          let rowC = baseC + m * p.sCm;
          let n_0 = n0 + col;
          if (n_0 < p.n) {
            let v = ${actType === 1 ? 'max(v0, 0.0)' : actType === 2 ? '1.0 / (1.0 + exp(-v0))' : 'v0'};
            let at = rowC + n_0 * p.sCn;
            ${gate ? (addOnly ? `let gv = f32(gsc[p.gOff + m * p.gStride + n_0]);
            c[at] = ${cType}(v + gv);` : gSigm ? `let gv = f32(gsc[p.gOff + m * p.gStride + n_0]);
            c[at] = ${cType}(f32(c[at]) + v / (1.0 + exp(-gv)));` : `let gv = f32(gsc[p.gOff + m * p.gStride + n_0]);
            c[at] = ${cType}(f32(c[at]) + v * gv);`) : acc ? `c[at] = ${cType}(f32(c[at]) + v);` : `c[at] = ${cType}(v);`}
          }
          let n_1 = n_0 + 64u;
          if (n_1 < p.n) {
            let v = ${actType === 1 ? 'max(v1, 0.0)' : actType === 2 ? '1.0 / (1.0 + exp(-v1))' : 'v1'};
            let at = rowC + n_1 * p.sCn;
            ${gate ? (addOnly ? `let gv = f32(gsc[p.gOff + m * p.gStride + n_1]);
            c[at] = ${cType}(v + gv);` : gSigm ? `let gv = f32(gsc[p.gOff + m * p.gStride + n_1]);
            c[at] = ${cType}(f32(c[at]) + v / (1.0 + exp(-gv)));` : `let gv = f32(gsc[p.gOff + m * p.gStride + n_1]);
            c[at] = ${cType}(f32(c[at]) + v * gv);`) : acc ? `c[at] = ${cType}(f32(c[at]) + v);` : `c[at] = ${cType}(v);`}
          }
        }
      }`).join('\n      ')}
    }`}
  }${bIdx + 1 < numBlocks ? '\n  workgroupBarrier();' : ''}`;
  }).join('\n  ') : pairs.map((pIdx) => {
    const i0 = pIdx * 2;
    const i1 = pIdx * 2 + 1;
    const storeCode = colSplit
      ? `if (n0 < ${colSplit}u) {
    ${storeMat16(i0, 'sg * 544u', true, 34)}
    ${storeMat16(i1, 'sg * 544u + 16u', true, 34)}
  } else {
    ${storeMat16(i0, 'sg * 16u', false, 136)}
    ${storeMat16(i1, '2176u + sg * 16u', false, 136)}
  }`
      : pair?.colMajorStore
        ? `${storeMat16(i0, 'sg * 544u', true, 34)}
  ${storeMat16(i1, 'sg * 544u + 16u', true, 34)}`
        : `${storeMat16(i0, 'sg * 16u', false, 136)}
  ${storeMat16(i1, '2176u + sg * 16u', false, 136)}`;
    return `${storeCode}
  workgroupBarrier();
  ${pIdx + 1 === numPairs ? 'if (!inBatch) { return; }\n  {' : 'if (inBatch) {'}
    ${pair?.blockBody ? pair.blockBody(pIdx) : vecEpilogue ? `{
      if (colValid) {
        ${[0, 1, 2, 3].map((s) => `{
          let rLocal = ${pIdx * 32 + s * 8}u + rE;
          let m = m0 + rLocal;
          if (m < p.m) {
            let sb = (rE + ${s * 8}u) * 136u + c4 * 4u;
            let raw4 = vec4<f32>(f32(scratch[sb]), f32(scratch[sb + 1u]), f32(scratch[sb + 2u]), f32(scratch[sb + 3u]));
            ${inLn ? (sm8 ? `let v4 = (raw4 - lnStat[rLocal * 2u] * wSum4) * lnStat[rLocal * 2u + 1u]${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bVal4' : ''};` : `let scIdx = (rLocal / 4u) * 136u + 128u + (rLocal % 4u) * 2u;
            let v4 = (raw4 - scratch[scIdx] * wSum4) * scratch[scIdx + 1u]${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bVal4' : ''};`) : `let v4 = raw4${hasAlpha ? ' * p.alpha' : ''}${hasBias ? ' + bVal4' : ''};`}
            let v = ${actType === 1 ? 'max(v4, vec4<f32>(0.0))' : actType === 2 ? 'vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v4))' : 'v4'};
            let at4 = (baseC + m * p.sCm + nCol) / 4u;
            ${gate ? `let gv = ${gF16 ? 'unpack4f16(gsc[(p.gOff + m * p.gStride + nCol) / 4u])' : 'gsc[(p.gOff + m * p.gStride + nCol) / 4u]'};
            ${addOnly ? 'let res = v + gv;' : gSigm ? `let res = ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'} + v / (vec4<f32>(1.0) + exp(-gv));` : `let res = ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'} + v * gv;`}
            c[at4] = ${cF16 ? 'pack4f16(res)' : 'res'};` : acc ? `let res = ${cF16 ? 'unpack4f16(c[at4])' : 'c[at4]'} + v;
            c[at4] = ${cF16 ? 'pack4f16(res)' : 'res'};` : `c[at4] = ${cF16 ? 'pack4f16(v)' : 'v'};`}
          }
        }`).join('\n        ')}
      }
    }` : `{
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((s) => `let sb_${s} = (rBase + ${s * 4}u) * 136u + col;
      let v0_${s} = f32(scratch[sb_${s}])${hasAlpha ? ' * p.alpha' : ''}${!pair && hasBias ? ' + bVal0' : ''};
      let v1_${s} = f32(scratch[sb_${s} + 64u])${hasAlpha ? ' * p.alpha' : ''}${!pair && hasBias ? ' + bVal1' : ''};`).join('\n      ')}
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((s) => `{
        let m = m0 + ${pIdx * 32 + s * 4}u + rBase;
        if (m < p.m) {
          let v0 = v0_${s};
          let v1 = v1_${s};
          ${pair ? 'pairOutCol(m, n0, col, v0, v1);' : `let rowC = baseC + m * p.sCm;
          let n_0 = n0 + col;
          if (n_0 < p.n) {
            let v = ${actType === 1 ? 'max(v0, 0.0)' : actType === 2 ? '1.0 / (1.0 + exp(-v0))' : 'v0'};
            let at = rowC + n_0 * p.sCn;
            ${gate ? (addOnly ? `let gv = f32(gsc[p.gOff + m * p.gStride + n_0]);
            c[at] = ${cType}(v + gv);` : gSigm ? `let gv = f32(gsc[p.gOff + m * p.gStride + n_0]);
            c[at] = ${cType}(f32(c[at]) + v / (1.0 + exp(-gv)));` : `let gv = f32(gsc[p.gOff + m * p.gStride + n_0]);
            c[at] = ${cType}(f32(c[at]) + v * gv);`) : acc ? `c[at] = ${cType}(f32(c[at]) + v);` : `c[at] = ${cType}(v);`}
          }
          let n_1 = n_0 + 64u;
          if (n_1 < p.n) {
            let v = ${actType === 1 ? 'max(v1, 0.0)' : actType === 2 ? '1.0 / (1.0 + exp(-v1))' : 'v1'};
            let at = rowC + n_1 * p.sCn;
            ${gate ? (addOnly ? `let gv = f32(gsc[p.gOff + m * p.gStride + n_1]);
            c[at] = ${cType}(v + gv);` : gSigm ? `let gv = f32(gsc[p.gOff + m * p.gStride + n_1]);
            c[at] = ${cType}(f32(c[at]) + v / (1.0 + exp(-gv)));` : `let gv = f32(gsc[p.gOff + m * p.gStride + n_1]);
            c[at] = ${cType}(f32(c[at]) + v * gv);`) : acc ? `c[at] = ${cType}(f32(c[at]) + v);` : `c[at] = ${cType}(v);`}
          }`}
        }
      }`).join('\n      ')}
    }`}
  }${pIdx + 1 < numPairs ? '\n  workgroupBarrier();' : ''}`;
  }).join('\n  ')}
}`;
}

/**
 * Tensor Core (`chromium_experimental_subgroup_matrix`) `32 x 64` attention `P * V * sigm(G)` (`SGY = 2, SGX = 4`, 256 threads).
 * All 8 subgroups in the workgroup are 100% utilized across the 64 columns of a single head `h`, loading `V` (`[16, 64]`)
 * with 1 coalesced `vec4<f32>` per thread and writing `att` with 128-bit `vec4<f32>` stores.
 */
function attPvSource(vgF16 = false, sm8 = false, H = 12, D = 768) {
  const lt = vgF16 ? 'f16' : 'f32';
  const vt = vgF16 ? 'vec2<u32>' : 'vec4<f32>';
  const stType = sm8 ? 'f32' : 'f16';
  const D4 = D / 4;
  const qkvRow4 = vgF16 ? 2 * D4 : 4 * D4;
  const vOff4 = vgF16 ? 0 : 2 * D4;
  const gOff4 = vgF16 ? D4 : 3 * D4;
  return `enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
struct P { n: u32, nn: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> logits: array<${lt}>;
@group(0) @binding(2) var<storage, read> qkv: array<${vt}>;
@group(0) @binding(3) var<storage, read_write> att: array<${vt}>;
var<workgroup> staged_a: array<${stType}, 768>;
var<workgroup> staged_b: array<${stType}, 1152>;
var<workgroup> scratch: array<f32, 2304>;
${vgF16 ? `fn unpack4f16(u: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(vec4<f16>(bitcast<vec2<f16>>(u.x), bitcast<vec2<f16>>(u.y)));
}
fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
  @builtin(subgroup_id) sg: u32
) {
  let tilesM = (p.n + 31u) / 32u;
  let flat = wid.x + wid.y * 65535u;
  let h = flat / tilesM;
  let inBatch = h < ${H}u;
  let hClamped = min(h, ${H - 1}u);
  let m0 = (flat % tilesM) * 32u;
  let sgM = sg / 4u;
  let sgN = sg % 4u;

  let rA = li / 8u;
  let kA = (li % 8u) * 2u;
  let rowA = min(m0 + rA, p.n - 1u);
  let aRowBase = hClamped * p.nn + rowA * p.n;
  let aWrite = rA * 24u + kA;

  let rV = li / 16u;
  let cV4 = li % 16u;
  let vColBase4 = ${vOff4}u + hClamped * 16u + cV4;
  let bWrite = rV * 72u + cV4 * 4u;

  ${sm8 ? `var mAcc_00 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc_01 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc_10 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc_11 = subgroup_matrix_result<f32, 8, 8>();` : 'var mAcc = subgroup_matrix_result<f32, 16, 16>();'}
  var next_a0 = logits[aRowBase + min(kA, p.n - 1u)];
  var next_a1 = logits[aRowBase + min(kA + 1u, p.n - 1u)];
  var next_v4 = qkv[min(rV, p.n - 1u) * ${qkvRow4}u + vColBase4];
  staged_a[aWrite] = select(${stType}(0.0), ${stType}(next_a0), kA < p.n);
  staged_a[aWrite + 1u] = select(${stType}(0.0), ${stType}(next_a1), kA + 1u < p.n);
  ${vgF16 ? `{
    let pv0 = ${sm8 ? 'unpack2x16float(next_v4.x)' : 'bitcast<vec2<f16>>(next_v4.x)'};
    let pv1 = ${sm8 ? 'unpack2x16float(next_v4.y)' : 'bitcast<vec2<f16>>(next_v4.y)'};
    staged_b[bWrite] = pv0.x;
    staged_b[bWrite + 1u] = pv0.y;
    staged_b[bWrite + 2u] = pv1.x;
    staged_b[bWrite + 3u] = pv1.y;
  }` : `staged_b[bWrite] = ${stType}(next_v4.x);
  staged_b[bWrite + 1u] = ${stType}(next_v4.y);
  staged_b[bWrite + 2u] = ${stType}(next_v4.z);
  staged_b[bWrite + 3u] = ${stType}(next_v4.w);`}
  workgroupBarrier();

  for (var k0 = 0u; k0 < p.n; k0 += 16u) {
    let kNext = k0 + 16u;
    let hasNext = kNext < p.n;
    if (hasNext) {
      next_a0 = logits[aRowBase + min(kNext + kA, p.n - 1u)];
      next_a1 = logits[aRowBase + min(kNext + kA + 1u, p.n - 1u)];
      next_v4 = qkv[min(kNext + rV, p.n - 1u) * ${qkvRow4}u + vColBase4];
    }
    ${sm8 ? [0, 8].map((ks) => `{
      let left0 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&staged_a, sgM * 384u + ${ks}u, false, 24u);
      let left1 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&staged_a, sgM * 384u + ${192 + ks}u, false, 24u);
      let right0 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&staged_b, ${ks * 72}u + sgN * 16u, false, 72u);
      let right1 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&staged_b, ${ks * 72 + 8}u + sgN * 16u, false, 72u);
      mAcc_00 = subgroupMatrixMultiplyAccumulate(left0, right0, mAcc_00);
      mAcc_01 = subgroupMatrixMultiplyAccumulate(left0, right1, mAcc_01);
      mAcc_10 = subgroupMatrixMultiplyAccumulate(left1, right0, mAcc_10);
      mAcc_11 = subgroupMatrixMultiplyAccumulate(left1, right1, mAcc_11);
    }`).join('\n    ') : `let left = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&staged_a, sgM * 384u, false, 24u);
    let right = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&staged_b, sgN * 16u, false, 72u);
    mAcc = subgroupMatrixMultiplyAccumulate(left, right, mAcc);`}
    workgroupBarrier();
    if (hasNext) {
      staged_a[aWrite] = select(${stType}(0.0), ${stType}(next_a0), kNext + kA < p.n);
      staged_a[aWrite + 1u] = select(${stType}(0.0), ${stType}(next_a1), kNext + kA + 1u < p.n);
      ${vgF16 ? `let pv0 = ${sm8 ? 'unpack2x16float(next_v4.x)' : 'bitcast<vec2<f16>>(next_v4.x)'};
      let pv1 = ${sm8 ? 'unpack2x16float(next_v4.y)' : 'bitcast<vec2<f16>>(next_v4.y)'};
      staged_b[bWrite] = pv0.x;
      staged_b[bWrite + 1u] = pv0.y;
      staged_b[bWrite + 2u] = pv1.x;
      staged_b[bWrite + 3u] = pv1.y;` : `staged_b[bWrite] = ${stType}(next_v4.x);
      staged_b[bWrite + 1u] = ${stType}(next_v4.y);
      staged_b[bWrite + 2u] = ${stType}(next_v4.z);
      staged_b[bWrite + 3u] = ${stType}(next_v4.w);`}
    }
    workgroupBarrier();
  }

  ${sm8 ? `let scBase = (sgM * 16u) * 72u + sgN * 16u;
  subgroupMatrixStore(&scratch, scBase, mAcc_00, false, 72u);
  subgroupMatrixStore(&scratch, scBase + 8u, mAcc_01, false, 72u);
  subgroupMatrixStore(&scratch, scBase + 8u * 72u, mAcc_10, false, 72u);
  subgroupMatrixStore(&scratch, scBase + 8u * 72u + 8u, mAcc_11, false, 72u);` : 'subgroupMatrixStore(&scratch, (sgM * 16u) * 72u + sgN * 16u, mAcc, false, 72u);'}
  workgroupBarrier();
  if (!inBatch) { return; }

  let gColBase4 = ${gOff4}u + hClamped * 16u + cV4;
  let attColBase4 = hClamped * 16u + cV4;
  let r0 = m0 + rV;
  if (r0 < p.n) {
    let sb0 = rV * 72u + cV4 * 4u;
    let o0 = vec4<f32>(scratch[sb0], scratch[sb0 + 1u], scratch[sb0 + 2u], scratch[sb0 + 3u]);
    ${vgF16 ? `let g0 = unpack4f16(qkv[r0 * ${qkvRow4}u + gColBase4]);
    att[r0 * ${D4}u + attColBase4] = pack4f16(o0 * g0);` : `let g0 = qkv[r0 * ${qkvRow4}u + gColBase4];
    att[r0 * ${D4}u + attColBase4] = o0 / (vec4<f32>(1.0) + exp(-g0));`}
  }
  let r1 = r0 + 16u;
  if (r1 < p.n) {
    let sb1 = (rV + 16u) * 72u + cV4 * 4u;
    let o1 = vec4<f32>(scratch[sb1], scratch[sb1 + 1u], scratch[sb1 + 2u], scratch[sb1 + 3u]);
    ${vgF16 ? `let g1 = unpack4f16(qkv[r1 * ${qkvRow4}u + gColBase4]);
    att[r1 * ${D4}u + attColBase4] = pack4f16(o1 * g1);` : `let g1 = qkv[r1 * ${qkvRow4}u + gColBase4];
    att[r1 * ${D4}u + attColBase4] = o1 / (vec4<f32>(1.0) + exp(-g1));`}
  }
}`;
}

/**
 * Fused `[T, nn] -> [rows, T]` coalesced tile transpose + LayerNorm(width=T).
 * Fast tiled path when `T % 128 === 0` (`16` rows/workgroup); general subgroup-per-row fallback otherwise.
 */
function transposeLnOutSource(outF16 = false, inF16 = false, hasB = false, T = 256, fast = T % 128 === 0 && T <= 512) {
  if (!fast) {
    const xt = inF16 ? 'f16' : 'f32';
    const yt = outF16 ? 'f16' : 'f32';
    return `${outF16 || inF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, nn: u32, r0: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<${xt}>;
@group(0) @binding(2) var<storage, read_write> y: array<${yt}>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
${hasB ? '@group(0) @binding(4) var<storage, read> b: array<f32>;\n' : ''}@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let row = (wid.x + wid.y * 65535u) * 4u + (li / 32u);
  let lane = li % 32u;
  let live = row < p.rows;
  let rGlobal = p.r0 + min(row, p.rows - 1u);
  var sum = 0.0;
  for (var c = lane; c < ${T}u; c += 32u) {
    sum += f32(x[c * p.nn + rGlobal]);
  }
  let mean = r32Add(sum) / ${T}.0;
  var sq = 0.0;
  for (var c = lane; c < ${T}u; c += 32u) {
    let d = f32(x[c * p.nn + rGlobal]) - mean;
    sq += d * d;
  }
  let inv = inverseSqrt(r32Add(sq) / ${T}.0 + p.eps);
  if (!live) { return; }
  let yb = row * ${T}u;
  for (var c = lane; c < ${T}u; c += 32u) {
    let d = f32(x[c * p.nn + rGlobal]) - mean;
    y[yb + c] = ${yt}(d * inv * w[c]${hasB ? ' + b[c]' : ''});
  }
}`;
  }
  const k4Count = T / 128;
  const k4Idx = Array.from({ length: k4Count }, (_, k) => k);
  const sSteps = T / 64;
  const tileStride = T + 2;
  const tileSize = 16 * tileStride;
  const T4 = T / 4;
  const yt = outF16 ? 'vec2<u32>' : 'vec4<f32>';
  const xType = inF16 ? 'vec2<u32>' : 'vec4<f32>';
  return `${outF16 || inF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, nnStride4: u32, r0: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<${xType}>;
@group(0) @binding(2) var<storage, read_write> y: array<${yt}>;
@group(0) @binding(3) var<storage, read> w: array<vec4<f32>>;
${hasB ? '@group(0) @binding(4) var<storage, read> b: array<vec4<f32>>;\n' : ''}var<workgroup> tile: array<f32, ${tileSize}>;
${inF16 ? `fn unpack4f16(u: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(vec4<f16>(bitcast<vec2<f16>>(u.x), bitcast<vec2<f16>>(u.y)));
}` : ''}
${outF16 ? `fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let wg = wid.x + wid.y * 65535u;
  let baseRow = wg * 16u;
  let gLoad = li % 4u;
  let cLoad0 = li / 4u;
  let rLocal = baseRow + gLoad * 4u;
  let rGlobal4 = (p.r0 + rLocal) / 4u;
  let gValid = rLocal < p.rows;
  let tb0 = (gLoad * 4u) * ${tileStride}u + cLoad0;
  for (var s = 0u; s < ${sSteps}u; s += 1u) {
    let c = s * 64u + cLoad0;
    var v4 = vec4<f32>(0.0);
    if (gValid) {
      let raw = x[c * p.nnStride4 + rGlobal4];
      v4 = ${inF16 ? 'unpack4f16(raw)' : 'raw'};
    }
    let tb = tb0 + s * 64u;
    tile[tb] = v4.x;
    tile[tb + ${tileStride}u] = v4.y;
    tile[tb + ${2 * tileStride}u] = v4.z;
    tile[tb + ${3 * tileStride}u] = v4.w;
  }
  workgroupBarrier();

  let rowBase = (li / 32u) * ${2 * tileStride}u;
  let lane = li % 32u;
  ${k4Idx.map((k4) => `let w${k4} = w[${k4 * 32}u + lane];`).join('\n  ')}
  ${hasB ? k4Idx.map((k4) => `let b${k4} = b[${k4 * 32}u + lane];`).join('\n  ') : ''}
  ${[0, 1].map((r) => `let r_${r} = (li / 32u) * 2u + ${r}u;
  let rb4_${r} = (rowBase + ${r * tileStride}u) + lane * 4u;
  ${k4Idx.map((k4) => `let sb${k4}_${r} = rb4_${r} + ${k4 * 128}u;
  let v${k4}_${r} = vec4<f32>(tile[sb${k4}_${r}], tile[sb${k4}_${r} + 1u], tile[sb${k4}_${r} + 2u], tile[sb${k4}_${r} + 3u]);`).join('\n  ')}
  let s4_${r} = ${k4Idx.map((k4) => `v${k4}_${r}`).join(' + ')};
  let mean_${r} = r32Add(s4_${r}.x + s4_${r}.y + s4_${r}.z + s4_${r}.w) / ${T}.0;
  ${k4Idx.map((k4) => `let d${k4}_${r} = v${k4}_${r} - vec4<f32>(mean_${r});`).join('\n  ')}
  let q4_${r} = ${k4Idx.map((k4) => `d${k4}_${r} * d${k4}_${r}`).join(' + ')};
  let inv_${r} = inverseSqrt(r32Add(q4_${r}.x + q4_${r}.y + q4_${r}.z + q4_${r}.w) / ${T}.0 + p.eps);
  if (baseRow + r_${r} < p.rows) {
    let yb4 = (baseRow + r_${r}) * ${T4}u + lane;
    ${k4Idx.map((k4) => `y[yb4 + ${k4 * 32}u] = ${outF16 ? `pack4f16(d${k4}_${r} * inv_${r} * w${k4}${hasB ? ` + b${k4}` : ''})` : `d${k4}_${r} * inv_${r} * w${k4}${hasB ? ` + b${k4}` : ''}`};`).join('\n    ')}
  }`).join('\n  ')}
  let live = baseRow < p.rows;
  if (!live) { return; }
}`;
}

/**
 * Fused `z[a, j, d] += combine(pp[j, d], pp[a, P + d])` + optional `zc[a, j, :] = LayerNorm_w(z[a, j, :])`.
 * Supports `pairWrite = 'hadamard'` (`*`) and `'sum'` (`+`) for arbitrary pair width `P`.
 */
function pairWriteLnInSource(outF16 = false, separateZIn = false, splitPp = false, noLn = false, P = 384, pairWrite = 'hadamard') {
  if (pairWrite !== 'hadamard' && pairWrite !== 'sum') {
    throw new Error(`pairWriteLnInSource: unsupported pairWrite ${JSON.stringify(pairWrite)}`);
  }
  const splits = typeof splitPp === 'number' ? splitPp : (splitPp ? 4 : 0);
  const ppSum = (strideVar) => {
    const pairs = [];
    for (let k = 0; k < splits; k += 2) {
      const a = k === 0 ? 'pp[idx]' : `pp[idx + ${k}u * ${strideVar}]`;
      const b = k + 1 < splits ? `pp[idx + ${k + 1}u * ${strideVar}]` : null;
      pairs.push(b ? `(${a} + ${b})` : a);
    }
    return pairs.join(' + ');
  };
  const op = pairWrite === 'sum' ? '+' : '*';
  const zSrc = separateZIn ? 'zIn' : 'z';
  if (P % 128 !== 0 || P > 1024) {
    const zt = outF16 ? 'f16' : 'f32';
    return `${outF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, n: u32, r0: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> z: array<${zt}>;
@group(0) @binding(2) var<storage, read> pp: array<f32>;
${noLn ? (separateZIn ? `@group(0) @binding(3) var<storage, read> zIn: array<${zt}>;` : '') : `@group(0) @binding(3) var<storage, read_write> zc: array<${zt}>;
@group(0) @binding(4) var<storage, read> w: array<f32>;
${separateZIn ? `@group(0) @binding(5) var<storage, read> zIn: array<${zt}>;` : ''}`}
${splits > 0 ? `fn PP(idx: u32) -> f32 {
  let s = p.n * ${2 * P}u;
  return ${ppSum('s')};
}` : 'fn PP(idx: u32) -> f32 { return pp[idx]; }'}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let r = (wid.x + wid.y * 65535u) * 8u + (li / 32u);
  let lane = li % 32u;
  let live = r < p.rows;
  let row = min(r, p.rows - 1u);
  let rGlobal = p.r0 + row;
  let a = rGlobal / p.n;
  let j = rGlobal % p.n;
  let zb = rGlobal * ${P}u;
  let jBase = j * ${2 * P}u;
  let aBase = a * ${2 * P}u + ${P}u;
  var sum = 0.0;
  for (var d = lane; d < ${P}u; d += 32u) {
    let v = f32(${zSrc}[zb + d]) + (PP(jBase + d) ${op} PP(aBase + d));
    if (live) { z[zb + d] = ${zt}(v); }
    sum += v;
  }
  ${noLn ? '' : `let mean = r32Add(sum) / ${P}.0;
  var sq = 0.0;
  for (var d = lane; d < ${P}u; d += 32u) {
    let diff = f32(z[zb + d]) - mean;
    sq += diff * diff;
  }
  let inv = inverseSqrt(r32Add(sq) / ${P}.0 + p.eps);
  if (!live) { return; }
  let yb = row * ${P}u;
  for (var d = lane; d < ${P}u; d += 32u) {
    let diff = f32(z[zb + d]) - mean;
    zc[yb + d] = ${zt}(diff * inv * w[d]);
  }`}
}`;
  }
  const K = P / 128;
  const kIdx = Array.from({ length: K }, (_, k) => k);
  const P4 = P / 4;
  const P2_4 = 2 * P4;
  const vt = outF16 ? 'vec2<u32>' : 'vec4<f32>';
  return `${outF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, n: u32, r0: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> z: array<${vt}>;
@group(0) @binding(2) var<storage, read> pp: array<vec4<f32>>;
${noLn ? (separateZIn ? `@group(0) @binding(3) var<storage, read> zIn: array<${vt}>;` : '') : `@group(0) @binding(3) var<storage, read_write> zc: array<${vt}>;
@group(0) @binding(4) var<storage, read> w: array<vec4<f32>>;
${separateZIn ? `@group(0) @binding(5) var<storage, read> zIn: array<${vt}>;` : ''}`}
var<workgroup> shA: array<vec4<f32>, ${P2_4}>;
${splits > 0 ? `fn PP(idx: u32) -> vec4<f32> {
  let s4 = p.n * ${P2_4}u;
  return ${ppSum('s4')};
}` : 'fn PP(idx: u32) -> vec4<f32> { return pp[idx]; }'}
${outF16 ? `fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}
fn unpack4f16(u: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(vec4<f16>(bitcast<vec2<f16>>(u.x), bitcast<vec2<f16>>(u.y)));
}` : ''}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let rBase = (wid.x + wid.y * 65535u) * 8u;
  let sg = li / 32u;
  let lane = li % 32u;
  let r = rBase + sg;
  let live = r < p.rows;
  let row = min(r, p.rows - 1u);
  let rGlobal = p.r0 + row;
  let a = rGlobal / p.n;
  let j = rGlobal % p.n;
  let a0 = (p.r0 + min(rBase, p.rows - 1u)) / p.n;
  let a1 = (p.r0 + min(rBase + 7u, p.rows - 1u)) / p.n;
  let useShA = (a1 - a0) <= 1u;
  if (useShA) {
    if (sg == 0u) {
      let aBase0 = a0 * ${P2_4}u + ${P4}u + lane;
      ${kIdx.map((k) => `shA[lane + ${k * 32}u] = PP(aBase0 + ${k * 32}u);`).join('\n      ')}
    } else if (sg == 1u && a1 != a0) {
      let aBase1 = a1 * ${P2_4}u + ${P4}u + lane;
      ${kIdx.map((k) => `shA[${P4}u + lane + ${k * 32}u] = PP(aBase1 + ${k * 32}u);`).join('\n      ')}
    }
  }
  let xb = rGlobal * ${P4}u + lane;
  let jBase = j * ${P2_4}u + lane;
  ${kIdx.map((k) => `let z_${k} = ${outF16 ? `unpack4f16(${zSrc}[xb + ${k * 32}u])` : `${zSrc}[xb + ${k * 32}u]`};
  let pj_${k} = PP(jBase + ${k * 32}u);`).join('\n  ')}
  workgroupBarrier();
  ${kIdx.map((k) => `var pa_${k}: vec4<f32>;`).join('\n  ')}
  if (useShA) {
    let aOff = select(0u, ${P4}u, a != a0) + lane;
    ${kIdx.map((k) => `pa_${k} = shA[aOff + ${k * 32}u];`).join('\n    ')}
  } else {
    let aBaseDirect = a * ${P2_4}u + ${P4}u + lane;
    ${kIdx.map((k) => `pa_${k} = PP(aBaseDirect + ${k * 32}u);`).join('\n    ')}
  }
  ${kIdx.map((k) => `let v_${k} = z_${k} + (pj_${k} ${op} pa_${k});`).join('\n  ')}
  if (live) {
    ${kIdx.map((k) => `z[xb + ${k * 32}u] = ${outF16 ? `pack4f16(v_${k})` : `v_${k}`};`).join('\n    ')}
  }
  ${noLn ? '' : `let s4 = ${kIdx.map((k) => `v_${k}`).join(' + ')};
  let mean = r32Add(s4.x + s4.y + s4.z + s4.w) / ${P}.0;
  ${kIdx.map((k) => `let d_${k} = v_${k} - vec4<f32>(mean);`).join('\n  ')}
  let q4 = ${kIdx.map((k) => `d_${k} * d_${k}`).join(' + ')};
  let inv = inverseSqrt(r32Add(q4.x + q4.y + q4.z + q4.w) / ${P}.0 + p.eps);
  if (!live) { return; }
  let yb = row * ${P4}u + lane;
  ${kIdx.map((k) => `zc[yb + ${k * 32}u] = ${outF16 ? `pack4f16(d_${k} * inv * w[lane + ${k * 32}u])` : `d_${k} * inv * w[lane + ${k * 32}u]`};`).join('\n  ')}`}
}`;
}

function splitReduceNormSource(splits = 4, width = 768, rms = true, hasAdaln = true, postNorm = true, hasNorm2 = false, hasW1 = true, hasLinB = false, addOnly = false, separateGb = false, norm2Rms = false, outF16 = false) {
  const K4 = width / 128;
  const kIdx = Array.from({ length: K4 }, (_, k) => k);
  const outC4 = width / 4;
  const gbVar = separateGb ? 'gbBuf' : 'gsc';
  return `${outF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, total4: u32, gOff4: u32, gStride4: u32, gbOff4: u32, gbStride4: u32, hasB1: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gsc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> yn1: array<${outF16 ? 'vec2<u32>' : 'vec4<f32>'}>;
@group(0) @binding(5) var<storage, read> w1: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> b1: array<vec4<f32>>;
${hasNorm2 ? `@group(0) @binding(7) var<storage, read_write> yn2: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> wb2: array<vec4<f32>>;` : separateGb ? '@group(0) @binding(7) var<storage, read> gbBuf: array<vec4<f32>>;' : ''}
fn sigm4(v: vec4<f32>) -> vec4<f32> { return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v)); }
${outF16 ? `fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let r = (wid.x + wid.y * 65535u) * 4u + (li / 32u);
  let lane = li % 32u;
  let live = r < p.rows;
  let row = min(r, p.rows - 1u);
  let rb = row * ${outC4}u + lane;
  let gb0 = p.gOff4 + row * p.gStride4 + lane;
  ${!hasW1 ? '_ = w1[0];' : ''}
  ${!hasLinB ? '' : '_ = p.hasB1;'}
  ${kIdx.map((k) => {
    const idx = `rb + ${k * 32}u`;
    const terms = Array.from({ length: splits }, (_, sp) => `s[${idx} + ${sp}u * p.total4]`);
    const sumExpr = splits === 4 ? `(${terms[0]} + ${terms[1]}) + (${terms[2]} + ${terms[3]})` : terms.join(' + ');
    const biased = hasLinB ? `((${sumExpr}) + b1[lane + ${k * 32}u])` : `(${sumExpr})`;
    return addOnly
      ? `let v_${k} = ${biased} + gsc[gb0 + ${k * 32}u];`
      : `let v_${k} = y[${idx}] + ${biased} * sigm4(gsc[gb0 + ${k * 32}u]);`;
  }).join('\n  ')}
  if (live) {
    ${kIdx.map((k) => `y[rb + ${k * 32}u] = v_${k};`).join('\n    ')}
  }
  ${!rms || (hasNorm2 && !norm2Rms) ? `let s4 = ${kIdx.map((k) => `v_${k}`).join(' + ')};
  let mean = r32Add(s4.x + s4.y + s4.z + s4.w) / ${width}.0;
  ${kIdx.map((k) => `let dl_${k} = v_${k} - vec4<f32>(mean);`).join('\n  ')}` : ''}
  ${hasNorm2 && !norm2Rms ? `let ql4 = ${kIdx.map((k) => `dl_${k} * dl_${k}`).join(' + ')};
  let invL = inverseSqrt(r32Add(ql4.x + ql4.y + ql4.z + ql4.w) / ${width}.0 + p.eps);
  if (live) {
    ${kIdx.map((k) => `yn2[rb + ${k * 32}u] = dl_${k} * invL * wb2[lane + ${k * 32}u] + wb2[${outC4}u + lane + ${k * 32}u];`).join('\n    ')}
  }` : ''}
  ${rms ? kIdx.map((k) => `let d_${k} = v_${k};`).join('\n  ') : kIdx.map((k) => `let d_${k} = dl_${k};`).join('\n  ')}
  let q4 = ${kIdx.map((k) => `d_${k} * d_${k}`).join(' + ')};
  let inv = inverseSqrt(r32Add(q4.x + q4.y + q4.z + q4.w) / ${width}.0 + p.eps);
  ${hasNorm2 && norm2Rms ? `if (live) {
    ${kIdx.map((k) => `yn2[rb + ${k * 32}u] = d_${k} * inv * wb2[lane + ${k * 32}u];`).join('\n    ')}
  }` : ''}
  ${hasAdaln && postNorm ? `let adaBase = p.gbOff4 + row * p.gbStride4 + lane;
  ${kIdx.map((k) => `let a_${k} = d_${k} * inv * sigm4(${gbVar}[adaBase + ${k * 32}u]) + ${gbVar}[adaBase + ${outC4 + k * 32}u];`).join('\n  ')}
  ${rms ? kIdx.map((k) => `let d2_${k} = a_${k};`).join('\n  ') : `let s2 = ${kIdx.map((k) => `a_${k}`).join(' + ')};
  let mean2 = r32Add(s2.x + s2.y + s2.z + s2.w) / ${width}.0;
  ${kIdx.map((k) => `let d2_${k} = a_${k} - vec4<f32>(mean2);`).join('\n  ')}`}
  let q2 = ${kIdx.map((k) => `d2_${k} * d2_${k}`).join(' + ')};
  let inv2 = inverseSqrt(r32Add(q2.x + q2.y + q2.z + q2.w) / ${width}.0 + p.eps);
  if (!live) { return; }
  ${kIdx.map((k) => `{
    let c = lane + ${k * 32}u;
    var u = d2_${k} * inv2 * w1[c];
    if (p.hasB1 != 0u) { u += b1[c]; }
    yn1[rb + ${k * 32}u] = ${outF16 ? 'pack4f16(u)' : 'u'};
  }`).join('\n  ')}` : hasAdaln ? `if (!live) { return; }
  let adaBase = p.gbOff4 + row * p.gbStride4 + lane;
  ${kIdx.map((k) => `{
    var u = d_${k} * inv;
    ${hasW1 ? `let c = lane + ${k * 32}u; u *= w1[c]; if (p.hasB1 != 0u) { u += b1[c]; }` : ''}
    let outVal = u * sigm4(${gbVar}[adaBase + ${k * 32}u]) + ${gbVar}[adaBase + ${outC4 + k * 32}u];
    yn1[rb + ${k * 32}u] = ${outF16 ? 'pack4f16(outVal)' : 'outVal'};
  }`).join('\n  ')}` : `if (!live) { return; }
  ${kIdx.map((k) => `{
    let c = lane + ${k * 32}u;
    var u = d_${k} * inv${hasW1 ? ' * w1[c]' : ''};
    if (p.hasB1 != 0u) { u += b1[c]; }
    yn1[rb + ${k * 32}u] = ${outF16 ? 'pack4f16(u)' : 'u'};
  }`).join('\n  ')}`}
}`;
}

function splitReduceQkNormSource(splits = 2, rms = true, hasB = false, outF16 = false, D = 768, useQkNorm = true) {
  const K = D / 128;
  const kIdx = Array.from({ length: K }, (_, k) => k);
  const D4 = D / 4;
  const vt = outF16 ? 'vec2<u32>' : 'vec4<f32>';
  return `${outF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, total4: u32, eps: f32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> qkvgB: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> qkv: array<${vt}>;
@group(0) @binding(4) var<storage, read_write> qk: array<${vt}>;
${useQkNorm ? `@group(0) @binding(5) var<storage, read> w: array<vec4<f32>>;
${hasB ? '@group(0) @binding(6) var<storage, read> b: array<vec4<f32>>;' : ''}` : ''}
${outF16 ? `fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let r = wid.x + wid.y * 65535u;
  let live = r < p.rows;
  let row = min(r, p.rows - 1u);
  let seg = li / 32u;
  let lane = li % 32u;
  let base4 = row * ${4 * D4}u + seg * ${D4}u + lane;
  let biasBase4 = seg * ${D4}u + lane;
  ${kIdx.map((k) => {
    const idx = `base4 + ${k * 32}u`;
    const sumExpr = Array.from({ length: splits }, (_, sp) => `s[${idx} + ${sp}u * p.total4]`).join(' + ');
    return `let v_${k} = (${sumExpr}) + qkvgB[biasBase4 + ${k * 32}u];`;
  }).join('\n  ')}
  ${useQkNorm ? `${rms ? kIdx.map((k) => `let d_${k} = v_${k};`).join('\n  ') : `let s4 = ${kIdx.map((k) => `v_${k}`).join(' + ')};
  let mean = r32Add(s4.x + s4.y + s4.z + s4.w) / ${D}.0;
  ${kIdx.map((k) => `let d_${k} = v_${k} - vec4<f32>(mean);`).join('\n  ')}`}
  let q4 = ${kIdx.map((k) => `d_${k} * d_${k}`).join(' + ')};
  let inv = inverseSqrt(r32Add(q4.x + q4.y + q4.z + q4.w) / ${D}.0 + p.eps);` : ''}
  if (!live) { return; }
  if (seg < 2u) {
    let qkBase4 = row * ${2 * D4}u + seg * ${D4}u + lane;
    ${kIdx.map((k) => useQkNorm ? `{
      let c = biasBase4 + ${k * 32}u;
      let u = d_${k} * inv * w[c]${hasB ? ' + b[c]' : ''};
      qk[qkBase4 + ${k * 32}u] = ${outF16 ? 'pack4f16(u)' : 'u'};
    }` : `qk[qkBase4 + ${k * 32}u] = ${outF16 ? `pack4f16(v_${k})` : `v_${k}`};`).join('\n    ')}
  } else {
    ${outF16 ? `let vgBase4 = row * ${2 * D4}u + (seg - 2u) * ${D4}u + lane;
    if (seg == 2u) {
      ${kIdx.map((k) => `qkv[vgBase4 + ${k * 32}u] = pack4f16(v_${k});`).join('\n      ')}
    } else {
      ${kIdx.map((k) => `qkv[vgBase4 + ${k * 32}u] = pack4f16(vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v_${k})));`).join('\n      ')}
    }` : kIdx.map((k) => `qkv[base4 + ${k * 32}u] = v_${k};`).join('\n    ')}
  }
}`;
}

function splitReduceSource(splits = 4, gate = false, vec4 = false) {
  if (vec4) {
    const terms = Array.from({ length: splits }, (_, s) => `s[idx4 + ${s}u * total4]`);
    const sumExpr = splits === 4
      ? `(${terms[0]} + ${terms[1]}) + (${terms[2]} + ${terms[3]})`
      : terms.join(' + ');
    return `
struct P { total: u32, outC: u32, yOff: u32, yStride: u32, bias: u32, act: u32, accumulate: u32, gOff: u32, gStride: u32, gSigm: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
${gate ? '@group(0) @binding(4) var<storage, read> gsc: array<vec4<f32>>;' : ''}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let idx4 = (wid.x + wid.y * 65535u) * 256u + li;
  let total4 = p.total / 4u;
  let live = idx4 < total4;
  if (!live) { return; }
  let outC4 = p.outC / 4u;
  let m = idx4 / outC4;
  let n4 = idx4 % outC4;
  var v = ${sumExpr};
  if (p.bias != 0u) { v += bias[n4]; }
  if (p.act == 1u) { v = max(v, vec4<f32>(0.0)); }
  if (p.act == 2u) { v = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v)); }
  let at4 = (p.yOff / 4u) + m * (p.yStride / 4u) + n4;
  ${gate ? `let gv = gsc[(p.gOff / 4u) + m * (p.gStride / 4u) + n4];
  if (p.gSigm == 2u) {
    y[at4] = v + gv;
  } else if (p.gSigm != 0u) {
    y[at4] = y[at4] + v / (vec4<f32>(1.0) + exp(-gv));
  } else {
    y[at4] = y[at4] + v * gv;
  }` : `if (p.accumulate != 0u) { v += y[at4]; }
  y[at4] = v;`}
}`;
  }
  const terms = Array.from({ length: splits }, (_, s) => `s[idx + ${s}u * p.total]`);
  const sumExpr = splits === 4
    ? `(${terms[0]} + ${terms[1]}) + (${terms[2]} + ${terms[3]})`
    : terms.join(' + ');
  return `
struct P { total: u32, outC: u32, yOff: u32, yStride: u32, bias: u32, act: u32, accumulate: u32, gOff: u32, gStride: u32, gSigm: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
${gate ? '@group(0) @binding(4) var<storage, read> gsc: array<f32>;' : ''}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let idx = (wid.x + wid.y * 65535u) * 256u + li;
  let live = idx < p.total;
  if (!live) { return; }
  let m = idx / p.outC;
  let n = idx % p.outC;
  var v = ${sumExpr};
  if (p.bias != 0u) { v += bias[n]; }
  if (p.act == 1u) { v = max(v, 0.0); }
  if (p.act == 2u) { v = 1.0 / (1.0 + exp(-v)); }
  let at = p.yOff + m * p.yStride + n;
  ${gate ? `let gv = gsc[p.gOff + m * p.gStride + n];
  if (p.gSigm == 2u) {
    y[at] = v + gv;
  } else if (p.gSigm != 0u) {
    y[at] = y[at] + v / (1.0 + exp(-gv));
  } else {
    y[at] = y[at] + v * gv;
  }` : `if (p.accumulate != 0u) { v += y[at]; }
  y[at] = v;`}
}`;
}

/**
 * Row norm: y = norm(x) [* w] [+ b] [* sigm(gb_gamma) + gb_beta].
 * Specializes on `K = width / 64` when `width` is a multiple of 64 (<= 1024) so each row is read from global memory ONCE
 * and kept in registers across mean, variance, and writeback.
 */
function normSource(rms, inPlace, width = 0, hasAdaln = false, postNorm = false, preNorm = false, outF16 = false, copyX = false, dual = false, hasW = true, hasB = false, transpose = false, inF16 = false) {
  const K4 = width > 0 && width % 128 === 0 && width <= 1024 ? width / 128 : 0;
  if (K4 > 0) {
    const kIdx = Array.from({ length: K4 }, (_, k) => k);
    const xt = inF16 ? 'vec2<u32>' : 'vec4<f32>';
    const vt = outF16 ? 'vec2<u32>' : 'vec4<f32>';
    const packY = (expr) => (outF16 ? `pack4f16(${expr})` : expr);
    const needW = hasW || postNorm || preNorm;
    const needB = hasB;
    return `${outF16 || inF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, width: u32, xStride: u32, yStride: u32, xOff: u32, yOff: u32, hasW: u32, hasB: u32,
  eps: f32, gbOff: u32, gbStride: u32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
${inPlace ? '' : `@group(0) @binding(1) var<storage, read> x: array<${xt}>;`}
@group(0) @binding(2) var<storage, read_write> y: array<${vt}>;
${needW ? '@group(0) @binding(3) var<storage, read> w: array<vec4<f32>>;' : ''}
${needB ? '@group(0) @binding(4) var<storage, read> bv: array<vec4<f32>>;' : ''}
${hasAdaln ? '@group(0) @binding(5) var<storage, read> gb: array<vec4<f32>>;' : ''}
${copyX ? '@group(0) @binding(6) var<storage, read_write> xCopy: array<vec4<f32>>;' : ''}
${inF16 ? `fn unpack4f16(u: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(vec4<f16>(bitcast<vec2<f16>>(u.x), bitcast<vec2<f16>>(u.y)));
}` : ''}
fn X4(i: u32) -> vec4<f32> { return ${inF16 ? 'unpack4f16(x[i])' : `${inPlace ? 'y' : 'x'}[i]`}; }
fn sigm4(v: vec4<f32>) -> vec4<f32> { return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v)); }
${outF16 ? `fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let r = (wid.x + wid.y * 65535u) * 4u + (li / 32u);
  let lane = li % 32u;
  let live = r < p.rows;
  let row = min(r, p.rows - 1u);
  ${dual ? `let groups = select(1u, p.pad0, p.pad0 > 1u);
  let gRows = p.rows / groups;
  let gIdx = row / gRows;
  let rInG = row % gRows;
  let halfRows = gRows / 2u;
  let isSecond = rInG >= halfRows;
  let rEff = select(rInG, rInG - halfRows, isSecond);
  let wBase = (gIdx * 2u + select(0u, 1u, isSecond)) * ${K4 * 32}u;
  let xColOff = select(0u, select(0u, ${width}u, p.xStride > ${width}u), isSecond);
  let xb = (p.xOff + xColOff + rEff * p.xStride) / 4u + lane;` : transpose ? `let xRow = (row % p.pad0) * p.pad0 + (row / p.pad0);
  let xb = (p.xOff + xRow * p.xStride) / 4u + lane;` : `let xb = (p.xOff + row * p.xStride) / 4u + lane;`}
  ${kIdx.map((k) => `let v_${k} = X4(xb + ${k * 32}u);`).join('\n  ')}
  ${rms ? kIdx.map((k) => `let d_${k} = v_${k};`).join('\n  ') : `let s4 = ${kIdx.map((k) => `v_${k}`).join(' + ')};
  let mean = r32Add(s4.x + s4.y + s4.z + s4.w) / ${width}.0;
  ${kIdx.map((k) => `let d_${k} = v_${k} - vec4<f32>(mean);`).join('\n  ')}`}
  let q4 = ${kIdx.map((k) => `d_${k} * d_${k}`).join(' + ')};
  let inv = inverseSqrt(r32Add(q4.x + q4.y + q4.z + q4.w) / ${width}.0 + p.eps);
  ${hasAdaln && postNorm ? `let gBase = (p.gbOff + row * p.gbStride) / 4u + lane;
  ${kIdx.map((k) => `let a_${k} = d_${k} * inv * sigm4(gb[gBase + ${k * 32}u]) + gb[gBase + ${width / 4 + k * 32}u];`).join('\n  ')}
  ${rms ? kIdx.map((k) => `let d2_${k} = a_${k};`).join('\n  ') : `let s2 = ${kIdx.map((k) => `a_${k}`).join(' + ')};
  let mean2 = r32Add(s2.x + s2.y + s2.z + s2.w) / ${width}.0;
  ${kIdx.map((k) => `let d2_${k} = a_${k} - vec4<f32>(mean2);`).join('\n  ')}`}
  let q2 = ${kIdx.map((k) => `d2_${k} * d2_${k}`).join(' + ')};
  let inv2 = inverseSqrt(r32Add(q2.x + q2.y + q2.z + q2.w) / ${width}.0 + p.eps);
  if (!live) { return; }
  let yb = (p.yOff + row * p.yStride) / 4u + lane;
  ${kIdx.map((k) => `{
    let c = lane + ${k * 32}u;
    let v = d2_${k} * inv2 * w[c]${hasB ? ' + bv[c]' : ''};
    y[yb + ${k * 32}u] = ${packY('v')};
    ${copyX ? `xCopy[yb + ${k * 32}u] = v_${k};` : ''}
  }`).join('\n  ')}` : preNorm ? `${kIdx.map((k) => `let a_${k} = d_${k} * inv * w[lane + ${k * 32}u];`).join('\n  ')}
  let q2 = ${kIdx.map((k) => `a_${k} * a_${k}`).join(' + ')};
  let inv2 = inverseSqrt(r32Add(q2.x + q2.y + q2.z + q2.w) / ${width}.0 + p.eps);
  if (!live) { return; }
  let yb = (p.yOff + row * p.yStride) / 4u + lane;
  ${hasAdaln ? `let gBase = (p.gbOff + row * p.gbStride) / 4u + lane;
  ${kIdx.map((k) => `{
    y[yb + ${k * 32}u] = ${packY(`a_${k} * inv2 * sigm4(gb[gBase + ${k * 32}u]) + gb[gBase + ${width / 4 + k * 32}u]`)};
  }`).join('\n  ')}` : kIdx.map((k) => `{
    y[yb + ${k * 32}u] = ${packY(`a_${k} * inv2${hasB ? ` * bv[lane + ${k * 32}u]` : ''}`)};
  }`).join('\n  ')}` : dual ? `if (!live) { return; }
  let yRow = select(rEff, gIdx * 3u * halfRows + rInG, p.yStride <= ${width}u);
  let yb = (p.yOff + select(0u, ${width}u, isSecond && (p.yStride > ${width}u)) + yRow * p.yStride) / 4u + lane;
  ${hasAdaln ? `let gBase = (p.gbOff + rEff * p.gbStride) / 4u + lane;` : ''}
  ${kIdx.map((k) => `{
    let c = wBase + lane + ${k * 32}u;
    var v = d_${k} * inv${hasW ? ' * w[c]' : ''}${hasB ? ' + bv[c]' : ''};
    ${hasAdaln ? `v = v * sigm4(gb[gBase + ${k * 32}u]) + gb[gBase + ${width / 4 + k * 32}u];` : ''}
    y[yb + ${k * 32}u] = ${packY('v')};
    if (isSecond && (p.yStride <= ${width}u)) {
      y[yb + halfRows * (${width / 4}u) + ${k * 32}u] = ${packY(`v_${k}`)};
    }
  }`).join('\n  ')}` : `if (!live) { return; }
  let yb = (p.yOff + row * p.yStride) / 4u + lane;
  ${hasAdaln ? `let gBase = (p.gbOff + row * p.gbStride) / 4u + lane;` : ''}
  ${kIdx.map((k) => `{
    let c = lane + ${k * 32}u;
    var v = d_${k} * inv${hasW ? ' * w[c]' : ''}${hasB ? ' + bv[c]' : ''};
    ${hasAdaln ? `v = v * sigm4(gb[gBase + ${k * 32}u]) + gb[gBase + ${width / 4 + k * 32}u];` : ''}
    y[yb + ${k * 32}u] = ${packY('v')};
  }`).join('\n  ')}`}
}`;
  }
  return `enable subgroups;
struct P { rows: u32, width: u32, xStride: u32, yStride: u32, xOff: u32, yOff: u32, hasW: u32, hasB: u32,
  eps: f32, gbOff: u32, gbStride: u32, pad0: u32 };
@group(0) @binding(0) var<uniform> p: P;
${inPlace ? '' : '@group(0) @binding(1) var<storage, read> x: array<f32>;'}
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> bv: array<f32>;
${hasAdaln ? '@group(0) @binding(5) var<storage, read> gb: array<f32>;' : ''}
${copyX ? '@group(0) @binding(6) var<storage, read_write> xCopy: array<f32>;' : ''}
var<workgroup> red: array<f32, 2>;
fn X(i: u32) -> f32 { return ${inPlace ? 'y' : 'x'}[i]; }
fn sigm(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn reduce(li: u32, val: f32) -> f32 {
  let s = r32Add(val);
  if (li % 32u == 0u) { red[li / 32u] = s; }
  workgroupBarrier();
  let res = red[0] + red[1];
  workgroupBarrier();
  return res;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let r = wid.x + wid.y * 65535u;
  let live = r < p.rows;
  let row = min(r, p.rows - 1u);
  ${dual ? `let groups = select(1u, p.pad0, p.pad0 > 1u);
  let gRows = p.rows / groups;
  let gIdx = row / gRows;
  let rInG = row % gRows;
  let halfRows = gRows / 2u;
  let isSecond = rInG >= halfRows;
  let rEff = select(rInG, rInG - halfRows, isSecond);
  let wBase = (gIdx * 2u + select(0u, 1u, isSecond)) * p.width;
  let xColOff = select(0u, select(0u, p.width, p.xStride > p.width), isSecond);
  let xb = p.xOff + xColOff + rEff * p.xStride;` : transpose ? `let xRow = (row % p.pad0) * p.pad0 + (row / p.pad0);
  let xb = p.xOff + xRow * p.xStride;` : `let xb = p.xOff + row * p.xStride;`}
  var mean = 0.0;
  ${rms ? '' : `var s = 0.0;
  for (var c = li; c < p.width; c += 64u) { s += X(xb + c); }
  mean = reduce(li, s) / f32(p.width);`}
  var q = 0.0;
  for (var c = li; c < p.width; c += 64u) { let d = X(xb + c) - mean; q += d * d; }
  let inv = inverseSqrt(reduce(li, q) / f32(p.width) + p.eps);
  ${hasAdaln && postNorm ? `let gBase = p.gbOff + row * p.gbStride;
  var mean2 = 0.0;
  ${rms ? '' : `var s2 = 0.0;
  for (var c = li; c < p.width; c += 64u) {
    let a = (X(xb + c) - mean) * inv * sigm(gb[gBase + c]) + gb[gBase + p.width + c];
    s2 += a;
  }
  mean2 = reduce(li, s2) / f32(p.width);`}
  var q2 = 0.0;
  for (var c = li; c < p.width; c += 64u) {
    let a = (X(xb + c) - mean) * inv * sigm(gb[gBase + c]) + gb[gBase + p.width + c];
    let d2 = a - mean2;
    q2 += d2 * d2;
  }
  let inv2 = inverseSqrt(reduce(li, q2) / f32(p.width) + p.eps);
  if (!live) { return; }
  let yb = p.yOff + row * p.yStride;
  for (var c = li; c < p.width; c += 64u) {
    let xv = X(xb + c);
    let a = (xv - mean) * inv * sigm(gb[gBase + c]) + gb[gBase + p.width + c];
    var v = (a - mean2) * inv2;
    if (p.hasW != 0u) { v *= w[c]; }
    if (p.hasB != 0u) { v += bv[c]; }
    y[yb + c] = v;
    ${copyX ? 'xCopy[yb + c] = xv;' : ''}
  }` : preNorm ? `var q2 = 0.0;
  for (var c = li; c < p.width; c += 64u) {
    let a = (X(xb + c) - mean) * inv * w[c];
    q2 += a * a;
  }
  let inv2 = inverseSqrt(reduce(li, q2) / f32(p.width) + p.eps);
  if (!live) { return; }
  let yb = p.yOff + row * p.yStride;
  ${hasAdaln ? `let gBase = p.gbOff + row * p.gbStride;` : ''}
  for (var c = li; c < p.width; c += 64u) {
    let a = (X(xb + c) - mean) * inv * w[c];
    ${hasAdaln
      ? 'y[yb + c] = a * inv2 * sigm(gb[gBase + c]) + gb[gBase + p.width + c];'
      : 'var v = a * inv2; if (p.hasB != 0u) { v *= bv[c]; } y[yb + c] = v;'}
  }` : dual ? `if (!live) { return; }
  let yRow = select(rEff, gIdx * 3u * halfRows + rInG, p.yStride <= p.width);
  let yb = p.yOff + select(0u, p.width, isSecond && (p.yStride > p.width)) + yRow * p.yStride;
  ${hasAdaln ? `let gBase = p.gbOff + rEff * p.gbStride;` : ''}
  for (var c = li; c < p.width; c += 64u) {
    let xv = X(xb + c);
    var v = (xv - mean) * inv;
    if (p.hasW != 0u) { v *= w[wBase + c]; }
    if (p.hasB != 0u) { v += bv[wBase + c]; }
    ${hasAdaln ? `v = v * sigm(gb[gBase + c]) + gb[gBase + p.width + c];` : ''}
    y[yb + c] = v;
    if (isSecond && (p.yStride <= p.width)) {
      y[yb + halfRows * p.width + c] = xv;
    }
  }` : `if (!live) { return; }
  let yb = p.yOff + row * p.yStride;
  ${hasAdaln ? `let gBase = p.gbOff + row * p.gbStride;` : ''}
  for (var c = li; c < p.width; c += 64u) {
    var v = (X(xb + c) - mean) * inv;
    if (p.hasW != 0u) { v *= w[c]; }
    if (p.hasB != 0u) { v += bv[c]; }
    ${hasAdaln ? `v = v * sigm(gb[gBase + c]) + gb[gBase + p.width + c];` : ''}
    y[yb + c] = v;
  }`}
}`;
}

function distBinLimitsWgsl(dist) {
  const nLimits = Math.max(0, dist.dim - 1);
  const pairDistFn = `fn _add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.y + b.y;
  let c = select(0u, 1u, lo < a.y);
  return vec2<u32>(a.x + b.x + c, lo);
}
fn _sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.y - b.y;
  let bw = select(0u, 1u, a.y < b.y);
  return vec2<u32>(a.x - b.x - bw, lo);
}
fn _mul32to64(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu; let a1 = a >> 16u;
  let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = p01 + p10;
  let mc = select(0u, 0x10000u, mid < p01);
  let lo = p00 + (mid << 16u);
  let lc = select(0u, 1u, lo < p00);
  return vec2<u32>(p11 + (mid >> 16u) + mc + lc, lo);
}
fn _shl64(v: vec2<u32>, s: u32) -> vec2<u32> {
  if (s == 0u) { return v; }
  if (s < 32u) { return vec2<u32>((v.x << s) | (v.y >> (32u - s)), v.y << s); }
  if (s < 64u) { return vec2<u32>(v.y << (s - 32u), 0u); }
  return vec2<u32>(0u);
}
fn _shr64Sticky(v: vec2<u32>, s: u32) -> vec3<u32> {
  if (s == 0u) { return vec3<u32>(v.x, v.y, 0u); }
  if (s < 32u) {
    let st = select(0u, 1u, (v.y & ((1u << s) - 1u)) != 0u);
    return vec3<u32>(v.x >> s, (v.x << (32u - s)) | (v.y >> s), st);
  }
  if (s < 64u) {
    let s2 = s - 32u;
    let st = select(0u, 1u, v.y != 0u || (s2 > 0u && (v.x & ((1u << s2) - 1u)) != 0u));
    return vec3<u32>(0u, v.x >> s2, st);
  }
  return vec3<u32>(0u, 0u, select(0u, 1u, v.x != 0u || v.y != 0u));
}
fn _f32ToF64(u: u32) -> vec2<u32> {
  let sign = u & 0x80000000u;
  let e = (u >> 23u) & 0xffu;
  let m = u & 0x7fffffu;
  if (e == 0u) {
    if (m == 0u) { return vec2<u32>(sign, 0u); }
    let sh = countLeadingZeros(m) - 8u;
    let mn = (m << sh) & 0x7fffffu;
    let e64 = 897u - sh;
    return vec2<u32>(sign | (e64 << 20u) | (mn >> 3u), mn << 29u);
  }
  if (e == 255u) { return vec2<u32>(sign | 0x7ff00000u | (m >> 3u), m << 29u); }
  let e64 = e + 896u;
  return vec2<u32>(sign | (e64 << 20u) | (m >> 3u), m << 29u);
}
fn _f64Pack(sign: u32, expIn: i32, mIn: vec2<u32>, rbit: u32, sticky: u32) -> vec2<u32> {
  var m = mIn;
  var exp = expIn;
  if (rbit != 0u && (sticky != 0u || (m.y & 1u) != 0u)) {
    m = _add64(m, vec2<u32>(0u, 1u));
    if (m.x == 0x00200000u) { m = vec2<u32>(0x00100000u, 0u); exp += 1; }
  }
  if (exp >= 2047) { return vec2<u32>(sign | 0x7ff00000u, 0u); }
  if (exp <= 0) { return vec2<u32>(sign, 0u); }
  return vec2<u32>(sign | (u32(exp) << 20u) | (m.x & 0xfffffu), m.y);
}
fn _f64Add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let sa = a.x & 0x80000000u; let sb = b.x & 0x80000000u;
  let ea = (a.x >> 20u) & 0x7ffu; let eb = (b.x >> 20u) & 0x7ffu;
  let maHi = a.x & 0xfffffu; let maLo = a.y;
  let mbHi = b.x & 0xfffffu; let mbLo = b.y;
  if (ea == 2047u || eb == 2047u) {
    if (ea == 2047u && (maHi != 0u || maLo != 0u)) { return vec2<u32>(0x7ff80000u, 0u); }
    if (eb == 2047u && (mbHi != 0u || mbLo != 0u)) { return vec2<u32>(0x7ff80000u, 0u); }
    if (ea == 2047u && eb == 2047u && sa != sb) { return vec2<u32>(0x7ff80000u, 0u); }
    if (ea == 2047u) { return a; }
    return b;
  }
  if (ea == 0u && maHi == 0u && maLo == 0u) {
    if (eb == 0u && mbHi == 0u && mbLo == 0u) { return vec2<u32>(sa & sb, 0u); }
    return b;
  }
  if (eb == 0u && mbHi == 0u && mbLo == 0u) { return a; }
  let aGt = ea > eb || (ea == eb && (maHi > mbHi || (maHi == mbHi && maLo >= mbLo)));
  let sA = select(sb, sa, aGt); let sB = select(sa, sb, aGt);
  let eA = select(eb, ea, aGt); let eB = select(ea, eb, aGt);
  let mA = vec2<u32>(select(mbHi, maHi, aGt) | 0x00100000u, select(mbLo, maLo, aGt));
  let mB = vec2<u32>(select(maHi, mbHi, aGt) | 0x00100000u, select(maLo, mbLo, aGt));
  let diff = eA - eB;
  if (sA == sB) {
    let aS = _shl64(mA, 2u);
    let bS = _shr64Sticky(_shl64(mB, 2u), diff);
    var r = _add64(aS, bS.xy);
    var st = bS.z;
    var exp = i32(eA);
    if ((r.x & 0x00800000u) != 0u) {
      st |= r.y & 1u;
      r = _shr64Sticky(r, 1u).xy;
      exp += 1;
    }
    let rbit = (r.y >> 1u) & 1u;
    let sticky = (r.y & 1u) | st;
    return _f64Pack(sA, exp, _shr64Sticky(r, 2u).xy, rbit, sticky);
  }
  if (diff == 0u && mA.x == mB.x && mA.y == mB.y) { return vec2<u32>(0u); }
  let aS = _shl64(mA, 3u);
  let bS = _shr64Sticky(_shl64(mB, 3u), diff);
  let bAdj = vec2<u32>(bS.x, bS.y | bS.z);
  var r = _sub64(aS, bAdj);
  let lz = select(32u + countLeadingZeros(r.y), countLeadingZeros(r.x), r.x != 0u);
  var exp = i32(eA);
  if (lz > 8u) {
    let sh = lz - 8u;
    r = _shl64(r, sh);
    exp -= i32(sh);
  }
  let rbit = (r.y >> 2u) & 1u;
  let sticky = select(0u, 1u, (r.y & 3u) != 0u);
  return _f64Pack(sA, exp, _shr64Sticky(r, 3u).xy, rbit, sticky);
}
fn _f64Sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return _f64Add(a, vec2<u32>(b.x ^ 0x80000000u, b.y));
}
fn _f64Sq(a: vec2<u32>) -> vec2<u32> {
  let e = (a.x >> 20u) & 0x7ffu;
  let mHi = a.x & 0xfffffu; let mLo = a.y;
  if (e == 2047u) {
    if (mHi != 0u || mLo != 0u) { return vec2<u32>(0x7ff80000u, 0u); }
    return vec2<u32>(0x7ff00000u, 0u);
  }
  if (e == 0u && mHi == 0u && mLo == 0u) { return vec2<u32>(0u); }
  let ah = mHi | 0x00100000u; let al = mLo;
  let ll = _mul32to64(al, al);
  let hl = _mul32to64(ah, al);
  let hh = _mul32to64(ah, ah);
  let dhl = vec2<u32>((hl.x << 1u) | (hl.y >> 31u), hl.y << 1u);
  let t1 = _add64(vec2<u32>(0u, ll.x), dhl);
  let top = _add64(hh, vec2<u32>(0u, t1.x));
  let w3 = top.x; let w2 = top.y; let w1 = t1.y;
  var exp = 2 * i32(e) - 1023;
  var m: vec2<u32>;
  var rbit: u32;
  var sticky: u32;
  if ((w3 & 0x200u) != 0u) {
    exp += 1;
    m = vec2<u32>((w3 << 11u) | (w2 >> 21u), (w2 << 11u) | (w1 >> 21u));
    rbit = (w1 >> 20u) & 1u;
    sticky = select(0u, 1u, (w1 & 0xfffffu) != 0u || ll.y != 0u);
  } else {
    m = vec2<u32>((w3 << 12u) | (w2 >> 20u), (w2 << 12u) | (w1 >> 20u));
    rbit = (w1 >> 19u) & 1u;
    sticky = select(0u, 1u, (w1 & 0x7ffffu) != 0u || ll.y != 0u);
  }
  return _f64Pack(0u, exp, m, rbit, sticky);
}
fn _f64ToF32Bits(a: vec2<u32>) -> u32 {
  let sign = a.x & 0x80000000u;
  let e = (a.x >> 20u) & 0x7ffu;
  let mHi = a.x & 0xfffffu; let mLo = a.y;
  if (e == 2047u) {
    if (mHi != 0u || mLo != 0u) { return 0x7fc00000u; }
    return sign | 0x7f800000u;
  }
  if (e == 0u && mHi == 0u && mLo == 0u) { return sign; }
  let exp32 = i32(e) - 896;
  if (exp32 >= 255) { return sign | 0x7f800000u; }
  let m = vec2<u32>(mHi | 0x00100000u, mLo);
  if (exp32 > 0) {
    var mant = (m.x << 3u) | (m.y >> 29u);
    let rbit = (m.y >> 28u) & 1u;
    let sticky = select(0u, 1u, (m.y & 0x0fffffffu) != 0u);
    var outExp = exp32;
    if (rbit != 0u && (sticky != 0u || (mant & 1u) != 0u)) {
      mant += 1u;
      if (mant == 0x1000000u) { mant = 0x800000u; outExp += 1; }
    }
    if (outExp >= 255) { return sign | 0x7f800000u; }
    return sign | (u32(outExp) << 23u) | (mant & 0x7fffffu);
  }
  let sh = u32(30 - exp32);
  if (sh > 53u) { return sign; }
  let shifted = _shr64Sticky(m, sh - 1u);
  var mant = shifted.y >> 1u;
  let rbit = shifted.y & 1u;
  if (rbit != 0u && (shifted.z != 0u || (mant & 1u) != 0u)) { mant += 1u; }
  if (mant == 0x800000u) { return sign | 0x00800000u; }
  return sign | mant;
}
fn _f32SqrtExact(u: u32) -> f32 {
  if (u == 0u || (u & 0x7f800000u) == 0x7f800000u) { return bitcast<f32>(u); }
  let e = (u >> 23u) & 0xffu;
  var m: u32;
  var E: i32;
  if (e == 0u) {
    let lz = countLeadingZeros(u);
    m = u << (lz - 8u);
    E = -118 - i32(lz);
  } else {
    m = (u & 0x7fffffu) | 0x800000u;
    E = i32(e) - 127;
  }
  if ((E & 1) != 0) { m = m << 1u; E -= 1; }
  let ah = m >> 7u;
  let al = m << 25u;
  var q = 0x1000000u;
  for (var bit = 0x800000u; bit != 0u; bit >>= 1u) {
    let cand = q | bit;
    let cc = _mul32to64(cand, cand);
    if (cc.x < ah || (cc.x == ah && cc.y <= al)) { q = cand; }
  }
  var mant = (q >> 1u) + (q & 1u);
  var outExp = (E >> 1) + 127;
  if (mant == 0x1000000u) { mant = 0x800000u; outExp += 1; }
  return bitcast<f32>((u32(outExp) << 23u) | (mant & 0x7fffffu));
}
fn pairDist3(ix: f32, iy: f32, iz: f32, jx: f32, jy: f32, jz: f32) -> f32 {
  let dx = _f64Sub(_f32ToF64(bitcast<u32>(ix)), _f32ToF64(bitcast<u32>(jx)));
  let dy = _f64Sub(_f32ToF64(bitcast<u32>(iy)), _f32ToF64(bitcast<u32>(jy)));
  let dz = _f64Sub(_f32ToF64(bitcast<u32>(iz)), _f32ToF64(bitcast<u32>(jz)));
  let sq = _f64Add(_f64Add(_f64Sq(dx), _f64Sq(dy)), _f64Sq(dz));
  return _f32SqrtExact(_f64ToF32Bits(sq));
}`;
  if (nLimits === 0) return pairDistFn;
  const limits = new Float32Array(nLimits);
  for (let k = 0; k < nLimits; k += 1) {
    limits[k] = nLimits > 1 ? dist.min + ((dist.max - dist.min) * k) / (nLimits - 1) : dist.min;
  }
  return `${pairDistFn}
var<private> _distLim: array<f32, ${nLimits}> = array<f32, ${nLimits}>(${Array.from(limits, (v) => `f32(${v})`).join(', ')});`;
}

function distBinWgsl(dist, distExpr, outVar) {
  const nLimits = Math.max(0, dist.dim - 1);
  if (nLimits === 0) return `let ${outVar} = 0u;`;
  const last = nLimits - 1;
  if (nLimits <= 32) {
    return `let ${outVar} = r32MaxU(select(0u, lane + 1u, lane < ${nLimits}u && _distLim[min(lane, ${last}u)] < ${distExpr}));`;
  }
  return `var ${outVar} = 0u;
  for (var _b0 = 0u; _b0 < ${nLimits}u; _b0 += 32u) {
    let _bi = _b0 + lane;
    let _lim = _distLim[min(_bi, ${last}u)];
    ${outVar} = max(${outVar}, r32MaxU(select(0u, _bi + 1u, _bi < ${nLimits}u && _lim < ${distExpr})));
  }`;
}

/**
 * Tensor Core (`chromium_experimental_subgroup_matrix`) `64 x 32` fused `pairToBias` (`[rows, P] x [nHeads, P]^T -> [H, nn] x (1|2)`).
 * Supports `P % 16 === 0` and `H <= 16`.
 */
function pairToBiasSubmatSource(dual = false, zF16 = true, bF16 = true, sm8 = false, P = 384, H = 12) {
  const bt = bF16 ? 'f16' : 'f32';
  const stType = sm8 ? 'f32' : 'f16';
  const stA = sm8 ? 'scratch' : 'staged_a';
  const stB = sm8 ? 'scratch' : 'staged_b';
  const aBaseOff = sm8 ? '512u + ' : '';
  const nHeads = dual ? 2 * H : H;
  const P8 = P / 8;
  const hPairs = Array.from({ length: Math.ceil(H / 2) }, (_, k) => k);
  return `enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
struct P { rows: u32, nn: u32, r0: u32, epsP: f32, n: u32, seqStride: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> z: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> wBias: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> bias: array<${bt}>;
${dual ? `@group(0) @binding(4) var<storage, read_write> bias2: array<${bt}>;` : ''}
${sm8 ? '' : `var<workgroup> staged_a: array<f16, 1536>;
var<workgroup> staged_b: array<f16, 512>;`}
var<workgroup> scratch: array<f32, 2176>;
var<workgroup> invRow: array<f32, 64>;
@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
  @builtin(subgroup_id) sg: u32
) {
  let flat = wid.x + wid.y * 65535u;
  let m0 = flat * 64u;
  let live = m0 < p.rows;

  let rA = li / 2u;
  let kA8 = li & 1u;
  let rowA = min(m0 + rA, p.rows - 1u);
  let zRowBase8 = (p.r0 + rowA) * ${P8}u + kA8;
  let aWrite = ${aBaseOff}rA * 24u + kA8 * 8u;

  let hB = li / 2u;
  let kB8 = li & 1u;
  let bValid = hB < ${nHeads}u;
  let wRowBase8 = min(hB, ${nHeads - 1}u) * ${P8}u + kB8;
  let bWrite = hB * 16u + kB8 * 8u;

  ${sm8 ? `var mAcc0_00 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc0_01 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc0_10 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc0_11 = subgroup_matrix_result<f32, 8, 8>();
  ${dual ? `var mAcc1_00 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc1_01 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc1_10 = subgroup_matrix_result<f32, 8, 8>();
  var mAcc1_11 = subgroup_matrix_result<f32, 8, 8>();` : ''}` : `var mAcc0 = subgroup_matrix_result<f32, 16, 16>();
  ${dual ? 'var mAcc1 = subgroup_matrix_result<f32, 16, 16>();' : ''}`}
  var sqSum = 0.0;

  var next_z = z[zRowBase8];
  var next_w = vec4<u32>(0u);
  if (bValid) { next_w = wBias[wRowBase8]; }
  {
    let av0 = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_z.x), bitcast<vec2<f16>>(next_z.y)));
    let av1 = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_z.z), bitcast<vec2<f16>>(next_z.w)));
    let af0 = vec4<f32>(av0);
    let af1 = vec4<f32>(av1);
    sqSum += dot(af0, af0) + dot(af1, af1);
    ${stA}[aWrite] = av0.x; ${stA}[aWrite + 1u] = av0.y; ${stA}[aWrite + 2u] = av0.z; ${stA}[aWrite + 3u] = av0.w;
    ${stA}[aWrite + 4u] = av1.x; ${stA}[aWrite + 5u] = av1.y; ${stA}[aWrite + 6u] = av1.z; ${stA}[aWrite + 7u] = av1.w;
    if (bValid) {
      let bv0 = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_w.x), bitcast<vec2<f16>>(next_w.y)));
      let bv1 = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_w.z), bitcast<vec2<f16>>(next_w.w)));
      ${stB}[bWrite] = bv0.x; ${stB}[bWrite + 1u] = bv0.y; ${stB}[bWrite + 2u] = bv0.z; ${stB}[bWrite + 3u] = bv0.w;
      ${stB}[bWrite + 4u] = bv1.x; ${stB}[bWrite + 5u] = bv1.y; ${stB}[bWrite + 6u] = bv1.z; ${stB}[bWrite + 7u] = bv1.w;
    }
  }
  workgroupBarrier();

  for (var k8 = 0u; k8 < ${P8}u; k8 += 2u) {
    let kNext8 = k8 + 2u;
    let hasNext = kNext8 < ${P8}u;
    if (hasNext) {
      next_z = z[zRowBase8 + kNext8];
      if (bValid) { next_w = wBias[wRowBase8 + kNext8]; }
    }
    ${sm8 ? [0, 8].map((ks) => `{
      let left0 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&scratch, ${512 + ks}u + sg * 384u, false, 24u);
      let left1 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&scratch, ${704 + ks}u + sg * 384u, false, 24u);
      let right00 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&scratch, ${ks}u, true, 16u);
      let right01 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&scratch, ${128 + ks}u, true, 16u);
      mAcc0_00 = subgroupMatrixMultiplyAccumulate(left0, right00, mAcc0_00);
      mAcc0_01 = subgroupMatrixMultiplyAccumulate(left0, right01, mAcc0_01);
      mAcc0_10 = subgroupMatrixMultiplyAccumulate(left1, right00, mAcc0_10);
      mAcc0_11 = subgroupMatrixMultiplyAccumulate(left1, right01, mAcc0_11);
      ${dual ? `let right10 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&scratch, ${H * 16 + ks}u, true, 16u);
      let right11 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&scratch, ${H * 16 + 128 + ks}u, true, 16u);
      mAcc1_00 = subgroupMatrixMultiplyAccumulate(left0, right10, mAcc1_00);
      mAcc1_01 = subgroupMatrixMultiplyAccumulate(left0, right11, mAcc1_01);
      mAcc1_10 = subgroupMatrixMultiplyAccumulate(left1, right10, mAcc1_10);
      mAcc1_11 = subgroupMatrixMultiplyAccumulate(left1, right11, mAcc1_11);` : ''}
    }`).join('\n    ') : `let left = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&staged_a, sg * 384u, false, 24u);
    let right0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&staged_b, 0u, true, 16u);
    mAcc0 = subgroupMatrixMultiplyAccumulate(left, right0, mAcc0);
    ${dual ? `let right1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&staged_b, ${H * 16}u, true, 16u);
    mAcc1 = subgroupMatrixMultiplyAccumulate(left, right1, mAcc1);` : ''}`}
    workgroupBarrier();
    if (hasNext) {
      let av0 = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_z.x), bitcast<vec2<f16>>(next_z.y)));
      let av1 = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_z.z), bitcast<vec2<f16>>(next_z.w)));
      let af0 = vec4<f32>(av0);
      let af1 = vec4<f32>(av1);
      sqSum += dot(af0, af0) + dot(af1, af1);
      ${stA}[aWrite] = av0.x; ${stA}[aWrite + 1u] = av0.y; ${stA}[aWrite + 2u] = av0.z; ${stA}[aWrite + 3u] = av0.w;
      ${stA}[aWrite + 4u] = av1.x; ${stA}[aWrite + 5u] = av1.y; ${stA}[aWrite + 6u] = av1.z; ${stA}[aWrite + 7u] = av1.w;
      if (bValid) {
        let bv0 = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_w.x), bitcast<vec2<f16>>(next_w.y)));
        let bv1 = vec4<${stType}>(vec4<f16>(bitcast<vec2<f16>>(next_w.z), bitcast<vec2<f16>>(next_w.w)));
        ${stB}[bWrite] = bv0.x; ${stB}[bWrite + 1u] = bv0.y; ${stB}[bWrite + 2u] = bv0.z; ${stB}[bWrite + 3u] = bv0.w;
        ${stB}[bWrite + 4u] = bv1.x; ${stB}[bWrite + 5u] = bv1.y; ${stB}[bWrite + 6u] = bv1.z; ${stB}[bWrite + 7u] = bv1.w;
      }
    }
    workgroupBarrier();
  }

  sqSum += subgroupShuffleXor(sqSum, 1u);
  if (kA8 == 0u) {
    invRow[rA] = inverseSqrt(sqSum + p.epsP);
  }
  ${sm8 ? `subgroupMatrixStore(&scratch, sg * 16u, mAcc0_00, true, 68u);
  subgroupMatrixStore(&scratch, sg * 16u + 544u, mAcc0_01, true, 68u);
  subgroupMatrixStore(&scratch, sg * 16u + 8u, mAcc0_10, true, 68u);
  subgroupMatrixStore(&scratch, sg * 16u + 552u, mAcc0_11, true, 68u);
  ${dual ? `subgroupMatrixStore(&scratch, 1088u + sg * 16u, mAcc1_00, true, 68u);
  subgroupMatrixStore(&scratch, 1632u + sg * 16u, mAcc1_01, true, 68u);
  subgroupMatrixStore(&scratch, 1096u + sg * 16u, mAcc1_10, true, 68u);
  subgroupMatrixStore(&scratch, 1640u + sg * 16u, mAcc1_11, true, 68u);` : ''}` : `subgroupMatrixStore(&scratch, sg * 16u, mAcc0, true, 68u);
  ${dual ? 'subgroupMatrixStore(&scratch, 1088u + sg * 16u, mAcc1, true, 68u);' : ''}`}
  workgroupBarrier();
  if (!live) { return; }

  let g = li / 64u;
  let rOut = li % 64u;
  if (m0 + rOut < p.rows) {
    let inv = invRow[rOut];
    let rIdx = p.r0 + m0 + rOut;
    ${hPairs.map((k) => (2 * k + 1 < H
      ? `bias[(g + ${k * 2}u) * p.nn + rIdx] = ${bt}(scratch[(g + ${k * 2}u) * 68u + rOut] * inv);`
      : `if (g + ${k * 2}u < ${H}u) { bias[(g + ${k * 2}u) * p.nn + rIdx] = ${bt}(scratch[(g + ${k * 2}u) * 68u + rOut] * inv); }`)).join('\n    ')}
    ${dual ? hPairs.map((k) => (2 * k + 1 < H
      ? `bias2[(g + ${k * 2}u) * p.nn + rIdx] = ${bt}(scratch[(16u + g + ${k * 2}u) * 68u + rOut] * inv);`
      : `if (g + ${k * 2}u < ${H}u) { bias2[(g + ${k * 2}u) * p.nn + rIdx] = ${bt}(scratch[(16u + g + ${k * 2}u) * 68u + rOut] * inv); }`)).join('\n    ') : ''}
  }
}`;
}

/**
 * Fused pair RMSNorm(P) + linear projection to `H` attention bias heads (`bias: [H, nn]`),
 * optionally computing the next layer's `H` heads (`dual = true`), or fusing `zInitAda` or `outZc`.
 */
function pairToBiasSource(half, dual = false, zInitAda = false, outZc = false, zcF16 = false, zF16 = false, bF16 = false, P = 384, H = 12, dist = { min: 0.1, max: 3.0, dim: 30 }) {
  const K = P / 128;
  const kIdx = Array.from({ length: K }, (_, k) => k);
  const P4 = P / 4;
  const nHeads = dual ? 2 * H : H;
  const zt = zF16 ? 'vec2<u32>' : 'vec4<f32>';
  const bt = bF16 ? 'f16' : 'f32';
  return `${zcF16 || zF16 || bF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, nn: u32, r0: u32, epsP: f32, n: u32, seqStride: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, ${zInitAda ? 'read_write' : 'read'}> z: array<${zt}>;
@group(0) @binding(2) var<storage, read> wBias: array<${half ? 'vec2<u32>' : 'vec4<f32>'}>;
@group(0) @binding(3) var<storage, read_write> bias: array<${bt}>;
${dual ? `@group(0) @binding(4) var<storage, read_write> bias2: array<${bt}>;` : ''}
${zInitAda ? `@group(0) @binding(4) var<storage, read> wLnBins: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> gb: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> zStatic: array<${zt}>;
@group(0) @binding(7) var<storage, read> seqF: array<f32>;
${distBinLimitsWgsl(dist)}
fn sigm4(v: vec4<f32>) -> vec4<f32> { return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-v)); }` : ''}
${outZc ? `@group(0) @binding(4) var<storage, read> wZc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> zc: array<${zcF16 ? 'vec2<u32>' : 'vec4<f32>'}>;` : ''}
${zcF16 || zF16 ? `fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
var<workgroup> outTile: array<f32, ${nHeads * 32}>;
${half || zF16 ? `fn unpack4(u: vec2<u32>) -> vec4<f32> {
  let lo = unpack2x16float(u.x);
  let hi = unpack2x16float(u.y);
  return vec4<f32>(lo.x, lo.y, hi.x, hi.y);
}` : ''}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let flat = wid.x + wid.y * 65535u;
  let sg = li / 32u;
  let lane = li % 32u;
  let rBase = flat * 32u + sg * 4u;
  let live = rBase < p.rows;
  ${zInitAda ? `${[0, 1, 2, 3].map((k) => `let row_${k} = min(rBase + ${k}u, p.rows - 1u);
  let rIdx_${k} = p.r0 + row_${k};
  let ri_${k} = (rIdx_${k} / p.n) * p.seqStride;
  let rj_${k} = (rIdx_${k} % p.n) * p.seqStride;
  let dist_${k} = pairDist3(seqF[ri_${k}], seqF[ri_${k} + 1u], seqF[ri_${k} + 2u], seqF[rj_${k}], seqF[rj_${k} + 1u], seqF[rj_${k} + 2u]);
  ${distBinWgsl(dist, `dist_${k}`, `bin_${k}`)}
  let binOff_${k} = (1u + bin_${k}) * ${P4}u + lane;
  let zb_${k} = rIdx_${k} * ${P4}u + lane;
  ${kIdx.map((m) => `var z${m}_${k} = ${zF16 ? `unpack4(zStatic[zb_${k} + ${m * 32}u])` : `zStatic[zb_${k} + ${m * 32}u]`} + wLnBins[binOff_${k} + ${m * 32}u];`).join('\n  ')}`).join('\n  ')}
  {
    let eps = p.epsP * (1.0 / ${P}.0);
    ${[0, 1, 2, 3].map((k) => `let sq1_${k} = ${kIdx.map((m) => `dot(z${m}_${k}, z${m}_${k})`).join(' + ')};`).join('\n    ')}
    let inv1 = inverseSqrt(r32Add4(vec4<f32>(sq1_0, sq1_1, sq1_2, sq1_3)) * (1.0 / ${P}.0) + vec4<f32>(eps));
    ${kIdx.map((m) => `let ln${m} = wLnBins[lane + ${m * 32}u];`).join('\n    ')}
    ${[0, 1, 2, 3].map((k) => `${kIdx.map((m) => `z${m}_${k} = z${m}_${k} * inv1[${k}] * ln${m};`).join('\n    ')}
    let sq2_${k} = ${kIdx.map((m) => `dot(z${m}_${k}, z${m}_${k})`).join(' + ')};`).join('\n    ')}
    let inv2 = inverseSqrt(r32Add4(vec4<f32>(sq2_0, sq2_1, sq2_2, sq2_3)) * (1.0 / ${P}.0) + vec4<f32>(eps));
    ${kIdx.map((m) => `let g${m} = sigm4(gb[lane + ${m * 32}u]);`).join('\n    ')}
    ${kIdx.map((m) => `let bt${m} = gb[${P4 + m * 32}u + lane];`).join('\n    ')}
    ${[0, 1, 2, 3].map((k) => `${kIdx.map((m) => `z${m}_${k} = z${m}_${k} * inv2[${k}] * g${m} + bt${m};`).join('\n    ')}
    if (rBase + ${k}u < p.rows) {
      ${kIdx.map((m) => `z[zb_${k} + ${m * 32}u] = ${zF16 ? `pack4f16(z${m}_${k})` : `z${m}_${k}`};`).join('\n      ')}
    }`).join('\n    ')}
  }` : [0, 1, 2, 3].map((k) => `let row_${k} = min(rBase + ${k}u, p.rows - 1u);
  let zb_${k} = (p.r0 + row_${k}) * ${P4}u + lane;
  ${kIdx.map((m) => `var z${m}_${k} = ${zF16 ? `unpack4(z[zb_${k} + ${m * 32}u])` : `z[zb_${k} + ${m * 32}u]`};`).join('\n  ')}`).join('\n  ')}
  ${[0, 1, 2, 3].map((k) => `let sq_${k} = ${kIdx.map((m) => `dot(z${m}_${k}, z${m}_${k})`).join(' + ')};`).join('\n  ')}
  let inv4 = inverseSqrt(r32Add4(vec4<f32>(sq_0, sq_1, sq_2, sq_3)) + vec4<f32>(p.epsP));
  ${[0, 1, 2, 3].map((k) => kIdx.map((m) => `z${m}_${k} *= inv4[${k}];`).join('\n  ')).join('\n  ')}
  ${outZc ? `{
    ${kIdx.map((m) => `let cn${m} = wZc[lane + ${m * 32}u];`).join('\n    ')}
    ${[0, 1, 2, 3].map((k) => `if (rBase + ${k}u < p.rows) {
      let zcb_${k} = row_${k} * ${P4}u + lane;
      ${kIdx.map((m) => `zc[zcb_${k} + ${m * 32}u] = ${zcF16 ? `pack4f16(z${m}_${k} * cn${m})` : `z${m}_${k} * cn${m}`};`).join('\n      ')}
    }`).join('\n    ')}
  }` : ''}
  for (var h = 0u; h < ${nHeads}u; h += 1u) {
    let wb = h * ${P4}u + lane;
    ${kIdx.map((m) => `let b${m} = ${half ? `unpack4(wBias[wb + ${m * 32}u])` : `wBias[wb + ${m * 32}u]`};`).join('\n    ')}
    let d4 = vec4<f32>(
      ${[0, 1, 2, 3].map((k) => kIdx.map((m) => `dot(z${m}_${k}, b${m})`).join(' + ')).join(',\n      ')},
    );
    let sum4 = r32Add4(d4);
    if (lane == 0u) {
      let tb = h * 32u + sg * 4u;
      outTile[tb] = sum4.x;
      outTile[tb + 1u] = sum4.y;
      outTile[tb + 2u] = sum4.z;
      outTile[tb + 3u] = sum4.w;
    }
  }
  workgroupBarrier();
  let rOut = flat * 32u + lane;
  if (rOut < p.rows) {
    let rIdx = p.r0 + rOut;
    for (var h = sg; h < ${nHeads}u; h += 8u) {
      let val = ${bt}(outTile[h * 32u + lane]);
      ${dual ? `if (h < ${H}u) { bias[h * p.nn + rIdx] = val; } else { bias2[(h - ${H}u) * p.nn + rIdx] = val; }` : 'bias[h * p.nn + rIdx] = val;'}
    }
  }
  if (!live) { return; }
}`;
}

/**
 * Add CA distance-bin weights from `wLnBins` onto `zStatic` (width = P) without fusing RMSNorm,
 * so LayerNorm and bias-bearing pair_repr_builder paths can run exact `norm` steps afterwards.
 */
function zInitBinAddSource(zF16 = false, P = 384, dist = { min: 0.1, max: 3.0, dim: 30 }) {
  if (P % 128 !== 0) {
    const zt = zF16 ? 'f16' : 'f32';
    return `${zF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, r0: u32, n: u32, seqStride: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> zStatic: array<${zt}>;
@group(0) @binding(2) var<storage, read> wLnBins: array<f32>;
@group(0) @binding(3) var<storage, read> seqF: array<f32>;
@group(0) @binding(4) var<storage, read_write> zOut: array<${zt}>;
${distBinLimitsWgsl(dist)}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let flat = wid.x + wid.y * 65535u;
  let sg = li / 32u;
  let lane = li % 32u;
  let row = flat * 4u + sg;
  let live = row < p.rows;
  let rIdx = p.r0 + min(row, p.rows - 1u);
  let ri = (rIdx / p.n) * p.seqStride;
  let rj = (rIdx % p.n) * p.seqStride;
  let dist = pairDist3(seqF[ri], seqF[ri + 1u], seqF[ri + 2u], seqF[rj], seqF[rj + 1u], seqF[rj + 2u]);
  ${distBinWgsl(dist, 'dist', 'bin')}
  if (!live) { return; }
  let binOff = (1u + bin) * ${P}u;
  let zb = rIdx * ${P}u;
  for (var d = lane; d < ${P}u; d += 32u) {
    zOut[zb + d] = ${zt}(f32(zStatic[zb + d]) + wLnBins[binOff + d]);
  }
}`;
  }
  const P4 = P / 4;
  const offsets = Array.from({ length: P / 128 }, (_, k) => k * 32);
  const zt = zF16 ? 'vec2<u32>' : 'vec4<f32>';
  return `${zF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, r0: u32, n: u32, seqStride: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> zStatic: array<${zt}>;
@group(0) @binding(2) var<storage, read> wLnBins: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> seqF: array<f32>;
@group(0) @binding(4) var<storage, read_write> zOut: array<${zt}>;
${distBinLimitsWgsl(dist)}
${zF16 ? `fn unpack4(u: vec2<u32>) -> vec4<f32> {
  let lo = unpack2x16float(u.x);
  let hi = unpack2x16float(u.y);
  return vec4<f32>(lo.x, lo.y, hi.x, hi.y);
}
fn pack4f16(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(vec2<f16>(v.xy)), bitcast<u32>(vec2<f16>(v.zw)));
}` : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let flat = wid.x + wid.y * 65535u;
  let sg = li / 32u;
  let lane = li % 32u;
  let row = flat * 4u + sg;
  let live = row < p.rows;
  let rIdx = p.r0 + min(row, p.rows - 1u);
  let ri = (rIdx / p.n) * p.seqStride;
  let rj = (rIdx % p.n) * p.seqStride;
  let dist = pairDist3(seqF[ri], seqF[ri + 1u], seqF[ri + 2u], seqF[rj], seqF[rj + 1u], seqF[rj + 2u]);
  ${distBinWgsl(dist, 'dist', 'bin')}
  if (!live) { return; }
  let binOff = (1u + bin) * ${P4}u + lane;
  let zb = rIdx * ${P4}u + lane;
  ${offsets.map((o) => `{
    let v = ${zF16 ? `unpack4(zStatic[zb + ${o}u])` : `zStatic[zb + ${o}u]`} + wLnBins[binOff + ${o}u];
    zOut[zb + ${o}u] = ${zF16 ? 'pack4f16(v)' : 'v'};
  }`).join('\n  ')}
}`;
}

/**
 * Fused Trunk readout heads (`ca_linear` `[n, 3]` + `local_latents_linear` `[n, latentDim]`), for `D % 128 === 0`.
 */
function headFastSource(half, latentDim = 32, D = 768) {
  if (!Number.isInteger(latentDim) || latentDim < 1) {
    throw new Error(`headFastSource: invalid latentDim ${latentDim}`);
  }
  const K = D / 128;
  const mIdx = Array.from({ length: K }, (_, k) => k);
  const D4 = D / 4;
  const multiTile = latentDim > 32;
  return `enable subgroups;
struct P { n: u32, epsD: f32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wLin: array<${half ? 'vec2<u32>' : 'vec4<f32>'}>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> outTile: array<f32, 512>;
${half ? `fn unpack4(u: vec2<u32>) -> vec4<f32> {
  let lo = unpack2x16float(u.x);
  let hi = unpack2x16float(u.y);
  return vec4<f32>(lo.x, lo.y, hi.x, hi.y);
}` : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let flat = wid.x + wid.y * 65535u;
  let sg = li / 32u;
  let lane = li % 32u;
  let rBase = flat * 16u + sg * 4u;
  let live = rBase < p.n;
  ${[0, 1, 2, 3].map((k) => `let row_${k} = min(rBase + ${k}u, p.n - 1u);
  let sb_${k} = row_${k} * ${D4}u + lane;
  ${mIdx.map((m) => `var s${m}_${k} = s[sb_${k} + ${m * 32}u];`).join('\n  ')}
  let sq_${k} = ${mIdx.map((m) => `dot(s${m}_${k}, s${m}_${k})`).join(' + ')};`).join('\n  ')}
  let inv4 = inverseSqrt(r32Add4(vec4<f32>(sq_0, sq_1, sq_2, sq_3)) + vec4<f32>(p.epsD));
  ${[0, 1, 2, 3].map((k) => mIdx.map((m) => `s${m}_${k} *= inv4[${k}];`).join('\n  ')).join('\n  ')}
  for (var c = 0u; c < 3u; c += 1u) {
    let wb = c * ${D4}u + lane;
    ${mIdx.map((m) => `let b_${m} = ${half ? `unpack4(wLin[wb + ${m * 32}u])` : `wLin[wb + ${m * 32}u]`};`).join('\n    ')}
    let d4 = vec4<f32>(
      ${[0, 1, 2, 3].map((k) => mIdx.map((m) => `dot(s${m}_${k}, b_${m})`).join(' + ')).join(',\n      ')}
    );
    let sum4 = r32Add4(d4);
    if (lane == 0u) {
      if (rBase < p.n) { out[rBase * 3u + c] = sum4.x; }
      if (rBase + 1u < p.n) { out[(rBase + 1u) * 3u + c] = sum4.y; }
      if (rBase + 2u < p.n) { out[(rBase + 2u) * 3u + c] = sum4.z; }
      if (rBase + 3u < p.n) { out[(rBase + 3u) * 3u + c] = sum4.w; }
    }
  }
  let llBase = 3u * p.n;
  for (var c0 = 0u; c0 < ${latentDim}u; c0 += 32u) {
    let cEnd = min(c0 + 32u, ${latentDim}u);
    for (var c = c0; c < cEnd; c += 1u) {
      let wb = (3u + c) * ${D4}u + lane;
      ${mIdx.map((m) => `let b_${m} = ${half ? `unpack4(wLin[wb + ${m * 32}u])` : `wLin[wb + ${m * 32}u]`};`).join('\n      ')}
      let d4 = vec4<f32>(
        ${[0, 1, 2, 3].map((k) => mIdx.map((m) => `dot(s${m}_${k}, b_${m})`).join(' + ')).join(',\n        ')}
      );
      let sum4 = r32Add4(d4);
      if (lane == 0u) {
        let tb = sg * 128u + (c - c0);
        outTile[tb] = sum4.x;
        outTile[tb + 32u] = sum4.y;
        outTile[tb + 64u] = sum4.z;
        outTile[tb + 96u] = sum4.w;
      }
    }
    workgroupBarrier();
    let col = c0 + lane;
    if (live && col < ${latentDim}u) {
      ${[0, 1, 2, 3].map((k) => `if (rBase + ${k}u < p.n) {
        out[llBase + (rBase + ${k}u) * ${latentDim}u + col] = outTile[(sg * 4u + ${k}u) * 32u + lane];
      }`).join('\n      ')}
    }
    ${multiTile ? 'workgroupBarrier();' : ''}
  }
}`;
}

/**
 * In-place softmax over rows of `len` after scale and an additive bias of the same layout:
 * row r at l[r * len + j], bias at bias[r * len + j].
 * 4 subgroups (128 threads) process 4 rows/workgroup with zero `workgroupBarrier()`s; when `K > 0` (`len <= K * 32`),
 * each row is read from global memory ONCE and kept in registers across `subgroupMax`, `exp`, `subgroupAdd`, and writeback.
 */
function softmaxSource(K = 0, hasBias = false, hasScale = false, lF16 = false) {
  const kIdx = Array.from({ length: K }, (_, k) => k);
  const lt = lF16 ? 'f16' : 'f32';
  const valExpr = (idx) => `${hasScale ? `f32(l[${idx}]) * p.scale` : `f32(l[${idx}])`}${hasBias ? ` + f32(bias[${idx}])` : ''}`;
  return `${lF16 ? 'enable f16;\n' : ''}enable subgroups;
struct P { rows: u32, len: u32, hasBias: u32, scale: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> l: array<${lt}>;
${hasBias ? `@group(0) @binding(2) var<storage, read> bias: array<${lt}>;` : ''}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let r = (wid.x + wid.y * 65535u) * 4u + (li / 32u);
  let lane = li % 32u;
  let live = r < p.rows;
  let row = min(r, p.rows - 1u);
  let base = row * p.len;
  ${K > 0 ? `var mx = -3.0e38;
  ${kIdx.map((k) => `let j_${k} = lane + ${k * 32}u;
  var v_${k} = -3.0e38;
  if (j_${k} < p.len) {
    v_${k} = ${valExpr(`base + j_${k}`)};
    mx = max(mx, v_${k});
  }`).join('\n  ')}
  let top = r32MaxF(mx);
  var s = 0.0;
  ${kIdx.map((k) => `var e_${k} = 0.0;
  if (j_${k} < p.len) {
    e_${k} = exp(v_${k} - top);
    s += e_${k};
  }`).join('\n  ')}
  let invTotal = 1.0 / r32Add(s);
  if (!live) { return; }
  ${kIdx.map((k) => `if (j_${k} < p.len) { l[base + j_${k}] = ${lt}(e_${k} * invTotal); }`).join('\n  ')}` : `var mx = -3.0e38;
  for (var j = lane; j < p.len; j += 32u) { mx = max(mx, ${valExpr('base + j')}); }
  let top = r32MaxF(mx);
  var s = 0.0;
  for (var j = lane; j < p.len; j += 32u) { s += exp((${valExpr('base + j')}) - top); }
  let invTotal = 1.0 / r32Add(s);
  if (!live) { return; }
  for (var j = lane; j < p.len; j += 32u) { l[base + j] = ${lt}(exp((${valExpr('base + j')}) - top) * invTotal); }`}
}`;
}

/** Coalesced 16x16 tiled transpose for triangle multiplication (`proj [n*n, 2*T]` (pre-gated) or `[n*n, 4*T] -> aT, bT [T, n, n]`). */
function triGateSource(incoming, preGated = false, T = 256, gate = 'sigmoid') {
  const tilesC = Math.ceil(T / 16);
  const gFn = gate === 'silu' ? 'fn gact(v: f32) -> f32 { return v / (1.0 + exp(-v)); }' : 'fn gact(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }';
  return `
struct P { n: u32, tilesI: u32, totalGroups: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> proj: array<f32>;
@group(0) @binding(2) var<storage, read_write> aT: array<f32>;
@group(0) @binding(3) var<storage, read_write> bT: array<f32>;
var<workgroup> sa: array<f32, 272>;
var<workgroup> sb: array<f32, 272>;
${gFn}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let flat = wid.x + wid.y * 65535u;
  let live = flat < p.totalGroups;
  let tc = flat % ${tilesC}u;
  let rem = flat / ${tilesC}u;
  let ti = rem % p.tilesI;
  let j = rem / p.tilesI;
  let tx = li % 16u;
  let ty = li / 16u;
  let c0 = tc * 16u;
  let i0 = ti * 16u;
  let n = p.n;
  let nn = n * n;
  var av = 0.0;
  var bv = 0.0;
  if (live && i0 + ty < n && c0 + tx < ${T}u) {
    let i = i0 + ty;
    let rIn = ${incoming ? 'i * n + j' : 'j * n + i'};
    ${preGated ? `let pr = rIn * ${2 * T}u + c0 + tx;
    av = proj[pr];
    bv = proj[pr + ${T}u];` : `let pr = rIn * ${4 * T}u + c0 + tx;
    av = proj[pr] * gact(proj[pr + ${T}u]);
    bv = proj[pr + ${2 * T}u] * gact(proj[pr + ${3 * T}u]);`}
  }
  sa[ty * 17u + tx] = av;
  sb[ty * 17u + tx] = bv;
  workgroupBarrier();
  if (live && i0 + tx < n && c0 + ty < ${T}u) {
    let c = c0 + ty;
    let rOut = j * n + i0 + tx;
    let at = c * nn + rOut;
    aT[at] = sa[tx * 17u + ty];
    bT[at] = sb[tx * 17u + ty];
  }
}`;
}

function mapSource(bindings, body) {
  const decls = bindings
    .map((b, at) => (b === null ? '' : `@group(0) @binding(${at + 1}) var<storage, ${b.write ? 'read_write' : 'read'}> b${at}: array<${b.type ?? 'f32'}>;`))
    .join('\n');
  // An f16-typed binding needs the extension declared; `enable` must precede everything.
  const f16 = bindings.some((b) => b !== null && /f16/.test(b.type ?? ''));
  return `${f16 ? 'enable f16;\n' : ''}
struct P { count: u32, u: array<vec4<u32>, 4>, f: array<vec4<f32>, 4> };
@group(0) @binding(0) var<uniform> p: P;
${decls}
fn U(k: u32) -> u32 { return p.u[k / 4u][k % 4u]; }
fn F(k: u32) -> f32 { return p.f[k / 4u][k % 4u]; }
fn sigm(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = (wid.x + wid.y * 65535u) * 256u + li;
  if (i >= p.count) { return; }
${body}
}`;
}

function hashText(text) {
  let h = 5381;
  for (let i = 0; i < text.length; i += 1) h = ((h * 33) ^ text.charCodeAt(i)) >>> 0;
  return h.toString(36);
}

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

/** float32 -> float16 bits, round to nearest even. */
export function toHalf(value) {
  _f32[0] = value;
  const x = _u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (((x >>> 23) & 0xff) === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    let half = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    if (rem > mid || (rem === mid && half & 1)) half += 1;
    return sign | half;
  }
  let half = (exp << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && half & 1)) half += 1;
  return sign | half;
}

/** Pack float32 values into float16 pairs (u32 words), host side. */
export function packHalf(values) {
  if (typeof Float16Array !== 'undefined') {
    const padded = new Float16Array(Math.ceil(values.length / 2) * 2);
    padded.set(values);
    return new Uint32Array(padded.buffer);
  }
  const words = new Uint32Array(Math.ceil(values.length / 2));
  for (let i = 0; i < values.length; i += 2) {
    words[i >> 1] = toHalf(values[i]) | ((i + 1 < values.length ? toHalf(values[i + 1]) : 0) << 16);
  }
  return words;
}

/**
 * How the kernels' 32-lane reductions run on this device. Every kernel lays its threads out as rows of 32 lanes
 * (`lane = li % 32`) and reduces a row with `r32Add` / `r32Add4` / `r32MaxU` / `r32MaxF`, which `subgroupLib` defines:
 *   native  subgroups are exactly 32 lanes (Apple, NVIDIA): the subgroup op itself.
 *   xor     subgroups are 32 lanes or wider (Adreno, AMD wave64): a shuffle butterfly confined to each 32-lane row.
 *   pin32   the size varies but 32 is allowed (Intel): `@subgroup_size(32)` on every subgroup kernel.
 *   fixed   subgroups are a fixed 16 lanes (Mali): subgroup op, then the row's halves are added in workgroup memory.
 *   shared  anything else: the whole row is reduced in workgroup memory.
 * A plain subgroupAdd on a 16-lane Mali GPU sums half a row, which silently wrecked every norm and GEMV there.
 */
export function subgroupMode(device) {
  // Checkers can force a mode (`--subgroup-mode=xor|shared`) to exercise it on any GPU.
  if (device.subgroupModeOverride) return { mode: device.subgroupModeOverride, size: 32 };
  // No subgroups at all (Safari on an iPad): the rows are reduced in workgroup memory, and `none` takes the
  // `enable subgroups;` out of every kernel (`applySubgroupMode`).
  if (device.features && !device.features.has('subgroups')) return { mode: 'shared', size: 32, none: true };
  const info = device.adapterInfo ?? {};
  const lo = info.subgroupMinSize;
  const hi = info.subgroupMaxSize;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { mode: 'native', size: 32 };
  if (lo === 32 && hi === 32) return { mode: 'native', size: 32 };
  if (lo >= 32) return { mode: 'xor', size: lo };
  if (hi >= 32 && device.features?.has?.('subgroup-size-control')) return { mode: 'pin32', size: 32 };
  if (lo === hi && lo >= 16) return { mode: 'fixed', size: lo };
  return { mode: 'shared', size: lo };
}

const R32_TYPES = [['r32Add', 'f32', 'Add'], ['r32Add4', 'vec4<f32>', 'Add'], ['r32MaxU', 'u32', 'Max'], ['r32MaxF', 'f32', 'Max']];

/** WGSL definitions of the 32-lane reductions a kernel uses (see `subgroupMode`); `wgSize` threads per workgroup. */
function subgroupLib(sg, used, wgSize) {
  const defs = [];
  const pre = [];
  for (const [name, type, op] of R32_TYPES.filter(([name]) => used.has(name))) {
    const comb = (a, b) => (op === 'Add' ? `${a} + ${b}` : `max(${a}, ${b})`);
    if (sg.mode === 'native' || sg.mode === 'pin32') {
      defs.push(`fn ${name}(x: ${type}) -> ${type} { return subgroup${op}(x); }`);
    } else if (sg.mode === 'xor') {
      defs.push(`fn ${name}(x: ${type}) -> ${type} {
  var v = x;
  ${[16, 8, 4, 2, 1].map((m) => `v = ${comb('v', `subgroupShuffleXor(v, ${m}u)`)};`).join('\n  ')}
  return v;
}`);
    } else {
      // One workgroup slot per subgroup (fixed) or per thread (shared); barrier, write, barrier, read the row.
      const per = sg.mode === 'fixed' ? 32 / sg.size : 32;
      const buf = `${name}_buf`;
      pre.push(`var<workgroup> ${buf}: array<${type}, ${(wgSize / 32) * per}>;`);
      const first = sg.mode === 'fixed' ? `subgroup${op}(x)` : 'x';
      const slot = sg.mode === 'fixed' ? `r32_li / ${sg.size}u` : 'r32_li';
      const write = sg.mode === 'fixed' ? `if (r32_li % ${sg.size}u == 0u) { ${buf}[${slot}] = s; }` : `${buf}[${slot}] = s;`;
      defs.push(`fn ${name}(x: ${type}) -> ${type} {
  let s = ${first};
  workgroupBarrier();
  ${write}
  workgroupBarrier();
  let base = (r32_li / 32u) * ${per}u;
  var v = ${buf}[base];
  for (var k = 1u; k < ${per}u; k += 1u) { v = ${comb('v', `${buf}[base + k]`)}; }
  return v;
}`);
    }
  }
  if (pre.length) pre.unshift('var<private> r32_li: u32;');
  return [...pre, ...defs].join('\n');
}

/** Insert the reduction helpers (and, where needed, `@subgroup_size(32)` and the lane index) into a kernel. */
function applySubgroupMode(source, sg) {
  const uses = source.includes('enable subgroups;');
  if (!uses) return source;
  if (sg.none) source = source.replace('enable subgroups;', '');
  const used = new Set(R32_TYPES.map(([name]) => name).filter((name) => new RegExp(`\\b${name}\\(`).test(source)));
  let src = source;
  if (sg.mode === 'pin32') {
    src = src.replace('enable subgroups;', 'enable subgroups;\nenable subgroup_size_control;')
      .replace(/(@workgroup_size\([^)]*\))/, '$1 @subgroup_size(32)');
  }
  if (!used.size) return src;
  // 🔴 WHERE THE SUBGROUP OP IS THE REDUCTION, IT IS WRITTEN IN PLACE AND NOT THROUGH A HELPER. On an A100 (Chrome
  // 152, Dawn over Vulkan, adapter subgroups exactly 32) `fn r32MaxU(x: u32) -> u32 { return subgroupMax(x); }` in
  // `pair-to-bias-za` - the kernel that bins each pair's CA distance into z_init - gave wrong bins where the same
  // `subgroupMax` written in place is exact: z_init relRMS 0.189 against the PyTorch oracle, every trunk output after it
  // off (check-rfd4p.js), from 619c95a (which added the helpers for 16-lane GPUs) until this. The two compiled texts
  // differ in nothing else, and the same reduction through the same helper is exact in a small kernel, so it is a
  // compiler fault that needs this kernel around it, not a semantic difference. Inlining also makes `native` the
  // kernels that were validated before the helpers existed; the other modes need their helpers and keep them.
  if (sg.mode === 'native' || sg.mode === 'pin32') {
    return src.replace(/\br32(Add4?|MaxU|MaxF)\(/g, (_, op) => `subgroup${op.startsWith('Add') ? 'Add' : 'Max'}(`);
  }
  const wg = /@workgroup_size\(([^)]*)\)/.exec(src)[1].split(',').map((v) => Number.parseInt(v, 10) || 1)
    .reduce((a, b) => a * b, 1);
  const lib = subgroupLib(sg, used, wg);
  // After the enable directives, which must come first.
  const enables = [...src.matchAll(/^enable [^;]+;\s*$/gm)];
  const at = enables.length ? enables[enables.length - 1].index + enables[enables.length - 1][0].length : 0;
  src = `${src.slice(0, at)}\n${lib}\n${src.slice(at)}`;
  if (lib.includes('r32_li')) {
    // The parameter list has parentheses of its own (`@builtin(...)`): find its closing one by depth.
    const start = src.indexOf('fn main(') + 'fn main('.length;
    let end = start;
    for (let depth = 1; depth > 0; end += 1) depth += src[end] === '(' ? 1 : src[end] === ')' ? -1 : 0;
    const paramList = src.slice(start, end - 1);
    const body = src.indexOf('{', end);
    const named = /@builtin\(local_invocation_index\)\s+(\w+)/.exec(paramList);
    const params = named ? paramList
      : `${paramList.trim().replace(/,\s*$/, '')}${paramList.trim() ? ', ' : ''}@builtin(local_invocation_index) r32_li_in: u32`;
    src = `${src.slice(0, start)}${params})${src.slice(end, body + 1)}\n  r32_li = ${named ? named[1] : 'r32_li_in'};${src.slice(body + 1)}`;
  }
  return src;
}

export class Rfd4pEngine {
  /** @param {GPUDevice} device */
  constructor(device) {
    this.device = device;
    this.hasF16 = device.features?.has?.('shader-f16') === true;
    this.subgroups = subgroupMode(device);
    // On a Mali-G715 (Pixel 9) the desktop-tuned GEMM refinements (prefetch, shuffles, paired epilogue) cost 8% per
    // trunk pass (976 -> 900 ms at n=100), so ARM GPUs take the plain kernels. Also measured there and slower:
    // f16 multiply-add in the GEMM inner loop (943 ms), 32x64 tiles (1319 ms), and no workgroup-memory staging
    // (triProjG 445 -> 1304 ms).
    if (device.adapterInfo?.vendor === 'arm') this.gemmVariant = { baseline: true };
    // Without subgroups: the plain GEMM (no shuffles); the GEMVs keep their kernels, their sums in workgroup memory.
    this.noSubgroups = this.subgroups.none === true;
    if (this.noSubgroups) this.gemmVariant = { ...this.gemmVariant, baseline: true };
    if (device.gemmVariantOverride) this.gemmVariant = device.gemmVariantOverride;
    const smConfigs = [...(device.adapterInfo?.subgroupMatrixConfigs ?? device.subgroupMatrixConfigs ?? [])];
    this.subgroupMatrixConfigs = smConfigs.map((c) => ({
      componentType: c.componentType,
      resultComponentType: c.resultComponentType,
      M: c.M,
      N: c.N,
      K: c.K,
    }));
    const has16x16x16 = this.subgroupMatrixConfigs.some(
      (c) => c.M === 16 && c.N === 16 && c.K === 16 && c.componentType === 'f16' && c.resultComponentType === 'f32',
    );
    const has8x8x8 = this.subgroupMatrixConfigs.some(
      (c) => c.M === 8 && c.N === 8 && c.K === 8 && c.componentType === 'f32' && c.resultComponentType === 'f32',
    );
    this.submat8 = !has16x16x16 && has8x8x8;
    this.hasSubgroupMatrix =
      !device.noSubmat &&
      this.hasF16 &&
      device.features?.has?.('chromium-experimental-subgroup-matrix') === true &&
      (this.subgroupMatrixConfigs.length === 0 || has16x16x16 || has8x8x8);
    this.pipelines = new Map();
    this.dummy = device.createBuffer({ label: 'rfd4p.dummy', size: 16, usage: STORAGE });
    this.activations = [];
    this.activationBytes = 0;
    this.weights = [];
    this.weightBytes = 0;
    this.uniforms = [];
  }

  async pipeline(key, source) {
    let p = this.pipelines.get(key);
    if (!p) {
      // Firefox's compiler (naga) refuses the f16 width bitcasts the packed kernels read and write their halves with;
      // LocalFold's compilerText spells them with unpack2x16float / pack2x16float there (the same halves), and unrolls
      // short loops and cuts workgroup arrays over 8 KiB, which naga runs slowly. Other browsers get the text as is.
      const code = compilerText(this.device, applySubgroupMode(source, this.subgroups));
      p = this.device.createComputePipelineAsync({
        label: `rfd4p.${key}`,
        layout: 'auto',
        compute: { module: this.device.createShaderModule({ label: `rfd4p.${key}`, code }), entryPoint: 'main' },
      });
      this.pipelines.set(key, p);
    }
    return p;
  }

  /** A float32 activation buffer of `floats` elements. */
  buffer(label, floats) {
    const size = Math.max(16, Math.ceil((floats * 4) / 16) * 16);
    const maxSize = this.device.limits.maxStorageBufferBindingSize;
    if (size > maxSize) throw new Error(`rfd4p buffer ${label} needs ${size} bytes > binding limit ${maxSize}`);
    const buffer = this.device.createBuffer({ label: `rfd4p.${label}`, size, usage: STORAGE | COPY_SRC | COPY_DST });
    buffer.floats = floats;
    this.activations.push(buffer);
    this.activationBytes += size;
    return buffer;
  }

  /** A weight buffer from float32 values; `half` packs to float16 pairs on the host. */
  weight(label, values, half = false, outC = 0, align = 16) {
    let src = values instanceof Float32Array ? values : Float32Array.from(values);
    let useHalf = Boolean(half);
    let stride = 0;
    if (useHalf && outC > 0) {
      const inC = src.length / outC;
      const effAlign = Math.max(2, align % 2 === 0 ? align : align * 2);
      stride = Math.ceil(inC / effAlign) * effAlign;
      if (stride !== inC) {
        const padded = new Float32Array(outC * stride);
        for (let r = 0; r < outC; r += 1) {
          padded.set(src.subarray(r * inC, (r + 1) * inC), r * stride);
        }
        src = padded;
      }
    } else if (useHalf && src.length % 2 !== 0) {
      useHalf = false;
    }
    const data = useHalf ? packHalf(src) : src;
    const size = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
    const buffer = this.device.createBuffer({ label: `rfd4p.w.${label}`, size, usage: STORAGE | COPY_DST });
    this.write(buffer, data);
    buffer.half = useHalf;
    buffer.floats = values.length;
    if (stride > 0) buffer.stride = stride;
    this.weights.push(buffer);
    this.weightBytes += size;
    return buffer;
  }

  write(buffer, data, offsetFloats = 0) {
    const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const padded = bytes.byteLength % 4 === 0 ? bytes : (() => {
      const out = new Uint8Array(Math.ceil(bytes.byteLength / 4) * 4);
      out.set(bytes);
      return out;
    })();
    this.device.queue.writeBuffer(buffer, offsetFloats * 4, padded);
  }

  uniform(words) {
    const size = Math.max(16, Math.ceil(words.byteLength / 16) * 16);
    const buffer = this.device.createBuffer({ label: 'rfd4p.uniform', size, usage: UNIFORM | COPY_DST });
    this.device.queue.writeBuffer(buffer, 0, words.buffer, words.byteOffset, words.byteLength);
    this.uniforms.push(buffer);
    return buffer;
  }

  /**
   * One dispatch. An entry of `buffers` is a `GPUBuffer`, or a VIEW of one -
   * `{ buffer, offsetBytes, sizeBytes }` - which is how a chunked kernel reaches a window
   * of a whole-tensor buffer while still indexing from zero.
   *
   * 🔴 THE VIEW IS WHAT LETS A CHUNK KEEP THE UNCHUNKED KERNEL. The alternative is a row
   * offset in the uniform and `+ rowOff` in the hot epilogue, specialised per variant; a
   * binding offset moves the window instead and the shader is untouched, so the single-
   * chunk and chunked arms run the SAME text. WebGPU wants the offset on
   * `minStorageBufferOffsetAlignment` (256 bytes), and every pair-row offset here is a
   * multiple of 384 f32s (1536 bytes) or 192 words (768 bytes), so it always is - checked
   * rather than assumed, because the failure is a validation error naming a binding.
   */
  async step(key, source, groups, buffers, words, label) {
    const pipeline = await this.pipeline(key, source);
    const entries = [{ binding: 0, resource: { buffer: this.uniform(words) } }];
    buffers.forEach((b, at) => {
      if (!b) return;
      if (b.buffer === undefined) {
        entries.push({ binding: at + 1, resource: { buffer: b } });
        return;
      }
      const align = this.device.limits.minStorageBufferOffsetAlignment ?? 256;
      if (b.offsetBytes % align !== 0) {
        throw new Error(`${key}: binding ${at + 1} offset ${b.offsetBytes} is not a multiple of ${align}`);
      }
      entries.push({ binding: at + 1, resource: { buffer: b.buffer, offset: b.offsetBytes, size: b.sizeBytes } });
    });
    const bindGroup = this.device.createBindGroup({ label: `rfd4p.${key}`, layout: pipeline.getBindGroupLayout(0), entries });
    const [x, y] = fold2(groups);
    return { pipeline, bindGroup, x, y, label: label ?? key };
  }

  /**
   * C = alpha A B^T (+bias)(act)(+C). spec: {m, n, k, a, b, c, bias?, act?: 'relu'|'sigmoid', accumulate?, alpha?,
   * gate?: {sc, off?, stride?, sigmoid?}, pair?: {key, bRow, decls?, body, buffers?}, noSmall?,
   * batches?: [B0, B1], A: {off, s0, s1, m, k}, B: {...n, k}, C: {...m, n}} (strides in elements).
   */
  gemm(spec) {
    const { m, n, k } = spec;
    const [B0, B1] = spec.batches ?? [1, 1];
    const A = { off: 0, s0: 0, s1: 0, m: k, k: 1, ...spec.A };
    const B = { off: 0, s0: 0, s1: 0, n: k, k: 1, ...spec.B };
    const C = { off: 0, s0: 0, s1: 0, m: n, n: 1, ...spec.C };
    const half = spec.b.half === true;
    const b16 = (half || spec.f16 === true) && this.hasF16;
    if (half && (B.k !== 1 || B.off % 2 || B.s0 % 2 || B.s1 % 2 || B.n % 2)) throw new Error('half weight wants even strides');
    if (spec.a === spec.c || spec.b === spec.c) throw new Error('gemm output aliases an input');
    const hasGate = Boolean(spec.gate);
    const addOnly = Boolean(spec.gate?.addOnly);
    const acc = (spec.accumulate ?? Boolean(spec.gate && !spec.gate.mulOnly && !addOnly)) ? 1 : 0;
    const u = new Uint32Array(28);
    const f = new Float32Array(u.buffer);
    u.set([m, n, k, B1, A.off, A.s0, A.s1, A.m, A.k, B.off, B.s0, B.s1, B.n, B.k, C.off, C.s0, C.s1, C.m, C.n,
      spec.bias ? 1 : 0, { relu: 1, sigmoid: 2 }[spec.act] ?? 0, acc]);
    f[22] = spec.alpha ?? 1;
    u[23] = B0 * B1;
    u[24] = spec.gate?.off ?? 0;
    u[25] = spec.gate?.stride ?? n;
    u[26] = addOnly ? 2 : ((spec.gate?.sigmoid ?? true) ? 1 : 0);
    u[27] = spec.pad0 ?? 0;
    const submat = b16 && this.hasSubgroupMatrix;
    const tiles64 = Math.ceil(m / 64) * Math.ceil(n / 128) * B0 * B1;
    // The stock small kernel has no fused input LayerNorm, so an `inNorm: 'ln'` GEMM stays on the tiled one.
    const small = (submat ? !spec.noSmall : !spec.pair && !spec.noSmall && spec.inNorm !== 'ln') &&
      (submat ? (m <= 32 || tiles64 < (k <= 64 ? 100 : 80)) : (m <= 32 || n <= 64 || tiles64 < 32));
    const aF16 = this.hasF16 && spec.aF16 === true;
    const bF16 = this.hasF16 && (spec.bF16 ?? (spec.b.half === false ? false : (half || aF16)));
    const cF16 = this.hasF16 && spec.cF16 === true;
    const gF16 = this.hasF16 && hasGate && spec.gate?.f16 === true;
    // 🔴 THESE THREE TYPE THE BUFFER, NOT THE STAGING TILE, so dropping one on a device without
    // f16 is not a graceful degrade: the caller has already packed halves and the kernel would
    // declare `array<f32>` and read them as floats - the elementwise-B fault that `EBelem`
    // fixes above, one operand along.
    // `b16` is different and needs no guard, because it chooses the TILE's precision and both
    // choices compute the same thing. Every caller gates on `e.hasF16` already (trunk.js asks
    // `wantF16: this.half && e.hasF16`); this is what says so if one stops.
    if (!this.hasF16 && (spec.aF16 === true || spec.bF16 === true || spec.cF16 === true || spec.gate?.f16 === true)) {
      throw new Error(`gemm ${m}x${n}x${k}: f16 operands asked of a device without shader-f16`);
    }
    const wordB = half || (bF16 && B.k === 1 && B.n % 2 === 0 && B.off % 2 === 0 && B.s0 % 2 === 0 && B.s1 % 2 === 0);
    const vecBStock = !this.noSubgroups && wordB &&
      B.k === 1 && B.n % 8 === 0 && B.off % 8 === 0 && B.s0 % 8 === 0 && B.s1 % 8 === 0 &&
      k % 16 === 0;
    const vecB = submat && half &&
      B.k === 1 && B.n % 8 === 0 && B.off % 8 === 0 && B.s0 % 8 === 0 && B.s1 % 8 === 0 &&
      (k % 16 === 0 || spec.b.stride === B.n);
    const vecIO = submat && (half || bF16) &&
      A.k === 1 && A.m % (aF16 ? 8 : 4) === 0 && A.off % (aF16 ? 8 : 4) === 0 && A.s0 % (aF16 ? 8 : 4) === 0 && A.s1 % (aF16 ? 8 : 4) === 0 &&
      B.k === 1 && B.n % (bF16 && !half ? 16 : 8) === 0 && B.off % (bF16 && !half ? 16 : 8) === 0 && B.s0 % (bF16 && !half ? 16 : 8) === 0 && B.s1 % (bF16 && !half ? 16 : 8) === 0 &&
      k % 16 === 0;
    const groups = submat
      ? Math.ceil(m / (small ? 32 : 64)) * Math.ceil(n / 128) * B0 * B1
      : small
        ? Math.ceil(m / 32) * Math.ceil(n / 64) * B0 * B1
        : Math.ceil(m / 64) * Math.ceil(n / 128) * B0 * B1;
    const gSigm = Boolean(spec.gate?.sigmoid ?? true);
    const hasAlpha = (spec.alpha ?? 1) !== 1;
    const hasBias = Boolean(spec.bias);
    const actType = { relu: 1, sigmoid: 2 }[spec.act] ?? 0;
    const vecC = !spec.pair &&
      C.n === 1 && n % 4 === 0 && C.m % 4 === 0 && C.off % 4 === 0 && C.s0 % 4 === 0 && C.s1 % 4 === 0 &&
      (!hasGate || ((spec.gate.off ?? 0) % 4 === 0 && (spec.gate.stride ?? n) % 4 === 0));
    const vecEpilogue = vecC;
    const fullK = k % 16 === 0 && A.k === 1;
    const vecAStock = !this.noSubgroups && fullK && A.m % 4 === 0 && A.off % 4 === 0 && A.s0 % 4 === 0 && A.s1 % 4 === 0;
    const useGemv = this.hasF16 && half && !aF16 && !cF16 && !gF16 && !spec.pair && vecC &&
      (m === 1 || m === 2) && k % 128 === 0 && k <= 1024 &&
      A.k === 1 && A.off % 4 === 0 && A.s0 % 4 === 0 && A.s1 % 4 === 0 && A.m % 4 === 0 &&
      B.k === 1 && B.off % 4 === 0 && B.s0 % 4 === 0 && B.s1 % 4 === 0 && B.n % 4 === 0;
    if (useGemv) {
      const inNorm = spec.inNorm ?? '';
      // 🔴 AND THIS RETURNS BEFORE THE `inLn` CHECK BELOW, so the gemv path needs its own: the
      // two kernel families implement DISJOINT `inNorm` sets, and a norm the selected one does
      // not know was dropped in silence. `gemvSource` does `rmsCond`, `lnCond` and `rmsPre`.
      if (inNorm && !['rmsCond', 'lnCond', 'rmsPre'].includes(inNorm)) {
        throw new Error(`gemm ${m}x${n}x${k}: inNorm '${inNorm}' is not implemented by the gemv kernel this shape selects`);
      }
      const gemvGroups = Math.ceil(n / 16) * B0 * B1;
      const gemvKey = `gemv-m${m}-k${k}${inNorm ? `-${inNorm}` : ''}${hasAlpha ? '-al' : ''}${hasBias ? '-b' : ''}${actType ? `-act${actType}` : ''}${acc ? '-ac' : ''}${hasGate ? (addOnly ? '-ga' : (gSigm ? '-gs' : '-gm')) : ''}`;
      const gemvSrc = gemvSource(m, k / 128, hasGate, addOnly, gSigm, hasAlpha, hasBias, actType, acc === 1, inNorm);
      const bufs = [spec.a, spec.b, spec.c, spec.bias ?? this.dummy, ...(hasGate ? [spec.gate.sc] : []), ...(inNorm === 'rmsPre' ? [spec.inNormW] : [])];
      return this.step(gemvKey, gemvSrc, gemvGroups, bufs, u,
        spec.label ?? `gemm ${m}x${n}x${k}${B0 * B1 > 1 ? `[${B0 * B1}]` : ''}`);
    }
    const inLn = (submat ? (vecIO && (vecEpilogue || Boolean(spec.pair))) : (fullK && vecEpilogue && !small)) && spec.inNorm === 'ln';
    // 🔴 AND THE OTHER DIRECTION OF THE SAME HOLE: `gemmSource` and `gemmSubmatSource` implement
    // `'ln'` AND NOTHING ELSE, so `rmsPre` - the only other value any caller asks for - would be
    // dropped in silence by whichever of them a shape selects. It reaches the gemv kernel today
    // only because `useGemv` wants `k % 128 == 0` and this checkpoint's conditioning width is
    // 256; a width of 192 would decline the gemv, take this path, and quietly stop normalising.
    if (spec.inNorm && spec.inNorm !== 'ln') {
      throw new Error(`gemm ${m}x${n}x${k}: inNorm '${spec.inNorm}' is implemented only by the gemv kernel, which this shape does not select`);
    }
    if (spec.inNorm === 'ln' && !inLn) throw new Error(`gemm ${m}x${n}x${k}: inNorm 'ln' is not supported by the kernel this shape selects`);
    // Direct (`gemmDirectSource`): stock, half weights, unit-stride rows aligned to 8 halves (or 4 floats), K % 8 == 0,
    // row-major output or a `pairOut` / `triProjG` epilogue.
    const triAB = Boolean(spec.pair?.key?.startsWith('triprojg-ab'));
    const direct = !submat && !small && (this.gemmVariant?.direct ?? true) && m >= Math.min(this.gemmVariant?.directMinRows ?? 1024, (this.gemmVariant?.directSmall ?? true) ? 0 : Infinity) &&
      (half || (wordB && (this.gemmVariant?.directF16B ?? true))) && B.k === 1 && A.k === 1 && k % 8 === 0 &&
      [B.n, B.off, B.s0, B.s1].every((v) => v % 8 === 0) && [A.m, A.off, A.s0, A.s1].every((v) => v % (aF16 ? 8 : 4) === 0) &&
      (spec.pair ? (triAB || (spec.pair.body && !spec.pair.epilogueBody)) : vecEpilogue) &&
      (!spec.inNorm || spec.inNorm === 'ln');
    if (direct) {
      // 64 x 4 for the pair GEMMs; below 1024 rows (token, decoder, encoder) 32 x 8: 1.27-1.47x on the token GEMMs over
      // the staged kernel (16 x 16: 1.06-1.29x; 64 x 4 at those rows: 0.7x).
      const tr = m >= (this.gemmVariant?.directMinRows ?? 1024) ? 64 : (this.gemmVariant?.directTr ?? 32);
      const dKey = `gemm-d${tr}${aF16 ? '-a16' : ''}${cF16 ? '-c16' : ''}${vecEpilogue ? '-ve' : ''}${spec.inNorm === 'ln' ? '-ln' : ''}${hasAlpha ? '-al' : ''}${hasBias ? '-b' : ''}${actType ? `-act${actType}` : ''}${acc ? '-ac' : ''}${hasGate ? `-g${gF16 ? '16' : ''}${addOnly ? 'a' : gSigm ? 's' : 'm'}` : ''}${spec.pair ? `-p-${spec.pair.key}` : ''}`;
      // An input norm's statistics from a pass of their own, then a plain GEMM loop (WebGL2's fold): 1 batch, no gate.
      const lnStats = spec.inNorm === 'ln' && !hasGate && B0 * B1 === 1 && (this.gemmVariant?.lnStatsPass ?? true);
      const dSrc = gemmDirectSource({ pair: spec.pair ?? null, gate: hasGate, aF16, cF16, gF16, vecEpilogue: !spec.pair && vecEpilogue,
        addOnly, gSigm, hasAlpha, hasBias, actType, acc: acc === 1, inLn: spec.inNorm === 'ln',
        triAB: triAB ? { f16Out: Boolean(spec.pair.cF16), T: spec.pair.triT ?? 256, P: spec.pair.triP ?? 384, gate: spec.pair.triGate ?? 'sigmoid' } : null, tr, lnStats });
      if (lnStats) {
        if (!this.lnStatsBuf || this.lnStatsBuf.floats < 2 * m) this.lnStatsBuf = this.buffer('lnStatsBuf', Math.max(2 * m, 2 * 65536));
        const su = new Uint32Array([m, k, A.m, A.off]);
        const statsStep = this.step(`rowstats${aF16 ? '-a16' : ''}`, rowStatsSource(aF16), Math.ceil(m / 64), [spec.a, this.lnStatsBuf], su, `rowStats ${m}x${k}`);
        const dGroupsS = Math.ceil(m / (4 * tr)) * Math.ceil(n / 128) * (16 / (256 / tr));
        const gemmStep = this.step(`${dKey}-lst`, dSrc, dGroupsS, [spec.a, spec.b, spec.c, spec.bias ?? this.dummy, this.lnStatsBuf], u,
          spec.label ?? `gemm ${m}x${n}x${k}`);
        return Promise.all([statsStep, gemmStep]);
      }
      const dGroups = Math.ceil(m / (4 * tr)) * Math.ceil(n / 128) * (16 / (256 / tr)) * B0 * B1;
      const bufs = [spec.a, spec.b, spec.c, spec.bias ?? this.dummy, ...(hasGate ? [spec.gate.sc] : []), ...(spec.pair?.buffers ?? [])];
      return this.step(dKey, dSrc, dGroups, bufs, u, spec.label ?? `gemm ${m}x${n}x${k}${B0 * B1 > 1 ? `[${B0 * B1}]` : ''}`);
    }
    const vKey = !submat && !small && this.gemmVariant ? `-v${JSON.stringify(this.gemmVariant)}` : '';
    const key = `${small ? 'gemm-s' : 'gemm'}${submat ? `-sm${this.submat8 ? '8' : ''}${half ? '-h' : (bF16 ? '-bh' : '-f')}${aF16 ? '-a16' : ''}${cF16 ? '-c16' : ''}${vecIO ? '-v' : (vecB ? '-vb' : '')}${vecEpilogue ? '-ve' : ''}${inLn ? '-ln' : ''}${hasAlpha ? '-al' : ''}${hasBias ? '-b' : ''}${actType ? `-act${actType}` : ''}${acc ? '-ac' : ''}${hasGate && addOnly ? '-ga' : (hasGate && !gSigm ? '-gns' : '')}` : `${wordB ? '-h' : (bF16 ? '-bh' : '')}${b16 ? '-b16' : ''}${aF16 ? '-a16' : ''}${cF16 ? '-c16' : ''}${fullK ? '-fk' : ''}${vecAStock ? '-va' : ''}${vecBStock ? '-vb' : ''}${vecEpilogue ? '-ve' : ''}${inLn ? `-ln${this.noSubgroups ? '-nsg' : ''}` : ''}${hasAlpha ? '-al' : ''}${hasBias ? '-b' : ''}${actType ? `-act${actType}` : ''}${acc ? '-ac' : ''}${hasGate && addOnly ? '-ga' : (hasGate && !gSigm ? '-gns' : '')}${vKey}`}${spec.pair ? `-p-${spec.pair.key}` : ''}${hasGate ? `-g${gF16 ? '16' : ''}` : ''}`;
    let src = submat
      ? gemmSubmatSource(spec.pair ?? null, hasGate, half, small ? 32 : 64, vecIO, aF16, gF16, cF16, addOnly, gSigm, hasAlpha, hasBias, actType, acc === 1, vecIO || vecB, vecEpilogue, inLn, this.submat8, bF16)
      : (small ? gemmSmallSource(wordB, b16, hasGate, aF16, cF16, gF16, bF16) : gemmSource(wordB, b16, spec.pair ?? null, hasGate, aF16, cF16, gF16, fullK, vecEpilogue, addOnly, gSigm, hasAlpha, hasBias, actType, acc === 1, inLn, this.gemmVariant, vecAStock, vecBStock, this.noSubgroups, bF16));
    // The call's K compiled in rather than read from the uniform block: 1.014-1.016x a stock trunk pass at n = 100 / 208,
    // bit-identical (bench-kernels, 3 interleaved rounds, M2). `constAll` (every size and stride) was no steadier; a
    // variant `{constK: false}` measures without it.
    let shapeKey = '';
    if (!submat && !small && fullK && ((this.gemmVariant?.constK ?? true) || this.gemmVariant?.constAll)) {
      const lit = { k };
      if (this.gemmVariant?.constAll) Object.assign(lit, { m, n, sAm: A.m, sAk: A.k, sBn: B.n, sBk: B.k, sCm: C.m, sCn: C.n });
      for (const [f, v] of Object.entries(lit)) src = src.replace(new RegExp(`\\bp\\.${f}\\b`, 'g'), `${v >>> 0}u`);
      shapeKey = `-shape${JSON.stringify(lit)}`;
    }
    const bufs = [spec.a, spec.b, spec.c, spec.bias ?? this.dummy, ...(hasGate ? [spec.gate.sc] : []), ...(spec.pair?.buffers ?? [])];
    return this.step(key + shapeKey, src, groups, bufs, u,
      spec.label ?? `gemm ${m}x${n}x${k}${B0 * B1 > 1 ? `[${B0 * B1}]` : ''}`);
  }

  /** y[rows, out] = x[rows, in] W^T (+ bias): a linear layer over contiguous (or strided) rows. */
  async linear({ x, w, y, rows, inC, outC, bias, act, accumulate, gate, inNorm = '', inNormW = null, nextNorm = null, nextNorm2 = null, skipSplitReduce = false, aF16 = false, cF16 = false, xOff = 0, xStride = inC, yOff = 0, yStride = outC, wOff = 0, label }) {
    if (rows <= 512 && inC >= 768 && outC >= 256 && outC <= 1024 && inC % 64 === 0 && !cF16 && !inNorm) {
      const splits = inC >= 3072 ? 8 : 4;
      const kSlice = inC / splits;
      const total = rows * outC;
      if (!this.splitBuf || this.splitBuf.floats < splits * total) {
        this.splitBuf = this.buffer('splitBuf', Math.max(splits * total, splits * 512 * 1024));
      }
      const gemmStep = await this.gemm({
        m: rows, n: outC, k: kSlice, a: x, b: w, c: this.splitBuf, batches: [splits, 1], aF16,
        A: { off: xOff, s0: kSlice, m: xStride, k: 1 },
        B: { off: wOff, s0: kSlice, n: inC, k: 1 },
        C: { off: 0, s0: total, m: outC, n: 1 },
        label: label ?? `gemm ${rows}x${outC}x${inC}`,
      });
      if (skipSplitReduce) return gemmStep;
      const hasGate = Boolean(gate);
      const addOnly = Boolean(gate?.addOnly);
      const gOff = gate?.off ?? 0;
      const gStride = gate?.stride ?? outC;
      if (nextNorm && hasGate && (!bias || !nextNorm.b) && !act && yOff === 0 && yStride === outC && outC % 128 === 0) {
        const rms = nextNorm.type === 'rms';
        const hasAdaln = Boolean(nextNorm.adaln);
        const postNorm = Boolean(nextNorm.adaln?.postNorm);
        const separateGb = Boolean(hasAdaln && nextNorm.adaln.gb !== gate.sc);
        const norm2Rms = Boolean(nextNorm2?.type === 'rms');
        const hasNorm2 = Boolean(nextNorm2 && nextNorm2.wb && !separateGb && (!norm2Rms || (rms && !nextNorm2.b)));
        const hasW1 = Boolean(nextNorm.w);
        const hasLinB = Boolean(bias);
        // Consumers (TokenBlocks.swiglu) only read an f16 `nextNorm.y` on the subgroup-matrix path.
        const outF16 = typeof nextNorm.outF16 === 'boolean'
          ? (nextNorm.outF16 && this.hasF16)
          : Boolean(hasAdaln && w.half && this.hasSubgroupMatrix && this.hasF16 && outC <= 1024);
        const u = new Uint32Array(8);
        const f = new Float32Array(u.buffer);
        u[0] = rows;
        u[1] = total / 4;
        u[2] = gOff / 4;
        u[3] = gStride / 4;
        u[4] = (nextNorm.adaln?.off ?? 0) / 4;
        u[5] = (nextNorm.adaln?.stride ?? 2 * outC) / 4;
        u[6] = nextNorm.b ? 1 : 0;
        f[7] = nextNorm.eps ?? 1e-5;
        const bufs = [
          this.splitBuf, y, gate.sc, nextNorm.y, nextNorm.w ?? this.dummy, bias ?? nextNorm.b ?? this.dummy,
          ...(hasNorm2 ? [nextNorm2.y, nextNorm2.wb] : (separateGb ? [nextNorm.adaln.gb] : [])),
        ];
        const reduceStep = await this.step(
          `split-red-norm-${splits}-${outC}-${rms ? 'r' : 'l'}${hasAdaln ? (postNorm ? '-ap' : '-a') : ''}${hasW1 ? '-w' : ''}${hasLinB ? '-lb' : ''}${addOnly ? '-ao' : ''}${separateGb ? '-sg' : ''}${hasNorm2 ? (norm2Rms ? '-n2r' : '-n2') : ''}${outF16 ? '-h' : ''}`,
          splitReduceNormSource(splits, outC, rms, hasAdaln, postNorm, hasNorm2, hasW1, hasLinB, addOnly, separateGb, norm2Rms, outF16),
          Math.ceil(rows / 4),
          bufs,
          u,
          `splitReduce+norm ${rows}x${outC}`,
        );
        const steps = [gemmStep, reduceStep];
        if (nextNorm2 && !hasNorm2) steps.push(await this.norm(nextNorm2));
        return {
          steps,
          run(pass) {
            for (const s of this.steps) {
              pass.setPipeline(s.pipeline);
              pass.setBindGroup(0, s.bindGroup);
              pass.dispatchWorkgroups(s.x, s.y);
            }
          },
        };
      }
      const vec4 = total % 4 === 0 && outC % 4 === 0 && yOff % 4 === 0 && yStride % 4 === 0 &&
        (!hasGate || (gOff % 4 === 0 && gStride % 4 === 0));
      const acc = (accumulate ?? Boolean(gate && !gate.mulOnly && !addOnly)) ? 1 : 0;
      const u = new Uint32Array([
        total, outC, yOff, yStride, bias ? 1 : 0, { relu: 1, sigmoid: 2 }[act] ?? 0, acc,
        gOff, gStride, addOnly ? 2 : ((gate?.sigmoid ?? true) ? 1 : 0), 0, 0,
      ]);
      const bufs = [this.splitBuf, y, bias ?? this.dummy, ...(hasGate ? [gate.sc] : [])];
      const reduceStep = await this.step(
        `split-red-${splits}${hasGate ? '-g' : ''}${vec4 ? '-v4' : ''}`,
        splitReduceSource(splits, hasGate, vec4),
        Math.ceil((vec4 ? total / 4 : total) / 256),
        bufs,
        u,
        `splitReduce ${rows}x${outC}`,
      );
      const steps = [gemmStep, reduceStep];
      if (nextNorm) steps.push(await this.norm(nextNorm));
      if (nextNorm2) steps.push(await this.norm(nextNorm2));
      return {
        steps,
        run(pass) {
          for (const s of this.steps) {
            pass.setPipeline(s.pipeline);
            pass.setBindGroup(0, s.bindGroup);
            pass.dispatchWorkgroups(s.x, s.y);
          }
        },
      };
    }
    const bStride = w.stride ?? inC;
    const gemmStep = await this.gemm({ m: rows, n: outC, k: inC, a: x, b: w, c: y, bias, act, accumulate, gate, inNorm, inNormW, aF16, cF16, label,
      A: { off: xOff, m: xStride, k: 1 }, B: { off: wOff, n: bStride, k: 1 }, C: { off: yOff, m: yStride, n: 1 } });
    if (!nextNorm && !nextNorm2) return gemmStep;
    const steps = [gemmStep];
    if (nextNorm) steps.push(await this.norm(nextNorm));
    if (nextNorm2) steps.push(await this.norm(nextNorm2));
    return {
      steps,
      run(pass) {
        for (const s of this.steps) {
          pass.setPipeline(s.pipeline);
          pass.setBindGroup(0, s.bindGroup);
          pass.dispatchWorkgroups(s.x, s.y);
        }
      },
    };
  }

  async qkvgQkNorm({ x, w, bias, qkv, qk, normType, qkNormW = null, qkNormB = null, rows, D = 768, useQkNorm = true, inF16 = false, outF16 = false, eps = 1e-5 }) {
    const outC = 4 * D;
    if (rows <= 512 && w.half === true && this.hasF16 && D % 128 === 0 && D >= 256) {
      const splits = 2;
      const kSlice = D / splits;
      const total = rows * outC;
      if (!this.splitBuf || this.splitBuf.floats < splits * total) {
        this.splitBuf = this.buffer('splitBuf', Math.max(splits * total, 8 * 512 * 1024));
      }
      const gemmStep = await this.gemm({
        m: rows, n: outC, k: kSlice, a: x, b: w, c: this.splitBuf, batches: [splits, 1], aF16: inF16,
        A: { off: 0, s0: kSlice, m: D, k: 1 },
        B: { off: 0, s0: kSlice, n: D, k: 1 },
        C: { off: 0, s0: total, m: outC, n: 1 },
        label: `gemm ${rows}x${outC}x${D}`,
      });
      const rms = normType === 'rms';
      const hasB = Boolean(useQkNorm && qkNormB);
      const f16Out = Boolean(outF16 && this.hasF16);
      const u = new Uint32Array(4);
      const f = new Float32Array(u.buffer);
      u[0] = rows;
      u[1] = total / 4;
      f[2] = eps;
      const reduceStep = await this.step(
        `split-red-qknorm-${splits}-d${D}-${useQkNorm ? (rms ? 'r' : 'l') : 'noqk'}${hasB ? '-b' : ''}${f16Out ? '-h' : ''}`,
        splitReduceQkNormSource(splits, rms, hasB, f16Out, D, useQkNorm),
        rows,
        [this.splitBuf, bias, qkv, qk, ...(useQkNorm ? [qkNormW, ...(hasB ? [qkNormB] : [])] : [])],
        u,
        `${useQkNorm ? `${normType}2` : 'qkCopy'} ${2 * rows}x${D}`,
      );
      return [gemmStep, reduceStep];
    }
    const linStep = await this.linear({ x, w, y: qkv, rows, inC: D, outC, bias, aF16: inF16 });
    if (useQkNorm) {
      return [
        linStep,
        await this.norm({ type: normType, x: qkv, y: qk, rows: 2 * rows, width: D, w: qkNormW, b: qkNormB, dual: true, outF16, xStride: outC, yStride: 2 * D, eps }),
      ];
    }
    const f16Out = Boolean(outF16 && this.hasF16);
    const copyStep = await this.map(
      `qk-copy-d${D}${f16Out ? '-h' : ''}`,
      rows * 2 * D,
      [
        { buffer: qkv },
        { buffer: qk, write: true, type: f16Out ? 'f16' : 'f32' },
      ],
      `let r = i / U(0u);
  let c = i % U(0u);
  b1[i] = ${f16Out ? 'f16(b0[r * U(1u) + c])' : 'b0[r * U(1u) + c]'};`,
      [2 * D, outC],
    );
    return [linStep, copyStep];
  }

  /**
   * Attention `att[i, h*dHead + d] = (sum_j P[h, i, j] V[j, h*dHead + d]) * sigm(G[i, h*dHead + d])`.
   */
  attPv({ logits, qkv, att, n, D = 768, H = 12, half = false, vgF16 = false }) {
    const nn = n * n;
    const dHead = D / H;
    if (half && this.hasSubgroupMatrix && dHead === 64 && D % 4 === 0) {
      const f16Vg = Boolean(vgF16 && this.hasF16);
      const u = new Uint32Array([n, nn, 0, 0]);
      return this.step(`att-pv-sm${this.submat8 ? '8' : ''}-h${H}${f16Vg ? '-h' : ''}`, attPvSource(f16Vg, this.submat8, H, D), Math.ceil(n / 32) * H, [logits, qkv, att], u, 'pv');
    }
    return this.gemm({
      m: n, n: dHead, k: n, a: logits, b: qkv, c: att, batches: [H, 1],
      gate: { sc: qkv, off: 3 * D, stride: 4 * D, sigmoid: true, mulOnly: true },
      A: { s0: nn, m: n, k: 1 }, B: { off: 2 * D, s0: dHead, n: 1, k: 4 * D }, C: { s0: dHead, m: D, n: 1 }, label: 'pv',
    });
  }

  /**
   * Fused SwiGLU projection: `y[rows, inner] = silu(x W_gate^T) * (x W_val^T)` where `w = [W_val; W_gate]` (`[2*inner, inC]`).
   * Computes `gate * sigm(gate) * val` in registers in the GEMM epilogue without materializing `[rows, 2*inner]`.
   */
  async swigluLinear({ x, w, y, rows, inC, inner, aF16 = false, cF16 = false, label }) {
    const submat = this.hasSubgroupMatrix && w.half === true;
    const f16Out = this.hasF16 && w.half === true && cF16;
    const interleaved = w.swInterleaved === true;
    if (!interleaved && this.hasF16 && w.half === true && !aF16 && !f16Out && (rows === 1 || rows === 2) && inner % 4 === 0 && inC % 128 === 0 && inC <= 1024) {
      const u = new Uint32Array([rows, inner, inC, 0]);
      const key = `swiglu-gemv-m${rows}-n${inner}-k${inC}`;
      return this.step(key, swigluGemvSource(rows, inC / 128, inner), Math.ceil(inner / 16), [x, w, y], u,
        label ?? `swigluLinear ${rows}x${inner}x${inC}`);
    }
    if (inner % 64 !== 0) {
      const total2 = rows * 2 * inner;
      if (!this.swigluBuf || this.swigluBuf.floats < total2) {
        this.swigluBuf = this.buffer('swigluBuf', total2);
      }
      const gemmStep = await this.gemm({
        m: rows, n: 2 * inner, k: inC, a: x, b: w, c: this.swigluBuf, aF16,
        A: { off: 0, m: inC, k: 1 }, B: { off: 0, n: inC, k: 1 }, C: { off: 0, m: 2 * inner, n: 1 },
        label: label ?? `swigluLinear-proj ${rows}x${2 * inner}x${inC}`,
      });
      const gateStep = await this.map(
        `swiglu-gate-${inner}${f16Out ? '-h' : ''}`,
        rows * inner,
        [
          { buffer: this.swigluBuf },
          { buffer: y, write: true, type: f16Out ? 'f16' : 'f32' },
        ],
        `let r = i / U(0u);
  let c = i % U(0u);
  let v = b0[r * U(1u) + c];
  let g = b0[r * U(1u) + U(0u) + c];
  let outv = (g / (1.0 + exp(-g))) * v;
  b1[i] = ${f16Out ? 'f16(outv)' : 'outv'};`,
        [inner, 2 * inner],
      );
      const steps = [gemmStep, gateStep];
      return {
        steps,
        run(pass) {
          for (const s of this.steps) {
            pass.setPipeline(s.pipeline);
            pass.setBindGroup(0, s.bindGroup);
            pass.dispatchWorkgroups(s.x, s.y);
          }
        },
      };
    }
    return this.gemm({
      m: rows, n: 2 * inner, k: inC, a: x, b: w, c: y, aF16, cF16: f16Out,
      A: { off: 0, m: inC, k: 1 }, B: { off: 0, n: inC, k: 1 }, C: { off: 0, m: inner, n: 1 },
      pair: {
        key: `swiglu${inner}${interleaved ? '' : '-raw'}${f16Out ? '-h' : ''}`,
        cVec4: true,
        cF16: f16Out,
        bRow: interleaved ? undefined : `return ((v / 64u) % 2u) * ${inner}u + (v / 128u) * 64u + (v % 64u);`,
        body: submat ? '' : `fn pairOut(m: u32, n0: u32, tn0: u32, r0: vec4<f32>, r1: vec4<f32>) {
  let y = r1 / (vec4<f32>(1.0) + exp(-r1)) * r0;
  let base4 = m * ${inner / 4}u + (n0 / 8u) + (tn0 / 4u);
  c[base4] = ${f16Out ? 'vec2<u32>(bitcast<u32>(vec2<f16>(y.xy)), bitcast<u32>(vec2<f16>(y.zw)))' : 'y'};
}`,
        singleBlockBody: (bIdx) => `{
      let rSw = li / 16u;
      let cSw4 = li % 16u;
      let cSw = cSw4 * 4u;
      let m = m0 + ${bIdx * 16}u + rSw;
      if (m < p.m) {
        let sb = rSw * 136u + cSw;
        let v0 = vec4<f32>(f32(scratch[sb]), f32(scratch[sb + 1u]), f32(scratch[sb + 2u]), f32(scratch[sb + 3u]));
        let v1 = vec4<f32>(f32(scratch[sb + 64u]), f32(scratch[sb + 65u]), f32(scratch[sb + 66u]), f32(scratch[sb + 67u]));
        let y = (v1 / (vec4<f32>(1.0) + exp(-v1))) * v0;
        c[m * ${inner / 4}u + (n0 / 8u) + cSw4] = ${f16Out ? 'vec2<u32>(bitcast<u32>(vec2<f16>(y.xy)), bitcast<u32>(vec2<f16>(y.zw)))' : 'y'};
      }
    }`,
        blockBody: (pIdx) => `{
      let rSw = li / 16u;
      let cSw4 = li % 16u;
      let cSw = cSw4 * 4u;
      ${[0, 1].map((s) => `{
        let m = m0 + ${pIdx * 32 + s * 16}u + rSw;
        if (m < p.m) {
          let sb = (rSw + ${s * 16}u) * 136u + cSw;
          let v0 = vec4<f32>(f32(scratch[sb]), f32(scratch[sb + 1u]), f32(scratch[sb + 2u]), f32(scratch[sb + 3u]));
          let v1 = vec4<f32>(f32(scratch[sb + 64u]), f32(scratch[sb + 65u]), f32(scratch[sb + 66u]), f32(scratch[sb + 67u]));
          let y = (v1 / (vec4<f32>(1.0) + exp(-v1))) * v0;
          c[m * ${inner / 4}u + (n0 / 8u) + cSw4] = ${f16Out ? 'vec2<u32>(bitcast<u32>(vec2<f16>(y.xy)), bitcast<u32>(vec2<f16>(y.zw)))' : 'y'};
        }
      }`).join('\n      ')}
    }`,
      },
      label: label ?? `swigluLinear ${rows}x${inner}x${inC}`,
    });
  }

  /**
   * Fused triangle input projection + output gate (`w = [a_p; a_g; b_p; b_g; g]` of shape `[1408, 384]`):
   * tiles 0..7 write `a = a_p * sigm(a_g)` and `b = b_p * sigm(b_g)` (`[rows, 512]`) to `proj`;
   * tiles 8..10 write `sigm(g)` (`[rows, 384]`) to `gz`.
   */
  /**
   * The fused pair projection: a, b and the output gate in one m x 1408 x 384 GEMM.
   *
   * 🔴 `rowOff` IS WHAT LETS A CHUNK WRITE aT/bT DIRECTLY, so the chunked arm needs neither
   * a `proj` staging buffer nor a scatter pass over it. It rides on `C.off`, which the pair
   * epilogue does not otherwise read (that path indexes `c[cBase * p.sC0 + mPad]` with no
   * `offC` term), so one uniform carries it and the shader text is the same for both arms -
   * at `rowOff = 0` the added term is `m + 0` and the single-chunk arm is unchanged.
   *
   * It has to be added BEFORE the row index is divided into the padded layout, not after:
   * `mPad` is `(m / sCn) * sCm + m % sCn`, so a flat offset on the result would only be
   * right when r0 happened to be a multiple of n.
   *
   * `batchStride` is the per-channel slice, which the chunked arm pads in BOTH dimensions
   * (nPad x nPad) because its incoming contraction reads the operand transposed by stride
   * and so reaches row nPad - 1.
   */
  triProjG({ x, w, bias = null, wSum = null, proj, aT, bT, gz, rows, P = 384, T = 256, gate = 'sigmoid', incoming = false, n = 0, nPad = n, rowOff = 0, batchStride = n * nPad, aF16 = false, outF16 = false, label }) {
    if (gate !== 'sigmoid' && gate !== 'silu') {
      throw new Error(`triProjG: unsupported tri_mult gate ${JSON.stringify(gate)}`);
    }
    const abCols = 4 * T;
    const aCols = 2 * T;
    const outN = abCols + P;
    const P4 = P / 4;
    const isSilu = gate === 'silu';
    const g1 = (v) => (isSilu ? `((${v}) / (1.0 + exp(-(${v}))))` : `(1.0 / (1.0 + exp(-(${v}))))`);
    const g4 = (v) => (isSilu ? `((${v}) / (vec4<f32>(1.0) + exp(-(${v}))))` : `(vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-(${v}))))`);
    const gateTag = isSilu ? '-silu' : '';
    const hasB = Boolean(bias && !wSum);
    const biasTag = hasB ? '-b' : '';
    if (aT && bT) {
      const f16Out = outF16 && this.hasF16 && w.half === true;
      const submat = this.hasSubgroupMatrix && w.half === true;
      const useTbOut = !submat;
      const inLn = Boolean(wSum && submat && !hasB);
      const t = f16Out ? 'f16' : 'f32';
      const shArr = useTbOut ? 'tb' : 'shOut';
      const shType = w.half === true && this.hasF16 ? 'f16' : 'f32';
      const gzT = f16Out ? 'vec2<u32>' : 'vec4<f32>';
      const triEpi2 = !this.gemmVariant?.baseline && (this.gemmVariant?.triEpi2 ?? true);
      return this.gemm({
        m: rows, n: outN, k: P, a: x, b: w, c: aT, bias: hasB ? bias : (wSum ?? undefined), inNorm: inLn ? 'ln' : '', noSmall: true, aF16, pad0: incoming ? n : 0,
        A: { off: 0, m: P, k: 1 }, B: { off: 0, n: P, k: 1 }, C: { off: rowOff, s0: batchStride, m: nPad, n },
        pair: {
          key: `triprojg-ab-${T}-${P}${gateTag}${biasTag}${f16Out ? '-h' : ''}${inLn ? '-ln' : ''}`,
          colMajorStore: abCols,
          triT: T,
          triP: P,
          triGate: gate,
          cF16: f16Out,
          buffers: [gz, bT],
          decls: `@group(0) @binding(5) var<storage, read_write> gz: array<${gzT}>;
@group(0) @binding(6) var<storage, read_write> bT: array<${t}>;${submat || useTbOut ? '' : `\nvar<workgroup> shOut: array<vec4<${t}>, 512>;`}`,
          body: '',
          epilogueBody: submat ? undefined : (triEpi2 ? `${hasB ? `let b0c = n0 + tx * 4u;
  let bVal0 = vec4<f32>(bias[b0c], bias[b0c + 1u], bias[b0c + 2u], bias[b0c + 3u]);
  let bVal1 = vec4<f32>(bias[b0c + 64u], bias[b0c + 65u], bias[b0c + 66u], bias[b0c + 67u]);
  ` : ''}if (n0 >= ${abCols}u) {
    if (inBatch) {
      let nColOff4 = (n0 - ${abCols}u) / 4u + tx;
      ${[0, 1, 2, 3].map((i) => `{
        let mRow = m0 + tm + ${i}u;
        if (mRow < p.m) {
          let g0 = ${g4(hasB ? `acc_${i}_0 + bVal0` : `acc_${i}_0`)};
          let g1 = ${g4(hasB ? `acc_${i}_1 + bVal1` : `acc_${i}_1`)};
          let mOut = select(mRow, (mRow % p.pad0) * p.pad0 + (mRow / p.pad0), p.pad0 != 0u);
          let base4 = mOut * ${P4}u + nColOff4;
          if (nColOff4 < ${P4}u) { gz[base4] = ${f16Out ? 'vec2<u32>(bitcast<u32>(vec2<f16>(g0.xy)), bitcast<u32>(vec2<f16>(g0.zw)))' : 'g0'}; }
          if (nColOff4 + 16u < ${P4}u) { gz[base4 + 16u] = ${f16Out ? 'vec2<u32>(bitcast<u32>(vec2<f16>(g1.xy)), bitcast<u32>(vec2<f16>(g1.zw)))' : 'g1'}; }
        }
      }`).join('\n      ')}
    }
    return;
  }
  let y_0 = (${hasB ? 'acc_0_0 + bVal0' : 'acc_0_0'}) * ${g4(hasB ? 'acc_0_1 + bVal1' : 'acc_0_1')};
  let y_1 = (${hasB ? 'acc_1_0 + bVal0' : 'acc_1_0'}) * ${g4(hasB ? 'acc_1_1 + bVal1' : 'acc_1_1')};
  let y_2 = (${hasB ? 'acc_2_0 + bVal0' : 'acc_2_0'}) * ${g4(hasB ? 'acc_2_1 + bVal1' : 'acc_2_1')};
  let y_3 = (${hasB ? 'acc_3_0 + bVal0' : 'acc_3_0'}) * ${g4(hasB ? 'acc_3_1 + bVal1' : 'acc_3_1')};
  if (tx < 8u) {
    let c0 = tx * 4u;
    ${shArr}[c0 * 16u + tm4] = vec4<${shType}>(${shType}(y_0.x), ${shType}(y_1.x), ${shType}(y_2.x), ${shType}(y_3.x));
    ${shArr}[(c0 + 1u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.y), ${shType}(y_1.y), ${shType}(y_2.y), ${shType}(y_3.y));
    ${shArr}[(c0 + 2u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.z), ${shType}(y_1.z), ${shType}(y_2.z), ${shType}(y_3.z));
    ${shArr}[(c0 + 3u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.w), ${shType}(y_1.w), ${shType}(y_2.w), ${shType}(y_3.w));
  }
  workgroupBarrier();
  let mLocal = li % 64u;
  let cSub = li / 64u;
  let m = m0 + mLocal;
  let mValid = inBatch && (m < p.m);
  let mg = m + p.offC; let mPad = select(mg, (mg / p.sCn) * p.sCm + (mg % p.sCn), p.sCm != p.sCn);
  let r4 = mLocal / 4u;
  let comp = mLocal % 4u;
  if (mValid) {
    if (n0 < ${aCols}u) {
      let cBase0 = (n0 / 2u) + cSub;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `c[(cBase0 + ${k * 4}u) * p.sC0 + mPad] = ${t}(${shArr}[(cSub + ${k * 4}u) * 16u + r4][comp]);`).join('\n      ')}
    } else {
      let cBase0 = ((n0 - ${aCols}u) / 2u) + cSub;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `bT[(cBase0 + ${k * 4}u) * p.sC0 + mPad] = ${t}(${shArr}[(cSub + ${k * 4}u) * 16u + r4][comp]);`).join('\n      ')}
    }
  }
  workgroupBarrier();
  if (tx >= 8u) {
    let c0 = (tx - 8u) * 4u;
    ${shArr}[c0 * 16u + tm4] = vec4<${shType}>(${shType}(y_0.x), ${shType}(y_1.x), ${shType}(y_2.x), ${shType}(y_3.x));
    ${shArr}[(c0 + 1u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.y), ${shType}(y_1.y), ${shType}(y_2.y), ${shType}(y_3.y));
    ${shArr}[(c0 + 2u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.z), ${shType}(y_1.z), ${shType}(y_2.z), ${shType}(y_3.z));
    ${shArr}[(c0 + 3u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.w), ${shType}(y_1.w), ${shType}(y_2.w), ${shType}(y_3.w));
  }
  workgroupBarrier();
  if (mValid) {
    if (n0 < ${aCols}u) {
      let cBase0 = (n0 / 2u) + 32u + cSub;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `c[(cBase0 + ${k * 4}u) * p.sC0 + mPad] = ${t}(${shArr}[(cSub + ${k * 4}u) * 16u + r4][comp]);`).join('\n      ')}
    } else {
      let cBase0 = ((n0 - ${aCols}u) / 2u) + 32u + cSub;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `bT[(cBase0 + ${k * 4}u) * p.sC0 + mPad] = ${t}(${shArr}[(cSub + ${k * 4}u) * 16u + r4][comp]);`).join('\n      ')}
    }
  }` : `${hasB ? `let b0c = n0 + tx * 4u;
  let bVal0 = vec4<f32>(bias[b0c], bias[b0c + 1u], bias[b0c + 2u], bias[b0c + 3u]);
  let bVal1 = vec4<f32>(bias[b0c + 64u], bias[b0c + 65u], bias[b0c + 66u], bias[b0c + 67u]);
  ` : ''}let y_0 = (acc_0_0 * p.alpha${hasB ? ' + bVal0' : ''}) * ${g4(hasB ? 'acc_0_1 * p.alpha + bVal1' : 'acc_0_1 * p.alpha')};
  let y_1 = (acc_1_0 * p.alpha${hasB ? ' + bVal0' : ''}) * ${g4(hasB ? 'acc_1_1 * p.alpha + bVal1' : 'acc_1_1 * p.alpha')};
  let y_2 = (acc_2_0 * p.alpha${hasB ? ' + bVal0' : ''}) * ${g4(hasB ? 'acc_2_1 * p.alpha + bVal1' : 'acc_2_1 * p.alpha')};
  let y_3 = (acc_3_0 * p.alpha${hasB ? ' + bVal0' : ''}) * ${g4(hasB ? 'acc_3_1 * p.alpha + bVal1' : 'acc_3_1 * p.alpha')};
  if (tx < 8u) {
    let c0 = tx * 4u;
    ${shArr}[c0 * 16u + tm4] = vec4<${shType}>(${shType}(y_0.x), ${shType}(y_1.x), ${shType}(y_2.x), ${shType}(y_3.x));
    ${shArr}[(c0 + 1u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.y), ${shType}(y_1.y), ${shType}(y_2.y), ${shType}(y_3.y));
    ${shArr}[(c0 + 2u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.z), ${shType}(y_1.z), ${shType}(y_2.z), ${shType}(y_3.z));
    ${shArr}[(c0 + 3u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.w), ${shType}(y_1.w), ${shType}(y_2.w), ${shType}(y_3.w));
  }
  workgroupBarrier();
  let mLocal = li % 64u;
  let cSub = li / 64u;
  let m = m0 + mLocal;
  let mValid = inBatch && (m < p.m) && (n0 < ${abCols}u);
  let mg = m + p.offC; let mPad = select(mg, (mg / p.sCn) * p.sCm + (mg % p.sCn), p.sCm != p.sCn);
  let r4 = mLocal / 4u;
  let comp = mLocal % 4u;
  if (mValid) {
    if (n0 < ${aCols}u) {
      let cBase0 = (n0 / 2u) + cSub;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `c[(cBase0 + ${k * 4}u) * p.sC0 + mPad] = ${t}(${shArr}[(cSub + ${k * 4}u) * 16u + r4][comp]);`).join('\n      ')}
    } else {
      let cBase0 = ((n0 - ${aCols}u) / 2u) + cSub;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `bT[(cBase0 + ${k * 4}u) * p.sC0 + mPad] = ${t}(${shArr}[(cSub + ${k * 4}u) * 16u + r4][comp]);`).join('\n      ')}
    }
  }
  workgroupBarrier();
  if (tx >= 8u) {
    let c0 = (tx - 8u) * 4u;
    ${shArr}[c0 * 16u + tm4] = vec4<${shType}>(${shType}(y_0.x), ${shType}(y_1.x), ${shType}(y_2.x), ${shType}(y_3.x));
    ${shArr}[(c0 + 1u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.y), ${shType}(y_1.y), ${shType}(y_2.y), ${shType}(y_3.y));
    ${shArr}[(c0 + 2u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.z), ${shType}(y_1.z), ${shType}(y_2.z), ${shType}(y_3.z));
    ${shArr}[(c0 + 3u) * 16u + tm4] = vec4<${shType}>(${shType}(y_0.w), ${shType}(y_1.w), ${shType}(y_2.w), ${shType}(y_3.w));
  }
  workgroupBarrier();
  if (mValid) {
    if (n0 < ${aCols}u) {
      let cBase0 = (n0 / 2u) + 32u + cSub;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `c[(cBase0 + ${k * 4}u) * p.sC0 + mPad] = ${t}(${shArr}[(cSub + ${k * 4}u) * 16u + r4][comp]);`).join('\n      ')}
    } else {
      let cBase0 = ((n0 - ${aCols}u) / 2u) + 32u + cSub;
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => `bT[(cBase0 + ${k * 4}u) * p.sC0 + mPad] = ${t}(${shArr}[(cSub + ${k * 4}u) * 16u + r4][comp]);`).join('\n      ')}
    }
  }
  if (inBatch && n0 >= ${abCols}u) {
    let nColOff4 = (n0 - ${abCols}u) / 4u + tx;
    ${[0, 1, 2, 3].map((i) => `{
      let mRow = m0 + tm + ${i}u;
      if (mRow < p.m) {
        let g0 = ${g4(hasB ? `acc_${i}_0 * p.alpha + bVal0` : `acc_${i}_0 * p.alpha`)};
        let g1 = ${g4(hasB ? `acc_${i}_1 * p.alpha + bVal1` : `acc_${i}_1 * p.alpha`)};
        let mOut = select(mRow, (mRow % p.pad0) * p.pad0 + (mRow / p.pad0), p.pad0 != 0u);
        let base4 = mOut * ${P4}u + nColOff4;
        if (nColOff4 < ${P4}u) { gz[base4] = ${f16Out ? 'vec2<u32>(bitcast<u32>(vec2<f16>(g0.xy)), bitcast<u32>(vec2<f16>(g0.zw)))' : 'g0'}; }
        if (nColOff4 + 16u < ${P4}u) { gz[base4 + 16u] = ${f16Out ? 'vec2<u32>(bitcast<u32>(vec2<f16>(g1.xy)), bitcast<u32>(vec2<f16>(g1.zw)))' : 'g1'}; }
      }
    }`).join('\n    ')}
  }`),
          blockBody: (pIdx) => `if (n0 < ${abCols}u) {
      let rr = li % 32u;
      let cSub = li / 32u;
      let rLocal = ${pIdx * 32}u + rr;
      let m = m0 + rLocal;
      if (m < p.m) {
        ${inLn ? (this.submat8 ? `let mean = lnStat[rLocal * 2u];
        let inv = lnStat[rLocal * 2u + 1u];` : `let mean = f32(scratch[rLocal * 34u + 32u]);
        let inv = f32(scratch[rLocal * 34u + 33u]);`) : ''}
        let mg = m + p.offC; let mPad = select(mg, (mg / p.sCn) * p.sCm + (mg % p.sCn), p.sCm != p.sCn);
        let s8 = 8u * p.sC0;
        if (n0 < ${aCols}u) {
          let c0 = ((n0 / 2u) + cSub) * p.sC0 + mPad;
          ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => inLn
            ? `{
            let vp = (f32(scratch[(cSub + ${k * 8}u) * 34u + rr]) - mean * bias[n0 + cSub + ${k * 8}u]) * inv;
            let vg = (f32(scratch[(cSub + ${k * 8 + 64}u) * 34u + rr]) - mean * bias[n0 + cSub + ${k * 8 + 64}u]) * inv;
            c[c0 + ${k}u * s8] = ${t}(vp * ${g1('vg')});
          }`
            : (hasB
              ? `{
            let vp = f32(scratch[(cSub + ${k * 8}u) * 34u + rr]) + bias[n0 + cSub + ${k * 8}u];
            let vg = f32(scratch[(cSub + ${k * 8 + 64}u) * 34u + rr]) + bias[n0 + cSub + ${k * 8 + 64}u];
            c[c0 + ${k}u * s8] = ${t}(vp * ${g1('vg')});
          }`
              : `c[c0 + ${k}u * s8] = ${t}(f32(scratch[(cSub + ${k * 8}u) * 34u + rr]) * ${g1(`f32(scratch[(cSub + ${k * 8 + 64}u) * 34u + rr])`)});`)).join('\n          ')}
        } else {
          let c0 = (((n0 - ${aCols}u) / 2u) + cSub) * p.sC0 + mPad;
          ${[0, 1, 2, 3, 4, 5, 6, 7].map((k) => inLn
            ? `{
            let vp = (f32(scratch[(cSub + ${k * 8}u) * 34u + rr]) - mean * bias[n0 + cSub + ${k * 8}u]) * inv;
            let vg = (f32(scratch[(cSub + ${k * 8 + 64}u) * 34u + rr]) - mean * bias[n0 + cSub + ${k * 8 + 64}u]) * inv;
            bT[c0 + ${k}u * s8] = ${t}(vp * ${g1('vg')});
          }`
            : (hasB
              ? `{
            let vp = f32(scratch[(cSub + ${k * 8}u) * 34u + rr]) + bias[n0 + cSub + ${k * 8}u];
            let vg = f32(scratch[(cSub + ${k * 8 + 64}u) * 34u + rr]) + bias[n0 + cSub + ${k * 8 + 64}u];
            bT[c0 + ${k}u * s8] = ${t}(vp * ${g1('vg')});
          }`
              : `bT[c0 + ${k}u * s8] = ${t}(f32(scratch[(cSub + ${k * 8}u) * 34u + rr]) * ${g1(`f32(scratch[(cSub + ${k * 8 + 64}u) * 34u + rr])`)});`)).join('\n          ')}
        }
      }
    } else {
      let rE = li / 32u;
      let c4 = li % 32u;
      ${inLn ? `let nCol = n0 + c4 * 4u;
      let wSum4 = vec4<f32>(bias[nCol], bias[nCol + 1u], bias[nCol + 2u], bias[nCol + 3u]);` : (hasB ? `let nCol = n0 + c4 * 4u;
      let b4 = vec4<f32>(bias[nCol], bias[nCol + 1u], bias[nCol + 2u], bias[nCol + 3u]);` : '')}
      let nColOff4 = (n0 - ${abCols}u) / 4u + c4;
      if (nColOff4 < ${P4}u) {
      ${[0, 1, 2, 3].map((s) => `{
        let rLocal = ${pIdx * 32 + s * 8}u + rE;
        let m = m0 + rLocal;
        if (m < p.m) {
          let sb = (rE + ${s * 8}u) * 136u + c4 * 4u;
          let raw4 = vec4<f32>(f32(scratch[sb]), f32(scratch[sb + 1u]), f32(scratch[sb + 2u]), f32(scratch[sb + 3u]));
          ${inLn ? (this.submat8 ? `let vg4 = (raw4 - lnStat[rLocal * 2u] * wSum4) * lnStat[rLocal * 2u + 1u];` : `let scIdx = (rLocal / 4u) * 136u + 128u + (rLocal % 4u) * 2u;
          let vg4 = (raw4 - f32(scratch[scIdx]) * wSum4) * f32(scratch[scIdx + 1u]);`) : (hasB ? 'let vg4 = raw4 + b4;' : 'let vg4 = raw4;')}
          let g = ${g4('vg4')};
          let mOut = select(m, (m % p.pad0) * p.pad0 + (m / p.pad0), p.pad0 != 0u);
          let at4 = mOut * ${P4}u + nColOff4;
          gz[at4] = ${f16Out ? 'vec2<u32>(bitcast<u32>(vec2<f16>(g.xy)), bitcast<u32>(vec2<f16>(g.zw)))' : 'g'};
        }
      }`).join('\n      ')}
      }
    }`,
        },
        label: label ?? `triProjG ${rows}x${outN}x${P}`,
      });
    }
    const projF16 = outF16 && this.hasF16;
    const pt = projF16 ? 'f16' : 'f32';
    const cast = projF16 ? 'f16' : '';
    return this.gemm({
      m: rows, n: outN, k: P, a: x, b: w, c: proj, bias: hasB ? bias : undefined, noSmall: true, aF16, cF16: projF16,
      A: { off: 0, m: P, k: 1 }, B: { off: 0, n: P, k: 1 }, C: { off: 0, m: aCols, n: 1 },
      pair: {
        key: `triprojg-${T}-${P}${gateTag}${biasTag}${projF16 ? '-h' : ''}`,
        buffers: [gz],
        decls: `@group(0) @binding(5) var<storage, read_write> gz: array<${pt}>;`,
        body: `fn pairOutCol(m: u32, n0: u32, col: u32, v0: f32, v1: f32) {
  let u0 = v0${hasB ? ' + bias[n0 + col]' : ''};
  let u1 = v1${hasB ? ' + bias[n0 + 64u + col]' : ''};
  if (n0 < ${abCols}u) {
    c[m * ${aCols}u + (n0 / 2u) + col] = ${cast}(u0 * ${g1('u1')});
  } else {
    let base0 = m * ${P}u + (n0 - ${abCols}u) + col;
    if ((n0 - ${abCols}u) + col < ${P}u) { gz[base0] = ${cast}(${g1('u0')}); }
    if ((n0 - ${abCols}u) + col + 64u < ${P}u) { gz[base0 + 64u] = ${cast}(${g1('u1')}); }
  }
}
fn pairOut(m: u32, n0: u32, tn0: u32, r0: vec4<f32>, r1: vec4<f32>) {
  ${hasB ? `let b0c = n0 + tn0;
  let u0 = r0 + vec4<f32>(bias[b0c], bias[b0c + 1u], bias[b0c + 2u], bias[b0c + 3u]);
  let u1 = r1 + vec4<f32>(bias[b0c + 64u], bias[b0c + 65u], bias[b0c + 66u], bias[b0c + 67u]);` : 'let u0 = r0;\n  let u1 = r1;'}
  if (n0 < ${abCols}u) {
    let y = u0 * ${g4('u1')};
    let base = m * ${aCols}u + (n0 / 2u) + tn0;
    c[base] = ${cast}(y.x); c[base + 1u] = ${cast}(y.y); c[base + 2u] = ${cast}(y.z); c[base + 3u] = ${cast}(y.w);
  } else {
    let g0 = ${g4('u0')};
    let g1 = ${g4('u1')};
    let c0 = (n0 - ${abCols}u) + tn0;
    let base0 = m * ${P}u + c0;
    if (c0 < ${P}u) { gz[base0] = ${cast}(g0.x); gz[base0 + 1u] = ${cast}(g0.y); gz[base0 + 2u] = ${cast}(g0.z); gz[base0 + 3u] = ${cast}(g0.w); }
    if (c0 + 64u < ${P}u) { gz[base0 + 64u] = ${cast}(g1.x); gz[base0 + 65u] = ${cast}(g1.y); gz[base0 + 66u] = ${cast}(g1.z); gz[base0 + 67u] = ${cast}(g1.w); }
  }
}`,
      },
      label: label ?? `triProjG ${rows}x${outN}x${P}`,
    });
  }

  /** Row norm (`type` 'rms' | 'ln'); `x === y` runs in place; optional `adaln: { gb, off?, stride? }` fuses modulation. */
  norm({ type, x, y, rows, width, w, b, adaln, copyXTo = null, preNorm: preNormOpt = false, dual = false, inF16 = false, outF16 = false, transposeN = 0, xStride = width, yStride = width, xOff = 0, yOff = 0, eps = 1e-5 }) {
    const u = new Uint32Array(12);
    const f = new Float32Array(u.buffer);
    u.set([rows, width, xStride, yStride, xOff, yOff, w ? (dual ? 2 : 1) : 0, b ? 1 : 0]);
    f[8] = eps;
    u[9] = adaln?.off ?? 0;
    u[10] = adaln?.stride ?? 2 * width;
    u[11] = transposeN;
    const inPlace = x === y;
    const hasAdaln = Boolean(adaln);
    const postNorm = Boolean(adaln?.postNorm);
    const preNorm = Boolean(adaln?.preNorm || preNormOpt);
    const copyX = Boolean(copyXTo && postNorm);
    const specWidth = width % 128 === 0 && width <= 1024 ? width : 0;
    const f16In = inF16 && !inPlace && specWidth > 0 && this.hasF16;
    const f16Out = outF16 && !inPlace && specWidth > 0 && this.hasF16;
    const groups = specWidth > 0 ? Math.ceil(rows / 4) : rows;
    const hasW = Boolean(w);
    const hasB = Boolean(b);
    const transpose = transposeN > 0 && !dual;
    const needW = specWidth === 0 || hasW || postNorm || preNorm;
    const needB = specWidth === 0 || hasB;
    const key = `norm-${type}-${specWidth}${inPlace ? '-ip' : ''}${f16In ? '-ih' : ''}${f16Out ? '-h' : ''}${dual ? '-d' : ''}${hasW ? '-w' : ''}${hasB ? '-b' : ''}${transpose ? '-tr' : ''}${hasAdaln ? `-ada${postNorm ? '-post' : ''}` : ''}${preNorm ? '-pre' : ''}${copyX ? '-cx' : ''}`;
    return this.step(key, normSource(type === 'rms', inPlace, specWidth, hasAdaln, postNorm, preNorm, f16Out, copyX, dual, hasW, hasB, transpose, f16In), groups,
      [inPlace ? null : x, y, needW ? (w ?? this.dummy) : null, needB ? (b ?? this.dummy) : null, ...(hasAdaln ? [adaln.gb] : []), ...(copyX ? [copyXTo] : [])], u,
      `${type}${dual ? '2' : ''}${hasAdaln ? `+ada${postNorm ? '+n' : ''}` : ''}${preNorm ? '+p' : ''} ${rows}x${width}`);
  }

  /** Fused pair RMSNorm(P) + linear projection to `H` attention bias heads (`[H, nn]`), optionally for 2 consecutive layers (`bias2`), `zInitAda`, or `outZc`. */
  pairToBias({ z, wBias, bias, bias2 = null, zInitAda = null, outZc = null, zF16 = false, biasF16 = null, rows, nn, P = 384, H = 12, dist = { min: 0.1, max: 3.0, dim: 30 }, r0 = 0, eps = 1e-5 }) {
    const half = wBias.half === true;
    const dual = Boolean(bias2);
    const hasZInitAda = Boolean(zInitAda);
    const hasOutZc = Boolean(outZc);
    const zcF16 = Boolean(outZc?.f16 && this.hasF16);
    const f16Z = Boolean(zF16 && this.hasF16);
    const bF16 = typeof biasF16 === 'boolean'
      ? (biasF16 && this.hasF16)
      : Boolean(half && this.hasSubgroupMatrix && this.hasF16 && nn <= 512 * 512);
    const useSubmat = half && f16Z && this.hasSubgroupMatrix && !hasZInitAda && !hasOutZc && P % 16 === 0 && H <= 16;
    const groups = Math.ceil(rows / (useSubmat ? 64 : 32));
    const u = new Uint32Array(8);
    const f = new Float32Array(u.buffer);
    u[0] = rows;
    u[1] = nn;
    u[2] = r0;
    f[3] = P * eps;
    u[4] = zInitAda?.n ?? 0;
    u[5] = zInitAda?.seqStride ?? 0;
    const distKey = hasZInitAda ? `-${dist.min}-${dist.max}-${dist.dim}` : '';
    return this.step(
      `pair-to-bias-p${P}-h${H}${useSubmat ? `-sm${this.submat8 ? '8' : ''}` : ''}${half ? '-hf' : ''}${f16Z ? '-z16' : ''}${bF16 ? '-b16' : ''}${dual ? '-d' : ''}${hasZInitAda ? `-za${distKey}` : ''}${hasOutZc ? `-zc${zcF16 ? '16' : ''}` : ''}`,
      useSubmat
        ? pairToBiasSubmatSource(dual, f16Z, bF16, this.submat8, P, H)
        : pairToBiasSource(half, dual, hasZInitAda, hasOutZc, zcF16, f16Z, bF16, P, H, dist),
      groups,
      [
        z,
        wBias,
        bias,
        ...(dual ? [bias2] : []),
        ...(hasZInitAda ? [zInitAda.wLnBins, zInitAda.gb, zInitAda.zStatic, zInitAda.seqF] : []),
        ...(hasOutZc ? [outZc.wZc, outZc.zc] : []),
      ],
      u,
      'pairToBias',
    );
  }

  softmax({ l, rows, len, bias, scale = 1, lF16 = false }) {
    const hasBias = Boolean(bias);
    const hasScale = scale !== 1;
    const f16L = Boolean(lF16 && this.hasF16);
    const K = len <= 128 ? 4 : (len <= 256 ? 8 : (len <= 512 ? 16 : 0));
    const u = new Uint32Array(4);
    const f = new Float32Array(u.buffer);
    u.set([rows, len, hasBias ? 1 : 0]);
    f[3] = scale;
    const key = `softmax-${K}${hasBias ? '-b' : ''}${hasScale ? '-s' : ''}${f16L ? '-h' : ''}`;
    return this.step(key, softmaxSource(K, hasBias, hasScale, f16L), Math.ceil(rows / 4), [l, ...(hasBias ? [bias] : [])], u, `softmax ${rows}x${len}`);
  }

  /** Coalesced 16x16 tiled gate + transpose for triangle multiplication (`proj -> aT, bT [T, n, n]`). */
  triGate({ proj, aT, bT, n, incoming, preGated = false, T = 256, gate = 'sigmoid' }) {
    const tilesI = Math.ceil(n / 16);
    const tilesC = Math.ceil(T / 16);
    const groups = n * tilesI * tilesC;
    const u = new Uint32Array([n, tilesI, groups, 0]);
    const label = `${incoming ? 'tri-gate-in' : 'tri-gate-out'}-${T}${preGated ? '-pre' : ''}${gate === 'silu' ? '-silu' : ''}`;
    return this.step(label, triGateSource(incoming, preGated, T, gate), groups, [proj, aT, bT], u, label);
  }

  /** Fused `[T, nn] -> [rows, T]` coalesced transpose + LayerNorm(width=T) for triangle output. */
  transposeLnOut({ x, y, rows, nn, w, b = null, T = 256, inF16 = false, outF16 = false, r0 = 0, eps = 1e-5 }) {
    const maxWgStorage = this.device.limits?.maxComputeWorkgroupStorageSize ?? 16384;
    const r32Bytes = this.subgroups.mode === 'fixed'
      ? (256 / this.subgroups.size) * 4
      : (this.subgroups.mode === 'shared' ? 256 * 4 : 0);
    const fast = T % 128 === 0 && T <= 512 && 16 * (T + 2) * 4 + r32Bytes <= maxWgStorage;
    if (fast && r0 % 4 !== 0) throw new Error(`transposeLnOut: r0=${r0} is not a multiple of 4 - it reads x four pair rows a word`);
    const f16In = inF16 && this.hasF16;
    const f16Out = outF16 && this.hasF16;
    const hasB = Boolean(b);
    const groups = fast ? Math.ceil(rows / 16) : Math.ceil(rows / 4);
    const u = new Uint32Array(4);
    const f = new Float32Array(u.buffer);
    u[0] = rows;
    u[1] = fast ? Math.ceil(nn / 4) : nn;
    u[2] = r0;
    f[3] = eps;
    return this.step(
      `tri-ln-out-${T}${fast ? '' : '-slow'}${f16In ? '-i16' : ''}${f16Out ? '-h' : ''}${hasB ? '-b' : ''}`,
      transposeLnOutSource(f16Out, f16In, hasB, T, fast),
      groups,
      [x, y, w, ...(hasB ? [b] : [])],
      u,
      `triLnOut ${rows}x${T}`,
    );
  }

  /** Fused `z[a, j, :] = (zIn ?? z)[a, j, :] + combine(pp[j, :P], pp[a, P:])` + optional `zc = LayerNorm_w(z)` (width=P). */
  pairWriteLnIn({ z, zIn = null, pp, zc = null, w = null, rows, n, P = 384, pairWrite = 'hadamard', outF16 = false, splitPp = false, r0 = 0, eps = 1e-5 }) {
    const f16Out = outF16 && this.hasF16;
    const separateZIn = Boolean(zIn && zIn !== z);
    const noLn = !zc;
    const splits = typeof splitPp === 'number' ? splitPp : (splitPp ? 4 : 0);
    const u = new Uint32Array(4);
    const f = new Float32Array(u.buffer);
    u[0] = rows;
    u[1] = n;
    u[2] = r0;
    f[3] = eps;
    return this.step(
      `pair-write-ln-in-${P}-${pairWrite}${f16Out ? '-h' : ''}${separateZIn ? '-zin' : ''}${splits ? `-sp${splits === 4 ? '' : splits}` : ''}${noLn ? '-noln' : ''}`,
      pairWriteLnInSource(f16Out, separateZIn, splits, noLn, P, pairWrite),
      Math.ceil(rows / 8),
      [z, splits > 0 ? this.splitBuf : pp, ...(noLn ? [] : [zc, w]), ...(separateZIn ? [zIn] : [])],
      u,
      `pairWriteLnIn ${rows}x${P}`,
    );
  }

  /**
   * Add CA distance-bin weights onto `zStatic` into `zOut` (width = P).
   */
  zInitBinAdd({ zStatic, wLnBins, seqF, zOut, rows, n, seqStride, P = 384, dist = { min: 0.1, max: 3.0, dim: 30 }, r0 = 0, zF16 = false }) {
    const f16Z = Boolean(zF16 && this.hasF16);
    const u = new Uint32Array([rows, r0, n, seqStride]);
    return this.step(
      `z-init-bin-add-p${P}-${dist.min}-${dist.max}-${dist.dim}${f16Z ? '-z16' : ''}`,
      zInitBinAddSource(f16Z, P, dist),
      Math.ceil(rows / 4),
      [zStatic, wLnBins, seqF, zOut],
      u,
      `zInitBinAdd ${rows}x${P}`,
    );
  }

  /**
   * Fused Trunk readout heads (`ca_linear` `[n, 3]` + `local_latents_linear` `[n, latentDim]`).
   */
  headFast({ s, wLin, out, n, D = 768, latentDim = 32, eps = 1e-5 }) {
    if (!Number.isInteger(latentDim) || latentDim < 1) {
      throw new Error(`headFast: invalid latentDim ${latentDim}`);
    }
    const half = wLin.half === true;
    const u = new Uint32Array(4);
    const f = new Float32Array(u.buffer);
    u[0] = n;
    f[1] = D * eps;
    return this.step(
      `head-fast-d${D}-${latentDim}${half ? '-h' : ''}`,
      headFastSource(half, latentDim, D),
      Math.ceil(n / 16),
      [s, wLin, out],
      u,
      'headFast',
    );
  }

  /** Elementwise op; `bindings` = [{buffer, write?, type?}], `uints`/`floats` up to 16 each. */
  map(name, count, bindings, body, uints = [], floats = []) {
    const u = new Uint32Array(36);
    const f = new Float32Array(u.buffer);
    u[0] = count;
    u.set(uints, 4);
    f.set(floats, 20);
    const used = bindings.map((_, k) => new RegExp(`\\bb${k}\\b`).test(body));
    const source = mapSource(bindings.map((b, k) => (used[k] ? { type: b.type, write: b.write } : null)), body);
    return this.step(`map:${name}:${hashText(source)}`, source, Math.ceil(count / 256),
      bindings.map((b, k) => (used[k] ? b.buffer : null)), u, name);
  }

  /** Flatten steps/programs into one replayable program. */
  program(steps) {
    const flat = steps.flat(Infinity).flatMap((s) => (s.steps ? s.steps : [s]));
    return {
      steps: flat,
      run(pass) {
        for (const s of flat) {
          pass.setPipeline(s.pipeline);
          pass.setBindGroup(0, s.bindGroup);
          pass.dispatchWorkgroups(s.x, s.y);
        }
      },
    };
  }

  /**
   * One command buffer per program (`copy` appended to the last). macOS kills a command buffer that runs for
   * seconds ("Caused GPU Hang Error", device lost), and a whole trunk step in one buffer took 2.8 s (none) to 13.6 s
   * (high thinking, n=280); callers record programs small enough (trunk: a few layers each) and they still go to
   * the queue in one submit, in order.
   */
  encodePrograms(programs, copy = null) {
    const list = [programs].flat(Infinity);
    return list.map((p, k) => {
      const encoder = this.device.createCommandEncoder({ label: 'rfd4p' });
      const pass = encoder.beginComputePass({ label: 'rfd4p' });
      p.run(pass);
      pass.end();
      if (copy && k === list.length - 1) copy(encoder);
      return encoder.finish();
    });
  }

  /** Encode and submit programs. */
  run(...programs) {
    this.device.queue.submit(this.encodePrograms(programs));
  }

  /** Per-dispatch GPU timing (diagnostic): returns Map(label -> {ms, calls}). Needs 'timestamp-query'. */
  async profile(program, into = new Map()) {
    const steps = [program].flat(Infinity).flatMap((p) => p.steps);
    const query = this.device.createQuerySet({ type: 'timestamp', count: 2 * steps.length });
    const resolve = this.device.createBuffer({ size: 16 * steps.length, usage: 0x200 | COPY_SRC });
    const encoder = this.device.createCommandEncoder();
    steps.forEach((s, at) => {
      const pass = encoder.beginComputePass({ timestampWrites: { querySet: query, beginningOfPassWriteIndex: 2 * at, endOfPassWriteIndex: 2 * at + 1 } });
      pass.setPipeline(s.pipeline);
      pass.setBindGroup(0, s.bindGroup);
      pass.dispatchWorkgroups(s.x, s.y);
      pass.end();
    });
    encoder.resolveQuerySet(query, 0, 2 * steps.length, resolve, 0);
    this.device.queue.submit([encoder.finish()]);
    const words = new BigUint64Array((await this.read(resolve, 4 * steps.length, 0, Uint32Array)).buffer);
    steps.forEach((s, at) => {
      const row = into.get(s.label) ?? { ms: 0, calls: 0 };
      row.ms += Number(words[2 * at + 1] - words[2 * at]) / 1e6;
      row.calls += 1;
      into.set(s.label, row);
    });
    query.destroy();
    resolve.destroy();
    return into;
  }

  async read(buffer, floats = buffer.floats, offsetFloats = 0, Type = Float32Array) {
    const size = Math.max(floats * 4, 4);
    let staging = this.staging;
    if (!staging || staging.size < size) {
      if (staging) staging.destroy();
      staging = this.device.createBuffer({ label: 'rfd4p.staging', size: Math.ceil(size / 4096) * 4096, usage: MAP_READ | COPY_DST });
      this.staging = staging;
    }
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, offsetFloats * 4, staging, 0, floats * 4);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(MAP_READ, 0, size);
    const out = new Type(staging.getMappedRange(0, size).slice(0, floats * 4));
    staging.unmap();
    return out;
  }

  /** Encode programs + staging copy in a single submit and return the readback array. */
  async runAndRead(programs, buffer, floats = buffer.floats, offsetFloats = 0, Type = Float32Array) {
    const size = Math.max(floats * 4, 4);
    let staging = this.staging;
    if (!staging || staging.size < size) {
      if (staging) staging.destroy();
      staging = this.device.createBuffer({ label: 'rfd4p.staging', size: Math.ceil(size / 4096) * 4096, usage: MAP_READ | COPY_DST });
      this.staging = staging;
    }
    const copy = (encoder) => encoder.copyBufferToBuffer(buffer, offsetFloats * 4, staging, 0, floats * 4);
    const buffers = this.encodePrograms(programs, copy);
    if (!buffers.length) {
      const encoder = this.device.createCommandEncoder({ label: 'rfd4p' });
      copy(encoder);
      buffers.push(encoder.finish());
    }
    this.device.queue.submit(buffers);
    await staging.mapAsync(MAP_READ, 0, size);
    const out = new Type(staging.getMappedRange(0, size).slice(0, floats * 4));
    staging.unmap();
    return out;
  }

  /** Free activations and uniforms (recorded programs become invalid); keep weights. */
  releaseActivations() {
    for (const b of this.activations) b.destroy();
    for (const b of this.uniforms) b.destroy();
    this.activations = [];
    this.uniforms = [];
    this.activationBytes = 0;
    this.splitBuf = null;
    this.lnStatsBuf = null;
    this.swigluBuf = null;
  }

  destroy() {
    this.releaseActivations();
    if (this.staging) {
      this.staging.destroy();
      this.staging = null;
    }
    for (const b of this.weights) b.destroy();
    this.weights = [];
    this.weightBytes = 0;
    this.dummy.destroy();
  }
}
