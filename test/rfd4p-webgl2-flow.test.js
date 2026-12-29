import test from 'node:test';
import assert from 'node:assert/strict';

import { noiseSchedule, scheduleTsrSafe, simulationStep, tsrRatio } from '../shared/rfd4p/flow.js';
import { Rfd4pModelGL } from '../webgl/rfd4p/model.js';

function makeTensor(shape, fill = 0.05) {
  const len = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(len);
  for (let i = 0; i < len; i += 1) data[i] = ((i % 7) - 3) * fill + 0.02;
  return { data, shape };
}

function makeMockGLContext() {
  const calls = [];
  const mkTensor = (size, half = false, data = null) => ({
    size,
    half,
    data: data ? Float32Array.from(data) : new Float32Array(size),
    freed: false,
    free() { this.freed = true; },
  });
  return {
    calls,
    upload(data, opts = {}) {
      const t = mkTensor(data.length, opts.half ?? false, data);
      calls.push({ op: 'upload', size: data.length, data: Float32Array.from(data), opts });
      return t;
    },
    tensor(size, half = false) {
      return mkTensor(size, half);
    },
    kernel(name, glsl, out, opts = {}) {
      calls.push({ op: 'kernel', name, glsl, out, inputs: opts.inputs ?? {}, ints: opts.ints ?? {}, floats: opts.floats ?? {} });
      return out;
    },
    elementwise(name, expr, size, opts = {}) {
      const out = mkTensor(size, opts.half ?? false);
      calls.push({ op: 'elementwise', name, expr, size, pre: opts.pre ?? '', out, inputs: opts.inputs ?? {}, ints: opts.ints ?? {}, floats: opts.floats ?? {} });
      return out;
    },
    read(t) { return Float32Array.from(t.data); },
    async readAsync(t) { return Float32Array.from(t.data); },
    async idle() {},
    destroy() {},
  };
}

function addTokenLayer(w, p, { D, C, P = 0, H = 2 }) {
  const add = (k, sh, f = 0.05) => { w[`${p}.${k}`] = makeTensor(sh, f); };
  for (const q of ['mhba.adaln', 'transition.adaln']) {
    add(`${q}.norm_cond.weight`, [C], 0.1);
    add(`${q}.to_gamma.0.weight`, [D, C]);
    add(`${q}.to_gamma.0.bias`, [D]);
    add(`${q}.to_beta.weight`, [D, C]);
  }
  add('mhba.mha.node_norm.weight', [D], 0.1);
  add('mhba.mha.to_qkv.weight', [3 * D, D]);
  add('mhba.mha.to_g.weight', [D, D]);
  add('mhba.mha.q_layer_norm.weight', [D], 0.1);
  add('mhba.mha.k_layer_norm.weight', [D], 0.1);
  if (P > 0) {
    add('mhba.mha.pair_norm.weight', [P], 0.1);
    add('mhba.mha.to_bias.weight', [H, P]);
  }
  add('mhba.mha.to_out_node.weight', [D, D]);
  add('mhba.scale_output.to_adaln_zero_gamma.0.weight', [D, C]);
  add('mhba.scale_output.to_adaln_zero_gamma.0.bias', [D]);
  add('transition.scale_output.to_adaln_zero_gamma.0.weight', [D, C]);
  add('transition.scale_output.to_adaln_zero_gamma.0.bias', [D]);
  add('transition.transition.swish_linear.0.weight', [8 * D, D]);
  add('transition.transition.linear_out.weight', [D, 4 * D]);
}

function addPairUpdate(w, p, { D, P, TRI, hidden = 2 * P }) {
  const add = (k, sh, f = 0.05) => { w[`${p}.${k}`] = makeTensor(sh, f); };
  add('layer_norm_in.weight', [D], 0.1);
  add('layer_norm_in.bias', [D]);
  add('linear_x.weight', [2 * P, D]);
  for (const d of ['tri_mult_out', 'tri_mult_in']) {
    add(`${d}.layer_norm_in.weight`, [P], 0.1);
    add(`${d}.layer_norm_out.weight`, [TRI], 0.1);
    for (const s of ['a_p', 'a_g', 'b_p', 'b_g']) add(`${d}.linear_${s}.weight`, [TRI, P]);
    add(`${d}.linear_z.weight`, [P, TRI]);
    add(`${d}.linear_g.weight`, [P, P]);
  }
  add('transition_out.layer_norm.weight', [P], 0.1);
  add('transition_out.layer_norm.bias', [P]);
  add('transition_out.linear_1.weight', [hidden, P]);
  add('transition_out.linear_1.bias', [hidden]);
  add('transition_out.linear_2.weight', [P, hidden]);
  add('transition_out.linear_2.bias', [P]);
}

function makeMiniTrunkWeights({ D = 8, P = 8, C = 8, PC = 8, TRI = 8, H = 2, nlayers = 2, hidden = 16 } = {}) {
  const w = {};
  const add = (k, sh, f = 0.05) => { w[k] = makeTensor(sh, f); };
  add('nn.cond_factory.linear_out.weight', [C, 8]);
  for (const k of [1, 2]) {
    add(`nn.transition_c_${k}.swish_linear.0.weight`, [4 * C, C]);
    add(`nn.transition_c_${k}.linear_out.weight`, [C, 2 * C]);
  }
  add('nn.init_repr_factory.linear_out.weight', [D, 8]);
  add('nn.pair_repr_builder.init_repr_factory.linear_out.weight', [P, 8]);
  add('nn.pair_repr_builder.init_repr_factory.ln_out.weight', [P], 0.1);
  add('nn.pair_repr_builder.cond_factory.linear_out.weight', [PC, 8]);
  add('nn.pair_repr_builder.cond_factory.ln_out.weight', [PC], 0.1);
  add('nn.pair_repr_builder.adaln.norm_cond.weight', [PC], 0.1);
  add('nn.pair_repr_builder.adaln.to_gamma.0.weight', [P, PC]);
  add('nn.pair_repr_builder.adaln.to_gamma.0.bias', [P]);
  add('nn.pair_repr_builder.adaln.to_beta.weight', [P, PC]);
  for (let l = 0; l < nlayers; l += 1) {
    addTokenLayer(w, `nn.transformer_layers.${l}`, { D, C, P, H });
    if (l < nlayers - 1 && l % 2 === 0) {
      addPairUpdate(w, `nn.pair_update_layers.${l}`, { D, P, TRI, hidden });
    }
  }
  add('nn.ca_linear.0.weight', [D], 0.1);
  add('nn.ca_linear.1.weight', [3, D]);
  add('nn.local_latents_linear.0.weight', [D], 0.1);
  add('nn.local_latents_linear.1.weight', [32, D]);
  add('nn.sequence_readout.0.weight', [D], 0.1);
  add('nn.sequence_readout.1.weight', [147, D]);
  return w;
}

test('flow: tsrRatio, scheduleTsrSafe, noiseSchedule, and simulationStep handle boundary and invalid inputs', () => {
  // tsrRatio at t=1 (0/0 -> NaN on base), sigma=0 (0*Inf -> NaN on base), real s2 overflow, and NaN propagation
  assert.equal(tsrRatio(1.0, 16.0, 3.0), 16.0);
  assert.equal(tsrRatio(1.0, 16.0, 0.0), 1.0);
  assert.equal(tsrRatio(1 - 1e-15, 4.0, 1e150), 4.0);
  assert.ok(Number.isNaN(tsrRatio(Number.NaN, 16.0, 3.0)));
  assert.ok(Number.isNaN(tsrRatio(1.0, Number.NaN, 3.0)));
  assert.ok(Number.isNaN(tsrRatio(1.0, 16.0, Number.NaN)));
  assert.ok(Number.isNaN(tsrRatio(0.0, 16.0, Number.POSITIVE_INFINITY)));

  // scheduleTsrSafe returns empty Float64Array(0) for nsteps=0 and throws RangeError for invalid nsteps
  const emptySched = scheduleTsrSafe({ mode: 'log', p: 2.0 }, 0);
  assert.ok(emptySched instanceof Float64Array && emptySched.length === 0);
  for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -1, 0.5]) {
    assert.throws(() => scheduleTsrSafe({ mode: 'uniform', p: 1.0 }, bad), RangeError);
  }

  // noiseSchedule with empty schedule, and exact un-clamped tsrRatio evaluation at ts in (1 - 1e-5, 1]
  assert.equal(noiseSchedule(new Float64Array(0), { mode: 'tan', p: 1, clamp_val: 10 }, { sampling_mode: 'vf_tsr', tsr_k: 4, tsr_sigma: 12 }).length, 0);
  const tsNear1 = new Float64Array([0.999995, 1.0, 1.0]);
  const g = noiseSchedule(tsNear1, { mode: '1/t', p: 1, clamp_val: null }, { sampling_mode: 'vf_tsr', tsr_k: 16, tsr_sigma: 1e-5 });
  assert.equal(g.length, 2);
  const baseV = 1 / (1 - 1e-5 + 1e-2);
  assert.equal(g[0], baseV / (tsrRatio(0.999995, 16, 1e-5) ** 2));
  assert.notEqual(g[0], baseV / (tsrRatio(1 - 1e-5, 16, 1e-5) ** 2));
  assert.equal(g[1], baseV / (16 ** 2));

  // simulationStep at t=1.0 with t_lim_ode=1.0 uses ODE limit (no 1e7 spike, no RNG draw)
  const noDrawRng = { randn() { throw new Error('unexpected rng.randn draw'); } };
  const x = new Float32Array([1.0, -0.5, 0.25]);
  const v = new Float32Array([0.2, 0.4, -0.1]);
  const dt = 0.01;
  const k = 16;
  const expectedX = Float32Array.from(x, (xi, i) => Math.fround(xi + (xi + (v[i] - xi) * k) * dt));
  const x1 = simulationStep({
    x,
    v,
    t: 1.0,
    dt,
    gt: 0.1,
    emit: new Uint8Array([1]),
    dim: 3,
    step: { sampling_mode: 'vf_tsr', tsr_k: k, tsr_sigma: 3, t_lim_ode: 1.0, t_lim_ode_below: 0.02, sc_scale_noise: 1 },
    rng: noDrawRng,
  });
  assert.deepEqual(Array.from(x), Array.from(expectedX));
  assert.ok(Array.from(x1).every(Number.isFinite), `expected finite x1 at t=1, got ${Array.from(x1)}`);

  // simulationStep at t=NaN must not draw from rng and must propagate NaN
  const xNan = new Float32Array([1.0, -0.5, 0.25]);
  const x1Nan = simulationStep({
    x: xNan,
    v,
    t: Number.NaN,
    dt,
    gt: 0.1,
    emit: new Uint8Array([1]),
    dim: 3,
    step: { sampling_mode: 'vf_tsr', tsr_k: k, tsr_sigma: 3, t_lim_ode: 0.95, t_lim_ode_below: 0.02, sc_scale_noise: 1 },
    rng: noDrawRng,
  });
  assert.ok(Array.from(xNan).every(Number.isNaN));
  assert.ok(Array.from(x1Nan).every(Number.isNaN));
});

test('WebGL2: _normFast disables packed output when dim % 8 !== 0', () => {
  const ctx = makeMockGLContext();
  const gl = new Rfd4pModelGL({}, { ctx });
  const jp = { jplanes: [0, 1, 2, 3].map(() => ctx.tensor(2 * 1 * 4)), n: 2, Jq: 1 };
  const out = gl._normFast(jp, 4, 4, true, null, null, 1e-5, 'packed');
  assert.notEqual(out.half, 'packed', 'dim=4 (%8!==0) must not emit packed norm output');
  assert.ok(!ctx.calls.some((c) => c.name?.startsWith('normapply1-pk')), 'must not invoke normapply1-pk when dim % 8 !== 0');
  out.free();
});

test('WebGL2: attention does not enter _attnFolded when usePairBias is true without pbPlanes', () => {
  const D = 16; const C = 8; const P = 8; const H = 2; const n = 4;
  const pfx = 'nn.transformer_layers.0';
  const w = {};
  addTokenLayer(w, pfx, { D, C, P, H });
  const ctx = makeMockGLContext();
  const gl = new Rfd4pModelGL(w, { ctx });
  const x = ctx.tensor(n * D);
  const pair = ctx.tensor(n * n * P);
  const mask = ctx.tensor(n);
  const out = gl.attention(x, pair, mask, n, D, P, H, true, true, 'rms_norm', `${pfx}.mhba.mha`, 1e-5, null, { fused: true });
  assert.ok(!ctx.calls.some((c) => c.name?.startsWith('qkfold') || c.name?.startsWith('attfold')), 'must not enter _attnFolded without pbPlanes');
  assert.ok(ctx.calls.some((c) => c.name === 'attlogits-b'), 'must fall back to pair-biased attlogits-b');
  out.free(); x.free(); pair.free(); mask.free();
});

test('WebGL2: triMul (noTriMM) and _triMatmul handle cH % 4 !== 0 without vec4/jplanes corruption', () => {
  // _triMatmul with cH=2: on base, TW % (2/4) === 4096 % 0.5 === 0 wrongly entered tri-gather4/jplanes
  {
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL({}, { ctx });
    const a = ctx.tensor(4 * 2);
    const b = ctx.tensor(4 * 2);
    const out = gl._triMatmul(a, b, 2, 2, true);
    assert.equal(out.jplanes, undefined, 'cH=2 must not produce jplanes');
    assert.ok(!ctx.calls.some((c) => c.name === 'tri-gather4'), 'cH=2 must not invoke tri-gather4');
    assert.ok(ctx.calls.some((c) => c.name === 'tri-gather'), 'cH=2 must fall back to tri-gather');
    out.free(); a.free(); b.free();
  }

  // triMul with noTriMM and cH=6 (%4 !== 0) must use scalar tri-s-out instead of vec4 tri2-out
  {
    const P = 8; const cH = 6; const n = 2;
    const w = {};
    addPairUpdate(w, 'pu', { D: 8, P, TRI: cH });
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL(w, { ctx });
    gl.noTriMM = true;
    const z = ctx.tensor(n * n * P);
    const pm = ctx.tensor(n * n);
    const out = gl.triMul(z, pm, n, P, cH, 'outgoing', 'pu.tri_mult_out');
    assert.ok(ctx.calls.some((c) => c.name === 'tri-s-out'), 'noTriMM with cH=6 must use scalar tri-s-out');
    assert.ok(!ctx.calls.some((c) => c.name === 'tri2-out'), 'noTriMM with cH=6 must not use vec4 tri2-out');
    out.free(); z.free(); pm.free();
  }
});

test('WebGL2: _toZPlanes includes P in kernel cache key', () => {
  const ctx = makeMockGLContext();
  const gl = new Rfd4pModelGL({}, { ctx });
  const z16 = ctx.tensor(4 * 16);
  const z32 = ctx.tensor(4 * 32);
  const p16 = gl._toZPlanes(z16, 4, 16);
  const p32 = gl._toZPlanes(z32, 4, 32);
  const names = ctx.calls.filter((c) => c.op === 'kernel').map((c) => c.name);
  assert.deepEqual(names, ['to-zplanes-16', 'to-zplanes-32']);
  p16.free(); p32.free(); z16.free(); z32.free();
});

test('WebGL2: _pairWrite and pairUpdate support P % 4 !== 0 via scalar fallback', () => {
  const P = 6; const n = 2;
  const ctx = makeMockGLContext();
  const gl = new Rfd4pModelGL({}, { ctx });
  const z = ctx.tensor(n * n * P);
  const pij = ctx.tensor(n * 2 * P);
  const pm = ctx.tensor(n * n);
  const out = gl._pairWrite({ n, P, z, pij, pm });
  assert.ok(ctx.calls.some((c) => c.name === 'pairwrite1'), 'P=6 must invoke scalar pairwrite1');
  assert.ok(!ctx.calls.some((c) => c.name === 'pairwrite4'), 'P=6 must not invoke vec4 pairwrite4');
  out.free(); z.free(); pij.free(); pm.free();
});

test('WebGL2: _pairDists validates offset/bounds, avoids NaN limits at dim<=2, and handles P % 4 !== 0', () => {
  const wName = 'nn.pair_repr_builder.init_repr_factory.linear_out.weight';
  const ctx = makeMockGLContext();
  const gl = new Rfd4pModelGL({ [wName]: makeTensor([6, 8]) }, { ctx });
  const zs = ctx.tensor(4 * 6);
  const m = ctx.tensor(2);
  const caNm = new Float32Array([0, 0, 0, 1, 0, 0]);

  // Negative, out-of-bounds offset, and invalid dim must throw RangeError
  assert.throws(() => gl._pairDists(zs, 2, 6, { offset: -1, dim: 3, min: 0.1, max: 3.0, caNm }, m, wName), RangeError);
  assert.throws(() => gl._pairDists(zs, 2, 6, { offset: 6, dim: 4, min: 0.1, max: 3.0, caNm }, m, wName), RangeError);
  assert.throws(() => gl._pairDists(zs, 2, 6, { offset: 0, dim: Number.NaN, min: 0.1, max: 3.0, caNm }, m, wName), RangeError);
  assert.throws(() => gl._pairDists(zs, 2, 6, { offset: 0, dim: 0, min: 0.1, max: 3.0, caNm }, m, wName), RangeError);
  assert.throws(() => gl._pairDists(zs, 2, 6, { offset: 0, dim: -2, min: 0.1, max: 3.0, caNm }, m, wName), RangeError);
  assert.throws(() => gl._pairDists(zs, 2, 6, { offset: 0, dim: 1.5, min: 0.1, max: 3.0, caNm }, m, wName), RangeError);

  // dim=2 must not divide by (dim - 2) === 0 (NaN limit), and P=6 must use scalar pairdist-s
  const out2 = gl._pairDists(zs, 2, 6, { offset: 0, dim: 2, min: 0.5, max: 2.5, caNm }, m, wName);
  const limUploads = ctx.calls.filter((c) => c.op === 'upload' && c.size === 1);
  assert.ok(limUploads.length >= 1, 'expected 1-element limits upload for dim=2');
  assert.equal(limUploads[limUploads.length - 1].data[0], 0.5, 'dim=2 limit must be pd.min without NaN');
  assert.ok(ctx.calls.some((c) => c.name === 'pairdist-s'), 'P=6 must invoke scalar pairdist-s');
  assert.ok(!ctx.calls.some((c) => c.name === 'pairdist'), 'P=6 must not invoke vec4 pairdist');
  out2.free();

  // dim=1 must succeed with uNL = 0 and finite limits upload
  const out1 = gl._pairDists(zs, 2, 6, { offset: 0, dim: 1, min: 0.5, max: 2.5, caNm }, m, wName);
  const lastCall = ctx.calls.filter((c) => c.name === 'pairdist-s').at(-1);
  assert.equal(lastCall.ints.uNL, 0);
  out1.free();

  zs.free(); m.free();
});

test('WebGL2: forwardTrunk disables zPlanes when incompatible flags (noPwView) or non-8-multiple TRI are set', async () => {
  const n = 64;
  const f = {
    seq: new Float32Array(n * 8),
    cond0: new Float32Array(n * 8),
    pair: new Float32Array(n * n * 8),
    pairCond: new Float32Array(8),
  };
  const mask = new Uint8Array(n).fill(1);

  // noPwView=true with n=64 (n*n=4096) crashed on base because zp stayed true and pairUpdate threw
  {
    const cfg = { token_dim: 8, pair_repr_dim: 8, dim_cond: 8, pair_cond_factory_dim: 8, tri_mult_c: 8, nheads: 2, nlayers: 2, update_pair_repr: true, update_pair_repr_every_n: 2 };
    const w = makeMiniTrunkWeights({ D: 8, P: 8, C: 8, PC: 8, TRI: 8, H: 2, nlayers: 2, hidden: 16 });
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL(w, { ctx });
    gl.noPwView = true;
    await gl.forwardTrunk(n, f, mask, cfg, 1);
    assert.ok(!ctx.calls.some((c) => c.name?.startsWith('to-zplanes')), 'noPwView=true must disable zPlanes');
  }

  // TRI=12 (%8 !== 0) with n=64 must also disable zPlanes
  {
    const cfg = { token_dim: 8, pair_repr_dim: 8, dim_cond: 8, pair_cond_factory_dim: 8, tri_mult_c: 12, nheads: 2, nlayers: 2, update_pair_repr: true, update_pair_repr_every_n: 2 };
    const w = makeMiniTrunkWeights({ D: 8, P: 8, C: 8, PC: 8, TRI: 12, H: 2, nlayers: 2, hidden: 16 });
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL(w, { ctx });
    await gl.forwardTrunk(n, f, mask, cfg, 1);
    assert.ok(!ctx.calls.some((c) => c.name?.startsWith('to-zplanes')), 'TRI=12 (%8!==0) must disable zPlanes');
  }
});
