/**
 * RFD4-Proteina flow-matching sampler, ported from upstream
 * `flow_matching/product_space_flow_matcher.py` and `flow_matching/rdn_flow_matcher.py`.
 *
 * Two modalities are integrated from t=0 (noise) to t=1 (data): `bb_ca` (CA coordinates, nm, 3
 * per token) and `local_latents` (32 per token). The network predicts the velocity `v` for both.
 *
 * Randomness goes through an injectable `rng` so a recorded PyTorch trajectory can be replayed:
 *   rng.randn(count) -> Float32Array of standard normals, in upstream's draw order.
 */

/** Released inference sampling arguments (`configs/generation/inference_base.yaml`). */
export const DEFAULT_SAMPLING = {
  nsteps: 60,
  bb_ca: {
    schedule: { mode: 'log', p: 2.0, tail_steps: 10, tail_step_multiplier: 2 },
    gt: { mode: '1/t', p: 1.0, clamp_val: null },
    step: { sampling_mode: 'vf_tsr', sc_scale_noise: 1.0, t_lim_ode: 0.95, t_lim_ode_below: 0.02, tsr_k: 16.0, tsr_sigma: 3.0 },
  },
  local_latents: {
    schedule: { mode: 'power', p: 2.0, tail_steps: 10, tail_step_multiplier: 2 },
    gt: { mode: 'tan', p: 1.0, clamp_val: null },
    step: { sampling_mode: 'vf_tsr', sc_scale_noise: 1.0, t_lim_ode: 0.95, t_lim_ode_below: 0.02, tsr_k: 4.0, tsr_sigma: 12.0 },
  },
  /** `product_flowmatcher.bb_ca` stochastic centering (bundle config). */
  centering: { scale: 0.2 },
};

/**
 * Recycle ("thinking") schedules, `configs/recycle_strategy/<budget>/front_loaded.yaml`:
 * `[width, depth]` bands over the 60 steps. Depth is the total number of trunk passes per step.
 */
export const RECYCLE_SCHEDULES = {
  none: [[60, 1]],
  low: [[10, 4], [10, 3], [10, 2], [30, 1]],
  medium: [[5, 6], [10, 5], [5, 4], [10, 3], [20, 2], [10, 1]],
  high: [[10, 9], [10, 8], [10, 5], [20, 3], [10, 2]],
};

/** Expand `[width, depth]` bands into one depth per step (`Proteina.recycle_depths`). */
export function recycleDepths(schedule, nsteps, fullNsteps = nsteps) {
  if (typeof schedule === 'number') return new Array(nsteps).fill(Math.max(1, schedule));
  if (typeof schedule === 'string' && /^\d+$/.test(schedule)) {
    return new Array(nsteps).fill(Math.max(1, Number(schedule)));
  }
  if (Array.isArray(schedule) && typeof schedule[0] === 'number') {
    if (schedule.length !== fullNsteps) throw new Error(`recycle depths length ${schedule.length}, want ${fullNsteps}`);
    return schedule.slice(schedule.length - nsteps);
  }
  const bands = typeof schedule === 'string' ? RECYCLE_SCHEDULES[schedule] : schedule;
  if (!bands) throw new Error(`unknown recycle schedule ${schedule}`);
  const depths = bands.flatMap(([w, d]) => new Array(w).fill(d));
  if (depths.length === fullNsteps) {
    return depths.slice(depths.length - nsteps);
  }
  if (depths.length > 0 && fullNsteps >= nsteps) {
    const fullDepths = Array.from({ length: fullNsteps }, (_, i) =>
      depths[Math.min(depths.length - 1, Math.floor((i * depths.length) / fullNsteps))]
    );
    return fullDepths.slice(fullDepths.length - nsteps);
  }
  throw new Error(`recycle schedule expands to ${depths.length}, want ${fullNsteps}`);
}

const f32 = Math.fround;

function linspace(a, b, k) {
  const out = new Float64Array(k);
  for (let i = 0; i < k; i += 1) out[i] = k === 1 ? a : a + ((b - a) * i) / (k - 1);
  return out;
}

/** `get_schedule_tsr_safe` (eps 1e-3) without the tail multiplier: `nsteps + 1` points. */
function baseScheduleTsrSafe(mode, nsteps, p, eps = 1e-3) {
  if (mode === 'uniform') return linspace(eps, 1, nsteps + 1);
  if (mode === 'power') return linspace(eps ** (1 / p), 1, nsteps + 1).map((v) => v ** p);
  if (mode === 'log') {
    const e = linspace(-p, eps, nsteps + 1);
    const t = new Float64Array(nsteps + 1);
    for (let i = 0; i <= nsteps; i += 1) t[i] = 1 - 10 ** e[nsteps - i];
    let mn = Infinity;
    for (const v of t) mn = Math.min(mn, v);
    for (let i = 0; i <= nsteps; i += 1) t[i] -= mn - eps;
    let mx = -Infinity;
    for (const v of t) mx = Math.max(mx, v);
    for (let i = 0; i <= nsteps; i += 1) t[i] /= mx;
    return t;
  }
  throw new Error(`schedule mode ${mode} not supported`);
}

/** `get_schedule_tsr_safe` with `_schedule_with_tail_multiplier`. */
export function scheduleTsrSafe({ mode, p, tail_steps = 0, tail_step_multiplier = 1 }, nsteps) {
  if (!Number.isFinite(nsteps) || nsteps <= 0) return new Float64Array(0);
  const m = tail_step_multiplier;
  const tsSteps = nsteps >= tail_steps * m ? tail_steps : Math.floor(nsteps / (2 * Math.max(1, m)));
  if (!tsSteps) return baseScheduleTsrSafe(mode, nsteps, p);
  const base = nsteps - (m - 1) * tsSteps;
  const fine = base * m;
  const tailStart = (base - tsSteps) * m;
  const full = baseScheduleTsrSafe(mode, fine, p);
  const idx = [];
  for (let i = 0; i < tailStart; i += m) idx.push(i);
  for (let i = tailStart; i <= fine; i += 1) idx.push(i);
  return Float64Array.from(idx, (i) => full[i]);
}

/** `compute_tsr_ratio`. */
export function tsrRatio(t, k, sigma) {
  if (t >= 1) return sigma === 0 ? 1 : k;
  const denom = (1 - t) * (1 - t);
  const snr = (t * t) / denom;
  const s2 = snr * sigma * sigma;
  if (!Number.isFinite(s2)) return sigma === 0 ? 1 : k;
  return (s2 + 1) / (s2 / k + 1);
}

/** `get_gt` (eps 1e-2), with power transform `p` and divided by tsr_ratio^2 for `vf_tsr`. */
export function noiseSchedule(ts, { mode, p = 1, clamp_val }, step) {
  const power = p ?? 1;
  const g = new Float64Array(Math.max(0, ts.length - 1));
  for (let i = 0; i < g.length; i += 1) {
    const t = Math.min(Math.max(ts[i], 0), 1 - 1e-5);
    let v;
    if (mode === '1/t') v = 1 / (t + 1e-2);
    else if (mode === '1-t/t') v = (1 - t) / (t + 1e-2);
    else if (mode === 'tan') v = ((Math.PI / 2) * Math.sin(((1 - t) * Math.PI) / 2)) / (Math.cos(((1 - t) * Math.PI) / 2) + 1e-2);
    else if (mode === 'ode') v = 0;
    else throw new Error(`gt mode ${mode} not implemented`);
    if (power !== 1 && v !== 0) v = v ** power;
    if (clamp_val != null) v = Math.min(v, clamp_val);
    if ((step?.sampling_mode ?? 'vf_tsr') === 'vf_tsr') v /= tsrRatio(t, step?.tsr_k ?? 1, step?.tsr_sigma ?? 1) ** 2;
    g[i] = v;
  }
  return g;
}

const VALID_SAMPLING_MODES = new Set(['vf', 'sc', 'vf_tsr']);

/** Per-modality time and noise schedules (`ProductSpaceFlowMatcher.sample_schedule`). */
export function sampleSchedule(sampling = DEFAULT_SAMPLING) {
  const out = {};
  for (const dm of ['bb_ca', 'local_latents']) {
    const a = sampling[dm];
    const mode = a.step?.sampling_mode ?? 'vf_tsr';
    if (!VALID_SAMPLING_MODES.has(mode)) throw new Error(`unsupported sampling_mode '${mode}'`);
    const ts = scheduleTsrSafe(a.schedule, sampling.nsteps);
    out[dm] = { ts, gt: noiseSchedule(ts, a.gt, a.step), step: a.step };
  }
  return out;
}

/**
 * Emit masks (`compute_flow_emit_masks`).
 * @param {{padding_mask: ArrayLike<number>, is_in_context_conditioning: ArrayLike<number>,
 *   supports_local_latent: ArrayLike<number>}} m
 */
export function flowEmitMasks(m, n) {
  const bb = new Uint8Array(n);
  const ll = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) {
    bb[i] = m.padding_mask[i] && !m.is_in_context_conditioning[i] ? 1 : 0;
    ll[i] = bb[i] && m.supports_local_latent[i] ? 1 : 0;
  }
  return { bb_ca: bb, local_latents: ll };
}

/**
 * Initial noise (`sample_noise` for both modalities, inference): standard normal, emit-masked;
 * bb_ca zero-centred over its emitted tokens, then one N(0, scale^2) offset per molecule
 * instance (`per_group` over `molecule_iid`, ascending) for tokens without absolute
 * coordinate conditioning. Draw order matches upstream: bb_ca noise, its group offsets, latents.
 * @param {object} o
 * @param {number} o.n
 * @param {{bb_ca: Uint8Array, local_latents: Uint8Array}} o.emit
 * @param {ArrayLike<number>} o.coordCondMask
 * @param {ArrayLike<number>} o.moleculeIid
 * @param {{randn: (k: number) => ArrayLike<number>}} o.rng
 * @param {number} [o.centeringScale]
 * @param {number} [o.latentDim=32]
 */
export function sampleInitialNoise({
  n,
  emit,
  coordCondMask,
  moleculeIid,
  rng,
  centeringScale = 0.2,
  latentDim = 32,
  zeroCom = true,
  centeringScope = 'per_group',
}) {
  const bb = Float32Array.from(rng.randn(n * 3));
  let cnt = 0;
  const mean = [0, 0, 0];
  for (let i = 0; i < n; i += 1) {
    if (!emit.bb_ca[i]) {
      bb.fill(0, i * 3, i * 3 + 3);
      continue;
    }
    cnt += 1;
    for (let k = 0; k < 3; k += 1) mean[k] += bb[i * 3 + k];
  }
  if (zeroCom) {
    for (let k = 0; k < 3; k += 1) mean[k] = f32(mean[k] / Math.max(cnt, 1));
    for (let i = 0; i < n; i += 1) {
      if (!emit.bb_ca[i]) continue;
      for (let k = 0; k < 3; k += 1) bb[i * 3 + k] = f32(bb[i * 3 + k] - mean[k]);
    }
  }
  const offsetMask = (i) => emit.bb_ca[i] && !coordCondMask[i];
  if (centeringScope === 'global' && centeringScale) {
    let any = false;
    for (let i = 0; i < n; i += 1) if (offsetMask(i)) { any = true; break; }
    if (any) {
      const off = rng.randn(3);
      for (let i = 0; i < n; i += 1) {
        if (!offsetMask(i)) continue;
        for (let k = 0; k < 3; k += 1) bb[i * 3 + k] = f32(bb[i * 3 + k] + f32(centeringScale * off[k]));
      }
    }
  } else if (centeringScope === 'per_group') {
    const groups = [...new Set(Array.from({ length: n }, (_, i) => i).filter(offsetMask).map((i) => moleculeIid[i]))]
      .sort((a, b) => a - b);
    for (const g of groups) {
      const off = rng.randn(3);
      for (let i = 0; i < n; i += 1) {
        if (!offsetMask(i) || moleculeIid[i] !== g) continue;
        for (let k = 0; k < 3; k += 1) bb[i * 3 + k] = f32(bb[i * 3 + k] + f32(centeringScale * off[k]));
      }
    }
  }
  const ll = Float32Array.from(rng.randn(n * latentDim));
  for (let i = 0; i < n; i += 1) if (!emit.local_latents[i]) ll.fill(0, i * latentDim, (i + 1) * latentDim);
  return { bb_ca: bb, local_latents: ll };
}

/**
 * One Euler(-Maruyama) step for one modality (`simulation_step`), in place.
 * Supports `sampling_mode` in `{'vf', 'sc', 'vf_tsr'}`, `output_parameterization` in `{'v', 'x_1'}`,
 * and optional `step.center_every_step`.
 * Noise is drawn only inside the stochastic window, as upstream does.
 * @returns {Float32Array} the clean-sample estimate x1 (emit-masked)
 */
export function simulationStep({ x, v, t, dt, gt, emit, dim, step, rng, output_parameterization }) {
  const mode = step?.sampling_mode ?? 'vf_tsr';
  if (!VALID_SAMPLING_MODES.has(mode)) throw new Error(`unsupported sampling_mode '${mode}'`);
  const param = step?.output_parameterization ?? output_parameterization ?? 'v';
  if (param !== 'v' && param !== 'x_1') throw new Error(`unsupported output_parameterization '${param}'`);
  const {
    tsr_k: k = 1,
    tsr_sigma: sigma = 1,
    t_lim_ode: hi = 1,
    t_lim_ode_below: lo = 0,
    sc_scale_noise: scn = 1,
    sc_scale_score: scs = 1,
  } = step ?? {};
  const n = emit.length;
  const x1 = new Float32Array(x.length);
  const invDenom = 1 / (1 - t + 1e-5);
  for (let i = 0; i < x.length; i += 1) {
    if (!emit[(i / dim) | 0]) {
      x1[i] = 0;
    } else {
      x1[i] = param === 'x_1' ? f32(v[i]) : f32(x[i] + f32((1 - t) * v[i]));
    }
  }
  if (mode === 'vf') {
    for (let i = 0; i < x.length; i += 1) {
      if (!emit[(i / dim) | 0]) {
        x[i] = 0;
        continue;
      }
      const vi = param === 'x_1' ? (v[i] - x[i]) * invDenom : v[i];
      x[i] = f32(x[i] + vi * dt);
    }
  } else if (mode === 'sc') {
    const stochastic = !(t > hi || t < lo);
    const eps = stochastic ? rng.randn(x.length) : null;
    const std = stochastic ? Math.sqrt(2 * gt * scn * dt) : 0;
    const scoreScale = stochastic && gt !== 0 && scs !== 0 ? gt * scs : 0;
    for (let i = 0; i < x.length; i += 1) {
      if (!emit[(i / dim) | 0]) {
        x[i] = 0;
        continue;
      }
      const vi = param === 'x_1' ? (v[i] - x[i]) * invDenom : v[i];
      const delta = stochastic
        ? (scoreScale !== 0 ? vi + scoreScale * ((t * vi - x[i]) / (t < 1 ? 1 - t : 1e-7)) : vi) * dt + std * eps[i]
        : vi * dt;
      x[i] = f32(x[i] + delta);
    }
  } else if (t !== 0) {
    const r = tsrRatio(t, k, sigma);
    const stochastic = !(t > hi || t < lo);
    const eps = stochastic ? rng.randn(x.length) : null;
    const std = stochastic ? Math.sqrt(2 * gt * scn * dt) : 0;
    for (let i = 0; i < x.length; i += 1) {
      if (!emit[(i / dim) | 0]) {
        x[i] = 0;
        continue;
      }
      const vi = param === 'x_1' ? (v[i] - x[i]) * invDenom : v[i];
      let vs;
      let ss;
      if (t < 1) {
        const score = (t * vi - x[i]) / (1 - t);
        ss = score * r;
        vs = (x[i] + (1 - t) * ss) / t;
      } else {
        ss = ((t * vi - x[i]) / 1e-7) * r;
        vs = (x[i] + (t * vi - x[i]) * r) / t;
      }
      const delta = stochastic ? (vs + gt * ss) * dt + std * eps[i] : vs * dt;
      x[i] = f32(x[i] + delta);
    }
  }
  if (step?.center_every_step && dim === 3) {
    let cnt = 0;
    const mean = [0, 0, 0];
    for (let tok = 0; tok < n; tok += 1) {
      if (!emit[tok]) continue;
      cnt += 1;
      mean[0] += x[tok * 3];
      mean[1] += x[tok * 3 + 1];
      mean[2] += x[tok * 3 + 2];
    }
    if (cnt > 0) {
      for (let c = 0; c < 3; c += 1) mean[c] /= cnt;
      for (let tok = 0; tok < n; tok += 1) {
        if (!emit[tok]) continue;
        for (let c = 0; c < 3; c += 1) x[tok * 3 + c] = f32(x[tok * 3 + c] - mean[c]);
      }
    }
  }
  return x1;
}

/** A seeded standard-normal source (xorshift128+ / Box–Muller) for interactive sampling. */
export function seededRng(seed = 0) {
  let s0 = BigInt.asUintN(64, BigInt(seed) * 0x9e3779b97f4a7c15n + 1n);
  let s1 = BigInt.asUintN(64, s0 ^ 0xbf58476d1ce4e5b9n);
  const next = () => {
    let a = s0;
    const b = s1;
    s0 = b;
    a ^= BigInt.asUintN(64, a << 23n);
    s1 = a ^ b ^ (a >> 17n) ^ (b >> 26n);
    return Number(BigInt.asUintN(53, s1 + b)) / 2 ** 53;
  };
  return {
    randn(count) {
      const out = new Float32Array(count);
      for (let i = 0; i < count; i += 2) {
        const u = Math.max(next(), 1e-300);
        const w = next();
        const r = Math.sqrt(-2 * Math.log(u));
        out[i] = r * Math.cos(2 * Math.PI * w);
        if (i + 1 < count) out[i + 1] = r * Math.sin(2 * Math.PI * w);
      }
      return out;
    },
    randperm(k) {
      const p = Array.from({ length: k }, (_, i) => i);
      for (let i = k - 1; i > 0; i -= 1) {
        const j = Math.floor(next() * (i + 1));
        [p[i], p[j]] = [p[j], p[i]];
      }
      return p;
    },
  };
}
