/**
 * The RFD4-Proteina denoiser trunk (`LocalLatentsTransformer`) on WebGPU.
 *
 * Mirrors `cpu/rfd4p/reference.js` (itself checked against PyTorch) op for op:
 *   c      = transition_c_2(transition_c_1(cond_factory(features)))            two variants: first pass / later passes
 *   s_init = init_repr_factory(features)
 *   z_init = AdaLN(RMSNorm(pair_repr_builder(pair features)), pair cond)
 *   per pass: s = s_init + Lin(RMS(s)), z = z_init + Lin(RMS(z)); 14 x [attention + transition], pair update after
 *   even layers but the last (7 updates: outer hadamard write, triangle out, triangle in, pair transition)
 *   heads: ca (3), local latents (32), sequence logits (147).
 *
 * Inference only ever runs one design without padding, so every token is real: the padding mask is all ones and
 * the kernels apply no masks (the emit masks are applied by the caller to the outputs).
 *
 * The pair track never materialises O(n^3): triangle multiplication is a GEMM batched over the 256 hidden channels,
 * with a/b written channel-major (transposed for the incoming update). Per-pair linear layers run in row chunks so
 * scratch is bounded.
 */

import { resolveTrunkSpec, toGpuNormType } from '../../shared/rfd4p/model-spec.js';
import { Rfd4pEngine } from './engine.js';
import { TokenBlocks, layerCondFloats, tokenBuffers, uploadTokenLayer } from './blocks.js';

const DEFAULT_P = 384; // default pair dim for standalone chunkPlan calls
const DEFAULT_T = 256; // default tri_mult_c for standalone chunkPlan calls
/** Trunk layers per command buffer (see `Rfd4pEngine.encodePrograms`). */
const LAYERS_PER_SUBMIT = 2;

/** The default bound on the R-indexed pair scratch; see `chunkPlan`. */
export const DEFAULT_CHUNK_BYTES = 896 * 1024 * 1024;

function gcd(a, b) {
  let x = Math.abs(a);
  let y = Math.abs(b);
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x || 1;
}

/**
 * How the pair track is sliced, and in which arithmetic.
 *
 * 🔴 THE ARITHMETIC IS CHOSEN BEFORE THE SLICE, NOT AFTER, and it used to be the other way
 * round: `triF16` tested `R === nn` while R came from a bound computed in f32 terms. So
 * narrowing the pair track - the thing that HALVES this scratch - could never buy any of the
 * length it paid for, and at n = 363 the whole f16 path switched off at once. Measured on an
 * Apple M5 (8-core GPU), one trunk pass over 14 layers:
 *
 *        n=100    n=200    n=362    n=400
 *   f16   115.8    444.5   1437.7   1815.8     one chunk
 *   f32       -        -        -   3523.7     two chunks, and 495 ms of it a COPY
 *
 * n=362 -> n=400 is 1.22x the pairs and was 2.45x the time, because the fallback is also the
 * path that never got the f16 kernels or the fused gate. The cliff sat just below the lengths
 * people design at, which is the trap worth naming outright: a kernel measured at one
 * length is measured at one length.
 *
 * 🔴 AND THE BOUND IS IN BYTES BECAUSE THAT IS WHAT IT WAS ALWAYS MEASURING. The old divisor
 * was `2 * T`, the per-row cost of `proj` ALONE - a buffer only the CHUNKED path allocates -
 * so the real f32 scratch at the old R was 939 MB rather than the 256 MB the float bound
 * appeared to state. 896 MB is that same figure said plainly, which is why f32 lands exactly
 * where it did.
 *
 * 🔴 AND THE TWO SHAPES COST DIFFERENT AMOUNTS A ROW, so the question is asked in that order:
 * does the whole pair tensor fit as ONE chunk, which allocates no `proj` and may be f16 - and
 * only if it does not, how many rows fit the chunked f32 shape, which pays for `proj` as
 * well. Sizing R once from one of the two costs and then picking the other shape is how a
 * bound gets quietly doubled; an earlier draft of this did exactly that, taking f16's row
 * cost and then allocating f32 buffers against it.
 *
 * @param {number} nn pairs, i.e. n * n
 * @param {{wantF16?: boolean, chunkBytes?: number}} [opts]
 * @returns {{triF16: boolean, R: number, chunks: number, scratchBytes: number}}
 */
export function chunkPlan(nn, opts = {}) {
  const wantF16 = opts.wantF16 === true;
  const chunkBytes = opts.chunkBytes ?? DEFAULT_CHUNK_BYTES;
  const P = opts.pairDim ?? DEFAULT_P;
  const T = opts.triMultC ?? DEFAULT_T;
  const trInner = opts.pairTransInner ?? 2 * P;
  if (P <= 0) {
    return { triF16: false, R: nn, chunks: 1, scratchBytes: 0 };
  }
  // zc + xc + gz + phid, as `Rfd4pEngine.buffer` floats a pair row.
  const oneChunkRow = wantF16 ? (P / 2 + T / 2 + P / 2 + trInner / 2) : (P + T + P + trInner);
  const chunkedRow = wantF16 ? (P / 2 + T / 2 + trInner / 2) : (P + T + trInner);
  const oneChunk = nn * oneChunkRow * 4 <= chunkBytes;
  const fits = Math.max(1, Math.min(nn, Math.floor(chunkBytes / (chunkedRow * 4))));
  // A chunk must start on a multiple of 4 pair rows (`transposeLnOut` vec4 reads) and align `gzView` to 256 bytes.
  const gzRowBytes = wantF16 ? (P / 2) * 4 : P * 4;
  const gzAlign = 256 / gcd(256, gzRowBytes);
  const rAlign = (4 * gzAlign) / gcd(4, gzAlign);
  const R = oneChunk ? nn : Math.min(nn, Math.max(rAlign, fits - (fits % rAlign)));
  return {
    triF16: wantF16,
    R,
    chunks: Math.ceil(nn / R),
    scratchBytes: R * (oneChunk ? oneChunkRow : chunkedRow) * 4,
  };
}

/**
 * Validate trunk spec for WebGPU execution.
 * @param {ReturnType<typeof resolveTrunkSpec>} spec
 */
function checkSpec(spec) {
  if (!Number.isInteger(spec.D) || spec.D < 1 || !Number.isInteger(spec.H) || spec.H < 1 || spec.D % spec.H !== 0) {
    throw new Error(`rfd4p trunk: invalid token_dim=${spec.D}, nheads=${spec.H}`);
  }
  if (!Number.isInteger(spec.C) || spec.C < 1) {
    throw new Error(`rfd4p trunk: invalid dim_cond=${spec.C}`);
  }
}

export class Rfd4pTrunkGpu {
  /**
   * @param {GPUDevice} device
   * @param {object} weights
   * @param {object} cfg bundle `config.nn`
   * @param {{half?: boolean, chunkBytes?: number}} [opts]
   *   `chunkBytes` bounds the R-indexed pair scratch; see `record` for why it is bytes.
   */
  constructor(device, weights, cfg, opts = {}) {
    this.spec = resolveTrunkSpec(cfg, weights);
    checkSpec(this.spec);
    this.engine = new Rfd4pEngine(device);
    this.cfg = cfg;
    this.half = opts.half ?? false;
    this.D = this.spec.D;
    this.P = this.spec.pairDim;
    this.C = this.spec.C;
    this.H = this.spec.H;
    this.T = this.spec.triMultC;
    this.hasPairTrack = this.P > 0;
    this.hasPairCond = this.spec.hasPairCond;
    this.pairWrite = this.spec.pairWrite;
    this.triMultGate = this.spec.triMultGate;
    this.useTriMult = this.spec.useTriMult;
    this.condFloats = layerCondFloats(this.D);
    this.normType = toGpuNormType(this.spec.normType);
    this.distCfg = {
      dim: cfg?.xt_pair_dist_dim ?? 30,
      min: cfg?.xt_pair_dist_min ?? 0.1,
      max: cfg?.xt_pair_dist_max ?? 3.0,
    };
    this.featsPairRepr = Array.isArray(cfg?.feats_pair_repr) ? cfg.feats_pair_repr : ['xt_bb_ca_pair_dists', 'seq_sep'];
    this.featsSeq = Array.isArray(cfg?.feats_seq) ? cfg.feats_seq : ['xt_bb_ca', 'xt_local_latents'];
    this.canFusePairDists = false;
    // 896 MB, which is what the old `64 * 1024 * 1024` float bound came to in f32 once the
    // buffers it did not count are counted: one chunk to n = 362 in f32, n = 512 in f16.
    this.chunkBytes = opts.chunkBytes ?? DEFAULT_CHUNK_BYTES;
    this.nlayers = this.spec.nLayers;
    this.nTypes = this.spec.nResidueTypes;
    this.latentDim = this.spec.latentDim;
    this.outDim = 3 + this.latentDim + (this.spec.heads.sequenceReadout ? this.nTypes : 0);
    this.n = 0;
    this.condSlots = 0;
    // `deferUpload`: the caller uploads the weights itself, a piece at a time (`uploadSteps`).
    if (!opts.deferUpload) this.uploadWeights(weights);
  }

  /** Upload the weights in one go; `this.w` holds them. */
  uploadWeights(src) {
    for (const _ of this.uploadSteps(src));
    return this.w;
  }

  /** The upload as steps, one per layer, so a caller can let the page respond between them (`this.w` at the end). */
  *uploadSteps(src) {
    const e = this.engine;
    const { D, P, C, H, T, hasPairTrack, hasPairCond, useTriMult } = this;
    const get = (k) => {
      const t = src[k];
      if (!t) throw new Error(`rfd4p trunk: missing weight ${k}`);
      return t.data ?? t;
    };
    const cat = (...arrs) => {
      const out = new Float32Array(arrs.reduce((s, a) => s + a.length, 0));
      let o = 0;
      for (const a of arrs) {
        out.set(a, o);
        o += a.length;
      }
      return out;
    };
    const opt = (k) => (src[k] ? src[k].data ?? src[k] : null);
    const mat = (k, inC = 0, label = k) => e.weight(label, get(k), this.half && (inC === 0 || inC % 2 === 0));
    const vec = (k) => e.weight(k, get(k), false);
    const ovec = (k) => (opt(k) ? e.weight(k, opt(k), false) : null);
    const zvec = (k, len) => opt(k) ?? new Float32Array(len);
    const adaln = (p, dim) => {
      const wn = get(`${p}.norm_cond.weight`);
      const inDim = wn.length;
      const wgRaw = cat(get(`${p}.to_gamma.0.weight`), get(`${p}.to_beta.weight`));
      const wg = new Float32Array(wgRaw);
      for (let i = 0; i < wg.length; i += 1) wg[i] *= wn[i % inDim];
      const gammaB = zvec(`${p}.to_gamma.0.bias`, dim);
      const betaB = zvec(`${p}.to_beta.bias`, dim);
      const useHalf = this.half && inDim % 2 === 0;
      return {
        normCond: vec(`${p}.norm_cond.weight`),
        normCondB: ovec(`${p}.norm_cond.bias`),
        gb: e.weight(`${p}.gb`, wg, useHalf),
        gbBias: e.weight(`${p}.gb.bias`, cat(gammaB, new Float32Array(dim))),
        gbRaw: e.weight(`${p}.gb.raw`, wgRaw, useHalf),
        gbBiasRaw: e.weight(`${p}.gb.bias.raw`, cat(gammaB, betaB)),
        hasBetaBias: Boolean(opt(`${p}.to_beta.bias`)),
      };
    };
    const condW = get('nn.cond_factory.linear_out.weight');
    const seqW = get('nn.init_repr_factory.linear_out.weight');
    this.condDim = condW.length / C;
    this.seqDim = seqW.length / D;

    let pairDim = 0;
    let pairCondDim = 0;
    let pairLin = null;
    let pairLnW = null;
    let pairLnB = null;
    let pairLnBins = null;
    let pairCondLin = null;
    let pairCondLn = null;
    let pairCondLnB = null;
    let pairAdaln = null;
    if (hasPairTrack) {
      const pairW = get('nn.pair_repr_builder.init_repr_factory.linear_out.weight');
      const pairLnWVal = get('nn.pair_repr_builder.init_repr_factory.ln_out.weight');
      pairDim = pairW.length / P;
      const distDim = this.distCfg.dim;
      const hasExtraPairDist = this.featsPairRepr
        .slice(1)
        .some((name) => name === 'xt_bb_ca_pair_dists' || name === 'ca_coors_nm_pair_dists' || name === 'x1_bb_pair_dists_nm');
      const canFuse =
        this.featsPairRepr[0] === 'xt_bb_ca_pair_dists' &&
        !hasExtraPairDist &&
        this.featsSeq[0] === 'xt_bb_ca' &&
        Number.isInteger(distDim) &&
        distDim >= 2 &&
        distDim <= pairDim;
      this.canFusePairDists = canFuse;
      if (canFuse) {
        const pairWStatic = new Float32Array(pairW.length);
        const binsBuf = new Float32Array((1 + distDim) * P);
        binsBuf.set(pairLnWVal, 0);
        for (let c = 0; c < P; c += 1) {
          const rowOff = c * pairDim;
          for (let b = 0; b < distDim; b += 1) {
            binsBuf[(1 + b) * P + c] = pairW[rowOff + b];
          }
          for (let k = distDim; k < pairDim; k += 1) {
            pairWStatic[rowOff + k] = pairW[rowOff + k];
          }
        }
        pairLin = e.weight('nn.pair_repr_builder.init_repr_factory.linear_out.weight', pairWStatic, this.half, P);
        pairLnBins = e.weight('nn.pair_repr_builder.init_repr_factory.ln_bins', binsBuf, false);
      } else {
        pairLin = e.weight('nn.pair_repr_builder.init_repr_factory.linear_out.weight', pairW, this.half, P);
      }
      pairLnW = vec('nn.pair_repr_builder.init_repr_factory.ln_out.weight');
      pairLnB = ovec('nn.pair_repr_builder.init_repr_factory.ln_out.bias');
      if (hasPairCond) {
        const pairCondLnVal = get('nn.pair_repr_builder.cond_factory.ln_out.weight');
        pairCondDim = pairCondLnVal.length;
        const pairCondKey = 'nn.pair_repr_builder.cond_factory.linear_out.weight';
        const pairCondInDim = get(pairCondKey).length / pairCondDim;
        pairCondLin = mat(pairCondKey, pairCondInDim);
        pairCondLn = vec('nn.pair_repr_builder.cond_factory.ln_out.weight');
        pairCondLnB = ovec('nn.pair_repr_builder.cond_factory.ln_out.bias');
        pairAdaln = adaln('nn.pair_repr_builder.adaln', P);
      }
    } else {
      this.canFusePairDists = false;
    }
    this.pairDim = pairDim;
    this.pairCondDim = pairCondDim;

    const hasRecycle = this.spec.heads.recycling;
    const hasZRecycle = hasRecycle && hasPairTrack && Boolean(opt('nn.z_cycle_norm.weight'));
    const tc = [1, 2].map((k) => {
      const swKey = `nn.transition_c_${k}.swish_linear.0.weight`;
      const swRaw = get(swKey);
      const inner = swRaw.length / (2 * C);
      if (!Number.isInteger(inner) || inner < 1) {
        throw new Error(`rfd4p trunk: invalid ${swKey} length ${swRaw.length} for dim_cond=${C}`);
      }
      return {
        sw: e.weight(swKey, swRaw, this.half && C % 2 === 0),
        out: mat(`nn.transition_c_${k}.linear_out.weight`, inner),
        inner,
      };
    });
    const w = {
      condLin: e.weight('nn.cond_factory.linear_out.weight', condW, this.half, C, 128),
      tc,
      seqLin: e.weight('nn.init_repr_factory.linear_out.weight', seqW, this.half, D, 64),
      pairLin,
      pairLnW,
      pairLnB,
      pairLnBins,
      pairCondLin,
      pairCondLn,
      pairCondLnB,
      pairAdaln,
      sCycNorm: hasRecycle ? vec('nn.s_cycle_norm.weight') : null,
      sCycNormB: hasRecycle ? ovec('nn.s_cycle_norm.bias') : null,
      sCycNormWB: hasRecycle
        ? e.weight('nn.s_cycle_norm.wb', cat(get('nn.s_cycle_norm.weight'), zvec('nn.s_cycle_norm.bias', D)), false)
        : null,
      sCycProj: hasRecycle ? mat('nn.s_cycle_proj.weight', D) : null,
      zCycNorm: hasZRecycle ? vec('nn.z_cycle_norm.weight') : null,
      zCycNormB: hasZRecycle ? ovec('nn.z_cycle_norm.bias') : null,
      zCycNormScaled: hasZRecycle
        ? e.weight(
            'nn.z_cycle_norm.scaled',
            Float32Array.from(get('nn.z_cycle_norm.weight'), (x) => x * Math.sqrt(P)),
            false,
          )
        : null,
      zCycProj: hasZRecycle ? mat('nn.z_cycle_proj.weight', P) : null,
      heads: [
        {
          norm: vec('nn.ca_linear.0.weight'),
          normB: ovec('nn.ca_linear.0.bias'),
          lin: mat('nn.ca_linear.1.weight', D),
          linB: ovec('nn.ca_linear.1.bias'),
        },
        {
          norm: vec('nn.local_latents_linear.0.weight'),
          normB: ovec('nn.local_latents_linear.0.bias'),
          lin: mat('nn.local_latents_linear.1.weight', D),
          linB: ovec('nn.local_latents_linear.1.bias'),
        },
        this.spec.heads.sequenceReadout
          ? {
              norm: vec('nn.sequence_readout.0.weight'),
              normB: ovec('nn.sequence_readout.0.bias'),
              lin: mat('nn.sequence_readout.1.weight', D),
              linB: ovec('nn.sequence_readout.1.bias'),
            }
          : null,
      ],
      headsFastLin: e.weight(
        'nn.heads_fast.lin',
        (() => {
          const scaleHead = (wn, wl) => {
            const out = new Float32Array(wl.length);
            const s = Math.sqrt(D);
            for (let i = 0; i < wl.length; i += 1) out[i] = wl[i] * wn[i % D] * s;
            return out;
          };
          return cat(
            scaleHead(get('nn.ca_linear.0.weight'), get('nn.ca_linear.1.weight')),
            scaleHead(get('nn.local_latents_linear.0.weight'), get('nn.local_latents_linear.1.weight')),
          );
        })(),
        this.half && D % 2 === 0,
      ),
      insQ: this.spec.heads.insertion ? mat('nn.insertion_q_proj.weight', D) : null,
      insK: this.spec.heads.insertion ? mat('nn.insertion_k_proj.weight', D) : null,
      layers: [],
      pairs: [],
    };
    const triCanFuse = T % 64 === 0 && P % 4 === 0;
    this.triCanFuse = triCanFuse;
    let maxPairTransInner = hasPairTrack ? 2 * P : 0;
    for (let i = 0; i < this.nlayers; i += 1) {
      yield;
      w.layers.push(
        uploadTokenLayer(e, get, opt, `nn.transformer_layers.${i}`, this.half, C, {
          tokenDim: D,
          pairDim: P,
          useQkNorm: this.spec.useQkNorm,
        }),
      );
      if (hasPairTrack && this.spec.hasPairUpdate[i]) {
        const q = `nn.pair_update_layers.${i}`;
        const tri = (d) => {
          const apB = opt(`${q}.tri_mult_${d}.linear_a_p.bias`);
          const agB = opt(`${q}.tri_mult_${d}.linear_a_g.bias`);
          const bpB = opt(`${q}.tri_mult_${d}.linear_b_p.bias`);
          const bgB = opt(`${q}.tri_mult_${d}.linear_b_g.bias`);
          const gB = opt(`${q}.tri_mult_${d}.linear_g.bias`);
          if (!triCanFuse) {
            return {
              fused: false,
              lnIn: vec(`${q}.tri_mult_${d}.layer_norm_in.weight`),
              lnInB: opt(`${q}.tri_mult_${d}.layer_norm_in.bias`) ? vec(`${q}.tri_mult_${d}.layer_norm_in.bias`) : null,
              ap: mat(`${q}.tri_mult_${d}.linear_a_p.weight`, P),
              apB: apB ? vec(`${q}.tri_mult_${d}.linear_a_p.bias`) : null,
              ag: mat(`${q}.tri_mult_${d}.linear_a_g.weight`, P),
              agB: agB ? vec(`${q}.tri_mult_${d}.linear_a_g.bias`) : null,
              bp: mat(`${q}.tri_mult_${d}.linear_b_p.weight`, P),
              bpB: bpB ? vec(`${q}.tri_mult_${d}.linear_b_p.bias`) : null,
              bg: mat(`${q}.tri_mult_${d}.linear_b_g.weight`, P),
              bgB: bgB ? vec(`${q}.tri_mult_${d}.linear_b_g.bias`) : null,
              g: mat(`${q}.tri_mult_${d}.linear_g.weight`, P),
              gB: gB ? vec(`${q}.tri_mult_${d}.linear_g.bias`) : null,
              lnOut: vec(`${q}.tri_mult_${d}.layer_norm_out.weight`),
              lnOutB: opt(`${q}.tri_mult_${d}.layer_norm_out.bias`) ? vec(`${q}.tri_mult_${d}.layer_norm_out.bias`) : null,
              z: mat(`${q}.tri_mult_${d}.linear_z.weight`, T),
              zB: opt(`${q}.tri_mult_${d}.linear_z.bias`) ? vec(`${q}.tri_mult_${d}.linear_z.bias`) : null,
            };
          }
          const tiles = T / 64;
          const abCols = 4 * T;
          const outN = abCols + P;
          const projGB = (apB || agB || bpB || bgB || gB)
            ? e.weight(
                `${q}.tri_${d}.projGB`,
                (() => {
                  const out = new Float32Array(outN);
                  for (let t = 0; t < tiles; t += 1) {
                    if (apB) out.set(apB.subarray(t * 64, (t + 1) * 64), (2 * t) * 64);
                    if (agB) out.set(agB.subarray(t * 64, (t + 1) * 64), (2 * t + 1) * 64);
                    if (bpB) out.set(bpB.subarray(t * 64, (t + 1) * 64), (2 * tiles + 2 * t) * 64);
                    if (bgB) out.set(bgB.subarray(t * 64, (t + 1) * 64), (2 * tiles + 2 * t + 1) * 64);
                  }
                  if (gB) out.set(gB, abCols);
                  return out;
                })(),
                false,
              )
            : null;
          return {
            fused: true,
            lnIn: vec(`${q}.tri_mult_${d}.layer_norm_in.weight`),
            lnInB: opt(`${q}.tri_mult_${d}.layer_norm_in.bias`) ? vec(`${q}.tri_mult_${d}.layer_norm_in.bias`) : null,
            projG: e.weight(
              `${q}.tri_${d}.projG`,
              (() => {
                const ap = get(`${q}.tri_mult_${d}.linear_a_p.weight`);
                const ag = get(`${q}.tri_mult_${d}.linear_a_g.weight`);
                const bp = get(`${q}.tri_mult_${d}.linear_b_p.weight`);
                const bg = get(`${q}.tri_mult_${d}.linear_b_g.weight`);
                const g = get(`${q}.tri_mult_${d}.linear_g.weight`);
                const out = new Float32Array(outN * P);
                const chunk = 64 * P;
                for (let t = 0; t < tiles; t += 1) {
                  out.set(ap.subarray(t * chunk, (t + 1) * chunk), (2 * t) * chunk);
                  out.set(ag.subarray(t * chunk, (t + 1) * chunk), (2 * t + 1) * chunk);
                  out.set(bp.subarray(t * chunk, (t + 1) * chunk), (2 * tiles + 2 * t) * chunk);
                  out.set(bg.subarray(t * chunk, (t + 1) * chunk), (2 * tiles + 2 * t + 1) * chunk);
                }
                out.set(g, abCols * P);
                return out;
              })(),
              this.half,
            ),
            projGB,
            lnOut: vec(`${q}.tri_mult_${d}.layer_norm_out.weight`),
            lnOutB: opt(`${q}.tri_mult_${d}.layer_norm_out.bias`) ? vec(`${q}.tri_mult_${d}.layer_norm_out.bias`) : null,
            z: mat(`${q}.tri_mult_${d}.linear_z.weight`),
            zB: opt(`${q}.tri_mult_${d}.linear_z.bias`) ? vec(`${q}.tri_mult_${d}.linear_z.bias`) : null,
          };
        };
        const hasPw = this.pairWrite !== 'none';
        const lnBVal = hasPw ? zvec(`${q}.layer_norm_in.bias`, D) : null;
        const trLnBVal = zvec(`${q}.transition_out.layer_norm.bias`, P);
        const l1Raw = get(`${q}.transition_out.linear_1.weight`);
        const trInner = l1Raw.length / P;
        if (!Number.isInteger(trInner) || trInner < 1) {
          throw new Error(`rfd4p trunk: invalid ${q}.transition_out.linear_1.weight length ${l1Raw.length} for pairDim=${P}`);
        }
        maxPairTransInner = Math.max(maxPairTransInner, trInner);
        const l1BVal = zvec(`${q}.transition_out.linear_1.bias`, trInner);
        const l2BVal = zvec(`${q}.transition_out.linear_2.bias`, P);
        w.pairs[i] = {
          trInner,
          lnW: hasPw ? vec(`${q}.layer_norm_in.weight`) : null,
          lnB: hasPw ? e.weight(`${q}.layer_norm_in.bias`, lnBVal, false) : null,
          lnWB: hasPw ? e.weight(`${q}.layer_norm_in.wb`, cat(get(`${q}.layer_norm_in.weight`), lnBVal), false) : null,
          linX: hasPw ? mat(`${q}.linear_x.weight`, D) : null,
          linXB: hasPw && opt(`${q}.linear_x.bias`) ? vec(`${q}.linear_x.bias`) : null,
          out: useTriMult ? tri('out') : null,
          in: useTriMult ? tri('in') : null,
          trLnW: vec(`${q}.transition_out.layer_norm.weight`),
          trLnB: e.weight(`${q}.transition_out.layer_norm.bias`, trLnBVal, false),
          l1: mat(`${q}.transition_out.linear_1.weight`, P),
          l1B: e.weight(`${q}.transition_out.linear_1.bias`, l1BVal, false),
          l1Fused: this.half && P % 16 === 0 && trInner % 16 === 0
            ? (() => {
                const lnW = get(`${q}.transition_out.layer_norm.weight`);
                const lnB = trLnBVal;
                const w1 = l1Raw;
                const b1 = l1BVal;
                const wScaled = new Float32Array(w1.length);
                for (let j = 0; j < w1.length; j += 1) wScaled[j] = w1[j] * lnW[j % P];
                const wQuant = typeof Float16Array !== 'undefined' ? new Float16Array(wScaled) : wScaled;
                const bCombined = new Float32Array(2 * trInner);
                for (let r = 0; r < trInner; r += 1) {
                  const rOff = r * P;
                  let bSum = b1[r];
                  let wSum = 0;
                  for (let c = 0; c < P; c += 1) {
                    bSum += lnB[c] * w1[rOff + c];
                    wSum += wQuant[rOff + c];
                  }
                  bCombined[r] = bSum;
                  bCombined[trInner + r] = wSum;
                }
                return {
                  w: e.weight(`${q}.transition_out.l1.fused.w`, wScaled, true),
                  b: e.weight(`${q}.transition_out.l1.fused.b`, bCombined, false),
                };
              })()
            : null,
          l2: mat(`${q}.transition_out.linear_2.weight`, trInner),
          l2B: e.weight(`${q}.transition_out.linear_2.bias`, l2BVal, false),
        };
      }
    }
    this.maxPairTransInner = maxPairTransInner;
    if (hasPairTrack && this.normType === 'rms' && P % 128 === 0 && H <= 16) {
      for (let i = 1; i + 1 < this.nlayers; i += 1) {
        if (w.layers[i].usesBias2 || this.spec.hasPairUpdate[i]) continue;
        if (!w.layers[i].toBias || !w.layers[i + 1].toBias) continue;
        if (w.layers[i].pairNormB || w.layers[i].toBiasB || w.layers[i + 1].pairNormB || w.layers[i + 1].toBiasB) continue;
        const m0 = `nn.transformer_layers.${i}.mhba.mha`;
        const m1 = `nn.transformer_layers.${i + 1}.mhba.mha`;
        const scaleBias = (wn, wb) => {
          const out = new Float32Array(wb.length);
          const s = Math.sqrt(P);
          for (let j = 0; j < wb.length; j += 1) out[j] = wb[j] * wn[j % P] * s;
          return out;
        };
        w.layers[i].toBiasDual = e.weight(
          `${m0}.to_bias_dual.weight`,
          cat(
            scaleBias(get(`${m0}.pair_norm.weight`), get(`${m0}.to_bias.weight`)),
            scaleBias(get(`${m1}.pair_norm.weight`), get(`${m1}.to_bias.weight`)),
          ),
          this.half,
        );
        w.layers[i + 1].usesBias2 = true;
      }
    }
    this.w = w;
  }

  /**
   * Allocate activations for `n` tokens and record every program. A recording cut short (an error) is not kept, or
   * the next call, seeing the same size, would run programs that were never made.
   */
  async record(n, dims, condUniform = true, condSlots = 2) {
    try {
      return await this._record(n, dims, condUniform, condSlots);
    } catch (err) {
      this.n = 0;
      this.condSlots = 0;
      throw err;
    }
  }

  async _buildPassProgram(firstCycle, hasNextCycle, condSlot) {
    const e = this.engine;
    const { n, D, P, normType, triF16, condFloats, condRows, batchCondRows, xnF16, hasPairTrack } = this;
    const nn = n * n;
    const B = this.buf;
    const w = this.w;
    const condRowStride = condRows === 1 ? 0 : 2 * D;
    const condOff = condSlot * condRows * 2 * D;
    const layer0Norm = {
      type: normType, x: B.s, y: B.xn, rows: n, width: D, w: w.layers[0].nodeNorm, b: w.layers[0].nodeNormB,
      outF16: xnF16,
      adaln: { gb: B.condBuf, off: condOff, stride: condRowStride, postNorm: true },
    };
    const steps = [...(await this.recycleIn(firstCycle, layer0Norm))];
    const passChunks = [];
    let activeZIsInit = firstCycle;
    const firstHasSBias = Boolean(firstCycle && this.spec.heads.recycling && w.sCycNormB);
    const firstHasZBias = Boolean(firstCycle && hasPairTrack && this.spec.heads.recycling && w.zCycNormB);
    if (firstHasSBias) {
      steps.push(
        await e.linear({ x: w.sCycNormB, w: w.sCycProj, y: B.sT, rows: 1, inC: D, outC: D }),
        await e.map(
          'add-s-cyc-bias',
          n * D,
          [{ buffer: B.sInit }, { buffer: B.sT }, { buffer: B.s, write: true }],
          'b2[i] = b0[i] + b1[i % U(0u)];',
          [D],
        ),
      );
    }
    if (firstHasZBias) {
      const zWords = triF16 ? Math.ceil((nn * P) / 2) : nn * P;
      steps.push(
        await e.linear({ x: w.zCycNormB, w: w.zCycProj, y: B.zc, rows: 1, inC: P, outC: P }),
        await e.map(
          `add-z-cyc-bias${triF16 ? '-f16' : ''}`,
          zWords,
          [
            { buffer: B.zInit, type: triF16 ? 'u32' : 'f32' },
            { buffer: B.zc },
            { buffer: B.z, write: true, type: triF16 ? 'u32' : 'f32' },
          ],
          triF16
            ? `let c0 = (i * 2u) % U(0u);
  let v = unpack2x16float(b0[i]) + vec2<f32>(b1[c0], b1[c0 + 1u]);
  b2[i] = pack2x16float(v);`
            : 'b2[i] = b0[i] + b1[i % U(0u)];',
          [P],
        ),
      );
      activeZIsInit = false;
    }
    for (let i = 0; i < this.nlayers; i += 1) {
      const isLast = i === this.nlayers - 1;
      const L = w.layers[i];
      const nextL = !isLast ? w.layers[i + 1] : null;
      const nextNorm = nextL
        ? { type: normType, x: B.s, y: B.xn, rows: n, width: D, w: nextL.nodeNorm, b: nextL.nodeNormB, outF16: xnF16,
            adaln: { gb: B.condBuf, off: (i + 1) * batchCondRows * condFloats + condOff, stride: condRowStride, postNorm: true } }
        : (w.heads[2] && this.useHeadFast ? { type: normType, x: B.s, y: B.xn, rows: n, width: D, w: w.heads[2].norm, b: w.heads[2].normB } : null);
      const Q = hasPairTrack ? w.pairs[i] : null;
      const qUsesPwLn = Boolean(Q && Q.lnW);
      const nextNorm2 = qUsesPwLn
        ? { type: 'ln', x: B.s, y: B.sT, rows: n, width: D, w: Q.lnW, b: Q.lnB, wb: Q.lnWB }
        : (isLast && hasNextCycle ? { type: normType, x: B.s, y: B.sT, rows: n, width: D, w: w.sCycNorm, b: w.sCycNormB, wb: w.sCycNormWB } : null);
      const reuseInitBias = firstCycle && i === 0 && this.initComputedLayer0Bias && !firstHasZBias;
      const fuseFinalZc =
        hasPairTrack && isLast && hasNextCycle && this.chunks.length === 1 && normType === 'rms' && P % 128 === 0 && this.H <= 16 &&
        Boolean(w.zCycNormScaled) && !w.zCycNormB && !Q && Boolean(L.toBias) && !L.usesBias2 && !reuseInitBias && !L.pairNormB && !L.toBiasB;
      steps.push(...(await this.attentionLayer(i, B.condBuf, {
        useZInit: activeZIsInit,
        reuseInitBias,
        fuseFinalZc,
        skipFirstNorm: i > 0 || !firstCycle,
        xIn: firstCycle && i === 0 && !firstHasSBias ? B.sInit : null,
        condOff,
        condStride: condRowStride,
        nextNorm,
        nextNorm2,
      })));
      if (Q) {
        steps.push(...(await this.pairUpdate(i, activeZIsInit, qUsesPwLn)));
        activeZIsInit = false;
        if (isLast && hasNextCycle && qUsesPwLn) {
          steps.push(await e.norm({ type: normType, x: B.s, y: B.sT, rows: n, width: D, w: w.sCycNorm, b: w.sCycNormB }));
        }
      }
      if (hasPairTrack && isLast && hasNextCycle && w.zCycNorm) {
        if (this.chunks.length === 1 && !fuseFinalZc) {
          steps.push(
            await e.norm({
              type: normType, x: activeZIsInit ? B.zInit : B.z, y: B.zc, rows: nn, width: P,
              w: w.zCycNorm, b: w.zCycNormB, inF16: triF16, outF16: triF16,
            }),
          );
        } else if (this.chunks.length > 1 && activeZIsInit) {
          const copyWords = triF16 ? Math.ceil((nn * P) / 2) : nn * P;
          steps.push(
            await e.map(
              'copy-z-init',
              copyWords,
              [{ buffer: B.zInit, type: 'u32' }, { buffer: B.z, write: true, type: 'u32' }],
              'b1[i] = b0[i];',
            ),
          );
        }
      }
      // Bound each command buffer (macOS GPU watchdog): a cycle is several programs of LAYERS_PER_SUBMIT layers.
      if ((i + 1) % LAYERS_PER_SUBMIT === 0 && i + 1 < this.nlayers) {
        passChunks.push(e.program(steps));
        steps.length = 0;
      }
    }
    passChunks.push(e.program(steps));
    return passChunks;
  }

  async _record(n, dims, condUniform, condSlots = 2) {
    const e = this.engine;
    const slots = Math.max(2, condSlots);
    if (this.n === n && this.condUniform === condUniform && this.condSlots >= slots) return;
    e.releaseActivations();
    this.n = n;
    this.condUniform = condUniform;
    this.condSlots = slots;
    const { D, P, C, H, T, hasPairTrack, hasPairCond, useTriMult, condFloats } = this;
    const condRows = condUniform ? 1 : n;
    const batchCondRows = slots * condRows;
    this.condRows = condRows;
    this.batchCondRows = batchCondRows;
    const w = this.w;
    const seqStride = w.seqLin.stride || dims.seq;
    const condStride = w.condLin.stride || dims.cond;
    const pairStride = hasPairTrack ? (w.pairLin.stride || dims.pair) : 0;
    this.seqStride = seqStride;
    this.condStride = condStride;
    this.pairStride = pairStride;
    const nn = n * n;
    this.seqPad = seqStride === dims.seq ? null : new Float32Array(n * seqStride);
    this.condPad = new Float32Array(batchCondRows * condStride);
    this.pairPad = hasPairTrack && pairStride !== dims.pair ? new Float32Array(nn * pairStride) : null;
    const nPad = Math.ceil(n / 16) * 16;
    this.nPad = nPad;
    // The slice and the arithmetic together; `chunkPlan` carries why.
    const wantTriF16 = Boolean(
      hasPairTrack && this.half && e.hasF16 && P % 128 === 0 && P <= 1024 && (!useTriMult || (T % 128 === 0 && T <= 512)),
    );
    const { triF16, R } = chunkPlan(nn, {
      wantF16: wantTriF16,
      chunkBytes: this.chunkBytes,
      pairDim: P,
      triMultC: T,
      pairTransInner: this.maxPairTransInner || 2 * P,
    });
    this.triF16 = triF16;
    this.R = R;
    this.xnF16 = Boolean(this.half && e.hasSubgroupMatrix && e.hasF16 && n <= 512 && D % 128 === 0 && D >= 256 && D <= 1024 && D / H === 64);
    const maxSwInner = Math.max(4 * D, ...w.layers.map((L) => L.swInner ?? 4 * D));
    const maxTcInner = Math.max(w.tc[0].inner, w.tc[1].inner);
    const hasAnyPairUpdate = hasPairTrack && this.spec.hasPairUpdate.some(Boolean);
    const hasAnyTri = hasAnyPairUpdate && useTriMult;
    const b = (label, floats) => e.buffer(label, floats);
    const B = (this.buf = {
      seqF: b('seqF', n * seqStride),
      condF: b('condF', batchCondRows * condStride),
      pairF: hasPairTrack ? b('pairF', nn * pairStride) : null,
      pairCondF: hasPairTrack && hasPairCond ? b('pairCondF', Math.max(1, dims.pairCond)) : null,
      c: b('c', batchCondRows * C),
      cTmp: b('cTmp', batchCondRows * C),
      cSw: b('cSw', batchCondRows * maxTcInner),
      condBuf: b('condBuf', this.nlayers * batchCondRows * condFloats),
      sInit: b('sInit', n * D),
      s: b('s', n * D),
      sT: b('sT', 2 * n * D),
      bias: hasPairTrack ? b('bias', H * nn) : null,
      bias2: hasPairTrack ? b('bias2', H * nn) : null,
      pp: hasPairTrack && this.pairWrite !== 'none' ? b('pp', n * 2 * P) : null,
      ...tokenBuffers(e, n, C, 'trunk', this.nlayers, batchCondRows, { tokenDim: D, nHeads: H, swInner: maxSwInner }),
      zInitStatic: hasPairTrack ? b('zInitStatic', triF16 ? Math.ceil((nn * P) / 2) : nn * P) : null,
      zInit: hasPairTrack ? b('zInit', triF16 ? Math.ceil((nn * P) / 2) : nn * P) : null,
      z: hasPairTrack ? b('z', triF16 ? Math.ceil((nn * P) / 2) : nn * P) : null,
      aT: hasAnyTri ? b('aT', triF16 ? Math.ceil((T * nPad * nPad) / 2) : T * nn) : null,
      bT: hasAnyTri ? b('bT', triF16 ? Math.ceil((T * nPad * nPad) / 2) : T * nn) : null,
      x: hasAnyTri ? b('x', triF16 ? Math.ceil((T * Math.ceil(nn / 4) * 4) / 2) : T * Math.ceil(nn / 4) * 4) : null,
      zc: hasPairTrack ? b('zc', triF16 ? Math.ceil((R * P) / 2) : R * P) : null,
      proj: null,
      xc: hasAnyTri ? b('xc', triF16 ? Math.ceil((R * T) / 2) : R * T) : null,
      gz: hasAnyTri ? b('gz', triF16 ? Math.ceil((nn * P) / 2) : nn * P) : null,
      triP: hasAnyTri && !this.triCanFuse ? b('triP', R * T) : null,
      triG: hasAnyTri && !this.triCanFuse ? b('triG', R * T) : null,
      phid: hasAnyPairUpdate
        ? b('phid', triF16 ? Math.ceil((R * this.maxPairTransInner) / 2) : R * this.maxPairTransInner)
        : null,
      zcond: hasPairTrack && hasPairCond ? b('zcond', this.pairCondDim) : null,
      zcondN: hasPairTrack && hasPairCond ? b('zcondN', this.pairCondDim) : null,
      zgb: hasPairTrack && hasPairCond ? b('zgb', 2 * P) : null,
      out: b('out', n * (this.outDim + 3 + this.latentDim)),
      simBuf: b('simBuf', 16 + n * (3 + this.latentDim)),
      emitBuf: b('emitBuf', 2 * n),
    });
    const normType = this.normType;
    this.blocks = new TokenBlocks(e, n, normType, B, batchCondRows, { tokenDim: D, nHeads: H });
    const chunks = [];
    for (let r0 = 0; r0 < nn; r0 += R) chunks.push([r0, Math.min(R, nn - r0)]);
    this.chunks = chunks;
    this.lastPairSrc = null;
    this.lastPairVersion = null;

    if (hasPairTrack) {
      const pairStatic = [];
      for (const [r0, rows] of chunks) {
        pairStatic.push(
          await e.linear({ x: B.pairF, w: w.pairLin, y: B.zInitStatic, rows, inC: pairStride, outC: P, cF16: triF16, xOff: r0 * pairStride, yOff: r0 * P }),
        );
      }
      this.pairStaticProgram = e.program(pairStatic);
    } else {
      this.pairStaticProgram = null;
    }

    // --- c (batched into batchCondRows), s_init, z_init ------------------------------------------------
    const init = [
      await e.linear({ x: B.condF, w: w.condLin, y: B.c, rows: batchCondRows, inC: condStride, outC: C }),
      ...(await this.blocks.swiglu(w.tc[0].sw, w.tc[0].out, B.c, B.cTmp, batchCondRows, C, w.tc[0].inner, null, B.cSw)),
      ...(await this.blocks.swiglu(w.tc[1].sw, w.tc[1].out, B.cTmp, B.c, batchCondRows, C, w.tc[1].inner, null, B.cSw)),
      ...(await this.blocks.precomputeCond(w.layers, B.c, B.condBuf)),
      await e.linear({ x: B.seqF, w: w.seqLin, y: B.sInit, rows: n, inC: seqStride, outC: D }),
    ];
    let initComputedLayer0Bias = false;
    if (hasPairTrack) {
      if (hasPairCond) {
        const PC = this.pairCondDim;
        init.push(
          // compact pair conditioning -> AdaLN gamma/beta, one row
          await e.linear({ x: B.pairCondF, w: w.pairCondLin, y: B.zcond, rows: 1, inC: dims.pairCond, outC: PC }),
          ...(normType === 'rms' && !w.pairCondLnB && !w.pairAdaln.normCondB && !w.pairAdaln.hasBetaBias
            ? (w.pairAdaln.gb.half && e.hasF16 && PC % 128 === 0 && PC <= 1024 && (2 * P) % 4 === 0
                ? [await e.linear({ x: B.zcond, w: w.pairAdaln.gb, y: B.zgb, rows: 1, inC: PC, outC: 2 * P, bias: w.pairAdaln.gbBias, inNorm: 'rmsPre', inNormW: w.pairCondLn })]
                : [
                    await e.norm({ type: 'rms', x: B.zcond, y: B.zcondN, rows: 1, width: PC, w: w.pairCondLn, preNorm: true }),
                    await e.linear({ x: B.zcondN, w: w.pairAdaln.gb, y: B.zgb, rows: 1, inC: PC, outC: 2 * P, bias: w.pairAdaln.gbBias }),
                  ])
            : [
                await e.norm({ type: normType, x: B.zcond, y: B.zcondN, rows: 1, width: PC, w: w.pairCondLn, b: w.pairCondLnB }),
                await e.norm({ type: normType, x: B.zcondN, y: B.zcond, rows: 1, width: PC, w: w.pairAdaln.normCond, b: w.pairAdaln.normCondB }),
                await e.linear({ x: B.zcond, w: w.pairAdaln.gbRaw, y: B.zgb, rows: 1, inC: PC, outC: 2 * P, bias: w.pairAdaln.gbBiasRaw }),
              ]),
        );
      }
      const l0 = w.layers[0];
      initComputedLayer0Bias = Boolean(
        hasPairCond && this.canFusePairDists && normType === 'rms' && !w.pairLnB &&
        P % 128 === 0 && H <= 16 && l0.toBias && !l0.pairNormB && !l0.toBiasB,
      );
      for (const [r0, rows] of chunks) {
        if (initComputedLayer0Bias) {
          init.push(
            await e.pairToBias({
              z: B.zInit,
              wBias: l0.toBias,
              bias: B.bias,
              zInitAda: { wLnBins: w.pairLnBins, gb: B.zgb, zStatic: B.zInitStatic, seqF: B.seqF, n, seqStride },
              zF16: triF16,
              biasF16: this.xnF16,
              rows,
              nn,
              P,
              H,
              dist: this.distCfg,
              r0,
            }),
          );
        } else if (this.canFusePairDists) {
          init.push(
            await e.zInitBinAdd({
              zStatic: B.zInitStatic,
              wLnBins: w.pairLnBins,
              seqF: B.seqF,
              zOut: B.zInit,
              rows,
              n,
              seqStride,
              P,
              dist: this.distCfg,
              r0,
              zF16: triF16,
            }),
            await e.norm({
              type: normType, x: B.zInit, y: B.zc, rows, width: P,
              w: w.pairLnW, b: w.pairLnB, inF16: triF16, outF16: triF16, xOff: r0 * P,
            }),
          );
          if (hasPairCond) {
            init.push(
              await e.norm({
                type: normType, x: B.zc, y: B.zInit, rows, width: P,
                inF16: triF16, outF16: triF16, yOff: r0 * P, adaln: { gb: B.zgb, off: 0, stride: 0 },
              }),
            );
          } else {
            const copyWords = triF16 ? Math.ceil((rows * P) / 2) : rows * P;
            const dstOff = triF16 ? Math.floor((r0 * P) / 2) : r0 * P;
            init.push(
              await e.map(
                'copy-zc-to-zinit',
                copyWords,
                [{ buffer: B.zc, type: 'u32' }, { buffer: B.zInit, write: true, type: 'u32' }],
                'b1[U(0u) + i] = b0[i];',
                [dstOff],
              ),
            );
          }
        } else if (hasPairCond) {
          init.push(
            await e.norm({
              type: normType, x: B.zInitStatic, y: B.zc, rows, width: P,
              w: w.pairLnW, b: w.pairLnB, inF16: triF16, outF16: triF16, xOff: r0 * P,
            }),
            await e.norm({
              type: normType, x: B.zc, y: B.zInit, rows, width: P,
              inF16: triF16, outF16: triF16, yOff: r0 * P, adaln: { gb: B.zgb, off: 0, stride: 0 },
            }),
          );
        } else {
          init.push(
            await e.norm({
              type: normType, x: B.zInitStatic, y: B.zInit, rows, width: P,
              w: w.pairLnW, b: w.pairLnB, inF16: triF16, outF16: triF16, xOff: r0 * P, yOff: r0 * P,
            }),
          );
        }
      }
    }
    this.initComputedLayer0Bias = initComputedLayer0Bias;
    this.initProgram = e.program(init);

    // --- one trunk pass for each c ---------------------------------------------------------------------
    const useHeadFast =
      normType === 'rms' && D % 128 === 0 && !w.heads[0].normB && !w.heads[0].linB && !w.heads[1].normB && !w.heads[1].linB;
    this.useHeadFast = useHeadFast;
    this.passPrograms = [];
    this.extraPassPrograms = new Map();
    const passConfigs = [
      [true, false],
      [false, false],
      [false, true],
      [true, true],
    ];
    for (const [firstCycle, hasNextCycle] of passConfigs) {
      if (!this.spec.heads.recycling && (!firstCycle || hasNextCycle)) {
        this.passPrograms.push(null);
        continue;
      }
      this.passPrograms.push(await this._buildPassProgram(firstCycle, hasNextCycle, firstCycle ? 0 : 1));
    }

    // --- heads -------------------------------------------------------------------------------------------
    const fastDim = 3 + this.latentDim;
    const headFastSteps = useHeadFast
      ? [await e.headFast({ s: B.s, wLin: w.headsFastLin, out: B.out, n, D, latentDim: this.latentDim })]
      : [
          await e.norm({ type: normType, x: B.s, y: B.xn, rows: n, width: D, w: w.heads[0].norm, b: w.heads[0].normB }),
          await e.linear({ x: B.xn, w: w.heads[0].lin, bias: w.heads[0].linB, y: B.out, rows: n, inC: D, outC: 3, yOff: 0 }),
          await e.norm({ type: normType, x: B.s, y: B.xn, rows: n, width: D, w: w.heads[1].norm, b: w.heads[1].normB }),
          await e.linear({ x: B.xn, w: w.heads[1].lin, bias: w.heads[1].linB, y: B.out, rows: n, inC: D, outC: this.latentDim, yOff: 3 * n }),
        ];
    const heads = [...headFastSteps];
    if (w.heads[2]) {
      if (!useHeadFast) {
        heads.push(await e.norm({ type: normType, x: B.s, y: B.xn, rows: n, width: D, w: w.heads[2].norm, b: w.heads[2].normB }));
      }
      heads.push(await e.linear({ x: B.xn, w: w.heads[2].lin, bias: w.heads[2].linB, y: B.out, rows: n, inC: D, outC: this.nTypes, yOff: fastDim * n }));
    }
    this.headProgram = e.program(heads);
    this.headFastProgram = e.program(headFastSteps);
    this.insertionProgram = w.insQ && w.insK
      ? e.program([
          await e.linear({ x: B.s, w: w.insQ, y: B.sT, rows: n, inC: D, outC: D, label: 'ins_q' }),
          await e.linear({ x: B.s, w: w.insK, y: B.xn, rows: n, inC: D, outC: D, label: 'ins_k' }),
          await e.gemm({
            m: n, n, k: D, a: B.sT, b: B.xn, c: B.logits, alpha: 1 / Math.sqrt(D),
            A: { m: D, k: 1 }, B: { n: D, k: 1 }, C: { m: n, n: 1 }, label: 'ins_logits',
          }),
        ])
      : null;
    const bbIsX1 = this.spec.outputParameterization.bb_ca === 'x_1' ? 1 : 0;
    const latIsX1 = this.spec.outputParameterization.local_latents === 'x_1' ? 1 : 0;
    this.simStepProgram = e.program([
      await e.map(
        'sim-step',
        n * fastDim,
        [
          { buffer: B.seqF, write: true },
          { buffer: B.out, write: true },
          { buffer: B.simBuf },
          { buffer: B.emitBuf, type: 'u32' },
        ],
        `let n = U(0u);
  let stride = U(1u);
  let latDim = U(2u);
  let outDim = U(3u);
  let isBb = i < n * 3u;
  let j = select(i - n * 3u, i, isBb);
  let tok = select(j / latDim, j / 3u, isBb);
  let c = select(j % latDim, j % 3u, isBb);
  let em = b3[select(n + tok, tok, isBb)];
  let seqIdx = tok * stride + select(3u, 0u, isBb) + c;
  var x_next = 0.0;
  var x1 = 0.0;
  if (em != 0u) {
    let pBase = select(6u, 0u, isBb);
    let t = b2[pBase];
    let dt = b2[pBase + 1u];
    let gt = b2[pBase + 2u];
    let r = b2[pBase + 3u];
    let sd = b2[pBase + 4u];
    let stoch = b2[pBase + 5u];
    let x_i = b0[seqIdx];
    let raw = b1[i];
    let isX1 = select(U(5u), U(4u), isBb) != 0u;
    let v_i = select(raw, (raw - x_i) / (1.0 - t + 1e-5), isX1);
    x1 = select(x_i + (1.0 - t) * v_i, raw, isX1);
    if (t > 0.0) {
      let eps_i = b2[16u + i];
      let score = (t * v_i - x_i) / max(1.0 - t, 1e-7);
      let ss = score * r;
      let vs = (x_i + (1.0 - t) * ss) / max(t, 1e-7);
      let delta = select(vs * dt, (vs + gt * ss) * dt + sd * eps_i, stoch != 0.0);
      x_next = x_i + delta;
    } else {
      x_next = x_i;
    }
  }
  b0[seqIdx] = x_next;
  b1[i] = x_next;
  b1[n * outDim + i] = x1;`,
        [n, seqStride, this.latentDim, this.outDim, bbIsX1, latIsX1],
      ),
    ]);
  }

  /** One token layer with the pair bias `[H, n, n] = to_bias(norm(z))`. */
  async attentionLayer(i, condBuf, opts = {}) {
    const e = this.engine;
    const { P, H, xnF16, hasPairTrack } = this;
    const nn = this.n * this.n;
    const B = this.buf;
    const L = this.w.layers[i];
    if (!hasPairTrack || !L.toBias) {
      return this.blocks.layer(L, B.s, condBuf, i, null, [], opts);
    }
    const zBuf = opts.useZInit ? B.zInit : B.z;
    if (opts.reuseInitBias) {
      return this.blocks.layer(L, B.s, condBuf, i, B.bias, [], opts);
    }
    if (L.usesBias2) {
      return this.blocks.layer(L, B.s, condBuf, i, B.bias2, [], opts);
    }
    if (this.normType !== 'rms' || L.pairNormB || L.toBiasB || P % 128 !== 0 || H > 16) {
      const biasSteps = [];
      for (const [r0, rows] of this.chunks) {
        biasSteps.push(
          await e.norm({
            type: this.normType, x: zBuf, y: B.zc, rows, width: P,
            w: L.pairNormW, b: L.pairNormB, inF16: this.triF16, outF16: this.triF16, xOff: r0 * P,
          }),
          await e.gemm({
            m: rows, n: H, k: P, a: B.zc, b: L.toBiasRaw, c: B.bias, bias: L.toBiasB,
            f16: L.half, aF16: this.triF16, cF16: xnF16,
            A: { off: 0, m: P, k: 1 }, B: { n: P, k: 1 }, C: { off: r0, m: 1, n: nn },
            label: 'pairToBias-ln',
          }),
        );
      }
      return this.blocks.layer(L, B.s, condBuf, i, B.bias, biasSteps, opts);
    }
    const dual = Boolean(L.toBiasDual);
    const outZc = opts.fuseFinalZc
      ? { wZc: this.w.zCycNormScaled, zc: B.zc, f16: this.triF16 }
      : null;
    const biasSteps = [];
    for (const [r0, rows] of this.chunks) {
      biasSteps.push(
        await e.pairToBias({
          z: zBuf,
          wBias: dual ? L.toBiasDual : L.toBias,
          bias: B.bias,
          bias2: dual ? B.bias2 : null,
          outZc,
          zF16: this.triF16,
          biasF16: xnF16,
          rows,
          nn,
          P,
          H,
          dist: this.distCfg,
          r0,
        }),
      );
    }
    return this.blocks.layer(L, B.s, condBuf, i, B.bias, biasSteps, opts);
  }

  /**
   * The `rows` pair rows of `gz` starting at `r0`, as a binding view.
   * `chunkPlan` aligns `r0 * rowBytes` to WebGPU's 256-byte storage buffer offset requirement.
   */
  gzView(r0, rows) {
    const { P } = this;
    const rowBytes = this.triF16 ? (P / 2) * 4 : P * 4;
    return { buffer: this.buf.gz, offsetBytes: r0 * rowBytes, sizeBytes: rows * rowBytes };
  }

  async triangle(t, incoming, fusePairWrite = false, zIn = null, splitPp = false) {
    const e = this.engine;
    const { n, nPad, P, T, pairWrite, triMultGate } = this;
    const nn = n * n;
    const nnPad = n * nPad;
    const B = this.buf;
    const xBatchStride = Math.ceil(nn / 4) * 4;
    if (!t.fused) {
      const gateExpr = triMultGate === 'silu' ? '(gv / (1.0 + exp(-gv)))' : '(1.0 / (1.0 + exp(-gv)))';
      const steps = [];
      for (const [r0, rows] of this.chunks) {
        const lnSteps = fusePairWrite
          ? [
              await e.pairWriteLnIn({ z: B.z, zIn, pp: B.pp, rows, n, P, pairWrite, r0, splitPp }),
              await e.norm({ type: 'ln', x: B.z, y: B.zc, rows, width: P, w: t.lnIn, b: t.lnInB, xOff: r0 * P }),
            ]
          : [await e.norm({ type: 'ln', x: B.z, y: B.zc, rows, width: P, w: t.lnIn, b: t.lnInB, xOff: r0 * P })];
        steps.push(
          ...lnSteps,
          await e.linear({ x: B.zc, w: t.ap, bias: t.apB, y: B.triP, rows, inC: P, outC: T }),
          await e.linear({ x: B.zc, w: t.ag, bias: t.agB, y: B.triG, rows, inC: P, outC: T }),
          await e.map(
            `tri-unfused-ab-${triMultGate}`,
            rows * T,
            [{ buffer: B.triP }, { buffer: B.triG }, { buffer: B.aT, write: true }],
            `let r = i / U(0u);
  let c = i % U(0u);
  let gv = b1[i];
  b2[c * U(1u) + U(2u) + r] = b0[i] * ${gateExpr};`,
            [T, nn, r0],
          ),
          await e.linear({ x: B.zc, w: t.bp, bias: t.bpB, y: B.triP, rows, inC: P, outC: T }),
          await e.linear({ x: B.zc, w: t.bg, bias: t.bgB, y: B.triG, rows, inC: P, outC: T }),
          await e.map(
            `tri-unfused-ab-${triMultGate}`,
            rows * T,
            [{ buffer: B.triP }, { buffer: B.triG }, { buffer: B.bT, write: true }],
            `let r = i / U(0u);
  let c = i % U(0u);
  let gv = b1[i];
  b2[c * U(1u) + U(2u) + r] = b0[i] * ${gateExpr};`,
            [T, nn, r0],
          ),
          await e.linear({ x: B.zc, w: t.g, bias: t.gB, y: B.gz, rows, inC: P, outC: P, yOff: r0 * P }),
          await e.map(
            `tri-unfused-gz-${triMultGate}`,
            rows * P,
            [{ buffer: B.gz, write: true }],
            `let idx = U(0u) + i;
  let gv = b0[idx];
  b0[idx] = ${gateExpr};`,
            [r0 * P],
          ),
        );
      }
      const opA = incoming ? { s0: nn, m: 1, k: n } : { s0: nn, m: n, k: 1 };
      const opB = incoming ? { s0: nn, n: 1, k: n } : { s0: nn, n: n, k: 1 };
      steps.push(await e.gemm({ m: n, n, k: n, a: B.aT, b: B.bT, c: B.x, batches: [T, 1], f16: this.half,
        A: opA, B: opB, C: { s0: xBatchStride, m: n, n: 1 }, label: incoming ? 'tri-in' : 'tri-out' }));
      for (const [r0, rows] of this.chunks) {
        steps.push(
          await e.transposeLnOut({ x: B.x, y: B.xc, rows, nn: xBatchStride, w: t.lnOut, b: t.lnOutB, T, r0 }),
          await e.linear({ x: B.xc, w: t.z, bias: t.zB, y: B.z, rows, inC: T, outC: P, yOff: r0 * P,
            gate: { sc: B.gz, off: r0 * P, stride: P, sigmoid: false } }),
        );
      }
      return steps;
    }
    if (this.chunks.length === 1) {
      const triF16 = this.triF16;
      const stride = triF16 ? nPad : n;
      const batchStride = triF16 ? nnPad : nn;
      const lnSteps = fusePairWrite
        ? (t.lnInB
            ? [
                await e.pairWriteLnIn({ z: B.z, zIn, pp: B.pp, rows: nn, n, P, pairWrite, outF16: triF16, splitPp }),
                await e.norm({ type: 'ln', x: B.z, y: B.zc, rows: nn, width: P, w: t.lnIn, b: t.lnInB, inF16: triF16, outF16: triF16, transposeN: incoming ? n : 0 }),
              ]
            : [await e.pairWriteLnIn({ z: B.z, zIn, pp: B.pp, zc: B.zc, w: t.lnIn, rows: nn, n, P, pairWrite, outF16: triF16, splitPp })])
        : [await e.norm({ type: 'ln', x: B.z, y: B.zc, rows: nn, width: P, w: t.lnIn, b: t.lnInB, inF16: triF16, outF16: triF16, transposeN: incoming ? n : 0 })];
      return [
        ...lnSteps,
        await e.triProjG({ x: B.zc, w: t.projG, bias: t.projGB, aT: B.aT, bT: B.bT, gz: B.gz, rows: nn, P, T, gate: triMultGate, incoming, n, nPad: stride, aF16: triF16, outF16: triF16 }),
        await e.gemm({ m: n, n, k: stride, a: B.aT, b: B.bT, c: B.x, batches: [T, 1], f16: this.half, aF16: triF16, cF16: triF16,
          A: { s0: batchStride, m: stride, k: 1 }, B: { s0: batchStride, n: stride, k: 1 }, C: { s0: xBatchStride, m: n, n: 1 }, label: incoming ? 'tri-in' : 'tri-out' }),
        await e.transposeLnOut({ x: B.x, y: B.xc, rows: nn, nn: xBatchStride, w: t.lnOut, b: t.lnOutB, T, inF16: triF16, outF16: triF16 }),
        await e.linear({ x: B.xc, w: t.z, bias: t.zB, y: B.z, rows: nn, inC: T, outC: P, aF16: triF16, cF16: triF16, gate: { sc: B.gz, off: 0, stride: P, sigmoid: false, f16: triF16 } }),
      ];
    }
    const triF16 = this.triF16;
    const stride = triF16 ? nPad : n;
    const batchStride = triF16 ? nPad * nPad : nn;
    const steps = [];
    for (const [r0, rows] of this.chunks) {
      const lnSteps = fusePairWrite
        ? (t.lnInB
            ? [
                await e.pairWriteLnIn({ z: B.z, zIn, pp: B.pp, rows, n, P, pairWrite, r0, splitPp, outF16: triF16 }),
                await e.norm({ type: 'ln', x: B.z, y: B.zc, rows, width: P, w: t.lnIn, b: t.lnInB, xOff: r0 * P, inF16: triF16, outF16: triF16 }),
              ]
            : [await e.pairWriteLnIn({ z: B.z, zIn, pp: B.pp, zc: B.zc, w: t.lnIn, rows, n, P, pairWrite, r0, splitPp, outF16: triF16 })])
        : [await e.norm({ type: 'ln', x: B.z, y: B.zc, rows, width: P, w: t.lnIn, b: t.lnInB, xOff: r0 * P, inF16: triF16, outF16: triF16 })];
      steps.push(
        ...lnSteps,
        await e.triProjG({
          x: B.zc, w: t.projG, bias: t.projGB, aT: B.aT, bT: B.bT, gz: this.gzView(r0, rows), rows,
          P, T, gate: triMultGate, n, nPad: stride, batchStride, rowOff: r0, incoming: false, aF16: triF16, outF16: triF16,
        }),
      );
    }
    // The transpose lives here now, as two strides rather than a pass over the data.
    const opA = incoming ? { s0: batchStride, m: 1, k: stride } : { s0: batchStride, m: stride, k: 1 };
    const opB = incoming ? { s0: batchStride, n: 1, k: stride } : { s0: batchStride, n: stride, k: 1 };
    steps.push(await e.gemm({ m: n, n, k: stride, a: B.aT, b: B.bT, c: B.x, batches: [T, 1], f16: this.half, aF16: triF16, cF16: triF16,
      A: opA, B: opB, C: { s0: xBatchStride, m: n, n: 1 }, label: incoming ? 'tri-in' : 'tri-out' }));
    for (const [r0, rows] of this.chunks) {
      steps.push(
        await e.transposeLnOut({ x: B.x, y: B.xc, rows, nn: xBatchStride, w: t.lnOut, b: t.lnOutB, T, r0, inF16: triF16, outF16: triF16 }),
        await e.linear({ x: B.xc, w: t.z, bias: t.zB, y: B.z, rows, inC: T, outC: P, yOff: r0 * P, aF16: triF16, cF16: triF16,
          gate: { sc: this.gzView(r0, rows), off: 0, stride: P, sigmoid: false, f16: triF16 } }),
      );
    }
    return steps;
  }

  async pairUpdate(i, useZInit = false, skipLn = false) {
    const e = this.engine;
    const { n, D, P, pairWrite, useTriMult, triF16 } = this;
    const nn = n * n;
    const B = this.buf;
    const Q = this.w.pairs[i];
    const hasPw = pairWrite !== 'none';
    const splitPp =
      hasPw && n <= 512 && !Q.linXB && D >= 768 && 2 * P >= 256 && 2 * P <= 1024 && D % 64 === 0 && (2 * P) % 64 === 0 && P % 128 === 0
        ? (D >= 3072 ? 8 : 4)
        : 0;
    const steps = [];
    if (hasPw) {
      if (!skipLn) {
        steps.push(await e.norm({ type: 'ln', x: B.s, y: B.sT, rows: n, width: D, w: Q.lnW, b: Q.lnB }));
      }
      steps.push(
        await e.linear({ x: B.sT, w: Q.linX, bias: Q.linXB, y: B.pp, rows: n, inC: D, outC: 2 * P, skipSplitReduce: Boolean(splitPp) }),
      );
    } else if (useZInit) {
      const copyWords = triF16 ? Math.ceil((nn * P) / 2) : nn * P;
      steps.push(
        await e.map(
          'copy-z-init',
          copyWords,
          [{ buffer: B.zInit, type: 'u32' }, { buffer: B.z, write: true, type: 'u32' }],
          'b1[i] = b0[i];',
        ),
      );
    }
    if (useTriMult) {
      steps.push(
        ...(await this.triangle(Q.out, false, hasPw, hasPw && useZInit ? B.zInit : null, splitPp)),
        ...(await this.triangle(Q.in, true, false)),
      );
    } else if (hasPw) {
      for (const [r0, rows] of this.chunks) {
        steps.push(
          await e.pairWriteLnIn({ z: B.z, zIn: useZInit ? B.zInit : null, pp: B.pp, rows, n, P, pairWrite, outF16: triF16, splitPp, r0 }),
        );
      }
    }
    const trInner = Q.trInner;
    for (const [r0, rows] of this.chunks) {
      if (triF16 && Q.l1Fused) {
        steps.push(
          await e.linear({ x: B.z, w: Q.l1Fused.w, y: B.phid, rows, inC: P, outC: trInner, bias: Q.l1Fused.b, act: 'relu', inNorm: 'ln', aF16: true, cF16: true, xOff: r0 * P }),
          await e.linear({ x: B.phid, w: Q.l2, y: B.z, rows, inC: trInner, outC: P, bias: Q.l2B, accumulate: true, aF16: true, cF16: true, yOff: r0 * P }),
        );
      } else {
        steps.push(
          await e.norm({ type: 'ln', x: B.z, y: B.zc, rows, width: P, w: Q.trLnW, b: Q.trLnB, inF16: triF16, outF16: triF16, xOff: r0 * P }),
          await e.linear({ x: B.zc, w: Q.l1, y: B.phid, rows, inC: P, outC: trInner, bias: Q.l1B, act: 'relu', aF16: triF16, cF16: triF16 }),
          await e.linear({ x: B.phid, w: Q.l2, y: B.z, rows, inC: trInner, outC: P, bias: Q.l2B, accumulate: true, aF16: triF16, cF16: triF16, yOff: r0 * P }),
        );
      }
    }
    return steps;
  }

  /** s = s_init + Lin(Norm(s)), z = z_init + Lin(Norm(z)) (zero-initialised on cycle 0 -> fused into layer 0). */
  async recycleIn(firstCycle = false, nextNorm = null) {
    const e = this.engine;
    const { n, D, P, hasPairTrack } = this;
    const B = this.buf;
    const w = this.w;
    if (firstCycle) {
      return [];
    }
    const steps = [
      await e.linear({ x: B.sT, w: w.sCycProj, y: B.s, rows: n, inC: D, outC: D,
        gate: { sc: B.sInit, off: 0, stride: D, addOnly: true }, nextNorm }),
    ];
    if (!hasPairTrack || !w.zCycProj) return steps;
    const triF16 = this.triF16;
    for (const [r0, rows] of this.chunks) {
      if (this.chunks.length > 1) {
        steps.push(
          await e.norm({ type: this.normType, x: B.z, y: B.zc, rows, width: P, w: w.zCycNorm, b: w.zCycNormB, inF16: triF16, outF16: triF16, xOff: r0 * P }),
        );
      }
      steps.push(
        await e.linear({ x: B.zc, w: w.zCycProj, y: B.z, rows, inC: P, outC: P, aF16: triF16, cF16: triF16, yOff: r0 * P,
          gate: { sc: B.zInit, off: r0 * P, stride: P, addOnly: true, f16: triF16 } }),
      );
    }
    return steps;
  }

  /**
   * One network evaluation.
   * @param {{seq: Float32Array, cond0: Float32Array, cond1?: Float32Array, condCycles?: Float32Array[], pair?: Float32Array, pairCond?: Float32Array}} f
   *   pre-projection features (`shared/rfd4p/features.js`): cond0 without, cond1/condCycles with recycle-remaining conditioning
   * @param {number} nRecycle total trunk passes (>= 1)
   * @param {{insertion?: boolean}} [opts]
   * @returns {Promise<{bb_ca: Float32Array, local_latents: Float32Array, logits: Float32Array, insertion?: Float32Array}>}
   */
  async forward(n, f, nRecycle, opts = {}) {
    const totalCycles = Math.max(1, nRecycle);
    if (totalCycles > 1 && !this.spec.heads.recycling) {
      throw new Error(`rfd4p trunk: nRecycle=${totalCycles} requested but model has no recycling weights`);
    }
    const dims = {
      seq: this.seqDim,
      cond: this.condDim,
      pair: this.pairDim,
      pairCond: f.pairCond?.length ?? 0,
    };
    const isCondUniform = (c) => {
      if (c.uniform !== undefined) return c.uniform;
      if (c.length === dims.cond) return true;
      for (let i = 1; i < n; i += 1) {
        const r = i * dims.cond;
        for (let k = 0; k < dims.cond; k += 1) {
          if (c[r + k] !== c[k]) return false;
        }
      }
      return true;
    };
    // Deduplicate per-cycle conditioning vectors into compact GPU slots (2 slots in the standard case).
    const slotConds = [];
    const cycleSlots = [];
    if (Array.isArray(f.condCycles) && f.condCycles.length >= totalCycles) {
      for (let cy = 0; cy < totalCycles; cy += 1) {
        const raw = f.condCycles[cy];
        let idx = slotConds.indexOf(raw);
        if (idx === -1) {
          idx = slotConds.length;
          slotConds.push(raw);
        }
        cycleSlots.push(idx);
      }
    } else {
      slotConds.push(f.cond0);
      if (f.cond1 && totalCycles > 1) slotConds.push(f.cond1);
      for (let cy = 0; cy < totalCycles; cy += 1) {
        cycleSlots.push(cy === 0 ? 0 : (slotConds.length > 1 ? 1 : 0));
      }
    }
    const condSlots = Math.max(2, slotConds.length, opts.minCondSlots ?? 0);
    const condUniform = slotConds.every(isCondUniform);
    await this.record(n, dims, condUniform, condSlots);
    const e = this.engine;
    const B = this.buf;
    const { seqStride, condStride, pairStride, condRows, hasPairTrack, hasPairCond } = this;
    if (f.seq) {
      if (f.seq.length === n * seqStride) {
        e.write(B.seqF, f.seq);
      } else {
        for (let i = 0; i < n; i += 1) {
          this.seqPad.set(f.seq.subarray(i * dims.seq, (i + 1) * dims.seq), i * seqStride);
        }
        e.write(B.seqF, this.seqPad);
      }
    }
    if (opts.emit) {
      const emitU32 = new Uint32Array(2 * n);
      emitU32.set(opts.emit.bb_ca, 0);
      emitU32.set(opts.emit.local_latents, n);
      e.write(B.emitBuf, emitU32);
    }
    if (opts.simBuf) {
      e.write(B.simBuf, opts.simBuf);
    }
    if (condRows === 1) {
      for (let sIdx = 0; sIdx < slotConds.length; sIdx += 1) {
        this.condPad.set(slotConds[sIdx].subarray(0, dims.cond), sIdx * condStride);
      }
    } else {
      for (let sIdx = 0; sIdx < slotConds.length; sIdx += 1) {
        const src = slotConds[sIdx];
        const base = sIdx * n;
        for (let i = 0; i < n; i += 1) {
          this.condPad.set(src.subarray(i * dims.cond, (i + 1) * dims.cond), (base + i) * condStride);
        }
      }
    }
    e.write(B.condF, this.condPad);
    let needPairStatic = false;
    const pairVersion = f.pairVersion ?? f.pair?._pairVersion ?? null;
    if (
      hasPairTrack &&
      f.pair &&
      (pairVersion === null || this.lastPairSrc !== f.pair || this.lastPairVersion !== pairVersion)
    ) {
      this.lastPairSrc = f.pair;
      this.lastPairVersion = pairVersion;
      needPairStatic = true;
      const nn = n * n;
      if (f.pair.length === nn * pairStride) {
        e.write(B.pairF, f.pair);
      } else {
        const dPair = dims.pair;
        const src = f.pair;
        const dst = this.pairPad;
        for (let i = 0; i < nn; i += 1) {
          const s0 = i * dPair;
          const d0 = i * pairStride;
          for (let k = 0; k < dPair; k += 1) dst[d0 + k] = src[s0 + k];
        }
        e.write(B.pairF, this.pairPad);
      }
    }
    if (hasPairTrack && hasPairCond && f.pairCond?.length) {
      e.write(B.pairCondF, f.pairCond);
    }
    const wantLogits = opts.logits !== false && Boolean(this.w.heads[2]);
    const passes = needPairStatic && this.pairStaticProgram ? [this.pairStaticProgram, this.initProgram] : [this.initProgram];
    for (let cycle = 0; cycle < totalCycles; cycle += 1) {
      const firstCycle = cycle === 0;
      const hasNext = cycle + 1 < totalCycles;
      const slot = cycleSlots[cycle];
      if ((firstCycle && slot === 0) || (!firstCycle && slot === 1)) {
        passes.push(this.passPrograms[firstCycle ? (hasNext ? 3 : 0) : (hasNext ? 2 : 1)]);
      } else {
        const key = `${slot}:${firstCycle ? 1 : 0}:${hasNext ? 1 : 0}`;
        let prog = this.extraPassPrograms.get(key);
        if (!prog) {
          prog = await this._buildPassProgram(firstCycle, hasNext, slot);
          this.extraPassPrograms.set(key, prog);
        }
        passes.push(prog);
      }
    }
    passes.push(wantLogits ? this.headProgram : this.headFastProgram);
    if (opts.insertion && this.insertionProgram) passes.push(this.insertionProgram);
    if (opts.simBuf) {
      passes.push(this.simStepProgram);
      if (opts.readback === false) {
        e.run(passes);
        return null;
      }
    }
    const fastDim = 3 + this.latentDim;
    const outDim = this.outDim;
    const readFloats = opts.simBuf ? n * (outDim + fastDim) : n * (wantLogits ? outDim : fastDim);
    const out = await e.runAndRead(passes, B.out, readFloats);
    const insertion = opts.insertion && this.insertionProgram ? await e.read(B.logits, n * n) : undefined;
    const bb = out.subarray(0, n * 3);
    const ll = out.subarray(n * 3, n * fastDim);
    const logits = wantLogits ? out.subarray(n * fastDim, n * outDim) : undefined;
    const x1 = opts.simBuf
      ? { bb_ca: out.subarray(n * outDim, n * (outDim + 3)), local_latents: out.subarray(n * (outDim + 3), n * (outDim + fastDim)) }
      : undefined;
    return { bb_ca: bb, local_latents: ll, logits, insertion, x1 };
  }

  /** Debug: read a named activation buffer. */
  async read(name, floats) {
    const { C } = this;
    if (name === 'c0') {
      if (this.condRows === 1) {
        const row0 = await this.engine.read(this.buf.c, C);
        const out = new Float32Array(floats);
        for (let o = 0; o < floats; o += C) out.set(row0, o);
        return out;
      }
      return this.engine.read(this.buf.c, floats);
    }
    if ((name === 'z' || name === 'zInit' || name === 'zInitStatic') && this.triF16) {
      const raw = await this.engine.read(this.buf[name], Math.ceil(floats / 2));
      const u16 = new Uint16Array(raw.buffer, raw.byteOffset, floats);
      const out = new Float32Array(floats);
      const ab = new ArrayBuffer(4);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      for (let i = 0; i < floats; i += 1) {
        const h = u16[i];
        const s = (h & 0x8000) << 16;
        const e = (h >> 10) & 0x1f;
        const m = h & 0x03ff;
        if (e === 0) {
          out[i] = m === 0 ? 0 : (s ? -1 : 1) * Math.pow(2, -14) * (m / 1024);
        } else if (e === 31) {
          out[i] = m ? NaN : (s ? -Infinity : Infinity);
        } else {
          u32[0] = s | ((e + 112) << 23) | (m << 13);
          out[i] = f32[0];
        }
      }
      return out;
    }
    return this.engine.read(this.buf[name], floats);
  }

  destroy() {
    this.engine.destroy();
  }
}
