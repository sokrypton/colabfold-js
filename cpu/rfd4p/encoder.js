/**
 * CPU reference for the RFD4-Proteina autoencoder encoder (`AutoEncoder.encode` +
 * `EncoderTransformer.forward`, upstream `partial_autoencoder/`), on an upstream-layout batch.
 */

import { aeMasks } from './decoder.js';
import {
  applyPairToSingle,
  layerNorm,
  linearLayer,
  multiheadAttnAndTransition,
  pairReprUpdate,
  swiGluTransition,
} from './reference.js';
import { pairFeatures } from '../../shared/rfd4p/features.js';
import { resolveAutoencoderSpec, toCpuNormType } from '../../shared/rfd4p/model-spec.js';

const PREFIX = 'autoencoder.encoder';

function data(batch, key) {
  const v = batch[key];
  if (!v) throw new Error(`batch is missing '${key}'`);
  return v.data ?? v;
}

function optionalData(batch, key) {
  const v = batch[key];
  return v ? (v.data ?? v) : null;
}

function getWeightEntry(weights, key) {
  const map = weights?.tensors ?? weights ?? {};
  const w = map[`${PREFIX}.${key}`];
  if (!w) throw new Error(`missing weight ${PREFIX}.${key}`);
  return { data: w.data ?? w, shape: Array.isArray(w.shape) ? w.shape : null };
}

function getWeight(weights, key) {
  return getWeightEntry(weights, key).data;
}

function getOptionalWeight(weights, key) {
  const map = weights?.tensors ?? weights ?? {};
  const w = map[`${PREFIX}.${key}`];
  return w ? (w.data ?? w) : null;
}

/**
 * Encoder input features (`init_repr_factory`, `feats_seq` order: `token_type`, `x1_a37coors_nm`,
 * `x1_a37coors_nm_rel`, `chain_idx_seq`, `incident_bond_type_counts`,
 * `atom37_element_charge_embedding`), `[n, 1587]`, before `linear_out`.
 */
export function encoderSeqFeatures(batch, { n, weights, cfg = {}, feats: featsOpt = null }) {
  const c = cfg ?? {};
  const featsList = c.feats_seq ?? featsOpt ?? [];
  const pad = data(batch, 'padding_mask');
  const tokenType = optionalData(batch, 'token_type');
  const atomMask =
    optionalData(batch, 'atom37_mask') ??
    optionalData(batch, 'coord_mask') ??
    optionalData(batch, 'atom_mask');
  const coorsNm = optionalData(batch, 'coords_nm')
    ?? optionalData(batch, 'atom_coors_nm')
    ?? (batch.coords ? Float32Array.from(data(batch, 'coords'), (v) => Math.fround(v / 10)) : null);
  const chainIid = optionalData(batch, 'chain_iid');
  const bondCounts = optionalData(batch, 'incident_bond_type_counts');
  const gtElement = optionalData(batch, 'ground_truth_element');
  const charge = optionalData(batch, 'charge');

  const ttFallback = c.token_type_emb_dim ?? 32;
  const elFallback = c.element_emb_dim ?? 8;
  const chFallback = c.charge_emb_dim ?? 16;
  const resolved = featsList.map((f, idx) => {
    if (f === 'token_type') {
      const e = getWeightEntry(weights, `init_repr_factory.feat_creators.${idx}.embedding.weight`);
      return { f, dim: e.shape?.[1] ?? ttFallback, tab: e.data };
    }
    if (f === 'x1_a37coors_nm' || f === 'x1_a37coors_nm_rel' || f === 'atom_coors') return { f, dim: 37 * 4 };
    if (f === 'chain_idx_seq') return { f, dim: 1 };
    if (f === 'incident_bond_type_counts') return { f, dim: 37 * 10 };
    if (f === 'atom37_element_charge_embedding') {
      const el = getWeightEntry(weights, `init_repr_factory.feat_creators.${idx}.element_embedding.weight`);
      const ch = getWeightEntry(weights, `init_repr_factory.feat_creators.${idx}.charge_embedding.weight`);
      const elDim = el.shape?.[1] ?? elFallback;
      const chDim = ch.shape?.[1] ?? chFallback;
      return { f, dim: 37 * (elDim + chDim), elTab: el.data, elDim, chTab: ch.data, chDim };
    }
    throw new Error(`encoder feature ${f} not implemented`);
  });
  const fdim = resolved.reduce((s, r) => s + r.dim, 0);
  const feats = new Float32Array(n * fdim);

  for (let i = 0; i < n; i += 1) {
    if (!pad[i]) continue;
    let o = i * fdim;
    for (const r of resolved) {
      const f = r.f;
      if (f === 'token_type') {
        const tt = tokenType ? tokenType[i] : 0;
        for (let k = 0; k < r.dim; k += 1) feats[o + k] = r.tab[tt * r.dim + k];
      } else if (f === 'x1_a37coors_nm' || f === 'x1_a37coors_nm_rel' || f === 'atom_coors') {
        if (coorsNm && atomMask) {
          const rel = f === 'x1_a37coors_nm_rel';
          // Unmodelled atoms have no finite coordinates and count as absent so NaN never spreads through the encoder.
          const placed = (s) => atomMask[s] && Number.isFinite(coorsNm[s * 3]) && Number.isFinite(coorsNm[s * 3 + 1]) && Number.isFinite(coorsNm[s * 3 + 2]);
          const caMask = placed(i * 37 + 1) ? 1 : 0;
          const caBase = (i * 37 + 1) * 3;
          const ca0 = rel && caMask ? coorsNm[caBase] : 0;
          const ca1 = rel && caMask ? coorsNm[caBase + 1] : 0;
          const ca2 = rel && caMask ? coorsNm[caBase + 2] : 0;
          for (let a = 0; a < 37; a += 1) {
            const m = placed(i * 37 + a) ? 1 : 0;
            if (m) {
              const b = (i * 37 + a) * 3;
              feats[o + a * 3] = Math.fround(coorsNm[b] - ca0);
              feats[o + a * 3 + 1] = Math.fround(coorsNm[b + 1] - ca1);
              feats[o + a * 3 + 2] = Math.fround(coorsNm[b + 2] - ca2);
            }
            feats[o + 111 + a] = m;
          }
        }
      } else if (f === 'chain_idx_seq') {
        feats[o] = chainIid ? chainIid[i] : 0;
      } else if (f === 'incident_bond_type_counts') {
        if (bondCounts && atomMask) {
          for (let a = 0; a < 37; a += 1) {
            if (!atomMask[i * 37 + a]) continue;
            const b = (i * 37 + a) * 10;
            for (let k = 0; k < 10; k += 1) feats[o + a * 10 + k] = bondCounts[b + k];
          }
        }
      } else if (f === 'atom37_element_charge_embedding') {
        const { elTab, elDim, chTab, chDim } = r;
        const slotDim = elDim + chDim;
        const maxEl = Math.max(0, Math.floor(elTab.length / elDim) - 1);
        const maxCh = Math.max(0, Math.floor(chTab.length / chDim) - 1);
        if (atomMask && gtElement && charge) {
          for (let a = 0; a < 37; a += 1) {
            if (!atomMask[i * 37 + a]) continue;
            const slot = i * 37 + a;
            const rawEl = gtElement[slot];
            const el = Number.isFinite(rawEl) ? Math.min(maxEl, Math.max(0, Math.trunc(rawEl))) : 0;
            const rawCh = charge[slot];
            const ch = Number.isFinite(rawCh) ? Math.min(maxCh, Math.max(0, Math.trunc(rawCh) + 4)) : 4;
            const dst = o + a * slotDim;
            for (let k = 0; k < elDim; k += 1) feats[dst + k] = elTab[el * elDim + k];
            for (let k = 0; k < chDim; k += 1) feats[dst + elDim + k] = chTab[ch * chDim + k];
          }
        }
      }
      o += r.dim;
    }
  }
  return { data: feats, dim: fdim };
}

/**
 * Encoder head postprocessing (`EncoderTransformer.forward` tail): split `flatOut [n, 2 * latentDim]`
 * into `mean` and `logScale` masked by `emit`, then sample `zLatent = (mean + eps * exp(logScale)) * emit`.
 */
export function encoderPostprocess(batch, { n, flatOut, rng, latentDim = 32, deterministic = false }) {
  const { emit } = aeMasks(batch, n);
  const mean = new Float32Array(n * latentDim);
  const logScale = new Float32Array(n * latentDim);
  const zLatent = new Float32Array(n * latentDim);
  const eps = !deterministic && rng ? rng.randn(n * latentDim) : null;

  for (let i = 0; i < n; i += 1) {
    if (!emit[i]) continue;
    const inBase = i * 2 * latentDim;
    const outBase = i * latentDim;
    for (let k = 0; k < latentDim; k += 1) {
      const m = flatOut[inBase + k];
      const ls = flatOut[inBase + latentDim + k];
      mean[outBase + k] = m;
      logScale[outBase + k] = ls;
      zLatent[outBase + k] = eps
        ? Math.fround(m + Math.fround(eps[outBase + k] * Math.fround(Math.exp(ls))))
        : m;
    }
  }
  return { mean, logScale, zLatent, emitMask: emit };
}

/**
 * Encode all-atom coordinates and metadata into token-level local latents `[n, 32]`.
 * @param {object} batch upstream-layout batch
 * @param {object} o
 * @param {number} o.n
 * @param {object} o.weights
 * @param {object} o.cfg bundle `config.autoencoder_config.nn_ae.encoder`
 * @param {{randn: (k: number) => ArrayLike<number>}} [o.rng]
 * @param {boolean} [o.deterministic]
 * @returns {{mean: Float32Array, logScale: Float32Array, zLatent: Float32Array, emitMask: Uint8Array}}
 */
export function encodeLatentsCpu(batch, { n, weights, cfg, rng, deterministic = false, pairFeats = null }) {
  const spec = resolveAutoencoderSpec('encoder', cfg, weights);
  const D = spec.D;
  const C = spec.C;
  const latentDim = spec.latentDim;
  const norm = toCpuNormType(spec.normType);
  const { attn } = aeMasks(batch, n);

  // c: empty cond factory -> ZeroFeat(C) -> two bias-free SwiGLU transitions (stays zero).
  let c = new Float32Array(n * C);
  c = swiGluTransition(c, attn, n, C, null, weights, `${PREFIX}.transition_c_1`);
  c = swiGluTransition(c, attn, n, C, null, weights, `${PREFIX}.transition_c_2`);

  const { data: feats, dim: fdim } = encoderSeqFeatures(batch, { n, weights, cfg });
  let s = linearLayer(feats, n, fdim, getWeight(weights, 'init_repr_factory.linear_out.weight'), D);
  for (let i = 0; i < n; i += 1) if (!attn[i]) s.fill(0, i * D, (i + 1) * D);

  let z = null;
  if (!spec.hasPairTrack) {
    if (pairFeats != null) {
      throw new Error('autoencoder encoder: unexpected pairFeats for model without a pair track');
    }
  } else {
    const P = spec.aePairDim;
    const initPairW =
      getOptionalWeight(weights, 'pair_rep_factory.linear_out.weight') ??
      getOptionalWeight(weights, 'pair_repr_builder.init_repr_factory.linear_out.weight') ??
      getOptionalWeight(weights, 'init_pair_repr_factory.linear_out.weight');
    let rawPair = pairFeats;
    if (rawPair == null) {
      if (Array.isArray(cfg?.feats_pair_repr) && cfg.feats_pair_repr.length > 0) {
        const coorsNm = optionalData(batch, 'coords_nm')
          ?? optionalData(batch, 'atom_coors_nm')
          ?? (batch.coords ? Float32Array.from(data(batch, 'coords'), (v) => Math.fround(v / 10)) : null);
        const caNm = new Float32Array(n * 3);
        if (coorsNm) {
          for (let i = 0; i < n; i += 1) {
            const b = (i * 37 + 1) * 3;
            for (let k = 0; k < 3; k += 1) caNm[i * 3 + k] = Number.isFinite(coorsNm[b + k]) ? coorsNm[b + k] : 0;
          }
        }
        rawPair = pairFeatures(batch, {
          n,
          caNm,
          feats: cfg.feats_pair_repr,
          dist: {
            dim: cfg.x1_pair_dist_dim ?? cfg.ca_pair_dist_dim ?? cfg.xt_pair_dist_dim ?? 30,
            min: cfg.x1_pair_dist_min ?? cfg.ca_pair_dist_min ?? cfg.xt_pair_dist_min ?? 0.1,
            max: cfg.x1_pair_dist_max ?? cfg.ca_pair_dist_max ?? cfg.xt_pair_dist_max ?? 3,
          },
          seqSepDim: cfg.seq_sep_dim ?? 64,
        }).data;
      } else {
        throw new Error('autoencoder encoder: pairFeats (or cfg.feats_pair_repr) is required when hasPairTrack is true');
      }
    }
    if (typeof rawPair.length !== 'number' || !Number.isInteger(rawPair.length)) {
      throw new Error('autoencoder encoder: malformed pairFeats (expected array-like with integer length)');
    }
    if (initPairW) {
      const inDim = initPairW.length / P;
      const expected = n * n * inDim;
      if (!Number.isInteger(inDim) || inDim <= 0 || rawPair.length !== expected) {
        throw new Error(
          `autoencoder encoder: pairFeats length ${rawPair.length} does not match n*n*inDim (${expected})`,
        );
      }
      z = linearLayer(rawPair, n * n, inDim, initPairW, P);
    } else if (rawPair.length === n * n * P) {
      z = Float32Array.from(rawPair);
    } else {
      throw new Error(
        `autoencoder encoder: pairFeats length ${rawPair.length} does not match n*n*P (${n * n * P}) and no init pair projection weight is present`,
      );
    }
  }

  for (let l = 0; l < spec.nLayers; l += 1) {
    const hasBiasW = Boolean(
      spec.hasPairTrack && spec.hasPairToSingle[l] && getOptionalWeight(weights, `transformer_layers.${l}.mhba.mha.to_bias.weight`),
    );
    s = multiheadAttnAndTransition(
      s, hasBiasW ? z : null, c, attn, n, D, spec.aePairDim, spec.H, C, hasBiasW, spec.useQkNorm,
      norm, weights, `${PREFIX}.transformer_layers.${l}`,
    );
    if (spec.hasPairTrack && spec.hasPairToSingle[l]) {
      s = applyPairToSingle(s, z, attn, n, D, spec.aePairDim, weights, `${PREFIX}.pair_to_single.${l}`, norm);
    }
    if (spec.hasPairTrack && spec.hasPairUpdate[l]) {
      z = pairReprUpdate(
        s, z, attn, n, D, spec.aePairDim, spec.triMultC, spec.useTriMult, spec.pairWrite,
        weights, `${PREFIX}.pair_update_layers.${l}`, 1e-5, spec.triMultGate,
      );
    }
  }

  // Stock EncoderTransformer head always uses torch.nn.LayerNorm regardless of block norm_type.
  const h = layerNorm(
    s, n, D,
    getWeight(weights, 'latent_decoder_mean_n_log_scale.0.weight'),
    getOptionalWeight(weights, 'latent_decoder_mean_n_log_scale.0.bias'),
  );
  const flatOut = linearLayer(
    h, n, D,
    getWeight(weights, 'latent_decoder_mean_n_log_scale.1.weight'),
    2 * latentDim,
    getOptionalWeight(weights, 'latent_decoder_mean_n_log_scale.1.bias'),
  );

  return encoderPostprocess(batch, { n, flatOut, rng, latentDim, deterministic });
}
