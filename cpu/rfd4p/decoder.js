/**
 * CPU reference for the RFD4-Proteina autoencoder decoder (`Autoencoder.decode` +
 * `DecoderTransformer.forward`, upstream `partial_autoencoder/`), on an upstream-layout batch.
 *
 * Also `sequenceForDecoder` (`Proteina._format_sample_local_latents`): with
 * `condition_decoder_on_sequence_prediction`, emitted tokens without a conditioned sequence
 * take the argmax of the trunk's allowed sequence logits as their `C_SEQ`.
 */

import {
  ALLOWED_RESIDUE_TYPES,
  NUM_TOKEN_TYPES,
  UNIFIED_RESTYPE_ATOM37_MASK,
} from '../../shared/rfd4p/encoding.js';
import { COND, pairFeatures } from '../../shared/rfd4p/features.js';
import { resolveAutoencoderSpec, toCpuNormType } from '../../shared/rfd4p/model-spec.js';
import {
  applyPairToSingle,
  layerNorm,
  linearLayer,
  multiheadAttnAndTransition,
  pairReprUpdate,
  swiGluTransition,
} from './reference.js';

const MASK_TOKEN = 0; // `<M>`
const PREFIX = 'autoencoder.decoder';

function data(batch, key) {
  const v = batch[key];
  if (!v) throw new Error(`batch is missing '${key}'`);
  return v.data ?? v;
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

/** `compute_ae_masks`: attention over non-context tokens; emit tokens that carry latents. */
export function aeMasks(batch, n) {
  const pad = data(batch, 'padding_mask');
  const ctx = data(batch, 'is_in_context_conditioning');
  const lat = data(batch, 'supports_local_latent');
  const attn = new Uint8Array(n);
  const emit = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) {
    attn[i] = pad[i] && !ctx[i] ? 1 : 0;
    emit[i] = attn[i] && lat[i] ? 1 : 0;
  }
  return { attn, emit };
}

/**
 * The `C_SEQ` the decoder is conditioned on: user-conditioned residues kept, emitted
 * unconditioned tokens filled with the argmax of the token-type-allowed trunk logits.
 * @param {object} batch
 * @param {Float32Array} seqLogits `[n, 147]` trunk readout of the last step
 */
export function sequenceForDecoder(batch, n, seqLogits, nTypes = 147) {
  const seq = Int32Array.from(data(batch, COND.SEQ));
  if (!seqLogits) return seq;
  const tokenType = data(batch, 'token_type');
  const { emit } = aeMasks(batch, n);
  for (let i = 0; i < n; i += 1) {
    if (!emit[i] || seq[i] !== MASK_TOKEN) continue;
    const allowed = ALLOWED_RESIDUE_TYPES[tokenType[i]];
    let best = 0;
    let bestV = -Infinity;
    for (let r = 0; r < nTypes; r += 1) {
      const isAllowed = allowed ? r < allowed.length && allowed[r] : true;
      const v = isAllowed ? seqLogits[i * nTypes + r] : -3.4028234663852886e38;
      if (v > bestV) {
        bestV = v;
        best = r;
      }
    }
    seq[i] = best;
  }
  return seq;
}

/**
 * Decode latents to all-atom coordinates.
 * @param {object} batch upstream-layout batch (needs padding/context/latent masks, token_type,
 *   `condition_CoordinateGroup_1_atom` for the required-atom mask)
 * @param {object} o
 * @param {number} o.n
 * @param {Float32Array} o.caNm `[n, 3]`
 * @param {Float32Array} o.z `[n, 32]`
 * @param {Int32Array} o.seq `[n]` decoder `C_SEQ` (see `sequenceForDecoder`)
 * @param {object} o.weights
 * @param {object} o.cfg bundle `config.autoencoder_config.nn_ae.decoder`
 * @returns {{coorsNm: Float32Array, residueType: Int32Array, emitMask: Uint8Array, atomMask: Uint8Array}}
 */
export function decodeLatentsCpu(batch, { n, caNm, z, seq, weights, cfg, pairFeats = null }) {
  const spec = resolveAutoencoderSpec('decoder', cfg, weights);
  const D = spec.D;
  const C = spec.C;
  const nTypes = spec.nResidueTypes;
  const norm = toCpuNormType(spec.normType);
  const { attn } = aeMasks(batch, n);

  // c: empty cond factory -> ZeroFeat(C) -> two bias-free SwiGLU transitions (stays zero).
  let c = new Float32Array(n * C);
  c = swiGluTransition(c, attn, n, C, null, weights, `${PREFIX}.transition_c_1`);
  c = swiGluTransition(c, attn, n, C, null, weights, `${PREFIX}.transition_c_2`);

  const { data: feats, dim: fdim } = decoderSeqFeatures(batch, { n, caNm, z, seq, weights, cfg });
  let s = linearLayer(feats, n, fdim, getWeight(weights, 'init_repr_factory.linear_out.weight'), D);
  for (let i = 0; i < n; i += 1) if (!attn[i]) s.fill(0, i * D, (i + 1) * D);

  let zPair = null;
  if (!spec.hasPairTrack) {
    if (pairFeats != null) {
      throw new Error('autoencoder decoder: unexpected pairFeats for model without a pair track');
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
        throw new Error('autoencoder decoder: pairFeats (or cfg.feats_pair_repr) is required when hasPairTrack is true');
      }
    }
    if (typeof rawPair.length !== 'number' || !Number.isInteger(rawPair.length)) {
      throw new Error('autoencoder decoder: malformed pairFeats (expected array-like with integer length)');
    }
    if (initPairW) {
      const inDim = initPairW.length / P;
      const expected = n * n * inDim;
      if (!Number.isInteger(inDim) || inDim <= 0 || rawPair.length !== expected) {
        throw new Error(
          `autoencoder decoder: pairFeats length ${rawPair.length} does not match n*n*inDim (${expected})`,
        );
      }
      zPair = linearLayer(rawPair, n * n, inDim, initPairW, P);
    } else if (rawPair.length === n * n * P) {
      zPair = Float32Array.from(rawPair);
    } else {
      throw new Error(
        `autoencoder decoder: pairFeats length ${rawPair.length} does not match n*n*P (${n * n * P}) and no init pair projection weight is present`,
      );
    }
  }

  for (let l = 0; l < spec.nLayers; l += 1) {
    const hasBiasW = Boolean(
      spec.hasPairTrack && spec.hasPairToSingle[l] && getOptionalWeight(weights, `transformer_layers.${l}.mhba.mha.to_bias.weight`),
    );
    s = multiheadAttnAndTransition(
      s, hasBiasW ? zPair : null, c, attn, n, D, spec.aePairDim, spec.H, C, hasBiasW, spec.useQkNorm,
      norm, weights, `${PREFIX}.transformer_layers.${l}`,
    );
    if (spec.hasPairTrack && spec.hasPairToSingle[l]) {
      s = applyPairToSingle(s, zPair, attn, n, D, spec.aePairDim, weights, `${PREFIX}.pair_to_single.${l}`, norm);
    }
    if (spec.hasPairTrack && spec.hasPairUpdate[l]) {
      zPair = pairReprUpdate(
        s, zPair, attn, n, D, spec.aePairDim, spec.triMultC, spec.useTriMult, spec.pairWrite,
        weights, `${PREFIX}.pair_update_layers.${l}`, 1e-5, spec.triMultGate,
      );
    }
  }

  // Stock DecoderTransformer heads always use torch.nn.LayerNorm regardless of block norm_type.
  const head = (name, out) => {
    const h = layerNorm(s, n, D, getWeight(weights, `${name}.0.weight`), getOptionalWeight(weights, `${name}.0.bias`));
    return linearLayer(h, n, D, getWeight(weights, `${name}.1.weight`), out, getOptionalWeight(weights, `${name}.1.bias`));
  };
  const logits = head('logit_linear', nTypes);
  const coorsFlat = head('struct_linear', 111);
  const presence = head('atom_presence_linear', 37);

  return decoderPostprocess(batch, { n, caNm, seq, logits, coorsFlat, presence, nTypes, absCoors: spec.absCoors });
}


/**
 * Decoder input features (`init_repr_factory`, `feats_seq` order: ca_coors_nm, z_latent_seq, token_type,
 * cond_residue_type), `[n, fdim]`, before `linear_out`.
 */
export function decoderSeqFeatures(batch, { n, caNm, z, seq, weights, cfg }) {
  const spec = resolveAutoencoderSpec('decoder', cfg, weights);
  const nTypes = cfg.n_residue_types ?? spec.nResidueTypes;
  const latentDim = cfg.latent_z_dim ?? cfg.latent_dim ?? (z && n > 0 ? z.length / n : spec.latentDim);
  const ttFallback = cfg.token_type_emb_dim ?? 32;
  const tokenType = data(batch, 'token_type');
  const resolved = cfg.feats_seq.map((f, idx) => {
    if (f === 'ca_coors_nm') return { f, dim: 3 };
    if (f === 'z_latent_seq') return { f, dim: latentDim };
    if (f === 'token_type') {
      const e = getWeightEntry(weights, `init_repr_factory.feat_creators.${idx}.embedding.weight`);
      return { f, dim: e.shape?.[1] ?? ttFallback, tab: e.data };
    }
    if (f === 'cond_residue_type') {
      const e = getWeightEntry(weights, `init_repr_factory.feat_creators.${idx}.embedding.weight`);
      return { f, dim: e.shape?.[1] ?? nTypes, tab: e.data };
    }
    throw new Error(`decoder feature ${f} not implemented`);
  });
  const fdim = resolved.reduce((s, r) => s + r.dim, 0);
  const feats = new Float32Array(n * fdim);
  for (let i = 0; i < n; i += 1) {
    if (!data(batch, 'padding_mask')[i]) continue;
    let o = i * fdim;
    for (const r of resolved) {
      if (r.f === 'ca_coors_nm') for (let k = 0; k < 3; k += 1) feats[o + k] = caNm[i * 3 + k];
      else if (r.f === 'z_latent_seq') for (let k = 0; k < latentDim; k += 1) feats[o + k] = z[i * latentDim + k];
      else if (r.f === 'token_type') {
        for (let k = 0; k < r.dim; k += 1) feats[o + k] = r.tab[tokenType[i] * r.dim + k];
      } else if (r.f === 'cond_residue_type') {
        if (seq[i] !== MASK_TOKEN) {
          for (let k = 0; k < r.dim; k += 1) feats[o + k] = r.tab[seq[i] * r.dim + k];
        }
      }
      o += r.dim;
    }
  }
  return { data: feats, dim: fdim };
}

/**
 * Decoder heads -> structure (`DecoderTransformer.forward` tail + `Autoencoder.decode`): allowed-type argmax unless
 * `C_SEQ` is set, legal & present atom slots (slot 1 always; coordinate-group atoms required), absolute or CA-relative coords.
 * @param {object} batch
 * @param {object} o `logits [n,nTypes]`, `coorsFlat [n,111]`, `presence [n,37]`, `absCoors` (stock default `true`)
 */
export function decoderPostprocess(batch, { n, caNm, seq, logits, coorsFlat, presence, nTypes = 147, absCoors = true }) {
  const { emit } = aeMasks(batch, n);
  const tokenType = data(batch, 'token_type');
  const groups = batch[COND.CRDGRP] ? data(batch, COND.CRDGRP) : null;
  const residueType = new Int32Array(n);
  const atomMask = new Uint8Array(n * 37);
  const coorsNm = new Float32Array(n * 111);
  for (let i = 0; i < n; i += 1) {
    if (!emit[i]) continue;
    const tt = Math.max(0, Math.min(NUM_TOKEN_TYPES - 1, tokenType[i]));
    const allowed = ALLOWED_RESIDUE_TYPES[tt];
    let best = 0;
    let bestV = -Infinity;
    for (let r = 0; r < nTypes; r += 1) {
      const v = allowed[r] ? logits[i * nTypes + r] : -3.4028234663852886e38;
      if (v > bestV) {
        bestV = v;
        best = r;
      }
    }
    const rt = seq[i] !== MASK_TOKEN ? seq[i] : best;
    residueType[i] = rt;
    const legal = UNIFIED_RESTYPE_ATOM37_MASK[rt];
    for (let a = 0; a < 37; a += 1) {
      const required = groups ? groups[i * 37 + a] >= 0 : false;
      const present = presence[i * 37 + a] > 0 || a === 1 || required;
      if (!(legal[a] && present)) continue;
      atomMask[i * 37 + a] = 1;
      for (let k = 0; k < 3; k += 1) {
        if (a === 1) {
          coorsNm[i * 111 + a * 3 + k] = caNm[i * 3 + k];
        } else {
          const pred = coorsFlat[i * 111 + a * 3 + k];
          coorsNm[i * 111 + a * 3 + k] = absCoors ? pred : Math.fround(pred + caNm[i * 3 + k]);
        }
      }
    }
  }
  return { coorsNm, residueType, emitMask: emit, atomMask };
}

/**
 * `Proteina._format_sample_local_latents` tail: convert decoded nm output into Angstrom `coors [n, 37, 3]`,
 * `atom_mask [n, 37]`, and `residue_type [n]`, placing sampled CA in slot 1 and setting `residue_type = -1`
 * for non-emitted tokens.
 */
export function formatSampleLocalLatents(batch, { n, caNm, decoded }) {
  const pad = data(batch, 'padding_mask');
  const { emitMask } = decoded;
  const coors = new Float32Array(n * 111);
  const atomMask = Uint8Array.from(decoded.atomMask);
  const residueType = Int32Array.from(decoded.residueType);

  for (let i = 0; i < n; i += 1) {
    if (emitMask[i]) {
      const base = i * 111;
      for (let k = 0; k < 111; k += 1) {
        coors[base + k] = Math.fround(decoded.coorsNm[base + k] * 10);
      }
    } else {
      residueType[i] = -1;
      if (pad[i]) {
        atomMask[i * 37 + 1] = 1;
        const base = i * 111 + 3; // slot 1
        for (let k = 0; k < 3; k += 1) {
          coors[base + k] = Math.fround(caNm[i * 3 + k] * 10);
        }
      }
    }
  }
  return { coors, atomMask, residueType };
}
