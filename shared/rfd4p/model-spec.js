/**
 * Generic RFD4-Proteina architecture specification resolver.
 *
 * Derives trunk, decoder, and encoder dimensions, norm/gate/write modes, per-layer pair
 * bitmasks, optional linear biases, optional autoencoder pair track, and optional auxiliary
 * heads strictly from config, manifest, and weight-shape metadata (without forcing lazy
 * tensor decode).
 */

const VALID_PAIR_WRITE = new Set(['hadamard', 'sum']);
const VALID_TRI_MULT_GATE = new Set(['sigmoid', 'silu']);
const VALID_OUTPUT_PARAM = new Set(['v', 'x_1']);

/**
 * Normalize a norm type string into canonical `'rmsnorm' | 'layernorm'`.
 * @param {string|null|undefined} value
 * @param {'rmsnorm'|'layernorm'} [fallback='layernorm']
 * @returns {'rmsnorm'|'layernorm'}
 */
export function normalizeNormType(value, fallback = 'layernorm') {
  if (value == null || value === '') return fallback;
  const s = String(value).toLowerCase();
  if (s === 'layernorm' || s === 'layer_norm' || s === 'ln') return 'layernorm';
  if (s === 'rmsnorm' || s === 'rms_norm' || s === 'rms' || s.startsWith('rmsnorm_')) return 'rmsnorm';
  throw new Error(`Unsupported normType: ${value}`);
}

/** Map canonical norm type to CPU/WebGL norm identifier. */
export function toCpuNormType(normType) {
  return normalizeNormType(normType) === 'layernorm' ? 'layer_norm' : 'rmsnorm_torch';
}

/** Map canonical norm type to WebGPU kernel norm identifier. */
export function toGpuNormType(normType) {
  return normalizeNormType(normType) === 'layernorm' ? 'ln' : 'rms';
}

/**
 * Build a lightweight tensor metadata index from weights and/or manifest without invoking lazy `.data` getters.
 * `shapes` stores only explicit multi-dim or 1D `entry.shape` arrays (`null` when only a flat typed array is given
 * without a matching manifest shape); `lengths` records flat typed-array lengths for genuine 1D vector lookups only.
 * @param {object|null|undefined} weights
 * @param {object|null|undefined} manifest
 * @returns {{ shapes: Map<string, number[]|null>, lengths: Map<string, number> }}
 */
function buildTensorIndex(weights, manifest) {
  const shapes = new Map();
  const lengths = new Map();
  const addSource = (src) => {
    if (!src || typeof src !== 'object') return;
    const map = src.tensors && typeof src.tensors === 'object' ? src.tensors : src;
    for (const key of Object.keys(map)) {
      const entry = map[key];
      if (!entry) continue;
      if (Array.isArray(entry.shape)) {
        shapes.set(key, entry.shape);
        if (entry.shape.length === 1 && Number.isInteger(entry.shape[0]) && entry.shape[0] > 0) {
          lengths.set(key, entry.shape[0]);
        }
      } else if (ArrayBuffer.isView(entry)) {
        lengths.set(key, entry.length);
        const existing = shapes.get(key);
        const existingCount =
          Array.isArray(existing) && existing.every((d) => Number.isInteger(d) && d >= 0)
            ? existing.reduce((acc, d) => acc * d, 1)
            : -1;
        if (existingCount !== entry.length) {
          shapes.set(key, null);
        }
      } else if (!shapes.has(key)) {
        shapes.set(key, null);
      }
    }
  };
  addSource(manifest);
  addSource(weights);
  return { shapes, lengths };
}

function shapeDim(idx, name, axis, rank = 2) {
  const sh = idx.shapes.get(name);
  if (!Array.isArray(sh) || sh.length !== rank || sh.length <= axis) return null;
  const v = sh[axis];
  return Number.isInteger(v) && v > 0 ? v : null;
}

function vecDim(idx, name) {
  const sh = idx.shapes.get(name);
  if (Array.isArray(sh)) {
    if (sh.length !== 1) return null;
    return Number.isInteger(sh[0]) && sh[0] > 0 ? sh[0] : null;
  }
  const len = idx.lengths.get(name);
  return Number.isInteger(len) && len > 0 ? len : null;
}

function hasPrefix(shapes, prefix) {
  for (const key of shapes.keys()) {
    if (key.startsWith(prefix)) return true;
  }
  return false;
}

function detectLayerCount(shapes, prefix) {
  const re = new RegExp(`^${prefix.replace(/\./g, '\\.')}\\.transformer_layers\\.(\\d+)\\.`);
  let maxIdx = -1;
  for (const key of shapes.keys()) {
    const m = re.exec(key);
    if (m) {
      const idx = Number(m[1]);
      if (idx > maxIdx) maxIdx = idx;
    }
  }
  return maxIdx >= 0 ? maxIdx + 1 : 0;
}

function hasTriMultWeight(shapes, prefix, nLayers) {
  for (let l = 0; l < nLayers; l += 1) {
    for (const dir of ['tri_mult_out', 'tri_mult_outgoing', 'tri_mult_in', 'tri_mult_incoming']) {
      if (shapes.has(`${prefix}.pair_update_layers.${l}.${dir}.linear_a_p.weight`)) return true;
    }
  }
  return false;
}

function firstTriMultC(idx, prefix, nLayers) {
  for (let l = 0; l < nLayers; l += 1) {
    for (const dir of ['tri_mult_out', 'tri_mult_outgoing', 'tri_mult_in', 'tri_mult_incoming']) {
      const d =
        shapeDim(idx, `${prefix}.pair_update_layers.${l}.${dir}.linear_a_p.weight`, 0) ??
        vecDim(idx, `${prefix}.pair_update_layers.${l}.${dir}.layer_norm_out.weight`) ??
        vecDim(idx, `${prefix}.pair_update_layers.${l}.${dir}.linear_a_p.bias`);
      if (d) return d;
    }
  }
  return null;
}

function detectPairDimFromWeights(idx, prefix, nLayers) {
  const direct =
    shapeDim(idx, `${prefix}.pair_rep_factory.linear_out.weight`, 0) ??
    shapeDim(idx, `${prefix}.pair_repr_builder.init_repr_factory.linear_out.weight`, 0) ??
    shapeDim(idx, `${prefix}.init_pair_repr_factory.linear_out.weight`, 0) ??
    vecDim(idx, `${prefix}.pair_repr_builder.init_repr_factory.ln_out.weight`) ??
    vecDim(idx, `${prefix}.pair_rep_factory.ln_out.weight`) ??
    vecDim(idx, `${prefix}.init_pair_repr_factory.ln_out.weight`);
  if (direct) return direct;
  for (let l = 0; l < nLayers; l += 1) {
    const linX0 = shapeDim(idx, `${prefix}.pair_update_layers.${l}.linear_x.weight`, 0);
    if (linX0 && linX0 % 2 === 0) return linX0 / 2;
    const biasIn =
      shapeDim(idx, `${prefix}.transformer_layers.${l}.mhba.mha.to_bias.weight`, 1) ??
      vecDim(idx, `${prefix}.transformer_layers.${l}.mhba.mha.pair_norm.weight`);
    if (biasIn) return biasIn;
    const p2sIn =
      shapeDim(idx, `${prefix}.pair_to_single.${l}.linear.weight`, 1) ??
      shapeDim(idx, `${prefix}.pair_to_single.${l}.weight`, 1) ??
      vecDim(idx, `${prefix}.pair_to_single.${l}.norm.weight`) ??
      vecDim(idx, `${prefix}.pair_to_single.${l}.layer_norm.weight`);
    if (p2sIn) return p2sIn;
    const puLn =
      vecDim(idx, `${prefix}.pair_update_layers.${l}.transition_out.layer_norm.weight`) ??
      vecDim(idx, `${prefix}.pair_update_layers.${l}.tri_mult_out.layer_norm_in.weight`) ??
      vecDim(idx, `${prefix}.pair_update_layers.${l}.tri_mult_outgoing.layer_norm_in.weight`);
    if (puLn) return puLn;
  }
  return null;
}

function detectBiasFlags(shapes, cfg, prefix, nLayers) {
  const l0 = `${prefix}.transformer_layers.0`;
  const hasWeights = hasPrefix(shapes, `${prefix}.`);
  const triBiasFromWeights = (() => {
    for (let l = 0; l < nLayers; l += 1) {
      for (const dir of ['tri_mult_out', 'tri_mult_outgoing', 'tri_mult_in', 'tri_mult_incoming']) {
        if (
          shapes.has(`${prefix}.pair_update_layers.${l}.${dir}.linear_a_p.bias`) ||
          shapes.has(`${prefix}.pair_update_layers.${l}.${dir}.linear_z.bias`) ||
          shapes.has(`${prefix}.pair_update_layers.${l}.${dir}.linear_g.bias`)
        ) {
          return true;
        }
      }
    }
    return false;
  })();
  return {
    qkv: hasWeights ? shapes.has(`${l0}.mhba.mha.to_qkv.bias`) : Boolean(cfg.qkv_bias ?? true),
    g: hasWeights ? shapes.has(`${l0}.mhba.mha.to_g.bias`) : Boolean(cfg.g_bias ?? true),
    out: hasWeights ? shapes.has(`${l0}.mhba.mha.to_out_node.bias`) : Boolean(cfg.out_bias ?? true),
    adalnBeta: hasWeights ? shapes.has(`${l0}.mhba.adaln.to_beta.bias`) : Boolean(cfg.adaln_beta_bias ?? false),
    triMult: hasWeights ? triBiasFromWeights : Boolean(cfg.tri_mult_bias ?? true),
  };
}

function inferNormFromWeights(shapes, prefix, hasWeights) {
  if (hasWeights && shapes.has(`${prefix}.transformer_layers.0.mhba.mha.node_norm.weight`)) {
    return shapes.has(`${prefix}.transformer_layers.0.mhba.mha.node_norm.bias`) ? 'layernorm' : 'rmsnorm';
  }
  return 'layernorm';
}

function validateCommon({ D, H, nLayers, pairWrite, triMultGate }) {
  if (!Number.isInteger(D) || D <= 0) throw new RangeError(`Invalid token_dim D=${D}`);
  if (!Number.isInteger(H) || H <= 0) throw new RangeError(`Invalid nheads H=${H}`);
  if (D % H !== 0) throw new RangeError(`token_dim (${D}) must be divisible by nheads (${H})`);
  if (!Number.isInteger(nLayers) || nLayers < 0) throw new RangeError(`Invalid nlayers=${nLayers}`);
  if (!VALID_PAIR_WRITE.has(pairWrite)) throw new RangeError(`Unsupported pair_write: ${pairWrite}`);
  if (!VALID_TRI_MULT_GATE.has(triMultGate)) throw new RangeError(`Unsupported tri_mult_gate: ${triMultGate}`);
}

/**
 * Resolve trunk (`nn`) architecture specification from config, weights, and/or manifest.
 * @param {object} [cfg]
 * @param {object|null} [weights]
 * @param {object|null} [manifest]
 */
export function resolveTrunkSpec(cfg = {}, weights = null, manifest = null) {
  const c = cfg ?? {};
  const idx = buildTensorIndex(weights, manifest);
  const shapes = idx.shapes;
  const prefix = 'nn';
  const hasWeights = hasPrefix(shapes, `${prefix}.`);

  const detectedLayers = detectLayerCount(shapes, prefix);
  const nLayers = c.nlayers ?? (detectedLayers || 14);
  const hasLinearD =
    shapes.has(`${prefix}.init_repr_factory.linear_out.weight`) ||
    shapes.has(`${prefix}.transformer_layers.0.mhba.mha.to_out_node.weight`);
  const D =
    c.token_dim ??
    shapeDim(idx, `${prefix}.init_repr_factory.linear_out.weight`, 0) ??
    shapeDim(idx, `${prefix}.transformer_layers.0.mhba.mha.to_out_node.weight`, 0) ??
    (hasLinearD
      ? (vecDim(idx, `${prefix}.transformer_layers.0.mhba.mha.node_norm.weight`) ??
        vecDim(idx, `${prefix}.transformer_layers.0.mhba.mha.to_out_node.bias`))
      : null) ??
    768;
  const H =
    c.nheads ??
    shapeDim(idx, `${prefix}.transformer_layers.0.mhba.mha.to_bias.weight`, 0) ??
    vecDim(idx, `${prefix}.transformer_layers.0.mhba.mha.to_bias.bias`) ??
    12;
  const C =
    c.dim_cond ??
    shapeDim(idx, `${prefix}.cond_factory.linear_out.weight`, 0) ??
    vecDim(idx, `${prefix}.transformer_layers.0.mhba.adaln.norm_cond.weight`) ??
    vecDim(idx, `${prefix}.cond_factory.ln_out.weight`) ??
    256;
  const detectedPairDim = detectPairDimFromWeights(idx, prefix, nLayers);
  const pairDim = c.pair_repr_dim ?? detectedPairDim ?? (hasWeights ? 0 : 384);
  const pairCondDim =
    c.pair_cond_factory_dim ??
    shapeDim(idx, `${prefix}.pair_repr_builder.cond_factory.linear_out.weight`, 0) ??
    vecDim(idx, `${prefix}.pair_repr_builder.cond_factory.ln_out.weight`) ??
    C;
  const triMultC =
    c.tri_mult_c ??
    firstTriMultC(idx, prefix, nLayers) ??
    (pairDim > 0 ? 256 : 0);
  const latentDim =
    c.latent_z_dim ??
    c.latent_dim ??
    shapeDim(idx, `${prefix}.local_latents_linear.1.weight`, 0) ??
    vecDim(idx, `${prefix}.local_latents_linear.1.bias`) ??
    32;
  const nResidueTypes =
    c.sequence_readout?.num_classes ??
    c.n_residue_types ??
    shapeDim(idx, `${prefix}.sequence_readout.1.weight`, 0) ??
    vecDim(idx, `${prefix}.sequence_readout.1.bias`) ??
    147;
  const nTokenTypes = c.n_token_types ?? 7;

  const hasPairUpdate = new Array(nLayers).fill(false);
  const hasPairToSingle = new Array(nLayers).fill(false);
  const everyN = c.update_pair_repr_every_n ?? 2;
  for (let l = 0; l < nLayers; l += 1) {
    if (hasWeights) {
      hasPairUpdate[l] =
        shapes.has(`${prefix}.pair_update_layers.${l}.linear_x.weight`) ||
        shapes.has(`${prefix}.pair_update_layers.${l}.tri_mult_out.linear_a_p.weight`) ||
        shapes.has(`${prefix}.pair_update_layers.${l}.tri_mult_outgoing.linear_a_p.weight`);
      hasPairToSingle[l] =
        shapes.has(`${prefix}.transformer_layers.${l}.mhba.mha.to_bias.weight`) ||
        shapes.has(`${prefix}.pair_to_single.${l}.linear.weight`) ||
        shapes.has(`${prefix}.pair_to_single.${l}.weight`);
    } else {
      hasPairUpdate[l] = Array.isArray(c.pair_update_layers)
        ? c.pair_update_layers.includes(l)
        : Boolean((c.update_pair_repr ?? true) && pairDim > 0 && l < nLayers - 1 && everyN > 0 && l % everyN === 0);
      hasPairToSingle[l] = Array.isArray(c.pair_to_single_layers)
        ? c.pair_to_single_layers.includes(l)
        : Boolean(pairDim > 0 && (c.use_attn_pair_bias ?? true));
    }
  }

  const useTriMult =
    c.use_tri_mult ??
    (hasWeights ? hasTriMultWeight(shapes, prefix, nLayers) : hasPairUpdate.some(Boolean));
  const useQkNorm =
    c.use_qkln ??
    (hasWeights ? shapes.has(`${prefix}.transformer_layers.0.mhba.mha.q_layer_norm.weight`) : true);
  const pairWrite = c.pair_write ?? 'sum';
  const triMultGate = c.tri_mult_gate ?? 'sigmoid';
  const inferredNorm = inferNormFromWeights(shapes, prefix, hasWeights);
  const normType = normalizeNormType(c.norm_type, inferredNorm);
  const hasPairCond =
    pairDim > 0 &&
    (hasWeights
      ? shapes.has(`${prefix}.pair_repr_builder.cond_factory.linear_out.weight`)
      : Array.isArray(c.feats_pair_cond)
        ? c.feats_pair_cond.length > 0
        : true);
  const recycleConditioningDim = Math.max(1, c.recycle?.conditioning_dim ?? c.recycle_conditioning_dim ?? 1);
  const op = c.output_parameterization ?? {};
  const outputParameterization = {
    bb_ca: op.bb_ca ?? 'v',
    local_latents: op.local_latents ?? 'v',
  };
  if (!VALID_OUTPUT_PARAM.has(outputParameterization.bb_ca)) {
    throw new RangeError(`Unsupported output_parameterization.bb_ca: ${outputParameterization.bb_ca}`);
  }
  if (!VALID_OUTPUT_PARAM.has(outputParameterization.local_latents)) {
    throw new RangeError(`Unsupported output_parameterization.local_latents: ${outputParameterization.local_latents}`);
  }

  validateCommon({ D, H, nLayers, pairWrite, triMultGate });

  const seqReadoutCfg =
    typeof c.sequence_readout === 'boolean'
      ? c.sequence_readout
      : (c.sequence_readout?.enabled ?? true);
  const recycleCfg =
    typeof c.recycle === 'boolean'
      ? c.recycle
      : (c.recycle?.enabled ?? true);
  const heads = {
    sequenceReadout: hasWeights
      ? shapes.has(`${prefix}.sequence_readout.1.weight`)
      : Boolean(seqReadoutCfg),
    insertion: hasWeights
      ? shapes.has(`${prefix}.insertion_q_proj.weight`) && shapes.has(`${prefix}.insertion_k_proj.weight`)
      : Boolean(c.insertion_head ?? c.use_insertion_head ?? false),
    recycling: hasWeights
      ? shapes.has(`${prefix}.s_cycle_proj.weight`) && (pairDim === 0 || shapes.has(`${prefix}.z_cycle_proj.weight`))
      : Boolean(recycleCfg),
  };

  return {
    D,
    H,
    headDim: D / H,
    C,
    pairDim,
    hasPairTrack: pairDim > 0,
    pairCondDim,
    hasPairCond,
    triMultC,
    latentDim,
    nResidueTypes,
    nTokenTypes,
    nLayers,
    hasPairUpdate,
    hasPairToSingle,
    useTriMult: Boolean(useTriMult),
    useQkNorm: Boolean(useQkNorm),
    pairWrite,
    triMultGate,
    normType,
    recycleConditioningDim,
    outputParameterization,
    hasBias: detectBiasFlags(shapes, c, prefix, nLayers),
    heads,
  };
}

/**
 * Resolve autoencoder (`decoder` or `encoder`) architecture specification from config, weights, and/or manifest.
 * When no AE pair track is present, `aePairDim` is `0`, `hasPairTrack` is `false`, and all per-layer pair
 * bitmasks are `false` (zero allocations and zero dispatches).
 *
 * @param {'decoder'|'encoder'} kind
 * @param {object} [cfg]
 * @param {object|null} [weights]
 * @param {object|null} [manifest]
 */
export function resolveAutoencoderSpec(kind, cfg = {}, weights = null, manifest = null) {
  if (kind !== 'decoder' && kind !== 'encoder') {
    throw new RangeError(`Invalid autoencoder component kind: ${kind}`);
  }
  const c = cfg ?? {};
  const idx = buildTensorIndex(weights, manifest);
  const shapes = idx.shapes;
  const prefix = `autoencoder.${kind}`;
  const hasWeights = hasPrefix(shapes, `${prefix}.`);

  const detectedLayers = detectLayerCount(shapes, prefix);
  const nLayers = c.nlayers ?? (detectedLayers || 12);
  const hasLinearD =
    shapes.has(`${prefix}.init_repr_factory.linear_out.weight`) ||
    shapes.has(`${prefix}.transformer_layers.0.mhba.mha.to_out_node.weight`);
  const D =
    c.token_dim ??
    shapeDim(idx, `${prefix}.init_repr_factory.linear_out.weight`, 0) ??
    shapeDim(idx, `${prefix}.transformer_layers.0.mhba.mha.to_out_node.weight`, 0) ??
    (hasLinearD
      ? (vecDim(idx, `${prefix}.transformer_layers.0.mhba.mha.node_norm.weight`) ??
        vecDim(idx, `${prefix}.transformer_layers.0.mhba.mha.to_out_node.bias`))
      : null) ??
    768;
  const H =
    c.nheads ??
    shapeDim(idx, `${prefix}.transformer_layers.0.mhba.mha.to_bias.weight`, 0) ??
    vecDim(idx, `${prefix}.transformer_layers.0.mhba.mha.to_bias.bias`) ??
    12;
  const C =
    c.dim_cond ??
    shapeDim(idx, `${prefix}.transition_c_1.linear_out.weight`, 0) ??
    vecDim(idx, `${prefix}.transformer_layers.0.mhba.adaln.norm_cond.weight`) ??
    128;
  const latentDim =
    c.latent_z_dim ??
    c.latent_dim ??
    (kind === 'encoder'
      ? (() => {
          const out =
            shapeDim(idx, `${prefix}.latent_decoder_mean_n_log_scale.1.weight`, 0) ??
            vecDim(idx, `${prefix}.latent_decoder_mean_n_log_scale.1.bias`);
          return out && out % 2 === 0 ? out / 2 : null;
        })()
      : null) ??
    32;
  const nResidueTypes =
    c.n_residue_types ??
    (kind === 'decoder'
      ? (shapeDim(idx, `${prefix}.logit_linear.1.weight`, 0) ?? vecDim(idx, `${prefix}.logit_linear.1.bias`))
      : null) ??
    147;
  const nTokenTypes = c.n_token_types ?? 7;

  // Determine whether this AE component actually carries a pair track.
  const detectedPairDim = detectPairDimFromWeights(idx, prefix, nLayers);
  const hasAnyPairWeight =
    hasWeights &&
    (detectedPairDim != null ||
      hasPrefix(shapes, `${prefix}.pair_rep_factory.`) ||
      hasPrefix(shapes, `${prefix}.pair_update_layers.`) ||
      hasPrefix(shapes, `${prefix}.pair_to_single.`) ||
      hasPrefix(shapes, `${prefix}.init_pair_repr_factory.`) ||
      hasPrefix(shapes, `${prefix}.pair_repr_builder.`));

  const configPairActive = Boolean(
    c.use_attn_pair_bias === true ||
      c.update_pair_repr === true ||
      c.use_pair_repr === true ||
      (Number.isFinite(c.ae_pair_dim) && c.ae_pair_dim > 0) ||
      (Array.isArray(c.pair_update_layers) && c.pair_update_layers.length > 0) ||
      (Array.isArray(c.pair_to_single_layers) && c.pair_to_single_layers.length > 0),
  );

  const rawAePairDim = hasWeights
    ? (hasAnyPairWeight ? (detectedPairDim ?? c.ae_pair_dim ?? c.pair_repr_dim ?? 0) : 0)
    : (configPairActive ? (c.ae_pair_dim ?? c.pair_repr_dim ?? 0) : 0);
  const aePairDim = rawAePairDim > 0 ? rawAePairDim : 0;
  const hasPairTrack = aePairDim > 0;

  const hasPairUpdate = new Array(nLayers).fill(false);
  const hasPairToSingle = new Array(nLayers).fill(false);
  const everyN = c.update_pair_repr_every_n ?? 2;
  if (hasPairTrack) {
    for (let l = 0; l < nLayers; l += 1) {
      if (hasWeights) {
        hasPairUpdate[l] =
          shapes.has(`${prefix}.pair_update_layers.${l}.linear_x.weight`) ||
          shapes.has(`${prefix}.pair_update_layers.${l}.tri_mult_out.linear_a_p.weight`) ||
          shapes.has(`${prefix}.pair_update_layers.${l}.tri_mult_outgoing.linear_a_p.weight`);
        hasPairToSingle[l] =
          shapes.has(`${prefix}.transformer_layers.${l}.mhba.mha.to_bias.weight`) ||
          shapes.has(`${prefix}.pair_to_single.${l}.linear.weight`) ||
          shapes.has(`${prefix}.pair_to_single.${l}.weight`);
      } else {
        hasPairUpdate[l] = Array.isArray(c.pair_update_layers)
          ? c.pair_update_layers.includes(l)
          : Boolean(c.update_pair_repr && l < nLayers - 1 && everyN > 0 && l % everyN === 0);
        hasPairToSingle[l] = Array.isArray(c.pair_to_single_layers)
          ? c.pair_to_single_layers.includes(l)
          : Boolean(c.use_attn_pair_bias ?? true);
      }
    }
  }

  const triMultC = hasPairTrack
    ? (c.tri_mult_c ?? firstTriMultC(idx, prefix, nLayers) ?? aePairDim)
    : 0;
  const useTriMult = hasPairTrack
    ? Boolean(c.use_tri_mult ?? (hasWeights ? hasTriMultWeight(shapes, prefix, nLayers) : hasPairUpdate.some(Boolean)))
    : false;
  const useQkNorm =
    c.use_qkln ??
    (hasWeights ? shapes.has(`${prefix}.transformer_layers.0.mhba.mha.q_layer_norm.weight`) : true);
  const pairWrite = c.pair_write ?? 'sum';
  const triMultGate = c.tri_mult_gate ?? 'sigmoid';
  const inferredNorm = inferNormFromWeights(shapes, prefix, hasWeights);
  const normType = normalizeNormType(c.norm_type, inferredNorm);
  const absCoors = Boolean(c.abs_coors ?? true);

  validateCommon({ D, H, nLayers, pairWrite, triMultGate });

  return {
    kind,
    prefix,
    D,
    H,
    headDim: D / H,
    C,
    latentDim,
    nResidueTypes,
    nTokenTypes,
    nLayers,
    aePairDim,
    hasPairTrack,
    triMultC,
    hasPairUpdate,
    hasPairToSingle,
    useTriMult,
    useQkNorm: Boolean(useQkNorm),
    pairWrite,
    triMultGate,
    normType,
    absCoors,
    hasBias: detectBiasFlags(shapes, c, prefix, nLayers),
  };
}

/**
 * Resolve full RFD4-Proteina model specification (`trunk`, `decoder`, `encoder`) from generic
 * config, weights, and/or manifest metadata.
 *
 * @param {{config?: object|null, weights?: object|null, manifest?: object|null}} [src]
 */
export function resolveRfd4pModelSpec({ config = null, weights = null, manifest = null } = {}) {
  const root = config?.config ?? config ?? {};
  const nnCfg = root.nn ?? {};
  const aeRoot = root.autoencoder_config?.nn_ae ?? root.autoencoder_config ?? {};
  const sharedAe = {
    latent_z_dim: aeRoot.latent_z_dim,
    latent_dim: aeRoot.latent_dim,
    n_residue_types: aeRoot.n_residue_types,
    n_token_types: aeRoot.n_token_types,
  };
  const decCfg = { ...sharedAe, ...(aeRoot.decoder ?? {}) };
  const encCfg = { ...sharedAe, ...(aeRoot.encoder ?? {}) };

  return {
    trunk: resolveTrunkSpec(nnCfg, weights, manifest),
    decoder: resolveAutoencoderSpec('decoder', decCfg, weights, manifest),
    encoder: resolveAutoencoderSpec('encoder', encCfg, weights, manifest),
  };
}
