#!/usr/bin/env python3
"""Convert a Nucleo PyTorch checkpoint (`nucleo_post_casp.pt`) to an AF3-lineage Haiku blob (`.bin.zst`).

    python3 tools/convert_nucleo_blob.py \\
        --checkpoint /path/to/nucleo_post_casp.pt \\
        --out /path/to/nucleo1.bin.zst

Produces the exact `<5i` zstd wire format that `tools/export_af3_model.py` reads, plus a sibling
`<stem>.shapes.json` coverage record.

STRICT 100% TENSOR ACCOUNTING:
Every single tensor in the checkpoint state_dict MUST be either:
  (a) mapped to an AF3-lineage Haiku record (and never mapped twice), OR
  (b) matched by an explicit, justified skip rule (deferred template/contact modules, chemical mapping head,
      unused atom-template projections, or constant distogram bin buffers verified numerically).
Any unaccounted tensor raises `ValueError` so a renamed or added weight can never be silently dropped.

CHECKPOINT SAFETY:
Requires embedded `nucleo_config` setting `model.template_embedder.empty_returns_zero` to `True`
(CASP fleet `r1..r3` and specialists set it to `False` and double `z += z` on empty templates).
Refuses checkpoints missing `nucleo_config` unless `--assume-empty-returns-zero` is passed explicitly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

# AF3 32-class order (with unknown DNA DN at slot 31, padded as 0 in single_cond) -> Nucleo/Protenix 32-class order:
# Nucleo STD_RESIDUES_WITH_GAP:
#   0..19: 20 AAs, 20: UNK, 21..24: A G C U, 25: N, 26..29: DA DG DC DT, 30: DN, 31: '-' (GAP)
# AF3 order:
#   0..19: 20 AAs, 20: UNK, 21: GAP, 22..25: A G C U, 26..29: DA DG DC DT, 30: N, [31: DN]
AF3_TO_NUC_32 = np.array(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
     31, 21, 22, 23, 24, 26, 27, 28, 29, 25, 30],
    dtype=np.int64,
)
AF3_TO_NUC_31 = AF3_TO_NUC_32[:31]

# s_inputs permutation:
# Nucleo s_inputs (449): [atoms(0..383) | restype(384..415) | profile(416..447) | del_mean(448)]
# AF3 target_feat (447): [restype(0..30) | profile(31..61) | del_mean(62) | atoms(63..446)]
S_INPUTS_PERM_447 = np.concatenate([
    384 + AF3_TO_NUC_31,
    416 + AF3_TO_NUC_31,
    np.array([448], dtype=np.int64),
    np.arange(384, dtype=np.int64),
])

# Diffusion single conditioning (833):
# Nucleo: [s_trunk(0..383) | s_inputs(384..832)]
#   where s_inputs = [atoms(384..767) | restype(768..799) | profile(800..831) | del_mean(832)]
# AF3 padSingleCondUnknownDna (833):
#   [s_trunk(0..383) | restype_31(384..414) | DN_restype(415) | profile_31(416..446) | DN_profile(447) | del_mean(448) | atoms(449..832)]
SINGLE_COND_PERM_833 = np.concatenate([
    np.arange(384, dtype=np.int64),
    768 + AF3_TO_NUC_32,
    800 + AF3_TO_NUC_32,
    np.array([832], dtype=np.int64),
    384 + np.arange(384, dtype=np.int64),
])

# MSA 34-col permutation: [msa_onehot(32) | has_deletion(1) | deletion_value(1)]
MSA_PERM_34 = np.concatenate([AF3_TO_NUC_32, np.array([32, 33], dtype=np.int64)])

# Element atomic number shift: Nucleo ref_element is 0-indexed (atomic_number - 1), AF3 indexes by atomic_number.
ELEM_SHIFT_128 = np.maximum(0, np.arange(128, dtype=np.int64) - 1)

# Explicit non-core skip table: (regex, reason)
SKIP_RULES: tuple[tuple[str, str], ...] = (
    (r"^template_embedder\.", "Deferred RnaTemplateEmbedder (empty_returns_zero=True no-op when unconditioned)"),
    (r"^contact_map_module\.", "Deferred ContactMapModule (skipped when no contact map is passed)"),
    (r"^chemical_mapping_head\.", "Optional ChemicalMappingHead (does not affect 3D coordinates or confidence)"),
    (r"^input_embedder\.atom_template_", "Unused atom-template input injection (inert when atom templates absent)"),
    (r"^diffusion_module\.atom_attention_encoder\.atom_template_",
     "Unused diffusion atom-template pair injection (transformer.py:670-676,789-807; inert without atom templates)"),
    (r"^confidence_head\.(lower_bins|upper_bins)$",
     "Constant distogram bin edges (verified numerically against [3.25..50.75] step 1.25 / upper [4.5..50.75, 1e6])"),
)


class StateDictTracker:
    """Tracks every tensor consumed from a checkpoint state_dict to enforce 100% accounting."""

    def __init__(self, state_dict: dict[str, Any]):
        self.tensors: dict[str, np.ndarray] = {}
        for key, value in state_dict.items():
            clean = key[7:] if key.startswith("module.") else key
            if hasattr(value, "detach"):
                arr = value.detach().cpu().float().numpy()
            else:
                arr = np.asarray(value, dtype=np.float32)
            self.tensors[clean] = arr
        self.consumed: set[str] = set()

    def take(self, key: str) -> np.ndarray:
        if key not in self.tensors:
            raise KeyError(f"missing expected checkpoint tensor: {key}")
        if key in self.consumed:
            raise ValueError(f"checkpoint tensor consumed more than once: {key}")
        self.consumed.add(key)
        return self.tensors[key]

    def take_t(self, key: str) -> np.ndarray:
        """Take a PyTorch Linear weight [out, in] and transpose to Haiku [in, out]."""
        w = self.take(key)
        if w.ndim != 2:
            raise ValueError(f"expected 2D weight for {key}, got {w.shape}")
        return np.ascontiguousarray(w.T, dtype=np.float32)

    def account_remaining(self) -> dict[str, list[str]]:
        """Classify every unconsumed tensor against SKIP_RULES; raise if ANY tensor is unaccounted."""
        remaining = sorted(set(self.tensors.keys()) - self.consumed)
        skipped_by_reason: dict[str, list[str]] = {}
        unaccounted: list[str] = []
        for key in remaining:
            matched_reason = None
            for pattern, reason in SKIP_RULES:
                if re.match(pattern, key):
                    matched_reason = reason
                    break
            if matched_reason is None:
                unaccounted.append(key)
            else:
                skipped_by_reason.setdefault(matched_reason, []).append(key)
        if unaccounted:
            raise ValueError(
                f"{len(unaccounted)} unaccounted checkpoint tensors (first 20): {unaccounted[:20]}"
            )
        # Verify constant confidence distogram bin edges (both lower_bins and upper_bins) match AF3/colabfold-js
        expected_lower = np.linspace(3.25, 50.75, 39, dtype=np.float32)
        if "confidence_head.lower_bins" in self.tensors:
            actual_lower = self.tensors["confidence_head.lower_bins"]
            if actual_lower.shape != expected_lower.shape:
                raise ValueError(f"confidence_head.lower_bins shape {actual_lower.shape} != {expected_lower.shape}")
            max_diff = float(np.max(np.abs(actual_lower - expected_lower)))
            if max_diff > 1e-3:
                raise ValueError(f"confidence_head.lower_bins differs from 3.25..50.75 by {max_diff}")
        if "confidence_head.upper_bins" in self.tensors:
            actual_upper = self.tensors["confidence_head.upper_bins"]
            if actual_upper.shape != expected_lower.shape:
                raise ValueError(f"confidence_head.upper_bins shape {actual_upper.shape} != {expected_lower.shape}")
            prefix_diff = float(np.max(np.abs(actual_upper[:-1] - expected_lower[1:])))
            if prefix_diff > 1e-3 or abs(float(actual_upper[-1]) - 1e6) > 1.0:
                raise ValueError(
                    f"confidence_head.upper_bins differs from [4.5..50.75, 1e6] "
                    f"(prefix max_diff={prefix_diff}, last={float(actual_upper[-1])})"
                )
        return skipped_by_reason


def _interleave_tri_mul(a: np.ndarray, b: np.ndarray, swap_ab: bool) -> np.ndarray:
    """Interleave two [in, c] projections to [in, 2*c] where channel ch occupies [2*ch, 2*ch+1].

    AF3 triangle_multiplication_incoming contracts sum_k a[k, j] * b[k, i], whereas Nucleo/OpenFold
    contracts sum_k a[k, i] * b[k, j], so incoming swaps a and b here.
    """
    first, second = (b, a) if swap_ab else (a, b)
    c_in, c_out = first.shape
    out = np.empty((c_in, c_out * 2), dtype=np.float32)
    out[:, 0::2] = first
    out[:, 1::2] = second
    return out


def _convert_transition(t: StateDictTracker, pt_prefix: str) -> dict[str, np.ndarray]:
    """Convert Nucleo Transition -> Haiku SwiGLU transition ([gate_a | val_b])."""
    a = t.take_t(f"{pt_prefix}.linear_no_bias_a.weight")  # [c, hidden]
    b = t.take_t(f"{pt_prefix}.linear_no_bias_b.weight")  # [c, hidden]
    return {
        "input_layer_norm/scale": t.take(f"{pt_prefix}.layernorm1.weight"),
        "input_layer_norm/offset": t.take(f"{pt_prefix}.layernorm1.bias"),
        "transition1/weights": np.ascontiguousarray(np.concatenate([a, b], axis=-1), dtype=np.float32),
        "transition2/weights": t.take_t(f"{pt_prefix}.linear_no_bias.weight"),
    }


def _convert_pair_track_block(t: StateDictTracker, pt_prefix: str) -> dict[str, np.ndarray]:
    """Convert one block's 5 pair-track modules (tri_mul out/in, tri_att start/end, pair_transition)."""
    out: dict[str, np.ndarray] = {}
    for pt_name, hk_name, swap_ab in (
        ("tri_mul_out", "triangle_multiplication_outgoing", False),
        ("tri_mul_in", "triangle_multiplication_incoming", True),
    ):
        p = f"{pt_prefix}.{pt_name}"
        out[f"{hk_name}/left_norm_input/scale"] = t.take(f"{p}.layer_norm_in.weight")
        out[f"{hk_name}/left_norm_input/offset"] = t.take(f"{p}.layer_norm_in.bias")
        out[f"{hk_name}/center_norm/scale"] = t.take(f"{p}.layer_norm_out.weight")
        out[f"{hk_name}/center_norm/offset"] = t.take(f"{p}.layer_norm_out.bias")
        out[f"{hk_name}/projection/weights"] = _interleave_tri_mul(
            t.take_t(f"{p}.linear_a_p.weight"), t.take_t(f"{p}.linear_b_p.weight"), swap_ab
        )
        out[f"{hk_name}/gate/weights"] = _interleave_tri_mul(
            t.take_t(f"{p}.linear_a_g.weight"), t.take_t(f"{p}.linear_b_g.weight"), swap_ab
        )
        out[f"{hk_name}/output_projection/weights"] = t.take_t(f"{p}.linear_z.weight")
        out[f"{hk_name}/gating_linear/weights"] = t.take_t(f"{p}.linear_g.weight")

    for pt_name, hk_name in (
        ("tri_att_start", "pair_attention1"),
        ("tri_att_end", "pair_attention2"),
    ):
        p = f"{pt_prefix}.{pt_name}"
        out[f"{hk_name}/act_norm/scale"] = t.take(f"{p}.layer_norm.weight")
        out[f"{hk_name}/act_norm/offset"] = t.take(f"{p}.layer_norm.bias")
        bias_w = t.take_t(f"{p}.linear.weight")  # [c_z, heads]
        c_z, heads = bias_w.shape
        out[f"{hk_name}/pair_bias_projection/weights"] = bias_w
        # q_projection & k_projection: Haiku shape [heads, dim, c_z] (matches PyTorch [heads*dim, c_z] reshaped!)
        q_w = t.take(f"{p}.mha.linear_q.weight")
        k_w = t.take(f"{p}.mha.linear_k.weight")
        dim = q_w.shape[0] // heads
        out[f"{hk_name}/q_projection/weights"] = np.ascontiguousarray(q_w.reshape(heads, dim, c_z), dtype=np.float32)
        out[f"{hk_name}/k_projection/weights"] = np.ascontiguousarray(k_w.reshape(heads, dim, c_z), dtype=np.float32)
        # v_projection: Haiku shape [c_z, heads, dim]; gating_query is transpose_weights ([width, c_z], NO transpose!)
        v_w = t.take_t(f"{p}.mha.linear_v.weight")
        out[f"{hk_name}/v_projection/weights"] = np.ascontiguousarray(v_w.reshape(c_z, heads, dim), dtype=np.float32)
        out[f"{hk_name}/gating_query/weights"] = t.take(f"{p}.mha.linear_g.weight")
        out[f"{hk_name}/output_projection/weights"] = t.take_t(f"{p}.mha.linear_o.weight")

    for leaf, arr in _convert_transition(t, f"{pt_prefix}.pair_transition").items():
        out[f"pair_transition/{leaf}"] = arr
    return out


def _convert_pairformer_block(t: StateDictTracker, pt_prefix: str) -> dict[str, np.ndarray]:
    """Convert one full Pairformer block (pair track + single attention + single transition)."""
    out = _convert_pair_track_block(t, pt_prefix)
    apb = f"{pt_prefix}.attention_pair_bias"
    out["single_attention_layer_norm/scale"] = t.take(f"{apb}.layernorm_a.weight")
    out["single_attention_layer_norm/offset"] = t.take(f"{apb}.layernorm_a.bias")
    out["single_pair_logits_norm/scale"] = t.take(f"{apb}.layernorm_z.weight")
    out["single_pair_logits_norm/offset"] = t.take(f"{apb}.layernorm_z.bias")
    pair_logits = t.take_t(f"{apb}.linear_nobias_z.weight")  # [c_z, heads]
    heads = pair_logits.shape[1]
    out["single_pair_logits_projection/weights"] = pair_logits
    q_w = t.take_t(f"{apb}.attention.linear_q.weight")  # [c_s, heads*dim]
    c_s, width = q_w.shape
    dim = width // heads
    out["single_attention_q_projection/weights"] = np.ascontiguousarray(q_w.reshape(c_s, heads, dim), dtype=np.float32)
    out["single_attention_q_projection/bias"] = np.ascontiguousarray(
        t.take(f"{apb}.attention.linear_q.bias").reshape(heads, dim), dtype=np.float32
    )
    out["single_attention_k_projection/weights"] = np.ascontiguousarray(
        t.take_t(f"{apb}.attention.linear_k.weight").reshape(c_s, heads, dim), dtype=np.float32
    )
    out["single_attention_v_projection/weights"] = np.ascontiguousarray(
        t.take_t(f"{apb}.attention.linear_v.weight").reshape(c_s, heads, dim), dtype=np.float32
    )
    out["single_attention_gating_query/weights"] = t.take_t(f"{apb}.attention.linear_g.weight")
    out["single_attention_transition2/weights"] = t.take_t(f"{apb}.attention.linear_o.weight")
    for leaf, arr in _convert_transition(t, f"{pt_prefix}.single_transition").items():
        out[f"single_transition/{leaf}"] = arr
    return out


def _convert_msa_block(t: StateDictTracker, pt_prefix: str, *, is_last_block: bool = False) -> dict[str, np.ndarray]:
    """Convert one MSAModule block (OPM + pair-weighted averaging + msa_transition + pair_stack)."""
    out = _convert_pair_track_block(t, f"{pt_prefix}.pair_stack")
    # Outer product mean
    opm = f"{pt_prefix}.outer_product_mean_msa"
    out["outer_product_mean/layer_norm_input/scale"] = t.take(f"{opm}.layer_norm.weight")
    out["outer_product_mean/layer_norm_input/offset"] = t.take(f"{opm}.layer_norm.bias")
    left_w = t.take_t(f"{opm}.linear_1.weight")  # [c_m, c_outer]
    right_w = t.take_t(f"{opm}.linear_2.weight")
    c_outer = left_w.shape[1]
    out["outer_product_mean/left_projection/weights"] = left_w
    out["outer_product_mean/right_projection/weights"] = right_w
    out_w = t.take_t(f"{opm}.linear_out.weight")  # [c_outer*c_outer, c_z]
    c_z = out_w.shape[1]
    out["outer_product_mean/output_w"] = np.ascontiguousarray(out_w.reshape(c_outer, c_outer, c_z), dtype=np.float32)
    out["outer_product_mean/output_b"] = t.take(f"{opm}.linear_out.bias")
    # Only the final MSA block (`is_last_block=True`) may omit `msa_stack`; non-last blocks must carry it.
    pwa = f"{pt_prefix}.msa_stack.msa_pair_weighted_averaging"
    if not is_last_block or f"{pwa}.layernorm_m.weight" in t.tensors:
        out["msa_attention1/act_norm/scale"] = t.take(f"{pwa}.layernorm_m.weight")
        out["msa_attention1/act_norm/offset"] = t.take(f"{pwa}.layernorm_m.bias")
        out["msa_attention1/pair_norm/scale"] = t.take(f"{pwa}.layernorm_z.weight")
        out["msa_attention1/pair_norm/offset"] = t.take(f"{pwa}.layernorm_z.bias")
        pair_w = t.take_t(f"{pwa}.linear_no_bias_z.weight")  # [c_z, heads]
        heads = pair_w.shape[1]
        out["msa_attention1/pair_logits/weights"] = pair_w
        v_w = t.take_t(f"{pwa}.linear_no_bias_mv.weight")  # [c_m, heads*dim]
        c_m, width = v_w.shape
        dim = width // heads
        out["msa_attention1/v_projection/weights"] = np.ascontiguousarray(
            v_w.reshape(c_m, heads, dim), dtype=np.float32
        )
        out["msa_attention1/gating_query/weights"] = t.take_t(f"{pwa}.linear_no_bias_mg.weight")
        out["msa_attention1/output_projection/weights"] = t.take_t(f"{pwa}.linear_no_bias_out.weight")
        for leaf, arr in _convert_transition(t, f"{pt_prefix}.msa_stack.transition_m").items():
            out[f"msa_transition/{leaf}"] = arr
    return out


def _convert_adaln_transformer_block(
    t: StateDictTracker, pt_prefix: str, leaf_prefix: str, cross_attn: bool
) -> dict[str, np.ndarray]:
    """Convert one DiffusionTransformerBlock (used in token transformer and atom encoder/decoder)."""
    out: dict[str, np.ndarray] = {}
    apb = f"{pt_prefix}.attention_pair_bias"
    out["pair_input_layer_norm/scale"] = t.take(f"{apb}.layernorm_z.weight")
    pair_logits = t.take_t(f"{apb}.linear_nobias_z.weight")  # [c_pair, heads]
    heads = pair_logits.shape[1]
    out["pair_logits_projection/weights"] = pair_logits

    # Query AdaLN
    q_tag = "qsingle_cond" if cross_attn else "single_cond"
    out[f"{leaf_prefix}{q_tag}_layer_norm/scale"] = t.take(f"{apb}.layernorm_a.layernorm_s.weight")
    out[f"{leaf_prefix}{q_tag}_scale/weights"] = t.take_t(f"{apb}.layernorm_a.linear_s.weight")
    out[f"{leaf_prefix}{q_tag}_scale/bias"] = t.take(f"{apb}.layernorm_a.linear_s.bias")
    out[f"{leaf_prefix}{q_tag}_bias/weights"] = t.take_t(f"{apb}.layernorm_a.linear_nobias_s.weight")

    if cross_attn:
        out[f"{leaf_prefix}ksingle_cond_layer_norm/scale"] = t.take(f"{apb}.layernorm_kv.layernorm_s.weight")
        out[f"{leaf_prefix}ksingle_cond_scale/weights"] = t.take_t(f"{apb}.layernorm_kv.linear_s.weight")
        out[f"{leaf_prefix}ksingle_cond_scale/bias"] = t.take(f"{apb}.layernorm_kv.linear_s.bias")
        out[f"{leaf_prefix}ksingle_cond_bias/weights"] = t.take_t(f"{apb}.layernorm_kv.linear_nobias_s.weight")

    q_w = t.take_t(f"{apb}.attention.linear_q.weight")
    c_a, width = q_w.shape
    dim = width // heads
    out[f"{leaf_prefix}q_projection/weights"] = np.ascontiguousarray(q_w.reshape(c_a, heads, dim), dtype=np.float32)
    out[f"{leaf_prefix}q_projection/bias"] = np.ascontiguousarray(
        t.take(f"{apb}.attention.linear_q.bias").reshape(heads, dim), dtype=np.float32
    )
    out[f"{leaf_prefix}k_projection/weights"] = np.ascontiguousarray(
        t.take_t(f"{apb}.attention.linear_k.weight").reshape(c_a, heads, dim), dtype=np.float32
    )
    out[f"{leaf_prefix}v_projection/weights"] = np.ascontiguousarray(
        t.take_t(f"{apb}.attention.linear_v.weight").reshape(c_a, heads, dim), dtype=np.float32
    )
    out[f"{leaf_prefix}gating_query/weights"] = t.take_t(f"{apb}.attention.linear_g.weight")
    out[f"{leaf_prefix}transition2/weights"] = t.take_t(f"{apb}.attention.linear_o.weight")
    out[f"{leaf_prefix}adaptive_zero_cond/weights"] = t.take_t(f"{apb}.linear_a_last.weight")
    out[f"{leaf_prefix}adaptive_zero_cond/bias"] = t.take(f"{apb}.linear_a_last.bias")

    # ConditionedTransitionBlock
    ctb = f"{pt_prefix}.conditioned_transition_block"
    out[f"{leaf_prefix}ffw_single_cond_layer_norm/scale"] = t.take(f"{ctb}.adaln.layernorm_s.weight")
    out[f"{leaf_prefix}ffw_single_cond_scale/weights"] = t.take_t(f"{ctb}.adaln.linear_s.weight")
    out[f"{leaf_prefix}ffw_single_cond_scale/bias"] = t.take(f"{ctb}.adaln.linear_s.bias")
    out[f"{leaf_prefix}ffw_single_cond_bias/weights"] = t.take_t(f"{ctb}.adaln.linear_nobias_s.weight")
    a1 = t.take_t(f"{ctb}.linear_nobias_a1.weight")
    a2 = t.take_t(f"{ctb}.linear_nobias_a2.weight")
    out[f"{leaf_prefix}ffw_transition1/weights"] = np.ascontiguousarray(
        np.concatenate([a1, a2], axis=-1), dtype=np.float32
    )
    out[f"{leaf_prefix}ffw_transition2/weights"] = t.take_t(f"{ctb}.linear_nobias_b.weight")
    out[f"{leaf_prefix}ffw_adaptive_zero_cond/weights"] = t.take_t(f"{ctb}.linear_s.weight")
    out[f"{leaf_prefix}ffw_adaptive_zero_cond/bias"] = t.take(f"{ctb}.linear_s.bias")
    return out


def _stack_blocks(
    blocks: list[dict[str, np.ndarray]],
    scope_prefix: str,
    *,
    pad_missing_last_prefixes: tuple[str, ...] = (),
) -> list[tuple[str, str, np.ndarray]]:
    """Stack per-block dicts along axis 0 into (scope, name, array) records.

    Zero-padding a missing tensor is permitted strictly on the final block (`idx == len(blocks) - 1`)
    and strictly for keys matching `pad_missing_last_prefixes` (used only for MSAModule's final block,
    where Nucleo/Protenix omits `msa_stack` after the final outer product mean).
    """
    keys = sorted({k for b in blocks for k in b})
    records: list[tuple[str, str, np.ndarray]] = []
    last_idx = len(blocks) - 1
    for key in keys:
        sample = next(b[key] for b in blocks if key in b)
        arrs: list[np.ndarray] = []
        for idx, block in enumerate(blocks):
            if key in block:
                arrs.append(block[key])
            elif idx == last_idx and any(key.startswith(prefix) for prefix in pad_missing_last_prefixes):
                arrs.append(np.zeros_like(sample))
            else:
                raise ValueError(f"missing key {key!r} in block {idx} of {scope_prefix}")
        stacked = np.ascontiguousarray(np.stack(arrs, axis=0), dtype=np.float32)
        scope, name = f"{scope_prefix}/{key}".rsplit("/", 1)
        records.append((scope, name, stacked))
    return records


def _convert_atom_encoder(
    t: StateDictTracker,
    pt_root: str,
    scope_root: str,
    prefix: str,
    has_coords: bool,
) -> list[tuple[str, str, np.ndarray]]:
    """Convert AtomAttentionEncoder (used in both input_embedder and diffusion_module)."""
    records: list[tuple[str, str, np.ndarray]] = []

    def emit(rel_path: str, arr: np.ndarray) -> None:
        full = f"{scope_root}/{rel_path}"
        scope, name = full.rsplit("/", 1)
        records.append((scope, name, np.ascontiguousarray(arr, dtype=np.float32)))

    # Reference embeddings: linear_no_bias_f is [128, 385] = [ref_mask(1) | ref_element(128) | ref_atom_name_chars(256)]
    f_w = t.take_t(f"{pt_root}.linear_no_bias_f.weight")  # [385, 128]
    if f_w.shape[0] != 385:
        raise ValueError(f"expected linear_no_bias_f in_features=385, got {f_w.shape}")
    ref_mask_w = f_w[0:1, :]
    ref_elem_w = f_w[1:129, :][ELEM_SHIFT_128]
    ref_name_w = f_w[129:385, :]

    emit(f"{prefix}embed_ref_pos/weights", t.take_t(f"{pt_root}.linear_no_bias_ref_pos.weight"))
    emit(f"{prefix}embed_ref_charge/weights", t.take_t(f"{pt_root}.linear_no_bias_ref_charge.weight"))
    emit(f"{prefix}embed_ref_mask/weights", ref_mask_w)
    emit(f"{prefix}embed_ref_element/weights", ref_elem_w)
    emit(f"{prefix}embed_ref_atom_name/weights", ref_name_w)

    # Atom pair conditioning (both unsuffixed and _1 names, matching AF3 Haiku & protenix2 bundles)
    d_w = t.take_t(f"{pt_root}.linear_no_bias_d.weight")
    invd_w = t.take_t(f"{pt_root}.linear_no_bias_invd.weight")
    cl_w = t.take_t(f"{pt_root}.linear_no_bias_cl.weight")
    cm_w = t.take_t(f"{pt_root}.linear_no_bias_cm.weight")
    emit(f"{prefix}embed_pair_offsets/weights", d_w)
    emit(f"{prefix}embed_pair_offsets_1/weights", d_w)
    emit(f"{prefix}embed_pair_distances/weights", invd_w)
    emit(f"{prefix}embed_pair_distances_1/weights", invd_w)
    emit(f"{prefix}embed_pair_offsets_valid/weights", t.take_t(f"{pt_root}.linear_no_bias_v.weight"))
    # cl is query (row), cm is key (col): transformer.py:946-947
    emit(f"{prefix}single_to_pair_cond_row/weights", cl_w)
    emit(f"{prefix}single_to_pair_cond_row_1/weights", cl_w)
    emit(f"{prefix}single_to_pair_cond_col/weights", cm_w)
    emit(f"{prefix}single_to_pair_cond_col_1/weights", cm_w)
    emit(f"{prefix}pair_mlp_1/weights", t.take_t(f"{pt_root}.small_mlp.1.weight"))
    emit(f"{prefix}pair_mlp_2/weights", t.take_t(f"{pt_root}.small_mlp.3.weight"))
    emit(f"{prefix}pair_mlp_3/weights", t.take_t(f"{pt_root}.small_mlp.5.weight"))
    emit(f"{prefix}project_atom_features_for_aggr/weights", t.take_t(f"{pt_root}.linear_no_bias_q.weight"))

    if has_coords:
        emit(f"{prefix}lnorm_trunk_single_cond/scale", t.take(f"{pt_root}.layernorm_s.weight"))
        emit(f"{prefix}embed_trunk_single_cond/weights", t.take_t(f"{pt_root}.linear_no_bias_s.weight"))
        emit(f"{prefix}lnorm_trunk_pair_cond/scale", t.take(f"{pt_root}.layernorm_z.weight"))
        emit(f"{prefix}embed_trunk_pair_cond/weights", t.take_t(f"{pt_root}.linear_no_bias_z.weight"))
        emit(f"{prefix}atom_positions_to_features/weights", t.take_t(f"{pt_root}.linear_no_bias_r.weight"))

    # 3 AtomTransformer blocks
    stack_name = f"{prefix}atom_transformer_encoder"
    block_dicts = [
        _convert_adaln_transformer_block(
            t,
            f"{pt_root}.atom_transformer.diffusion_transformer.blocks.{i}",
            leaf_prefix=stack_name,
            cross_attn=True,
        )
        for i in range(3)
    ]
    records.extend(_stack_blocks(block_dicts, f"{scope_root}/{stack_name}/__layer_stack_no_per_layer"))
    return records


def convert_state_dict(
    state_dict: dict[str, Any],
    nucleo_config: dict[str, Any] | None = None,
    *,
    assume_empty_returns_zero: bool = False,
) -> tuple[list[tuple[str, str, np.ndarray]], dict[str, Any]]:
    """Convert a Nucleo state_dict into AF3-lineage Haiku (scope, name, array) records + accounting summary."""
    if nucleo_config is None:
        if not assume_empty_returns_zero:
            raise ValueError(
                "Checkpoint has no 'nucleo_config' metadata to verify model.template_embedder.empty_returns_zero=True; "
                "pass --assume-empty-returns-zero only after verifying this checkpoint is nucleo_post_casp."
            )
    else:
        flags = nucleo_config.get("flags", nucleo_config)
        empty_zero = flags.get("model.template_embedder.empty_returns_zero")
        if empty_zero is not True:
            raise ValueError(
                f"Refusing checkpoint with model.template_embedder.empty_returns_zero={empty_zero!r}: "
                "only nucleo_post_casp (empty_returns_zero=True) is exact without RnaTemplateEmbedder."
            )

    t = StateDictTracker(state_dict)
    records: list[tuple[str, str, np.ndarray]] = []

    def emit(full_name: str, arr: np.ndarray) -> None:
        scope, name = full_name.rsplit("/", 1)
        records.append((scope, name, np.ascontiguousarray(arr, dtype=np.float32)))

    # 1. InputFeatureEmbedder (atom encoder for target_feat)
    records.extend(
        _convert_atom_encoder(
            t,
            pt_root="input_embedder.atom_attention_encoder",
            scope_root="diffuser",
            prefix="evoformer_conditioning_",
            has_coords=False,
        )
    )

    # 2. Trunk projections & recycling
    # s_inputs (449 -> 447): [atoms(384) | restype(32) | profile(32) | del_mean(1)] -> AF3 [restype(31)|profile(31)|del(1)|atoms(384)]
    emit("diffuser/evoformer/single_activations/weights",
         t.take_t("linear_no_bias_sinit.weight")[S_INPUTS_PERM_447])
    # pairInitFromSingle=True: Nucleo computes zinit1(s_init)[..., None, :] (row i) + zinit2(s_init)[..., None, :, :] (col j),
    # matching embedder.js `pair[i, j] = left[i] + right[j]`, so zinit1 -> left_single and zinit2 -> right_single.
    emit("diffuser/evoformer/left_single/weights", t.take_t("linear_no_bias_zinit1.weight"))
    emit("diffuser/evoformer/right_single/weights", t.take_t("linear_no_bias_zinit2.weight"))
    emit("diffuser/evoformer/~_relative_encoding/position_activations/weights",
         t.take_t("relative_position_encoding.linear_no_bias.weight"))
    emit("diffuser/evoformer/bond_embedding/weights", t.take_t("linear_no_bias_token_bond.weight"))
    emit("diffuser/evoformer/prev_embedding_layer_norm/scale", t.take("layernorm_z_cycle.weight"))
    emit("diffuser/evoformer/prev_embedding_layer_norm/offset", t.take("layernorm_z_cycle.bias"))
    emit("diffuser/evoformer/prev_embedding/weights", t.take_t("linear_no_bias_z_cycle.weight"))
    emit("diffuser/evoformer/prev_single_embedding_layer_norm/scale", t.take("layernorm_s.weight"))
    emit("diffuser/evoformer/prev_single_embedding_layer_norm/offset", t.take("layernorm_s.bias"))
    emit("diffuser/evoformer/prev_single_embedding/weights", t.take_t("linear_no_bias_s.weight"))

    # 3. MSAModule (4 blocks)
    emit("diffuser/evoformer/msa_activations/weights",
         t.take_t("msa_module.linear_no_bias_m.weight")[MSA_PERM_34])
    emit("diffuser/evoformer/extra_msa_target_feat/weights",
         t.take_t("msa_module.linear_no_bias_s.weight")[S_INPUTS_PERM_447])
    msa_blocks = [_convert_msa_block(t, f"msa_module.blocks.{i}", is_last_block=(i == 3)) for i in range(4)]
    records.extend(
        _stack_blocks(
            msa_blocks,
            "diffuser/evoformer/__layer_stack_no_per_layer/msa_stack",
            pad_missing_last_prefixes=("msa_attention1/", "msa_transition/"),
        )
    )

    # 4. PairformerStack (48 blocks)
    pf_blocks = [_convert_pairformer_block(t, f"pairformer_stack.blocks.{i}") for i in range(48)]
    records.extend(_stack_blocks(pf_blocks, "diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer"))

    # 5. DistogramHead
    emit("diffuser/distogram_head/half_logits/weights", t.take_t("distogram_head.linear.weight"))
    emit("diffuser/distogram_head/half_logits/bias", t.take("distogram_head.linear.bias"))

    # 6. DiffusionModule
    head = "diffuser/~/diffusion_head"
    dc = "diffusion_module.diffusion_conditioning"
    emit(f"{head}/fourier_embedding_weight", t.take(f"{dc}.fourier_embedding.w"))
    emit(f"{head}/fourier_embedding_bias", t.take(f"{dc}.fourier_embedding.b"))
    emit(f"{head}/relpe_projection/weights", t.take_t(f"{dc}.relpe.linear_no_bias.weight"))
    emit(f"{head}/pair_cond_initial_norm/scale", t.take(f"{dc}.layernorm_z.weight"))
    emit(f"{head}/pair_cond_initial_projection/weights", t.take_t(f"{dc}.linear_no_bias_z.weight"))
    for idx, pt_t in enumerate(("transition_z1", "transition_z2")):
        tr = _convert_transition(t, f"{dc}.{pt_t}")
        emit(f"{head}/pair_transition_{idx}ffw_layer_norm/scale", tr["input_layer_norm/scale"])
        emit(f"{head}/pair_transition_{idx}ffw_layer_norm/offset", tr["input_layer_norm/offset"])
        emit(f"{head}/pair_transition_{idx}ffw_transition1/weights", tr["transition1/weights"])
        emit(f"{head}/pair_transition_{idx}ffw_transition2/weights", tr["transition2/weights"])

    emit(f"{head}/single_cond_initial_norm/scale", t.take(f"{dc}.layernorm_s.weight")[SINGLE_COND_PERM_833])
    emit(f"{head}/single_cond_initial_projection/weights",
         t.take_t(f"{dc}.linear_no_bias_s.weight")[SINGLE_COND_PERM_833])
    emit(f"{head}/noise_embedding_initial_norm/scale", t.take(f"{dc}.layernorm_n.weight"))
    emit(f"{head}/noise_embedding_initial_projection/weights", t.take_t(f"{dc}.linear_no_bias_n.weight"))
    for idx, pt_t in enumerate(("transition_s1", "transition_s2")):
        tr = _convert_transition(t, f"{dc}.{pt_t}")
        emit(f"{head}/single_transition_{idx}ffw_layer_norm/scale", tr["input_layer_norm/scale"])
        emit(f"{head}/single_transition_{idx}ffw_layer_norm/offset", tr["input_layer_norm/offset"])
        emit(f"{head}/single_transition_{idx}ffw_transition1/weights", tr["transition1/weights"])
        emit(f"{head}/single_transition_{idx}ffw_transition2/weights", tr["transition2/weights"])

    emit(f"{head}/single_cond_embedding_norm/scale", t.take("diffusion_module.layernorm_s.weight"))
    emit(f"{head}/single_cond_embedding_projection/weights", t.take_t("diffusion_module.linear_no_bias_s.weight"))
    emit(f"{head}/output_norm/scale", t.take("diffusion_module.layernorm_a.weight"))

    # Diffusion atom encoder
    records.extend(
        _convert_atom_encoder(
            t,
            pt_root="diffusion_module.atom_attention_encoder",
            scope_root=head,
            prefix="diffusion_",
            has_coords=True,
        )
    )

    # Diffusion token transformer (24 blocks -> [6, 4, ...])
    tx_blocks = [
        _convert_adaln_transformer_block(
            t,
            f"diffusion_module.diffusion_transformer.blocks.{i}",
            leaf_prefix="transformer",
            cross_attn=False,
        )
        for i in range(24)
    ]
    tx_scope = f"{head}/transformer/__layer_stack_no_per_layer/__layer_stack_no_per_layer"
    for key in sorted(tx_blocks[0].keys()):
        stacked = np.stack([b[key] for b in tx_blocks], axis=0)
        stacked = stacked.reshape(6, 4, *stacked.shape[1:])
        scope, name = f"{tx_scope}/{key}".rsplit("/", 1)
        records.append((scope, name, np.ascontiguousarray(stacked, dtype=np.float32)))

    # Diffusion atom decoder
    dec = "diffusion_module.atom_attention_decoder"
    emit(f"{head}/diffusion_project_token_features_for_broadcast/weights", t.take_t(f"{dec}.linear_no_bias_a.weight"))
    emit(f"{head}/diffusion_atom_features_layer_norm/scale", t.take(f"{dec}.layernorm_q.weight"))
    emit(f"{head}/diffusion_atom_features_to_position_update/weights", t.take_t(f"{dec}.linear_no_bias_out.weight"))
    dec_blocks = [
        _convert_adaln_transformer_block(
            t,
            f"{dec}.atom_transformer.diffusion_transformer.blocks.{i}",
            leaf_prefix="diffusion_atom_transformer_decoder",
            cross_attn=True,
        )
        for i in range(3)
    ]
    records.extend(
        _stack_blocks(dec_blocks, f"{head}/diffusion_atom_transformer_decoder/__layer_stack_no_per_layer")
    )

    # 7. ConfidenceHead
    # i/j axes (confidence.py:195 vs cpu/af3/confidence/confidence.js:23-27):
    # Nucleo: z_init = s1(s_inputs)[..., None, :, :] + s2(s_inputs)[..., None, :] -> s1 is col j, s2 is row i.
    # AF3/colabfold-js: pair[i, j] += right_target_feat_project[i] + left_target_feat_project[j].
    # Therefore: s1 -> left_target_feat_project (col j), s2 -> right_target_feat_project (row i)!
    ch = "confidence_head"
    ch_hk = "diffuser/confidence_head"
    emit(f"{ch_hk}/~_embed_features/left_target_feat_project/weights",
         t.take_t(f"{ch}.linear_no_bias_s1.weight")[S_INPUTS_PERM_447])
    emit(f"{ch_hk}/~_embed_features/right_target_feat_project/weights",
         t.take_t(f"{ch}.linear_no_bias_s2.weight")[S_INPUTS_PERM_447])
    emit(f"{ch_hk}/~_embed_features/distogram_feat_project/weights",
         t.take_t(f"{ch}.linear_no_bias_d.weight"))
    emit(f"{ch_hk}/~_embed_features/distance_feat_project/weights",
         t.take_t(f"{ch}.linear_no_bias_d_wo_onehot.weight"))
    emit(f"{ch_hk}/input_single_norm/scale", t.take(f"{ch}.input_strunk_ln.weight"))
    emit(f"{ch_hk}/input_single_norm/offset", t.take(f"{ch}.input_strunk_ln.bias"))

    ch_blocks = [_convert_pairformer_block(t, f"{ch}.pairformer_stack.blocks.{i}") for i in range(4)]
    records.extend(_stack_blocks(ch_blocks, f"{ch_hk}/__layer_stack_no_per_layer/confidence_pairformer"))

    emit(f"{ch_hk}/logits_ln/scale", t.take(f"{ch}.pde_ln.weight"))
    emit(f"{ch_hk}/logits_ln/offset", t.take(f"{ch}.pde_ln.bias"))
    emit(f"{ch_hk}/left_half_distance_logits/weights", t.take_t(f"{ch}.linear_no_bias_pde.weight"))
    emit(f"{ch_hk}/pae_logits_ln/scale", t.take(f"{ch}.pae_ln.weight"))
    emit(f"{ch_hk}/pae_logits_ln/offset", t.take(f"{ch}.pae_ln.bias"))
    emit(f"{ch_hk}/pae_logits/weights", t.take_t(f"{ch}.linear_no_bias_pae.weight"))
    emit(f"{ch_hk}/plddt_logits_ln/scale", t.take(f"{ch}.plddt_ln.weight"))
    emit(f"{ch_hk}/plddt_logits_ln/offset", t.take(f"{ch}.plddt_ln.bias"))
    # PyTorch [24, 384, 50] -> Haiku [384, 24, 50]
    emit(f"{ch_hk}/plddt_logits/weights", np.transpose(t.take(f"{ch}.plddt_weight"), (1, 0, 2)))
    emit(f"{ch_hk}/experimentally_resolved_ln/scale", t.take(f"{ch}.resolved_ln.weight"))
    emit(f"{ch_hk}/experimentally_resolved_ln/offset", t.take(f"{ch}.resolved_ln.bias"))
    emit(f"{ch_hk}/experimentally_resolved_logits/weights", np.transpose(t.take(f"{ch}.resolved_weight"), (1, 0, 2)))

    # Strict 100% tensor accounting check!
    skipped_by_reason = t.account_remaining()

    mapped_params = sum(int(t.tensors[k].size) for k in t.consumed)
    exported_params = sum(int(arr.size) for _, _, arr in records)
    skipped_keys = [k for keys in skipped_by_reason.values() for k in keys]
    skipped_params = sum(int(t.tensors[k].size) for k in skipped_keys)
    total_params = sum(int(v.size) for v in t.tensors.values())
    assert mapped_params + skipped_params == total_params

    accounting = {
        "model": "nucleo1",
        "total_checkpoint_tensors": len(t.tensors),
        "total_checkpoint_params": total_params,
        "mapped_checkpoint_tensors": len(t.consumed),
        "mapped_checkpoint_params": mapped_params,
        "skipped_checkpoint_tensors": len(skipped_keys),
        "skipped_checkpoint_params": skipped_params,
        "unaccounted_tensors": 0,
        "exported_haiku_records": len(records),
        "exported_haiku_params": exported_params,
        "skipped_by_reason": {
            reason: {
                "count": len(keys),
                "params": sum(int(t.tensors[k].size) for k in keys),
                "keys_sample": keys[:5],
            }
            for reason, keys in skipped_by_reason.items()
        },
        "shapes": {f"{scope}/{name}": list(arr.shape) for scope, name, arr in sorted(records)},
    }
    return records, accounting


def encode_record(scope: str, name: str, array: np.ndarray) -> bytes:
    """Encode one (scope, name, array) record in AF3's `<5i` blob wire format."""
    arr = np.ascontiguousarray(array, dtype=np.float32)
    scope_b = scope.encode("utf-8")
    name_b = name.encode("utf-8")
    dtype_b = b"float32"
    shape_b = struct.pack(f"<{arr.ndim}i", *arr.shape)
    buf = arr.tobytes()
    header = struct.pack("<5i", len(scope_b), len(name_b), len(dtype_b), arr.ndim, len(buf))
    return header + scope_b + name_b + dtype_b + shape_b + buf


def write_blob(out_path: Path, records: list[tuple[str, str, np.ndarray]], identifier: str = "nucleo1") -> None:
    """Write `<5i` records to `.bin` or `.bin.zst` with leading `__meta__/__identifier__` record."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_bytes = identifier.encode("utf-8")[:64].ljust(64, b"\x00")
    meta_arr = np.frombuffer(meta_bytes, dtype=np.uint8)
    scope_b, name_b, dtype_b = b"__meta__", b"__identifier__", b"uint8"
    shape_b = struct.pack("<1i", len(meta_arr))
    meta_rec = (
        struct.pack("<5i", len(scope_b), len(name_b), len(dtype_b), 1, len(meta_bytes))
        + scope_b + name_b + dtype_b + shape_b + meta_bytes
    )

    sorted_records = sorted(records, key=lambda r: (r[0], r[1]))
    if str(out_path).endswith(".zst"):
        import zstandard
        compressor = zstandard.ZstdCompressor(level=3)
        with open(out_path, "wb") as fh:
            with compressor.stream_writer(fh) as writer:
                writer.write(meta_rec)
                for scope, name, arr in sorted_records:
                    writer.write(encode_record(scope, name, arr))
    else:
        with open(out_path, "wb") as fh:
            fh.write(meta_rec)
            for scope, name, arr in sorted_records:
                fh.write(encode_record(scope, name, arr))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="Path to nucleo_post_casp.pt")
    parser.add_argument("--out", required=True, help="Output .bin.zst (or .bin) blob path")
    parser.add_argument("--shapes-out", default=None, help="Optional shapes/accounting JSON path")
    parser.add_argument(
        "--assume-empty-returns-zero",
        action="store_true",
        help="Allow conversion when checkpoint lacks nucleo_config metadata (only if verified nucleo_post_casp)",
    )
    args = parser.parse_args()

    import torch

    ckpt_path = os.path.expanduser(args.checkpoint)
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        print(
            f"WARNING: torch.load(..., weights_only=True) failed ({exc}); "
            "retrying with weights_only=False (only load trusted checkpoints).",
            file=sys.stderr,
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    nucleo_config = ckpt.get("nucleo_config")

    records, accounting = convert_state_dict(
        state_dict,
        nucleo_config=nucleo_config,
        assume_empty_returns_zero=args.assume_empty_returns_zero,
    )
    out_path = Path(os.path.expanduser(args.out))
    write_blob(out_path, records, identifier="nucleo1")

    shapes_path = Path(args.shapes_out) if args.shapes_out else out_path.with_suffix("").with_suffix(".shapes.json")
    shapes_path.write_text(json.dumps(accounting, indent=2) + "\n")

    print(
        f"Converted {args.checkpoint} -> {out_path} ({out_path.stat().st_size / 1048576:.1f} MiB)\n"
        f"  Checkpoint: {accounting['total_checkpoint_tensors']} tensors "
        f"({accounting['total_checkpoint_params'] / 1e6:.3f}M params)\n"
        f"  Mapped:     {accounting['mapped_checkpoint_tensors']} tensors "
        f"({accounting['mapped_checkpoint_params'] / 1e6:.3f}M params) -> "
        f"{accounting['exported_haiku_records']} Haiku records ({accounting['exported_haiku_params'] / 1e6:.3f}M params)\n"
        f"  Skipped:    {accounting['skipped_checkpoint_tensors']} tensors "
        f"({accounting['skipped_checkpoint_params'] / 1e6:.3f}M params), unaccounted: 0"
    )
    for reason, info in accounting["skipped_by_reason"].items():
        print(f"    - {info['count']:4d} tensors ({info['params'] / 1e6:7.3f}M): {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
