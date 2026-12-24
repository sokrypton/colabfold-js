#!/usr/bin/env python3
"""Unit tests for `tools/convert_nucleo_blob.py`: strict 100% tensor accounting,
empty_returns_zero guard, and algebraic verification of every permutation/transpose.

Runs purely on synthetic tensors (no 1.5 GB checkpoint required).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import convert_nucleo_blob as conv  # noqa: E402


def _make_synthetic_state_dict() -> dict[str, np.ndarray]:
    """Minimal synthetic state_dict carrying every tensor key Nucleo post-CASP carries."""
    sd: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(0)

    def add(name: str, shape: tuple[int, ...]) -> None:
        sd[name] = rng.standard_normal(shape).astype(np.float32) * 0.01

    def add_ln(prefix: str, dim: int, bias: bool = True) -> None:
        add(f"{prefix}.weight", (dim,))
        if bias:
            add(f"{prefix}.bias", (dim,))

    def add_transition(prefix: str, c: int, n: int) -> None:
        add_ln(f"{prefix}.layernorm1", c, True)
        add(f"{prefix}.linear_no_bias_a.weight", (n * c, c))
        add(f"{prefix}.linear_no_bias_b.weight", (n * c, c))
        add(f"{prefix}.linear_no_bias.weight", (c, n * c))

    def add_pair_track(prefix: str, c_z: int = 128) -> None:
        for name in ("tri_mul_out", "tri_mul_in"):
            p = f"{prefix}.{name}"
            add_ln(f"{p}.layer_norm_in", c_z, True)
            add_ln(f"{p}.layer_norm_out", c_z, True)
            for k in ("linear_a_p", "linear_b_p", "linear_a_g", "linear_b_g", "linear_z", "linear_g"):
                add(f"{p}.{k}.weight", (c_z, c_z))
        for name in ("tri_att_start", "tri_att_end"):
            p = f"{prefix}.{name}"
            add_ln(f"{p}.layer_norm", c_z, True)
            add(f"{p}.linear.weight", (4, c_z))
            for k in ("linear_q", "linear_k", "linear_v", "linear_g", "linear_o"):
                add(f"{p}.mha.{k}.weight", (c_z, c_z))
        add_transition(f"{prefix}.pair_transition", c_z, 4)

    def add_pf_block(prefix: str, c_s: int = 384, c_z: int = 128) -> None:
        add_pair_track(prefix, c_z)
        apb = f"{prefix}.attention_pair_bias"
        add_ln(f"{apb}.layernorm_a", c_s, True)
        add_ln(f"{apb}.layernorm_z", c_z, True)
        add(f"{apb}.linear_nobias_z.weight", (16, c_z))
        add(f"{apb}.attention.linear_q.weight", (c_s, c_s))
        add(f"{apb}.attention.linear_q.bias", (c_s,))
        for k in ("linear_k", "linear_v", "linear_g", "linear_o"):
            add(f"{apb}.attention.{k}.weight", (c_s, c_s))
        add_transition(f"{prefix}.single_transition", c_s, 4)

    def add_adaln_block(prefix: str, c_a: int, c_s: int, c_z: int, heads: int, cross: bool) -> None:
        apb = f"{prefix}.attention_pair_bias"
        add_ln(f"{apb}.layernorm_z", c_z, False)
        add(f"{apb}.linear_nobias_z.weight", (heads, c_z))
        for ln in (("layernorm_a", "layernorm_kv") if cross else ("layernorm_a",)):
            add_ln(f"{apb}.{ln}.layernorm_s", c_s, False)
            add(f"{apb}.{ln}.linear_s.weight", (c_a, c_s))
            add(f"{apb}.{ln}.linear_s.bias", (c_a,))
            add(f"{apb}.{ln}.linear_nobias_s.weight", (c_a, c_s))
        add(f"{apb}.attention.linear_q.weight", (c_a, c_a))
        add(f"{apb}.attention.linear_q.bias", (c_a,))
        for k in ("linear_k", "linear_v", "linear_g", "linear_o"):
            add(f"{apb}.attention.{k}.weight", (c_a, c_a))
        add(f"{apb}.linear_a_last.weight", (c_a, c_s))
        add(f"{apb}.linear_a_last.bias", (c_a,))
        ctb = f"{prefix}.conditioned_transition_block"
        add_ln(f"{ctb}.adaln.layernorm_s", c_s, False)
        add(f"{ctb}.adaln.linear_s.weight", (c_a, c_s))
        add(f"{ctb}.adaln.linear_s.bias", (c_a,))
        add(f"{ctb}.adaln.linear_nobias_s.weight", (c_a, c_s))
        add(f"{ctb}.linear_nobias_a1.weight", (2 * c_a, c_a))
        add(f"{ctb}.linear_nobias_a2.weight", (2 * c_a, c_a))
        add(f"{ctb}.linear_nobias_b.weight", (c_a, 2 * c_a))
        add(f"{ctb}.linear_s.weight", (c_a, c_s))
        add(f"{ctb}.linear_s.bias", (c_a,))

    def add_atom_encoder(root: str, c_token: int, has_coords: bool) -> None:
        add(f"{root}.linear_no_bias_f.weight", (128, 385))
        add(f"{root}.linear_no_bias_ref_pos.weight", (128, 3))
        add(f"{root}.linear_no_bias_ref_charge.weight", (128, 1))
        add(f"{root}.linear_no_bias_d.weight", (16, 3))
        add(f"{root}.linear_no_bias_invd.weight", (16, 1))
        add(f"{root}.linear_no_bias_v.weight", (16, 1))
        add(f"{root}.linear_no_bias_cl.weight", (16, 128))
        add(f"{root}.linear_no_bias_cm.weight", (16, 128))
        for idx in (1, 3, 5):
            add(f"{root}.small_mlp.{idx}.weight", (16, 16))
        add(f"{root}.linear_no_bias_q.weight", (c_token, 128))
        if has_coords:
            add_ln(f"{root}.layernorm_s", 384, False)
            add(f"{root}.linear_no_bias_s.weight", (128, 384))
            add_ln(f"{root}.layernorm_z", 128, False)
            add(f"{root}.linear_no_bias_z.weight", (16, 128))
            add(f"{root}.linear_no_bias_r.weight", (128, 3))
            # Diffusion-side atom_template_* tensors (explicitly accounted & skipped)
            add(f"{root}.atom_template_invd_proj.weight", (16, 3))
            add(f"{root}.atom_template_pair_mask_proj.weight", (16, 3))
            add(f"{root}.atom_template_pair_out_proj.weight", (16, 16))
        for i in range(3):
            add_adaln_block(f"{root}.atom_transformer.diffusion_transformer.blocks.{i}", 128, 128, 16, 4, True)

    # Input embedder + unused atom_template_*
    add_atom_encoder("input_embedder.atom_attention_encoder", 384, False)
    add("input_embedder.atom_template_mask_embed.weight", (128, 3))
    add("input_embedder.atom_template_mlp.0.weight", (128, 9))
    add("input_embedder.atom_template_mlp.2.weight", (128, 128))
    add("input_embedder.atom_template_out_proj.weight", (384, 128))

    # Trunk projections
    add("linear_no_bias_sinit.weight", (384, 449))
    add("linear_no_bias_zinit1.weight", (128, 384))
    add("linear_no_bias_zinit2.weight", (128, 384))
    add("relative_position_encoding.linear_no_bias.weight", (128, 139))
    add("linear_no_bias_token_bond.weight", (128, 1))
    add_ln("layernorm_z_cycle", 128, True)
    add("linear_no_bias_z_cycle.weight", (128, 128))
    add_ln("layernorm_s", 384, True)
    add("linear_no_bias_s.weight", (384, 384))

    # MSA module (4 blocks, last block without msa_stack)
    add("msa_module.linear_no_bias_m.weight", (64, 34))
    add("msa_module.linear_no_bias_s.weight", (64, 449))
    for i in range(4):
        b = f"msa_module.blocks.{i}"
        add_pair_track(f"{b}.pair_stack", 128)
        add_ln(f"{b}.outer_product_mean_msa.layer_norm", 64, True)
        add(f"{b}.outer_product_mean_msa.linear_1.weight", (32, 64))
        add(f"{b}.outer_product_mean_msa.linear_2.weight", (32, 64))
        add(f"{b}.outer_product_mean_msa.linear_out.weight", (128, 1024))
        add(f"{b}.outer_product_mean_msa.linear_out.bias", (128,))
        if i < 3:
            pwa = f"{b}.msa_stack.msa_pair_weighted_averaging"
            add_ln(f"{pwa}.layernorm_m", 64, True)
            add_ln(f"{pwa}.layernorm_z", 128, True)
            add(f"{pwa}.linear_no_bias_z.weight", (8, 128))
            add(f"{pwa}.linear_no_bias_mv.weight", (64, 64))
            add(f"{pwa}.linear_no_bias_mg.weight", (64, 64))
            add(f"{pwa}.linear_no_bias_out.weight", (64, 64))
            add_transition(f"{b}.msa_stack.transition_m", 64, 4)

    # 48 Pairformer blocks
    for i in range(48):
        add_pf_block(f"pairformer_stack.blocks.{i}")

    # Distogram
    add("distogram_head.linear.weight", (64, 128))
    add("distogram_head.linear.bias", (64,))

    # Diffusion module
    dc = "diffusion_module.diffusion_conditioning"
    add(f"{dc}.fourier_embedding.w", (256,))
    add(f"{dc}.fourier_embedding.b", (256,))
    add(f"{dc}.relpe.linear_no_bias.weight", (128, 139))
    add_ln(f"{dc}.layernorm_z", 256, False)
    add(f"{dc}.linear_no_bias_z.weight", (128, 256))
    add_transition(f"{dc}.transition_z1", 128, 2)
    add_transition(f"{dc}.transition_z2", 128, 2)
    add_ln(f"{dc}.layernorm_s", 833, False)
    add(f"{dc}.linear_no_bias_s.weight", (384, 833))
    add_ln(f"{dc}.layernorm_n", 256, False)
    add(f"{dc}.linear_no_bias_n.weight", (384, 256))
    add_transition(f"{dc}.transition_s1", 384, 2)
    add_transition(f"{dc}.transition_s2", 384, 2)
    add_ln("diffusion_module.layernorm_s", 384, False)
    add("diffusion_module.linear_no_bias_s.weight", (768, 384))
    add_ln("diffusion_module.layernorm_a", 768, False)
    add_atom_encoder("diffusion_module.atom_attention_encoder", 768, True)
    for i in range(24):
        add_adaln_block(f"diffusion_module.diffusion_transformer.blocks.{i}", 768, 384, 128, 16, False)
    dec = "diffusion_module.atom_attention_decoder"
    add(f"{dec}.linear_no_bias_a.weight", (128, 768))
    add_ln(f"{dec}.layernorm_q", 128, False)
    add(f"{dec}.linear_no_bias_out.weight", (3, 128))
    for i in range(3):
        add_adaln_block(f"{dec}.atom_transformer.diffusion_transformer.blocks.{i}", 128, 128, 16, 4, True)

    # Confidence head
    ch = "confidence_head"
    add(f"{ch}.linear_no_bias_s1.weight", (128, 449))
    add(f"{ch}.linear_no_bias_s2.weight", (128, 449))
    add(f"{ch}.linear_no_bias_d.weight", (128, 39))
    add(f"{ch}.linear_no_bias_d_wo_onehot.weight", (128, 1))
    add_ln(f"{ch}.input_strunk_ln", 384, True)
    for i in range(4):
        add_pf_block(f"{ch}.pairformer_stack.blocks.{i}")
    add_ln(f"{ch}.pde_ln", 128, True)
    add(f"{ch}.linear_no_bias_pde.weight", (64, 128))
    add_ln(f"{ch}.pae_ln", 128, True)
    add(f"{ch}.linear_no_bias_pae.weight", (64, 128))
    add_ln(f"{ch}.plddt_ln", 384, True)
    add(f"{ch}.plddt_weight", (24, 384, 50))
    add_ln(f"{ch}.resolved_ln", 384, True)
    add(f"{ch}.resolved_weight", (24, 384, 2))
    sd[f"{ch}.lower_bins"] = np.linspace(3.25, 50.75, 39, dtype=np.float32)
    sd[f"{ch}.upper_bins"] = np.concatenate([sd[f"{ch}.lower_bins"][1:], np.array([1e6], dtype=np.float32)])

    # Non-core PR #2 / optional scopes (explicitly accounted & skipped)
    add("template_embedder.dummy.weight", (4, 4))
    add("contact_map_module.dummy.weight", (4, 4))
    add("chemical_mapping_head.dummy.weight", (4, 4))
    return sd


class ConvertNucleoBlobTests(unittest.TestCase):
    def test_100_percent_accounting_and_unaccounted_key_raises(self) -> None:
        sd = _make_synthetic_state_dict()
        records, acc = conv.convert_state_dict(
            sd, nucleo_config={"flags": {"model.template_embedder.empty_returns_zero": True}}
        )
        self.assertEqual(acc["unaccounted_tensors"], 0)
        self.assertEqual(acc["exported_haiku_records"], 361)
        self.assertEqual(
            acc["mapped_checkpoint_tensors"] + acc["skipped_checkpoint_tensors"],
            acc["total_checkpoint_tensors"],
        )

        # Adding a single unknown key MUST raise ValueError (watch the gate fail!)
        sd_extra = dict(sd)
        sd_extra["unexpected_new_module.weight"] = np.zeros((4, 4), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "unaccounted checkpoint tensors"):
            conv.convert_state_dict(
                sd_extra, nucleo_config={"flags": {"model.template_embedder.empty_returns_zero": True}}
            )

    def test_refuses_casp_fleet_empty_returns_zero_false(self) -> None:
        sd = _make_synthetic_state_dict()
        with self.assertRaisesRegex(ValueError, "empty_returns_zero"):
            conv.convert_state_dict(
                sd, nucleo_config={"flags": {"model.template_embedder.empty_returns_zero": False}}
            )

    def test_refuses_missing_nucleo_config_unless_explicit_override(self) -> None:
        sd = _make_synthetic_state_dict()
        # Fail closed when nucleo_config is absent
        with self.assertRaisesRegex(ValueError, "no 'nucleo_config' metadata"):
            conv.convert_state_dict(sd, nucleo_config=None)
        # Explicit opt-in allows conversion when metadata is absent
        records, acc = conv.convert_state_dict(sd, nucleo_config=None, assume_empty_returns_zero=True)
        self.assertEqual(len(records), 361)
        self.assertEqual(acc["unaccounted_tensors"], 0)
        # Explicit opt-in MUST NOT override a checkpoint that explicitly declares empty_returns_zero=False
        with self.assertRaisesRegex(ValueError, "empty_returns_zero"):
            conv.convert_state_dict(
                sd,
                nucleo_config={"flags": {"model.template_embedder.empty_returns_zero": False}},
                assume_empty_returns_zero=True,
            )

    def test_verifies_both_lower_and_upper_confidence_bins(self) -> None:
        cfg = {"flags": {"model.template_embedder.empty_returns_zero": True}}
        sd_bad_lower = _make_synthetic_state_dict()
        sd_bad_lower["confidence_head.lower_bins"] = sd_bad_lower["confidence_head.lower_bins"] + 1.0
        with self.assertRaisesRegex(ValueError, "lower_bins"):
            conv.convert_state_dict(sd_bad_lower, nucleo_config=cfg)

        sd_bad_upper_prefix = _make_synthetic_state_dict()
        sd_bad_upper_prefix["confidence_head.upper_bins"] = sd_bad_upper_prefix["confidence_head.upper_bins"].copy()
        sd_bad_upper_prefix["confidence_head.upper_bins"][0] = 9.0
        with self.assertRaisesRegex(ValueError, "upper_bins"):
            conv.convert_state_dict(sd_bad_upper_prefix, nucleo_config=cfg)

        sd_bad_upper_tail = _make_synthetic_state_dict()
        sd_bad_upper_tail["confidence_head.upper_bins"] = sd_bad_upper_tail["confidence_head.upper_bins"].copy()
        sd_bad_upper_tail["confidence_head.upper_bins"][-1] = 100.0
        with self.assertRaisesRegex(ValueError, "upper_bins"):
            conv.convert_state_dict(sd_bad_upper_tail, nucleo_config=cfg)

    def test_rejects_missing_msa_stack_in_non_last_block(self) -> None:
        cfg = {"flags": {"model.template_embedder.empty_returns_zero": True}}
        sd = _make_synthetic_state_dict()
        for key in [k for k in sd if k.startswith("msa_module.blocks.1.msa_stack.")]:
            del sd[key]
        with self.assertRaises(KeyError):
            conv.convert_state_dict(sd, nucleo_config=cfg)
        # _stack_blocks must also reject non-last missing keys even when pad_missing_last_prefixes is set
        b0 = {"msa_attention1/act_norm/scale": np.ones((64,), dtype=np.float32)}
        b1 = {}
        b2 = {"msa_attention1/act_norm/scale": np.ones((64,), dtype=np.float32)}
        with self.assertRaisesRegex(ValueError, "missing key"):
            conv._stack_blocks([b0, b1, b2], "test", pad_missing_last_prefixes=("msa_attention1/",))

    def test_ij_crossing_and_tri_mul_in_swap(self) -> None:
        sd = _make_synthetic_state_dict()
        records, _ = conv.convert_state_dict(
            sd, nucleo_config={"flags": {"model.template_embedder.empty_returns_zero": True}}
        )
        by_name = {f"{s}/{n}": arr for s, n, arr in records}
        # Trunk: zinit1 -> left_single, zinit2 -> right_single
        np.testing.assert_allclose(
            by_name["diffuser/evoformer/left_single/weights"],
            sd["linear_no_bias_zinit1.weight"].T,
        )
        np.testing.assert_allclose(
            by_name["diffuser/evoformer/right_single/weights"],
            sd["linear_no_bias_zinit2.weight"].T,
        )
        # ConfidenceHead: s1[..., None, :, :] (col j) -> left_target_feat_project; s2[..., None, :] (row i) -> right
        np.testing.assert_allclose(
            by_name["diffuser/confidence_head/~_embed_features/left_target_feat_project/weights"],
            sd["confidence_head.linear_no_bias_s1.weight"].T[conv.S_INPUTS_PERM_447],
        )
        np.testing.assert_allclose(
            by_name["diffuser/confidence_head/~_embed_features/right_target_feat_project/weights"],
            sd["confidence_head.linear_no_bias_s2.weight"].T[conv.S_INPUTS_PERM_447],
        )
        # Triangle attention gating_query uses transpose_weights=True in AF3/colabfold-js (NO transpose!)
        np.testing.assert_allclose(
            by_name["diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer/pair_attention1/gating_query/weights"][0],
            sd["pairformer_stack.blocks.0.tri_att_start.mha.linear_g.weight"],
        )
        # Triangle multiplication incoming swaps a and b in interleaved slots [b, a]
        in_proj = by_name["diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer/triangle_multiplication_incoming/projection/weights"][0]
        np.testing.assert_allclose(in_proj[:, 0::2], sd["pairformer_stack.blocks.0.tri_mul_in.linear_b_p.weight"].T)
        np.testing.assert_allclose(in_proj[:, 1::2], sd["pairformer_stack.blocks.0.tri_mul_in.linear_a_p.weight"].T)
        # Outgoing keeps [a, b]
        out_proj = by_name["diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer/triangle_multiplication_outgoing/projection/weights"][0]
        np.testing.assert_allclose(out_proj[:, 0::2], sd["pairformer_stack.blocks.0.tri_mul_out.linear_a_p.weight"].T)
        np.testing.assert_allclose(out_proj[:, 1::2], sd["pairformer_stack.blocks.0.tri_mul_out.linear_b_p.weight"].T)


if __name__ == "__main__":
    unittest.main()
