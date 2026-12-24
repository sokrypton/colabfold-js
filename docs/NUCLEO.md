# Nucleo (`nucleo1` — `nucleo_post_casp` v1.0.3)

Core browser port of **Nucleo** (`nucleo_post_casp`, `RNA-Structure-AI-HHMI/nucleo` v1.0.3, Apache 2.0): Protenix v1.0.0 backbone (`c_s=384, c_z=128, c_m=64`, 48 pairformer blocks, 4 MSA blocks, 24 diffusion transformer blocks) fine-tuned for RNA and nucleic-acid 3D structure prediction.

## Attribution & License

Nucleo is licensed under the Apache License 2.0:
- Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute.
- Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
- Protenix backbone: Copyright 2024 ByteDance and/or its affiliates.

## Core Scope & Conventions

Core unconditioned folding supports single-sequence inputs and optional `.a3m` RNA/protein/complex MSAs:
- **Checkpoint requirement:** Targets `nucleo_post_casp` (`model.template_embedder.empty_returns_zero=True`), where empty templates are an exact no-op. `tools/convert_nucleo_blob.py` refuses CASP fleet checkpoints (`empty_returns_zero=False`, which double `z += z` on empty templates) and fails closed if `nucleo_config` is absent unless `--assume-empty-returns-zero` is passed explicitly.
- **Operating point:** Upstream defaults `N_cycle = 10` (`defaultRecycles: 9`, ten trunk passes) and `N_step = 200` (`defaultSteps: 200`), overridable by callers.
- **Dialect (`NUCLEO1`):** Inherits `PROTENIX2` with `pairInitFromSingle: true`, `recycleMcDropout: null`, `entityKey: "chain"` (distinct entities per identical polymer chain; ligands remain grouped), `familyMsa: "nucleo"` (enables RNA-only MSAs and Nucleo's unpaired-first single-protein paired merge without altering `protenix2`/`mol1`), `nucleicUnknownRepC1: true` (`C1'` representative atom for unknown `N`/`DN`), `rnaPtm: true` (scopes `ptm_rna` strictly to `NUCLEO1` so other AF3-lineage RNA folds keep unchanged shaders, buffers, and JSON), and `noTemplateEmbedder: true` (refuses user-supplied templates rather than silently dropping them).
- **`ptm_rna`:** US-align RNA $d_0$ (`tmScoreRnaD0`) computed over RNA tokens across CPU, WebGPU (within the 8-storage-binding floor via a single RNA-length-independent `pairHeads` shader reading scalar $d_0^2$ appended past `chain_info`), and WebGL2. Emitted as `ptm_rna` in confidence JSON only when `dialect.rnaPtm` is true and RNA tokens are present; omitted (`undefined`) when no RNA tokens exist (matching `colabfold-js`'s absent-when-inapplicable convention rather than upstream's `0.0` placeholder).
- **Out of core scope (deferred):** `RnaTemplateEmbedder`, `ContactMapModule`, and `ChemicalMappingHead`.

## Conversion & 100% Tensor Accounting

`tools/convert_nucleo_blob.py` enforces strict 100% accounting of every tensor in `nucleo_post_casp.pt` (raising `ValueError` on any unmapped or unexpected key):

| Category | Tensors | Params | Notes |
|---|---:|---:|---|
| Mapped to AF3-lineage Haiku records | 4,083 | 368.064 M | Exported as 361 Haiku records (368.134 M incl. block-3 MSA zero-pad & `_1` atom-pair aliases) |
| Skipped: `ChemicalMappingHead` | 248 | 12.640 M | Auxiliary 1D/2D reactivity head (does not affect 3D coordinates or confidence) |
| Skipped: `ContactMapModule` | 242 | 12.581 M | Deferred conditioning module (skipped when no contact map is passed) |
| Skipped: `RnaTemplateEmbedder` | 130 | 6.314 M | Deferred template module (`empty_returns_zero=True` exact no-op when unconditioned) |
| Skipped: `input_embedder.atom_template_*` | 4 | 0.067 M | Inert without atom templates |
| Skipped: `diffusion_module...atom_template_*` | 3 | 0.0004 M | Inert without atom templates (`transformer.py:670-676`) |
| Skipped: `confidence_head.{lower,upper}_bins` | 2 | 0.0001 M | Constant distogram edges verified against `[3.25..50.75]` step `1.25` |
| **Unaccounted** | **0** | **0** | **Strict assertion in `convert_nucleo_blob.py` & `test/convert_nucleo_blob_test.py`** |
| **Total checkpoint** | **4,712** | **399.667 M** | |

**Quantised bundle (`model-nucleo1-int5`, `int5-g32` asymmetric):** **264.4 MiB** (5.31× compression from 1404.3 MiB float32), **8 shards**, max shard **40.5 MiB** (`225` int5-g32 tensors + `136` float32 norms/biases/Fourier = 1.3 MiB).

## Parity & 10-Recycle Verification (Spark GB10)

Measured against real PyTorch FP32 (`nucleo_post_casp.pt`, `torch.float32`, TF32 disabled, `triangle_*="torch"`) on four targets:
- `rna_hairpin_32`: 32-nt canonical hairpin (`14` WC stem pairs + `GAAA` tetraloop, single-seq)
- `rna_msa_32`: same 32-nt RNA + 8-seq `.a3m` RNA MSA with deletions (`applyNucleoMsa` RNA path)
- `rna_homodimer_mg`: 2× 14-nt identical RNA chains + 2 `MG` ions (`entityKey: "chain"` + grouped ligands)
- `rna_protein_complex`: 20-aa protein + protein `.a3m` MSA + 16-nt RNA (`ptm` vs `ptm_rna` vs `iptm`)

### 1-Recycle Deterministic Seams vs PyTorch FP32

| Target | Arm | `s_inputs` | `s_trunk` | `z_trunk` | `dgram` | 1-step `x_denoised` | `plddt` | `pae` | `|Δptm_rna|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rna_hairpin_32` | JS CPU (`f32`) | `7.66e-8` | `1.75e-7` | `4.92e-7` | `5.85e-7` | — | — | — | `3.32e-8` |
| `rna_hairpin_32` | WebGPU (`f32`) | `7.40e-8` | `5.40e-7` | `7.94e-7` | `1.10e-6` | `1.04e-5` (0.0003 Å) | `1.22e-7` | `8.33e-7` | `3.91e-8` |
| `rna_hairpin_32` | WebGPU (`f16`) | `7.40e-8` | `1.23e-4` | `8.59e-4` | `9.00e-4` | `3.45e-3` (0.068 Å) | `1.22e-7` | `8.33e-7` | `3.91e-8` |
| `rna_hairpin_32` | WebGPU (`int5-g32`) | `2.01e-2` | `3.61e-2` | `4.45e-2` | `7.17e-2` | `3.34e-1` | `4.83e-4` | `1.92e-2` | `6.80e-3` |
| `rna_msa_32` | WebGPU (`f32`) | `7.63e-8` | `5.26e-7` | `7.84e-7` | `1.15e-6` | `3.59e-6` (0.0001 Å) | `1.26e-7` | `5.04e-7` | `6.15e-8` |
| `rna_homodimer_mg` | WebGPU (`f32`) | `8.04e-8` | `5.57e-7` | `8.83e-7` | `1.83e-6` | `2.16e-6` (0.0001 Å) | `2.05e-7` | `3.81e-7` | `5.32e-9` |
| `rna_protein_complex` | WebGPU (`f32`) | `6.32e-8` | `4.48e-7` | `7.47e-7` | `1.66e-6` | `4.28e-6` (0.0001 Å) | `2.34e-7` | `2.94e-7` | `3.82e-8` |

WebGPU single-variant `pairHeads` (`hasRnaTm`, scalar $d_0^2$ appended past `chain_info`) differential vs JS CPU `tmTermsFromLogits`: `tmRna` relRMS `4.48e-7`–`4.93e-7`, `|Δptm_rna|` `3.23e-8`–`1.13e-7` vs CPU (`5.03e-8`–`8.01e-8` vs PyTorch FP32) on `rna_hairpin_32` and `rna_protein_complex`, with zero pipeline recompilation across distinct RNA lengths.

### Full 10-Recycle (`N_cycle=10`, `N_step=200`) Folds on Spark GB10

| Target | Arm | Trunk-10 `z` relRMS | C1' RMSD | C1' lDDT | WC pairs | `ptm_rna` (PyTorch) | `O3'–P` (Å) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rna_hairpin_32` | PyTorch FP32 | — | — | — | 14/14 | 0.5870 | 1.587 | 4.43 |
| `rna_hairpin_32` | WebGPU `f32` | `7.78e-7` | 3.73 Å* | 0.9444 | 14/14 | 0.5731 (`-0.0139`) | 1.614 | 4.45 |
| `rna_hairpin_32` | WebGPU `f16` | `8.06e-4` | 3.73 Å* | 0.9444 | 14/14 | 0.5731 (`-0.0139`) | 1.615 | 4.36 |
| `rna_hairpin_32` | WebGPU `int5-g32` | `4.18e-2` | 3.77 Å* | 0.9259 | 14/14 | 0.5795 (`-0.0075`) | 1.526 | 3.79 |
| `rna_hairpin_32` | Stock Chrome `int5` | `4.18e-2` | 3.76 Å* | 0.9259 | 14/14 | 0.5795 (`-0.0075`) | 1.526 | 4.08 |
| `rna_msa_32` | WebGPU `int5-g32` | `5.21e-2` | 3.84 Å* | 0.8169 | 14/14 | 0.5784 (`+0.0086`) | 1.527 | 2.55 |
| `rna_homodimer_mg` | WebGPU `f32` | `7.79e-7` | 0.577 Å | 1.0000 | — | 0.6569 (`-0.0043`) | 1.618 | 4.30 |
| `rna_homodimer_mg` | WebGPU `int5-g32` | `4.53e-2` | 0.598 Å | 0.9962 | — | 0.6540 (`-0.0072`) | 1.533 | 3.65 |
| `rna_protein_complex` | WebGPU `f32` | `2.14e-2`† | 0.647 Å | 0.9375 | — | 0.5035 (`+0.0094`) | 1.596 | 4.62 |
| `rna_protein_complex` | WebGPU `int5-g32` | `5.19e-2` | 0.542 Å | 0.9706 | — | 0.5105 (`+0.0164`) | 1.495 | 3.80 |

\* On `rna_hairpin_32`, 10-recycle `z_trunk` is exact to `7.78e-7` (`f32`) and all 14/14 WC base pairs form (`C1' lDDT = 0.9444`); the 3.7 Å global RMSD is inferred to reflect helix-bend diffusion sampler variance across independent PRNG streams (PyTorch CUDA RNG vs JS `normalFrom(1)`), not trunk drift.
† For `N_msa > 1`, `msaNativeSample` draws a random MSA subset count per recycle (`Uniform[1, N_msa]`) with independent PRNGs; matching all rows gives `z_trunk = 7.47e-7`.

WebGL2 (`--no-webgpu`, `model-nucleo1-int5`, 1 recycle / 20 steps) verified clean on `rna_hairpin_32` (`ptm=0.7329, ptm_rna=0.6077, rigid=1.0056, O3'-P=1.511 Å, 12.0s`) and `rna_protein_complex` (`ptm=0.4695, ptm_rna=0.4572, rigid=1.0047, O3'-P=1.491 Å, 10.9s`).
