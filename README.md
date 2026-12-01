# Greedy Hadamard Alignment for LLM Quantization

![Last updated](https://img.shields.io/badge/last%20updated-2026--12--01-blue)

This repository contains the official code for [Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization](https://aclanthology.org/2026.aacl-long.70/) (AACL-IJCNLP 2026, **Oral**).

For deployment, see [KVCache Quantization and Offload Library](https://github.com/open-edge-platform/edge-ai-libraries/tree/main/libraries/kv-quant-offload) in Open Edge Platform's edge-ai-libraries. It is a separate 4-bit KV-cache codec for LMCache that quantizes KV chunks as they are offloaded from XPU memory to host memory or disk; its C++ (AVX2 / AVX-512) and SYCL Hadamard kernels take GHA's signs `D` and permutation `P` through an `H·D·P·x` interface.

## News

- **2026-12-01**: Added Table 1 pre-RoPE results with independent prefill ([details](#pre-rope-results-with-independent-prefill)).
- **2026-11-26**: Initial code release.

## Abstract

Hadamard preprocessing is widely used in large language model (LLM) quantization to reduce activation coherence and suppress peaks. Existing methods typically rely on random sign flips before the Hadamard transform, which do not use information from the target data distribution. We propose Greedy Hadamard Alignment (GHA), a simple training-free method to build a signed-permutation preconditioner from calibration data. GHA uses a pooled representative activation, a greedy search over flat targets, and an efficient alignment step that is analytically optimal once the target is fixed. We also study when one shared GHA preconditioner can transfer across LLM activations. GHA works best when activations are directionally aligned and stable across calibration sources. Overall, GHA improves post-quantization model quality over randomized Hadamard baselines, with the strongest gains in KV-cache quantization, more moderate gains for hidden states, and little compute overhead during inference.

<p align="center">
  <img src="assets/figure1.png" alt="Figure 1" width="100%">
</p>
<p align="center"><em>Figure 1: Illustrative pre-RoPE Key distribution from Llama-2-7B (layer 5, head 0)
before transform, with RHT, and with GHA (calibrated using channel-wise medians).</em></p>

<p align="center">
  <img src="assets/figure5.png" alt="Figure 5" width="50%">
</p>
<p align="center"><em>Figure 5: Unit-sphere visualization of GHA's surrogate objective. The contours show
the surrogate (the distance from the Hadamard output y to a flat target), and the heatmap and polar radius show ‖y‖∞.
The two are broadly aligned, so lowering the surrogate tends to lower the peak ‖y‖∞.</em></p>

## Usage

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

To reproduce Table 1 (RULER-4096) and Table 3 (GSM8K):

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/table1_gha.sh    # GHA
CUDA_VISIBLE_DEVICES=1 bash scripts/table1_rht.sh    # RHT, direct quantization
CUDA_VISIBLE_DEVICES=2 bash scripts/table1_sota.sh   # DFRot, ButterflyQuant, GSR, MassDiff
CUDA_VISIBLE_DEVICES=3 bash scripts/table3_gsm8k.sh  # GSM8K
python scripts/summarize_ruler_main.py
python scripts/summarize_gsm8k_main.py
```

## Pre-RoPE results with independent prefill

The paper's pre-RoPE results quantize K/V inside the prefill forward (sequential prefill, `--pre-rope-prefill sequential`, the default). Deployed systems typically run an unquantized prefill and quantize only the cached values, which is independent prefill (`--pre-rope-prefill independent`). The two *ind.* columns below use independent prefill; all other columns are Table 1 of the paper.

| Model | Method | Post-PL | Post-PH | Pre-PL (seq.) | Pre-PH (seq.) | Pre-PL (ind.) | Pre-PH (ind.) |
|---|---|---:|---:|---:|---:|---:|---:|
| LLaMA-3.1 8B | FP16 | 95.71 | 95.71 | 95.71 | 95.71 | 95.71 | 95.71 |
|  | Direct Quant. | 87.44 | 87.44 | 63.86 | 63.86 | 88.90 | 88.90 |
|  | RHT | 94.25±0.28 | 92.99±0.39 | 83.12±1.39 | 79.23±0.79 | 94.88±0.20 | 94.07±0.20 |
|  | GHA (mean) | <u>**94.39±0.22**</u> | <u>**93.51±0.22**</u> | **84.61±0.93** | **79.63±2.04** | <u>**95.08±0.09**</u> | **94.28±0.17** |
|  | GHA (median) | **94.26±0.13** | **93.30±0.52** | **84.77±0.49** | **80.00±1.61** | **94.90±0.12** | <u>**94.35±0.28**</u> |
|  | GHA (extreme) | 94.07±0.23 | **93.07±0.38** | **84.38±0.80** | **80.67±1.21** | 94.81±0.22 | **94.11±0.31** |
|  | DFRot | 94.06±0.33 | 91.77±0.75 | <u>**86.13±1.37**</u> | 77.96±1.68 | 94.51±0.23 | 92.29±0.39 |
|  | ButterflyQuant | 93.61±0.26 | **93.01±0.54** | 81.71±1.60 | 72.25±2.46 | 94.77±0.18 | 94.04±0.26 |
|  | GSR | – | **93.23** | – | <u>**81.13**</u> | – | 93.91 |
|  | MassDiff | 94.14±0.24 | – | **85.04±0.72** | – | **94.96±0.10** | – |
|  | MassDiff+GHA | **94.27±0.23** | – | **85.27±0.70** | – | **94.96±0.10** | – |
| Qwen3 4B | FP16 | 93.36 | 93.36 | 93.36 | 93.36 | 93.36 | 93.36 |
|  | Direct Quant. | 84.27 | 84.27 | 57.39 | 57.39 | 84.35 | 84.35 |
|  | RHT | 91.53±0.45 | 90.36±0.40 | 78.61±1.90 | 74.25±0.69 | 92.14±0.26 | 90.95±0.32 |
|  | GHA (mean) | **91.89±0.30** | **91.02±0.18** | 76.07±3.30 | <u>**78.29±1.13**</u> | **92.22±0.37** | <u>**91.63±0.27**</u> |
|  | GHA (median) | **91.83±0.24** | <u>**91.14±0.38**</u> | 76.53±1.66 | **77.79±1.52** | **92.23±0.18** | **91.48±0.37** |
|  | GHA (extreme) | <u>**91.95±0.34**</u> | **91.01±0.30** | **79.99±3.23** | **77.11±1.30** | **92.26±0.15** | **91.55±0.41** |
|  | DFRot | **91.60±0.17** | 89.49±0.47 | <u>**81.73±1.96**</u> | 70.77±1.95 | 91.97±0.20 | 89.65±0.62 |
|  | ButterflyQuant | **91.71±0.29** | **90.72±0.38** | 74.64±3.75 | 67.52±3.68 | 92.00±0.23 | 90.55±0.39 |
|  | GSR | – | **90.78** | – | **74.69** | – | **91.46** |
|  | MassDiff | 91.51±0.36 | – | **81.04±1.82** | – | <u>**92.27±0.29**</u> | – |
|  | MassDiff+GHA | **91.60±0.32** | – | **79.97±2.24** | – | **92.26±0.28** | – |

RULER-4096 accuracy under 2-bit asymmetric KV-cache quantization (Keys: per-channel; Values: per-token), mean ± std over 10 calibration seeds (GSR is deterministic). **Bold**: above RHT in the same column; <u>underlined</u>: best in the column.

To reproduce the *ind.* columns (the summary reads the Post columns from the runs of `table1_gha.sh`, `table1_rht.sh` and `table1_sota.sh`):

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/table1_independent.sh
python scripts/summarize_ruler_main.py --pre-root results-pre-rope-independent --out-dir analysis/independent
```

## Citation

```bibtex
@inproceedings{ye-etal-2026-less,
    title = "Less Random, More Incoherent: Greedy {H}adamard Alignment for {LLM} Quantization",
    author = "Ye, Yun  and
      Wu, Zhaoqi  and
      Wang, Xueshu  and
      Zhang, Cong  and
      Yongbo, Zhu  and
      Sun, Zhonghua  and
      XU, Beryl",
    editor = "Zhang, Yue  and
      Xu, Ruifeng  and
      Purwarianti, Ayu  and
      Rong, Tong  and
      Suzuki, Jun",
    booktitle = "Proceedings of the 15th International Joint Conference on Natural Language Processing and the 5th Conference of the {A}sia-Pacific Chapter of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = nov,
    year = "2026",
    address = "Hengqin, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.aacl-long.70/",
    doi = "10.18653/2026.aacl-long.70",
    pages = "1526--1540",
    ISBN = "979-8-89176-439-2"
}
```

## Contact

For questions, please contact the corresponding author, Yun Ye (<yun.ye@intel.com>).
