# hybridquant

### Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs

**Minseok Shin** · Horcrux Technologies, Seoul, Republic of Korea

[![arXiv](https://img.shields.io/badge/arXiv-2611.38968-b31b1b.svg)](https://arxiv.org/abs/2611.38968)
[![Status: Under review at IEEE TNNLS](https://img.shields.io/badge/IEEE%20TNNLS-under%20review-orange.svg)](#submission)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/hybridquant/blob/main/notebooks/01_setup_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code, configurations and raw results for the paper ([arXiv:2611.38968](https://arxiv.org/abs/2611.38968)). Every number in the paper can be traced to a file in `results/`.

## Submission

| Venue | Type | ID | Submitted | Status |
|---|---|---|---|---|
| arXiv | Preprint (cs.LG, cross-listed cs.CL) | [arXiv:2611.38968](https://arxiv.org/abs/2611.38968) | 28 November 2026 | Public (v1) |
| IEEE Transactions on Neural Networks and Learning Systems (TNNLS) | Journal, Regular Paper | TNNLS-2026-P-53014 | 29 November 2026 | Under review |

## What the paper claims

| # | Claim | Evidence |
|---|---|---|
| 1 | **The two memories are highly asymmetric.** | 4-bit KV costs at most 0.03 nats at 0.8B to 9B. A 4-bit recurrent state costs 0.3 to 1.8 nats, and the state needs 8 bits to come within 0.02 nats of bf16. |
| 2 | **The delta rule is the likely cause.** | In Falcon-H1 (Mamba-2), a 4-bit state costs +0.004 nats, which is not significant. This supports the delta-rule explanation but does not isolate it. |
| 3 | **The two errors are nearly additive.** | At 4-bit KV and 4-bit state together, the loss exceeds the sum of the two single losses by only +0.03 to +0.05 nats at small scale and by nothing at 9B. |
| 4 | **Rounding is idempotent.** | Gaussian noise with the same RMS costs 9× more than rounding. Stochastic rounding is 5× worse than round-to-nearest. |
| 5 | **One layer dominates.** | The first GDN layer carries 38% (0.8B) and 80% (4B) of the summed single-layer sensitivity. This ranking does not follow the layer's decay half-life. |
| 6 | **The limiting memory depends on the task.** | Retrieval (NIAH) is limited by the KV cache. Reasoning (GSM8K) is limited by the state: an 8-bit state, lossless on NLL, lowers Qwen3.5-4B accuracy from 0.600 to 0.345. |
| 7 | **Error feedback fixes the state.** | Error feedback restores the 8-bit state to 0.600 on GSM8K, the same as bf16, and keeps the state error from growing over 1,024 decode tokens. |

## Why it matters

| Advantage | Details |
|---|---|
| **First joint study** | To our knowledge, the first study that splits bits between the KV cache and the recurrent state under one shared memory budget. Prior work quantizes only one of the two. |
| **About 3× smaller cache at no measurable accuracy cost** | On Qwen3.5-4B, 4-bit KV with a 6-bit state and error feedback uses 32% of the bf16 cache. Its GSM8K accuracy is not significantly different from bf16. |
| **Drop-in** | Store-time hooks on the `transformers` cache. No model code changes and no custom kernels. |
| **Broad evidence** | 4 model sizes (0.8B to 9B), 2 architectures (Gated DeltaNet, Mamba-2), 2 corpora (WikiText-2, C4) and 3 tasks (language modelling, NIAH, GSM8K). |
| **Reproducible** | 3 seeds × 20 documents per cell, paired-bootstrap 95% CIs and exact McNemar tests. All raw results are committed. The full run takes about 23 A100 hours. |

**Recommended settings on Qwen3.5-4B** (memory relative to bf16 at 512 tokens):

| Setting | Memory | ΔNLL (nats) | GSM8K | NIAH |
|---|---|---|---|---|
| bf16 | 100% | 0 | 0.600 | 1.00 |
| KV4 + S6, error feedback | 32% | +0.044 | 0.555 (n.s.) | 1.00 |
| KV4 + S8, error feedback | 40% | −0.001 | not run | 1.00 |

Full tables are in `paper/tables/`. Per-stage reports are in `results/reports/`.

---

Click a language to expand or collapse the full documentation. / 언어를 눌러 전체 문서를 펼치거나 접을 수 있습니다.

<details open>
<summary><b>English</b></summary>

## What this is

Hybrid LLMs keep two kinds of memory during inference:

| memory | produced by | shape | grows with context? |
|---|---|---|---|
| KV cache | softmax attention layers | `[B, H_kv, T, d]` | yes |
| recurrent state | Gated DeltaNet / Mamba-2 layers | `[B, H, d_k, d_v]` | no (fixed size) |

Softmax attention keeps every past token's key and value and looks them up by similarity, so its memory grows with the context but it can retrieve any token exactly. Linear attention (Gated DeltaNet, Mamba-2) folds the past into one fixed-size matrix that is decayed and rewritten at every token, so its memory is constant but a rounding error written into it is fed back into the next step instead of staying put. This difference in how an error lives on is why the two memories respond so differently to quantization.

Prior work quantizes each memory in isolation. This repo asks a different question: **given a fixed total memory budget, how should the bits be split between the two, and how do their errors interact?**

Everything here is **fake quantization** (quantize, then dequantize, in plain PyTorch). There are no custom kernels. We measure accuracy and memory, not latency.

## What we measure

- **Decode-time NLL.** The prompt is prefilled in one pass and the continuation is fed one token at a time under a quantized cache (teacher forcing). Only this path lets recurrent-state error accumulate, so it is the primary metric. A plain forward-pass perplexity cannot see the state effect.
- **Round-to-nearest versus error feedback.** Every state cell is run twice: plain RTN, and RTN with error feedback (the store residual is carried into the next store).
- **Noise-matched control.** For the additivity check, one side's quantization is replaced by Gaussian noise with the same error RMS. This separates error magnitude from quantization structure.
- **Statistics.** 20 documents x 3 seeds per cell. Seeds select disjoint document blocks. Differences against bf16 are reported with paired per-document bootstrap 95% CIs (1,000 resamples). GSM8K differences are tested with an exact McNemar test on paired problems.
- **Batched decode does not change results.** `tests/test_quant_ext.py` and `tests/test_falcon_batch.py` check that batched and single-document NLLs match.

## Layout

```
src/hybridquant/
  quant.py     fake-quant primitives: asym/sym, group, stochastic rounding, noise match, error-feedback flag
  hooks.py     store-time hooks on transformers cache layers (KV write, state write, EF residuals), coverage check
  compat.py    two Falcon-H1 work-arounds for transformers (see "Falcon-H1" below)
  eval.py      batched teacher-forced decode NLL, batched generation, answer scoring, dtype resolution, model loading
  data.py      WikiText-2 / C4 as one token stream cut into disjoint windows per seed
  config.py    YAML schema, CLI overrides, grid or explicit cells, EF crossing, run list
  budget.py    cache sizes and bit budgets from a model config
  meta.py      run metadata (git commit, library versions, GPU, patches applied) stored in every result row
configs/       one YAML per stage: round 1 (smoke, grid, superadd, grid_4b_core), round 2 (r2_*), round 3 (r3_*)
scripts/
  run_grid.py       decode-NLL grid or cell list from a YAML config, resumable
  layer_sweep.py    quantize one GDN layer's state at a time; decay statistics per layer
  run_gsm8k.py      GSM8K in thinking mode under a quantized cache
  run_niah.py       single-needle NIAH at 4k / 16k context
  run_round1.sh, run_round2.sh, run_round3.sh, run_all.sh   sequential runners with per-step report, commit and push
  finish_run.py     wait for runners, dedupe, regenerate all reports, copy to Drive, commit and push
  dedupe_results.py remove duplicate rows from results/*.jsonl
  check_hooks.py    verify the hooks fire on a real checkpoint (PASS/FAIL)
  diag_decode.py    check that cached decoding matches a plain forward pass for a model
  make_arxiv_bundle.py  build and check the arXiv upload from the last LaTeX build
  vram_check.py, estimate_time.py, strip_tex_comments.py
analysis/
  common.py, report.py, figures.py          stage reports and figures from results files only
  make_tex_tables.py                         LaTeX tables in paper/tables/ (Table 1 and Appendix C)
  fig_overview.py, fig_memory.py, model_table.py   paper Figures 1 and 2 and the model table
notebooks/     01 Colab entry point, 02 equations walkthrough, 03 results dashboard
tests/         63 tests, CPU only, no checkpoint downloads
docs/          experiment_log.md, decision_log.md, related_work.md, refs_verification.md
paper/         figures/, tables/, refs_verified.bib
results/       jsonl results, reports/, figures/, round logs (tracked in git); results/invalid/ holds excluded runs
```

## How the hooks work

`transformers` stores both memories in a `DynamicCache` whose layers are either `DynamicLayer` (attention), `LinearAttentionLayer` (GDN / Mamba-2), or, for Falcon-H1, `LinearAttentionAndFullAttentionLayer` (both). We patch two methods:

* `DynamicLayer.update(k, v)`: quantize the new K/V per token before they are appended
* `LinearAttentionLayer.update_recurrent_state(S)`: quantize `S` before it is stored

so the next decode step reads the rounded value. No model code is touched.

```python
from hybridquant import HybridQuantConfig, load_model, decode_nll
model, tok = load_model("Qwen/Qwen3.5-0.8B")
cfg = HybridQuantConfig.uniform(kv_bits=4, state_bits=8, state_error_feedback=True)
ids = tok(text, return_tensors="pt")["input_ids"]
r = decode_nll(model, ids, prefill_len=256, cfg=cfg, max_decode=256)
print(r.ppl, r.stats)
```

During prefill the chunked kernel keeps the intermediate states in full precision and only the final state is quantized. State error therefore builds up only during token-by-token decoding, which is why `decode_nll` feeds the continuation one token at a time.

## Falcon-H1

Two problems in the transformers version we pin affect Falcon-H1, and `compat.py` works around both. `load_model` applies them automatically, prints which ones it applied, and records them in every result row.

1. `FalconH1RMSNormGated` broadcasts a `[B, dim]` input against a `[B, 1, dim]` gate during single-token decoding, which mixes the rows of a batch.
2. During single-token decoding the Mamba-2 state is updated in place and never passes through `update_recurrent_state`, so the state hook would not see it. The patch re-stores the state through the cache after every token.

Falcon-H1 results produced before these fixes are kept in `results/invalid/` and are not used. See `docs/decision_log.md`.

## Checking the hooks

On GPU the `kernels` hub can replace `Qwen3_5GatedDeltaNet.forward` wholesale, which silently skips the state hook. Check before every experiment:

```bash
python scripts/check_hooks.py --model Qwen/Qwen3.5-0.8B --kv-bits 2 --state-bits 4
# if it reports FAIL with state_calls=0:
python scripts/check_hooks.py --model Qwen/Qwen3.5-0.8B --kv-bits 2 --state-bits 4 --no-hub-kernels
```

## Environment used for the paper

All paper runs used one NVIDIA A100-SXM4-40GB on Colab Pro+, bf16, PyTorch 2.11 and transformers 5.19.0.dev0 (commit `66e0f4a`, pinned in `requirements.txt`). The GDN and Mamba-2 recurrences ran in transformers' pure-PyTorch path, without flash-linear-attention or causal-conv1d. To reproduce the numbers exactly, skip the fast kernels in the notebook's GPU cell.

`load_model(dtype="auto")` picks bf16 on compute capability 8.0 and above and on Apple MPS, fp16 on older CUDA GPUs (T4), and fp32 on CPU. `HQ_DTYPE` or `--dtype` overrides it.

## Reproducing the paper

The three rounds ran in order on Colab. Each runner is resumable: after every step it writes `results/reports/<stage>.md` and the figures, commits `results/` and pushes.

```bash
bash scripts/run_all.sh        # rounds 1 and 2: 0.8B grid, additivity, layer sweep, 4B core, ablation, C4, 2B, 9B, GSM8K, NIAH
bash scripts/run_round3.sh     # round 3: Falcon-H1 rerun, 4B recipe cells and their NIAH, GSM8K S8+EF,
                               #          4B layer sweep, 1,024-token decoding on 0.8B and 4B
python scripts/finish_run.py   # dedupe, regenerate every report, commit and push
```

Valid runs took about 23 A100 GPU hours in total. Per-stage times are in `paper/tables/compute.md`.

Single stages:

```bash
python scripts/run_grid.py --config configs/grid_0.8b.yaml
python scripts/layer_sweep.py --model Qwen/Qwen3.5-0.8B --state-bits 4 --n-docs 8
python scripts/run_gsm8k.py --config configs/r2_gsm8k_4b.yaml
python scripts/run_niah.py --config configs/r2_niah_4b.yaml
```

Reports, figures and paper tables are regenerated from the result files only:

```bash
python analysis/report.py --stage grid_0.8b --inputs results/grid_0.8b.jsonl --out results/reports/grid_0.8b.md
python analysis/report.py --stage all --inputs results/*.jsonl --out results/reports/summary.md
python analysis/make_tex_tables.py      # paper/tables/*.tex
```

## Colab workflow

1. Open the badge above and pick an A100 runtime.
2. **0. Token setup**: store `HF_TOKEN` (model downloads) in Colab Secrets. `GH_TOKEN` is optional and only needed if you want the runner to push results to your own fork; without it, results stay in the runtime and are copied to Drive if mounted.
3. **1. GPU selection** sets the dtype and whether to install the fast kernels.
4. Run the hook check (expects PASS), optionally mount Drive, then start the background runner. After a disconnect, run the same cell again and finished rows are skipped.
5. Watch progress with the monitor cell or `notebooks/03_results_dashboard.ipynb`.

## Local checks on a Mac

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch                 # CPU-only: add --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt pytest
pip install -e .
pytest tests -q
```

On Apple Silicon `load_model` picks MPS automatically and Qwen3.5-0.8B runs as is.

## Status

The preprint is on arXiv as [arXiv:2611.38968](https://arxiv.org/abs/2611.38968) (v1, 28 November 2026), and the manuscript is under review at *IEEE Transactions on Neural Networks and Learning Systems* (submitted 29 November 2026). All three experiment rounds are finished and every number in the paper is in `results/`. See [docs/experiment_log.md](docs/experiment_log.md) for results and [docs/decision_log.md](docs/decision_log.md) for design decisions (both in Korean).

## Data

- WikiText-2 (raw): Merity et al., 2016. `Salesforce/wikitext`, config `wikitext-2-raw-v1`; test split for NLL, train split as NIAH filler.
- C4 (en): Raffel et al., 2020. `allenai/c4`, validation shard 0, first 5,000 documents.
- GSM8K: Cobbe et al., 2021. `openai/gsm8k`, config `main`, test split; a fixed subset of 200 problems (`results/gsm8k_subset200.json`).

## Citation

```bibtex
@misc{shin2026hybridquant,
  title         = {Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs},
  author        = {Shin, Minseok},
  year          = {2026},
  eprint        = {2611.38968},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.38968},
  url           = {https://arxiv.org/abs/2611.38968},
  note          = {Under review at IEEE Transactions on Neural Networks and Learning Systems}
}
```

See also `CITATION.cff`.

## License

MIT, see [LICENSE](LICENSE).

</details>

<details>
<summary><b>한국어</b></summary>

### 투고 현황

| 투고처 | 유형 | 번호 | 투고·게시일 | 상태 |
|---|---|---|---|---|
| arXiv | 프리프린트 (cs.LG, 교차 분류 cs.CL) | [arXiv:2611.38968](https://arxiv.org/abs/2611.38968) | 2026년 11월 28일 | 공개 (v1) |
| IEEE Transactions on Neural Networks and Learning Systems (TNNLS) | 저널, Regular Paper | TNNLS-2026-P-53014 | 2026년 11월 29일 | 심사 중 |

### 논문의 주장

| # | 주장 | 근거 |
|---|---|---|
| 1 | **두 메모리의 민감도가 크게 다릅니다.** | KV를 4비트로 줄여도 0.8B~9B 모두 손실이 0.03 nats 이하입니다. 반면 상태를 4비트로 줄이면 0.3~1.8 nats를 잃고, bf16과 0.02 nats 안으로 맞추려면 8비트가 필요합니다. |
| 2 | **원인은 델타 규칙일 가능성이 큽니다.** | Falcon-H1(Mamba-2)은 상태를 4비트로 줄여도 +0.004 nats로, 유의한 차이가 없습니다. 이 결과는 델타 규칙 원인설을 뒷받침하지만, 원인을 단정하지는 못합니다. |
| 3 | **두 오차는 거의 그대로 더해집니다.** | KV와 상태를 함께 4비트로 줄였을 때의 손실은 각 손실의 합보다 작은 모델에서 +0.03~0.05 nats 클 뿐이고, 9B에서는 차이가 없습니다. |
| 4 | **반올림은 오차를 새로 만들지 않습니다(멱등성).** | 같은 RMS의 가우시안 노이즈를 넣으면 손실이 9배로 커집니다. 확률적 반올림도 일반 반올림보다 5배 나쁩니다. |
| 5 | **첫 번째 층이 거의 전부입니다.** | 첫 GDN 층이 층별 민감도 합의 38%(0.8B), 80%(4B)를 차지합니다. 이 순서는 층의 감쇠 반감기와 무관합니다. |
| 6 | **발목을 잡는 메모리는 과제마다 다릅니다.** | 정보 찾기(NIAH)는 KV 캐시가 좌우합니다. 추론(GSM8K)은 상태가 좌우해서, NLL로는 손실이 없던 8비트 상태가 Qwen3.5-4B의 정답률을 0.600에서 0.345로 떨어뜨립니다. |
| 7 | **오차 피드백이 상태 문제를 해결합니다.** | 8비트 상태의 GSM8K 정답률을 bf16과 같은 0.600으로 되돌리고, 1,024토큰을 디코딩하는 동안 상태 오차가 커지지 않게 막습니다. |

### 이 연구의 장점

| 장점 | 내용 |
|---|---|
| **최초의 공동 연구** | 저자가 아는 한, 하나의 메모리 예산 안에서 KV 캐시와 순환 상태에 비트를 함께 배분한 첫 연구입니다. 기존 연구는 둘 중 하나만 양자화했습니다. |
| **캐시 약 1/3, 정확도 손실은 측정되지 않음** | Qwen3.5-4B에서 KV 4비트 + 상태 6비트 + 오차 피드백 설정은 bf16 캐시의 32%만 씁니다. GSM8K 정답률은 bf16과 유의한 차이가 없습니다. |
| **바로 적용 가능** | `transformers` 캐시에 저장 시점 훅만 겁니다. 모델 코드 수정과 전용 커널이 모두 필요 없습니다. |
| **폭넓은 검증** | 모델 크기 4종(0.8B~9B), 아키텍처 2종(Gated DeltaNet, Mamba-2), 말뭉치 2종(WikiText-2, C4), 과제 3종(언어 모델링, NIAH, GSM8K)으로 검증했습니다. |
| **재현 가능** | 셀마다 시드 3개 × 문서 20개를 쓰고, 짝지은 부트스트랩 95% 신뢰구간과 McNemar 정확 검정으로 판단합니다. 원본 결과는 모두 커밋되어 있으며, 전체 실험은 A100으로 약 23시간 걸립니다. |

**Qwen3.5-4B 권장 설정** (메모리는 512토큰 기준 bf16 대비 비율):

| 설정 | 메모리 | ΔNLL (nats) | GSM8K | NIAH |
|---|---|---|---|---|
| bf16 | 100% | 0 | 0.600 | 1.00 |
| KV 4비트 + 상태 6비트, 오차 피드백 | 32% | +0.044 | 0.555 (유의차 없음) | 1.00 |
| KV 4비트 + 상태 8비트, 오차 피드백 | 40% | −0.001 | 측정 안 함 | 1.00 |

전체 표는 `paper/tables/`에, 단계별 보고서는 `results/reports/`에 있습니다.

---

논문 **"Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"**(Minseok Shin, 2026)의 코드, 실험 설정, 원본 결과를 담은 저장소입니다. 프리프린트는 [arXiv:2611.38968](https://arxiv.org/abs/2611.38968)에 있고, 논문은 *IEEE Transactions on Neural Networks and Learning Systems*에서 심사 중입니다.

## 이 연구는 무엇인가

하이브리드 LLM은 추론하는 동안 두 가지 메모리를 들고 있습니다.

| 메모리 | 만드는 층 | 모양 | 문맥이 길어지면 커지는가 |
|---|---|---|---|
| KV 캐시 | 소프트맥스 어텐션 층 | `[B, H_kv, T, d]` | 커집니다 |
| 순환 상태(recurrent state) | Gated DeltaNet, Mamba-2 층 | `[B, H, d_k, d_v]` | 크기가 고정입니다 |

소프트맥스 어텐션은 지나간 토큰의 키와 값을 모두 저장해 두고 필요할 때 찾아 읽습니다. 그래서 메모리는 문맥 길이만큼 늘어나지만, 어떤 토큰이든 정확히 다시 꺼낼 수 있습니다. 선형 어텐션은 과거 전체를 크기가 고정된 행렬 하나에 압축해 담고, 토큰이 들어올 때마다 이 행렬을 조금씩 지우고 새로 씁니다. 메모리는 늘지 않지만, 한 번 생긴 반올림 오차가 그 자리에 머물지 않고 다음 단계로 계속 넘어갑니다. 두 메모리가 양자화에 전혀 다르게 반응하는 이유가 바로 이 차이입니다.

기존 연구는 두 메모리를 하나씩 따로 양자화했습니다. 이 연구는 질문을 바꿉니다. **전체 메모리 예산이 정해져 있을 때 비트를 두 메모리에 어떻게 나눠야 하는가, 그리고 두 오차는 서로 어떻게 얽히는가?**

모든 양자화는 PyTorch 안에서 양자화한 뒤 바로 되돌리는 **모의 양자화(fake quantization)**입니다. 전용 커널은 쓰지 않으며, 속도가 아니라 정확도와 메모리만 측정합니다.

## 측정 방법

- **디코딩 시점 NLL.** 앞부분은 한 번에 prefill하고, 나머지는 양자화된 캐시를 쓰면서 한 토큰씩 넣어 teacher-forced NLL을 잽니다. 상태 오차는 이 방식에서만 쌓이기 때문에 이것을 주 지표로 씁니다. 문서 전체를 한 번에 통과시키는 일반적인 perplexity로는 상태의 영향이 보이지 않습니다.
- **일반 반올림과 오차 피드백 비교.** 상태를 양자화하는 모든 설정을 일반 반올림(RTN)과 오차 피드백(EF) 두 가지로 돌립니다. 오차 피드백은 저장할 때 생긴 반올림 잔차를 다음 저장 때 더해 주는 방식입니다.
- **노이즈 대조 실험.** 두 오차가 더해지는지 볼 때, 한쪽 양자화를 오차 크기(RMS)가 같은 가우시안 노이즈로 바꿔 봅니다. 오차의 크기와 양자화 고유의 구조를 떼어 보기 위해서입니다.
- **통계.** 설정마다 문서 20개를 시드 3개로 측정하며, 시드마다 서로 겹치지 않는 문서를 고릅니다. bf16과의 차이는 같은 문서끼리 짝지은 부트스트랩 95% 신뢰구간(1,000회)으로 보고합니다. GSM8K의 차이는 같은 문제끼리 짝지은 McNemar 정확 검정으로 판단합니다.
- **배치로 돌려도 결과는 같습니다.** `tests/test_quant_ext.py`와 `tests/test_falcon_batch.py`가 배치 디코딩과 문서 하나씩 디코딩한 NLL이 같은지 확인합니다.

## 폴더 구조

```
src/hybridquant/
  quant.py     모의 양자화 함수: 비대칭/대칭, 그룹, 확률적 반올림, 노이즈 대조, 오차 피드백
  hooks.py     transformers 캐시에 거는 저장 시점 훅(KV 저장, 상태 저장, 오차 피드백 잔차)과 훅 적용 확인
  compat.py    Falcon-H1용 transformers 우회 패치 2개(아래 "Falcon-H1" 참고)
  eval.py      배치 teacher-forced 디코딩 NLL, 배치 생성, 정답 채점, dtype 선택, 모델 로드
  data.py      WikiText-2와 C4를 이어 붙인 뒤 시드마다 겹치지 않는 구간으로 자르는 로더
  config.py    YAML 형식, 명령줄 덮어쓰기, 그리드 또는 개별 셀, 실행 목록
  budget.py    모델 설정에서 캐시 크기와 비트 예산 계산
  meta.py      실행 정보(git 커밋, 라이브러리 버전, GPU, 적용한 패치)를 결과 행마다 기록
configs/       단계마다 YAML 하나: 1라운드(smoke, grid, superadd, grid_4b_core), 2라운드(r2_*), 3라운드(r3_*)
scripts/
  run_grid.py       YAML 설정대로 디코딩 NLL을 측정합니다. 중단 후 이어서 돌릴 수 있습니다
  layer_sweep.py    GDN 층 하나씩만 상태를 양자화하고, 층별 감쇠 통계를 냅니다
  run_gsm8k.py      양자화 캐시로 GSM8K를 thinking 모드로 풉니다
  run_niah.py       4k, 16k 문맥에서 바늘 하나 찾기(NIAH)
  run_round1.sh, run_round2.sh, run_round3.sh, run_all.sh   단계마다 보고서 작성, 커밋, push까지 하는 실행기
  finish_run.py     실행이 끝나기를 기다렸다가 중복 제거, 보고서 재생성, Drive 복사, 커밋과 push
  dedupe_results.py results/*.jsonl의 중복 행 제거
  check_hooks.py    실제 체크포인트에서 훅이 호출되는지 PASS/FAIL로 확인
  diag_decode.py    캐시를 쓴 디코딩이 일반 forward와 같은 값을 내는지 확인
  make_arxiv_bundle.py  마지막 LaTeX 빌드가 읽은 파일로 arXiv 업로드 묶음을 만들고 검증
  vram_check.py, estimate_time.py, strip_tex_comments.py
analysis/
  common.py, report.py, figures.py          결과 파일만으로 단계별 보고서와 그림 생성
  make_tex_tables.py                         paper/tables/의 LaTeX 표(Table 1, 부록 C)
  fig_overview.py, fig_memory.py, model_table.py   논문 그림 1, 그림 2, 모델 표
notebooks/     01 Colab 시작점, 02 수식 검증, 03 결과 대시보드
tests/         테스트 63개, CPU만 사용, 체크포인트 다운로드 없음
docs/          experiment_log.md, decision_log.md, related_work.md, refs_verification.md
paper/         figures/, tables/, refs_verified.bib
results/       jsonl 결과, reports/, figures/, 라운드 로그(git으로 관리), 제외한 실행은 results/invalid/
```

## 훅의 동작 방식

`transformers`는 두 메모리를 모두 `DynamicCache`에 담습니다. 캐시의 층은 어텐션용 `DynamicLayer`, GDN과 Mamba-2용 `LinearAttentionLayer`, 그리고 둘을 함께 가진 Falcon-H1용 `LinearAttentionAndFullAttentionLayer`가 있습니다. 여기서 두 메서드만 바꿉니다.

* `DynamicLayer.update(k, v)`: 새 토큰의 K, V를 캐시에 붙이기 전에 토큰 단위로 양자화합니다.
* `LinearAttentionLayer.update_recurrent_state(S)`: 상태 `S`를 저장하기 전에 양자화합니다.

그래서 다음 디코딩 단계는 반올림된 값을 읽게 됩니다. 모델 코드는 전혀 수정하지 않습니다.

```python
from hybridquant import HybridQuantConfig, load_model, decode_nll
model, tok = load_model("Qwen/Qwen3.5-0.8B")
cfg = HybridQuantConfig.uniform(kv_bits=4, state_bits=8, state_error_feedback=True)
ids = tok(text, return_tensors="pt")["input_ids"]
r = decode_nll(model, ids, prefill_len=256, cfg=cfg, max_decode=256)
print(r.ppl, r.stats)
```

prefill 동안에는 청크 커널이 중간 상태를 full precision으로 유지하고, 마지막 상태만 한 번 양자화합니다. 따라서 상태 오차는 한 토큰씩 디코딩할 때만 쌓이며, `decode_nll`이 이어지는 부분을 한 토큰씩 넣는 것도 이 때문입니다.

## Falcon-H1

이 저장소가 고정한 transformers 버전에는 Falcon-H1에 영향을 주는 문제가 두 가지 있고, `compat.py`가 둘 다 우회합니다. `load_model`이 자동으로 적용하고, 어떤 패치를 적용했는지 출력한 뒤 모든 결과 행에 기록합니다.

1. 한 토큰씩 디코딩할 때 `FalconH1RMSNormGated`가 `[B, dim]` 입력과 `[B, 1, dim]` 게이트를 브로드캐스트하면서, 배치 안의 서로 다른 문서가 섞입니다.
2. 한 토큰씩 디코딩할 때 Mamba-2 상태가 제자리에서 갱신되어 `update_recurrent_state`를 거치지 않습니다. 그래서 상태 훅이 이를 보지 못합니다. 패치는 토큰마다 상태를 캐시를 통해 다시 저장하게 합니다.

이 수정 전에 나온 Falcon-H1 결과는 `results/invalid/`에 따로 보관하며 분석에 쓰지 않습니다. 자세한 경위는 `docs/decision_log.md`에 있습니다.

## 훅 확인

GPU에서는 `kernels` 허브가 `Qwen3_5GatedDeltaNet.forward`를 통째로 바꿔, 상태 훅이 아무 경고 없이 빠질 수 있습니다. 실험 전에 꼭 확인하십시오.

```bash
python scripts/check_hooks.py --model Qwen/Qwen3.5-0.8B --kv-bits 2 --state-bits 4
# state_calls=0으로 FAIL이 나오면:
python scripts/check_hooks.py --model Qwen/Qwen3.5-0.8B --kv-bits 2 --state-bits 4 --no-hub-kernels
```

## 논문 실험 환경

논문의 모든 실험은 Colab Pro+의 NVIDIA A100-SXM4-40GB 한 장에서 bf16, PyTorch 2.11, transformers 5.19.0.dev0(커밋 `66e0f4a`, `requirements.txt`에 고정)로 돌렸습니다. GDN과 Mamba-2 순환 계산은 flash-linear-attention이나 causal-conv1d 없이 transformers의 순수 PyTorch 경로로 실행했습니다. 수치를 그대로 재현하려면 노트북의 GPU 선택 셀에서 고속 커널을 설치하지 마십시오.

`load_model(dtype="auto")`는 compute capability 8.0 이상과 Apple MPS에서 bf16, T4 같은 이전 세대 CUDA GPU에서 fp16, CPU에서 fp32를 고릅니다. `HQ_DTYPE` 환경변수나 `--dtype`으로 바꿀 수 있습니다.

## 논문 재현

세 라운드를 Colab에서 차례로 돌렸습니다. 실행기는 중간에 끊겨도 이어서 돌릴 수 있고, 단계가 끝날 때마다 `results/reports/<stage>.md`와 그림을 만든 뒤 `results/`를 커밋하고 push합니다.

```bash
bash scripts/run_all.sh        # 1, 2라운드: 0.8B 그리드, 가산성, 층별 민감도, 4B 핵심 셀, 형식 비교, C4, 2B, 9B, GSM8K, NIAH
bash scripts/run_round3.sh     # 3라운드: Falcon-H1 재실행, 4B 권장 설정과 그 NIAH, GSM8K 상태 8비트+EF,
                               #          4B 층별 민감도, 0.8B와 4B의 1,024토큰 디코딩
python scripts/finish_run.py   # 중복 제거, 모든 보고서 재생성, 커밋과 push
```

유효한 실행에 든 시간은 A100 기준 약 23시간입니다. 단계별 시간은 `paper/tables/compute.md`에 있습니다.

단계 하나만 돌릴 때는 다음과 같이 합니다.

```bash
python scripts/run_grid.py --config configs/grid_0.8b.yaml
python scripts/layer_sweep.py --model Qwen/Qwen3.5-0.8B --state-bits 4 --n-docs 8
python scripts/run_gsm8k.py --config configs/r2_gsm8k_4b.yaml
python scripts/run_niah.py --config configs/r2_niah_4b.yaml
```

보고서, 그림, 논문 표는 결과 파일만으로 다시 만들 수 있습니다.

```bash
python analysis/report.py --stage grid_0.8b --inputs results/grid_0.8b.jsonl --out results/reports/grid_0.8b.md
python analysis/report.py --stage all --inputs results/*.jsonl --out results/reports/summary.md
python analysis/make_tex_tables.py      # paper/tables/*.tex
```

## Colab에서 돌리기

1. 위의 배지를 눌러 노트북을 열고 A100 런타임을 고릅니다.
2. **0. 토큰 설정**: Colab 보안 비밀(Secrets)에 `HF_TOKEN`(모델 다운로드용)을 넣습니다. `GH_TOKEN`은 선택 사항이며, 실행기가 결과를 본인 fork에 push하게 하려는 경우에만 필요합니다. 없으면 결과는 런타임에 남고, Drive가 연결돼 있으면 Drive로 복사됩니다.
3. **1. GPU 선택**: dtype과 고속 커널 설치 여부를 정합니다.
4. 훅 확인 셀이 PASS인지 본 뒤, 필요하면 Drive를 연결하고 백그라운드 실행 셀을 실행합니다. 연결이 끊기면 같은 셀을 다시 실행하면 되고, 이미 끝난 측정은 건너뜁니다.
5. 진행 상황은 모니터 셀이나 `notebooks/03_results_dashboard.ipynb`에서 봅니다.

## 맥에서 확인하기

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch                 # CPU만 쓸 때는 --index-url https://download.pytorch.org/whl/cpu 를 붙입니다
pip install -r requirements.txt pytest
pip install -e .
pytest tests -q
```

Apple Silicon에서는 `load_model`이 MPS를 자동으로 고르고, Qwen3.5-0.8B가 그대로 돌아갑니다.

## 진행 상황

프리프린트는 arXiv에 [arXiv:2611.38968](https://arxiv.org/abs/2611.38968)(v1, 2026년 11월 28일)로 공개되어 있고, 논문은 *IEEE Transactions on Neural Networks and Learning Systems*에 투고되어 심사 중입니다(2026년 11월 29일 투고). 세 라운드의 실험이 모두 끝났고, 논문의 모든 수치는 `results/`에 있습니다. 결과 기록은 [docs/experiment_log.md](docs/experiment_log.md), 설계 결정은 [docs/decision_log.md](docs/decision_log.md)에 있습니다.

## 데이터

- WikiText-2(raw): Merity et al., 2016. `Salesforce/wikitext`의 `wikitext-2-raw-v1`을 씁니다. test 분할은 NLL에, train 분할은 NIAH의 배경 글에 씁니다.
- C4(en): Raffel et al., 2020. `allenai/c4`의 validation 샤드 0에서 앞 5,000개 문서를 씁니다.
- GSM8K: Cobbe et al., 2021. `openai/gsm8k`의 `main` 설정 test 분할에서 고정한 200문제(`results/gsm8k_subset200.json`)를 씁니다.

## 인용

```bibtex
@misc{shin2026hybridquant,
  title         = {Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs},
  author        = {Shin, Minseok},
  year          = {2026},
  eprint        = {2611.38968},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.38968},
  url           = {https://arxiv.org/abs/2611.38968},
  note          = {Under review at IEEE Transactions on Neural Networks and Learning Systems}
}
```

`CITATION.cff`도 함께 참고하십시오.

## 라이선스

MIT입니다. [LICENSE](LICENSE)를 참고하십시오.

</details>
