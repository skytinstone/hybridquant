# 선행 연구

형식은 제목 | 날짜 | 우리와의 차이 한 줄입니다.

## Recurrent-state 양자화 (직접 경쟁)
- DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization | 2026.08 | GDN/KDA state만 PTQ한 최초 연구라고 주장합니다. 27B 이상 모델을 다루며 KV와의 joint allocation은 없습니다. arXiv 2608.27513
- LeapQuant: Efficient Linear Attention with ... recurrent-state quantization | 2026.09 | 8bit state에서 near-lossless이고 compensator tokens를 씁니다. state만 다룹니다. arXiv 2609.38166
- STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization | 2026.09 | lifetime-aware bit allocation으로 state 내부에서 비트를 배분합니다. KV는 고려하지 않습니다. arXiv 2609.38169
- Why Gated DeltaNet Survives 4-Bit Quantization (NVFP4 W4A4) | 2026.09 | GDN 레이어의 weight/activation 양자화입니다. state 캐시 자체는 다루지 않습니다. arXiv 2609.04098
- Low-Bit Recurrent States in Hybrid Language Models (Chen, He) | 2026.09 | observability Gramian으로 채널별 왜곡 가중치를 구해 calibration 없이 mixed precision을 정합니다. state만 다룹니다. arXiv 2609.30950
- Preserving Updates in Low-Bit Recurrent State Quantization (Li et al.) | 2026.10 | 반올림에 묻히는 작은 갱신을 오차 누적의 원인으로 보고 low-rank bypass와 directional rounding으로 보존합니다. 우리 EF가 겨냥하는 freezing과 같은 현상입니다. state만 다룹니다. arXiv 2610.15709
- When Dynamic Scaling Fails (Jiang) | 2026.10 | 양자화 scale과 state 사이의 feedback을 지적하고, Qwen3.5-0.8B/2B에서 단일 레이어 민감도가 첫 GDN 레이어에 집중된다고 보고합니다(4bit에서 합의 63~78%). 우리 레이어 스윕과 같은 결과이며, 우리는 4B와 half-life 예측의 null result를 더합니다. KV와의 joint allocation은 없습니다. arXiv 2610.15139
- Low-Bit GDN Recurrent-State Quantization: GGA and Pure-Write Sliding Windows (Huang et al.) | 2026.10 | gradient 민감도로 head별 비트를 배분하고 최근 쓰기를 고정밀 sliding window에 둡니다. state만 다룹니다. arXiv 2610.39931
- Quantizing Recurrent Language Models Is Easier Than You Think (Nazari et al.) | 2026.11 | value 축 scale grouping, decay 기반 mixed precision, stochastic rounding으로 8bit state를 만듭니다. 우리 ablation에서는 stochastic rounding이 RTN보다 나빴으므로 대조가 필요합니다. state만 다룹니다. arXiv 2611.01864

## 하이브리드 메모리 역할 (인접)
- What Attention Recalls and Recurrence Controls in Hybrid Language Models (Afendulev et al.) | 2026.09 | 캐시 ablation과 swapping으로 정확한 retrieval이 attention 캐시에 의존함을 보입니다. 양자화는 다루지 않으며, 우리 6.6절의 "retrieval은 KV가 결정한다"와 일치합니다. arXiv 2609.04434

## KV cache 양자화 (배경)
- KIVI (2024), KVQuant (NeurIPS 2024), QAQ, GEAR, SQuat, MiniKV, VecInfer, RateQuant (2026), InnerQ (2026) | 모두 순수 어텐션 모델 대상이며 state가 없습니다.
- PM-KVQ (2025.05), ThinKV (2025.10), KITTY (2025.11), MixKVQ (ACL 2026) | long-CoT 추론 모델용 KV 양자화입니다. 하이브리드가 아닙니다.
- Quantization Hurts Reasoning? (2025.04) | 추론 모델 양자화 실증 연구입니다. KV 4bit는 lossless, 3bit에서 급락합니다. 하이브리드가 아닙니다.

## 인접 (선점 확인용)
- QuantMLA | 2026.09 | MLA dual-path 양자화입니다. 아키텍처가 다릅니다.
- Quant-dLLM (ICLR 2026), DLLMQuant / FAIR-Calib (ICML 2026), STaR-Quant (2026.06) | diffusion LLM 양자화입니다. 아키텍처가 다릅니다.
- QuantVLA (CVPR 2026) | VLA 양자화입니다.
