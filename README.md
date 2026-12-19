<p align="center">
  <img src="assets/logo.png" alt="Evolution-Infer" width="360">
</p>

## Benchmark

<p align="center">
  <img src="results/baseline_all.png" alt="Benchmark" width="100%">
</p>
GPU 单卡 NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)（Driver `580.82.09`）

CPU Intel Xeon Platinum 8470Q

`Python 3.12.3`、`PyTorch 2.14.0+cu132`、`CUDA 13.2`、`FlashInfer 0.7.3`、`TileLang 0.1.12`

Baseline 框架 `vLLM 0.34.0`（关闭 Prefix Caching、开启 Chunked Prefill 与 CUDA Graph）

模型 `Qwen3.8-27B`

采样温度 `Temperature = 0`

> 项目文档还在整理，有些收尾没做。

## 模型权重

<https://huggingface.co/zlxFTH/evolution-infer>
