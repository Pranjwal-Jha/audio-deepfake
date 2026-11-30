# Codec-Invariant & On-Device Audio Deepfake Detection for Indic Languages

B.Tech Major Project. Lightweight, codec-invariant audio deepfake detection for **Hindi and Urdu** voice notes after real messaging compression — WhatsApp/Telegram Opus (12/16/32 kbps), iOS AAC (32 kbps), **2-hop forwarding**, and **telephony band-limiting** — with a distilled, quantized model that runs on a phone in real time.

## Headline results

| Result | Value | Where |
|---|---|---|
| `AASIST-L-Indic-CodecKD` (85 K params) EER on held-out Urdu speakers | **0.00%** on all 7 channel conditions | `results_codeckd_ablation.csv` |
| Same model, disjoint Hindi test set (7-condition mean EER) | **8.57%** (from 56.29% zero-shot) | `results_codeckd_ablation.csv` |
| `AASIST-Indic-CodecKD` (298 K params), Hindi 7-condition mean EER | **6.57%** — matches the 580 M teacher at 1/1947 the size | `results_codeckd_ablation.csv` |
| Real-voice score drift under 2-hop WhatsApp forwarding | **reversed**: `−1.16` → **`+0.63`** logits | `results_codeckd_ablation.csv` |
| On-device INT8 model size / latency | **95.5 KB gzipped**, 276 ms per 4.04 s window on 4 CPU threads (**14.6× real-time**) | `results_ondevice_benchmark.json` |
| 50%-pruned model (43,958 active params) | **114.8 KB gzipped**, 0.00% Urdu EER, 7.14% Hindi EER | `results_ondevice_benchmark.json` |
| Live CPU voice-note scanner warning accuracy | **96.9%** over 256 scans; 2/2 spliced partial-spoof notes caught | `results_scanner_demo.json` |

## Documentation

| Document | Contents |
|---|---|
| **`OPEN_ENDED_RESEARCH_BREAKTHROUGHS.md`** | Master monograph: the `Indic-CodecKD` method, full 7-model ablation, on-device Pareto frontier, scanner verification |
| **`CODEC_FORENSICS_FINDINGS.md`** | Acoustic physics: why real voices collapse (the 3.4–8 kHz band is deleted), and why inference-time calibration cannot fix it |
| **`GENERATOR_AND_ENSEMBLE_INSIGHTS.md`** | Per-generator × per-codec vulnerability matrix, 17-speaker pitch-polarization law, Platt log-odds Graph+SSL ensembling |
| **`EXPERIMENT_REPORT.md`** | Six-model × seven-channel SOTA benchmark and the domain/polarity audit |
| **`ai.md`** | 44-paper literature review integrated with empirical results |
| **`RESEARCH_DIRECTIVE_AND_LAB_LOG.md`** | Project directives and experiment trajectory log |

## Project structure

```
├── aasist/
│   ├── model.py                 # AASIST & AASIST-L architectures
│   ├── predictor.py             # High-level inference API
│   ├── transcoder.py            # Opus/AAC + multihop + telephony simulation
│   ├── ondevice_scanner.py      # Streaming scanner + blind channel diagnostics
│   ├── config.py                # Model hyperparameters
│   └── metrics.py               # EER / FRR / FAR
├── scripts/
│   ├── run_sota_experiments.py      # 6 models × 7 codecs × 2 languages
│   ├── finetune_aasist_indic.py     # Urdu speaker-disjoint fine-tuning PoC
│   ├── train_indic_codeckd.py       # ★ Bilingual teacher-student + codec-consistency
│   ├── benchmark_ondevice_models.py # ★ FP16 / INT8 / pruned / TorchScript + latency
│   ├── realtime_voice_note_scanner.py # ★ Streaming CLI + 256-scan demo suite
│   ├── codec_forensics_analysis.py  # ★ Acoustic forensics + blind channel estimation
│   ├── analyze_generator_and_ensemble.py
│   └── benchmark_indic.py
├── models/
│   ├── weights/                 # AASIST*.pth, Indic-CodecKD checkpoints
│   └── ondevice/                # FP32/FP16/INT8/pruned/TorchScript artifacts
├── benchmark.py                 # Generic dataset benchmark CLI (prepare real/ and fake/)
├── demo.py                      # Pipeline smoke test
└── main.py                      # Status + entry point
```

## Quick start

### 1. Scan a voice note (on-device path, CPU)

```bash
# Real Urdu speaker, forwarded twice on WhatsApp
uv run python scripts/realtime_voice_note_scanner.py \
    --input data_cache/clean/urdu/FTTest_Bonafide_Speaker_11_10.wav \
    --simulate-condition multihop-2x

# XTTS-v2 Hindi deepfake at WhatsApp low bitrate
uv run python scripts/realtime_voice_note_scanner.py \
    --input data_cache/clean/hindi/IndicSynth_000022_xtts_v2.wav \
    --simulate-condition opus-12k
```

Prints a channel diagnosis, per-window scores, effective threshold, verdict (green/yellow/red), CPU latency and real-time factor. `--json` for mobile integration.

### 2. Run the full verification suite

```bash
uv run python scripts/realtime_voice_note_scanner.py --demo-suite --device cpu
```

### 3. Reproduce the training and deployment results

```bash
uv run python scripts/train_indic_codeckd.py        # 7-model ablation → results_codeckd_ablation.csv
uv run python scripts/benchmark_ondevice_models.py  # on-device exports → results_ondevice_benchmark.csv
uv run python scripts/codec_forensics_analysis.py   # acoustics → results_codec_forensics.csv
```

### 4. Python API

```python
from aasist import AASISTPredictor

p = AASISTPredictor(model_type="AASIST-L")              # or "AASIST"
r = p.predict("note.ogg", simulate_codec="opus", bitrate="16k")
print(r["label"], r["bonafide_score"], r["bonafide_prob"])
```

Or the deployed model + streaming engine:

```python
from aasist.ondevice_scanner import OnDeviceScanner

scanner = OnDeviceScanner(model_type="AASIST-L", device="cpu", threads=4)
result = scanner.scan_file("voice_note.m4a")
print(result.verdict, result.channel.regime, result.realtime_factor)
```

`OnDeviceScanner` auto-resolves weights in order: `AASIST-L-indic-codeckd.pth` → `-indic-clean.pth` → `-indic-codec.pth` → `AASIST-L.pth` → TorchScript mobile artifact.

### 5. Benchmark your own dataset

```
data/hindi/
├── real/   # bonafide clips
└── fake/   # synthetic / TTS / VC clips
```

```bash
uv run python benchmark.py --dataset_dir data/hindi \
    --codecs none opus-12k opus-16k opus-32k aac-32k multihop-2x telephony-opus16k
```

Reports EER, accuracy, bona-fide false alarm rate (FRR) and spoof evasion rate (FAR) per condition.

## Notes on the metrics

- **EER** is threshold-free and can hide everything. Always read it next to **FRR at a fixed FAR** and to the **frozen-threshold FRR** (the threshold is calibrated on clean audio at 5% FRR, then applied unchanged to compressed audio — this is what a deployed app actually does).
- An EER above 50% means the detector ranks fakes as *more real* than real speech (polarity inversion). `calibrated_eer_pct = min(raw, 100 − raw)` audits this explicitly; see `EXPERIMENT_REPORT.md` §2.
- The datasets used here (CSALT Urdu, IndicSynth, IndicVoices) are CC BY-NC 4.0. Transcoded derivatives inherit those terms.
