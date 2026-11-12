# Codec-Invariant Audio Deepfake Detection

B.Tech Major Project implementing lightweight, codec-invariant audio deepfake detection across messaging channels (Opus/AAC at 12–32 kbps).

## Project Structure

```
├── aasist/                   # AASIST model package
│   ├── model.py              # AASIST & AASIST-L PyTorch architectures
│   ├── predictor.py          # High-level inference API (AASISTPredictor)
│   ├── config.py             # Hyperparameter configs for AASIST / AASIST-L
│   ├── transcoder.py         # FFmpeg Opus/AAC lossy codec simulation
│   └── metrics.py            # EER & classification metrics
├── models/
│   └── weights/              # Pretrained model weights
│       ├── AASIST.pth        # AASIST (~298K params, 1.3MB)
│       └── AASIST-L.pth      # AASIST-L (~85K params, 417KB)
├── benchmark.py              # CLI benchmark tool for regional language datasets
├── demo.py                   # Verification & end-to-end pipeline demo
├── main.py                   # Quick status and entry point
├── pyproject.toml            # Project dependencies managed via `uv`
└── uv.lock
```

## Quick Start

### 1. Verify Environment & Demo
Run the pipeline demo (loads models on your GPU, tests clean audio and FFmpeg Opus 16kbps / AAC 32kbps compression):

```bash
uv run python demo.py
```

### 2. Python API Usage

```python
from aasist import AASISTPredictor

# Automatically uses CUDA if available (RTX 4060)
predictor = AASISTPredictor(model_type="AASIST")  # or "AASIST-L"

# 1. Clean audio prediction
result = predictor.predict("path/to/audio.wav")
print(result["label"])           # 'bonafide' (real) or 'spoof' (fake)
print(result["bonafide_score"])  # Higher = more likely genuine
print(result["bonafide_prob"])   # Softmax probability

# 2. Simulate WhatsApp / Telegram Opus compression (16 kbps)
result_compressed = predictor.predict(
    "path/to/audio.wav",
    simulate_codec="opus",
    bitrate="16k"
)
print(result_compressed)
```

### 3. Benchmarking on Regional Languages (Hindi / Urdu)

Prepare a folder with real and fake audio files:
```
data/hindi/
├── real/   # Bonafide real speech clips (.wav / .flac / .mp3)
└── fake/   # Synthetic / TTS deepfake clips (.wav / .flac / .mp3)
```

Run benchmark across uncompressed, Opus (12k, 16k, 32k), and AAC:

```bash
uv run python benchmark.py \
    --real_dir data/hindi/real \
    --fake_dir data/hindi/fake \
    --codecs none opus-12k opus-16k opus-32k aac-32k
```

This will output a comparative table reporting:
- **EER (%)** (Equal Error Rate)
- **Accuracy (%)**
- **Bona fide False Alarm Rate** (genuine voice misclassified as fake)
- **Spoof Evasion Rate** (deepfake voice escaping detection)
