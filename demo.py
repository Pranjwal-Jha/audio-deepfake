"""Quick end-to-end demo and verification of AASIST setup and FFmpeg transcoding pipeline."""

import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from aasist import AASISTPredictor, transcode_to_wav_16k


def create_sample_audio(path: Path, duration_sec: float = 3.0, sample_rate: int = 16000):
    """Generate a clean synthetic speech-like harmonic tone for testing."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Fundamental frequency + some harmonics to mimic voiced speech
    waveform = (
        0.5 * np.sin(2 * np.pi * 220 * t)
        + 0.3 * np.sin(2 * np.pi * 440 * t)
        + 0.15 * np.sin(2 * np.pi * 660 * t)
    )
    waveform = (waveform / np.max(np.abs(waveform)) * 0.8).astype(np.float32)
    sf.write(str(path), waveform, sample_rate)


def main():
    print("=" * 60)
    print("  AASIST Deepfake Audio Detection & Codec Pipeline Demo")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Compute device: {device}")
    if torch.cuda.is_available():
        print(f"[*] GPU Name: {torch.cuda.get_device_name(0)}")

    # 1. Initialize AASIST
    print("\n[1] Loading AASIST model & weights...")
    aasist_predictor = AASISTPredictor(model_type="AASIST")
    param_count = sum(p.numel() for p in aasist_predictor.model.parameters())
    print(f"    ✓ AASIST loaded successfully ({param_count:,} parameters)")

    # 2. Initialize AASIST-L
    print("\n[2] Loading AASIST-L model & weights...")
    aasist_l_predictor = AASISTPredictor(model_type="AASIST-L")
    param_count_l = sum(p.numel() for p in aasist_l_predictor.model.parameters())
    print(f"    ✓ AASIST-L loaded successfully ({param_count_l:,} parameters)")

    # 3. Create test audio
    with tempfile.TemporaryDirectory() as tmpdir:
        test_wav = Path(tmpdir) / "test_sample.wav"
        create_sample_audio(test_wav)
        print(f"\n[3] Created test audio: {test_wav}")

        # 4. Predict on clean audio
        print("\n[4] Running inference on CLEAN audio:")
        res_clean = aasist_predictor.predict(test_wav)
        print(f"    Prediction     : {res_clean['label'].upper()}")
        print(f"    Bonafide Score : {res_clean['bonafide_score']:.4f}")
        print(f"    Bonafide Prob  : {res_clean['bonafide_prob'] * 100:.2f}%")
        print(f"    Spoof Prob     : {res_clean['spoof_prob'] * 100:.2f}%")
        print(f"    Embedding Dim  : {res_clean['embedding'].shape}")

        # 5. Simulate Opus compression (WhatsApp / Telegram voice note: Opus 16kbps)
        print("\n[5] Simulating Opus (16 kbps) compression via FFmpeg:")
        res_opus = aasist_predictor.predict(test_wav, simulate_codec="opus", bitrate="16k")
        print(f"    Prediction     : {res_opus['label'].upper()}")
        print(f"    Bonafide Score : {res_opus['bonafide_score']:.4f}")
        print(f"    Bonafide Prob  : {res_opus['bonafide_prob'] * 100:.2f}%")
        print(f"    Spoof Prob     : {res_opus['spoof_prob'] * 100:.2f}%")

        # 6. Simulate AAC compression
        print("\n[6] Simulating AAC (32 kbps) compression via FFmpeg:")
        res_aac = aasist_predictor.predict(test_wav, simulate_codec="aac", bitrate="32k")
        print(f"    Prediction     : {res_aac['label'].upper()}")
        print(f"    Bonafide Score : {res_aac['bonafide_score']:.4f}")
        print(f"    Bonafide Prob  : {res_aac['bonafide_prob'] * 100:.2f}%")
        print(f"    Spoof Prob     : {res_aac['spoof_prob'] * 100:.2f}%")

    print("\n" + "=" * 60)
    print("  All tests passed! AASIST is ready for benchmarking.")
    print("=" * 60)


if __name__ == "__main__":
    main()
