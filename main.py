"""Main entry point for B.Tech Audio Deepfake Detection Project."""

import sys
from pathlib import Path
import torch

from aasist import AASISTPredictor


def main():
    print("=" * 60)
    print("  B.Tech Major Project: Codec-Invariant Audio Deepfake Detection")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    predictor = AASISTPredictor(model_type="AASIST")
    param_count = sum(p.numel() for p in predictor.model.parameters())
    print(f"AASIST Model: Loaded successfully ({param_count:,} parameters)")

    print("\nAvailable tools & scripts:")
    print("  1. Run pipeline demo:")
    print("     $ uv run python demo.py")
    print("\n  2. Benchmark on regional language audio dataset:")
    print("     $ uv run python benchmark.py --real_dir <path_to_real> --fake_dir <path_to_fake>")
    print("\n  3. Python usage:")
    print("     >>> from aasist import AASISTPredictor")
    print("     >>> predictor = AASISTPredictor()")
    print("     >>> result = predictor.predict('audio.wav', simulate_codec='opus', bitrate='16k')")
    print("     >>> print(result['label'], result['bonafide_score'])")
    print("=" * 60)


if __name__ == "__main__":
    main()
