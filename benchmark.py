"""Benchmark AASIST on audio datasets across codecs (Opus, AAC, uncompressed).
Evaluates EER, Accuracy, Bona fide false alarm rate, and Spoof evasion rate.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Tuple
import numpy as np
from tqdm import tqdm

from aasist import AASISTPredictor, compute_eer, compute_classification_metrics
from aasist.transcoder import transcode_to_wav_16k


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def find_audio_files(folder: Path) -> List[Path]:
    """Recursively collect audio files from a directory."""
    if not folder.exists():
        return []
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]


def evaluate_dataset(
    predictor: AASISTPredictor,
    real_files: List[Path],
    fake_files: List[Path],
    codec: str = "none",
    bitrate: str = "16k",
    desc: str = "Evaluating",
) -> dict:
    """Evaluate predictor on real and fake audio lists under optional codec compression."""
    bonafide_scores = []
    spoof_scores = []
    y_true = []
    y_pred = []
    all_scores = []

    # 1. Process Real (Bonafide) files -> label 1
    for f in tqdm(real_files, desc=f"{desc} [Real]", leave=False):
        try:
            res = predictor.predict(
                f,
                simulate_codec=None if codec == "none" else codec,
                bitrate=bitrate,
            )
            score = res["bonafide_score"]
            bonafide_scores.append(score)
            y_true.append(1)
            y_pred.append(1 if res["is_real"] else 0)
            all_scores.append(score)
        except Exception as e:
            print(f"[Warning] Failed processing {f.name}: {e}", file=sys.stderr)

    # 2. Process Fake (Spoof) files -> label 0
    for f in tqdm(fake_files, desc=f"{desc} [Fake]", leave=False):
        try:
            res = predictor.predict(
                f,
                simulate_codec=None if codec == "none" else codec,
                bitrate=bitrate,
            )
            score = res["bonafide_score"]
            spoof_scores.append(score)
            y_true.append(0)
            y_pred.append(1 if res["is_real"] else 0)
            all_scores.append(score)
        except Exception as e:
            print(f"[Warning] Failed processing {f.name}: {e}", file=sys.stderr)

    bonafide_arr = np.array(bonafide_scores, dtype=np.float64)
    spoof_arr = np.array(spoof_scores, dtype=np.float64)
    y_true_arr = np.array(y_true, dtype=np.int32)
    y_pred_arr = np.array(y_pred, dtype=np.int32)
    all_scores_arr = np.array(all_scores, dtype=np.float64)

    metrics = compute_classification_metrics(y_true_arr, y_pred_arr, scores=all_scores_arr)
    metrics["num_real"] = len(bonafide_arr)
    metrics["num_fake"] = len(spoof_arr)
    metrics["codec"] = codec
    metrics["bitrate"] = bitrate
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark AASIST on regional languages & codecs.")
    parser.add_argument("--model", type=str, default="AASIST", choices=["AASIST", "AASIST-L"], help="Model variant")
    parser.add_argument("--real_dir", type=str, required=False, help="Directory containing real (bonafide) audio files")
    parser.add_argument("--fake_dir", type=str, required=False, help="Directory containing fake (deepfake/TTS) audio files")
    parser.add_argument("--dataset_dir", type=str, required=False, help="Parent directory with 'real' and 'fake' subfolders")
    parser.add_argument("--codecs", nargs="+", default=["none", "opus-16k", "opus-32k", "aac-32k"],
                        help="List of codec conditions to test, e.g. none opus-12k opus-16k opus-32k aac-16k aac-32k")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda' or 'cpu')")

    args = parser.parse_args()

    # Determine real and fake directories
    if args.dataset_dir:
        base = Path(args.dataset_dir)
        real_candidates = [base / "real", base / "bonafide", base / "clean_real"]
        fake_candidates = [base / "fake", base / "spoof", base / "deepfake"]

        real_dir = next((p for p in real_candidates if p.exists()), None)
        fake_dir = next((p for p in fake_candidates if p.exists()), None)

        if not real_dir or not fake_dir:
            print(f"Error: dataset_dir {base} must contain 'real' and 'fake' subfolders.", file=sys.stderr)
            sys.exit(1)
    else:
        if not args.real_dir or not args.fake_dir:
            print("Usage Error: Provide either --dataset_dir OR both --real_dir and --fake_dir", file=sys.stderr)
            print("\nExample:")
            print("  uv run python benchmark.py --real_dir ./data/hindi/real --fake_dir ./data/hindi/fake")
            sys.exit(1)
        real_dir = Path(args.real_dir)
        fake_dir = Path(args.fake_dir)

    print(f"[*] Loading audio files...")
    real_files = find_audio_files(real_dir)
    fake_files = find_audio_files(fake_dir)

    print(f"    Real audio files found: {len(real_files):,}")
    print(f"    Fake audio files found: {len(fake_files):,}")

    if not real_files or not fake_files:
        print("Error: Need at least 1 real and 1 fake audio file to benchmark.", file=sys.stderr)
        sys.exit(1)

    print(f"[*] Initializing {args.model} predictor...")
    predictor = AASISTPredictor(model_type=args.model, device=args.device)

    print("\n" + "=" * 78)
    print(f"  BENCHMARK: {args.model} across Codec Conditions")
    print("=" * 78)

    results = []
    for cond in args.codecs:
        if cond.lower() == "none" or cond.lower() == "clean":
            codec_name, bitrate = "none", "clean"
            desc = "Clean (No Codec)"
        else:
            parts = cond.split("-")
            codec_name = parts[0]
            bitrate = parts[1] if len(parts) > 1 else "16k"
            desc = f"{codec_name.upper()} @ {bitrate}"

        print(f"\n[*] Testing condition: {desc}")
        res = evaluate_dataset(
            predictor=predictor,
            real_files=real_files,
            fake_files=fake_files,
            codec=codec_name,
            bitrate=bitrate,
            desc=desc,
        )
        res["condition"] = desc
        results.append(res)

    # Print summary table
    print("\n" + "=" * 86)
    print(f"{'Condition':<20} | {'EER (%)':<10} | {'Accuracy':<10} | {'Real False Alarm':<18} | {'Spoof Evasion':<15}")
    print("-" * 86)
    for r in results:
        eer_str = f"{r.get('eer', 0.0):.2f}%" if "eer" in r else "N/A"
        acc_str = f"{r['accuracy']:.2f}%"
        frr_str = f"{r['bona_fide_false_alarm_rate']:.2f}%"
        far_str = f"{r['spoof_evasion_rate']:.2f}%"
        print(f"{r['condition']:<20} | {eer_str:<10} | {acc_str:<10} | {frr_str:<18} | {far_str:<15}")
    print("=" * 86)


if __name__ == "__main__":
    main()
