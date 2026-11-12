"""Benchmarking AASIST on Indic Datasets:
- Real Voice: ai4bharat/IndicVoices (Hindi & Urdu)
- Fake / Deepfake: vdivyasharma/IndicSynth (Hindi & Urdu)

Evaluates Clean audio vs Opus (12k, 16k, 32k) and AAC (32k) messaging codecs.
"""

import argparse
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aasist import AASISTPredictor, compute_eer, compute_classification_metrics
from aasist.transcoder import transcode_to_wav_16k


DATASET_FILES = {
    "hindi": {
        "fake_repo": "vdivyasharma/IndicSynth",
        "fake_file": "Hindi/train-00000-of-00107.parquet",
        "fake_col": "audio",
        "real_repo": "ai4bharat/IndicVoices",
        "real_file": "hindi/train-00000-of-00082.parquet",
        "real_col": "audio_filepath",
    },
    "urdu": {
        "fake_repo": "vdivyasharma/IndicSynth",
        "fake_file": "Urdu/train-00000-of-00048.parquet",
        "fake_col": "audio",
        "real_repo": "ai4bharat/IndicVoices",
        "real_file": "urdu/train-00000-of-00066.parquet",
        "real_col": "audio_filepath",
    },
}


def load_dataset_audio(
    repo_id: str,
    filename: str,
    column_name: str,
    max_samples: int = 150,
    seed: int = 42,
) -> List[Tuple[np.ndarray, int, str]]:
    """Download parquet file if needed and extract audio waveforms.

    Returns:
        List of (waveform_numpy, sample_rate, sample_id)
    """
    parquet_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    table = pq.read_table(parquet_path, columns=[column_name])

    total_rows = len(table)
    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(total_rows, size=min(max_samples, total_rows), replace=False)

    samples = []
    col_data = table[column_name]
    for idx in selected_indices:
        item = col_data[int(idx)].as_py()
        raw_bytes = item.get("bytes") if isinstance(item, dict) else None
        if not raw_bytes:
            continue
        try:
            audio_array, sr = sf.read(io.BytesIO(raw_bytes))
            if audio_array.ndim > 1:
                audio_array = np.mean(audio_array, axis=1)
            samples.append((audio_array.astype(np.float32), sr, f"sample_{idx}"))
        except Exception as e:
            continue
    return samples


def evaluate_condition(
    predictor: AASISTPredictor,
    real_audios: List[Tuple[np.ndarray, int, str]],
    fake_audios: List[Tuple[np.ndarray, int, str]],
    codec: str = "clean",
    bitrate: str = "16k",
    temp_dir: Path = None,
) -> Dict[str, Any]:
    """Evaluate predictor on given audio sets under a specific codec condition."""
    bonafide_scores = []
    spoof_scores = []
    y_true = []
    y_pred = []
    all_scores = []

    def process_item(audio_np, sr, is_real_label):
        tmp_in = temp_dir / "input.wav"
        sf.write(str(tmp_in), audio_np, sr)

        if codec == "clean":
            res = predictor.predict(tmp_in)
        else:
            res = predictor.predict(tmp_in, simulate_codec=codec, bitrate=bitrate)

        score = res["bonafide_score"]
        pred_label = 1 if res["is_real"] else 0

        y_true.append(is_real_label)
        y_pred.append(pred_label)
        all_scores.append(score)

        if is_real_label == 1:
            bonafide_scores.append(score)
        else:
            spoof_scores.append(score)

    # 1. Process Real Samples (Label: 1)
    for audio_np, sr, _ in real_audios:
        process_item(audio_np, sr, 1)

    # 2. Process Fake Samples (Label: 0)
    for audio_np, sr, _ in fake_audios:
        process_item(audio_np, sr, 0)

    y_true_arr = np.array(y_true, dtype=np.int32)
    y_pred_arr = np.array(y_pred, dtype=np.int32)
    all_scores_arr = np.array(all_scores, dtype=np.float64)

    metrics = compute_classification_metrics(y_true_arr, y_pred_arr, scores=all_scores_arr)
    metrics["mean_bonafide_score"] = float(np.mean(bonafide_scores)) if bonafide_scores else 0.0
    metrics["mean_spoof_score"] = float(np.mean(spoof_scores)) if spoof_scores else 0.0
    return metrics


def benchmark_language(
    lang: str,
    model_name: str,
    num_samples: int = 150,
    codecs_list: List[str] = None,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Run full benchmark for a single language across codec conditions."""
    if codecs_list is None:
        codecs_list = ["clean", "opus-12k", "opus-16k", "opus-32k", "aac-32k"]

    cfg = DATASET_FILES[lang.lower()]
    print(f"\n[{lang.upper()}] Loading {num_samples} Real audios from {cfg['real_repo']}...")
    real_audios = load_dataset_audio(
        repo_id=cfg["real_repo"],
        filename=cfg["real_file"],
        column_name=cfg["real_col"],
        max_samples=num_samples,
    )
    print(f"[{lang.upper()}] Successfully loaded {len(real_audios)} real audio samples.")

    print(f"[{lang.upper()}] Loading {num_samples} Fake/Synthetic audios from {cfg['fake_repo']}...")
    fake_audios = load_dataset_audio(
        repo_id=cfg["fake_repo"],
        filename=cfg["fake_file"],
        column_name=cfg["fake_col"],
        max_samples=num_samples,
    )
    print(f"[{lang.upper()}] Successfully loaded {len(fake_audios)} fake audio samples.")

    predictor = AASISTPredictor(model_type=model_name, device=device)

    results = []
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        for cond in codecs_list:
            if cond == "clean":
                c_name, b_rate = "clean", "none"
                cond_label = "Clean (PCM)"
            else:
                parts = cond.split("-")
                c_name = parts[0]
                b_rate = parts[1] if len(parts) > 1 else "16k"
                cond_label = f"{c_name.upper()} @ {b_rate}"

            print(f"[{lang.upper()} - {model_name}] Benchmarking condition: {cond_label}...")
            metrics = evaluate_condition(
                predictor=predictor,
                real_audios=real_audios,
                fake_audios=fake_audios,
                codec=c_name,
                bitrate=b_rate,
                temp_dir=tmp_dir,
            )
            metrics["language"] = lang
            metrics["model"] = model_name
            metrics["condition"] = cond_label
            metrics["num_real"] = len(real_audios)
            metrics["num_fake"] = len(fake_audios)
            results.append(metrics)

    return results


def print_results_table(all_results: List[Dict[str, Any]]):
    """Format and print Markdown and console tables."""
    print("\n" + "=" * 105)
    print(f"  REGIONAL AUDIO DEEPFAKE DETECTION BENCHMARK RESULTS")
    print("=" * 105)
    header = f"{'Language':<8} | {'Model':<9} | {'Condition':<16} | {'EER (%)':<9} | {'Accuracy':<9} | {'Real False Alarm':<18} | {'Spoof Evasion':<15}"
    print(header)
    print("-" * 105)
    for r in all_results:
        eer_str = f"{r.get('eer', 0.0):.2f}%" if "eer" in r else "N/A"
        acc_str = f"{r['accuracy']:.2f}%"
        frr_str = f"{r['bona_fide_false_alarm_rate']:.2f}%"
        far_str = f"{r['spoof_evasion_rate']:.2f}%"
        print(f"{r['language'].capitalize():<8} | {r['model']:<9} | {r['condition']:<16} | {eer_str:<9} | {acc_str:<9} | {frr_str:<18} | {far_str:<15}")
    print("=" * 105)


def main():
    parser = argparse.ArgumentParser(description="Benchmark AASIST on IndicVoices and IndicSynth.")
    parser.add_argument("--language", type=str, default="both", choices=["hindi", "urdu", "both"],
                        help="Language to benchmark (hindi, urdu, or both)")
    parser.add_argument("--model", type=str, default="AASIST", choices=["AASIST", "AASIST-L", "both"],
                        help="Model to benchmark (AASIST, AASIST-L, or both)")
    parser.add_argument("--samples", type=int, default=100,
                        help="Number of samples per class per language (default: 100)")
    parser.add_argument("--codecs", nargs="+", default=["clean", "opus-12k", "opus-16k", "opus-32k", "aac-32k"],
                        help="List of conditions to test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    parser.add_argument("--save_json", type=str, default=None,
                        help="Optional JSON output file path")

    args = parser.parse_args()

    languages = ["hindi", "urdu"] if args.language == "both" else [args.language]
    models = ["AASIST", "AASIST-L"] if args.model == "both" else [args.model]

    print("=" * 60)
    print("  Indic Deepfake Detection Benchmark")
    print(f"  Real Dataset : ai4bharat/IndicVoices")
    print(f"  Fake Dataset : vdivyasharma/IndicSynth")
    print(f"  Languages    : {', '.join(languages)}")
    print(f"  Models       : {', '.join(models)}")
    print(f"  Samples/class: {args.samples}")
    print(f"  Device       : {args.device}")
    print("=" * 60)

    all_results = []
    for lang in languages:
        for model in models:
            res = benchmark_language(
                lang=lang,
                model_name=model,
                num_samples=args.samples,
                codecs_list=args.codecs,
                device=args.device,
            )
            all_results.extend(res)

    print_results_table(all_results)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n[✓] Results successfully exported to {out_path}")


if __name__ == "__main__":
    main()
