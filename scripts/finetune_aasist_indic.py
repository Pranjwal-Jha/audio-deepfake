#!/usr/bin/env python
"""Fast fine-tuning proof-of-concept: AASIST-L on the CSALT Urdu dataset.

Reproduces and extends Munir et al. (Findings of ACL 2024):

  Variant A — Zero-shot            : AASIST-L pretrained on ASVspoof 2019 LA.
  Variant B — Clean Indic fine-tune: same checkpoint fine-tuned on *clean*
                                     CSALT Urdu (speakers 01-10) — the Munir
                                     et al. setup. Great on clean audio, but
                                     what happens after WhatsApp compression?
  Variant C — Codec-augmented      : identical data & schedule, but ~50% of
                                     training samples are randomly transcoded
                                     through Opus 12k / Opus 16k / AAC 32k
                                     (AI4T-style codec augmentation).

Split (speaker-disjoint):
  Train: Speakers 01-10 -> 60 Bonafide + 30 Spoofed_TTS + 30 Spoofed_Tacotron
  Test : Speakers 11-15 -> 30 Bonafide + 15 Spoofed_TTS + 15 Spoofed_Tacotron
  (Speakers 16-17 held out entirely.)

Evaluation: held-out test speakers across 5 conditions
  clean, opus-12k, opus-16k, aac-32k, multihop-2x

Outputs:
  models/weights/AASIST-L-indic-clean.pth   (Variant B)
  models/weights/AASIST-L-indic-codec.pth   (Variant C)
  results_finetune.csv / results_finetune.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from aasist.config import AASIST_L_CONFIG
from aasist.metrics import compute_det_curve
from aasist.model import AASIST
from aasist.predictor import pad_or_trim
from aasist.transcoder import transcode_condition

from run_sota_experiments import (  # shared infrastructure
    CACHE_ROOT,
    CLIP_LEN,
    CSALT_REPO,
    TARGET_SR,
    Sample,
    evaluate_scores,
    spread_indices,
    write_clean_cache,
)

# ----------------------------------------------------------------------------
# Experiment configuration
# ----------------------------------------------------------------------------
TRAIN_SPEAKERS = [f"Speaker_{i:02d}" for i in range(1, 11)]  # 01-10
TEST_SPEAKERS = [f"Speaker_{i:02d}" for i in range(11, 16)]  # 11-15

N_TRAIN_REAL = 60
N_TRAIN_FAKE_PER_TYPE = 30  # 30 Spoofed_TTS + 30 Spoofed_Tacotron
N_TEST_REAL = 30
N_TEST_FAKE_PER_TYPE = 15

EPOCHS = 8
LR = 1e-4
BATCH_SIZE = 16
CODEC_AUG_PROB = 0.5
CODEC_AUG_CONDITIONS = ["opus-12k", "opus-16k", "aac-32k"]
EVAL_CONDITIONS = ["clean", "opus-12k", "opus-16k", "aac-32k", "multihop-2x"]

WEIGHTS_IN = PROJECT_ROOT / "models" / "weights" / "AASIST-L.pth"
WEIGHTS_CLEAN_OUT = PROJECT_ROOT / "models" / "weights" / "AASIST-L-indic-clean.pth"
WEIGHTS_CODEC_OUT = PROJECT_ROOT / "models" / "weights" / "AASIST-L-indic-codec.pth"

VARIANT_NAMES = {
    "A": "ZeroShot-AASIST-L",
    "B": "CleanFinetuned-AASIST-L",
    "C": "CodecAugmented-AASIST-L",
}


# ----------------------------------------------------------------------------
# Data loading (speaker-disjoint split)
# ----------------------------------------------------------------------------
def _list_csalt_files() -> Dict[str, List[str]]:
    api = HfApi()
    files = sorted(api.list_repo_files(CSALT_REPO, repo_type="dataset"))
    out = {
        "Bonafide": [f for f in files if f.startswith("Bonafide/")],
        "Spoofed_TTS": [f for f in files if f.startswith("Spoofed_TTS/")],
        "Spoofed_Tacotron": [f for f in files if f.startswith("Spoofed_Tacotron/")],
    }
    return out


def _filter_speakers(files: List[str], speakers: Sequence[str]) -> List[str]:
    keep = set(speakers)
    return [f for f in files if any(seg in keep for seg in f.split("/"))]


def _fetch_sample(repo_file: str, subset: str, prefix: str) -> Sample:
    local = hf_hub_download(repo_id=CSALT_REPO, filename=repo_file, repo_type="dataset")
    seg = repo_file.split("/")
    speaker = next((s for s in seg if s.startswith("Speaker_")), "")
    sid = f"{prefix}_{subset}_{speaker}_{Path(repo_file).stem}"
    out = CACHE_ROOT / "clean" / "urdu" / f"{sid}.wav"
    if not out.exists():
        audio, sr = sf.read(str(local))
        write_clean_cache(audio, sr, out)
    return Sample(
        sample_id=sid,
        track="urdu",
        label=1 if subset == "Bonafide" else 0,
        subset=subset,
        speaker=speaker,
        clean_wav=out,
    )


def load_finetune_split(max_workers: int = 12) -> Tuple[List[Sample], List[Sample]]:
    """Download + cache the speaker-disjoint train/test split."""
    files = _list_csalt_files()

    def pick(subset: str, speakers: Sequence[str], n: int) -> List[str]:
        pool = _filter_speakers(files[subset], speakers)
        idxs = spread_indices(len(pool), n)
        return [pool[i] for i in idxs]

    train_jobs = (
        [("Bonafide", f, "FTTrain") for f in pick("Bonafide", TRAIN_SPEAKERS, N_TRAIN_REAL)]
        + [("Spoofed_TTS", f, "FTTrain") for f in pick("Spoofed_TTS", TRAIN_SPEAKERS, N_TRAIN_FAKE_PER_TYPE)]
        + [("Spoofed_Tacotron", f, "FTTrain") for f in pick("Spoofed_Tacotron", TRAIN_SPEAKERS, N_TRAIN_FAKE_PER_TYPE)]
    )
    test_jobs = (
        [("Bonafide", f, "FTTest") for f in pick("Bonafide", TEST_SPEAKERS, N_TEST_REAL)]
        + [("Spoofed_TTS", f, "FTTest") for f in pick("Spoofed_TTS", TEST_SPEAKERS, N_TEST_FAKE_PER_TYPE)]
        + [("Spoofed_Tacotron", f, "FTTest") for f in pick("Spoofed_Tacotron", TEST_SPEAKERS, N_TEST_FAKE_PER_TYPE)]
    )

    def fetch_all(jobs: List[Tuple[str, str, str]]) -> List[Sample]:
        out: List[Sample] = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(_fetch_sample, f, subset, prefix): (subset, f)
                for subset, f, prefix in jobs
            }
            for fu in tqdm(as_completed(futs), total=len(futs), desc="CSALT split download"):
                out.append(fu.result())
        out.sort(key=lambda s: s.sample_id)
        return out

    train_samples = fetch_all(train_jobs)
    test_samples = fetch_all(test_jobs)

    def _report(name: str, samples: List[Sample]) -> None:
        n_r = sum(1 for s in samples if s.label == 1)
        spk = sorted({s.speaker for s in samples})
        print(f"[{name}] {len(samples)} samples ({n_r} real / {len(samples)-n_r} fake), "
              f"speakers {spk[0]}..{spk[-1]}")

    _report("train", train_samples)
    _report("test ", test_samples)
    return train_samples, test_samples


def pretranscode(samples: List[Sample], conditions: Sequence[str], force: bool = False) -> None:
    """Ensure every (sample, condition) WAV exists in the shared cache."""
    jobs: List[Tuple[str, Path, Path]] = []
    for cond in conditions:
        if cond == "clean":
            continue
        for s in samples:
            dst = s.cond_wav(cond)
            if force or not dst.exists():
                jobs.append((cond, s.clean_wav, dst))

    def do(job: Tuple[str, Path, Path]) -> Path:
        cond, src, dst = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        return transcode_condition(src, cond, output_path=dst)

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(do, j) for j in jobs]
        for _ in tqdm(as_completed(futs), total=len(futs), desc="pre-transcode"):
            pass


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def load_tensor(path: Path) -> torch.Tensor:
    x, sr = sf.read(str(path))
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != TARGET_SR:
        import librosa

        x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    return torch.from_numpy(pad_or_trim(x, CLIP_LEN)).float()


def train_variant(
    model: AASIST,
    train_samples: List[Sample],
    use_codec_aug: bool,
    epochs: int,
    lr: float,
    batch_size: int,
    device: str,
    seed: int,
) -> Dict[str, Any]:
    """Fine-tune `model` on the train split (optionally codec-augmented)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    # Pre-load every waveform once (clean + the 3 augmentation codecs).
    clean_tensors = [load_tensor(s.clean_wav) for s in train_samples]
    codec_tensors: Dict[str, List[torch.Tensor]] = {
        cond: [load_tensor(s.cond_wav(cond)) for s in train_samples]
        for cond in CODEC_AUG_CONDITIONS
    }
    labels = torch.tensor([s.label for s in train_samples], dtype=torch.long)

    n = len(train_samples)
    mix_counts: Dict[str, int] = {"clean": 0, **{c: 0 for c in CODEC_AUG_CONDITIONS}}
    epoch_losses: List[float] = []

    for epoch in range(epochs):
        order = rng.permutation(n)
        running = 0.0
        n_batches = 0
        for i in range(0, n, batch_size):
            idx = order[i : i + batch_size]
            batch_x = []
            for j in idx:
                if use_codec_aug and rng.random() < CODEC_AUG_PROB:
                    cond = CODEC_AUG_CONDITIONS[rng.integers(0, len(CODEC_AUG_CONDITIONS))]
                    batch_x.append(codec_tensors[cond][int(j)])
                    mix_counts[cond] += 1
                else:
                    batch_x.append(clean_tensors[int(j)])
                    mix_counts["clean"] += 1
            x = torch.stack(batch_x).to(device)
            y = labels[idx].to(device)
            _, logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
            n_batches += 1
        epoch_losses.append(running / n_batches)

    model.eval()
    return {"epoch_losses": epoch_losses, "aug_mix": mix_counts}


@torch.no_grad()
def score_model(model: AASIST, wav_paths: Sequence[Path], device: str) -> np.ndarray:
    model.eval()
    scores: List[float] = []
    for i in range(0, len(wav_paths), 32):
        batch = wav_paths[i : i + 32]
        x = torch.stack([load_tensor(p) for p in batch]).to(device)
        _, logits = model(x)
        diff = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()  # bonafide - spoof
        scores.extend(diff.tolist())
    return np.asarray(scores, dtype=np.float64)


def evaluate_variant(
    variant: str,
    model: AASIST,
    test_samples: List[Sample],
    conditions: Sequence[str],
    device: str,
    sample_records: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Score the held-out test set under every condition.

    Returns the metric rows plus the raw per-condition score arrays, so the
    caller can apply *frozen* clean-calibrated thresholds afterwards.
    """
    rows: List[Dict[str, Any]] = []
    scores_by_cond: Dict[str, np.ndarray] = {}
    labels = np.array([s.label for s in test_samples])
    for cond in conditions:
        wavs = [s.cond_wav(cond) for s in test_samples]
        scores = score_model(model, wavs, device)
        scores_by_cond[cond] = scores
        m = evaluate_scores(scores[labels == 1], scores[labels == 0])
        rows.append(
            {
                "variant": variant,
                "model_name": VARIANT_NAMES[variant],
                "condition": cond,
                **m,
            }
        )
        print(
            f"  [{VARIANT_NAMES[variant]:<28} | {cond:<12}] EER={m['raw_eer_pct']:5.1f}% "
            f"(cal {m['calibrated_eer_pct']:5.1f}%)  FRR@FAR5={m['frr_at_far_5pct']:5.1f}%  "
            f"thr0 FRR/FAR={m['fixed_thr_frr_pct']:.0f}/{m['fixed_thr_far_pct']:.0f}%  "
            f"acc={m['accuracy_pct']:.1f}%"
        )
        if sample_records is not None:
            for s, sc in zip(test_samples, scores):
                sample_records.append(
                    {
                        "variant": variant,
                        "condition": cond,
                        "sample_id": s.sample_id,
                        "label": s.label,
                        "score": float(sc),
                    }
                )
    return rows, scores_by_cond


def apply_frozen_threshold(
    variant: str,
    rows: List[Dict[str, Any]],
    test_samples: List[Sample],
    scores_by_cond: Dict[str, np.ndarray],
    conditions: Sequence[str],
    clean_condition: str = "clean",
    target_clean_frr: float = 0.05,
) -> None:
    """Deployment-threshold analysis.

    The detector ships with the threshold that yields 5% FRR on *clean*
    audio. We then freeze that threshold and re-measure FRR/FAR on every
    codec condition. This isolates score drift on real speech from the
    arbitrary post-fine-tuning placement of the logit boundary.
    """
    labels = np.array([s.label for s in test_samples])
    real_clean = scores_by_cond[clean_condition][labels == 1]
    thr = float(np.quantile(real_clean, target_clean_frr))

    by_cond = {r["condition"]: r for r in rows if r["variant"] == variant}
    for cond in conditions:
        sc = scores_by_cond[cond]
        real, fake = sc[labels == 1], sc[labels == 0]
        frr = float(np.mean(real <= thr)) * 100.0
        far = float(np.mean(fake > thr)) * 100.0
        row = by_cond[cond]
        row["frozen_thr"] = thr
        row["frozen_thr_frr_pct"] = frr
        row["frozen_thr_far_pct"] = far
        print(
            f"    frozen-thr({target_clean_frr:.0%} clean FRR) {cond:<12}: "
            f"FRR={frr:5.1f}%  FAR={far:5.1f}%"
        )


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
FINETUNE_CSV_FIELDS = [
    "variant", "model_name", "condition", "num_real", "num_fake",
    "raw_eer_pct", "calibrated_eer_pct", "frr_at_eer_pct", "frr_at_far_5pct",
    "fixed_thr_frr_pct", "fixed_thr_far_pct", "accuracy_pct",
    "frozen_thr", "frozen_thr_frr_pct", "frozen_thr_far_pct",
    "mean_bonafide_score", "mean_spoof_score", "eer_threshold",
]


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FINETUNE_CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FINETUNE_CSV_FIELDS})


def print_summary(rows: List[Dict[str, Any]], conditions: Sequence[str]) -> None:
    print("\n" + "=" * 100)
    print("  AASIST-L (85K params) — zero-shot vs clean fine-tune vs codec-augmented fine-tune")
    print("  held-out CSALT Urdu speakers 11-15; EER % / FRR@FAR5% in parentheses")
    print("=" * 100)
    hdr = f"{'Variant':<28}" + "".join(f"{c:>22}" for c in conditions)
    print(hdr)
    print("-" * len(hdr))
    for variant in ["A", "B", "C"]:
        name = VARIANT_NAMES[variant]
        cells = []
        for cond in conditions:
            row = next(
                (r for r in rows if r["variant"] == variant and r["condition"] == cond), None
            )
            if row is None:
                cells.append(f"{'—':>22}")
            else:
                cells.append(
                    f"{row['raw_eer_pct']:>10.1f}% ({row['frr_at_far_5pct']:.0f}%)"
                )
        print(f"{name:<28}" + "".join(cells))
    print("=" * 100)
    print("  (EER — lower is better; (x) = FRR @ FAR=5% i.e. real voices flagged as fake)")

    print("\n" + "=" * 100)
    print("  DEPLOYMENT VIEW — threshold frozen at 5% clean-test FRR, then applied to codecs")
    print("  FRR % (real voices flagged as fake) / FAR % (fakes accepted) at the frozen threshold")
    print("=" * 100)
    hdr = f"{'Variant':<28}" + "".join(f"{c:>22}" for c in conditions)
    print(hdr)
    print("-" * len(hdr))
    for variant in ["A", "B", "C"]:
        name = VARIANT_NAMES[variant]
        cells = []
        for cond in conditions:
            row = next(
                (r for r in rows if r["variant"] == variant and r["condition"] == cond), None
            )
            if row is None or row.get("frozen_thr_frr_pct") is None:
                cells.append(f"{'—':>22}")
            else:
                cells.append(
                    f"{row['frozen_thr_frr_pct']:>10.1f}/{row['frozen_thr_far_pct']:<10.1f}"
                )
        print(f"{name:<28}" + "".join(cells))
    print("=" * 100)
    print("  (left = FRR: real human speech rejected; right = FAR: spoof accepted)")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="AASIST-L Indic fine-tuning PoC")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--device", type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--csv", type=str, default="results_finetune.csv")
    ap.add_argument("--json", type=str, default="results_finetune.json")
    args = ap.parse_args()

    print("=" * 70)
    print("  AASIST-L INDIC FINE-TUNING PoC — clean vs codec-augmented")
    print(f"  train: speakers 01-10 ({N_TRAIN_REAL} real / {2*N_TRAIN_FAKE_PER_TYPE} fake)")
    print(f"  test : speakers 11-15 ({N_TEST_REAL} real / {2*N_TEST_FAKE_PER_TYPE} fake)")
    print(f"  epochs={args.epochs}  lr={args.lr}  batch={args.batch_size}  device={args.device}")
    print("=" * 70)

    train_samples, test_samples = load_finetune_split()

    # Pre-transcode: train files need the 3 augmentation conditions,
    # test files need all 4 non-clean evaluation conditions.
    pretranscode(train_samples, CODEC_AUG_CONDITIONS)
    pretranscode(test_samples, EVAL_CONDITIONS)

    all_rows: List[Dict[str, Any]] = []
    training_log: Dict[str, Any] = {}
    sample_records: List[Dict[str, Any]] = []

    # ---- Variant A: zero-shot ---------------------------------------------
    print(f"\n[A] {VARIANT_NAMES['A']} — evaluating as-is...")
    model_a = AASIST(AASIST_L_CONFIG)
    state = torch.load(WEIGHTS_IN, map_location="cpu", weights_only=True)
    model_a.load_state_dict(state)
    model_a.to(args.device)
    rows_a, scores_a = evaluate_variant(
        "A", model_a, test_samples, EVAL_CONDITIONS, args.device, sample_records
    )
    apply_frozen_threshold("A", rows_a, test_samples, scores_a, EVAL_CONDITIONS)
    all_rows.extend(rows_a)
    del model_a
    torch.cuda.empty_cache()

    # ---- Variant B: clean fine-tune ----------------------------------------
    print(f"\n[B] {VARIANT_NAMES['B']} — fine-tuning on clean CSALT Urdu (Munir et al. setup)...")
    model_b = AASIST(AASIST_L_CONFIG)
    model_b.load_state_dict(torch.load(WEIGHTS_IN, map_location="cpu", weights_only=True))
    t0 = time.time()
    log_b = train_variant(
        model_b, train_samples, use_codec_aug=False, epochs=args.epochs,
        lr=args.lr, batch_size=args.batch_size, device=args.device, seed=args.seed,
    )
    log_b["train_seconds"] = time.time() - t0
    training_log["B"] = log_b
    print(f"    losses per epoch: {[f'{l:.3f}' for l in log_b['epoch_losses']]}")
    torch.save(model_b.state_dict(), WEIGHTS_CLEAN_OUT)
    print(f"    saved -> {WEIGHTS_CLEAN_OUT}")
    rows_b, scores_b = evaluate_variant(
        "B", model_b, test_samples, EVAL_CONDITIONS, args.device, sample_records
    )
    apply_frozen_threshold("B", rows_b, test_samples, scores_b, EVAL_CONDITIONS)
    all_rows.extend(rows_b)
    del model_b
    torch.cuda.empty_cache()

    # ---- Variant C: codec-augmented fine-tune ------------------------------
    print(f"\n[C] {VARIANT_NAMES['C']} — fine-tuning with 50% Opus/AAC augmentation...")
    model_c = AASIST(AASIST_L_CONFIG)
    model_c.load_state_dict(torch.load(WEIGHTS_IN, map_location="cpu", weights_only=True))
    t0 = time.time()
    log_c = train_variant(
        model_c, train_samples, use_codec_aug=True, epochs=args.epochs,
        lr=args.lr, batch_size=args.batch_size, device=args.device, seed=args.seed,
    )
    log_c["train_seconds"] = time.time() - t0
    training_log["C"] = log_c
    print(f"    losses per epoch: {[f'{l:.3f}' for l in log_c['epoch_losses']]}")
    print(f"    augmentation mix: {log_c['aug_mix']}")
    torch.save(model_c.state_dict(), WEIGHTS_CODEC_OUT)
    print(f"    saved -> {WEIGHTS_CODEC_OUT}")
    rows_c, scores_c = evaluate_variant(
        "C", model_c, test_samples, EVAL_CONDITIONS, args.device, sample_records
    )
    apply_frozen_threshold("C", rows_c, test_samples, scores_c, EVAL_CONDITIONS)
    all_rows.extend(rows_c)
    del model_c
    torch.cuda.empty_cache()

    # ---- outputs -----------------------------------------------------------
    csv_path = PROJECT_ROOT / args.csv
    json_path = PROJECT_ROOT / args.json
    write_csv(all_rows, csv_path)

    payload = {
        "experiment": "AASIST-L Indic fine-tuning: clean vs codec-augmented (CSALT Urdu)",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "base_weights": str(WEIGHTS_IN),
            "train_speakers": TRAIN_SPEAKERS,
            "test_speakers": TEST_SPEAKERS,
            "n_train": len(train_samples),
            "n_test": len(test_samples),
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "codec_aug_prob": CODEC_AUG_PROB,
            "codec_aug_conditions": CODEC_AUG_CONDITIONS,
            "eval_conditions": EVAL_CONDITIONS,
            "seed": args.seed,
        },
        "weights_saved": {
            "B_clean_finetuned": str(WEIGHTS_CLEAN_OUT),
            "C_codec_augmented": str(WEIGHTS_CODEC_OUT),
        },
        "training_log": training_log,
        "results": all_rows,
    }
    if sample_records:
        payload["sample_records"] = sample_records
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[✓] CSV  written to {csv_path}")
    print(f"[✓] JSON written to {json_path}")
    print_summary(all_rows, EVAL_CONDITIONS)


if __name__ == "__main__":
    main()
