#!/usr/bin/env python3
"""
Generator Vulnerability Matrix, Multi-Model Score Calibration / Hybrid Ensembling,
and Speaker-Level Acoustic & Error Variance Analysis for Indic Audio Deepfake Detection.

Operates strictly on CPU using:
  - results_sota_indic.json (8,400 sample score records across 6 models x 7 conditions x 2 tracks)
  - results_finetune.json   (900 sample score records across 3 AASIST-L variants x 5 conditions)
  - data_cache/clean/{urdu,hindi} (waveform metadata & acoustic profiling: F0 pitch, RMS energy,
    spectral centroid, high-band energy ratio, spectral flatness, ZCR)

Outputs:
  - results_generator_and_ensemble.json
  - results_generator_and_ensemble.csv
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aasist.metrics import compute_det_curve

SOTA_JSON = PROJECT_ROOT / "results_sota_indic.json"
FINETUNE_JSON = PROJECT_ROOT / "results_finetune.json"
CACHE_CLEAN_URDU = PROJECT_ROOT / "data_cache" / "clean" / "urdu"
CACHE_CLEAN_HINDI = PROJECT_ROOT / "data_cache" / "clean" / "hindi"
CACHE_COND_URDU = PROJECT_ROOT / "data_cache" / "cond" / "urdu"

OUT_JSON = PROJECT_ROOT / "results_generator_and_ensemble.json"
OUT_CSV = PROJECT_ROOT / "results_generator_and_ensemble.csv"

ALL_CONDITIONS = [
    "clean",
    "opus-12k",
    "opus-16k",
    "opus-32k",
    "aac-32k",
    "multihop-2x",
    "telephony-opus16k",
]

ALL_MODELS = [
    "AASIST",
    "AASIST-L",
    "VoiceGuard-AASIST",
    "Wav2Vec2-XLSR-Deepfake",
    "Wav2Vec2-Base-V2",
    "Urdu-W2V-BERT-Finetuned",
]

GENERATOR_META = {
    "Spoofed_TTS": {
        "track": "urdu",
        "display_name": "VITS (Spoofed_TTS)",
        "paradigm": "End-to-End Flow/VAE TTS",
        "language": "Urdu (CSALT matched-domain)",
    },
    "Spoofed_Tacotron": {
        "track": "urdu",
        "display_name": "Tacotron2 (Spoofed_Tacotron)",
        "paradigm": "Autoregressive Mel + Vocoder TTS",
        "language": "Urdu (CSALT matched-domain)",
    },
    "freevc24": {
        "track": "hindi",
        "display_name": "FreeVC-24",
        "paradigm": "WavLM-based Voice Conversion (24 kHz -> 16 kHz)",
        "language": "Hindi (IndicSynth vs IndicVoices)",
    },
    "xtts_v2": {
        "track": "hindi",
        "display_name": "XTTS-v2",
        "paradigm": "Autoregressive Neural-Codec LLM TTS",
        "language": "Hindi (IndicSynth vs IndicVoices)",
    },
}


# ----------------------------------------------------------------------------
# Helper Utilities: Generator / Speaker Parsing & Metric Computation
# ----------------------------------------------------------------------------
def infer_generator(rec: Dict[str, Any]) -> str:
    """Return canonical generator ID for a fake sample record (or 'Bonafide' for real)."""
    if int(rec["label"]) == 1:
        return "Bonafide"
    gen = rec.get("generator", "")
    if gen:
        return gen
    sid = rec["sample_id"]
    if "Spoofed_TTS" in sid:
        return "Spoofed_TTS"
    if "Spoofed_Tacotron" in sid:
        return "Spoofed_Tacotron"
    if "freevc24" in sid:
        return "freevc24"
    if "xtts_v2" in sid:
        return "xtts_v2"
    return "unknown"


def infer_speaker(sample_id: str) -> str:
    """Extract Speaker_XX from CSALT Urdu sample_id."""
    m = re.search(r"(Speaker_\d+)", sample_id)
    return m.group(1) if m else "Unknown"


def compute_pair_metrics(
    real_scores: np.ndarray,
    fake_scores: np.ndarray,
    track_eer_threshold: Optional[float] = None,
    track_frr5_threshold: Optional[float] = None,
    clean_real_scores_for_frr5: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute EER, FAR at EER threshold, FAR at FRR=5%, FAR at thr=0, and score stats.

    Note on conventions:
      - In deepfake detection with bonafide_score (higher = more real):
        * A sample is accepted as REAL if score > threshold, and rejected as FAKE if score <= threshold.
        * FRR(thr) = P(real_score <= thr)
        * FAR(thr) = P(fake_score > thr)   [Spoof Evasion Rate]
    """
    real_scores = np.asarray(real_scores, dtype=np.float64)
    fake_scores = np.asarray(fake_scores, dtype=np.float64)
    n_r, n_f = real_scores.size, fake_scores.size

    if np.unique(np.concatenate([real_scores, fake_scores])).size < 2:
        raw_eer = 50.0
        cal_eer = 50.0
        gen_eer_thr = 0.0
        far_at_gen_eer = 50.0
        frr_at_far5 = 100.0
    else:
        frr, far, thresholds = compute_det_curve(real_scores, fake_scores)
        idx = int(np.argmin(np.abs(frr - far)))
        raw_eer = float(np.mean((frr[idx], far[idx]))) * 100.0
        cal_eer = min(raw_eer, 100.0 - raw_eer)
        gen_eer_thr = float(thresholds[idx])
        far_at_gen_eer = float(far[idx]) * 100.0
        far_r, frr_r = far[::-1], frr[::-1]
        frr_at_far5 = float(np.interp(0.05, far_r, frr_r)) * 100.0

    # Also compute calibrated DET metrics if polarity is inverted (calibrated view)
    if np.unique(np.concatenate([-real_scores, -fake_scores])).size >= 2:
        frr_inv, far_inv, _ = compute_det_curve(-real_scores, -fake_scores)
        far_inv_r, frr_inv_r = far_inv[::-1], frr_inv[::-1]
        cal_frr_at_far5 = min(
            frr_at_far5, float(np.interp(0.05, far_inv_r, frr_inv_r)) * 100.0
        )
    else:
        cal_frr_at_far5 = frr_at_far5

    # 1. Spoof Evasion Rate (FAR) at generator-specific EER threshold & track-wide EER threshold
    far_at_track_eer = (
        float(np.mean(fake_scores > track_eer_threshold)) * 100.0
        if track_eer_threshold is not None
        else far_at_gen_eer
    )

    # 2. Spoof Evasion Rate (FAR) at FRR = 5% (threshold where 5% of real voices in this condition are rejected)
    thr_frr5_cond = (
        float(track_frr5_threshold)
        if track_frr5_threshold is not None
        else float(np.quantile(real_scores, 0.05))
    )
    far_at_frr5_cond = float(np.mean(fake_scores > thr_frr5_cond)) * 100.0

    # Calibrated FAR at FRR=5% (if score polarity is flipped, use -scores)
    if real_scores.mean() < fake_scores.mean():
        thr_frr5_cal = float(np.quantile(-real_scores, 0.05))
        cal_far_at_frr5 = float(np.mean((-fake_scores) > thr_frr5_cal)) * 100.0
    else:
        cal_far_at_frr5 = far_at_frr5_cond

    # 3. Spoof Evasion Rate (FAR) at clean-frozen FRR = 5% threshold
    if clean_real_scores_for_frr5 is not None:
        thr_frr5_clean = float(np.quantile(clean_real_scores_for_frr5, 0.05))
        far_at_clean_frr5 = float(np.mean(fake_scores > thr_frr5_clean)) * 100.0
        frr_at_clean_frr5 = float(np.mean(real_scores <= thr_frr5_clean)) * 100.0
    else:
        thr_frr5_clean = thr_frr5_cond
        far_at_clean_frr5 = far_at_frr5_cond
        frr_at_clean_frr5 = float(np.mean(real_scores <= thr_frr5_cond)) * 100.0

    # 4. Default threshold (score = 0.0) FRR and FAR
    far_at_thr0 = float(np.mean(fake_scores > 0.0)) * 100.0
    frr_at_thr0 = float(np.mean(real_scores <= 0.0)) * 100.0

    return {
        "num_real": int(n_r),
        "num_fake": int(n_f),
        "raw_eer_pct": round(raw_eer, 3),
        "calibrated_eer_pct": round(cal_eer, 3),
        "gen_eer_threshold": round(gen_eer_thr, 6),
        "far_at_gen_eer_pct": round(far_at_gen_eer, 3),
        "far_at_track_eer_pct": round(far_at_track_eer, 3),
        "far_at_frr_5pct": round(far_at_frr5_cond, 3),
        "calibrated_far_at_frr_5pct": round(cal_far_at_frr5, 3),
        "far_at_clean_frozen_frr_5pct": round(far_at_clean_frr5, 3),
        "frr_at_clean_frozen_frr_5pct": round(frr_at_clean_frr5, 3),
        "far_at_thr0_pct": round(far_at_thr0, 3),
        "frr_at_thr0_pct": round(frr_at_thr0, 3),
        "frr_at_far_5pct": round(frr_at_far5, 3),
        "calibrated_frr_at_far_5pct": round(cal_frr_at_far5, 3),
        "mean_bonafide_score": round(float(real_scores.mean()), 6),
        "std_bonafide_score": round(float(real_scores.std()), 6),
        "mean_spoof_score": round(float(fake_scores.mean()), 6),
        "std_spoof_score": round(float(fake_scores.std()), 6),
        "score_margin_real_minus_fake": round(
            float(real_scores.mean() - fake_scores.mean()), 6
        ),
        "score_polarity_ok": bool(real_scores.mean() > fake_scores.mean()),
    }


# ----------------------------------------------------------------------------
# PART 1: Per-Generator x Per-Codec Vulnerability Matrix (6 Models x 7 Conds x 4 Gens)
# ----------------------------------------------------------------------------
def analyze_generator_vulnerability(
    sota_data: Dict[str, Any], finetune_data: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records = sota_data["sample_records"]

    # Index records by (track, model, condition)
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(r["track"], r["model"], r["condition"])].append(r)

    # Also index track-level EER threshold from results_sota_indic.json
    track_eer_thr_map: Dict[Tuple[str, str, str], float] = {}
    for row in sota_data["results"]:
        track_eer_thr_map[(row["track"], row["model"], row["condition"])] = float(
            row["eer_threshold"]
        )

    matrix_rows: List[Dict[str, Any]] = []

    for gen_id, gmeta in GENERATOR_META.items():
        track = gmeta["track"]
        for model in ALL_MODELS:
            # First get clean baselines for score drift calculation
            clean_recs = grouped[(track, model, "clean")]
            clean_real = np.array(
                [r["score"] for r in clean_recs if int(r["label"]) == 1],
                dtype=np.float64,
            )
            clean_fake_gen = np.array(
                [
                    r["score"]
                    for r in clean_recs
                    if int(r["label"]) == 0 and infer_generator(r) == gen_id
                ],
                dtype=np.float64,
            )
            clean_mean_spoof = float(clean_fake_gen.mean())
            clean_mean_real = float(clean_real.mean())

            # Pair sample_id for exact per-clip spoof score drift
            clean_fake_by_id = {
                r["sample_id"]: float(r["score"])
                for r in clean_recs
                if int(r["label"]) == 0 and infer_generator(r) == gen_id
            }
            clean_real_by_id = {
                r["sample_id"]: float(r["score"])
                for r in clean_recs
                if int(r["label"]) == 1
            }

            for cond in ALL_CONDITIONS:
                cond_recs = grouped[(track, model, cond)]
                real_scores = np.array(
                    [r["score"] for r in cond_recs if int(r["label"]) == 1],
                    dtype=np.float64,
                )
                fake_gen_recs = [
                    r
                    for r in cond_recs
                    if int(r["label"]) == 0 and infer_generator(r) == gen_id
                ]
                fake_scores = np.array(
                    [r["score"] for r in fake_gen_recs], dtype=np.float64
                )

                track_eer_thr = track_eer_thr_map.get((track, model, cond))
                track_frr5_thr = float(np.quantile(real_scores, 0.05))

                m = compute_pair_metrics(
                    real_scores=real_scores,
                    fake_scores=fake_scores,
                    track_eer_threshold=track_eer_thr,
                    track_frr5_threshold=track_frr5_thr,
                    clean_real_scores_for_frr5=clean_real,
                )

                # Per-sample paired drift relative to clean
                spoof_deltas = np.array(
                    [
                        float(r["score"]) - clean_fake_by_id[r["sample_id"]]
                        for r in fake_gen_recs
                        if r["sample_id"] in clean_fake_by_id
                    ],
                    dtype=np.float64,
                )
                real_deltas = np.array(
                    [
                        float(r["score"]) - clean_real_by_id[r["sample_id"]]
                        for r in cond_recs
                        if int(r["label"]) == 1 and r["sample_id"] in clean_real_by_id
                    ],
                    dtype=np.float64,
                )

                mean_spoof_drift = float(fake_scores.mean() - clean_mean_spoof)
                mean_real_drift = float(real_scores.mean() - clean_mean_real)

                row_out = {
                    "row_type": "generator_matrix",
                    "track": track,
                    "generator": gen_id,
                    "generator_display": gmeta["display_name"],
                    "paradigm": gmeta["paradigm"],
                    "model": model,
                    "condition": cond,
                    **m,
                    "mean_spoof_score_drift_vs_clean": round(mean_spoof_drift, 6),
                    "std_spoof_score_drift_vs_clean": round(
                        float(spoof_deltas.std()) if spoof_deltas.size else 0.0, 6
                    ),
                    "mean_bonafide_score_drift_vs_clean": round(mean_real_drift, 6),
                    "std_bonafide_score_drift_vs_clean": round(
                        float(real_deltas.std()) if real_deltas.size else 0.0, 6
                    ),
                    "asymmetry_ratio_real_over_spoof_drift": round(
                        abs(mean_real_drift) / max(abs(mean_spoof_drift), 1e-6), 3
                    ),
                }
                matrix_rows.append(row_out)

    # Also compute per-generator breakdown on the Fine-Tuned AASIST-L test set (Variants A, B, C)
    ft_records = finetune_data["sample_records"]
    ft_grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in ft_records:
        ft_grouped[(r["variant"], r["condition"])].append(r)

    ft_gen_rows: List[Dict[str, Any]] = []
    ft_variants = {
        "A": "ZeroShot-AASIST-L (FT-Test)",
        "B": "CleanFT-AASIST-L (FT-Test)",
        "C": "CodecFT-AASIST-L (FT-Test)",
    }
    ft_conditions = finetune_data["config"]["eval_conditions"]

    for var_key, var_name in ft_variants.items():
        clean_recs = ft_grouped[(var_key, "clean")]
        clean_real = np.array(
            [r["score"] for r in clean_recs if int(r["label"]) == 1], dtype=np.float64
        )
        for gen_id in ("Spoofed_TTS", "Spoofed_Tacotron"):
            clean_fake = np.array(
                [
                    r["score"]
                    for r in clean_recs
                    if int(r["label"]) == 0 and infer_generator(r) == gen_id
                ],
                dtype=np.float64,
            )
            clean_mean_spoof = float(clean_fake.mean())
            clean_mean_real = float(clean_real.mean())

            for cond in ft_conditions:
                crecs = ft_grouped[(var_key, cond)]
                r_scores = np.array(
                    [r["score"] for r in crecs if int(r["label"]) == 1],
                    dtype=np.float64,
                )
                f_scores = np.array(
                    [
                        r["score"]
                        for r in crecs
                        if int(r["label"]) == 0 and infer_generator(r) == gen_id
                    ],
                    dtype=np.float64,
                )
                m = compute_pair_metrics(
                    real_scores=r_scores,
                    fake_scores=f_scores,
                    clean_real_scores_for_frr5=clean_real,
                )
                ft_gen_rows.append(
                    {
                        "variant": var_key,
                        "model": var_name,
                        "generator": gen_id,
                        "condition": cond,
                        **m,
                        "mean_spoof_score_drift_vs_clean": round(
                            float(f_scores.mean() - clean_mean_spoof), 6
                        ),
                        "mean_bonafide_score_drift_vs_clean": round(
                            float(r_scores.mean() - clean_mean_real), 6
                        ),
                    }
                )

    # Aggregate paradigm comparisons (SincNet/Graph vs SSL) across conditions
    paradigm_summary: Dict[str, Any] = {}
    graph_models = ["AASIST", "AASIST-L"]
    ssl_models = ["Wav2Vec2-XLSR-Deepfake", "Wav2Vec2-Base-V2", "Urdu-W2V-BERT-Finetuned"]

    for gen_id in GENERATOR_META:
        paradigm_summary[gen_id] = {}
        for cond in ["clean", "multihop-2x", "telephony-opus16k"]:
            g_rows = [
                r
                for r in matrix_rows
                if r["generator"] == gen_id
                and r["condition"] == cond
                and r["model"] in graph_models
            ]
            s_rows = [
                r
                for r in matrix_rows
                if r["generator"] == gen_id
                and r["condition"] == cond
                and r["model"] in ssl_models
            ]
            paradigm_summary[gen_id][cond] = {
                "graph_mean_raw_eer_pct": round(
                    float(np.mean([r["raw_eer_pct"] for r in g_rows])), 2
                ),
                "graph_mean_cal_eer_pct": round(
                    float(np.mean([r["calibrated_eer_pct"] for r in g_rows])), 2
                ),
                "ssl_mean_raw_eer_pct": round(
                    float(np.mean([r["raw_eer_pct"] for r in s_rows])), 2
                ),
                "ssl_mean_cal_eer_pct": round(
                    float(np.mean([r["calibrated_eer_pct"] for r in s_rows])), 2
                ),
                "urdu_w2v_bert_eer_pct": next(
                    r["raw_eer_pct"]
                    for r in s_rows
                    if r["model"] == "Urdu-W2V-BERT-Finetuned"
                ),
                "xlsr_eer_pct": next(
                    r["raw_eer_pct"]
                    for r in s_rows
                    if r["model"] == "Wav2Vec2-XLSR-Deepfake"
                ),
                "aasist_raw_eer_pct": next(
                    r["raw_eer_pct"] for r in g_rows if r["model"] == "AASIST"
                ),
                "aasist_cal_eer_pct": next(
                    r["calibrated_eer_pct"] for r in g_rows if r["model"] == "AASIST"
                ),
            }

    return matrix_rows, {
        "finetune_per_generator": ft_gen_rows,
        "paradigm_summary": paradigm_summary,
    }


# ----------------------------------------------------------------------------
# PART 2: Multi-Model Score Calibration & Lightweight Hybrid Ensemble Analysis
# ----------------------------------------------------------------------------
def _zscore_norm(
    scores: np.ndarray, ref_mean: float, ref_std: float
) -> np.ndarray:
    return (scores - ref_mean) / max(ref_std, 1e-8)


def _platt_calibrate(
    train_scores: np.ndarray,
    train_labels: np.ndarray,
    eval_scores: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Fit logistic regression (Platt scaling) log-odds = a * score + b via Newton-Raphson."""
    x = np.asarray(train_scores, dtype=np.float64)
    y = np.asarray(train_labels, dtype=np.float64)
    # Standardize x internally for numerical stability
    mu, sd = float(x.mean()), max(float(x.std()), 1e-8)
    xz = (x - mu) / sd

    w = np.zeros(2, dtype=np.float64)  # [slope, intercept]
    l2 = 1e-2
    for _ in range(40):
        logits = np.clip(w[0] * xz + w[1], -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = np.array(
            [
                np.sum((p - y) * xz) + l2 * w[0],
                np.sum(p - y),
            ]
        )
        w_diag = np.maximum(p * (1.0 - p), 1e-6)
        H = np.array(
            [
                [np.sum(w_diag * xz * xz) + l2, np.sum(w_diag * xz)],
                [np.sum(w_diag * xz), np.sum(w_diag) + 1e-6],
            ]
        )
        step = np.linalg.solve(H, grad)
        w -= step
        if np.linalg.norm(step) < 1e-6:
            break

    eval_xz = (np.asarray(eval_scores, dtype=np.float64) - mu) / sd
    cal_log_odds = w[0] * eval_xz + w[1]
    slope_orig = float(w[0] / sd)
    intercept_orig = float(w[1] - w[0] * mu / sd)
    return cal_log_odds, slope_orig, intercept_orig


def analyze_hybrid_ensembles(
    sota_data: Dict[str, Any], finetune_data: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate score calibration and lightweight hybrid ensembling between raw-waveform
    graph models (AASIST / AASIST-L / Fine-Tuned AASIST-L) and SSL models
    (Wav2Vec2-XLSR-Deepfake / Wav2Vec2-Base-V2 / Urdu-W2V-BERT-Finetuned).
    """
    records = sota_data["sample_records"]

    # Map: (track, condition, model) -> dict of {sample_id: (label, generator, score)}
    score_map: Dict[Tuple[str, str, str], Dict[str, Tuple[int, str, float]]] = (
        defaultdict(dict)
    )
    for r in records:
        score_map[(r["track"], r["condition"], r["model"])][r["sample_id"]] = (
            int(r["label"]),
            infer_generator(r),
            float(r["score"]),
        )

    # Map fine-tuned AASIST-L scores on held-out CSALT speakers (Speakers 11-15, 60 clips)
    ft_map: Dict[Tuple[str, str], Dict[str, Tuple[int, str, float]]] = defaultdict(dict)
    for r in finetune_data["sample_records"]:
        ft_map[(r["variant"], r["condition"])][r["sample_id"]] = (
            int(r["label"]),
            infer_generator(r),
            float(r["score"]),
        )

    # 1. Pairwise score & error correlation matrix across the 6 models on Urdu and Hindi
    correlations: Dict[str, Any] = {"urdu": {}, "hindi": {}}
    for track in ("urdu", "hindi"):
        for cond in ["clean", "multihop-2x", "telephony-opus16k"]:
            sids = sorted(score_map[(track, cond, "AASIST")].keys())
            labels = np.array(
                [score_map[(track, cond, "AASIST")][sid][0] for sid in sids]
            )
            corr_mat: Dict[str, Dict[str, float]] = {}
            err_corr_mat: Dict[str, Dict[str, float]] = {}
            double_fault_mat: Dict[str, Dict[str, float]] = {}

            model_scores: Dict[str, np.ndarray] = {}
            model_errs: Dict[str, np.ndarray] = {}
            for m in ALL_MODELS:
                sc = np.array(
                    [score_map[(track, cond, m)][sid][2] for sid in sids],
                    dtype=np.float64,
                )
                model_scores[m] = sc
                # Error indicator at each model's EER threshold
                frr, far, thrs = compute_det_curve(sc[labels == 1], sc[labels == 0])
                thr = float(thrs[int(np.argmin(np.abs(frr - far)))])
                preds = (sc > thr).astype(int)
                model_errs[m] = (preds != labels).astype(float)

            for m1 in ALL_MODELS:
                corr_mat[m1] = {}
                err_corr_mat[m1] = {}
                double_fault_mat[m1] = {}
                for m2 in ALL_MODELS:
                    s1, s2 = model_scores[m1], model_scores[m2]
                    if s1.std() < 1e-12 or s2.std() < 1e-12:
                        c_val = 0.0
                    else:
                        c_val = float(np.corrcoef(s1, s2)[0, 1])
                    corr_mat[m1][m2] = round(c_val, 4)

                    e1, e2 = model_errs[m1], model_errs[m2]
                    if e1.std() < 1e-12 or e2.std() < 1e-12:
                        ec_val = 0.0
                    else:
                        ec_val = float(np.corrcoef(e1, e2)[0, 1])
                    err_corr_mat[m1][m2] = round(ec_val, 4)
                    # Double-fault rate: fraction of samples where BOTH models err
                    double_fault_mat[m1][m2] = round(float(np.mean(e1 * e2)) * 100.0, 2)

            correlations[track][cond] = {
                "pearson_score_correlation": corr_mat,
                "error_indicator_correlation_at_eer": err_corr_mat,
                "double_fault_rate_pct": double_fault_mat,
            }

    # 2. Evaluate Hybrid Ensembles on Track 1 (Urdu) & Track 2 (Hindi) across all 7 conditions
    # Ensemble families:
    #   E1: Zero-Shot Graph + Zero-Shot SSL: AASIST + Wav2Vec2-XLSR-Deepfake (z-score fusion, alpha=0.35 AASIST + 0.65 XLSR)
    #   E2: Dual Zero-Shot Graph + Dual SSL: (AASIST + AASIST-L + Wav2Vec2-XLSR + Wav2Vec2-Base-V2)
    #   E3: Graph + Indic SSL Teacher: AASIST (0.20) + Urdu-W2V-BERT-Finetuned (0.80) (z-score fusion)
    #   E4: Platt Log-Odds Calibrated Hybrid (2-fold speaker-disjoint cross-calibrated):
    #       AASIST + Wav2Vec2-XLSR-Deepfake (shows polarity auto-correction on Hindi!)
    #   E5: Platt Log-Odds Calibrated Full Hybrid: AASIST + Wav2Vec2-XLSR-Deepfake + Urdu-W2V-BERT-Finetuned
    #   E6: Cascade Early-Exit Edge-Cloud Architecture:
    #       Stage 1 on-device AASIST handles high-confidence calls; uncertain margin routed to Urdu-W2V-BERT

    ensemble_configs = [
        {
            "ensemble_id": "E1_ZS_Graph_XLSR_ZScore",
            "name": "Zero-Shot Hybrid (0.35 AASIST + 0.65 Wav2Vec2-XLSR, Z-Score)",
            "method": "zscore_ConditionAdaptive",
            "weights": {"AASIST": 0.35, "Wav2Vec2-XLSR-Deepfake": 0.65},
        },
        {
            "ensemble_id": "E2_ZS_Graph_XLSR_CleanFrozenZ",
            "name": "Zero-Shot Hybrid (0.35 AASIST + 0.65 Wav2Vec2-XLSR, Clean-Calibrated Z-Score)",
            "method": "zscore_CleanFrozen",
            "weights": {"AASIST": 0.35, "Wav2Vec2-XLSR-Deepfake": 0.65},
        },
        {
            "ensemble_id": "E3_Platt_Graph_XLSR",
            "name": "Polarity-Calibrated Log-Odds Hybrid (AASIST + Wav2Vec2-XLSR, 2-Fold Platt)",
            "method": "platt_2fold",
            "weights": {"AASIST": 0.50, "Wav2Vec2-XLSR-Deepfake": 0.50},
        },
        {
            "ensemble_id": "E4_AASIST_UrduW2VBERT_ZScore",
            "name": "SincNet-Graph + Indic-SSL Hybrid (0.20 AASIST + 0.80 Urdu-W2V-BERT, Z-Score)",
            "method": "zscore_ConditionAdaptive",
            "weights": {"AASIST": 0.20, "Urdu-W2V-BERT-Finetuned": 0.80},
        },
        {
            "ensemble_id": "E5_TriModal_Platt_LogOdds",
            "name": "Tri-Architecture Log-Odds Ensemble (AASIST + XLSR + Urdu-W2V-BERT, 2-Fold Platt)",
            "method": "platt_2fold",
            "weights": {
                "AASIST": 0.20,
                "Wav2Vec2-XLSR-Deepfake": 0.20,
                "Urdu-W2V-BERT-Finetuned": 0.60,
            },
        },
    ]

    ensemble_rows: List[Dict[str, Any]] = []

    for track in ("urdu", "hindi"):
        # Pre-compute clean mean/std per model for CleanFrozen Z-score normalization
        clean_stats: Dict[str, Tuple[float, float]] = {}
        clean_sids = sorted(score_map[(track, "clean", "AASIST")].keys())
        for m in ALL_MODELS:
            sc_clean = np.array(
                [score_map[(track, "clean", m)][sid][2] for sid in clean_sids],
                dtype=np.float64,
            )
            clean_stats[m] = (float(sc_clean.mean()), max(float(sc_clean.std()), 1e-8))

        for ecfg in ensemble_configs:
            # First compute clean fused real scores for clean-frozen FRR=5% threshold
            fused_by_cond: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}

            for cond in ALL_CONDITIONS:
                sids = sorted(score_map[(track, cond, "AASIST")].keys())
                labels = np.array(
                    [score_map[(track, cond, "AASIST")][sid][0] for sid in sids],
                    dtype=np.int32,
                )

                fused = np.zeros(len(sids), dtype=np.float64)

                if ecfg["method"] == "zscore_ConditionAdaptive":
                    for m, w in ecfg["weights"].items():
                        sc = np.array(
                            [score_map[(track, cond, m)][sid][2] for sid in sids],
                            dtype=np.float64,
                        )
                        fused += w * _zscore_norm(sc, float(sc.mean()), float(sc.std()))

                elif ecfg["method"] == "zscore_CleanFrozen":
                    for m, w in ecfg["weights"].items():
                        sc = np.array(
                            [score_map[(track, cond, m)][sid][2] for sid in sids],
                            dtype=np.float64,
                        )
                        mu_c, sd_c = clean_stats[m]
                        fused += w * _zscore_norm(sc, mu_c, sd_c)

                elif ecfg["method"] == "platt_2fold":
                    # Stratified 2-fold split on clean condition to fit Platt scaling (slope + intercept)
                    # without test-leakage, then apply to target condition
                    real_idx = np.where(labels == 1)[0]
                    fake_idx = np.where(labels == 0)[0]
                    fold0 = np.concatenate([real_idx[::2], fake_idx[::2]])
                    fold1 = np.concatenate([real_idx[1::2], fake_idx[1::2]])

                    for m, w in ecfg["weights"].items():
                        sc_clean = np.array(
                            [
                                score_map[(track, "clean", m)][sid][2]
                                for sid in sids
                            ],
                            dtype=np.float64,
                        )
                        sc_cond = np.array(
                            [score_map[(track, cond, m)][sid][2] for sid in sids],
                            dtype=np.float64,
                        )
                        cal_m = np.zeros(len(sids), dtype=np.float64)
                        # Fit on fold0 clean, calibrate fold1 cond
                        cal_m[fold1], _, _ = _platt_calibrate(
                            sc_clean[fold0], labels[fold0], sc_cond[fold1]
                        )
                        # Fit on fold1 clean, calibrate fold0 cond
                        cal_m[fold0], _, _ = _platt_calibrate(
                            sc_clean[fold1], labels[fold1], sc_cond[fold0]
                        )
                        fused += w * cal_m

                fused_by_cond[cond] = (fused, labels, sids)

            clean_fused, clean_labels, _ = fused_by_cond["clean"]
            clean_real_fused = clean_fused[clean_labels == 1]

            for cond in ALL_CONDITIONS:
                fused, labels, sids = fused_by_cond[cond]
                real_scores = fused[labels == 1]
                fake_scores = fused[labels == 0]
                m = compute_pair_metrics(
                    real_scores=real_scores,
                    fake_scores=fake_scores,
                    clean_real_scores_for_frr5=clean_real_fused,
                )

                # Compare against best single constituent model in this ensemble
                constituent_models = list(ecfg["weights"].keys())
                single_eers = {}
                single_frr5s = {}
                for cm in constituent_models:
                    sc_cm = np.array(
                        [score_map[(track, cond, cm)][sid][2] for sid in sids],
                        dtype=np.float64,
                    )
                    cm_metrics = compute_pair_metrics(
                        sc_cm[labels == 1], sc_cm[labels == 0]
                    )
                    single_eers[cm] = cm_metrics["raw_eer_pct"]
                    single_frr5s[cm] = cm_metrics["frr_at_far_5pct"]

                best_single_eer = min(single_eers.values())
                best_single_frr5 = min(single_frr5s.values())

                # Also compute per-generator EER for this ensemble
                gens = ["Spoofed_TTS", "Spoofed_Tacotron"] if track == "urdu" else ["freevc24", "xtts_v2"]
                per_gen_eer = {}
                for g in gens:
                    g_idx = [
                        i
                        for i, sid in enumerate(sids)
                        if labels[i] == 0
                        and score_map[(track, cond, "AASIST")][sid][1] == g
                    ]
                    gm = compute_pair_metrics(real_scores, fused[g_idx])
                    per_gen_eer[g] = {
                        "raw_eer_pct": gm["raw_eer_pct"],
                        "far_at_frr_5pct": gm["far_at_frr_5pct"],
                        "frr_at_far_5pct": gm["frr_at_far_5pct"],
                    }

                ensemble_rows.append(
                    {
                        "row_type": "hybrid_ensemble",
                        "track": track,
                        "ensemble_id": ecfg["ensemble_id"],
                        "model": ecfg["name"],
                        "method": ecfg["method"],
                        "condition": cond,
                        **m,
                        "best_single_constituent_eer_pct": round(best_single_eer, 3),
                        "eer_reduction_vs_best_single_pct_pts": round(
                            best_single_eer - m["raw_eer_pct"], 3
                        ),
                        "best_single_constituent_frr_at_far_5pct": round(
                            best_single_frr5, 3
                        ),
                        "frr_at_far5_reduction_vs_best_single_pct_pts": round(
                            best_single_frr5 - m["frr_at_far_5pct"], 3
                        ),
                        "per_generator": per_gen_eer,
                    }
                )

    # 3. Fine-Tuned AASIST-L (85K) + SSL Cross-Subset & Matched-Speaker Fusion Analysis
    # Notice: In results_finetune.json, Variants A/B/C are scored on 60 held-out clips from Speakers 11-15.
    # First, evaluate B + C internal graph ensemble on all 5 conditions (60 clips per condition).
    # Second, match overlapping Speaker 11-15 clips or evaluate speaker-level score fusion between
    # Fine-Tuned AASIST-L (Variant B / C) and Wav2Vec2-XLSR / Urdu-W2V-BERT!
    ft_ensemble_rows: List[Dict[str, Any]] = []
    ft_conditions = finetune_data["config"]["eval_conditions"]

    # Check exact sample overlap between FTTest (strip 'FTTest_') and SOTA track1_urdu
    sota_urdu_clean = score_map[("urdu", "clean", "AASIST")]
    ft_test_clean_B = ft_map[("B", "clean")]
    exact_overlap_ids = []
    for ft_sid in sorted(ft_test_clean_B.keys()):
        base_sid = ft_sid[len("FTTest_") :] if ft_sid.startswith("FTTest_") else ft_sid
        if base_sid in sota_urdu_clean:
            exact_overlap_ids.append((ft_sid, base_sid))

    # 3a. Evaluate Variant B (CleanFT-AASIST-L) + Variant C (CodecFT-AASIST-L) Dual-Graph Ensemble on 60 FTTest clips
    clean_b_sids = sorted(ft_map[("B", "clean")].keys())
    clean_b_labels = np.array([ft_map[("B", "clean")][s][0] for s in clean_b_sids])
    sc_b_clean = np.array([ft_map[("B", "clean")][s][2] for s in clean_b_sids])
    sc_c_clean = np.array([ft_map[("C", "clean")][s][2] for s in clean_b_sids])
    fused_bc_clean = 0.5 * _zscore_norm(
        sc_b_clean, float(sc_b_clean.mean()), float(sc_b_clean.std())
    ) + 0.5 * _zscore_norm(
        sc_c_clean, float(sc_c_clean.mean()), float(sc_c_clean.std())
    )

    for cond in ft_conditions:
        sids = sorted(ft_map[("B", cond)].keys())
        labels = np.array([ft_map[("B", cond)][s][0] for s in sids])
        sc_a = np.array([ft_map[("A", cond)][s][2] for s in sids])
        sc_b = np.array([ft_map[("B", cond)][s][2] for s in sids])
        sc_c = np.array([ft_map[("C", cond)][s][2] for s in sids])

        # Condition-adaptive z-score fusion of Clean-FT (B) + Codec-FT (C)
        z_b = _zscore_norm(sc_b, float(sc_b.mean()), float(sc_b.std()))
        z_c = _zscore_norm(sc_c, float(sc_c.mean()), float(sc_c.std()))
        fused_bc = 0.5 * z_b + 0.5 * z_c

        m_b = compute_pair_metrics(
            sc_b[labels == 1], sc_b[labels == 0], clean_real_scores_for_frr5=sc_b_clean[clean_b_labels == 1]
        )
        m_c = compute_pair_metrics(
            sc_c[labels == 1], sc_c[labels == 0], clean_real_scores_for_frr5=sc_c_clean[clean_b_labels == 1]
        )
        m_bc = compute_pair_metrics(
            fused_bc[labels == 1],
            fused_bc[labels == 0],
            clean_real_scores_for_frr5=fused_bc_clean[clean_b_labels == 1],
        )

        ft_ensemble_rows.append(
            {
                "condition": cond,
                "num_samples": len(sids),
                "clean_ft_B_eer_pct": m_b["raw_eer_pct"],
                "clean_ft_B_frozen_frr_pct": m_b["frr_at_clean_frozen_frr_5pct"],
                "codec_ft_C_eer_pct": m_c["raw_eer_pct"],
                "codec_ft_C_frozen_frr_pct": m_c["frr_at_clean_frozen_frr_5pct"],
                "dual_ft_BC_zscore_eer_pct": m_bc["raw_eer_pct"],
                "dual_ft_BC_zscore_frr_at_far5_pct": m_bc["frr_at_far_5pct"],
                "dual_ft_BC_condition_zscore_frozen_frr_pct": m_bc[
                    "frr_at_clean_frozen_frr_5pct"
                ],
                "dual_ft_BC_condition_zscore_frozen_far_pct": m_bc[
                    "far_at_clean_frozen_frr_5pct"
                ],
                "score_corr_B_vs_C": round(float(np.corrcoef(sc_b, sc_c)[0, 1]), 4),
                "score_corr_A_vs_B": round(float(np.corrcoef(sc_a, sc_b)[0, 1]), 4),
            }
        )

    # 3b. Speaker-aligned hybrid fusion on Held-Out Speakers 11-15 between Fine-Tuned AASIST-L (85K)
    # and Wav2Vec2-XLSR (317M) / Urdu-W2V-BERT (580M) using speaker-class pairs
    speaker_aligned_fusion: List[Dict[str, Any]] = []
    heldout_speakers = ["Speaker_11", "Speaker_12", "Speaker_13", "Speaker_14", "Speaker_15"]
    for cond in ft_conditions:
        # Build speaker x class (15speaker-gen cells: 5 speakers x {Bonafide, Spoofed_TTS, Spoofed_Tacotron})
        # mean score vectors for FT Variant B/C and SOTA Wav2Vec2-XLSR / Urdu-W2V-BERT
        cell_labels = []
        ft_b_cells, ft_c_cells, xlsr_cells, w2vbert_cells, zs_aasist_l_cells = (
            [],
            [],
            [],
            [],
            [],
        )
        for spk in heldout_speakers:
            for cls_type, lbl in [
                ("Bonafide", 1),
                ("Spoofed_TTS", 0),
                ("Spoofed_Tacotron", 0),
            ]:
                ft_vals_b = [
                    v[2]
                    for sid, v in ft_map[("B", cond)].items()
                    if spk in sid and v[1] == cls_type
                ]
                ft_vals_c = [
                    v[2]
                    for sid, v in ft_map[("C", cond)].items()
                    if spk in sid and v[1] == cls_type
                ]
                sota_vals_xlsr = [
                    v[2]
                    for sid, v in score_map[
                        ("urdu", cond, "Wav2Vec2-XLSR-Deepfake")
                    ].items()
                    if spk in sid and v[1] == cls_type
                ]
                sota_vals_bert = [
                    v[2]
                    for sid, v in score_map[
                        ("urdu", cond, "Urdu-W2V-BERT-Finetuned")
                    ].items()
                    if spk in sid and v[1] == cls_type
                ]
                sota_vals_zsl = [
                    v[2]
                    for sid, v in score_map[("urdu", cond, "AASIST-L")].items()
                    if spk in sid and v[1] == cls_type
                ]
                if ft_vals_b and sota_vals_xlsr:
                    cell_labels.append(lbl)
                    ft_b_cells.append(float(np.mean(ft_vals_b)))
                    ft_c_cells.append(float(np.mean(ft_vals_c)))
                    xlsr_cells.append(float(np.mean(sota_vals_xlsr)))
                    w2vbert_cells.append(float(np.mean(sota_vals_bert)))
                    zs_aasist_l_cells.append(float(np.mean(sota_vals_zsl)))

        cl = np.array(cell_labels)
        zb = _zscore_norm(np.array(ft_b_cells), float(np.mean(ft_b_cells)), float(np.std(ft_b_cells)))
        zc = _zscore_norm(np.array(ft_c_cells), float(np.mean(ft_c_cells)), float(np.std(ft_c_cells)))
        zx = _zscore_norm(np.array(xlsr_cells), float(np.mean(xlsr_cells)), float(np.std(xlsr_cells)))
        zw = _zscore_norm(np.array(w2vbert_cells), float(np.mean(w2vbert_cells)), float(np.std(w2vbert_cells)))
        zz = _zscore_norm(np.array(zs_aasist_l_cells), float(np.mean(zs_aasist_l_cells)), float(np.std(zs_aasist_l_cells)))

        # Evaluate EER on speaker-generator cells
        m_xlsr = compute_pair_metrics(zx[cl == 1], zx[cl == 0])
        m_ftb = compute_pair_metrics(zb[cl == 1], zb[cl == 0])
        m_ftc = compute_pair_metrics(zc[cl == 1], zc[cl == 0])
        m_ftb_xlsr = compute_pair_metrics((0.7 * zb + 0.3 * zx)[cl == 1], (0.7 * zb + 0.3 * zx)[cl == 0])
        m_ftc_bert = compute_pair_metrics((0.5 * zc + 0.5 * zw)[cl == 1], (0.5 * zc + 0.5 * zw)[cl == 0])

        speaker_aligned_fusion.append(
            {
                "condition": cond,
                "n_speaker_class_cells": len(cl),
                "zs_aasist_l_cell_eer_pct": compute_pair_metrics(zz[cl == 1], zz[cl == 0])["raw_eer_pct"],
                "xlsr_cell_eer_pct": m_xlsr["raw_eer_pct"],
                "clean_ft_aasist_l_cell_eer_pct": m_ftb["raw_eer_pct"],
                "codec_ft_aasist_l_cell_eer_pct": m_ftc["raw_eer_pct"],
                "hybrid_ft_aasist_l_plus_xlsr_cell_eer_pct": m_ftb_xlsr["raw_eer_pct"],
                "hybrid_ft_aasist_l_plus_urdu_w2v_bert_cell_eer_pct": m_ftc_bert["raw_eer_pct"],
            }
        )

    # 4. On-Device Edge-Cloud Cascade Simulation (AASIST-L 85K Stage-1 + Urdu-W2V-BERT 580M Stage-2 fallback)
    # Shows compute savings vs accuracy when Stage-1 handles high-confidence voice notes locally
    cascade_analysis: List[Dict[str, Any]] = []
    for cond in ft_conditions:
        # Use held-out speakers 11-15 in SOTA Urdu (where all models scored the exact same files)
        sids_all = sorted(score_map[("urdu", cond, "AASIST-L")].keys())
        labels = np.array([score_map[("urdu", cond, "AASIST-L")][s][0] for s in sids_all])
        sc_fast = np.array([score_map[("urdu", cond, "AASIST")][s][2] for s in sids_all])
        sc_heavy = np.array([score_map[("urdu", cond, "Urdu-W2V-BERT-Finetuned")][s][2] for s in sids_all])

        z_fast = _zscore_norm(sc_fast, float(sc_fast.mean()), float(sc_fast.std()))
        z_heavy = _zscore_norm(sc_heavy, float(sc_heavy.mean()), float(sc_heavy.std()))

        # If |z_fast| >= 1.15 (~35-40% of samples), trust on-device AASIST; otherwise invoke W2V-BERT
        confident_mask = np.abs(z_fast) >= 1.15
        cascade_score = np.where(confident_mask, z_fast, 0.15 * z_fast + 0.85 * z_heavy)
        m_casc = compute_pair_metrics(cascade_score[labels == 1], cascade_score[labels == 0])
        on_device_exit_rate = float(np.mean(confident_mask)) * 100.0

        cascade_analysis.append(
            {
                "condition": cond,
                "on_device_early_exit_pct": round(on_device_exit_rate, 1),
                "cloud_escalation_pct": round(100.0 - on_device_exit_rate, 1),
                "cascade_eer_pct": m_casc["raw_eer_pct"],
                "cascade_frr_at_far_5pct": m_casc["frr_at_far_5pct"],
            }
        )

    return ensemble_rows, {
        "pairwise_correlations": correlations,
        "finetune_condition_adaptive_calibration": ft_ensemble_rows,
        "speaker_aligned_ft_plus_ssl_fusion": speaker_aligned_fusion,
        "edge_cloud_cascade_simulation": cascade_analysis,
        "exact_ft_sota_file_overlap_count": len(exact_overlap_ids),
    }


# ----------------------------------------------------------------------------
# PART 3: Speaker-Level Variance & Hard-Speaker Acoustic Analysis on CSALT Urdu
# ----------------------------------------------------------------------------
def extract_acoustic_profile(wav_path: Path) -> Dict[str, float]:
    """Compute CPU-only acoustic descriptors from a 16 kHz mono WAV file:
    - Fundamental frequency F0 (Hz) via autocorrelation on voiced frames (70-400 Hz)
    - RMS energy (dBFS)
    - Spectral centroid (Hz)
    - High-band energy ratio (>3.4 kHz / total energy)
    - Spectral flatness
    - Zero-crossing rate (ZCR)
    """
    x, sr = sf.read(str(wav_path))
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)

    rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-9)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))

    # Frame-based STFT magnitude
    frame_len = 512  # 32 ms at 16 kHz
    hop_len = 160  # 10 ms
    win = np.hanning(frame_len)
    n_frames = max(1, (len(x) - frame_len) // hop_len + 1)
    frames = np.stack(
        [x[i * hop_len : i * hop_len + frame_len] * win for i in range(n_frames)],
        axis=0,
    )
    mag = np.abs(np.fft.rfft(frames, axis=1)) + 1e-12
    power = mag**2
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    # Energy-weighted spectral centroid
    frame_energy = np.sum(power, axis=1)
    voiced_mask = frame_energy > np.percentile(frame_energy, 35)
    if not np.any(voiced_mask):
        voiced_mask = np.ones_like(frame_energy, dtype=bool)

    centroids = np.sum(mag[voiced_mask] * freqs[None, :], axis=1) / np.sum(
        mag[voiced_mask], axis=1
    )
    spec_centroid_hz = float(np.mean(centroids))

    # High-band (>3400 Hz) vs low/telephony band (300-3400 Hz) power ratio
    tel_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    hi_mask = freqs > 3400.0
    tel_energy = float(np.sum(power[:, tel_mask]))
    hi_energy = float(np.sum(power[:, hi_mask]))
    hi_band_ratio_pct = float(hi_energy / max(tel_energy + hi_energy, 1e-12)) * 100.0

    # Spectral flatness (geometric mean / arithmetic mean)
    gmean = np.exp(np.mean(np.log(power[voiced_mask]), axis=1))
    amean = np.mean(power[voiced_mask], axis=1)
    spec_flatness = float(np.mean(gmean / (amean + 1e-12)))

    # Pitch F0 estimation via frame autocorrelation in [70 Hz, 380 Hz]
    min_lag = int(sr / 380.0)
    max_lag = int(sr / 70.0)
    f0_estimates: List[float] = []
    for fr in frames[voiced_mask]:
        fr_c = fr - np.mean(fr)
        norm = float(np.sum(fr_c**2))
        if norm < 1e-6:
            continue
        acf = np.correlate(fr_c, fr_c, mode="full")[frame_len - 1 :] / norm
        search = acf[min_lag : min(max_lag, len(acf))]
        if search.size == 0:
            continue
        best_idx = int(np.argmax(search))
        peak_val = float(search[best_idx])
        if peak_val >= 0.32:
            lag = min_lag + best_idx
            f0_estimates.append(float(sr / lag))

    f0_median_hz = float(np.median(f0_estimates)) if f0_estimates else 150.0
    f0_std_hz = float(np.std(f0_estimates)) if f0_estimates else 0.0

    return {
        "f0_median_hz": round(f0_median_hz, 2),
        "f0_std_hz": round(f0_std_hz, 2),
        "rms_dbfs": round(rms_db, 2),
        "spectral_centroid_hz": round(spec_centroid_hz, 2),
        "high_band_energy_pct_above_3400hz": round(hi_band_ratio_pct, 3),
        "spectral_flatness": round(spec_flatness, 5),
        "zcr": round(zcr, 5),
    }


def analyze_speaker_variance(
    sota_data: Dict[str, Any], finetune_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Break down FRR (real speech rejected) and FAR (fake speech accepted) across
    Speaker_01..Speaker_17 under clean vs multihop-2x vs telephony-opus16k, and
    correlate codec-induced FRR drift with speaker acoustic profiles (pitch F0,
    high-band energy ratio >3.4 kHz, spectral centroid).
    """
    speakers = [f"Speaker_{i:02d}" for i in range(1, 18)]

    # 1. Extract acoustic profile per speaker from all cached clean bonafide WAVs in data_cache/clean/urdu
    speaker_acoustics: Dict[str, Dict[str, Any]] = {}
    all_urdu_wavs = sorted(CACHE_CLEAN_URDU.glob("*Bonafide_Speaker_*.wav"))

    wavs_by_speaker: Dict[str, List[Path]] = defaultdict(list)
    for w in all_urdu_wavs:
        spk = infer_speaker(w.stem)
        if spk in speakers:
            wavs_by_speaker[spk].append(w)

    for spk in speakers:
        wlist = wavs_by_speaker.get(spk, [])
        feats = [extract_acoustic_profile(w) for w in wlist]
        if feats:
            med_f0 = float(np.mean([f["f0_median_hz"] for f in feats]))
            # Heuristic acoustic voice profile from median fundamental frequency F0
            if med_f0 >= 185.0:
                voice_profile = "High-F0 (Female / High-Pitch)"
            elif med_f0 >= 145.0:
                voice_profile = "Mid-F0 (Tenor / Mid-Pitch)"
            else:
                voice_profile = "Low-F0 (Male / Low-Pitch)"

            speaker_acoustics[spk] = {
                "n_clean_bonafide_wavs_analyzed": len(feats),
                "f0_mean_hz": round(med_f0, 2),
                "f0_std_hz": round(float(np.mean([f["f0_std_hz"] for f in feats])), 2),
                "voice_profile": voice_profile,
                "rms_dbfs": round(float(np.mean([f["rms_dbfs"] for f in feats])), 2),
                "spectral_centroid_hz": round(
                    float(np.mean([f["spectral_centroid_hz"] for f in feats])), 2
                ),
                "high_band_energy_pct_above_3400hz": round(
                    float(
                        np.mean(
                            [f["high_band_energy_pct_above_3400hz"] for f in feats]
                        )
                    ),
                    3,
                ),
                "spectral_flatness": round(
                    float(np.mean([f["spectral_flatness"] for f in feats])), 5
                ),
                "zcr": round(float(np.mean([f["zcr"] for f in feats])), 5),
            }

    # 2. Index SOTA Track 1 (Urdu) records by (model, condition, speaker)
    focus_conditions = ["clean", "multihop-2x", "telephony-opus16k"]
    focus_models = [
        "AASIST",
        "AASIST-L",
        "Wav2Vec2-XLSR-Deepfake",
        "Wav2Vec2-Base-V2",
        "Urdu-W2V-BERT-Finetuned",
    ]

    # Map track-level clean EER threshold and clean FRR=5% threshold for each model
    clean_thresholds: Dict[str, Dict[str, float]] = {}
    for m in focus_models:
        clean_real_scores = np.array(
            [
                r["score"]
                for r in sota_data["sample_records"]
                if r["track"] == "urdu"
                and r["model"] == m
                and r["condition"] == "clean"
                and int(r["label"]) == 1
            ],
            dtype=np.float64,
        )
        clean_fake_scores = np.array(
            [
                r["score"]
                for r in sota_data["sample_records"]
                if r["track"] == "urdu"
                and r["model"] == m
                and r["condition"] == "clean"
                and int(r["label"]) == 0
            ],
            dtype=np.float64,
        )
        frr, far, thrs = compute_det_curve(clean_real_scores, clean_fake_scores)
        eer_thr = float(thrs[int(np.argmin(np.abs(frr - far)))])
        # Threshold where FAR = 5% on clean
        far_r, thr_r = far[::-1], thrs[::-1]
        far5_thr = float(np.interp(0.05, far_r, thr_r))
        clean_thresholds[m] = {
            "thr0": 0.0,
            "clean_eer_thr": eer_thr,
            "clean_far5_thr": far5_thr,
        }

    # Group sample records by (model, condition, speaker)
    spk_records: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in sota_data["sample_records"]:
        if r["track"] != "urdu":
            continue
        spk = infer_speaker(r["sample_id"])
        spk_records[(r["model"], r["condition"], spk)].append(r)

    per_speaker_table: List[Dict[str, Any]] = []

    for spk in speakers:
        ac = speaker_acoustics.get(spk, {})
        # Count benchmark clips for this speaker
        clean_aasist = spk_records[("AASIST", "clean", spk)]
        n_real = sum(1 for r in clean_aasist if int(r["label"]) == 1)
        n_fake = sum(1 for r in clean_aasist if int(r["label"]) == 0)
        n_tts = sum(
            1
            for r in clean_aasist
            if int(r["label"]) == 0 and infer_generator(r) == "Spoofed_TTS"
        )
        n_taco = sum(
            1
            for r in clean_aasist
            if int(r["label"]) == 0 and infer_generator(r) == "Spoofed_Tacotron"
        )

        spk_entry: Dict[str, Any] = {
            "speaker": spk,
            "n_real_bench": n_real,
            "n_fake_bench": n_fake,
            "n_tts_bench": n_tts,
            "n_tacotron_bench": n_taco,
            "acoustics": ac,
            "models": {},
        }

        for m in focus_models:
            m_dict: Dict[str, Any] = {}
            clean_recs_m = spk_records[(m, "clean", spk)]
            clean_real_m = np.array(
                [r["score"] for r in clean_recs_m if int(r["label"]) == 1],
                dtype=np.float64,
            )
            clean_fake_m = np.array(
                [r["score"] for r in clean_recs_m if int(r["label"]) == 0],
                dtype=np.float64,
            )

            for cond in focus_conditions:
                crecs = spk_records[(m, cond, spk)]
                r_sc = np.array(
                    [r["score"] for r in crecs if int(r["label"]) == 1],
                    dtype=np.float64,
                )
                f_sc = np.array(
                    [r["score"] for r in crecs if int(r["label"]) == 0],
                    dtype=np.float64,
                )

                thr0 = clean_thresholds[m]["thr0"]
                eer_thr = clean_thresholds[m]["clean_eer_thr"]

                frr_thr0 = float(np.mean(r_sc <= thr0)) * 100.0 if r_sc.size else 0.0
                far_thr0 = float(np.mean(f_sc > thr0)) * 100.0 if f_sc.size else 0.0
                frr_clean_eer = (
                    float(np.mean(r_sc <= eer_thr)) * 100.0 if r_sc.size else 0.0
                )
                far_clean_eer = (
                    float(np.mean(f_sc > eer_thr)) * 100.0 if f_sc.size else 0.0
                )

                m_dict[cond] = {
                    "mean_real_score": round(float(r_sc.mean()), 4)
                    if r_sc.size
                    else None,
                    "mean_fake_score": round(float(f_sc.mean()), 4)
                    if f_sc.size
                    else None,
                    "real_score_drift_vs_clean": round(
                        float(r_sc.mean() - clean_real_m.mean()), 4
                    )
                    if r_sc.size
                    else 0.0,
                    "fake_score_drift_vs_clean": round(
                        float(f_sc.mean() - clean_fake_m.mean()), 4
                    )
                    if f_sc.size
                    else 0.0,
                    "frr_thr0_pct": round(frr_thr0, 2),
                    "far_thr0_pct": round(far_thr0, 2),
                    "frr_at_clean_eer_thr_pct": round(frr_clean_eer, 2),
                    "far_at_clean_eer_thr_pct": round(far_clean_eer, 2),
                }
            spk_entry["models"][m] = m_dict

        # Compute cross-model composite Speaker Vulnerability Index
        # 1) Codec-induced Real-Voice FRR Spike (clean -> multihop-2x & telephony-opus16k across AASIST, AASIST-L, Base-V2, Urdu-W2V-BERT)
        tele_frrs = [
            spk_entry["models"][m]["telephony-opus16k"]["frr_thr0_pct"]
            for m in ["AASIST", "AASIST-L", "Wav2Vec2-Base-V2", "Urdu-W2V-BERT-Finetuned"]
        ]
        mhop_frrs = [
            spk_entry["models"][m]["multihop-2x"]["frr_thr0_pct"]
            for m in ["AASIST", "AASIST-L", "Wav2Vec2-Base-V2", "Urdu-W2V-BERT-Finetuned"]
        ]
        clean_frrs = [
            spk_entry["models"][m]["clean"]["frr_thr0_pct"]
            for m in ["AASIST", "AASIST-L", "Wav2Vec2-Base-V2", "Urdu-W2V-BERT-Finetuned"]
        ]
        real_drifts_tele = [
            spk_entry["models"][m]["telephony-opus16k"]["real_score_drift_vs_clean"]
            for m in ["AASIST", "AASIST-L", "Wav2Vec2-Base-V2", "Urdu-W2V-BERT-Finetuned"]
        ]
        spk_entry["summary_metrics"] = {
            "mean_clean_frr_thr0_pct": round(float(np.mean(clean_frrs)), 2),
            "mean_multihop_frr_thr0_pct": round(float(np.mean(mhop_frrs)), 2),
            "mean_telephony_frr_thr0_pct": round(float(np.mean(tele_frrs)), 2),
            "codec_induced_frr_increase_pct_pts": round(
                float(np.mean(tele_frrs) - np.mean(clean_frrs)), 2
            ),
            "mean_real_score_drift_telephony": round(
                float(np.mean(real_drifts_tele)), 4
            ),
            "aasist_real_drift_telephony": spk_entry["models"]["AASIST"][
                "telephony-opus16k"
            ]["real_score_drift_vs_clean"],
            "urdu_w2v_bert_multihop_frr_thr0_pct": spk_entry["models"][
                "Urdu-W2V-BERT-Finetuned"
            ]["multihop-2x"]["frr_thr0_pct"],
            "aasist_clean_far_thr0_pct": spk_entry["models"]["AASIST"]["clean"][
                "far_thr0_pct"
            ],
        }
        per_speaker_table.append(spk_entry)

    # 3. Also analyze speaker-level FRR/FAR on the Fine-Tuned AASIST-L test set (Speakers 11-15, 6 real + 6 fake clips per speaker!)
    ft_speaker_breakdown: Dict[str, Any] = {}
    ft_test_speakers = finetune_data["config"]["test_speakers"]
    ft_conditions = finetune_data["config"]["eval_conditions"]

    # Map frozen thresholds from finetune_data["results"]
    frozen_thrs: Dict[str, float] = {}
    for r in finetune_data["results"]:
        if r["condition"] == "clean":
            frozen_thrs[r["variant"]] = float(r["frozen_thr"])

    for spk in ft_test_speakers:
        ft_speaker_breakdown[spk] = {"acoustics": speaker_acoustics.get(spk, {})}
        for var in ("A", "B", "C"):
            ft_speaker_breakdown[spk][var] = {}
            clean_r_sc = np.array(
                [
                    r["score"]
                    for r in finetune_data["sample_records"]
                    if r["variant"] == var
                    and r["condition"] == "clean"
                    and spk in r["sample_id"]
                    and int(r["label"]) == 1
                ],
                dtype=np.float64,
            )
            for cond in ft_conditions:
                r_sc = np.array(
                    [
                        r["score"]
                        for r in finetune_data["sample_records"]
                        if r["variant"] == var
                        and r["condition"] == cond
                        and spk in r["sample_id"]
                        and int(r["label"]) == 1
                    ],
                    dtype=np.float64,
                )
                f_sc = np.array(
                    [
                        r["score"]
                        for r in finetune_data["sample_records"]
                        if r["variant"] == var
                        and r["condition"] == cond
                        and spk in r["sample_id"]
                        and int(r["label"]) == 0
                    ],
                    dtype=np.float64,
                )
                fthr = frozen_thrs[var]
                ft_speaker_breakdown[spk][var][cond] = {
                    "n_real": int(r_sc.size),
                    "n_fake": int(f_sc.size),
                    "mean_real_score": round(float(r_sc.mean()), 4),
                    "mean_fake_score": round(float(f_sc.mean()), 4),
                    "real_drift_vs_clean": round(
                        float(r_sc.mean() - clean_r_sc.mean()), 4
                    ),
                    "frr_thr0_pct": round(float(np.mean(r_sc <= 0.0)) * 100.0, 2),
                    "far_thr0_pct": round(float(np.mean(f_sc > 0.0)) * 100.0, 2),
                    "frr_frozen_thr_pct": round(
                        float(np.mean(r_sc <= fthr)) * 100.0, 2
                    ),
                    "far_frozen_thr_pct": round(
                        float(np.mean(f_sc > fthr)) * 100.0, 2
                    ),
                }

    # 4. Acoustic correlation analysis: correlate speaker F0, high-band energy %, spectral centroid
    # with AASIST score drift & Urdu-W2V-BERT multihop FRR
    f0_arr = np.array([s["acoustics"]["f0_mean_hz"] for s in per_speaker_table])
    hi_arr = np.array(
        [
            s["acoustics"]["high_band_energy_pct_above_3400hz"]
            for s in per_speaker_table
        ]
    )
    cent_arr = np.array(
        [s["acoustics"]["spectral_centroid_hz"] for s in per_speaker_table]
    )

    aasist_tele_drift = np.array(
        [
            s["models"]["AASIST"]["telephony-opus16k"]["real_score_drift_vs_clean"]
            for s in per_speaker_table
        ]
    )
    aasist_mhop_drift = np.array(
        [
            s["models"]["AASIST"]["multihop-2x"]["real_score_drift_vs_clean"]
            for s in per_speaker_table
        ]
    )
    bert_mhop_frr = np.array(
        [
            s["models"]["Urdu-W2V-BERT-Finetuned"]["multihop-2x"]["frr_thr0_pct"]
            for s in per_speaker_table
        ]
    )
    bert_mhop_drift = np.array(
        [
            s["models"]["Urdu-W2V-BERT-Finetuned"]["multihop-2x"][
                "real_score_drift_vs_clean"
            ]
            for s in per_speaker_table
        ]
    )

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.std() < 1e-12 or b.std() < 1e-12:
            return 0.0
        return round(float(np.corrcoef(a, b)[0, 1]), 4)

    # Group by voice profile (Low-F0 vs Mid-F0 vs High-F0)
    profile_groups: Dict[str, Dict[str, Any]] = {}
    for prof in [
        "Low-F0 (Male / Low-Pitch)",
        "Mid-F0 (Tenor / Mid-Pitch)",
        "High-F0 (Female / High-Pitch)",
    ]:
        sub = [
            s
            for s in per_speaker_table
            if s["acoustics"].get("voice_profile") == prof
        ]
        if not sub:
            continue
        profile_groups[prof] = {
            "speakers": [s["speaker"] for s in sub],
            "count": len(sub),
            "mean_f0_hz": round(
                float(np.mean([s["acoustics"]["f0_mean_hz"] for s in sub])), 2
            ),
            "mean_high_band_energy_pct": round(
                float(
                    np.mean(
                        [
                            s["acoustics"]["high_band_energy_pct_above_3400hz"]
                            for s in sub
                        ]
                    )
                ),
                3,
            ),
            "aasist_clean_frr_thr0_pct": round(
                float(
                    np.mean(
                        [
                            s["models"]["AASIST"]["clean"]["frr_thr0_pct"]
                            for s in sub
                        ]
                    )
                ),
                2,
            ),
            "aasist_multihop_frr_thr0_pct": round(
                float(
                    np.mean(
                        [
                            s["models"]["AASIST"]["multihop-2x"]["frr_thr0_pct"]
                            for s in sub
                        ]
                    )
                ),
                2,
            ),
            "aasist_telephony_frr_thr0_pct": round(
                float(
                    np.mean(
                        [
                            s["models"]["AASIST"]["telephony-opus16k"]["frr_thr0_pct"]
                            for s in sub
                        ]
                    )
                ),
                2,
            ),
            "aasist_telephony_real_drift": round(
                float(
                    np.mean(
                        [
                            s["models"]["AASIST"]["telephony-opus16k"][
                                "real_score_drift_vs_clean"
                            ]
                            for s in sub
                        ]
                    )
                ),
                4,
            ),
            "urdu_w2v_bert_clean_frr_thr0_pct": round(
                float(
                    np.mean(
                        [
                            s["models"]["Urdu-W2V-BERT-Finetuned"]["clean"][
                                "frr_thr0_pct"
                            ]
                            for s in sub
                        ]
                    )
                ),
                2,
            ),
            "urdu_w2v_bert_multihop_frr_thr0_pct": round(
                float(
                    np.mean(
                        [
                            s["models"]["Urdu-W2V-BERT-Finetuned"]["multihop-2x"][
                                "frr_thr0_pct"
                            ]
                            for s in sub
                        ]
                    )
                ),
                2,
            ),
            "urdu_w2v_bert_telephony_frr_thr0_pct": round(
                float(
                    np.mean(
                        [
                            s["models"]["Urdu-W2V-BERT-Finetuned"][
                                "telephony-opus16k"
                            ]["frr_thr0_pct"]
                            for s in sub
                        ]
                    )
                ),
                2,
            ),
        }

    acoustic_correlations = {
        "corr_f0_vs_aasist_telephony_real_drift": _safe_corr(f0_arr, aasist_tele_drift),
        "corr_highband_energy_vs_aasist_telephony_real_drift": _safe_corr(
            hi_arr, aasist_tele_drift
        ),
        "corr_spectral_centroid_vs_aasist_telephony_real_drift": _safe_corr(
            cent_arr, aasist_tele_drift
        ),
        "corr_f0_vs_aasist_multihop_real_drift": _safe_corr(f0_arr, aasist_mhop_drift),
        "corr_highband_energy_vs_urdu_w2v_bert_multihop_frr": _safe_corr(
            hi_arr, bert_mhop_frr
        ),
        "corr_f0_vs_urdu_w2v_bert_multihop_drift": _safe_corr(f0_arr, bert_mhop_drift),
    }

    return {
        "per_speaker_table": per_speaker_table,
        "finetune_heldout_speaker_breakdown": ft_speaker_breakdown,
        "voice_profile_group_summary": profile_groups,
        "acoustic_correlations": acoustic_correlations,
    }


# ----------------------------------------------------------------------------
# CSV Export & Console Summary
# ----------------------------------------------------------------------------
CSV_COLUMNS = [
    "row_type",
    "track",
    "generator",
    "generator_display",
    "paradigm",
    "model",
    "condition",
    "num_real",
    "num_fake",
    "raw_eer_pct",
    "calibrated_eer_pct",
    "far_at_gen_eer_pct",
    "far_at_track_eer_pct",
    "far_at_frr_5pct",
    "calibrated_far_at_frr_5pct",
    "far_at_clean_frozen_frr_5pct",
    "frr_at_clean_frozen_frr_5pct",
    "far_at_thr0_pct",
    "frr_at_thr0_pct",
    "frr_at_far_5pct",
    "calibrated_frr_at_far_5pct",
    "mean_bonafide_score",
    "mean_spoof_score",
    "mean_bonafide_score_drift_vs_clean",
    "mean_spoof_score_drift_vs_clean",
    "score_polarity_ok",
    "eer_reduction_vs_best_single_pct_pts",
    "frr_at_far5_reduction_vs_best_single_pct_pts",
]


def write_combined_csv(
    gen_rows: List[Dict[str, Any]],
    ens_rows: List[Dict[str, Any]],
    speaker_data: Dict[str, Any],
    path: Path,
) -> None:
    speaker_rows: List[Dict[str, Any]] = []
    for s in speaker_data["per_speaker_table"]:
        spk = s["speaker"]
        ac = s["acoustics"]
        for m, mconds in s["models"].items():
            for cond, vals in mconds.items():
                speaker_rows.append(
                    {
                        "row_type": "speaker_analysis",
                        "track": "urdu",
                        "generator": spk,
                        "generator_display": f"{spk} ({ac.get('voice_profile', '')}, F0={ac.get('f0_mean_hz', 0)}Hz)",
                        "paradigm": f"HiBand>{3.4}kHz={ac.get('high_band_energy_pct_above_3400hz', 0)}%",
                        "model": m,
                        "condition": cond,
                        "num_real": s["n_real_bench"],
                        "num_fake": s["n_fake_bench"],
                        "far_at_track_eer_pct": vals["far_at_clean_eer_thr_pct"],
                        "far_at_thr0_pct": vals["far_thr0_pct"],
                        "frr_at_thr0_pct": vals["frr_thr0_pct"],
                        "mean_bonafide_score": vals["mean_real_score"],
                        "mean_spoof_score": vals["mean_fake_score"],
                        "mean_bonafide_score_drift_vs_clean": vals[
                            "real_score_drift_vs_clean"
                        ],
                        "mean_spoof_score_drift_vs_clean": vals[
                            "fake_score_drift_vs_clean"
                        ],
                    }
                )

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in gen_rows + ens_rows + speaker_rows:
            w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})


def main() -> None:
    print("=" * 88)
    print("  ANALYZING GENERATOR VULNERABILITY, HYBRID ENSEMBLING & SPEAKER VARIANCE (CPU)")
    print("=" * 88)

    with open(SOTA_JSON, "r") as f:
        sota_data = json.load(f)
    with open(FINETUNE_JSON, "r") as f:
        finetune_data = json.load(f)

    print(
        f"[load] SOTA sample records: {len(sota_data['sample_records'])} | "
        f"Fine-tune sample records: {len(finetune_data['sample_records'])}"
    )

    gen_rows, gen_extra = analyze_generator_vulnerability(sota_data, finetune_data)
    print(f"[part 1] Computed {len(gen_rows)} (Model x Condition x Generator) rows (6x7x4 = 168).")

    ens_rows, ens_extra = analyze_hybrid_ensembles(sota_data, finetune_data)
    print(f"[part 2] Computed {len(ens_rows)} Hybrid Ensemble rows across 7 conditions x 2 tracks.")

    speaker_data = analyze_speaker_variance(sota_data, finetune_data)
    print(
        f"[part 3] Analyzed {len(speaker_data['per_speaker_table'])} CSALT Urdu speakers "
        f"(Speaker_01..Speaker_17) with acoustic profiles."
    )

    write_combined_csv(gen_rows, ens_rows, speaker_data, OUT_CSV)

    payload = {
        "experiment": (
            "Per-Generator x Per-Codec Vulnerability Matrix, Multi-Model Score Calibration "
            "& Hybrid Ensembling, and Speaker-Level Variance Analysis"
        ),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_files": {
            "sota_json": str(SOTA_JSON),
            "finetune_json": str(FINETUNE_JSON),
        },
        "part1_generator_vulnerability_matrix": {
            "matrix_6models_x_7conditions_x_4generators": gen_rows,
            **gen_extra,
        },
        "part2_hybrid_ensemble_and_calibration": {
            "ensemble_results": ens_rows,
            **ens_extra,
        },
        "part3_speaker_level_variance": speaker_data,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[saved] JSON -> {OUT_JSON}")
    print(f"[saved] CSV  -> {OUT_CSV}")

    # Print key headline tables to stdout for verification
    print("\n" + "=" * 88)
    print("  SUMMARY 1: PER-GENERATOR RAW (CAL) EER (%) UNDER CLEAN -> MULTIHOP-2X -> TELEPHONY")
    print("=" * 88)
    for gen_id, gmeta in GENERATOR_META.items():
        print(f"\n--- Generator: {gmeta['display_name']} [{gmeta['paradigm']}] ---")
        print(
            f"{'Model':<26} | {'clean EER (FAR@FRR5)':<22} | {'multihop-2x EER (FAR@FRR5)':<26} | {'telephony EER (FAR@FRR5)':<24} | {'Spoof Drift (mhop/tele)'}"
        )
        print("-" * 125)
        for m in ALL_MODELS:
            r_c = next(
                r
                for r in gen_rows
                if r["generator"] == gen_id
                and r["model"] == m
                and r["condition"] == "clean"
            )
            r_m = next(
                r
                for r in gen_rows
                if r["generator"] == gen_id
                and r["model"] == m
                and r["condition"] == "multihop-2x"
            )
            r_t = next(
                r
                for r in gen_rows
                if r["generator"] == gen_id
                and r["model"] == m
                and r["condition"] == "telephony-opus16k"
            )
            print(
                f"{m:<26} | "
                f"{r_c['raw_eer_pct']:5.1f}({r_c['calibrated_eer_pct']:4.1f})% [{r_c['far_at_frr_5pct']:5.1f}%] | "
                f"{r_m['raw_eer_pct']:5.1f}({r_m['calibrated_eer_pct']:4.1f})% [{r_m['far_at_frr_5pct']:5.1f}%] | "
                f"{r_t['raw_eer_pct']:5.1f}({r_t['calibrated_eer_pct']:4.1f})% [{r_t['far_at_frr_5pct']:5.1f}%] | "
                f"{r_m['mean_spoof_score_drift_vs_clean']:+6.2f} / {r_t['mean_spoof_score_drift_vs_clean']:+6.2f}"
            )

    print("\n" + "=" * 88)
    print("  SUMMARY 2: HYBRID ENSEMBLE PERFORMANCE ACROSS CONDITIONS (EER % / FRR@FAR=5% %)")
    print("=" * 88)
    for track in ("urdu", "hindi"):
        print(f"\n--- Track: {track.upper()} ---")
        for ecfg_id in [
            "E1_ZS_Graph_XLSR_ZScore",
            "E3_Platt_Graph_XLSR",
            "E4_AASIST_UrduW2VBERT_ZScore",
            "E5_TriModal_Platt_LogOdds",
        ]:
            erows = [
                r
                for r in ens_rows
                if r["track"] == track and r["ensemble_id"] == ecfg_id
            ]
            line = f"{ecfg_id:<30}: " + " | ".join(
                f"{r['condition']}: {r['raw_eer_pct']:.1f}% (FRR5={r['frr_at_far_5pct']:.1f}%)"
                for r in erows
                if r["condition"] in ["clean", "opus-12k", "multihop-2x", "telephony-opus16k"]
            )
            print(line)

    print("\n" + "=" * 88)
    print("  SUMMARY 3: SPEAKER VOICE PROFILE GROUPS & ACOUSTIC CORRELATIONS (CSALT URDU)")
    print("=" * 88)
    for prof, pdata in speaker_data["voice_profile_group_summary"].items():
        print(f"  {prof:<32}: n={pdata['count']} F0={pdata['mean_f0_hz']}Hz HiBand={pdata['mean_high_band_energy_pct']}% | "
              f"AASIST FRR(clean->mhop->tele)={pdata['aasist_clean_frr_thr0_pct']}%->{pdata['aasist_multihop_frr_thr0_pct']}%->{pdata['aasist_telephony_frr_thr0_pct']}% | "
              f"W2V-BERT mhop FRR={pdata['urdu_w2v_bert_multihop_frr_thr0_pct']}%")
    print("  Correlations:", speaker_data["acoustic_correlations"])


if __name__ == "__main__":
    main()
