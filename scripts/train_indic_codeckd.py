#!/usr/bin/env python
"""Bilingual Teacher-Student Knowledge Distillation & Paired Codec-Consistency Training (Indic-CodecKD).

Addresses the two core bottlenecks identified in EXPERIMENT_REPORT.md:
1. Cross-lingual & cross-domain failure of lightweight AASIST-L (85K) / AASIST (298K) on Hindi & Urdu.
2. Asymmetric Real-Voice Score Drift under WhatsApp/Telegram compression & 2-hop forwarding, where
   genuine human voice scores drop by ~2 logits under lossy transcoding while fake scores stay flat,
   causing frozen-threshold False Rejection Rate (FRR) to spike in deployment.

Method (Indic-CodecKD):
- Bilingual Training Set (240 clean clips x 7 conditions = 1,680 waveforms):
    * 120 Urdu clips from CSALT Speakers 01-10 (60 Bonafide, 30 Spoofed_TTS, 30 Spoofed_Tacotron)
    * 120 Hindi clips from IndicVoices (60 Real) + IndicSynth (30 FreeVC-24, 30 XTTS-v2), strictly
      disjoint from the 100 Hindi evaluation benchmark clips.
- Bilingual Held-Out Test Set (160 clean clips x 7 conditions = 1,120 waveforms):
    * 60 Urdu clips from CSALT Held-Out Speakers 11-15 (30 Bonafide, 15 Spoofed_TTS, 15 Spoofed_Tacotron)
    * 100 Hindi benchmark clips (50 IndicVoices Real, 25 FreeVC-24, 25 XTTS-v2).
- 580M Teacher Pre-Extraction:
    * Pre-computes soft logits from `JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app`
      (Wav2Vec2-BERT 2.0, 580M params) on all 240 training clips.
- 4-Component Paired Codec-Invariance Objective (L_total):
    1. L_CE     : Dual-view supervised cross-entropy on (x_clean, y) and (x_codec, y).
    2. L_KD     : Temperature-scaled KL divergence matching student logits (clean & codec) to the
                  580M W2V-BERT teacher's soft distribution (T=2.0).
    3. L_embed  : Cosine embedding invariance 1 - cos(e_clean, e_codec) on the 160-D graph embedding.
    4. L_anchor : Asymmetric Bonafide Score-Anchor & Hard-Positive Margin Loss:
                  (s_codec - sg[s_clean])^2 + lambda_real * I[y==1] * max(0, sg[s_clean] - s_codec)^2
                  where s(z) = z_1 - z_0 is the continuous bonafide log-odds margin.

Ablation Variants Evaluated (7 models x 2 languages x 7 conditions = 98 rows):
  M0: AASIST-L-ZeroShot           (85K, original ASVspoof 2019 LA)
  M1: AASIST-L-Urdu-CleanFT       (85K, clean Urdu only — Munir et al. baseline)
  M2: AASIST-L-Bilingual-CleanFT  (85K, clean Urdu + Hindi, L_CE only)
  M3: AASIST-L-Bilingual-AugFT    (85K, 7-condition random mix, L_CE only)
  M4: AASIST-L-Bilingual-TeacherKD(85K, L_CE + L_KD from 580M W2V-BERT on 7-condition mix)
  M5: AASIST-L-Indic-CodecKD      (85K, Full Proposed: L_CE + L_KD + L_embed + L_anchor)
  M6: AASIST-Indic-CodecKD        (298K, Full Proposed on full AASIST backbone)
"""

from __future__ import annotations

import csv
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from aasist.config import AASIST_CONFIG, AASIST_L_CONFIG
from aasist.model import AASIST
from aasist.predictor import pad_or_trim
from aasist.transcoder import transcode_condition
from finetune_aasist_indic import load_finetune_split, load_tensor
from run_sota_experiments import (
    ALL_CONDITIONS,
    CACHE_ROOT,
    CLIP_LEN,
    INDICSYNTH_FILES,
    INDICSYNTH_REPO,
    INDICVOICES_FILE,
    INDICVOICES_REPO,
    TARGET_SR,
    Sample,
    _decode_audio_bytes,
    _find_audio_column,
    evaluate_scores,
    load_hindi_track,
    write_clean_cache,
)

CODEC_CONDITIONS = [c for c in ALL_CONDITIONS if c != "clean"]
TEACHER_REPO = "JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app"
TEACHER_CACHE_PATH = CACHE_ROOT / "teacher_w2vbert_bilingual_logits.json"


# ----------------------------------------------------------------------------
# 1. Disjoint Hindi Training Split Loader
# ----------------------------------------------------------------------------
def load_disjoint_hindi_train(
    test_hindi_samples: Sequence[Sample],
    n_real: int = 60,
    n_fake_per_gen: int = 30,
    seed: int = 2026,
) -> List[Sample]:
    """Extract 120 Hindi training clips strictly disjoint from `test_hindi_samples`."""
    used_ids = {s.sample_id for s in test_hindi_samples}
    clean_dir = CACHE_ROOT / "clean" / "hindi"
    min_samples = int(4.6 * TARGET_SR)
    train_samples: List[Sample] = []

    # ---- Real Hindi (IndicVoices) ----
    real_pq = hf_hub_download(
        repo_id=INDICVOICES_REPO, filename=INDICVOICES_FILE, repo_type="dataset"
    )
    real_audio_col = _find_audio_column(Path(real_pq))
    real_cols = [real_audio_col]
    real_has_dur = "duration" in pq.read_schema(str(real_pq)).names
    if real_has_dur:
        real_cols.append("duration")
    real_table = pq.read_table(real_pq, columns=real_cols)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(real_table))
    for i in tqdm(order, desc="Hindi Train Real (IndicVoices)"):
        if len(train_samples) >= n_real:
            break
        test_sid = f"IndicVoices_{int(i):06d}"
        train_sid = f"HITrain_IndicVoices_{int(i):06d}"
        if test_sid in used_ids or train_sid in used_ids:
            continue
        out = clean_dir / f"{train_sid}.wav"
        if not out.exists():
            if real_has_dur and (real_table["duration"][int(i)].as_py() or 0) < 4.6:
                continue
            item = real_table[real_audio_col][int(i)].as_py()
            raw = item.get("bytes") if isinstance(item, dict) else None
            dec = _decode_audio_bytes(raw)
            if dec is None:
                continue
            audio, sr = dec
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != TARGET_SR:
                import librosa

                audio = librosa.resample(
                    audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR
                )
            if audio.shape[0] < min_samples:
                continue
            write_clean_cache(audio, TARGET_SR, out)
        train_samples.append(
            Sample(
                sample_id=train_sid,
                track="hindi",
                label=1,
                subset="IndicVoices",
                clean_wav=out,
            )
        )

    # ---- Fake Hindi (IndicSynth: freevc24 + xtts_v2) ----
    rng_f = np.random.default_rng(seed + 99)
    for gen_name, shard_file in INDICSYNTH_FILES.items():
        fake_pq = hf_hub_download(
            repo_id=INDICSYNTH_REPO, filename=shard_file, repo_type="dataset"
        )
        fake_audio_col = _find_audio_column(Path(fake_pq))
        fake_table = pq.read_table(fake_pq, columns=[fake_audio_col])
        order_f = rng_f.permutation(len(fake_table))
        got = 0
        for i in tqdm(order_f, desc=f"Hindi Train Fake ({gen_name})"):
            if got >= n_fake_per_gen:
                break
            test_sid = f"IndicSynth_{int(i):06d}_{gen_name}"
            test_sid_alt = f"IndicSynth_{int(i):06d}"
            train_sid = f"HITrain_IndicSynth_{int(i):06d}_{gen_name}"
            if test_sid in used_ids or test_sid_alt in used_ids or train_sid in used_ids:
                continue
            out = clean_dir / f"{train_sid}.wav"
            if not out.exists():
                item = fake_table[fake_audio_col][int(i)].as_py()
                raw = item.get("bytes") if isinstance(item, dict) else None
                dec = _decode_audio_bytes(raw)
                if dec is None:
                    continue
                audio, sr = dec
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != TARGET_SR:
                    import librosa

                    audio = librosa.resample(
                        audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR
                    )
                if audio.shape[0] < min_samples:
                    continue
                write_clean_cache(audio, TARGET_SR, out)
            train_samples.append(
                Sample(
                    sample_id=train_sid,
                    track="hindi",
                    label=0,
                    subset="IndicSynth",
                    generator=gen_name,
                    clean_wav=out,
                )
            )
            got += 1

    print(
        f"[hindi-train] loaded {sum(1 for s in train_samples if s.label==1)} real / "
        f"{sum(1 for s in train_samples if s.label==0)} fake (strictly disjoint from test)"
    )
    return train_samples


def ensure_all_conditions_transcoded(
    samples: Sequence[Sample], conditions: Sequence[str] = ALL_CONDITIONS
) -> None:
    """Pre-transcode any missing (sample, condition) WAV files in parallel."""
    jobs: List[Tuple[str, Path, Path]] = []
    for cond in conditions:
        if cond == "clean":
            continue
        for s in samples:
            dst = s.cond_wav(cond)
            if not dst.exists():
                jobs.append((cond, s.clean_wav, dst))
    if not jobs:
        return

    def _run(job: Tuple[str, Path, Path]) -> Path:
        cond, src, dst = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        return transcode_condition(src, cond, output_path=dst)

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for _ in tqdm(
            as_completed(futs),
            total=len(futs),
            desc=f"Transcoding {len(jobs)} cached WAVs",
        ):
            pass


# ----------------------------------------------------------------------------
# 2. Pre-Extract 580M Teacher Logits (Urdu-W2V-BERT-Finetuned)
# ----------------------------------------------------------------------------
@torch.no_grad()
def get_or_compute_teacher_logits(
    train_samples: Sequence[Sample], device: str = "cuda"
) -> Dict[str, List[float]]:
    """Return {sample_id: [spoof_logit, bonafide_logit]} from the 580M W2V-BERT teacher.

    Note: As empirically verified in EXPERIMENT_REPORT.md §1.3, for
    `JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app`, raw output
    index 0 is bonafide (real) and index 1 is spoof (fake). We reorder them to
    the standard ASVspoof convention `[spoof_logit, bonafide_logit]` so index 1
    is always bonafide.
    """
    cache: Dict[str, List[float]] = {}
    if TEACHER_CACHE_PATH.exists():
        with open(TEACHER_CACHE_PATH, "r") as f:
            cache = json.load(f)

    missing = [s for s in train_samples if s.sample_id not in cache]
    if not missing:
        print(f"[teacher] Loaded all {len(train_samples)} teacher logits from cache.")
        return cache

    print(f"[teacher] Computing 580M W2V-BERT logits for {len(missing)} samples...")
    fe = AutoFeatureExtractor.from_pretrained(TEACHER_REPO)
    teacher = AutoModelForAudioClassification.from_pretrained(TEACHER_REPO).to(device).eval()

    batch_size = 16
    for i in tqdm(range(0, len(missing), batch_size), desc="Teacher W2V-BERT inference"):
        batch_samples = missing[i : i + batch_size]
        wavs = [load_tensor(s.clean_wav).numpy() for s in batch_samples]
        inputs = fe(
            wavs,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = teacher(**inputs).logits.float().cpu().numpy()
        # In Urdu-W2V-BERT, col 0 = bonafide (real), col 1 = spoof (fake).
        # Map to ASVspoof convention: [spoof_logit (col 1), bonafide_logit (col 0)]
        for s, row in zip(batch_samples, out):
            cache[s.sample_id] = [float(row[1]), float(row[0])]

    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    TEACHER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEACHER_CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)
    return cache


# ----------------------------------------------------------------------------
# 3. Pre-loaded Tensor Dataset for Ultra-Fast GPU Training
# ----------------------------------------------------------------------------
class PreloadedMultiCodecBank:
    """Holds clean + 6 codec-distorted waveforms in RAM for instant batching."""

    def __init__(
        self,
        samples: Sequence[Sample],
        teacher_logits_map: Dict[str, List[float]],
    ):
        self.samples = list(samples)
        self.n = len(self.samples)
        self.labels = torch.tensor([s.label for s in self.samples], dtype=torch.long)
        self.is_hindi = torch.tensor(
            [1 if s.track == "hindi" else 0 for s in self.samples], dtype=torch.long
        )
        self.teacher_logits = torch.tensor(
            [teacher_logits_map[s.sample_id] for s in self.samples], dtype=torch.float32
        )
        self.wavs_by_cond: Dict[str, List[torch.Tensor]] = {}
        for cond in ALL_CONDITIONS:
            self.wavs_by_cond[cond] = [load_tensor(s.cond_wav(cond)) for s in self.samples]


# ----------------------------------------------------------------------------
# 4. Training Engine Supporting All Ablation Modes
# ----------------------------------------------------------------------------
def train_student_model(
    model: AASIST,
    bank: PreloadedMultiCodecBank,
    mode: str,
    epochs: int = 14,
    lr: float = 1.5e-4,
    batch_size: int = 8,
    device: str = "cuda",
    seed: int = 42,
    kd_temp: float = 2.0,
    alpha_kd: float = 0.5,
    beta_embed: float = 0.35,
    gamma_anchor: float = 0.25,
    lambda_real_hinge: float = 0.50,
) -> Dict[str, Any]:
    """Train AASIST / AASIST-L under one of the experimental modes:

    Modes:
      - 'clean_ce'     : Clean waveforms only, standard Cross-Entropy.
      - 'aug_ce'       : Random condition from ALL_CONDITIONS, standard Cross-Entropy.
      - 'teacher_kd'   : Random condition, Cross-Entropy + Teacher KL Distillation.
      - 'indic_codeckd': Paired (x_clean, x_codec) forward pass with:
                         L_CE + alpha*L_KD + beta*L_embed + gamma*L_anchor.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device).train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ce_fn = nn.CrossEntropyLoss()
    kl_fn = nn.KLDivLoss(reduction="batchmean")

    history: List[Dict[str, float]] = []

    for epoch in range(epochs):
        order = rng.permutation(bank.n)
        ep_loss = 0.0
        ep_ce = 0.0
        ep_kd = 0.0
        ep_emb = 0.0
        ep_anc = 0.0
        n_batches = 0

        for i in range(0, bank.n, batch_size):
            idx = order[i : i + batch_size]
            y = bank.labels[idx].to(device)
            t_logits = bank.teacher_logits[idx].to(device)

            if mode == "clean_ce":
                x_clean = torch.stack([bank.wavs_by_cond["clean"][int(j)] for j in idx]).to(device)
                _, logits_clean = model(x_clean)
                loss = ce_fn(logits_clean, y)
                ep_ce += loss.item()

            elif mode in ("aug_ce", "teacher_kd"):
                batch_x = []
                for j in idx:
                    if rng.random() < 0.25:
                        c = "clean"
                    else:
                        c = CODEC_CONDITIONS[int(rng.integers(0, len(CODEC_CONDITIONS)))]
                    batch_x.append(bank.wavs_by_cond[c][int(j)])
                x = torch.stack(batch_x).to(device)
                _, logits = model(x)
                loss_ce = ce_fn(logits, y)
                ep_ce += loss_ce.item()

                if mode == "teacher_kd":
                    p_teacher = F.softmax(t_logits / kd_temp, dim=1)
                    log_p_student = F.log_softmax(logits / kd_temp, dim=1)
                    loss_kd = (kd_temp ** 2) * kl_fn(log_p_student, p_teacher)
                    loss = (1.0 - alpha_kd) * loss_ce + alpha_kd * loss_kd
                    ep_kd += loss_kd.item()
                else:
                    loss = loss_ce

            elif mode == "indic_codeckd":
                # Paired clean + distorted forward pass
                x_clean = torch.stack([bank.wavs_by_cond["clean"][int(j)] for j in idx]).to(device)
                batch_codec = []
                for j in idx:
                    c = CODEC_CONDITIONS[int(rng.integers(0, len(CODEC_CONDITIONS)))]
                    batch_codec.append(bank.wavs_by_cond[c][int(j)])
                x_codec = torch.stack(batch_codec).to(device)

                emb_clean, logits_clean = model(x_clean)
                emb_codec, logits_codec = model(x_codec)

                # 1. Dual-view Supervised CE
                loss_ce = 0.5 * (ce_fn(logits_clean, y) + ce_fn(logits_codec, y))

                # 2. Teacher-Student KD on both views
                p_teacher = F.softmax(t_logits / kd_temp, dim=1)
                loss_kd = 0.5 * (kd_temp ** 2) * (
                    kl_fn(F.log_softmax(logits_clean / kd_temp, dim=1), p_teacher)
                    + kl_fn(F.log_softmax(logits_codec / kd_temp, dim=1), p_teacher)
                )

                # 3. Latent Graph Embedding Codec-Invariance (Cosine alignment)
                emb_clean_norm = F.normalize(emb_clean, p=2, dim=1)
                emb_codec_norm = F.normalize(emb_codec, p=2, dim=1)
                loss_emb = (1.0 - (emb_clean_norm * emb_codec_norm).sum(dim=1)).mean()

                # 4. Asymmetric Bonafide Score-Anchor & Hard-Positive Margin Loss
                # s = logit[1] - logit[0] (bonafide log-odds margin)
                s_clean = logits_clean[:, 1] - logits_clean[:, 0]
                s_codec = logits_codec[:, 1] - logits_codec[:, 0]
                s_clean_sg = s_clean.detach()

                # Consistency of score across codec + one-sided penalty if real voice score drops
                score_mse = F.smooth_l1_loss(s_codec, s_clean_sg)
                real_mask = (y == 1).float()
                real_drop = F.relu(s_clean_sg - s_codec)
                # Also anchor compressed real voices above a positive safety margin (+2.5)
                real_floor = F.relu(2.5 - s_codec)
                loss_anchor = score_mse + lambda_real_hinge * (
                    (real_mask * (real_drop ** 2 + 0.5 * (real_floor ** 2))).sum()
                    / (real_mask.sum() + 1e-6)
                )

                loss = (
                    loss_ce
                    + alpha_kd * loss_kd
                    + beta_embed * loss_emb
                    + gamma_anchor * loss_anchor
                )
                ep_ce += loss_ce.item()
                ep_kd += loss_kd.item()
                ep_emb += loss_emb.item()
                ep_anc += loss_anchor.item()
            else:
                raise ValueError(f"Unknown training mode: {mode}")

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

            ep_loss += loss.item()
            n_batches += 1

        scheduler.step()
        history.append(
            {
                "epoch": epoch + 1,
                "loss": ep_loss / n_batches,
                "ce": ep_ce / n_batches,
                "kd": ep_kd / n_batches,
                "embed": ep_emb / n_batches,
                "anchor": ep_anc / n_batches,
            }
        )

    model.eval()
    return {"history": history}


# ----------------------------------------------------------------------------
# 5. Unified Evaluation Across Both Tracks & All 7 Conditions
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_student_across_tracks(
    model_id: str,
    model_label: str,
    model: AASIST,
    test_tracks: Dict[str, List[Sample]],
    device: str = "cuda",
    target_clean_frr: float = 0.05,
) -> List[Dict[str, Any]]:
    """Evaluate `model` on each language track across all 7 conditions.

    Computes rank metrics (raw EER, calibrated EER, FRR@FAR5%), default
    threshold-0 metrics, frozen clean-calibrated threshold metrics (where the
    threshold is calibrated at 5% FRR on clean audio for that track and frozen
    across all 6 compressed conditions), and real/fake score drift relative to
    clean audio.
    """
    model.eval()
    all_rows: List[Dict[str, Any]] = []
    n_params = sum(p.numel() for p in model.parameters())

    for track_name, samples in test_tracks.items():
        labels = np.array([s.label for s in samples])
        scores_by_cond: Dict[str, np.ndarray] = {}

        for cond in ALL_CONDITIONS:
            wav_paths = [s.cond_wav(cond) for s in samples]
            scores_list: List[float] = []
            for i in range(0, len(wav_paths), 32):
                batch_paths = wav_paths[i : i + 32]
                x = torch.stack([load_tensor(p) for p in batch_paths]).to(device)
                _, logits = model(x)
                diff = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
                scores_list.extend(diff.tolist())
            scores_by_cond[cond] = np.asarray(scores_list, dtype=np.float64)

        # Calibrate frozen threshold on clean real scores (5% clean FRR)
        real_clean_scores = scores_by_cond["clean"][labels == 1]
        fake_clean_scores = scores_by_cond["clean"][labels == 0]
        frozen_thr = float(np.quantile(real_clean_scores, target_clean_frr))
        mean_real_clean = float(np.mean(real_clean_scores))
        mean_fake_clean = float(np.mean(fake_clean_scores))

        for cond in ALL_CONDITIONS:
            sc = scores_by_cond[cond]
            real_sc = sc[labels == 1]
            fake_sc = sc[labels == 0]
            m = evaluate_scores(real_sc, fake_sc)

            frozen_frr = float(np.mean(real_sc <= frozen_thr)) * 100.0
            frozen_far = float(np.mean(fake_sc > frozen_thr)) * 100.0
            real_drift = float(np.mean(real_sc)) - mean_real_clean
            fake_drift = float(np.mean(fake_sc)) - mean_fake_clean

            row = {
                "model_id": model_id,
                "model_name": model_label,
                "params": n_params,
                "track": track_name,
                "condition": cond,
                "num_real": int(np.sum(labels == 1)),
                "num_fake": int(np.sum(labels == 0)),
                "raw_eer_pct": round(m["raw_eer_pct"], 2),
                "calibrated_eer_pct": round(m["calibrated_eer_pct"], 2),
                "frr_at_far_5pct": round(m["frr_at_far_5pct"], 2),
                "fixed_thr_frr_pct": round(m["fixed_thr_frr_pct"], 2),
                "fixed_thr_far_pct": round(m["fixed_thr_far_pct"], 2),
                "accuracy_pct": round(m["accuracy_pct"], 2),
                "frozen_thr": round(frozen_thr, 4),
                "frozen_thr_frr_pct": round(frozen_frr, 2),
                "frozen_thr_far_pct": round(frozen_far, 2),
                "mean_bonafide_score": round(m["mean_bonafide_score"], 4),
                "mean_spoof_score": round(m["mean_spoof_score"], 4),
                "real_score_drift_vs_clean": round(real_drift, 4),
                "fake_score_drift_vs_clean": round(fake_drift, 4),
            }
            all_rows.append(row)

    return all_rows


def fresh_model(arch: str, device: str) -> AASIST:
    if arch == "AASIST-L":
        cfg = AASIST_L_CONFIG
        w_path = PROJECT_ROOT / "models" / "weights" / "AASIST-L.pth"
    elif arch == "AASIST":
        cfg = AASIST_CONFIG
        w_path = PROJECT_ROOT / "models" / "weights" / "AASIST.pth"
    else:
        raise ValueError(f"Unknown arch: {arch}")
    m = AASIST(cfg).to(device)
    sd = torch.load(w_path, map_location=device, weights_only=True)
    m.load_state_dict(sd)
    m.eval()
    return m


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 78)
    print("  INDIC-CODECKD: BILINGUAL TEACHER-STUDENT DISTILLATION & CODEC-CONSISTENCY")
    print(f"  Device: {device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'})")
    print("=" * 78)

    # 1. Load speaker-disjoint Urdu Train (120) & Test (60)
    urdu_train, urdu_test = load_finetune_split()

    # 2. Load Hindi Benchmark Test (100) & Disjoint Hindi Train (120)
    hindi_test, _ = load_hindi_track(n_per_class=50, seed=42)
    hindi_train = load_disjoint_hindi_train(
        test_hindi_samples=hindi_test, n_real=60, n_fake_per_gen=30, seed=2026
    )

    bilingual_train = urdu_train + hindi_train
    test_tracks = {
        "urdu_heldout": urdu_test,
        "hindi_disjoint": hindi_test,
    }

    # 3. Ensure all 7 conditions exist for every train & test sample
    print("\n[*] Verifying 7-condition transcode cache for all train & test samples...")
    ensure_all_conditions_transcoded(bilingual_train, ALL_CONDITIONS)
    ensure_all_conditions_transcoded(urdu_test, ALL_CONDITIONS)
    ensure_all_conditions_transcoded(hindi_test, ALL_CONDITIONS)

    # 4. Pre-compute 580M W2V-BERT teacher logits on all 240 bilingual training clips
    teacher_logits_map = get_or_compute_teacher_logits(bilingual_train, device=device)

    # 5. Build RAM waveform banks
    print("\n[*] Pre-loading waveform banks into memory for fast training...")
    urdu_only_bank = PreloadedMultiCodecBank(urdu_train, teacher_logits_map)
    bilingual_bank = PreloadedMultiCodecBank(bilingual_train, teacher_logits_map)

    all_rows: List[Dict[str, Any]] = []
    train_logs: Dict[str, Any] = {}
    weights_dir = PROJECT_ROOT / "models" / "weights"

    # ---- M0: AASIST-L Zero-Shot ----
    print("\n[M0] Evaluating AASIST-L-ZeroShot (85K params, ASVspoof 2019 LA)...")
    m0 = fresh_model("AASIST-L", device)
    all_rows.extend(
        evaluate_student_across_tracks("M0", "AASIST-L-ZeroShot", m0, test_tracks, device)
    )
    del m0
    torch.cuda.empty_cache()

    # ---- M1: AASIST-L Urdu-Only Clean Fine-Tuned (Munir et al. setup) ----
    print("\n[M1] Training AASIST-L-Urdu-CleanFT (85K params, Clean Urdu only)...")
    m1 = fresh_model("AASIST-L", device)
    train_logs["M1"] = train_student_model(
        m1, urdu_only_bank, mode="clean_ce", epochs=14, lr=1.5e-4, device=device, seed=42
    )
    all_rows.extend(
        evaluate_student_across_tracks("M1", "AASIST-L-Urdu-CleanFT", m1, test_tracks, device)
    )
    del m1
    torch.cuda.empty_cache()

    # ---- M2: AASIST-L Bilingual Clean Fine-Tuned ----
    print("\n[M2] Training AASIST-L-Bilingual-CleanFT (85K params, Clean Urdu + Hindi)...")
    m2 = fresh_model("AASIST-L", device)
    train_logs["M2"] = train_student_model(
        m2, bilingual_bank, mode="clean_ce", epochs=14, lr=1.5e-4, device=device, seed=42
    )
    torch.save(m2.state_dict(), weights_dir / "AASIST-L-bilingual-clean.pth")
    all_rows.extend(
        evaluate_student_across_tracks("M2", "AASIST-L-Bilingual-CleanFT", m2, test_tracks, device)
    )
    del m2
    torch.cuda.empty_cache()

    # ---- M3: AASIST-L Bilingual Codec-Augmented Fine-Tuned ----
    print("\n[M3] Training AASIST-L-Bilingual-AugFT (85K params, 7-Codec Random Mix CE)...")
    m3 = fresh_model("AASIST-L", device)
    train_logs["M3"] = train_student_model(
        m3, bilingual_bank, mode="aug_ce", epochs=14, lr=1.5e-4, device=device, seed=42
    )
    torch.save(m3.state_dict(), weights_dir / "AASIST-L-bilingual-aug.pth")
    all_rows.extend(
        evaluate_student_across_tracks("M3", "AASIST-L-Bilingual-AugFT", m3, test_tracks, device)
    )
    del m3
    torch.cuda.empty_cache()

    # ---- M4: AASIST-L Bilingual Teacher-KD (580M W2V-BERT -> 85K AASIST-L) ----
    print("\n[M4] Training AASIST-L-Bilingual-TeacherKD (85K params, CE + W2V-BERT KD)...")
    m4 = fresh_model("AASIST-L", device)
    train_logs["M4"] = train_student_model(
        m4, bilingual_bank, mode="teacher_kd", epochs=14, lr=1.5e-4, device=device, seed=42
    )
    torch.save(m4.state_dict(), weights_dir / "AASIST-L-indic-teacherkd.pth")
    all_rows.extend(
        evaluate_student_across_tracks(
            "M4", "AASIST-L-Bilingual-TeacherKD", m4, test_tracks, device
        )
    )
    del m4
    torch.cuda.empty_cache()

    # ---- M5: AASIST-L Indic-CodecKD (Full Proposed 85K On-Device Student) ----
    print(
        "\n[M5] Training AASIST-L-Indic-CodecKD (85K params, Full CE + KD + EmbedCons + BonafideAnchor)..."
    )
    m5 = fresh_model("AASIST-L", device)
    train_logs["M5"] = train_student_model(
        m5, bilingual_bank, mode="indic_codeckd", epochs=16, lr=1.5e-4, batch_size=8, device=device, seed=42
    )
    torch.save(m5.state_dict(), weights_dir / "AASIST-L-indic-codeckd.pth")
    all_rows.extend(
        evaluate_student_across_tracks("M5", "AASIST-L-Indic-CodecKD", m5, test_tracks, device)
    )
    del m5
    torch.cuda.empty_cache()

    # ---- M6: AASIST Indic-CodecKD (Full Proposed 298K Backbone Student) ----
    print(
        "\n[M6] Training AASIST-Indic-CodecKD (298K params, Full CE + KD + EmbedCons + BonafideAnchor)..."
    )
    m6 = fresh_model("AASIST", device)
    train_logs["M6"] = train_student_model(
        m6, bilingual_bank, mode="indic_codeckd", epochs=16, lr=1.5e-4, batch_size=8, device=device, seed=42
    )
    torch.save(m6.state_dict(), weights_dir / "AASIST-indic-codeckd.pth")
    all_rows.extend(
        evaluate_student_across_tracks("M6", "AASIST-Indic-CodecKD", m6, test_tracks, device)
    )
    del m6
    torch.cuda.empty_cache()

    # Save CSV and JSON
    csv_path = PROJECT_ROOT / "results_codeckd_ablation.csv"
    json_path = PROJECT_ROOT / "results_codeckd_ablation.json"

    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    with open(json_path, "w") as f:
        json.dump(
            {
                "experiment": "Indic-CodecKD Bilingual Teacher-Student Distillation & Codec-Consistency Ablation",
                "train_size": {
                    "urdu": len(urdu_train),
                    "hindi": len(hindi_train),
                    "total_clean": len(bilingual_train),
                    "total_waveforms_7cond": len(bilingual_train) * len(ALL_CONDITIONS),
                },
                "test_size": {
                    "urdu_heldout": len(urdu_test),
                    "hindi_disjoint": len(hindi_test),
                    "total_waveforms_7cond": (len(urdu_test) + len(hindi_test)) * len(ALL_CONDITIONS),
                },
                "results": all_rows,
                "train_logs": train_logs,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            indent=2,
        )

    # Print summary tables
    for track_name in ("urdu_heldout", "hindi_disjoint"):
        print("\n" + "=" * 118)
        print(
            f"  ABLATION SUMMARY ({track_name.upper()}) — Raw EER % (Frozen-Threshold FRR % / Real Score Drift in brackets)"
        )
        print("=" * 118)
        header = f"{'Model':<28} | " + " | ".join(f"{c:<17}" for c in ["clean", "opus-12k", "opus-16k", "multihop-2x", "telephony-opus16k"])
        print(header)
        print("-" * 118)
        for m_id in ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]:
            m_rows = {
                r["condition"]: r
                for r in all_rows
                if r["model_id"] == m_id and r["track"] == track_name
            }
            m_name = m_rows["clean"]["model_name"]
            cells = []
            for c in ["clean", "opus-12k", "opus-16k", "multihop-2x", "telephony-opus16k"]:
                r = m_rows[c]
                cells.append(
                    f"{r['raw_eer_pct']:4.1f}% ({r['frozen_thr_frr_pct']:4.1f}%/{r['real_score_drift_vs_clean']:+4.1f})"
                )
            print(f"{m_name:<28} | " + " | ".join(f"{cell:<17}" for cell in cells))
        print("=" * 118)

    print(f"\n[✓] Saved ablation results to {csv_path} and {json_path} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
