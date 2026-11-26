#!/usr/bin/env python
"""Unified multi-model, multi-codec benchmark for Indic audio deepfake detection.

Tracks
------
  Track 1 (matched-domain Urdu, Munir et al. ACL Findings 2024):
      CSALT/deepfake_detection_dataset_urdu
      Real = Bonafide/*.wav, Fake = Spoofed_TTS + Spoofed_Tacotron (same speakers).
  Track 2 (Hindi cross-corpus domain-mismatch probe):
      Real = ai4bharat/IndicVoices (spontaneous field recordings)
      Fake = vdivyasharma/IndicSynth (studio-clean XTTS/VITS/FreeVC synthetic),
      tracking the `Generative Model` column per sample.

Models (6)
----------
  AASIST                (models/weights/AASIST.pth,  ASVspoof2019LA)
  AASIST-L              (models/weights/AASIST-L.pth, ASVspoof2019LA)
  VoiceGuard-AASIST     (Anish5764/voiceguard-aasist -> voiceguard_aasist.pth)
  Wav2Vec2-XLSR-Deepfake (Gustking/wav2vec2-large-xlsr-deepfake-audio-classification)
  Wav2Vec2-Base-V2      (MelodyMachine/Deepfake-audio-detection-V2)
  Urdu-W2V-BERT-Finetuned (JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app)

Conditions (7)
--------------
  clean              16 kHz PCM
  opus-12k           WhatsApp low bitrate / weak network
  opus-16k           WhatsApp standard voice note
  opus-32k           Telegram HQ voice note
  aac-32k            iOS / Instagram / Messenger
  multihop-2x        forwarded voice note: Opus 16k -> Opus 12k
  telephony-opus16k  300-3400 Hz narrowband call + Opus 16k

Key optimisation: every (track, condition) is transcoded ONCE into
data_cache/cond/<track>/<condition>/, so all 6 models read the same cached
16 kHz WAV files instead of re-running ffmpeg per model.

Outputs: results_sota_indic.csv + results_sota_indic.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aasist.config import AASIST_CONFIG, AASIST_L_CONFIG
from aasist.metrics import compute_det_curve
from aasist.model import AASIST
from aasist.predictor import pad_or_trim
from aasist.transcoder import transcode_condition

# ----------------------------------------------------------------------------
# Global configuration
# ----------------------------------------------------------------------------
TARGET_SR = 16000
CLIP_LEN = 64600  # 4.04 s at 16 kHz; matches AASIST input length
CACHE_ROOT = PROJECT_ROOT / "data_cache"

CSALT_REPO = "CSALT/deepfake_detection_dataset_urdu"
INDICVOICES_REPO = "ai4bharat/IndicVoices"
INDICVOICES_FILE = "hindi/train-00000-of-00082.parquet"
INDICSYNTH_REPO = "vdivyasharma/IndicSynth"
# Hindi IndicSynth shards are generator-homogeneous: shards 0-54 = freevc24,
# shards 55-106 = xtts_v2 (verified via parquet metadata range-reads).
# We sample from one shard per generator to enable per-generator EER analysis.
INDICSYNTH_FILES = {
    "freevc24": "Hindi/train-00000-of-00107.parquet",
    "xtts_v2": "Hindi/train-00070-of-00107.parquet",
}
VOICEGUARD_REPO = "Anish5764/voiceguard-aasist"
VOICEGUARD_FILE = "voiceguard_aasist.pth"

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

GEN_COL_CANDIDATES = [
    "generative model",
    "generative_model",
    "gen_model",
    "generator",
    "tts_model",
    "synthesis_model",
    "source_model",
    "source",
]


# ----------------------------------------------------------------------------
# Data model
# ----------------------------------------------------------------------------
@dataclass
class Sample:
    sample_id: str
    track: str  # "urdu" | "hindi"
    label: int  # 1 = real/bonafide, 0 = fake/spoof
    subset: str  # dataset subset the file came from
    speaker: str = ""
    generator: str = ""  # IndicSynth `Generative Model` (fake samples only)
    clean_wav: Optional[Path] = None

    def cond_wav(self, condition: str) -> Path:
        if condition == "clean":
            return self.clean_wav
        d = CACHE_ROOT / "cond" / self.track / condition
        return d / self.clean_wav.name


def write_clean_cache(audio: np.ndarray, sr: int, out_path: Path) -> None:
    """Resample to 16 kHz mono, pad/trim to CLIP_LEN, write to the clean cache."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    audio = pad_or_trim(audio, max_len=CLIP_LEN)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio.astype(np.float32), TARGET_SR)


def spread_indices(n_total: int, n_pick: int) -> List[int]:
    """Deterministically pick n_pick evenly-spread indices from [0, n_total)."""
    if n_pick >= n_total:
        return list(range(n_total))
    idxs = np.linspace(0, n_total - 1, n_pick).round().astype(int)
    seen, out = set(), []
    for i in idxs:
        if i not in seen:
            seen.add(i)
            out.append(int(i))
    # fill any gaps (duplicates collapsed) with unused indices
    cand = [i for i in range(n_total) if i not in seen]
    while len(out) < n_pick and cand:
        out.append(cand.pop(0))
    return out


# ----------------------------------------------------------------------------
# Track 1: CSALT matched-domain Urdu
# ----------------------------------------------------------------------------
def load_csalt_track(
    n_real: int = 50,
    n_fake_per_type: int = 25,
    seed: int = 42,
    max_workers: int = 12,
) -> List[Sample]:
    """Download a speaker-spread subset of the CSALT Urdu dataset.

    The file listing is fetched once; selection is spread evenly over the
    sorted file list so all 17 speakers appear in both classes.
    """
    rng = np.random.default_rng(seed)
    api = HfApi()
    files = sorted(api.list_repo_files(CSALT_REPO, repo_type="dataset"))

    bonafide = [f for f in files if f.startswith("Bonafide/")]
    tts = [f for f in files if f.startswith("Spoofed_TTS/")]
    tacotron = [f for f in files if f.startswith("Spoofed_Tacotron/")]

    def pick(files: List[str], n: int) -> List[str]:
        idxs = spread_indices(len(files), n)
        # small seeded rotation so re-runs with different n still vary speakers
        rot = int(rng.integers(0, max(1, len(files))))
        return [files[(i + rot) % len(files)] for i in idxs]

    chosen = (
        [("Bonafide", f) for f in pick(bonafide, n_real)]
        + [("Spoofed_TTS", f) for f in pick(tts, n_fake_per_type)]
        + [("Spoofed_Tacotron", f) for f in pick(tacotron, n_fake_per_type)]
    )

    samples: List[Sample] = []

    def fetch(item: Tuple[str, str]) -> Sample:
        subset, repo_file = item
        local = hf_hub_download(
            repo_id=CSALT_REPO, filename=repo_file, repo_type="dataset"
        )
        seg = repo_file.split("/")
        speaker = next((s for s in seg if s.startswith("Speaker_")), "")
        label = 1 if subset == "Bonafide" else 0
        sid = f"{subset}_{speaker}_{Path(repo_file).stem}"
        clean_dir = CACHE_ROOT / "clean" / "urdu"
        out = clean_dir / f"{sid}.wav"
        if not out.exists():
            audio, sr = sf.read(str(local))
            write_clean_cache(audio, sr, out)
        return Sample(
            sample_id=sid,
            track="urdu",
            label=label,
            subset=subset,
            speaker=speaker,
            clean_wav=out,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fetch, item) for item in chosen]
        for fu in tqdm(as_completed(futs), total=len(futs), desc="CSALT Urdu download"):
            samples.append(fu.result())

    samples.sort(key=lambda s: s.sample_id)
    n_r = sum(1 for s in samples if s.label == 1)
    n_f = len(samples) - n_r
    print(f"[urdu] loaded {n_r} bonafide / {n_f} spoofed "
          f"({sum(1 for s in samples if s.subset=='Spoofed_TTS')} TTS + "
          f"{sum(1 for s in samples if s.subset=='Spoofed_Tacotron')} Tacotron)")
    return samples


# ----------------------------------------------------------------------------
# Track 2: IndicVoices (real) vs IndicSynth (fake), Hindi
# ----------------------------------------------------------------------------
def _find_audio_column(parquet_path: Path) -> str:
    """Find the parquet column that stores embedded audio (struct with bytes)."""
    import pyarrow.parquet as pq

    schema = pq.read_schema(str(parquet_path))
    for name in ("audio", "audio_filepath", "audio_data"):
        if name in schema.names:
            return name
    for f in schema:
        try:
            if f.type.num_fields and "bytes" in [c.name for c in f.type]:
                return f.name
        except Exception:
            continue
    raise ValueError(f"No embedded audio column found in {parquet_path}")


def _find_generator_column(parquet_path: Path) -> Optional[str]:
    import pyarrow.parquet as pq

    schema = pq.read_schema(str(parquet_path))
    names = {n.lower(): n for n in schema.names}
    for cand in GEN_COL_CANDIDATES:
        if cand in names:
            return names[cand]
    return None


def _decode_audio_bytes(raw: Optional[bytes]) -> Optional[Tuple[np.ndarray, int]]:
    if not raw:
        return None
    try:
        audio, sr = sf.read(io.BytesIO(raw))
        return audio, sr
    except Exception:
        return None


def load_hindi_track(
    n_per_class: int = 50, seed: int = 42
) -> Tuple[List[Sample], Dict[str, int]]:
    """Load real Hindi field speech (IndicVoices) and fake Hindi (IndicSynth).

    Both sides require >= 4.6 s of natural audio so every clip is a plain
    trim to the 4.04 s model window — no tile-padding artefacts that could
    masquerade as synthetic-speech cues.
    """
    import pyarrow.parquet as pq

    real_pq = hf_hub_download(
        repo_id=INDICVOICES_REPO, filename=INDICVOICES_FILE, repo_type="dataset"
    )

    clean_dir = CACHE_ROOT / "clean" / "hindi"
    min_samples = int(4.6 * TARGET_SR)
    samples: List[Sample] = []

    # ---- real (IndicVoices: spontaneous field recordings) ----
    real_audio_col = _find_audio_column(Path(real_pq))
    real_cols = [real_audio_col]
    real_has_dur = "duration" in pq.read_schema(str(real_pq)).names
    if real_has_dur:
        real_cols.append("duration")
    real_table = pq.read_table(real_pq, columns=real_cols)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(real_table))
    for i in tqdm(order, desc="IndicVoices Hindi decode"):
        if len(samples) >= n_per_class:
            break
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

            audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
        if audio.shape[0] < min_samples:
            continue
        sid = f"IndicVoices_{int(i):06d}"
        out = clean_dir / f"{sid}.wav"
        if not out.exists():
            write_clean_cache(audio, TARGET_SR, out)  # already 16k; just trim
        samples.append(
            Sample(
                sample_id=sid, track="hindi", label=1,
                subset="IndicVoices", clean_wav=out,
            )
        )

    # ---- fake (IndicSynth: studio-clean XTTS / VITS / FreeVC) ----
    rng = np.random.default_rng(seed + 1)
    gen_counter: Dict[str, int] = {}
    per_gen = max(1, n_per_class // len(INDICSYNTH_FILES))
    quota = {"freevc24": per_gen, "xtts_v2": per_gen}
    # distribute any remainder (odd n) across the generators
    for k, extra in zip(quota, range(n_per_class - per_gen * len(INDICSYNTH_FILES))):
        quota[k] += 1

    for gen_name, shard_file in INDICSYNTH_FILES.items():
        want = quota[gen_name]
        if want <= 0:
            continue
        fake_pq = hf_hub_download(
            repo_id=INDICSYNTH_REPO, filename=shard_file, repo_type="dataset"
        )
        fake_audio_col = _find_audio_column(Path(fake_pq))
        gen_col = _find_generator_column(Path(fake_pq))
        cols = [fake_audio_col] + ([gen_col] if gen_col else [])
        fake_table = pq.read_table(fake_pq, columns=cols)
        order = rng.permutation(len(fake_table))
        got = 0
        for i in tqdm(order, desc=f"IndicSynth Hindi decode ({gen_name})"):
            if got >= want:
                break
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

                audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
            if audio.shape[0] < min_samples:
                continue
            gen = str(fake_table[gen_col][int(i)].as_py()) if gen_col else gen_name
            gen_counter[gen] = gen_counter.get(gen, 0) + 1
            sid = f"IndicSynth_{int(i):06d}_{gen_name}"
            out = clean_dir / f"{sid}.wav"
            if not out.exists():
                write_clean_cache(audio, TARGET_SR, out)
            samples.append(
                Sample(
                    sample_id=sid, track="hindi", label=0,
                    subset="IndicSynth", generator=gen, clean_wav=out,
                )
            )
            got += 1

    n_r = sum(1 for s in samples if s.label == 1)
    n_f = len(samples) - n_r
    print(f"[hindi] loaded {n_r} real IndicVoices / {n_f} fake IndicSynth")
    print(f"[hindi] generator counts: {gen_counter}")
    return samples, gen_counter


# ----------------------------------------------------------------------------
# Condition pre-transcoding (cached once per track x condition)
# ----------------------------------------------------------------------------
def prepare_condition_wavs(
    samples: List[Sample], conditions: Sequence[str], force: bool = False
) -> None:
    """Pre-transcode every sample once per condition into the shared cache.

    This is the key optimisation: 6 models x 7 conditions read the same
    cached WAVs instead of each re-running ffmpeg.
    """
    named: List[Tuple[str, Path, Path]] = []
    for cond in conditions:
        if cond == "clean":
            continue
        for s in samples:
            dst = s.cond_wav(cond)
            if force or not dst.exists():
                named.append((cond, s.clean_wav, dst))

    def do_named(job: Tuple[str, Path, Path]) -> Path:
        cond, src, dst = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        return transcode_condition(src, cond, output_path=dst)

    track = samples[0].track if samples else "?"
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(do_named, j) for j in named]
        for _ in tqdm(as_completed(futs), total=len(futs), desc=f"transcode ({track})"):
            pass


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def evaluate_scores(
    real_scores: np.ndarray, fake_scores: np.ndarray
) -> Dict[str, Any]:
    """Compute the full metric battery for one (track, model, condition).

    All rates are percentages. `real_scores` / `fake_scores` are continuous
    bonafide scores (higher = more real); the fixed operating threshold is 0
    (equivalent to argmax over the two logits).
    """
    real_scores = np.asarray(real_scores, dtype=np.float64)
    fake_scores = np.asarray(fake_scores, dtype=np.float64)
    n_r, n_f = real_scores.size, fake_scores.size
    assert n_r > 0 and n_f > 0

    out: Dict[str, Any] = {}
    if np.unique(np.concatenate([real_scores, fake_scores])).size < 2:
        out.update(
            raw_eer_pct=50.0, calibrated_eer_pct=50.0, eer_threshold=0.0,
            frr_at_eer_pct=50.0, frr_at_far_5pct=100.0,
        )
    else:
        frr, far, thresholds = compute_det_curve(real_scores, fake_scores)
        idx = int(np.argmin(np.abs(frr - far)))
        raw_eer = float(np.mean((frr[idx], far[idx]))) * 100.0
        out["raw_eer_pct"] = raw_eer
        out["calibrated_eer_pct"] = min(raw_eer, 100.0 - raw_eer)
        out["eer_threshold"] = float(thresholds[idx])
        out["frr_at_eer_pct"] = float(frr[idx]) * 100.0
        # FRR @ FAR = 5 %: interpolate the DET curve at far == 0.05
        far_r, frr_r = far[::-1], frr[::-1]
        out["frr_at_far_5pct"] = float(np.interp(0.05, far_r, frr_r)) * 100.0

    fn = int(np.sum(real_scores <= 0))  # real flagged fake at threshold 0
    fp = int(np.sum(fake_scores > 0))  # fake accepted as real at threshold 0
    out["fixed_thr_frr_pct"] = fn / n_r * 100.0
    out["fixed_thr_far_pct"] = fp / n_f * 100.0
    out["accuracy_pct"] = (n_r + n_f - fn - fp) / (n_r + n_f) * 100.0
    out["mean_bonafide_score"] = float(real_scores.mean())
    out["mean_spoof_score"] = float(fake_scores.mean())
    out["score_polarity_ok"] = bool(real_scores.mean() > fake_scores.mean())
    out["num_real"] = n_r
    out["num_fake"] = n_f
    return out


# ----------------------------------------------------------------------------
# Model wrappers — unified scoring interface
# ----------------------------------------------------------------------------
class AASISTFamilyScorer:
    """AASIST / AASIST-L / VoiceGuard-AASIST (raw-waveform graph model)."""

    def __init__(self, name: str, config: dict, weights_path: Path, device: str):
        self.name = name
        self.device = torch.device(device)
        self.model = AASIST(config).to(self.device)
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        # tolerate checkpoints saved from DataParallel ('module.' prefix)
        state = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state.items()
        }
        self.model.load_state_dict(state)
        self.model.eval()
        self.real_logit_idx = 1  # ASVspoof convention: [spoof, bonafide]
        self.polarity = {
            "real_label_id": 1,
            "source": "asvspoof-convention (logits[:,1] = bonafide)",
        }

    @torch.no_grad()
    def score(self, wav_paths: Sequence[Path], batch_size: int = 32) -> np.ndarray:
        scores: List[float] = []
        for i in range(0, len(wav_paths), batch_size):
            batch = wav_paths[i : i + batch_size]
            tensors = []
            for p in batch:
                x, sr = sf.read(str(p))
                if x.ndim > 1:
                    x = x.mean(axis=1)
                if sr != TARGET_SR:
                    import librosa

                    x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
                tensors.append(torch.from_numpy(pad_or_trim(x, CLIP_LEN)).float())
            inp = torch.stack(tensors).to(self.device)
            _, logits = self.model(inp)
            diff = logits[:, self.real_logit_idx] - logits[:, 1 - self.real_logit_idx]
            scores.extend(diff.float().cpu().numpy().tolist())
        return np.asarray(scores, dtype=np.float64)

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()


class HFSequenceScorer:
    """HuggingFace wav2vec2-style audio classification models."""

    REAL_WORDS = ("real", "bonafide", "genuine", "human", "natural")
    FAKE_WORDS = ("fake", "spoof", "synthetic", "deepfake", "generated", "tts")

    def __init__(self, name: str, repo_id: str, device: str):
        from transformers import (
            AutoFeatureExtractor,
            AutoModelForAudioClassification,
        )

        self.name = name
        self.repo_id = repo_id
        self.device = torch.device(device)
        self.fe = AutoFeatureExtractor.from_pretrained(repo_id)
        try:
            self.model = AutoModelForAudioClassification.from_pretrained(repo_id)
        except Exception:
            from transformers import Wav2Vec2BertForSequenceClassification

            self.model = Wav2Vec2BertForSequenceClassification.from_pretrained(repo_id)
        self.model.to(self.device).eval()
        self._probe: Optional[dict] = None
        self.polarity: Dict[str, Any] = {}
        self._resolve_polarity_from_config()

    # -- polarity ----------------------------------------------------------
    def _resolve_polarity_from_config(self) -> None:
        id2label = {
            int(k): str(v).lower() for k, v in self.model.config.id2label.items()
        }
        real_ids = [i for i, lab in id2label.items()
                    if any(w in lab for w in self.REAL_WORDS)]
        fake_ids = [i for i, lab in id2label.items()
                    if any(w in lab for w in self.FAKE_WORDS)]
        if len(real_ids) == 1 and len(fake_ids) == 1 and real_ids[0] != fake_ids[0]:
            self.real_logit_idx = real_ids[0]
            self.polarity = {
                "real_label_id": real_ids[0],
                "source": f"config id2label {id2label}",
            }
        else:
            # unknown label semantics -> must be probed empirically
            self.real_logit_idx = None
            self.polarity = {
                "real_label_id": None,
                "source": "pending empirical probe",
                "id2label": id2label,
            }

    def probe_polarity(self, real_wavs: Sequence[Path], fake_wavs: Sequence[Path]) -> None:
        """Empirically determine which logit index means 'real'.

        Used for models without explicit label names (e.g. the Urdu
        W2V-BERT checkpoint): score a handful of *known* CSALT bonafide and
        spoofed clips and pick the orientation that ranks real above fake.
        """
        raw_real = self._logits_np(real_wavs)  # shape (n, num_labels)
        raw_fake = self._logits_np(fake_wavs)
        best_idx, best_margin = None, -np.inf
        for li in range(raw_real.shape[1]):
            margin = raw_real[:, li].mean() - raw_fake[:, li].mean()
            if margin > best_margin:
                best_margin, best_idx = margin, li
        self.real_logit_idx = int(best_idx)
        self._probe = {
            "probe_files_real": [str(p) for p in real_wavs],
            "probe_files_fake": [str(p) for p in fake_wavs],
            "chosen_real_logit_idx": int(best_idx),
            "probe_margin": float(best_margin),
        }
        self.polarity = {
            "real_label_id": int(best_idx),
            "source": "empirical probe on 5 clean CSALT bonafide vs 5 spoofed wavs",
            "probe": self._probe,
        }
        print(f"    [polarity probe] {self.name}: real = logit[{best_idx}] "
              f"(margin {best_margin:.2f})")

    # -- inference ---------------------------------------------------------
    def _logits_np(self, wav_paths: Sequence[Path], batch_size: int = 8) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for i in range(0, len(wav_paths), batch_size):
            batch = wav_paths[i : i + batch_size]
            waves = []
            for p in batch:
                x, sr = sf.read(str(p))
                if x.ndim > 1:
                    x = x.mean(axis=1)
                if sr != TARGET_SR:
                    import librosa

                    x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
                waves.append(pad_or_trim(x, CLIP_LEN).astype(np.float32))
            inputs = self.fe(
                waves, sampling_rate=TARGET_SR, padding=True, return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
            chunks.append(logits.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def score(self, wav_paths: Sequence[Path], batch_size: int = 8) -> np.ndarray:
        logits = self._logits_np(wav_paths, batch_size=batch_size)
        assert self.real_logit_idx is not None, (
            f"{self.name}: label polarity not resolved. Cannot score."
        )
        diff = logits[:, self.real_logit_idx] - logits[:, 1 - self.real_logit_idx]
        return diff.astype(np.float64)

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()


def build_scorer(name: str, device: str) -> Tuple[Any, Dict[str, Any]]:
    """Instantiate one of the 6 benchmarked models."""
    if name == "AASIST":
        w = PROJECT_ROOT / "models" / "weights" / "AASIST.pth"
        return AASISTFamilyScorer("AASIST", AASIST_CONFIG, w, device), {}
    if name == "AASIST-L":
        w = PROJECT_ROOT / "models" / "weights" / "AASIST-L.pth"
        return AASISTFamilyScorer("AASIST-L", AASIST_L_CONFIG, w, device), {}
    if name == "VoiceGuard-AASIST":
        w = hf_hub_download(repo_id=VOICEGUARD_REPO, filename=VOICEGUARD_FILE)
        return AASISTFamilyScorer("VoiceGuard-AASIST", AASIST_CONFIG, Path(w), device), {
            "weights": f"{VOICEGUARD_REPO}/{VOICEGUARD_FILE}"
        }
    if name == "Wav2Vec2-XLSR-Deepfake":
        return HFSequenceScorer(
            name, "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", device
        ), {}
    if name == "Wav2Vec2-Base-V2":
        return HFSequenceScorer(
            name, "MelodyMachine/Deepfake-audio-detection-V2", device
        ), {}
    if name == "Urdu-W2V-BERT-Finetuned":
        return HFSequenceScorer(
            name,
            "JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app",
            device,
        ), {}
    raise ValueError(f"Unknown model {name}")


# ----------------------------------------------------------------------------
# Main experiment
# ----------------------------------------------------------------------------
def ensure_polarity_probe_files() -> Tuple[List[Path], List[Path]]:
    """Provide 5 known-real + 5 known-fake CSALT wavs for label probing.

    Normally the probe files come from the already-loaded Urdu track; this
    fallback downloads a minimal probe set when only the Hindi track is run.
    """
    api = HfApi()
    files = sorted(api.list_repo_files(CSALT_REPO, repo_type="dataset"))
    bonafide = [f for f in files if f.startswith("Bonafide/")][:5]
    tts = [f for f in files if f.startswith("Spoofed_TTS/")][:3]
    tacotron = [f for f in files if f.startswith("Spoofed_Tacotron/")][:2]

    out_dir = CACHE_ROOT / "clean" / "urdu"
    real_wavs, fake_wavs = [], []
    for repo_file in bonafide:
        local = hf_hub_download(repo_id=CSALT_REPO, filename=repo_file, repo_type="dataset")
        sid = f"Probe_Bonafide_{Path(repo_file).stem}"
        dst = out_dir / f"{sid}.wav"
        if not dst.exists():
            audio, sr = sf.read(str(local))
            write_clean_cache(audio, sr, dst)
        real_wavs.append(dst)
    for repo_file in tts + tacotron:
        subset = "Spoofed_TTS" if "TTS" in repo_file else "Spoofed_Tacotron"
        local = hf_hub_download(repo_id=CSALT_REPO, filename=repo_file, repo_type="dataset")
        sid = f"Probe_{subset}_{Path(repo_file).stem}"
        dst = out_dir / f"{sid}.wav"
        if not dst.exists():
            audio, sr = sf.read(str(local))
            write_clean_cache(audio, sr, dst)
        fake_wavs.append(dst)
    return real_wavs, fake_wavs


def run_benchmark(
    tracks: Dict[str, List[Sample]],
    models: Sequence[str],
    conditions: Sequence[str],
    device: str,
    include_samples: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    sample_records: List[Dict[str, Any]] = []

    urdu = tracks.get("urdu", [])
    probe_real = [s.cond_wav("clean") for s in urdu if s.label == 1][:5]
    probe_fake = [s.cond_wav("clean") for s in urdu if s.label == 0][:5]
    if not (probe_real and probe_fake):
        # Hindi-only run: fetch a minimal known-label probe set from CSALT
        probe_real, probe_fake = ensure_polarity_probe_files()

    for name in models:
        print(f"\n{'='*70}\n[{name}] loading...")
        scorer, extra = build_scorer(name, device)

        # Urdu W2V-BERT has no explicit label names -> probe polarity on known data
        if isinstance(scorer, HFSequenceScorer) and scorer.real_logit_idx is None:
            scorer.probe_polarity(probe_real, probe_fake)

        polarity_info = getattr(scorer, "polarity", {})
        print(f"[{name}] polarity: {polarity_info.get('source', 'n/a')}")

        for track_name, samples in tracks.items():
            for cond in conditions:
                wavs = [s.cond_wav(cond) for s in samples]
                t0 = time.time()
                scores = scorer.score(wavs)
                dt = time.time() - t0

                labels = np.array([s.label for s in samples])
                real_scores = scores[labels == 1]
                fake_scores = scores[labels == 0]
                m = evaluate_scores(real_scores, fake_scores)

                row = {
                    "track": track_name,
                    "model": name,
                    "condition": cond,
                    **m,
                    **extra,
                    "polarity_source": polarity_info.get("source", ""),
                    "real_label_id": polarity_info.get("real_label_id", ""),
                }

                # per-generator breakdown for the Hindi fake side
                if track_name == "hindi":
                    per_gen: Dict[str, Any] = {}
                    gens = sorted({s.generator for s in samples if s.label == 0})
                    for g in gens:
                        idx = [i for i, s in enumerate(samples)
                               if s.label == 0 and s.generator == g]
                        g_scores = scores[idx]
                        if g_scores.size < 8:
                            per_gen[g] = {"n": int(g_scores.size), "eer_pct": None}
                            continue
                        gm = evaluate_scores(real_scores, g_scores)
                        per_gen[g] = {
                            "n": int(g_scores.size),
                            "eer_pct": gm["raw_eer_pct"],
                            "calibrated_eer_pct": gm["calibrated_eer_pct"],
                            "mean_score": float(g_scores.mean()),
                        }
                    row["per_generator_eer"] = per_gen

                rows.append(row)
                print(
                    f"  [{track_name:>5} | {cond:<16}] EER={m['raw_eer_pct']:5.1f}% "
                    f"(cal {m['calibrated_eer_pct']:5.1f}%)  FRR@FAR5={m['frr_at_far_5pct']:5.1f}%  "
                    f"thr0 FRR/FAR={m['fixed_thr_frr_pct']:.0f}/{m['fixed_thr_far_pct']:.0f}%  "
                    f"({dt:.1f}s)"
                )

                if include_samples:
                    for s, sc in zip(samples, scores):
                        sample_records.append(
                            {
                                "track": track_name,
                                "model": name,
                                "condition": cond,
                                "sample_id": s.sample_id,
                                "label": s.label,
                                "generator": s.generator,
                                "score": float(sc),
                            }
                        )
        scorer.close()

    return rows, sample_records


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
CSV_FIELDS = [
    "track", "model", "condition", "num_real", "num_fake",
    "raw_eer_pct", "calibrated_eer_pct", "score_polarity_ok",
    "frr_at_eer_pct", "frr_at_far_5pct",
    "fixed_thr_frr_pct", "fixed_thr_far_pct", "accuracy_pct",
    "mean_bonafide_score", "mean_spoof_score", "eer_threshold",
    "polarity_source", "real_label_id",
]


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})


def print_summary(rows: List[Dict[str, Any]], conditions: Sequence[str]) -> None:
    def get(track, model, cond, key="raw_eer_pct"):
        for r in rows:
            if (r["track"], r["model"], r["condition"]) == (track, model, cond):
                return r[key]
        return None

    models = sorted({r["model"] for r in rows})
    has_hindi = any(r["track"] == "hindi" for r in rows)
    has_urdu = any(r["track"] == "urdu" for r in rows)

    if has_hindi:
        print("\n" + "=" * 100)
        print("  TRACK 2 — HINDI CROSS-CORPUS (IndicVoices real vs IndicSynth fake), CLEAN")
        print("  raw EER > 50% == anti-correlated scores (domain mismatch / polarity trap)")
        print("=" * 100)
        hdr = f"{'Model':<28}{'raw EER':>9}{'cal EER':>9}{'polarity':>10}"
        print(hdr)
        print("-" * 56)
        for m in models:
            raw = get("hindi", m, "clean")
            cal = get("hindi", m, "clean", "calibrated_eer_pct")
            pol = get("hindi", m, "clean", "score_polarity_ok")
            verdict = "OK" if pol else "INVERTED"
            print(f"{m:<28}{raw:>8.1f}%{cal:>8.1f}%{verdict:>10}")

    if has_urdu:
        print("\n" + "=" * 100)
        print("  TRACK 1 — MATCHED-DOMAIN URDU (CSALT): raw EER (%) across conditions")
        print("=" * 100)
        hdr = f"{'Model':<28}" + "".join(f"{c:>18}" for c in conditions)
        print(hdr)
        print("-" * len(hdr))
        for m in models:
            cells = []
            for c in conditions:
                v = get("urdu", m, c)
                cells.append(f"{v:>17.1f}%" if v is not None else f"{'—':>18}")
            print(f"{m:<28}" + "".join(cells))

        print("\n" + "=" * 100)
        print("  FRR @ FAR=5%  (% of REAL human speech flagged as deepfake)")
        print("  Urdu track; threshold set to admit 95% of fakes as fakes")
        print("=" * 100)
        hdr = f"{'Model':<28}" + "".join(f"{c:>18}" for c in conditions)
        print(hdr)
        print("-" * len(hdr))
        for m in models:
            cells = []
            for c in conditions:
                v = get("urdu", m, c, "frr_at_far_5pct")
                cells.append(f"{v:>17.1f}%" if v is not None else f"{'—':>18}")
            print(f"{m:<28}" + "".join(cells))
    print("=" * 100)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Multi-model, multi-codec Indic audio deepfake benchmark"
    )
    ap.add_argument("--n-per-class", type=int, default=50,
                    help="real/fake samples per track (fake split evenly across spoof types)")
    ap.add_argument("--tracks", nargs="+", default=["urdu", "hindi"],
                    choices=["urdu", "hindi"])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--conditions", nargs="+", default=ALL_CONDITIONS,
                    choices=ALL_CONDITIONS)
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-retranscode", action="store_true",
                    help="rebuild the condition WAV cache even if it exists")
    ap.add_argument("--no-sample-records", action="store_true",
                    help="skip per-sample score records in the JSON")
    ap.add_argument("--csv", type=str, default="results_sota_indic.csv")
    ap.add_argument("--json", type=str, default="results_sota_indic.json")
    args = ap.parse_args()

    print("=" * 70)
    print("  SOTA INDIC AUDIO DEEPFAKE BENCHMARK — messaging codecs & multi-hop")
    print(f"  device={args.device}  n/class={args.n_per_class}  seed={args.seed}")
    print(f"  models={args.models}")
    print(f"  conditions={args.conditions}")
    print("=" * 70)

    tracks: Dict[str, List[Sample]] = {}
    gen_counts: Dict[str, int] = {}
    if "urdu" in args.tracks:
        tracks["urdu"] = load_csalt_track(
            n_real=args.n_per_class,
            n_fake_per_type=max(1, args.n_per_class // 2),
            seed=args.seed,
        )
    if "hindi" in args.tracks:
        tracks["hindi"], gen_counts = load_hindi_track(
            n_per_class=args.n_per_class, seed=args.seed
        )

    for tname, samples in tracks.items():
        prepare_condition_wavs(samples, args.conditions, force=args.force_retranscode)

    rows, sample_records = run_benchmark(
        tracks,
        models=args.models,
        conditions=args.conditions,
        device=args.device,
        include_samples=not args.no_sample_records,
    )

    csv_path = PROJECT_ROOT / args.csv
    json_path = PROJECT_ROOT / args.json
    write_csv(rows, csv_path)

    payload = {
        "experiment": "SOTA Indic audio deepfake benchmark (messaging codecs & multi-hop)",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "n_per_class": args.n_per_class,
            "seed": args.seed,
            "device": args.device,
            "conditions": args.conditions,
            "models": args.models,
            "clip_len_samples": CLIP_LEN,
            "target_sr": TARGET_SR,
        },
        "datasets": {
            "track1_urdu": {
                "repo": CSALT_REPO,
                "reference": "Munir et al., Findings of ACL 2024",
                "real": "Bonafide (all 17 speakers, Part 1+2)",
                "fake": "Spoofed_TTS + Spoofed_Tacotron (same speakers)",
            },
            "track2_hindi": {
                "real": f"{INDICVOICES_REPO}/{INDICVOICES_FILE}",
                "fake": {
                    g: f"{INDICSYNTH_REPO}/{f}" for g, f in INDICSYNTH_FILES.items()
                },
                "generator_counts": gen_counts,
            },
        },
        "results": rows,
    }
    if sample_records:
        payload["sample_records"] = sample_records

    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[✓] CSV  written to {csv_path}")
    print(f"[✓] JSON written to {json_path}")
    print_summary(rows, args.conditions)


if __name__ == "__main__":
    main()
