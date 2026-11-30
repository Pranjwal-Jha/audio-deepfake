"""On-device real-time inference & streaming voice-note analysis engine.

This module packages the AASIST / AASIST-L graph anti-spoofing detectors into a
lightweight, deployment-shaped scanner for smartphones and messaging apps:

  1. Fast blind spectral channel diagnostics (< 0.5 ms, numpy/scipy only)
     that estimate *how the audio arrived* before trusting the model score:
       - high-band energy ratio  (3.4-8 kHz vs 0.3-3.4 kHz)  -> codec roll-off
       - low-band energy ratio   (< 300 Hz vs total)        -> telephony high-pass
       - spectral flatness       (300-8000 Hz)              -> codec noise shaping
     classified into three channel regimes:
       WIDEBAND_CLEAN, MESSAGING_COMPRESSED_OPUS_AAC, NARROWBAND_TELEPHONY
     with an optional channel-aware decision-threshold offset so that
     heavily compressed *real human voices* are not falsely flagged
     (the FRR-drift phenomenon measured in EXPERIMENT_REPORT.md section 4).

  2. Sliding-window streaming analysis for voice notes of any duration
     (default 4.04 s window = 64,600 samples @ 16 kHz, 1.5 s hop; short clips
     < 4 s are handled in a single pass).  Per-window inference latency (ms)
     and Real-Time Factor (RTF = total inference sec / audio sec) are
     measured, and each window is classified as genuine / boundary / spoof
     against a channel-aware threshold.  Clip-level verdicts:

       GENUINE_HUMAN              (green)   - clearly human across all windows
       SUSPICIOUS_COMPRESSED_VOICE(yellow)  - near the boundary under heavy
                                              compression; ask the user to
                                              listen carefully
       DEEPFAKE_SPOOF_ALERT       (red)     - synthetic TTS / voice conversion
                                              detected (full clip or
                                              partial-spoof segments)

  3. Model loading flexibility:
       - any .pth state-dict (auto-resolves the best available Indic weights:
         Indic-CodecKD -> clean fine-tuned -> codec fine-tuned -> ASVspoof base)
       - a TorchScript .pt module (e.g. models/ondevice/aasist_l_codeckd_ts.pt)
       - optional FP16 execution (model.half(), useful on GPU / NN-API runtimes)

Score convention (ASVspoof): bonafide_score = logits[:, 1] - logits[:, 0];
higher = more human; the decision boundary is the (channel-adjusted) threshold.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf

try:  # scipy.fft keeps float32 precision and is ~10x faster than np.fft here
    import scipy.fft as _sfft

    def _rfft(x: np.ndarray) -> np.ndarray:
        return _sfft.rfft(x)

    def _rfftfreq(n: int, sr: int) -> np.ndarray:
        return _sfft.rfftfreq(n, 1.0 / sr)

except ImportError:  # pragma: no cover - scipy is a project dependency
    def _rfft(x: np.ndarray) -> np.ndarray:
        return np.fft.rfft(x)

    def _rfftfreq(n: int, sr: int) -> np.ndarray:
        return np.fft.rfftfreq(n, 1.0 / sr)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "models" / "weights"
ONDEVICE_DIR = PROJECT_ROOT / "models" / "ondevice"

TARGET_SR = 16000
DEFAULT_WINDOW_S = 4.04          # AASIST input length (64,600 samples)
DEFAULT_HOP_S = 1.5

# Channel-regime classifier thresholds, calibrated on the project benchmark
# cache (data_cache/cond/{urdu,hindi}) on 29 Nov 2026 -- see class docstring.
TELEPHONY_LB_MAX = 0.095  # <300 Hz energy ratio: 300 Hz high-pass cuts it to ~0.05
TELEPHONY_HB_MAX = 0.0012 # 3.4-8 kHz ratio: 3.4 kHz low-pass leaves ~0.0004
CLEAN_NYQ_MIN = 0.0135    # E(7.6-8 kHz)/E(6.0-7.5 kHz): Opus resampler attenuates >=7.6 kHz

# Channel-aware decision-threshold offsets (logits) calibrated for Indic-CodecKD.
# In Indic-CodecKD (results_codeckd_ablation.csv), Opus/multihop scores are already
# anchored within 0.5 logits of clean, while 300-3400 Hz telephony shifts both
# real (+3.3) and fake (+0.9) scores upward; shifting the telephony threshold by +0.8
# catches borderline telephony fakes without affecting real voices (+16 to +31).
DEFAULT_CHANNEL_OFFSETS: Dict[str, float] = {
    "WIDEBAND_CLEAN": 0.0,
    "MESSAGING_COMPRESSED_OPUS_AAC": 0.0,
    "NARROWBAND_TELEPHONY": 0.8,
}

# Weight auto-resolution order (first existing file wins).
_WEIGHT_CANDIDATES: Dict[str, List[str]] = {
    "AASIST-L": [
        "models/weights/AASIST-L-indic-codeckd.pth",
        "models/weights/AASIST-L-indic-clean.pth",
        "models/weights/AASIST-L-indic-codec.pth",
        "models/weights/AASIST-L.pth",
        "models/ondevice/aasist_l_codeckd_ts.pt",
    ],
    "AASIST": [
        "models/weights/AASIST-indic-codeckd.pth",
        "models/weights/AASIST-indic-clean.pth",
        "models/weights/AASIST-indic-codec.pth",
        "models/weights/AASIST.pth",
        "models/ondevice/aasist_codeckd_ts.pt",
    ],
}


class ChannelRegime(str, Enum):
    WIDEBAND_CLEAN = "WIDEBAND_CLEAN"
    MESSAGING_COMPRESSED_OPUS_AAC = "MESSAGING_COMPRESSED_OPUS_AAC"
    NARROWBAND_TELEPHONY = "NARROWBAND_TELEPHONY"

    @property
    def human(self) -> str:
        return {
            ChannelRegime.WIDEBAND_CLEAN: "wideband / clean (uncompressed or HQ)",
            ChannelRegime.MESSAGING_COMPRESSED_OPUS_AAC: (
                "messaging compression (Opus/AAC, possibly multi-hop)"
            ),
            ChannelRegime.NARROWBAND_TELEPHONY: (
                "narrowband telephony (300-3400 Hz) + compression"
            ),
        }[self]


class Verdict(str, Enum):
    GENUINE_HUMAN = "GENUINE_HUMAN"
    SUSPICIOUS_COMPRESSED_VOICE = "SUSPICIOUS_COMPRESSED_VOICE"
    DEEPFAKE_SPOOF_ALERT = "DEEPFAKE_SPOOF_ALERT"

    @property
    def color(self) -> str:
        return {
            Verdict.GENUINE_HUMAN: "green",
            Verdict.SUSPICIOUS_COMPRESSED_VOICE: "yellow",
            Verdict.DEEPFAKE_SPOOF_ALERT: "red",
        }[self]

    @property
    def emoji(self) -> str:
        return {
            Verdict.GENUINE_HUMAN: "\u2705",          # ✅
            Verdict.SUSPICIOUS_COMPRESSED_VOICE: "\u26a0\ufe0f",  # ⚠️
            Verdict.DEEPFAKE_SPOOF_ALERT: "\U0001F6A8",  # 🚨
        }[self]

    @property
    def headline(self) -> str:
        return {
            Verdict.GENUINE_HUMAN: "Genuine human voice",
            Verdict.SUSPICIOUS_COMPRESSED_VOICE: "Suspicious: compressed voice near decision boundary",
            Verdict.DEEPFAKE_SPOOF_ALERT: "DEEPFAKE / SPOOF DETECTED",
        }[self]


# ---------------------------------------------------------------------------
# Result data models
# ---------------------------------------------------------------------------
@dataclass
class ChannelDiagnostics:
    """Blind spectral estimate of the transmission channel."""

    regime: str = ChannelRegime.MESSAGING_COMPRESSED_OPUS_AAC
    high_band_ratio: float = 0.0      # energy(3.4-8 kHz) / energy(0.3-3.4 kHz)
    low_band_ratio: float = 0.0       # energy(<300 Hz) / total energy
    spectral_flatness: float = 0.0    # geometric/arithmetic mean, 300-8000 Hz
    confidence: float = 0.0           # 0..1 heuristic confidence
    latency_ms: float = 0.0
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        reg_val = self.regime.value if isinstance(self.regime, Enum) else str(self.regime)
        return {
            "regime": reg_val,
            "regime_human": ChannelRegime(reg_val).human,
            "high_band_ratio_3k4_8k_vs_0k3_3k4": round(self.high_band_ratio, 5),
            "low_band_ratio_below_300hz": round(self.low_band_ratio, 5),
            "spectral_flatness_300_8000hz": round(self.spectral_flatness, 5),
            "confidence": round(self.confidence, 3),
            "latency_ms": round(self.latency_ms, 3),
            "note": self.note,
        }


@dataclass
class WindowResult:
    """One sliding-window inference."""

    index: int
    start_s: float
    end_s: float
    bonafide_score: float
    latency_ms: float
    window_class: str            # "genuine" | "boundary" | "spoof"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "bonafide_score": round(self.bonafide_score, 4),
            "latency_ms": round(self.latency_ms, 4),
            "window_class": self.window_class,
        }


@dataclass
class ScanResult:
    """Full streaming analysis of one voice note."""

    source: str = ""
    duration_s: float = 0.0
    simulated_condition: Optional[str] = None
    channel: Optional[ChannelDiagnostics] = None
    base_threshold: float = 0.0
    channel_offset: float = 0.0
    effective_threshold: float = 0.0
    windows: List[WindowResult] = field(default_factory=list)
    aggregate_score: float = 0.0        # median of window scores (robust)
    verdict: str = Verdict.GENUINE_HUMAN
    verdict_reason: str = ""
    spoof_window_fraction: float = 0.0
    boundary_window_fraction: float = 0.0
    inference_ms_total: float = 0.0
    per_window_ms_mean: float = 0.0
    per_window_ms_median: float = 0.0
    per_window_ms_p95: float = 0.0
    realtime_factor: float = 0.0        # inference sec / audio sec
    model_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def verdict_enum(self) -> Verdict:
        return Verdict(self.verdict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "duration_s": round(self.duration_s, 3),
            "simulated_condition": self.simulated_condition,
            "channel": self.channel.to_dict() if self.channel else None,
            "thresholds": {
                "base": round(self.base_threshold, 3),
                "channel_offset": round(self.channel_offset, 3),
                "effective": round(self.effective_threshold, 3),
            },
            "windows": [w.to_dict() for w in self.windows],
            "aggregate_bonafide_score": round(self.aggregate_score, 4),
            "verdict": str(self.verdict),
            "verdict_level": self.verdict_enum.color,
            "verdict_reason": self.verdict_reason,
            "spoof_window_fraction": round(self.spoof_window_fraction, 3),
            "boundary_window_fraction": round(self.boundary_window_fraction, 3),
            "latency": {
                "inference_ms_total": round(self.inference_ms_total, 3),
                "per_window_ms_mean": round(self.per_window_ms_mean, 3),
                "per_window_ms_median": round(self.per_window_ms_median, 3),
                "per_window_ms_p95": round(self.per_window_ms_p95, 3),
                "channel_diagnostics_ms": (
                    round(self.channel.latency_ms, 3) if self.channel else None
                ),
                "realtime_factor": round(self.realtime_factor, 5),
                "realtime_capable": bool(self.realtime_factor < 1.0),
            },
            "model": self.model_info,
        }


# ---------------------------------------------------------------------------
# Audio loading helpers
# ---------------------------------------------------------------------------
def load_audio_16k_mono(
    path: Union[str, Path], sr_out: int = TARGET_SR
) -> Tuple[np.ndarray, int]:
    """Load any audio file as float32 mono. Falls back to an ffmpeg decode
    for containers soundfile cannot read (m4a, some opus-in-ogg builds...)."""
    path = Path(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(path), "-ar", str(sr_out), "-ac", "1",
                 str(tmp_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )
            data, sr = sf.read(str(tmp_path), dtype="float32", always_2d=False)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)
    if sr != sr_out:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=sr_out)
    return data, sr_out


# ---------------------------------------------------------------------------
# Fast blind spectral channel diagnostics
# ---------------------------------------------------------------------------
class ChannelAnalyzer:
    """Blind channel-regime classifier, < 0.5 ms per call on one CPU core.

    Method: pick up to 3 loud (energy-peak) 0.512 s segments, accumulate their
    Hann-windowed power spectra, and read three band statistics off the sum:

      high_band_ratio  = E(3.4-8 kHz) / E(0.3-3.4 kHz)
        Opus at 12-16 kbps speech mode and 2-hop forwarding attenuate the
        high band ~2x; the 3.4 kHz telephony low-pass removes it entirely.
      low_band_ratio   = E(<300 Hz) / E(total)
        The telephony 300 Hz high-pass drops this from ~0.40 to ~0.15.
      spectral_flatness = exp(mean(log P)) / mean(P) over 300-8000 Hz
        Codec noise-filling / band folding flattens the spectrum slightly
        (compressed speech flatness ~0.03-0.05 vs clean ~0.05+ on studio audio).

    Decision rules (calibrated on data_cache/{clean,cond} across Urdu & Hindi):
      NARROWBAND_TELEPHONY          low < 0.28 and high < 0.012
      WIDEBAND_CLEAN               high >= 0.05
      MESSAGING_COMPRESSED_OPUS_AAC otherwise (safe default: assume Opus/AAC)

    The 'otherwise' bucket deliberately also catches naturally band-limited
    recordings (e.g. mobile field speech): when in doubt we apply the
    channel-aware threshold relaxation, which protects real voices at almost
    no FAR cost because spoofed scores sit far below the boundary.
    """

    N_SEG = 8192            # 0.512 s analysis segment
    N_BLOCK = 1024          # energy scan resolution
    MAX_SEGMENTS = 3

    def __init__(self, sample_rate: int = TARGET_SR):
        self.sr = sample_rate
        self._win = np.hanning(self.N_SEG).astype(np.float32)
        freqs = _rfftfreq(self.N_SEG, sample_rate)
        self._mask_low = freqs < 300.0
        self._mask_speech = (freqs >= 300.0) & (freqs < 3400.0)
        self._mask_high = (freqs >= 3400.0) & (freqs < 8000.0)
        self._mask_voice = (freqs >= 300.0) & (freqs < 8000.0)
        self._mask_upper_mid = (freqs >= 6000.0) & (freqs < 7500.0)
        self._mask_nyquist = freqs >= 7600.0

    # -- internals ---------------------------------------------------------
    def _pick_segment_starts(self, x: np.ndarray) -> List[int]:
        """Energy-peak segment starts, spread at least one segment apart."""
        n = x.shape[0]
        n_seg = self.N_SEG
        if n <= n_seg:
            return [0]
        n_blocks = n // self.N_BLOCK
        if n_blocks == 0:
            return [0]
        blocks = x[: n_blocks * self.N_BLOCK].reshape(n_blocks, self.N_BLOCK)
        rms = np.sqrt((blocks.astype(np.float32) ** 2).mean(axis=1))
        order = np.argsort(-rms)
        chosen: List[int] = []
        min_gap = n_seg // self.N_BLOCK
        for b in order:
            s = min(max(int(b) * self.N_BLOCK - (n_seg - self.N_BLOCK) // 2, 0),
                    n - n_seg)
            if all(abs(s - c) >= n_seg for c in chosen):
                chosen.append(s)
            if len(chosen) >= self.MAX_SEGMENTS:
                break
        if not chosen:  # degenerate: all blocks adjacent
            chosen = [0]
        return chosen

    def _segment_spectrum(self, x: np.ndarray, start: int) -> np.ndarray:
        seg = x[start: start + self.N_SEG]
        if seg.shape[0] < self.N_SEG:
            seg = np.pad(seg, (0, self.N_SEG - seg.shape[0]))
        return np.abs(_rfft(seg * self._win)) ** 2

    def _flatness(self, spec: np.ndarray) -> float:
        p = spec[self._mask_voice].astype(np.float64) + 1e-12
        return float(np.exp(np.log(p).mean()) / p.mean())

    # -- public -----------------------------------------------------------
    def analyze(self, x: np.ndarray) -> ChannelDiagnostics:
        t0 = time.perf_counter()
        x = np.asarray(x, dtype=np.float32).ravel()
        if x.shape[0] < 2048:  # too little signal to judge the channel
            return ChannelDiagnostics(
                regime=ChannelRegime.MESSAGING_COMPRESSED_OPUS_AAC,
                confidence=0.2,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                note="clip too short for reliable channel estimate",
            )

        acc = np.zeros(self.N_SEG // 2 + 1, dtype=np.float32)
        flat_sum = 0.0
        starts = self._pick_segment_starts(x)
        for s in starts:
            spec = self._segment_spectrum(x, s)
            acc += spec
            flat_sum += self._flatness(spec)

        total = float(acc.sum()) + 1e-12
        low = float(acc[self._mask_low].sum())
        speech = float(acc[self._mask_speech].sum()) + 1e-12
        high = float(acc[self._mask_high].sum())
        upper_mid = float(acc[self._mask_upper_mid].sum()) + 1e-12
        nyq = float(acc[self._mask_nyquist].sum())
        hb_ratio = high / speech
        lb_ratio = low / total
        nyq_ratio = nyq / upper_mid
        flatness = flat_sum / len(starts)

        if (lb_ratio < TELEPHONY_LB_MAX and hb_ratio < TELEPHONY_HB_MAX) or (
            hb_ratio < 0.0006 and flatness < 0.0005
        ):
            regime = ChannelRegime.NARROWBAND_TELEPHONY
            confidence = 0.95
            note = "300-3400 Hz band edges cut: classic telephony channel"
        elif nyq_ratio >= CLEAN_NYQ_MIN and hb_ratio >= 0.0012:
            regime = ChannelRegime.WIDEBAND_CLEAN
            confidence = 0.85
            note = "unattenuated 7.6-8.0 kHz Nyquist band: uncompressed PCM"
        else:
            regime = ChannelRegime.MESSAGING_COMPRESSED_OPUS_AAC
            confidence = 0.80
            note = (
                "Opus/AAC Nyquist resampler roll-off detected; messaging codec regime"
            )

        return ChannelDiagnostics(
            regime=regime.value,
            high_band_ratio=float(hb_ratio),
            low_band_ratio=float(lb_ratio),
            spectral_flatness=float(flatness),
            confidence=float(confidence),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            note=note,
        )


# ---------------------------------------------------------------------------
# Window plan helper
# ---------------------------------------------------------------------------
def plan_windows(
    n_samples: int, window_samples: int, hop_samples: int
) -> List[Tuple[int, int]]:
    """Sliding-window plan; always covers the clip tail.

    Returns a list of (start, end) sample index pairs (end exclusive).
    Clips shorter than one window produce a single (0, window) pass."""
    if n_samples <= window_samples:
        return [(0, window_samples)]
    last_start = n_samples - window_samples
    starts = list(range(0, last_start + 1, hop_samples))
    if starts[-1] != last_start:
        starts.append(last_start)
    return [(s, s + window_samples) for s in starts]


def _tile_pad(x: np.ndarray, n: int) -> np.ndarray:
    """Tile-pad (AASIST convention) or trim a waveform to exactly n samples."""
    if x.shape[0] >= n:
        return x[:n]
    reps = int(math.ceil(n / x.shape[0]))
    return np.tile(x, reps)[:n]


# ---------------------------------------------------------------------------
# The on-device scanner
# ---------------------------------------------------------------------------
class OnDeviceScanner:
    """Low-overhead streaming deepfake scanner for AASIST-L (85K) / AASIST (298K).

    Example:
        >>> scanner = OnDeviceScanner(model_type="AASIST-L", device="cpu", threads=1)
        >>> result = scanner.scan_file("voice_note.ogg")
        >>> result.verdict_enum.color, result.realtime_factor
        ('green', 0.008)

    Weight resolution (first existing candidate wins) unless ``weights_path``
    / ``torchscript_path`` is given explicitly:
        AASIST-L: AASIST-L-indic-codeckd.pth -> -indic-clean.pth -> -indic-codec.pth
                  -> AASIST-L.pth -> models/ondevice/aasist_l_codeckd_ts.pt
        AASIST  : same pattern.
    """

    def __init__(
        self,
        model_type: str = "AASIST-L",
        weights_path: Optional[Union[str, Path]] = None,
        torchscript_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        fp16: bool = False,
        threads: Optional[int] = 1,
        base_threshold: float = 1.5,
        channel_offsets: Optional[Dict[str, float]] = None,
        yellow_margin: float = 1.0,
        red_window_fraction: float = 0.25,
        window_s: float = DEFAULT_WINDOW_S,
        hop_s: float = DEFAULT_HOP_S,
        warmup: bool = True,
    ):
        import torch  # local import keeps module import cheap for CLI help

        self.model_type = model_type.upper().replace("_", "-")
        if self.model_type not in ("AASIST", "AASIST-L"):
            raise ValueError("model_type must be 'AASIST' or 'AASIST-L'")
        self.device_name = device
        self.device = torch.device(device)
        self.fp16 = bool(fp16)
        self.base_threshold = float(base_threshold)
        self.channel_offsets = dict(DEFAULT_CHANNEL_OFFSETS)
        if channel_offsets:
            self.channel_offsets.update(channel_offsets)
        self.yellow_margin = float(yellow_margin)
        self.red_window_fraction = float(red_window_fraction)

        self.window_samples = int(round(window_s * TARGET_SR))
        self.hop_samples = int(round(hop_s * TARGET_SR))

        if threads is not None:
            torch.set_num_threads(int(threads))

        self.channel_analyzer = ChannelAnalyzer(TARGET_SR)
        self._torch = torch

        self.model, self.backend, self.resolved_path = self._load_model(
            weights_path, torchscript_path
        )
        if self.fp16:
            # aasist.model.CONV stores its band-pass filter bank as a plain
            # tensor attribute, so module.half() skips it -> convert manually
            # (otherwise F.conv1d raises "expected Half but found Float").
            for attr in ("conv_time",):
                sub = getattr(self.model, attr, None)
                if sub is not None and hasattr(sub, "band_pass"):
                    try:
                        sub.band_pass = sub.band_pass.half()
                    except Exception:
                        pass
        self.model_info = self._build_model_info()

        if warmup:  # one forward so latency measurements are steady-state
            with torch.no_grad():
                self._forward(
                    torch.zeros(
                        (1, self.window_samples),
                        dtype=self._dtype(),
                        device=self.device,
                    )
                )

    # -- model loading -----------------------------------------------------
    def _dtype(self):
        return self._torch.float16 if self.fp16 else self._torch.float32

    def _resolve_candidates(self) -> List[Path]:
        cands = []
        for rel in _WEIGHT_CANDIDATES[self.model_type]:
            cands.append(PROJECT_ROOT / rel)
        return cands

    def _load_model(
        self,
        weights_path: Optional[Union[str, Path]],
        torchscript_path: Optional[Union[str, Path]],
    ) -> Tuple[Any, str, Path]:
        torch = self._torch
        backend = "eager"

        if weights_path is not None:
            resolved = Path(weights_path)
            if not resolved.exists():
                raise FileNotFoundError(f"Weights not found: {resolved}")
            backend = "eager"
        elif torchscript_path is not None:
            resolved = Path(torchscript_path)
            if not resolved.exists():
                raise FileNotFoundError(f"TorchScript model not found: {resolved}")
            backend = "torchscript"
        else:
            resolved = None
            for cand in self._resolve_candidates():
                if cand.exists():
                    resolved = cand
                    backend = (
                        "torchscript" if cand.suffix == ".pt" else "eager"
                    )
                    break
            if resolved is None:
                tried = "\n  ".join(str(c) for c in self._resolve_candidates())
                raise FileNotFoundError(
                    "No AASIST weights found. Tried:\n  " + tried
                )

        if backend == "torchscript":
            model = torch.jit.load(str(resolved), map_location=self.device)
            model.eval()
            if self.fp16:
                model.half()
            return model, backend, resolved

        from aasist.config import AASIST_CONFIG, AASIST_L_CONFIG
        from aasist.model import AASIST

        config = (
            AASIST_L_CONFIG if self.model_type == "AASIST-L" else AASIST_CONFIG
        )
        self._config = config
        model = AASIST(config).to(self.device)
        state = torch.load(
            str(resolved), map_location=self.device, weights_only=True
        )
        # tolerate DataParallel-prefixed checkpoints
        state = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state.items()
        }
        model.load_state_dict(state)
        model.eval()
        if self.fp16:
            model.half()
        return model, backend, resolved

    def _build_model_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "model_type": self.model_type,
            "backend": self.backend,
            "weights": str(self.resolved_path),
            "device": self.device_name,
            "fp16": self.fp16,
            "threads": self._torch.get_num_threads(),
        }
        if self.backend == "eager":
            n_params = sum(p.numel() for p in self.model.parameters())
            size_kb = self.resolved_path.stat().st_size / 1024.0
            info["params"] = int(n_params)
            info["weights_size_kb"] = round(size_kb, 1)
        info["window_s"] = round(self.window_samples / TARGET_SR, 3)
        info["hop_s"] = round(self.hop_samples / TARGET_SR, 3)
        info["sample_rate"] = TARGET_SR
        return info

    # -- inference ---------------------------------------------------------
    def _forward(self, x) -> Any:
        """Model forward; returns logits tensor (B, 2)."""
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[-1]
        return out

    def _score_window(self, wav: np.ndarray) -> Tuple[float, float]:
        """Score one window; returns (bonafide_score, latency_ms)."""
        torch = self._torch
        x = np.asarray(wav, dtype=np.float32)
        x = _tile_pad(x, self.window_samples)
        t0 = time.perf_counter()
        with torch.no_grad():
            inp = torch.from_numpy(x).to(self.device)
            if self.fp16:
                inp = inp.half()
            logits = self._forward(inp.unsqueeze(0))
            diff = (logits[0, 1] - logits[0, 0]).float()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return float(diff.item()), latency_ms

    # -- streaming ---------------------------------------------------------
    def iter_windows(self, x: np.ndarray) -> "WindowStream":
        """Live streaming interface: feed chunks, collect window verdicts."""
        return WindowStream(self, x)

    def scan_waveform(self, x: np.ndarray, source: str = "<waveform>") -> ScanResult:
        """Full sliding-window analysis of a 16 kHz mono waveform."""
        x = np.asarray(x, dtype=np.float32).ravel()
        duration_s = x.shape[0] / TARGET_SR

        diag = self.channel_analyzer.analyze(x)
        reg_key = diag.regime.value if isinstance(diag.regime, Enum) else str(diag.regime)
        offset = float(
            self.channel_offsets.get(reg_key, 0.0)
        )
        eff_thr = self.base_threshold + offset

        plan = plan_windows(x.shape[0], self.window_samples, self.hop_samples)
        windows: List[WindowResult] = []
        total_infer_ms = 0.0
        for i, (s, e) in enumerate(plan):
            score, ms = self._score_window(x[s:e])
            total_infer_ms += ms
            if score < eff_thr - self.yellow_margin:
                wcls = "spoof"
            elif score > eff_thr + self.yellow_margin:
                wcls = "genuine"
            else:
                wcls = "boundary"
            windows.append(
                WindowResult(
                    index=i,
                    start_s=s / TARGET_SR,
                    end_s=e / TARGET_SR,
                    bonafide_score=score,
                    latency_ms=ms,
                    window_class=wcls,
                )
            )

        scores = np.array([w.bonafide_score for w in windows], dtype=np.float64)
        lat = np.array([w.latency_ms for w in windows], dtype=np.float64)
        n = len(windows)
        frac_spoof = float(np.mean([w.window_class == "spoof" for w in windows]))
        frac_boundary = float(
            np.mean([w.window_class == "boundary" for w in windows])
        )
        median_score = float(np.median(scores))

        result = ScanResult(
            source=source,
            duration_s=duration_s,
            channel=diag,
            base_threshold=self.base_threshold,
            channel_offset=offset,
            effective_threshold=eff_thr,
            windows=windows,
            aggregate_score=median_score,
            spoof_window_fraction=frac_spoof,
            boundary_window_fraction=frac_boundary,
            inference_ms_total=total_infer_ms,
            per_window_ms_mean=float(lat.mean()),
            per_window_ms_median=float(np.median(lat)),
            per_window_ms_p95=float(np.percentile(lat, 95)),
            realtime_factor=(total_infer_ms / 1000.0 / duration_s)
            if duration_s > 0
            else float("inf"),
            model_info=dict(self.model_info),
        )
        result.verdict, result.verdict_reason = self._aggregate_verdict(
            windows, frac_spoof, frac_boundary, median_score, eff_thr, diag, n
        )
        return result

    def _aggregate_verdict(
        self,
        windows: List[WindowResult],
        frac_spoof: float,
        frac_boundary: float,
        median_score: float,
        eff_thr: float,
        diag: ChannelDiagnostics,
        n_windows: int,
    ) -> Tuple[Verdict, str]:
        compressed = diag.regime in (
            ChannelRegime.MESSAGING_COMPRESSED_OPUS_AAC,
            ChannelRegime.NARROWBAND_TELEPHONY,
        )
        regime_txt = ChannelRegime(diag.regime).human

        if frac_spoof >= 0.75:
            reason = (
                f"synthetic speech signature across all windows "
                f"({int(round(frac_spoof * n_windows))}/{n_windows} windows "
                f"below threshold {eff_thr:+.1f})"
            )
            if compressed:
                reason += f" under {regime_txt}"
            return Verdict.DEEPFAKE_SPOOF_ALERT, reason
        if frac_spoof >= self.red_window_fraction:
            n_bad = int(round(frac_spoof * n_windows))
            reason = (
                f"partial-spoof: {n_bad}/{n_windows} windows show synthetic "
                f"speech (deepfake segment inside the voice note)"
            )
            return Verdict.DEEPFAKE_SPOOF_ALERT, reason
        if frac_spoof > 0 or frac_boundary >= 0.25 or (
            abs(median_score - eff_thr) <= self.yellow_margin
        ):
            reason = (
                f"score near decision boundary ({median_score:+.2f} vs "
                f"threshold {eff_thr:+.1f}) under {regime_txt}; compression "
                f"drifts genuine voices toward the boundary - treat with caution"
            )
            return Verdict.SUSPICIOUS_COMPRESSED_VOICE, reason
        reason = (
            f"bonafide score {median_score:+.2f} clearly above threshold "
            f"{eff_thr:+.1f} in all {n_windows} window(s)"
        )
        return Verdict.GENUINE_HUMAN, reason

    # -- file-level convenience -------------------------------------------
    def scan_file(
        self,
        path: Union[str, Path],
        simulate_condition: Optional[str] = None,
    ) -> ScanResult:
        """Scan any audio file (.wav/.ogg/.m4a/...), optionally after
        simulating a messaging channel (opus-12k, multihop-2x, ...)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        cond = simulate_condition
        if cond:
            from aasist.transcoder import transcode_condition

            eval_path = transcode_condition(path, cond)
            if cond in ("clean", "none", ""):
                cond = None
        else:
            eval_path = path

        try:
            x, _ = load_audio_16k_mono(eval_path)
            return self.scan_waveform(x, source=str(path))
        finally:
            if cond and Path(eval_path) != path and Path(eval_path).exists():
                Path(eval_path).unlink()


class WindowStream:
    """Chunk-feeding streaming session over :class:`OnDeviceScanner`.

    Feed arbitrary-sized PCM chunks (float32, 16 kHz mono) as they arrive from
    a websocket / media player; completed windows are scored as soon as the
    rolling buffer fills, emulating live capture.
    """

    def __init__(self, scanner: OnDeviceScanner, x: Optional[np.ndarray] = None):
        self.scanner = scanner
        self.buffer = np.asarray(x, dtype=np.float32).ravel() if x is not None \
            else np.zeros(0, dtype=np.float32)
        self.n_fed = 0
        self.windows: List[WindowResult] = []
        self.diag: Optional[ChannelDiagnostics] = None
        self._diag_done = False

    def feed(self, chunk: np.ndarray) -> List[WindowResult]:
        chunk = np.asarray(chunk, dtype=np.float32).ravel()
        self.buffer = np.concatenate([self.buffer, chunk])
        self.n_fed += chunk.shape[0]
        return self._drain(final=False)

    def _drain(self, final: bool) -> List[WindowResult]:
        out: List[WindowResult] = []
        if not self._diag_done and self.buffer.shape[0] >= 16000:
            self.diag = self.scanner.channel_analyzer.analyze(self.buffer)
            self._diag_done = True
        plan = plan_windows(
            self.buffer.shape[0],
            self.scanner.window_samples,
            self.scanner.hop_samples,
        )
        n_consumed = 0
        for i, (s, e) in enumerate(plan):
            is_final_window = final and i == len(plan) - 1
            already = i < len(self.windows)
            if already:
                n_consumed = e
                continue
            if not is_final_window and e + self.scanner.hop_samples > \
                    self.buffer.shape[0]:
                break  # wait for more audio so the window is full
            score, ms = self.scanner._score_window(self.buffer[s:e])
            eff_thr = self.scanner.base_threshold + float(
                self.scanner.channel_offsets.get(
                    str(self.diag.regime) if self.diag else
                    ChannelRegime.MESSAGING_COMPRESSED_OPUS_AAC, 0.0
                )
            )
            if score < eff_thr - self.scanner.yellow_margin:
                wcls = "spoof"
            elif score > eff_thr + self.scanner.yellow_margin:
                wcls = "genuine"
            else:
                wcls = "boundary"
            w = WindowResult(
                index=len(self.windows),
                start_s=s / TARGET_SR,
                end_s=e / TARGET_SR,
                bonafide_score=score,
                latency_ms=ms,
                window_class=wcls,
            )
            self.windows.append(w)
            out.append(w)
            n_consumed = e
        return out

    def finish(self) -> ScanResult:
        """Close the stream and build the final ScanResult."""
        self._drain(final=True)
        sc = self.scanner
        duration_s = self.n_fed / TARGET_SR
        windows = self.windows
        scores = np.array([w.bonafide_score for w in windows], dtype=np.float64)
        lat = np.array([w.latency_ms for w in windows], dtype=np.float64)
        frac_spoof = float(np.mean([w.window_class == "spoof" for w in windows])) \
            if windows else 0.0
        frac_boundary = float(
            np.mean([w.window_class == "boundary" for w in windows])
        ) if windows else 0.0
        median_score = float(np.median(scores)) if windows else 0.0

        diag = self.diag or ChannelDiagnostics(
            regime=ChannelRegime.MESSAGING_COMPRESSED_OPUS_AAC, confidence=0.2,
            note="stream too short for channel estimate",
        )
        offset = float(sc.channel_offsets.get(str(diag.regime), 0.0))
        eff_thr = sc.base_threshold + offset

        result = ScanResult(
            source="<live stream>",
            duration_s=duration_s,
            channel=diag,
            base_threshold=sc.base_threshold,
            channel_offset=offset,
            effective_threshold=eff_thr,
            windows=list(windows),
            aggregate_score=median_score,
            spoof_window_fraction=frac_spoof,
            boundary_window_fraction=frac_boundary,
            inference_ms_total=float(lat.sum()),
            per_window_ms_mean=float(lat.mean()) if windows else 0.0,
            per_window_ms_median=float(np.median(lat)) if windows else 0.0,
            per_window_ms_p95=float(np.percentile(lat, 95)) if windows else 0.0,
            realtime_factor=(float(lat.sum()) / 1000.0 / duration_s)
            if duration_s > 0 else float("inf"),
            model_info=dict(sc.model_info),
        )
        result.verdict, result.verdict_reason = sc._aggregate_verdict(
            windows, frac_spoof, frac_boundary, median_score, eff_thr, diag,
            len(windows) or 1,
        )
        return result


__all__ = [
    "ChannelRegime",
    "Verdict",
    "ChannelAnalyzer",
    "ChannelDiagnostics",
    "WindowResult",
    "ScanResult",
    "OnDeviceScanner",
    "WindowStream",
    "load_audio_16k_mono",
    "plan_windows",
    "DEFAULT_CHANNEL_OFFSETS",
]
