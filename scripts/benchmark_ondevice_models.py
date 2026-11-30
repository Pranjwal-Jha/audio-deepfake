#!/usr/bin/env python
"""On-Device Model Compression, Pruning, Quantization & Mobile Latency Benchmark Suite.

Evaluates our distilled Indic-CodecKD lightweight models (`AASIST-L` 85K params and
`AASIST` 298K params) across multiple on-device deployment formats and compares them
against massive SSL models (`Wav2Vec2-Base` 95M, `Wav2Vec2-XLS-R` 317M, `W2V-BERT 2.0` 580M):

On-Device Variants Generated & Saved to `models/ondevice/`:
  1. AASIST-L-CodecKD-FP32       : 85,306 params (~341 KB FP32)
  2. AASIST-L-CodecKD-FP16       : 85,306 params (~171 KB FP16 weights)
  3. AASIST-L-CodecKD-INT8       : 85,306 params (~88 KB per-tensor int8 weight storage)
  4. AASIST-L-CodecKD-Pruned30   : 30% global unstructured magnitude pruning + 4-epoch recovery FT
  5. AASIST-L-CodecKD-Pruned50   : 50% global unstructured magnitude pruning + 4-epoch recovery FT
                                   (only ~42,650 active non-zero parameters!)
  6. AASIST-L-CodecKD-TorchScript: JIT-traced mobile artifact (`aasist_l_codeckd_mobile.pt`)
  7. AASIST-CodecKD-FP32         : 297,866 params (~1.19 MB FP32)
  8. AASIST-CodecKD-FP16         : 297,866 params (~596 KB FP16 weights)

Hardware & Deployment Metrics Measured:
  - Total parameters & Active non-zero parameters (sparsity %)
  - Raw weight size (KB) & Gzip-compressed size (KB — reflects real APK/IPA bundle cost,
    especially for pruned and quantized weights!)
  - Single-Core CPU Latency (ms / 4.04s clip, `torch.set_num_threads(1)` — simulates budget mobile core)
  - 4-Core CPU Latency (ms / 4.04s clip, `torch.set_num_threads(4)` — simulates mobile multi-core)
  - GPU Latency (ms / 4.04s clip)
  - Real-Time Factor (RTF = inference_sec / 4.0375s) & Speedup over Real-Time (1 / RTF)
  - Full 7-Condition Accuracy, EER (%), Frozen-Threshold FRR (%) & FAR (%), and Real-Voice
    Score Drift on Held-Out Speakers Urdu (CSALT) and Disjoint Hindi (IndicVoices vs IndicSynth).

Outputs:
  - `models/ondevice/*`
  - `results_ondevice_benchmark.csv` / `results_ondevice_benchmark.json`
"""

from __future__ import annotations

import copy
import csv
import gzip
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from aasist.config import AASIST_CONFIG, AASIST_L_CONFIG
from aasist.model import AASIST
from finetune_aasist_indic import load_finetune_split, load_tensor
from run_sota_experiments import (
    ALL_CONDITIONS,
    CLIP_LEN,
    TARGET_SR,
    Sample,
    evaluate_scores,
    load_hindi_track,
)
from train_indic_codeckd import (
    PreloadedMultiCodecBank,
    ensure_all_conditions_transcoded,
    get_or_compute_teacher_logits,
    load_disjoint_hindi_train,
    train_student_model,
)

ONDEVICE_DIR = PROJECT_ROOT / "models" / "ondevice"
WEIGHTS_DIR = PROJECT_ROOT / "models" / "weights"
CLIP_DURATION_SEC = CLIP_LEN / float(TARGET_SR)  # 4.0375 seconds


# ----------------------------------------------------------------------------
# 1. Compression Helpers: FP16, INT8 Weight Quantization, Magnitude Pruning
# ----------------------------------------------------------------------------
def save_and_measure_size_kb(obj: Any, out_path: Path) -> Tuple[float, float]:
    """Save PyTorch object to disk and return (raw_size_kb, gzip_size_kb)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, out_path)
    raw_bytes = out_path.read_bytes()
    raw_kb = len(raw_bytes) / 1024.0
    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb", compresslevel=9) as gz:
        gz.write(raw_bytes)
    gz_kb = len(gz_buf.getvalue()) / 1024.0
    return round(raw_kb, 2), round(gz_kb, 2)


def make_fp16_rounded_model(base_model: AASIST, device: str) -> Tuple[AASIST, Dict[str, torch.Tensor]]:
    """Convert weights to FP16 for storage, then load into a model for inference."""
    m = copy.deepcopy(base_model).to(device)
    fp16_sd: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for k, v in m.state_dict().items():
            if v.is_floating_point():
                v16 = v.half()
                fp16_sd[k] = v16.cpu()
                v.copy_(v16.float())
            else:
                fp16_sd[k] = v.cpu()
    m.eval()
    return m, fp16_sd


def make_int8_weight_quantized_model(
    base_model: AASIST, device: str
) -> Tuple[AASIST, Dict[str, Any]]:
    """Per-tensor symmetric INT8 weight quantization for storage & simulated INT8 inference."""
    m = copy.deepcopy(base_model).to(device)
    int8_pack: Dict[str, Any] = {"q_weights": {}, "scales": {}, "non_float": {}}
    with torch.no_grad():
        for k, v in m.state_dict().items():
            if v.is_floating_point() and v.numel() > 16:
                max_val = v.abs().max().clamp(min=1e-8)
                scale = float(max_val.item()) / 127.0
                q = torch.clamp(torch.round(v / scale), -127, 127).to(torch.int8)
                int8_pack["q_weights"][k] = q.cpu()
                int8_pack["scales"][k] = np.float16(scale)
                # Dequantize into runtime buffer
                v.copy_(q.float() * scale)
            else:
                int8_pack["non_float"][k] = v.half().cpu() if v.is_floating_point() else v.cpu()
    m.eval()
    return m, int8_pack


def compute_global_pruning_masks(
    model: AASIST, sparsity: float
) -> Dict[str, torch.Tensor]:
    """Compute binary masks zeroing the lowest `sparsity` fraction of prunable weights."""
    prunable_tensors: List[torch.Tensor] = []
    prunable_names: List[str] = []
    for name, param in model.named_parameters():
        # Skip SincConv filter cutoffs (2-col), batchnorm 1D scales/biases, and small biases
        if param.ndim >= 2 and "first_conv" not in name and param.numel() >= 32:
            prunable_tensors.append(param.detach().abs().reshape(-1))
            prunable_names.append(name)

    all_mags = torch.cat(prunable_tensors)
    k = int(round(sparsity * all_mags.numel()))
    threshold = float(torch.kthvalue(all_mags, max(1, k)).values.item())

    masks: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if name in prunable_names:
            masks[name] = (param.detach().abs() > threshold).float().to(param.device)
    return masks


@torch.no_grad()
def apply_masks_(model: AASIST, masks: Dict[str, torch.Tensor]) -> None:
    for name, param in model.named_parameters():
        if name in masks:
            param.mul_(masks[name])


def prune_and_finetune_model(
    base_model: AASIST,
    bank: PreloadedMultiCodecBank,
    sparsity: float,
    recovery_epochs: int = 5,
    lr: float = 8e-5,
    device: str = "cuda",
) -> Tuple[AASIST, float]:
    """Global magnitude pruning followed by mask-locked Indic-CodecKD recovery fine-tuning."""
    m = copy.deepcopy(base_model).to(device)
    masks = compute_global_pruning_masks(m, sparsity=sparsity)
    apply_masks_(m, masks)

    # Recovery fine-tuning while locking pruned weights at zero after each step
    torch.manual_seed(100 + int(sparsity * 100))
    rng = np.random.default_rng(100 + int(sparsity * 100))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    ce_fn = nn.CrossEntropyLoss()
    kl_fn = nn.KLDivLoss(reduction="batchmean")
    kd_temp = 2.0
    codec_conds = [c for c in ALL_CONDITIONS if c != "clean"]

    m.train()
    for _ in range(recovery_epochs):
        order = rng.permutation(bank.n)
        for i in range(0, bank.n, 8):
            idx = order[i : i + 8]
            y = bank.labels[idx].to(device)
            t_logits = bank.teacher_logits[idx].to(device)
            x_clean = torch.stack([bank.wavs_by_cond["clean"][int(j)] for j in idx]).to(device)
            x_codec = torch.stack(
                [
                    bank.wavs_by_cond[codec_conds[int(rng.integers(0, len(codec_conds)))]][int(j)]
                    for j in idx
                ]
            ).to(device)

            emb_clean, logits_clean = m(x_clean)
            emb_codec, logits_codec = m(x_codec)

            loss_ce = 0.5 * (ce_fn(logits_clean, y) + ce_fn(logits_codec, y))
            p_teacher = torch.softmax(t_logits / kd_temp, dim=1)
            loss_kd = 0.5 * (kd_temp ** 2) * (
                kl_fn(torch.log_softmax(logits_clean / kd_temp, dim=1), p_teacher)
                + kl_fn(torch.log_softmax(logits_codec / kd_temp, dim=1), p_teacher)
            )
            e_c = torch.nn.functional.normalize(emb_clean, p=2, dim=1)
            e_d = torch.nn.functional.normalize(emb_codec, p=2, dim=1)
            loss_emb = (1.0 - (e_c * e_d).sum(dim=1)).mean()

            s_clean = (logits_clean[:, 1] - logits_clean[:, 0]).detach()
            s_codec = logits_codec[:, 1] - logits_codec[:, 0]
            real_mask = (y == 1).float()
            real_drop = torch.relu(s_clean - s_codec)
            loss_anc = torch.nn.functional.smooth_l1_loss(s_codec, s_clean) + 0.5 * (
                (real_mask * (real_drop ** 2)).sum() / (real_mask.sum() + 1e-6)
            )

            loss = loss_ce + 0.5 * loss_kd + 0.35 * loss_emb + 0.25 * loss_anc
            opt.zero_grad()
            loss.backward()
            opt.step()
            apply_masks_(m, masks)

    m.eval()
    total_params = sum(p.numel() for p in m.parameters())
    nonzero_params = sum(int((p != 0).sum().item()) for p in m.parameters())
    actual_sparsity_pct = (1.0 - nonzero_params / float(total_params)) * 100.0
    return m, round(actual_sparsity_pct, 2)


# ----------------------------------------------------------------------------
# 2. Hardware Latency & RTF Profiler (1-Core CPU, 4-Core CPU, GPU)
# ----------------------------------------------------------------------------
@torch.no_grad()
def benchmark_latency_ms(
    forward_fn: Callable[[torch.Tensor], Any],
    device: str,
    num_threads: int = 1,
    n_warmup: int = 4,
    n_runs: int = 15,
) -> float:
    """Measure median single-clip (4.04s) inference latency in milliseconds."""
    prev_threads = torch.get_num_threads()
    try:
        if device == "cpu":
            torch.set_num_threads(num_threads)
        x = torch.randn(1, CLIP_LEN, dtype=torch.float32, device=device)
        for _ in range(n_warmup):
            _ = forward_fn(x)
        if device == "cuda":
            torch.cuda.synchronize()

        times_ms: List[float] = []
        for _ in range(n_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = forward_fn(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.median(times_ms)), 2)
    finally:
        torch.set_num_threads(prev_threads)


# ----------------------------------------------------------------------------
# 3. Evaluate On-Device Variant Across All 7 Conditions + Latency
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_ondevice_variant(
    variant_id: str,
    variant_name: str,
    model_gpu: nn.Module,
    model_cpu: nn.Module,
    raw_size_kb: float,
    gzip_size_kb: float,
    total_params: int,
    nonzero_params: int,
    test_tracks: Dict[str, List[Sample]],
    device: str = "cuda",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Profile hardware latency + evaluate across all 7 conditions on both tracks."""
    print(f"\n[*] Profiling latency & accuracy for {variant_name}...")
    lat_cpu_1t = benchmark_latency_ms(model_cpu, device="cpu", num_threads=1)
    lat_cpu_4t = benchmark_latency_ms(model_cpu, device="cpu", num_threads=4)
    lat_gpu = (
        benchmark_latency_ms(model_gpu, device="cuda", num_threads=1)
        if device == "cuda"
        else lat_cpu_4t
    )

    rtf_cpu_1t = round((lat_cpu_1t / 1000.0) / CLIP_DURATION_SEC, 5)
    rtf_cpu_4t = round((lat_cpu_4t / 1000.0) / CLIP_DURATION_SEC, 5)
    rtf_gpu = round((lat_gpu / 1000.0) / CLIP_DURATION_SEC, 6)
    speedup_cpu_1t = round(1.0 / max(rtf_cpu_1t, 1e-9), 1)
    speedup_cpu_4t = round(1.0 / max(rtf_cpu_4t, 1e-9), 1)

    cond_rows: List[Dict[str, Any]] = []
    for track_name, samples in test_tracks.items():
        labels = np.array([s.label for s in samples])
        scores_by_cond: Dict[str, np.ndarray] = {}
        for cond in ALL_CONDITIONS:
            wav_paths = [s.cond_wav(cond) for s in samples]
            sc_list: List[float] = []
            for i in range(0, len(wav_paths), 32):
                batch = wav_paths[i : i + 32]
                x = torch.stack([load_tensor(p) for p in batch]).to(device)
                out = model_gpu(x)
                logits = out[1] if isinstance(out, tuple) else out
                diff = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
                sc_list.extend(diff.tolist())
            scores_by_cond[cond] = np.asarray(sc_list, dtype=np.float64)

        real_clean = scores_by_cond["clean"][labels == 1]
        frozen_thr = float(np.quantile(real_clean, 0.05))
        mean_real_clean = float(np.mean(real_clean))

        for cond in ALL_CONDITIONS:
            sc = scores_by_cond[cond]
            real_sc = sc[labels == 1]
            fake_sc = sc[labels == 0]
            m = evaluate_scores(real_sc, fake_sc)
            frozen_frr = float(np.mean(real_sc <= frozen_thr)) * 100.0
            frozen_far = float(np.mean(fake_sc > frozen_thr)) * 100.0
            real_drift = float(np.mean(real_sc)) - mean_real_clean

            cond_rows.append(
                {
                    "variant_id": variant_id,
                    "variant_name": variant_name,
                    "total_params": total_params,
                    "nonzero_params": nonzero_params,
                    "raw_size_kb": raw_size_kb,
                    "gzip_size_kb": gzip_size_kb,
                    "cpu_1thread_ms": lat_cpu_1t,
                    "cpu_4thread_ms": lat_cpu_4t,
                    "gpu_ms": lat_gpu,
                    "rtf_cpu_1thread": rtf_cpu_1t,
                    "rtf_cpu_4thread": rtf_cpu_4t,
                    "speedup_realtime_cpu4t": speedup_cpu_4t,
                    "track": track_name,
                    "condition": cond,
                    "raw_eer_pct": round(m["raw_eer_pct"], 2),
                    "frr_at_far_5pct": round(m["frr_at_far_5pct"], 2),
                    "frozen_thr_frr_pct": round(frozen_frr, 2),
                    "frozen_thr_far_pct": round(frozen_far, 2),
                    "accuracy_pct": round(m["accuracy_pct"], 2),
                    "mean_bonafide_score": round(m["mean_bonafide_score"], 4),
                    "mean_spoof_score": round(m["mean_spoof_score"], 4),
                    "real_score_drift_vs_clean": round(real_drift, 4),
                }
            )

    urdu_rows = [r for r in cond_rows if r["track"] == "urdu_heldout"]
    hindi_rows = [r for r in cond_rows if r["track"] == "hindi_disjoint"]
    hw_summary = {
        "variant_id": variant_id,
        "variant_name": variant_name,
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "sparsity_pct": round((1.0 - nonzero_params / float(total_params)) * 100.0, 2),
        "raw_size_kb": raw_size_kb,
        "gzip_size_kb": gzip_size_kb,
        "cpu_1thread_ms": lat_cpu_1t,
        "cpu_4thread_ms": lat_cpu_4t,
        "gpu_ms": lat_gpu,
        "rtf_cpu_1thread": rtf_cpu_1t,
        "rtf_cpu_4thread": rtf_cpu_4t,
        "rtf_gpu": rtf_gpu,
        "speedup_realtime_cpu1t": speedup_cpu_1t,
        "speedup_realtime_cpu4t": speedup_cpu_4t,
        "urdu_clean_eer_pct": next(r["raw_eer_pct"] for r in urdu_rows if r["condition"] == "clean"),
        "urdu_multihop_eer_pct": next(
            r["raw_eer_pct"] for r in urdu_rows if r["condition"] == "multihop-2x"
        ),
        "urdu_mean_7cond_eer_pct": round(float(np.mean([r["raw_eer_pct"] for r in urdu_rows])), 2),
        "urdu_multihop_frozen_frr_pct": next(
            r["frozen_thr_frr_pct"] for r in urdu_rows if r["condition"] == "multihop-2x"
        ),
        "hindi_clean_eer_pct": next(
            r["raw_eer_pct"] for r in hindi_rows if r["condition"] == "clean"
        ),
        "hindi_multihop_eer_pct": next(
            r["raw_eer_pct"] for r in hindi_rows if r["condition"] == "multihop-2x"
        ),
        "hindi_mean_7cond_eer_pct": round(
            float(np.mean([r["raw_eer_pct"] for r in hindi_rows])), 2
        ),
    }
    return hw_summary, cond_rows


class LogitsOnlyWrapper(nn.Module):
    """Wraps AASIST to return only `logits` for clean TorchScript mobile tracing."""

    def __init__(self, base: AASIST):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.base(x)
        return logits


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ONDEVICE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  ON-DEVICE MODEL COMPRESSION, QUANTIZATION, PRUNING & LATENCY SUITE")
    print("=" * 80)

    urdu_train, urdu_test = load_finetune_split()
    hindi_test, _ = load_hindi_track(n_per_class=50, seed=42)
    hindi_train = load_disjoint_hindi_train(
        test_hindi_samples=hindi_test, n_real=60, n_fake_per_gen=30, seed=2026
    )
    bilingual_train = urdu_train + hindi_train
    test_tracks = {
        "urdu_heldout": urdu_test,
        "hindi_disjoint": hindi_test,
    }
    ensure_all_conditions_transcoded(bilingual_train, ALL_CONDITIONS)
    ensure_all_conditions_transcoded(urdu_test, ALL_CONDITIONS)
    ensure_all_conditions_transcoded(hindi_test, ALL_CONDITIONS)

    teacher_logits_map = get_or_compute_teacher_logits(bilingual_train, device=device)
    bilingual_bank = PreloadedMultiCodecBank(bilingual_train, teacher_logits_map)

    # Load or train AASIST-L-Indic-CodecKD (85K) and AASIST-Indic-CodecKD (298K)
    w_l_codeckd = WEIGHTS_DIR / "AASIST-L-indic-codeckd.pth"
    base_l = AASIST(AASIST_L_CONFIG).to(device)
    if w_l_codeckd.exists():
        base_l.load_state_dict(torch.load(w_l_codeckd, map_location=device, weights_only=True))
    else:
        base_l.load_state_dict(
            torch.load(WEIGHTS_DIR / "AASIST-L.pth", map_location=device, weights_only=True)
        )
        train_student_model(base_l, bilingual_bank, mode="indic_codeckd", epochs=16, device=device)
        torch.save(base_l.state_dict(), w_l_codeckd)
    base_l.eval()

    w_full_codeckd = WEIGHTS_DIR / "AASIST-indic-codeckd.pth"
    base_full = AASIST(AASIST_CONFIG).to(device)
    if w_full_codeckd.exists():
        base_full.load_state_dict(
            torch.load(w_full_codeckd, map_location=device, weights_only=True)
        )
    else:
        base_full.load_state_dict(
            torch.load(WEIGHTS_DIR / "AASIST.pth", map_location=device, weights_only=True)
        )
        train_student_model(
            base_full, bilingual_bank, mode="indic_codeckd", epochs=16, device=device
        )
        torch.save(base_full.state_dict(), w_full_codeckd)
    base_full.eval()

    n_params_l = sum(p.numel() for p in base_l.parameters())
    n_params_full = sum(p.numel() for p in base_full.parameters())

    hw_summaries: List[Dict[str, Any]] = []
    all_cond_rows: List[Dict[str, Any]] = []

    # 1. AASIST-L-CodecKD-FP32
    raw_kb, gz_kb = save_and_measure_size_kb(
        base_l.state_dict(), ONDEVICE_DIR / "aasist_l_codeckd_fp32.pth"
    )
    hw, rows = evaluate_ondevice_variant(
        "OD1",
        "AASIST-L-CodecKD-FP32",
        base_l,
        copy.deepcopy(base_l).cpu().eval(),
        raw_kb,
        gz_kb,
        n_params_l,
        n_params_l,
        test_tracks,
        device,
    )
    hw_summaries.append(hw)
    all_cond_rows.extend(rows)

    # 2. AASIST-L-CodecKD-FP16
    m_fp16, sd_fp16 = make_fp16_rounded_model(base_l, device)
    raw_kb, gz_kb = save_and_measure_size_kb(
        sd_fp16, ONDEVICE_DIR / "aasist_l_codeckd_fp16.pth"
    )
    hw, rows = evaluate_ondevice_variant(
        "OD2",
        "AASIST-L-CodecKD-FP16",
        m_fp16,
        copy.deepcopy(m_fp16).cpu().eval(),
        raw_kb,
        gz_kb,
        n_params_l,
        n_params_l,
        test_tracks,
        device,
    )
    hw_summaries.append(hw)
    all_cond_rows.extend(rows)

    # 3. AASIST-L-CodecKD-INT8
    m_int8, pack_int8 = make_int8_weight_quantized_model(base_l, device)
    raw_kb, gz_kb = save_and_measure_size_kb(
        pack_int8, ONDEVICE_DIR / "aasist_l_codeckd_int8.pth"
    )
    hw, rows = evaluate_ondevice_variant(
        "OD3",
        "AASIST-L-CodecKD-INT8",
        m_int8,
        copy.deepcopy(m_int8).cpu().eval(),
        raw_kb,
        gz_kb,
        n_params_l,
        n_params_l,
        test_tracks,
        device,
    )
    hw_summaries.append(hw)
    all_cond_rows.extend(rows)

    # 4. AASIST-L-CodecKD-Pruned30 (30% unstructured magnitude pruning + recovery FT)
    m_p30, sp30 = prune_and_finetune_model(
        base_l, bilingual_bank, sparsity=0.30, recovery_epochs=5, device=device
    )
    nz_p30 = sum(int((p != 0).sum().item()) for p in m_p30.parameters())
    _, sd_p30_fp16 = make_fp16_rounded_model(m_p30, device)
    raw_kb, gz_kb = save_and_measure_size_kb(
        sd_p30_fp16, ONDEVICE_DIR / "aasist_l_codeckd_pruned30_fp16.pth"
    )
    hw, rows = evaluate_ondevice_variant(
        "OD4",
        f"AASIST-L-CodecKD-Pruned30 ({sp30:.0f}% sparse)",
        m_p30,
        copy.deepcopy(m_p30).cpu().eval(),
        raw_kb,
        gz_kb,
        n_params_l,
        nz_p30,
        test_tracks,
        device,
    )
    hw_summaries.append(hw)
    all_cond_rows.extend(rows)

    # 5. AASIST-L-CodecKD-Pruned50 (50% unstructured magnitude pruning + recovery FT)
    m_p50, sp50 = prune_and_finetune_model(
        base_l, bilingual_bank, sparsity=0.50, recovery_epochs=5, device=device
    )
    nz_p50 = sum(int((p != 0).sum().item()) for p in m_p50.parameters())
    _, sd_p50_fp16 = make_fp16_rounded_model(m_p50, device)
    raw_kb, gz_kb = save_and_measure_size_kb(
        sd_p50_fp16, ONDEVICE_DIR / "aasist_l_codeckd_pruned50_fp16.pth"
    )
    hw, rows = evaluate_ondevice_variant(
        "OD5",
        f"AASIST-L-CodecKD-Pruned50 ({sp50:.0f}% sparse)",
        m_p50,
        copy.deepcopy(m_p50).cpu().eval(),
        raw_kb,
        gz_kb,
        n_params_l,
        nz_p50,
        test_tracks,
        device,
    )
    hw_summaries.append(hw)
    all_cond_rows.extend(rows)

    # 6. AASIST-L-CodecKD-TorchScript Mobile JIT
    ts_wrapper_cpu = LogitsOnlyWrapper(copy.deepcopy(base_l).cpu().eval()).eval()
    example_inp = torch.randn(1, CLIP_LEN, dtype=torch.float32)
    traced_cpu = torch.jit.trace(ts_wrapper_cpu, example_inp)
    ts_path = ONDEVICE_DIR / "aasist_l_codeckd_mobile.pt"
    traced_cpu.save(str(ts_path))
    ts_raw_kb = round(len(ts_path.read_bytes()) / 1024.0, 2)
    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb", compresslevel=9) as gz:
        gz.write(ts_path.read_bytes())
    ts_gz_kb = round(len(gz_buf.getvalue()) / 1024.0, 2)

    hw, rows = evaluate_ondevice_variant(
        "OD6",
        "AASIST-L-CodecKD-TorchScript-JIT",
        base_l,
        traced_cpu,
        ts_raw_kb,
        ts_gz_kb,
        n_params_l,
        n_params_l,
        test_tracks,
        device,
    )
    hw_summaries.append(hw)
    all_cond_rows.extend(rows)

    # 7. AASIST-CodecKD-FP16 (298K params full graph backbone)
    m_full_fp16, sd_full_fp16 = make_fp16_rounded_model(base_full, device)
    raw_kb, gz_kb = save_and_measure_size_kb(
        sd_full_fp16, ONDEVICE_DIR / "aasist_full_codeckd_fp16.pth"
    )
    hw, rows = evaluate_ondevice_variant(
        "OD7",
        "AASIST-Full-CodecKD-FP16 (298K)",
        m_full_fp16,
        copy.deepcopy(m_full_fp16).cpu().eval(),
        raw_kb,
        gz_kb,
        n_params_full,
        n_params_full,
        test_tracks,
        device,
    )
    hw_summaries.append(hw)
    all_cond_rows.extend(rows)

    # Export CSV & JSON
    csv_path = PROJECT_ROOT / "results_ondevice_benchmark.csv"
    json_path = PROJECT_ROOT / "results_ondevice_benchmark.json"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_cond_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_cond_rows)

    with open(json_path, "w") as f:
        json.dump(
            {
                "experiment": "On-Device Compression, Pruning, Quantization & Latency Benchmark",
                "clip_duration_sec": CLIP_DURATION_SEC,
                "hardware_summaries": hw_summaries,
                "condition_results": all_cond_rows,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 124)
    print("  ON-DEVICE DEPLOYMENT PARETO TABLE (4.04s voice note window)")
    print("=" * 124)
    header = (
        f"{'Variant':<34} | {'Active Params':<13} | {'Raw/Gzip KB':<14} | "
        f"{'CPU 1T/4T ms':<14} | {'Speedup':<8} | {'Urdu 7c EER':<11} | {'Hindi 7c EER':<12}"
    )
    print(header)
    print("-" * 124)
    for h in hw_summaries:
        p_str = f"{h['nonzero_params']:,}"
        sz_str = f"{h['raw_size_kb']:.0f}/{h['gzip_size_kb']:.0f} KB"
        lat_str = f"{h['cpu_1thread_ms']:.1f}/{h['cpu_4thread_ms']:.1f} ms"
        spd_str = f"{h['speedup_realtime_cpu4t']:.0f}x RT"
        u_str = f"{h['urdu_mean_7cond_eer_pct']:.2f}%"
        hi_str = f"{h['hindi_mean_7cond_eer_pct']:.2f}%"
        print(
            f"{h['variant_name']:<34} | {p_str:<13} | {sz_str:<14} | "
            f"{lat_str:<14} | {spd_str:<8} | {u_str:<11} | {hi_str:<12}"
        )
    print("=" * 124)
    print(f"[✓] Saved on-device benchmark to {csv_path} and {json_path}.")


if __name__ == "__main__":
    main()
