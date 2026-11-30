# B.Tech Major Project — Persistent Research Directive & Lab Notebook

**Saved:** 29 November 2026  
**Purpose:** Persist user instructions across context windows and track open-ended research trajectories, experiments, model artifacts, and breakthroughs.

---

## 1. User Directive (Saved Verbatim Context)

- **Core Problem:** Audio deepfake detection for Indic languages (Hindi, Urdu, etc.) after compression and channel artifacts (WhatsApp/Telegram Opus 12–32 kbps, iOS AAC 32 kbps, multi-hop forwarding, telephony band-limiting).
- **Goal:** Use remaining OpenCode quota (and subagents, including `google/gemini-4-hydrogen` / `opencode-go/glm-5.3`) to produce genuine algorithmic insights, breakthroughs, and working deliverables for the B.Tech Major Project.
- **Technical Directions Requested:**
  1. **Fine-tuning / SFT / Combining Models / Knowledge Distillation:** Bridge the gap between massive Indic-tuned SOTA models (`Urdu-W2V-BERT-Finetuned`, 580M params, 2.3 GB, `0–6%` EER on Urdu & `4–8%` EER on Hindi) and tiny models (`AASIST-L`, 85K params; `AASIST`, 298K params).
  2. **Solving the Real-Voice FRR Drift under Compression:** Eliminate the asymmetric score collapse where genuine compressed human voices drift by `-2.0` logits toward the fake boundary under 2-hop WhatsApp forwarding and low-bitrate Opus.
  3. **On-Device / Edge Real-Time Models (Distilled / Quantized / Pruned):** Produce ultra-lightweight on-device model variants (FP16, INT8/Dynamic Quantized, Pruned, TorchScript/ONNX) with minimal latency/RAM overhead that can run on a smartphone in real time to warn a user that an incoming WhatsApp/Telegram voice note is a deepfake.
  4. **Compute Guidance:** Prefer local RTX 4060 Laptop GPU (8 GB VRAM); RunPod MCP is attached if needed, but avoid unnecessary GPU spend on RunPod.
  5. **Documentation:** Save all open-ended research, ablations, mathematical formulations, and findings in a clear research document (`OPEN_ENDED_RESEARCH_BREAKTHROUGHS.md`) for the user to read later.

---

## 2. Active Research Trajectories & Execution Plan

### Trajectory A — Teacher–Student Cross-Lingual Knowledge Distillation + Paired Codec-Consistency Loss (`Indic-CodecKD`)
- **Hypothesis:** In `EXPERIMENT_REPORT.md` (§5.2), naive 50% codec augmentation on 120 samples failed to prevent real human voice scores from dropping `-2.01` logits under 2-hop WhatsApp forwarding (`multihop-2x`), causing frozen-threshold FRR to climb from `6.7% → 16.7%`.
- **Breakthrough Method (`Indic-CodecKD`):**
  1. **Bilingual Training Corpus (Urdu + Hindi):** Scale training data to a speaker-disjoint bilingual set combining **CSALT Urdu** (Bonafide vs. VITS + Tacotron) AND **Hindi** (`IndicVoices` Real vs. `IndicSynth` XTTS-v2 + FreeVC-24 Fake), strictly disjoint from the evaluation benchmark samples!
  2. **580M Teacher Pre-Extraction (`Urdu-W2V-BERT-Finetuned`):** Cache the soft log-odds / probability targets from the 580M-parameter `Urdu-W2V-BERT-Finetuned` teacher on the training clips.
  3. **Paired Multi-Codec Consistency + Hard-Positive Margin Objective ($\mathcal{L}_{\text{total}}$):**
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(y, \hat{y}_{\text{codec}}) + \alpha \cdot \mathcal{L}_{\text{KD}}(\hat{y}_{\text{student}}, \hat{y}_{\text{teacher}}) + \beta \cdot \mathcal{L}_{\text{embed-cons}}\big(e(x_{\text{clean}}), e(x_{\text{codec}})\big) + \gamma \cdot \mathcal{L}_{\text{bonafide-anchor}}\big(s(x_{\text{clean}}), s(x_{\text{codec}}), y=1\big)$$
     where $\mathcal{L}_{\text{bonafide-anchor}}$ explicitly penalizes any downward drift in the bonafide log-odds score $s(x) = \text{logit}_1 - \text{logit}_0$ when a real voice ($y=1$) is compressed through `opus-12k`, `opus-16k`, `aac-32k`, `multihop-2x`, or `telephony-opus16k`!
  4. **Ablation Study:** Compare 5 variants of `AASIST-L` (85K params) and `AASIST` (298K params) on held-out **Urdu AND Hindi** across all **7 channel conditions**:
     - `V0`: Zero-Shot Pretrained (ASVspoof 2019 LA)
     - `V1`: Clean Bilingual Fine-Tuned ($\mathcal{L}_{\text{CE}}$ on clean audio only)
     - `V2`: Naive Codec-Augmented Fine-Tuned ($\mathcal{L}_{\text{CE}}$ on random codec mix)
     - `V3`: Teacher–Student Knowledge Distilled ($\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{KD}}$ from 580M W2V-BERT)
     - `V4`: **`Indic-CodecKD` (Full Proposed Method: $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{KD}} + \mathcal{L}_{\text{embed-cons}} + \mathcal{L}_{\text{bonafide-anchor}}$)**

### Trajectory B — On-Device Model Compression, Quantization, Pruning & Mobile Latency Benchmark
- Take our best `Indic-CodecKD` `AASIST-L` (85K params) and `AASIST` (298K params) models and create an on-device deployment suite (`scripts/ondevice_compression_and_bench.py`):
  1. **FP32 Baseline** (`~340 KB` for `AASIST-L`)
  2. **FP16 Half-Precision** (`~170 KB` for `AASIST-L`)
  3. **Magnitude-Pruned + Fine-Tuned (`30%` and `50%` weight sparsity)** (`AASIST-L-Pruned50`, effective non-zero footprint `~85 KB` compressed)
  4. **ONNX Runtime FP32 & INT8 Dynamic Quantized / TorchScript Mobile `.pt`** exports (`models/ondevice/`)
  5. **Comprehensive Hardware Benchmark Table:** Compare parameter count, disk size (KB/MB), CPU single-thread latency (ms — simulating budget smartphone single core), CPU 4-thread latency (ms), GPU latency (ms), Real-Time Factor (RTF), peak memory (MB), and 7-channel Urdu/Hindi EER & FRR against `Wav2Vec2-Base` (95M), `Wav2Vec2-XLSR` (317M), and `W2V-BERT 2.0` (580M).

### Trajectory C — Test-Time Codec-Adaptive Score Calibration & Real-Time Voice-Note Early-Warning Scanner
- **Insight:** Can a detector automatically estimate high-frequency roll-off / codec compression severity from the input waveform's spectral flatness & high-band energy ratio ($3.4\text{--}8\text{ kHz}$ vs $0.3\text{--}3.4\text{ kHz}$) and dynamically adjust the decision threshold (or combine `AASIST-L` graph score with a lightweight spectral artifact head)?
- Build and test:
  1. **Spectral-Channel Prior Calibration (`Codec-Adaptive Thresholding`)** — measures if an incoming clip is narrowband/telephony or heavily low-passed by multi-hop Opus and shifts the operating threshold to prevent real-voice false rejections!
  2. **Real-Time Streaming Voice-Note Alert CLI (`scripts/realtime_voice_note_scanner.py`)** — processes any incoming WhatsApp `.ogg` / Telegram `.m4a` / `.wav` file in streaming chunks, reports per-chunk probabilities, latency, RTF, and a final human-readable warning banner.

## 3. Completed Deliverables & Verified Outcomes (30 Nov 2026)

- **Trajectory A (`Indic-CodecKD` Bilingual Teacher–Student Distillation & Paired Codec-Consistency):** ✅ **COMPLETED** (`scripts/train_indic_codeckd.py`, `results_codeckd_ablation.csv`/`.json`, `models/weights/AASIST-L-indic-codeckd.pth`, `models/weights/AASIST-indic-codeckd.pth`).
  - Slashed Held-Out Speakers Urdu EER from `46.7–60.0%` down to **`0.00%` across all 7 conditions** (`clean`, `opus-12k`, `opus-16k`, `opus-32k`, `aac-32k`, `multihop-2x`, `telephony-opus16k`).
  - Reversed negative real-voice score drift (`-1.56` to `-2.56` logits → `+0.16` to `+0.63` logits), reducing frozen-threshold `FRR` on `multihop-2x` and `opus-12k` down to `3.33%` at `0.0% FAR`.
  - Slashed Disjoint Hindi EER from `54.0–60.0%` down to **`6.0–10.0%` (`AASIST-L` 85K)** and **`6.0–8.0%` (`AASIST` 298K, `6.57%` 7-condition mean EER)** — matching the 580M `W2V-BERT` teacher at `1,947×`–`6,800×` smaller size!
- **Trajectory B (On-Device Quantization, 30%/50% Magnitude Pruning, TorchScript & Hardware Latency Benchmark):** ✅ **COMPLETED** (`scripts/benchmark_ondevice_models.py`, `results_ondevice_benchmark.csv`/`.json`, `models/ondevice/*`).
  - `AASIST-L-CodecKD-INT8`: **`95.5 KB` gzipped** (`<100 KB`), `0.00%` Urdu 7-cond EER, `8.00%` Hindi 7-cond EER, `276.1 ms` on 4-core CPU (`14.6×` faster than real-time).
  - `AASIST-L-CodecKD-Pruned50`: **`43,958` active parameters** (`48.5%` sparse, `114.8 KB` gzipped), `0.00%` Urdu 7-cond EER, **`7.14%` Hindi 7-cond EER (`4.0%` on Hindi `multihop-2x`!)**.
- **Trajectory C (Real-Time Voice-Note Early-Warning Scanner & CLI):** ✅ **COMPLETED** (`aasist/ondevice_scanner.py`, `scripts/realtime_voice_note_scanner.py`, `results_scanner_demo.json`).
  - Achieved **`96.9%` warning accuracy across 256 live scans** on CPU (`302.3 ms` median per 4.04s window, `RTF = 0.0749`, `0.56 ms` channel diagnostics) and **`2/2` (`100%`) detection of spliced partial-spoof voice notes**.
- **Trajectory D (168-Cell Per-Generator Vulnerability, 17-Speaker $F_0$ Pitch-Polarization, & Acoustic Codec Forensics):** ✅ **COMPLETED**
  - `GENERATOR_AND_ENSEMBLE_INSIGHTS.md` + `results_generator_and_ensemble.csv`/`.json` — 6 models × 7 codecs × 4 generators; 2-fold Platt log-odds fusion; 17-speaker pitch-polarization law.
  - `CODEC_FORENSICS_FINDINGS.md` + `results_codec_forensics.csv`/`.json` (2,886 rows, 3,500 per-clip vectors) — acoustic explanation of the real-voice collapse: the discriminative energy sits in **3.4–8 kHz**, which telephony + Opus deletes (6–8 kHz goes to **exactly 0.0** for fakes, `1e-5` for real; real-vs-fake absolute margin falls 85%). Blind channel classifier reaches only **56.9%** 3-way accuracy, and **even an oracle channel label cannot fix the FRR/FAR trade-off** (`ΔFRR +4.2 pp` for `ΔFAR −2.4 pp`) — score-shift calibration inflates `FAR` by **+13.6 pp**. This is the empirical proof that the drift must be *trained* away, not calibrated away.
- **Trajectory E (Documentation & Reproducibility):** ✅ **COMPLETED**
  - `OPEN_ENDED_RESEARCH_BREAKTHROUGHS.md` — master monograph tying all four trajectories together.
  - `README.md` — rewritten with headline results, documented artifact tree, scanner + API quick-start, and the metric-reading guidance (EER vs FRR@FAR vs frozen-threshold FRR).

---

## 4. Known Limits & Honest Negatives (defend these, do not hide them)

1. **Test-time adaptation is a dead end (proven, not assumed).** Oracle channel labels still worsen FRR/FAR (`CODEC_FORENSICS_FINDINGS.md` §3.2). Do not propose "just calibrate the threshold" in the paper.
2. **Training-set scale is small.** 240 clean bilingual clips (1,680 waveforms). Enough to isolate the mechanism and beat zero-shot cleanly (gaps of 40+ points), not enough to claim absolute SOTA. Published Indic fine-tunes use 10⁴–10⁵ utterances.
3. **AASIST-L vs AASIST trade on Hindi.** The 85 K student is slightly *worse* than its own zero-shot on clean Hindi (10.0% vs 6.0% EER at M5 vs M2) while being far better under every compressed condition. The 298 K student (M6) dominates on both. Report M6 as the accuracy ceiling and M5/INT8 as the deployment point.
4. **Telephony shifts scores upward for everyone.** Under `telephony-opus16k` the `Indic-CodecKD` models show `+3.3` to `+4.5` logit drift rather than ~0. EER and rank metrics are unaffected (`0.00%`), but any threshold must be re-anchored per regime. Document this as calibration guidance, not as a failure.
5. **The blind channel classifier is weak between `clean` / `opus-32k` / `aac-32k`** (34–43% recall). Keep it for telephony detection (81.5%), do not claim general codec identification.

