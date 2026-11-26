# Experiment Execution Plan (`plan.md`) — Indic Audio Deepfake Detection Under Messaging Compression

**Target Executor:** `opencode-go/glm-5.3`  
**Goal:** Generate concrete experimental tables, metrics (`EER`, `FRR @ fixed FAR`, `FAR`, `Accuracy`, score polarity audit), and a teacher-ready summary (`EXPERIMENT_REPORT.md` + `results_sota_indic.csv`) before the Google Meet.

---

## 0. Context & Key Diagnostic Discovery (Read First!)

From `ai.md` and our codebase inspection (`scripts/benchmark_indic.py` and `results.csv`):
1. **Why `results.csv` had 87–93% EER on AASIST:**
   - `scripts/benchmark_indic.py` paired **Real** speech from `ai4bharat/IndicVoices` (spontaneous, noisy field/mobile recordings) against **Fake** speech from `vdivyasharma/IndicSynth` (studio-clean synthetic speech from XTTS-v2, VITS, FreeVC24).
   - Because legacy AASIST (trained on studio-clean ASVspoof 2019 LA) treats background noise/mic distortion as spoofing artifacts, it assigns *higher bonafide scores* to clean synthetic speech (`IndicSynth`) than to noisy human field speech (`IndicVoices`).
   - Flipping score polarity on `results.csv` changes EER from `93% -> 7%` (Hindi AASIST) and `87% -> 13%` (Urdu AASIST).
2. **What we need to prove for the faculty meeting:**
   - **A.** Audit the polarity & cross-corpus mismatch on `IndicVoices vs IndicSynth`, AND benchmark on a **matched-domain Indic dataset** (`CSALT/deepfake_detection_dataset_urdu` — Munir et al. ACL 2024 official Urdu dataset with same-speaker `Bonafide`, `Spoofed_Tacotron`, and `Spoofed_TTS`).
   - **B.** Compare **Legacy Lightweight Models** (`AASIST`, `AASIST-L`) vs **Indic-Tuned Models** (`Anish5764/voiceguard-aasist`, `JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app`) vs **Modern SOTA SSL Models** (`lab260/Spectra-AASIST3`, `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`, `MelodyMachine/Deepfake-audio-detection-V2`).
   - **C.** Evaluate all models across **Real-World Messaging Channels & Multi-Hop Forwarding**:
     - `clean` (16 kHz PCM)
     - `opus-12k` (WhatsApp low-bitrate / weak network)
     - `opus-16k` (WhatsApp standard voice note)
     - `opus-32k` (Telegram voice note)
     - `aac-32k` (iOS / Instagram / Messenger audio)
     - `multihop-whatsapp-2x` (`Clean -> Opus 16k -> Opus 12k`, simulating forwarded voice notes)
     - `telephony-opus16k` (300–3400 Hz bandpass filter + Opus 16k)
   - **D.** Run a fast **Codec-Aware Fine-Tuning / Adaptation Proof-of-Concept** on `AASIST-L` (Clean fine-tune vs. Opus/AAC-Augmented fine-tune) showing how clean fine-tuning reduces EER on clean audio (reproducing Munir et al.) but suffers high False Rejection Rate (FRR — real human voices flagged as fake) after WhatsApp compression, while Codec-Augmented fine-tuning fixes it.

---

## 1. Models to Benchmark (All Verified Available on Local Disk / HuggingFace)

| Category | Model ID / Path | Architecture & Size | Training Domain |
|---|---|---|---|
| **Legacy Baseline** | Local `models/weights/AASIST.pth` | RawNet2 + Spectro-Temporal GAT (~298K params) | ASVspoof 2019 LA (English, clean) |
| **Legacy Lightweight** | Local `models/weights/AASIST-L.pth` | Lightweight AASIST (~85K params) | ASVspoof 2019 LA (English, clean) |
| **Fine-Tuned AASIST** | HF `Anish5764/voiceguard-aasist` (`voiceguard_aasist.pth`) | Same AASIST architecture (~298K params), fine-tuned weights | Custom fine-tuned AASIST checkpoint |
| **SOTA KAN-SSL (2026)** | HF `lab260/Spectra-AASIST3` | `Wav2Vec2-XLS-R-300M` + KAN-AASIST3 (~315M params) | Multilingual SOTA (LRLspoof / Interspeech 2026) |
| **SOTA SSL Classifier** | HF `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | `Wav2Vec2-XLS-R-300M` Sequence Classifier (~315M params) | ASVspoof / English Deepfake |
| **Popular W2V2 Baseline** | HF `MelodyMachine/Deepfake-audio-detection-V2` | `Wav2Vec2-Base` Sequence Classifier (~95M params) | Deepfake Audio Folder |
| **Indic (Urdu) Fine-Tuned SOTA** | HF `JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app` | `facebook/w2v-bert-2.0` fine-tuned (~580M params) | CSALT Urdu Deepfake (Munir et al.) + WhatsApp/ElevenLabs |

---

## 2. Step-by-Step Implementation Tasks for GLM-5.3

### Task 1: Extend `aasist/transcoder.py` for Multi-Hop Forwarding & Telephony Distortion
Edit `aasist/transcoder.py` (or add helper functions) to support:
1. **Multi-hop transcoding** (`transcode_multihop_to_wav_16k`):
   - Hop 1: Encode to Opus 16k (`.ogg`), decode to 16k WAV.
   - Hop 2: Re-encode to Opus 12k (`.ogg`) or AAC 32k (`.m4a`), decode to 16k WAV.
2. **Telephony + Messaging distortion** (`transcode_telephony_opus_16k`):
   - Apply FFmpeg bandpass filter `-af "highpass=f=300,lowpass=f=3400"` while encoding with `libopus -b:a 16k`, then decode back to 16kHz PCM WAV.

### Task 2: Build Unified Multi-Model & Multi-Codec Benchmark Script (`scripts/run_sota_experiments.py`)
Create `scripts/run_sota_experiments.py` that:
1. **Loads two evaluation datasets** (keep sample count fast, e.g., `N=50` real + `N=50` fake per track so the full sweep finishes in ~5–8 minutes on GPU):
   - **Track 1 (Matched-Domain Urdu — Munir et al. ACL 2024):**
     - Download 50 `Bonafide/*.wav` files and 50 `Spoofed_TTS/*.wav` + `Spoofed_Tacotron/*.wav` files from `CSALT/deepfake_detection_dataset_urdu` using `HfApi().list_repo_files` and `hf_hub_download`.
   - **Track 2 (Hindi Cross-Corpus & Per-Generator — IndicVoices + IndicSynth):**
     - Load 50 real Hindi samples from `ai4bharat/IndicVoices` (`hindi/train-00000-of-00082.parquet`) and 50 fake Hindi samples from `vdivyasharma/IndicSynth` (`Hindi/train-00000-of-00107.parquet`), recording the `Generative Model` column (`XTTS`, `VITS`, `FreeVC`, etc.).
2. **Wraps all models under a unified scoring interface** returning `bonafide_score` (continuous logit/log-odds for EER) and `is_real` prediction:
   - `AASIST` (`models/weights/AASIST.pth`)
   - `AASIST-L` (`models/weights/AASIST-L.pth`)
   - `VoiceGuard-AASIST` (download `voiceguard_aasist.pth` from `Anish5764/voiceguard-aasist` and load into `AASISTPredictor(model_type="AASIST", weights_path=...)`)
   - `Spectra-AASIST3` (from `lab260/Spectra-AASIST3`: load `model.py` and `model.safetensors`, or run `onnxruntime` / PyTorch on `facebook/wav2vec2-xls-r-300m` + `SpectraAASIST3.from_pretrained("lab260/Spectra-AASIST3")`; note: if `facebook/wav2vec2-xls-r-300m` download is too large/slow, fall back to the already-cached `AutoModelForAudioClassification` models first!)
   - `Wav2Vec2-XLSR-Deepfake` (`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` via `AutoFeatureExtractor` + `AutoModelForAudioClassification`, where label `0` is `real` and `1` is `fake`)
   - `Wav2Vec2-Base-V2` (`MelodyMachine/Deepfake-audio-detection-V2`, where label `1` is `real` and `0` is `fake`)
   - `Urdu-W2V-BERT-Finetuned` (`JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app` via `AutoFeatureExtractor` + `AutoModelForAudioClassification`; inspect logit polarity on 5 clean Urdu samples so `bonafide_score` has the right sign).
3. **Evaluates each model across 7 conditions:**
   - `clean`
   - `opus-12k` (WhatsApp Low)
   - `opus-16k` (WhatsApp Std)
   - `opus-32k` (Telegram HQ)
   - `aac-32k` (iOS/Instagram AAC)
   - `multihop-2x` (Opus 16k -> Opus 12k forwarded voice note)
   - `telephony-opus16k` (300–3400Hz call + Opus 16k)
4. **Computes comprehensive metrics for every (Track, Model, Condition):**
   - `raw_eer` (%) and `calibrated_eer` (`min(raw_eer, 100 - raw_eer)`) to explicitly diagnose score inversion / domain shift.
   - `frr_at_eer` (%) and **`frr_at_far_5pct`** (% of real human voices falsely flagged as deepfake when threshold is set to allow 5% FAR — directly testing `ai.md`'s core thesis that compression pushes real voices into the fake region!).
   - `fixed_threshold_frr` (%) and `fixed_threshold_far` (%) at default operating threshold (`logit=0` or `prob=0.5`).
   - `mean_bonafide_score` and `mean_spoof_score` (to plot/tabulate score drift under compression!).

### Task 3: Fast Fine-Tuning Experiment (`scripts/finetune_aasist_indic.py`)
Create and run `scripts/finetune_aasist_indic.py` to demonstrate **why clean Indic fine-tuning is not enough** and why **codec-augmented fine-tuning** is needed:
1. Use a non-overlapping split of `CSALT/deepfake_detection_dataset_urdu` (or Hindi `IndicVoices` + `IndicSynth`):
   - Train split: 120 samples (60 real, 60 fake)
   - Test split: 60 samples (30 real, 30 fake — strictly held-out speakers if Urdu CSALT!)
2. Compare three `AASIST-L` (85K params) variants:
   - **Variant A (Zero-Shot Pretrained):** Original `AASIST-L.pth` trained on ASVspoof 2019 LA.
   - **Variant B (Clean Indic Fine-Tuned):** Fine-tuned for 5–8 epochs (Adam, `lr=1e-4`) on **clean** Indic training audio only (reproducing Munir et al. ACL 2024 setup).
   - **Variant C (Codec-Augmented Indic Fine-Tuned — Our Proposed Method):** Fine-tuned for 5–8 epochs on the exact same 120 samples, where 50% of training batches are transcoded through Opus (12k/16k) and AAC (32k).
3. Evaluate Variants A, B, and C on the held-out test set across `clean`, `opus-12k`, `opus-16k`, `aac-32k`, and `multihop-2x`.
4. Save weights to `models/weights/AASIST-L-indic-clean.pth` and `models/weights/AASIST-L-indic-codec.pth`, and output a clear comparison table (`results_finetune.csv` & `.json`).

### Task 4: Generate Teacher-Ready Meeting Report (`EXPERIMENT_REPORT.md`)
Compile all generated numbers into `EXPERIMENT_REPORT.md` containing:
1. **Executive Summary / 3-Minute Pitch for the Google Meet** (what we tested, what we discovered, and our thesis contribution).
2. **Finding 1 — Diagnosing the Zero-Shot Failure & Cross-Corpus Trap:** Table showing `IndicVoices vs IndicSynth` vs matched-speaker `CSALT Urdu`, explaining why zero-shot ASVspoof models fail on Indic languages (42–60%+ EER).
3. **Finding 2 — SOTA Foundation Models vs Lightweight AASIST Under WhatsApp/Telegram Compression:** Full comparison table across `clean`, `opus-12k`, `opus-16k`, `opus-32k`, `aac-32k`, `multihop-2x`, and `telephony-opus16k`.
4. **Finding 3 — The "Real Voices Flagged as Fake" (FRR Drift) Phenomenon:** Showing how compression degrades `mean_bonafide_score` and spikes False Rejection Rate (`FRR`) on genuine Indic human voices.
5. **Finding 4 — Clean Fine-Tuning vs. Codec-Augmented Fine-Tuning (`AASIST-L` 85K params):** Table showing how in-domain clean fine-tuning (Munir et al. style) slashes Clean EER, and how our Codec-Augmented fine-tuning preserves low EER and low FRR even after 12 kbps WhatsApp Opus and 2-hop forwarding.

---

## 3. Execution Commands (If Running Manually or via Agent)

```bash
# 1. Run multi-model (AASIST, AASIST-L, VoiceGuard-AASIST, Wav2Vec2-XLSR, W2V-BERT Urdu) codec & distortion sweep
uv run python scripts/run_sota_experiments.py

# 2. Run AASIST-L Clean vs Codec-Augmented Indic Fine-Tuning experiment
uv run python scripts/finetune_aasist_indic.py
```
