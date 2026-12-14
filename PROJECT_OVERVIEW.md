# Project Overview: Detecting Audio Deepfakes in Compressed Hindi & Urdu Voice Notes

> **Who this document is for:** Anyone with a general engineering background (faculty panelist, external reviewer, or teammate) who wants to understand **what this project does, why it matters, how it works, what the numbers actually show, and what an independent third-party audit checked for plagiarism and integrity**—without needing prior expertise in speech forensics.

---

## 1. The Premise: What Is This Project About?

AI voice cloning has become cheap and convincing enough that scammers can fake a family member's or boss's voice from a few seconds of audio. In India, those fake clips rarely arrive as clean studio `.wav` files—they circulate as **Hindi or Urdu voice notes on WhatsApp and Telegram**, or as audio recorded off a **phone call**.

Every time a voice note is sent or forwarded through a messaging app, the app aggressively **compresses** the audio to save mobile data:
* **WhatsApp:** `Opus` at `12–16 kbps` (and if someone forwards a voice note, it gets compressed a second time: **2-hop forwarding**, e.g. `16 kbps → 12 kbps`).
* **Telegram / iOS / Instagram:** `Opus` at `32 kbps` or `AAC` at `32 kbps`.
* **Phone-call recordings shared on WhatsApp:** Standard telephone networks cut off everything outside `300–3,400 Hz`, and WhatsApp compresses it again.

Existing AI deepfake detectors run into a three-way wall here:
1. **Language & recording mismatch:** Most public detectors were trained on clean, studio-recorded **English** and fail badly on Indian languages recorded on normal phones.
2. **Compression blindness:** Heavy messaging compression strips away high-frequency clues that detectors rely on.
3. **Too big for a phone:** Modern speech foundation models that *do* work well on Indian languages are huge (`300M–7B` parameters, up to several gigabytes), so they require cloud servers and cannot scan voice notes offline on a budget smartphone.

**Our goal:** Build and test a **tiny, smartphone-friendly deepfake detector for Hindi and Urdu voice notes** that still works reliably after WhatsApp/Telegram compression, 2-hop forwarding, and phone-call filtering—and verify it in a live CPU voice-note scanner.

---

## 2. Prior Work & Why Some Research Directions Were Blocked

Before picking our direction, we surveyed **44 papers and benchmarks** (`ai.md`, plus our Oct/Nov 2026 proposal reviews). Prior work fell into four buckets, and each showed us which roads were already saturated or blocked:

| Prior Direction | Key Examples | Why We Did Not Chase This Direction |
|---|---|---|
| **1. Clean English benchmarks (`ASVspoof 2019/2021`)** | `AASIST` (Jung et al., ICASSP 2022), `RawNet2`, `Wav2Vec2 + RawBoost` (Tak et al., 2022) | **Saturated.** Models already get `<1%` error on clean studio English. Pushing `0.83%` down to `0.6%` on English studio audio has diminishing real-world value. |
| **2. Giant Indian-language models** | `IndicSynth` (ACL 2025), `IndicFake / SAFARI-LLM` (7B, TMLR 2025), `Indic-CodecFake / SATYAM` (7B, ACL Findings 2026), `Urdu-W2V-BERT` (580M on Hugging Face) | **Compute barrier too high & unusable on phones.** Training 300M–7B parameter models from scratch requires heavy multi-GPU clusters, and a `2.3 GB` model cannot sit inside a messaging scanner on a budget phone. |
| **3. Indic + Neural Audio Codecs (NACs)** | `BhashaBluff` (IEEE TBIOM 2026), `Indic-CodecFake` (2026), `SEA-CF` (IJCAI 2026) | **Wrong kind of compression.** Those papers test AI *neural* codecs (`EnCodec`, `DAC`, etc.), not the traditional `Opus` and `AAC` codecs used by WhatsApp, Telegram, and iOS—nor multi-hop forwarding. |
| **4. Lightweight codec-robust models (English / Telephony)** | `MGATF` (`3.74M` params, 2025), `ADD-C` (EUSIPCO 2025), `CCAF` (2026), `PCL-NET` (2026), `Seo et al.` (Interspeech 2026), `He et al.` (Interspeech 2026) | **Already claimed on English / telephony.** Because `MGATF` already proved a small (`3.74M`) model can handle phone codecs, claiming *"the first tiny codec-robust detector"* was blocked. None tested Hindi/Urdu under WhatsApp/Telegram `Opus`/`AAC` + multi-hop forwarding while separating **real-voice false alarms** from overall error. |

### Quick Plain-English Glossary of Metrics Used Here
* **EER (Equal Error Rate):** A ranking error score where the pass/fail cutoff is adjusted until missed fakes equal false alarms. *Lower is better (`0%` = perfect separation).* **Trap:** Because EER moves the cutoff for every test condition, it hides what happens when a real app uses a *fixed* cutoff!
* **FRR (False Rejection Rate):** Percentage of **genuine human voices** wrongly flagged as deepfakes (*false alarms on real people*).
* **FAR (False Acceptance Rate):** Percentage of **fake AI voices** that slip past undetected (*missed deepfakes*).

---

## 3. The Problems We Saw (and Decided to Fix)

When we benchmarked 6 existing detectors (from `85K`-parameter `AASIST-L` up to `580M`-parameter `Urdu-W2V-BERT`) across 7 channel conditions (`clean`, `opus-12k`, `opus-16k`, `opus-32k`, `aac-32k`, `multihop-2x`, `telephony-opus16k`) on **Urdu** (`CSALT` dataset, same speakers/microphones for real and fake) and **Hindi** (`IndicVoices` real field speech vs. `IndicSynth` studio synthetic speech), we uncovered three major problems:

1. **The "Backwards Score" Trap (`Domain/Polarity Inversion`):**
   An early test showed `87–93%` EER on Hindi for standard `AASIST`, which looked like total failure. In reality, because `AASIST` was trained on quiet studio English, it learned **"clean = human, noisy = fake."** When given noisy real mobile Hindi (`IndicVoices`) vs. studio-clean AI Hindi (`IndicSynth`), it **flipped backwards**—rating synthetic speech as *more human* than real humans (`66%` raw EER on clean balanced Hindi becomes `34%` if you flip the sign).
2. **Compression Is a "Real-Voice Rejector" (`Asymmetric Score Collapse`):**
   Look beyond EER and measure how real vs. fake scores actually shift after WhatsApp compression:
   * **Fake AI scores barely move** under compression.
   * **Genuine human scores drop sharply toward the fake zone.**
   * Why? Acoustic forensics (`CODEC_FORENSICS_FINDINGS.md`) showed that the clues separating real Indic speech from fakes sit mostly in **high frequencies (`3.4–8 kHz`)**—natural breath and sharp consonant energy. Low-bitrate WhatsApp `Opus` and `300–3,400 Hz` phone-call filtering wipe out `72–73%` of `3.4–6 kHz` energy and reduce `6–8 kHz` to near zero (`< 10^-5`), leaving only the `300–3,400 Hz` band where human and AI voices look most alike. Deep, low-pitched male voices (`F0 < 145 Hz`) lose their fundamental pitch below `300 Hz` in phone calls and suffer the worst false rejections (`77.8%` on zero-shot `AASIST`).
   * Even the giant **`580M`-parameter `Urdu-W2V-BERT`** model—which starts at `0.0%` false rejections on clean Urdu—saw its default-threshold **real-voice false rejections jump to `16.0%` on `opus-12k` and `26.0%` after 2-hop WhatsApp forwarding (`multihop-2x`)**.
3. **Why a Simple Runtime Threshold Fix Doesn't Work:**
   We tested estimating the compression level at runtime and shifting the pass/fail cutoff to rescue real humans. Even when we cheated and gave the system the **exact ground-truth channel label (`oracle_regime`)**, shifting thresholds still failed to improve the FRR/FAR trade-off (`+4.2 pp` FRR for `-2.4 pp` FAR), and continuous score-shifting let `+13.6 pp` more fakes slip through. Once compression overlaps the real and fake score distributions, **you cannot calibrate the damage away at inference time—you have to train it away.**

---

## 4. How We Fixed It

We built a three-part engineering solution (`scripts/train_indic_codeckd.py`, `scripts/benchmark_ondevice_models.py`, and `aasist/ondevice_scanner.py`):

### Step 1: `Indic-CodecKD` — Bilingual Teacher–Student Distillation with Drift Anchoring
Instead of deploying a `2.3 GB` (`580M`) model on a phone, we used **Knowledge Distillation**:
* **Teacher:** `JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app` (a `580M`-parameter `facebook/w2v-bert-2.0` model fine-tuned on Urdu + WhatsApp audio).
* **Students:** Tiny graph neural networks adapted from NAVER Corp.'s open-source `AASIST` architecture (`AASIST-L` with `85,306` parameters and `AASIST` with `297,866` parameters).
* **Training Data:** `240` clean clips (`120` speaker-disjoint Urdu from `CSALT` Speakers `01–10` + `120` disjoint Hindi from `IndicVoices`/`IndicSynth`), each pre-transcoded through all 6 compressed channels = **`1,680` waveforms**.
* **Paired 4-Part Training Objective** (uniting standard supervised cross-entropy and Hinton KD with clean-vs-codec embedding alignment inspired by `PCL-NET`/`CLAD` and one-sided real-voice anchoring inspired by `Seo et al.`/`OCKD`):
  Every training clip is passed through the student **twice in the same batch**—once **clean** and once **compressed**—and trained on four rules:
  1. **Predict accurately (`L_CE`):** Classify Real vs. Fake correctly on both clean and compressed versions.
  2. **Match the giant teacher (`L_KD`):** Match the `580M` teacher's clean confidence probabilities on *both* clean and compressed clips, teaching the tiny student to interpret compressed speech the way the giant teacher interprets clean speech.
  3. **Keep internal features invariant (`L_embed`):** Force the student's 160-number internal audio embedding for clean and compressed versions of the same clip to point in the same direction (cosine similarity).
  4. **Protect real human voices (`L_anchor`):** Penalize any downward drop in a real speaker's score (`bonafide_logit - spoof_logit`) when compressed, anchoring compressed real voices safely above `+2.5`.

### Step 2: Model Compression for Phones (`models/ondevice/`)
We compressed the trained `85K` `AASIST-L-Indic-CodecKD` model into deployment formats:
* **FP16 half-precision** (`163.8 KB` gzipped),
* **INT8 8-bit weight quantization** (`95.5 KB` gzipped — over `24,000×` smaller than the `~2.3 GB` teacher),
* **30% and 50% magnitude pruning** (`48.5%` sparse = `43,958` active parameters, `114.8 KB` gzipped) with 5 epochs of recovery fine-tuning, and
* **TorchScript JIT export** (`649.0 KB` raw) for mobile packaging.

### Step 3: Real-Time CPU Voice-Note Scanner (`aasist/ondevice_scanner.py`)
We built a streaming scanner (`scripts/realtime_voice_note_scanner.py`) that:
* Runs a `< 0.6 ms` spectral band check to flag phone-call (`300–3,400 Hz`) audio and apply a `+0.8` logit telephony offset on top of a `+1.5` base cutoff,
* Scans voice notes in sliding `4.04 s` windows (`1.5 s` hop) on CPU so even **spliced partial-spoof clips** (half human, half AI) trigger a red alert, and
* Outputs a clear **Green (Genuine)**, **Yellow (Boundary/Suspicious)**, or **Red (Deepfake Alert)** verdict.

---

## 5. Results

### A. Accuracy & Compression Robustness (`results_codeckd_ablation.csv`)
Evaluated on **held-out Urdu speakers** (`Speakers 11–15`, `60` clips/condition) and **disjoint Hindi** (`100` clips/condition) across all **7 channels**:

| Model Variant | Params | Urdu Held-Out EER (7-Cond Mean) | Urdu 2-Hop Real Drift (`Clean → 2-Hop`) | Urdu 2-Hop Frozen-Thr `FRR / FAR` | Hindi Disjoint EER (7-Cond Mean) | Hindi Telephony (`thr=0`) Accuracy |
|---|---|---|---|---|---|---|
| **M0: `AASIST-L` Zero-Shot** (ASVspoof19) | 85K | `52.86%` (`46.7–60.0%`) | `-1.16` logits | `20.0% / 70.0%` | `56.29%` *(inverted)* | `51.0%` |
| **M1: `AASIST-L` Urdu Clean-FT** | 85K | `2.38%` (`0.0–3.33%`) | `-1.56` logits | `6.67% / 0.0%` | `17.43%` | `75.0%` |
| **M2: `AASIST-L` Bilingual Clean-FT** | 85K | `2.85%` (`0.0–3.33%`) | `-0.79` logits | `10.0% / 0.0%` | `6.57%` | `58.0%` |
| **M3: `AASIST-L` Bilingual 7-Codec Aug-FT** | 85K | **`0.00%`** | `-0.31` logits | `6.67% / 0.0%` | **`6.57%`** | `78.0%` |
| **M4: `AASIST-L` Bilingual Teacher-KD** | 85K | `1.90%` (`0.0–3.33%`) | `-0.01` logits | **`3.33% / 0.0%`** | `8.57%` (`10.0%` on tele) | **`93.0%`** |
| **M5: `AASIST-L-Indic-CodecKD` (Ours, 85K)** | 85K | **`0.00%`** | **`+0.63` logits** *(no drop!)* | **`3.33% / 0.0%`** | `8.57%` (`6.0%` on tele) | **`93.0%`** |
| **M6: `AASIST-Indic-CodecKD` (Ours, 298K)** | 298K | **`0.00%`** | **`+0.37` logits** *(no drop!)* | `6.67% / 0.0%` | **`6.57%`** (`6.0%` on tele) | **`96.0%`** |

*Notice the honest trade-off vs. `M3` (plain 7-codec augmentation):* `M3` already reaches `0.00%` Urdu EER and `6.57%` Hindi EER. Where `Indic-CodecKD` (`M5`/`M6`) adds clear value over `M3` is **eliminating negative real-voice score drift** under Opus/2-hop compression (`-0.31 → +0.63` logits) and lifting **threshold-0 accuracy on Hindi phone-call audio from `78.0%` (`M3`) up to `93.0–96.0%`**.

### B. On-Device Size, Speed & Accuracy (`results_ondevice_benchmark.csv`)

| On-Device Artifact | Active Params | Gzipped Size | 4-Thread CPU Latency (`4.04 s` clip) | Urdu 7-Cond Mean EER | Hindi 7-Cond Mean EER |
|---|---|---|---|---|---|
| `AASIST-L-CodecKD-FP32` | `85,306` | `330.3 KB` | `261.9 ms` (`15.4×` real-time) | **`0.00%`** | `8.57%` |
| **`AASIST-L-CodecKD-INT8`** *(weight-compressed)* | `85,306` | **`95.5 KB`** | `276.1 ms` (`14.6×` real-time)* | **`0.00%`** | `8.00%` |
| **`AASIST-L-CodecKD-Pruned50`** *(48.5% sparse)* | **`43,958`** | `114.8 KB` | `303.7 ms` (`13.3×` real-time) | **`0.00%`** | **`7.14%`** (`4.0%` on Hindi 2-hop!) |
| `AASIST-Full-CodecKD-FP16` | `297,866` | `550.3 KB` | `407.7 ms` (`9.9×` real-time) | **`0.00%`** | **`6.57%`** |

*\*Note on INT8 speed: `INT8` weights are genuinely quantized to 8-bit integers for `95.5 KB` storage and accuracy measurement, then dequantized back to `float32` at runtime in PyTorch (simulated INT8 runtime rather than native INT8 CPU kernels).*

### C. Live Streaming CPU Scanner (`results_scanner_demo.json`)
* **`96.9%` warning accuracy** across **`128` unique scans** (`8` real + `8` fake × `2` languages × `4` conditions, run twice—with and without channel offsets—for `256` total evaluation runs; both passes got `96.9%`, `100%` on Urdu `clean`/`opus-12k`/`multihop-2x` and Hindi `telephony-opus16k`).
* **Speed:** `302.3 ms` median per `4.04 s` window on 4 CPU threads (`13.4×` faster than real-time).
* **Partial-spoof detection:** Caught **`2/2` (`100%`)** spliced voice notes (genuine human voice concatenated with TTS) in `1.10–1.14 s` total CPU time across 4 sliding windows.

---

## 6. Shortcomings & Future Work (What We Would Improve With More Time)

1. **Small Dataset Scale:**
   Distillation used `240` clean clips (`1,680` with codecs), and evaluation used `60` Urdu clips (`30` real + `30` fake, so `1` file = `3.33%`) and `100` Hindi clips (`1` file = `2.0%`). With more time, we would evaluate on `1,000+` unseen clips across all `28` CSALT speakers and scale training to several thousand utterances.
2. **Teacher Overlap on CSALT Urdu:**
   Inspecting the Hugging Face metadata for the `580M` `JuniKhan123` teacher showed it was originally trained on a random ~70/15/15 utterance split of CSALT (`4,754` files) plus WhatsApp clips. Thus the teacher's own `0–6%` CSALT Urdu benchmark is *in-distribution* (not speaker-disjoint). While our student training strictly queried teacher logits only on `Speakers 01–10` and our Hindi track (`IndicVoices`/`IndicSynth`) is completely out-of-domain for the Urdu teacher, future work should train a strictly speaker-disjoint teacher.
3. **Hindi Cross-Corpus Environment Mismatch:**
   Real Hindi (`IndicVoices`) contains mobile/street noise while fake Hindi (`IndicSynth`) is studio-clean. Testing on noisy synthetic Hindi or a matched-domain Hindi corpus (e.g., gated `SEA-Spoof` or licensed `BhashaBluff`) is needed to separate true spoofing artifacts from recording-environment cues.
4. **Telephony Score Overshoot on Clean-Frozen Thresholds:**
   Because `Indic-CodecKD`'s `L_anchor` only anchored real voices (`y = 1`) and not fake voices (`y = 0`), phone-call band-limiting pushes Hindi fake scores slightly upward (`-2.50 → -1.49` on `M5`; `-2.14 → -0.83` on `M6`), causing `46%` (`M5`) and `72%` (`M6`) FAR against the negative *clean-calibrated* cutoff (`-1.59` / `-1.13`), even though threshold `0` gets `93–96%` accuracy on Hindi (`90–91.7%` on Urdu) and the scanner's telephony threshold (`+2.3`) gets `93.8–100%`. Adding a symmetric spoof-anchor penalty in `L_anchor` would eliminate that shift inside the model.
5. **Simulated INT8 & Heuristic Channel Accuracy:**
   We should export `AASIST-L-Indic-CodecKD` to **ONNX Runtime INT8** for native quantized CPU kernels, fix a script bug where TorchScript accuracy (`OD6`) evaluated the eager PyTorch object instead of the traced `.pt` graph, and improve non-telephony channel detection (currently `54.7%–56.9%`, below its `60%` verification check target).

---

## 7. Independent Third-Party Plagiarism & Academic Integrity Audit

Because AI tools assisted heavily in coding, literature review, and drafting earlier technical reports, **three independent third-party audit subagents** (given zero shared conversation history and instructed to act as strict, adversarial reviewers) inspected the entire repository, PDFs, raw JSON/CSV logs, and live web citations.

### What Passed Cleanly (Not Plagiarized)
* **New Pipeline Code Is Original:** `scripts/train_indic_codeckd.py`, `aasist/transcoder.py`, `aasist/ondevice_scanner.py`, `scripts/codec_forensics_analysis.py`, `scripts/benchmark_ondevice_models.py`, `scripts/analyze_generator_and_ensemble.py`, and `scripts/realtime_voice_note_scanner.py` are original implementations—zero copied code was found from external GitHub repositories.
* **Prose Is Original:** Automated n-gram overlap checks against `avsspoof5.pdf`, prior PDFs, and web sources found zero verbatim paragraph lifting (`ai.md` only matched standard paper titles/journals in its reference list).
* **Splits & Citations Are Real:** Student train/test splits (`Speakers 01–10` vs. `11–15`; disjoint Hindi IDs) have zero data leakage, and nearly all cited 2022–2026 papers and Hugging Face repos were verified as real publications.

### Issues Flagged by the Independent Auditors (Action Items Before Submission)
To prevent any plagiarism, licensing, or factual credibility trouble during your B.Tech presentation/viva, fix these items in the repository and slides before submitting:

1. **CRITICAL Citation Error on `Munir et al.` (ACL Findings 2024):**
   Earlier AI-written docs (`ai.md`, `EXPERIMENT_REPORT.md`, `OPEN_ENDED_RESEARCH_BREAKTHROUGHS.md`, `plan.md`, and two script headers) misread Munir et al.'s fractional EERs (`0.495` VITS / `0.524` Tacotron) as `0.50%` and `0.52%` fine-tuned results. In fact, Munir et al. reported **zero-shot `AASIST-L` failing near chance (`49.5%` / `52.4%`)**, closely matching our `46.7%` zero-shot Urdu baseline. **Do not say Munir et al. got `0.5%` EER.** (This overview document has already corrected that claim.)
2. **Missing Upstream MIT License & Copyright Headers (`clovaai/aasist`):**
   `aasist/model.py`, `aasist/config.py`, `aasist/metrics.py` (`compute_det_curve`), `aasist/predictor.py` (`pad_or_trim`), and pretrained weights `AASIST.pth` / `AASIST-L.pth` are adapted/copied from NAVER Corp.'s **`clovaai/aasist`** (MIT License), yet the repo root has no `LICENSE` or `THIRD_PARTY_NOTICES.md` file and `aasist/*.py` lack NAVER Corp.'s copyright header. Add those headers and notice files before submitting code.
3. **Missing Method Citations in Earlier Reports:**
   While `ai.md` and the Oct 2026 proposal cited them, `OPEN_ENDED_RESEARCH_BREAKTHROUGHS.md` omitted credits to **PCL-NET** (`arXiv:2610.07216`), **CCAF** (`SSRN 6989336`), **CLAD** (`arXiv:2404.15854`), **Seo et al.** (Interspeech 2026), **OCKD** (`arXiv:2309.08285`), **He et al.** (Interspeech 2026, `arXiv:2610.05264`), and **`avsspoof5.pdf`** (`arXiv:2601.03944`, which sits uncited in the root folder despite discussing calibration collapse and logistic-regression log-odds calibration). Always credit these precursors explicitly when presenting `Indic-CodecKD` and Platt calibration.
4. **Dataset & Model License Corrections:**
   * `README.md:128` mislabels `ai4bharat/IndicVoices` as `CC BY-NC 4.0`; it is actually **`CC BY 4.0`** (gated), while `CSALT` and `IndicSynth` are **`CC BY-NC 4.0`**, and `JuniKhan123/...` has no explicit HF license (trained on CC BY-NC data). Because of the `CC BY-NC 4.0` non-commercial restriction, present the distilled models strictly as **academic/non-commercial research**, not for commercial deployment.
5. **Two Unverified Bibliography Links & Older Report Typos:**
   * Verify or drop `BhashaBluff`'s exact DOI (`10.1109/TBIOM.2026.3700531`) and the CeRAI poster URL (`akankshasingh25.github.io/assets/pdf/Explainable_ADD.pdf`), and remove LLM-prompt residue comments (`"in your proposal!"` in `aasist/metrics.py:100,102`).
   * Do not repeat minor overstated numbers from the older markdown files (use `128` unique scans run in two modes rather than `"256 scans"`; disclose the `54.7%` failed channel-check; report `1.10–1.14 s` partial-spoof CPU time instead of `~600 ms`; don't quote unmeasured SSL latency estimates or the mixed `CODEC_FORENSICS_FINDINGS.md` §2.3/§4 rows as Urdu/real-voice stats).
6. **AI Assistance Disclosure:**
   Include a brief statement in your final project report acknowledging AI-assisted coding/documentation alongside your team's verification and empirical evaluation, consistent with university academic-integrity rules.
