# 🎙️ Voice-Based Authentication System

A voice authentication prototype built with **Flask**, **Resemblyzer**, **PyTorch**, **Librosa**, **SQLAlchemy**, and **PostgreSQL (Supabase)**.

Each user can enroll up to three voice samples. For voice login, the app asks the user to read six randomly chosen English digits. PocketSphinx checks the words locally on the server. Resemblyzer then compares the same recording with the enrolled samples. Login requires both an exact phrase match and a maximum cosine similarity of at least `0.7575750946998596`. The project also includes a custom CNN trained on VoxCeleb for comparison.

## Login model selection

We selected **Resemblyzer** for the prototype. On the five held-out speakers, it accepted 533 of 666 genuine attempts at its calibrated threshold. The retrained CNN accepted 131. Both exceeded the 1% false-accept target on the 2,664 impostor attempts.

| At each model's development-calibrated threshold | Resemblyzer | Retrained CNN |
| --- | ---: | ---: |
| Genuine acceptance on original recordings | 80.03% | 19.67% |
| False acceptance on original recordings | 2.14% | 1.35% |
| Genuine acceptance with four background voices at 10 dB | 68.47% | 10.96% |
| Local login latency, median / 95th percentile | 36.5 / 82.7 ms | 42.6 / 103.9 ms |

The accuracy figures measure speaker matching. The timing comparison used 50 original recordings and a warmed local Flask server before the spoken challenge was added. At the earlier threshold of `0.6993`, the speaker check accepted 97.75% of genuine attempts and 10.77% of impostor attempts. The calibrated setting used by the app accepted 80.03% and 2.14%, respectively. Measuring complete login accuracy and latency requires users reading fresh challenges. [Held-out results](ml/login_test.json) · [Historical latency comparison](ml/login_model_latency.json)

---

## 📐 System Architecture

The following diagram illustrates the complete end-to-end architecture from in-browser audio capture to feature extraction, embedding generation, security enforcement, and persistent storage:

```mermaid
flowchart TD
    subgraph Client ["Client Browser (Modern UI)"]
        UI["Web UI (Dashboard / Login / Register)"]
        MIC["Microphone Capture (Web Audio API)"]
        VIS["Live Spectrum Visualizer (Canvas API)"]
        WAV["16-bit PCM WAV Encoder (16kHz Mono)"]
        MIC --> VIS
        MIC --> WAV
        WAV --> UI
    end

    subgraph Security ["Security & Middleware Layer"]
        RL["Flask-Limiter (IP-based Rate Limiting)<br/>POST /voice/verify: 5 req/min<br/>POST /voice/enroll: 10 req/min"]
        LOCK["Brute-Force Lockout Guard<br/>Max 5 consecutive failures<br/>15-minute temporary lockout"]
        AUTH["Session & Auth Middleware<br/>@login_required<br/>Strict SECRET_KEY runtime check"]
    end

    subgraph Core ["Flask API Layer (app.py)"]
        AUTH_BP["Auth Blueprint (/auth)<br/>/register (bcrypt)<br/>/login<br/>/logout"]
        VOICE_BP["Voice Blueprint (/voice)<br/>/enroll (up to 3 samples)<br/>/challenge and /verify<br/>/reset and /status"]
    end

    subgraph Pipeline ["Audio Preprocessing & ML Pipeline (ml/)"]
        LOAD["load_audio()<br/>Context-managed temp files + atexit cleanup"]
        CLEAN["clean_audio()<br/>Resample to 16 kHz<br/>Silence Trimming (top_db=25)<br/>Peak Normalization (0.95)"]
        MODELS{"Embedding Extractor"}
        RESEMBLY["Resemblyzer VoiceEncoder<br/>Pretrained 256-d d-vector<br/>Deep LSTM architecture"]
        CNN["VoiceEmbeddingCNN (PyTorch)<br/>40 MFCCs + Delta + Delta-Delta<br/>Temporal Statistical Pooling<br/>128-d normalized embedding"]
    end

    subgraph DB ["Database & Persistence (PostgreSQL / Supabase)"]
        PG[("Supabase PostgreSQL")]
        USERS["users / voice_challenges / auth_logs"]
        PG --- USERS
    end

    UI -->|"HTTP POST Requests"| RL
    RL --> AUTH
    AUTH --> VOICE_BP
    AUTH --> AUTH_BP
    VOICE_BP --> LOCK
    LOCK -->|"If Locked (HTTP 403)"| UI
    LOCK -->|"If Allowed"| LOAD
    LOAD -->|"Verification"| WORDS["Consume challenge and recognize six digits"]
    WORDS -->|"Phrase matches"| CLEAN
    LOAD -->|"Enrollment"| CLEAN
    CLEAN --> MODELS
    MODELS --> RESEMBLY
    MODELS -. Alternative .-> CNN
    RESEMBLY -->|"Enrolled Templates"| USERS
    RESEMBLY -->|"Verification Vector"| SIM_ENGINE["Similarity Engine<br/>max(cos_sim(test, enrolled_i))"]
    USERS -->|"Enrolled Templates (Up to 3)"| SIM_ENGINE
    SIM_ENGINE -->|"At or above calibrated cutoff"| SUCCESS["Match confirmed"]
    SIM_ENGINE -->|"Below calibrated cutoff"| FAIL["Match failed"]
    SUCCESS --> VOICE_BP
    FAIL --> VOICE_BP
```

---

## 📊 Historical single-pair benchmark

The speaker verification models were benchmarked on genuine and impostor speech pairs extracted from the **VoxCeleb1** test dataset across **7,140 pairwise comparisons** (20 speakers, 6 utterances each):

### Benchmark Comparison Table

| Metric | Resemblyzer (d-vector) | Custom VoiceEmbeddingCNN | Advantage / Notes |
| :--- | :---: | :---: | :--- |
| **Equal Error Rate (EER)** | **`3.00%`** | `10.33%` | **Resemblyzer** achieves **71% lower error rate** |
| **Area Under ROC (AUC-ROC)** | **`0.9961`** | `0.9519` | Near-perfect discrimination ($\approx 1.0$) |
| **Optimal EER Threshold** | **`0.6993`** ($\approx 0.70$) | `0.9451` | Estimated separately for each encoder on single pairs |
| **Mean Genuine Score** | `0.8671` | `0.9673` | Average similarity for same-speaker pairs |
| **Mean Impostor Score** | `0.5807` | `0.8885` | Average similarity for different-speaker pairs |
| **Separation Margin** | **`+0.2864`** | `+0.0788` | **$3.6\times$ wider safety margin** between genuine and impostors |
| **Embedding Dimension** | `256` | `128` | Compact vector representation |
| **Inference Latency** | `27.1 ms` | **`16.1 ms`** | Real-time performance on CPU |
| **Duration Invariance** | Pretrained LSTM | Temporal Statistical Pooling | Both models handle variable-length speech |

> [!TIP]
> The single-pair threshold is retained as a historical comparison. The app uses the cutoff selected in the three-template development evaluation below.

---

## ⚠️ Known Limitations

While the system demonstrates strong verification metrics (3.00% EER), practical biometric deployments encounter edge cases:

- **Replay and synthetic speech.** Each verification requires an unused challenge and audio matching its six digits. This limits reuse of completed requests and old fixed-passphrase recordings. Evidence of a live human, resistance to synthetic speech, and genuine-user completion rates still require separate evaluation.
- **Single-Device Enrollment & Domain Shift:** Acoustic embeddings are sensitive to microphone frequency response curves. Voice profiles enrolled on a laptop built-in microphone may exhibit reduced similarity scores when verifying from a mobile phone or studio headset.
- **Acoustic Noise Sensitivity:** While energy-based silence trimming and amplitude normalization mitigate moderate noise, high ambient background noise (low Signal-to-Noise Ratio) can distort mel-filterbank representations and increase the False Rejection Rate (FRR).

---

## 🛡️ Security Features

- **One-time spoken challenges.** `POST /voice/challenge` issues a random six-digit phrase and an opaque ID. PostgreSQL (Supabase) binds the challenge to the browser session and the account being verified. A new challenge replaces the previous one in that session. Each expires after 90 seconds. The server consumes a valid ID atomically (`DELETE ... RETURNING`) on submission, including when the audio fails. Missing or expired challenges require a new recording. A recognizer failure denies verification.
- **Acoustic Liveness / Anti-Spoofing (`ml/antispoof.py`):** Evaluates spectral flatness, spectral flux, and high-frequency energy ratio independently of speaker matching and phrase recognition.

- **Multi-Sample Enrollment (FIFO Buffer):**
  - Users can enroll up to **3 distinct voice samples** to capture intra-speaker acoustic variation (pitch, morning vs. evening voice, microphone distance).
  - When a 4th sample is recorded, the system automatically replaces the oldest sample in a FIFO ring buffer.
  - Verification evaluates the test utterance against all enrolled templates and selects the **maximum cosine similarity score**.
- **Voice Verification Lockout:**
  - Tracks consecutive failed verification tests by the authenticated account (`voice_fail_count`).
  - After **5 consecutive failed dashboard tests**, further dashboard tests are locked for **15 minutes** (`voice_locked_until`).
  - Anonymous voice login attempts do not change account-wide failure counters, preventing callers from locking out another user's account.
  - A successful verification resets the failure counter to `0`.
- **IP-Based Rate Limiting:**
  - `POST /login`: Capped at **5 requests per minute** per IP address.
  - `POST /voice/verify`: Capped at **5 requests per minute** per IP address.
  - `POST /voice/enroll`: Capped at **10 requests per minute** per IP address.
  - Exceeding the rate limit returns a standard HTTP `429` JSON response:
    ```json
    {"success": false, "error": "Too many attempts. Try again later."}
    ```
- **Robust Temporary File Management:**
  - Audio uploads requiring disk fallbacks use context-managed `tempfile.NamedTemporaryFile(delete=False)`.
  - Enclosed in strict `try/finally` blocks ensuring immediate deletion after reading.
  - Registered `@atexit` process handlers automatically clear any dangling files on unexpected shutdown.
- **Strict Environment Configuration:**
  - Production requires explicit `SECRET_KEY` definition. The application refuses to start with hardcoded fallback secrets.

---

## 🚀 Getting Started

### 1. Prerequisites

- **Python 3.10+** (Tested on Python 3.10, 3.11, and 3.12)
- **C/C++ Build Tools / Pre-built Wheels** (for audio processing libraries)
- A working microphone (with Web Audio API permissions enabled in your browser)

### 2. Clone the Repository

```bash
git clone https://github.com/brajcoder/Voice-Based-Authentication-System.git
cd Voice-Based-Authentication-System
```

### 3. Create & Activate Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> [!NOTE]
> Use Python 3.11 for the Render build. On Windows, building Resemblyzer's `webrtcvad` dependency from source requires Microsoft C++ Build Tools.

### 5. Set Environment Variables, Run Migrations & Launch

The system requires `SECRET_KEY` and `DATABASE_URL` (PostgreSQL / Supabase Session Pooler URI) in `.env` or environment variables:

```powershell
Copy-Item .env.example .env
# Edit .env to set SECRET_KEY and DATABASE_URL
.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 📖 Usage Guide

### 1. User Registration
1. Navigate to `http://127.0.0.1:5000/register`.
2. Enter a unique username and password.
3. Upon registration, the dashboard opens so you can enroll your voice.

### 2. Multi-Sample Voice Enrollment
1. Log in with your username and password to access the **Dashboard**.
2. Under **Voice Profile Enrollment**, click the microphone button.
3. Speak your passphrase clearly into the microphone.
4. Click **Stop**, review the waveform preview, and click **Save Voice Sample**.
5. Repeat up to 3 times to store multiple acoustic representations for optimal verification accuracy.

### 3. Biometric Verification & Voice Login
1. Open **Voice Login** and enter your enrolled username, or open the verification card on the dashboard.
2. Click the microphone, allow microphone access, and read the six displayed digits in English, in order. Click the microphone again to stop. The browser also stops after 12 seconds.
3. Submit the recording within 90 seconds. For another attempt, click the microphone again to receive new digits. Previously enrolled accounts can use their existing samples.

API clients use the same HTTP session for both POSTs. Send `username` when requesting a login challenge, then send `username`, the returned `challenge_id`, and the WAV file in the `audio` multipart field to `/voice/verify`. Dashboard requests use the signed-in account. The server accepts 1–15 seconds of audio and reads the words from the waveform. Install the offline recognizer with the other dependencies using `python -m pip install -r requirements.txt`. Run challenge regression tests with `python -m unittest discover -s tests -v`.

---

## 🧪 Running Evaluations & Training

### Evaluate Models on VoxCeleb1

The project split in `ml/voxceleb1_splits.json` assigns 28 VoxCeleb1 speakers to training, seven to development, and five to final testing. The training script holds out recordings from each training speaker to select a checkpoint. Set `VOXCELEB_WAV_DIR` to the folder containing the speaker IDs if your files are outside `Data/vox1_test_wav/wav`.

The earlier 7,140-pair benchmark and original CNN checkpoint predate this split. Train a fresh CNN on the training group before comparing it on the development group. Reserve `--split test` for the final evaluation after model and threshold selection.

```bash
# Evaluate Resemblyzer d-vector
python -m ml.evaluate --model resemblyzer --split development

# Evaluate PyTorch VoiceEmbeddingCNN
python -m ml.evaluate --model cnn --cnn-weights ml/model_weights_speaker_split.pth
```

### Train Custom VoiceEmbeddingCNN

To retrain the PyTorch CNN on speaker identification using CrossEntropyLoss and the Adam optimizer:

```bash
python -m ml.train --output ml/model_weights_speaker_split.pth
```

The 30-epoch run used 1,764 training recordings and 310 validation recordings from the same 28 speaker classes. Epoch 26 produced the saved backbone with 73.87% validation identification accuracy (229 of 310). Verification of previously unseen speakers is a separate evaluation on the development split.

### Fine-tuning Resemblyzer for noisy speech

The experimental encoder starts from the packaged Resemblyzer weights. We froze the LSTM and trained the final 256-dimensional projection's weights and bias for 16 epochs. We sampled 24 recordings from each of the 28 training speakers (672 recordings). Each contributed its original waveform, a steady-noise mix and a four-talker mix at a randomly selected 0–20 dB SNR, giving 2,016 training examples. Training rewards matching the correct speaker prototype and staying close to that recording's original clean embedding.

Each encoder received one threshold selected on the seven development speakers. We maximized total genuine acceptance while limiting false acceptance to 1% **in each of three conditions**. These thresholds are specific to this experiment; earlier tables used calibration on original recordings alone.

| Development condition | Pretrained genuine acceptance | Fine-tuned genuine acceptance | Pretrained false acceptance | Fine-tuned false acceptance |
| --- | ---: | ---: | ---: | ---: |
| Original | 36.70% | 39.81% | 0.34% | 0.23% |
| Steady noise, 10 dB | 21.15% | 38.88% | 0.10% | 0.52% |
| Four background voices, 10 dB | 34.84% | 38.26% | 0.96% | 0.98% |

The thresholds were frozen at 0.77512318 for the pretrained encoder and 0.72792089 for the fine-tuned encoder before external scoring. The Flask login uses the original encoder and its existing enrollment space. The candidate checkpoint is available for offline experiments. [Fine-tuned checkpoint](ml/resemblyzer_finetuned.pt) · [Development counts and full-precision cutoffs](ml/finetune_development.json)

```bash
python -m ml.finetune_encoder
python -m ml.evaluate_finetune
python -m ml.evaluate_finetune --librispeech-test-clean .cache/LibriSpeech/test-clean
```

The last command expects the extracted OpenSLR LibriSpeech `test-clean` speaker folders. The external protocol includes every reader with at least two chapters and three enrollment clips in one chapter. It uses up to 12 clips per reader from other chapters. Enrollment and noise mixing follow the development protocol, using only VoxCeleb training speakers for background speech. LibriSpeech is read English audiobook speech, distributed under CC BY 4.0. [LibriSpeech, Panayotov et al.](https://www.openslr.org/12/)

**External results.** Twenty-nine of the 40 readers qualified, yielding 348 genuine and 9,744 impostor attempts per condition. Each encoder used its frozen development threshold. Both stayed below 1% observed false acceptance on this corpus.

| External condition | Pretrained genuine acceptance | Fine-tuned genuine acceptance | Pretrained false acceptance | Fine-tuned false acceptance |
| --- | ---: | ---: | ---: | ---: |
| Original | 87.93% | 89.08% | 0.80% | 0.69% |
| Steady noise, 10 dB | 5.46% | 40.52% | 0.00% | 0.06% |
| Four background voices, 10 dB | 16.95% | 48.85% | 0.00% | 0.06% |

In steady noise, fine-tuning increased genuine accepts from 19 to 141 of 348 and false accepts from zero to six of 9,744. With background voices, genuine accepts rose from 59 to 170. These are speaker-verification results on digitally mixed audiobook speech. Successful completion of the six-digit login challenge with real microphones remains a separate measurement. Stored voice embeddings are encoder-specific, so using the new checkpoint for live accounts would require versioned profiles or re-enrollment. [External counts, metrics, and checkpoint hashes](ml/finetune_external.json)

### Three-template login on the development speakers

Run `python -m ml.evaluate_login` to reproduce `ml/login_development.json`. Each of the seven speakers enrolled with three clips from one source video. The 643 probe clips came from different videos than their speaker's enrollment video. Each probe was scored against its own account and six other accounts, yielding 643 genuine and 3,858 impostor trials.

| Model and operating point | Threshold (rounded) | Genuine acceptance | False acceptance |
| --- | ---: | ---: | ---: |
| Resemblyzer, historical threshold | 0.6993 | 81.80% | 8.71% |
| Resemblyzer, current speaker cutoff | 0.757575 | 44.48% | 0.93% |
| Retrained CNN, calibrated | 0.968985 | 9.80% | 0.98% |

Calibration maximized genuine acceptance under a 1% observed false-acceptance cap. These rates describe the same seven speakers used to select the thresholds. The JSON file contains full-precision cutoffs for subsequent evaluation on the final speakers.

### Login with added background noise

Run `python -m ml.evaluate_noise` after calibration. It scores the same development recordings at the thresholds saved in `ml/login_development.json`. Each login clip is tested in its original form, then mixed with either steady, low-pass noise or four overlapping voices drawn from training speakers. Each mixture is tested at 20, 10, and 0 dB signal-to-noise ratio before the app trims silence and normalizes volume. At 0 dB the recording and the added background have equal average power. Enrollment always uses the original recordings. Full counts and error rates are saved in `ml/noise_development.json`.

At the calibrated Resemblyzer threshold, 10 dB four-talker background increased false acceptance from 36 to 94 of 3,858 impostor trials (0.93% to 2.44%). With 0 dB steady noise, Resemblyzer accepted one of 643 genuine attempts and the CNN accepted zero. These measurements use digitally mixed VoxCeleb clips from seven development speakers.

### Model evaluation and optimization

We evaluated speaker matching on **3,330 verification attempts** from five held-out speakers. Each account enrolled with three clips from one video. Each of the 666 test clips came from a different video than its speaker's enrollment and was compared with its own account and four other accounts. The positive class is a genuine identity claim. The table reports results on original recordings at thresholds fixed before testing. The spoken challenge is evaluated separately. [Full results across all seven audio conditions](ml/login_test.json)

| Model and threshold | Accuracy | Precision | Recall | F1 score | False positives (of 2,664 impostor attempts) | False negatives (of 666 genuine attempts) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Resemblyzer, current (0.757575)** | **94.29%** | **90.34%** | **80.03%** | **84.87%** | **57 (2.14%)** | **133 (19.97%)** |
| Resemblyzer, historical (0.6993) | 90.93% | 69.40% | 97.75% | 81.17% | 287 (10.77%) | 15 (2.25%) |
| Retrained CNN (0.968985) | 82.85% | 78.44% | 19.67% | 31.45% | 36 (1.35%) | 535 (80.33%) |

Raising the Resemblyzer threshold prevented **230 false accepts** and caused **118 additional false rejects** on these trials. At the selected threshold, 533 of 590 accepted claims were genuine (precision), and 533 of 666 genuine claims were accepted (recall). F1 is the harmonic mean of precision and recall.

Reproduce the evaluation with `python -m ml.evaluate_noise --split test`.

Both calibrated models exceeded the development target of 1% false accepts on the original test recordings. At 10 dB, calibrated Resemblyzer accepted 44.74% of genuine attempts with steady noise and 68.47% with four background talkers. At 0 dB steady noise, both calibrated models rejected every genuine attempt.

The historical local timing at `0.6993` was 37.4 ms median and 90.8 ms at the 95th percentile before the phrase check. Details are in `ml/login_test_latency.json`. Today, `python -m ml.time_login` requests fresh challenges before uploading the unprompted test clips and writes `ml/challenge_login_latency.json`. The report counts phrase rejections and requests reaching speaker matching separately. Browser recording, challenge issuance, and Render latency are outside this measurement.

---

## Spoken challenge check

In the local challenge run, 46 of 50 unprompted clips were rejected for incorrect digits and four for audio validation. All 50 stopped before speaker matching. A user trial with prompted speech is needed to measure successful-login latency and the rate at which genuine users complete a challenge. [Local challenge results](ml/challenge_login_latency.json)

## 📁 Repository Structure

```
Voice-Based-Authentication-System/
├── app.py                  # Flask application factory, error handlers & routing
├── database.py             # SQLAlchemy PostgreSQL (Supabase) connection, CRUD & lockout management
├── models.py               # SQLAlchemy 2.x ORM models (User, VoiceChallenge, AuthLog)
├── alembic/                # Alembic database migrations for PostgreSQL
├── auth.py                 # Password authentication, session control, login_required
├── voice.py                # Biometric enrollment, verification & rate limiting
├── extensions.py           # Shared extensions (Flask-Limiter)
├── requirements.txt        # Pinned Python package dependencies
├── ml/
│   ├── preprocess.py       # Resampling, spectral noise gating, segmentation, quality & safe temp files
│   ├── features.py         # MFCCs, delta/delta2, YIN pitch (F0), spectral tone & RMS features
│   ├── model.py            # Resemblyzer VoiceEncoder + PyTorch VoiceEmbeddingCNN
│   ├── hybrid_model.py     # HybridVoiceEmbeddingNet (CNN + BiGRU + AttentiveStatsPooling)
│   ├── antispoof.py        # Acoustic liveness & spoof heuristic check
│   ├── spoken_digits.py    # Offline 6-digit PocketSphinx JSGF recognizer & edit-distance matcher
│   ├── dataset.py          # VoxCeleb dataset loader with noise augmentation
│   ├── train.py            # VoiceEmbeddingCNN training script
│   ├── train_hybrid.py     # HybridVoiceEmbeddingNet CosFace training script
│   ├── evaluate_hybrid.py  # Hybrid model dev/test evaluation -> ml/hybrid_evaluation.json
│   └── evaluate.py         # EER, AUC-ROC & threshold benchmarking script
├── static/
│   ├── recorder.js         # Browser audio recorder, PCM WAV encoder, waveform & API client
│   └── style.css           # Modern dark-mode UI stylesheet
├── templates/
│   ├── index.html          # Dual-mode login page (Password & Voice login)
│   ├── register.html       # User registration page
│   └── dashboard.html      # Enrollment, upload, verification, history & benchmarks dashboard
└── tests/
    ├── test_voice_challenge.py # Spoken challenge & gating unit tests
    └── test_system_e2e.py      # End-to-end auth, audio, antispoof, hybrid & API tests
```

---

## 💻 Local Development Setup (Windows / VS Code)

1. **Create / activate the virtual environment & install dependencies:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and set a strong random `SECRET_KEY` plus your PostgreSQL / Supabase `DATABASE_URL` (Session Pooler IPv4 URI):
   ```powershell
   Copy-Item .env.example .env
   .\venv\Scripts\python.exe -c "import secrets; print('SECRET_KEY=' + secrets.token_hex(32))"
   ```
3. **Apply database migrations:**
   ```powershell
   .\venv\Scripts\python.exe -m alembic upgrade head
   ```
4. **Run the local Flask application:**
   ```powershell
   .\venv\Scripts\python.exe app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
5. **Run the test suite:**
   ```powershell
   .\venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
6. **(Optional) Train & evaluate the Hybrid CNN-BiGRU model:**
   ```powershell
   .\venv\Scripts\python.exe -m ml.train_hybrid --epochs 25
   .\venv\Scripts\python.exe -m ml.evaluate_hybrid
   ```
   *Note:* On VoxCeleb1 (development: 643 genuine / 3,858 impostor trials; test: 666 genuine / 2,664 impostor trials), `HybridVoiceEmbeddingNet` achieved **0.8302 dev / 0.8721 test ROC-AUC** (`ml/hybrid_evaluation.json`). Acoustic anti-spoofing (`ml/antispoof.py`) is a signal-level heuristic paired with the 6-digit random challenge (ASVspoof datasets are not included in this repository).

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
