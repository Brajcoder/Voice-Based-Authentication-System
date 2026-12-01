# 🎙️ Voice-Based Authentication System Using Deep Learning

A full-stack biometric speaker authentication platform built with **Flask**, **PyTorch**, **SpeechBrain (ECAPA-TDNN)**, **Resemblyzer**, **Librosa**, **Matplotlib**, and **SQLite**.

This branch (`Pakhi-agrawal`) integrates **Tasks 16–20** into the existing team project while preserving the team's existing multi-sample voice enrollment, Resemblyzer verification pipeline, custom `VoiceEmbeddingCNN`, and Flask-Limiter rate limiting.

---

## 📋 Assigned Tasks Implemented (Tasks 16–20)

| Task | Module | Summary of Implementation |
| :--- | :--- | :--- |
| **Task 16** | **Frontend Voice Login** | Upgraded voice login UI (`templates/index.html`, `static/recorder.js`) using the browser **`MediaRecorder` API**, Start/Stop/Retry controls, live waveform visualizer, recording status indicator, duration timer, audio playback preview, loading indicator, `/verify` & `/voice/verify` integration with audio format/size validation, configurable threshold, and session-backed dashboard redirection. |
| **Task 17** | **Fallback Authentication** | Backend-persisted attempt tracking (`users.voice_fail_count` + `auth_attempts` table + Flask session state so page refreshes cannot bypass the limit). After **3 consecutive failed voice attempts**, displays `"You have exceeded 3 failed voice authentication attempts. Please log in using your password."` and automatically redirects to `/password-login` supporting **email or username**, show/hide password toggle, bcrypt verification, counter reset on login, and `@login_required` dashboard protection. |
| **Task 18** | **EER Evaluation** | Research-grade evaluation module (`ml/evaluate.py`, `evaluation_routes.py`, `templates/evaluation.html`) computing genuine & impostor cosine similarity pairs, threshold sweeps, **FAR**, **FRR**, **EER**, **Accuracy**, **Precision**, **Recall**, **F1-Score**, **AUC-ROC**, **Confusion Matrix**, and 5 Matplotlib graphs saved under `results/plots/`. |
| **Task 19** | **ECAPA-TDNN Comparison** | Integrated SpeechBrain's pretrained **`ECAPA-TDNN`** (`speechbrain/spkrec-ecapa-voxceleb`) in `ml/model.py` with local caching (`pretrained_models/ecapa-tdnn`), Windows-safe `LocalStrategy.COPY`, 192-D L2-normalized embeddings, and side-by-side benchmarking against custom **`VoiceEmbeddingCNN`** on identical dataset trials (`templates/comparison.html`). |
| **Task 20** | **Report & Demo Preparation** | UI polish, consistent navigation across Dashboard / EER Evaluation / CNN vs ECAPA-TDNN pages, comprehensive `README.md`, measured evaluation results, automated `pytest` suite (`tests/test_tasks_16_to_20.py`), and step-by-step `DEMO_SCRIPT.md`. |

---

## 🛠️ Technology Stack

- **Frontend:** HTML5, CSS3 (Dark Glassmorphism UI), Vanilla JavaScript (`MediaRecorder` API, Web Audio `AnalyserNode`, `AudioContext.decodeAudioData`, 16kHz 16-bit PCM WAV encoder)
- **Backend:** Python 3.12, Flask 3.1.3, Flask-Limiter 4.1.1, Werkzeug, bcrypt
- **Database:** SQLite (`voice_auth.db`) with `users` and `auth_attempts` tables
- **Deep Learning & Audio ML:** PyTorch 2.15.0, TorchAudio 2.11.1, SpeechBrain 1.1.2 (`spkrec-ecapa-voxceleb`), Resemblyzer 0.1.4, Librosa 1.0.0, SoundFile, NumPy, SciPy, scikit-learn
- **Visualization & Testing:** Matplotlib 3.11.2, pytest 9.2.0

---

## ⚙️ Setup & Dependency Installation

### 1. Prerequisites
- **Python 3.10 – 3.12** (Tested on Python 3.12.13 on Windows)
- A working browser microphone (for live voice enrollment and login)
- Optional: `ffmpeg` (only needed if uploading compressed non-WAV files directly outside the browser's built-in WAV conversion)

### 2. Clone & Switch to Branch
```bash
git clone https://github.com/Brajcoder/Voice-Based-Authentication-System.git
cd Voice-Based-Authentication-System
git switch Pakhi-agrawal
```

### 3. Virtual Environment & Dependencies (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install webrtcvad-wheels==2.0.14.post1
pip install -r requirements.txt
```
> [!NOTE]
> On Windows, if `pip install -r requirements.txt` attempts to compile `webrtcvad` from source and requires Visual C++ Build Tools, install `webrtcvad-wheels==2.0.14.post1` first and install `Resemblyzer==0.1.4 --no-deps` if using `uv`.

### 4. Database Configuration
- The SQLite database (`voice_auth.db`) is automatically initialized and migrated on application startup via `database.init_db(app)`.
- Tables:
  - `users`: `id`, `username` (unique), `email` (optional, unique when non-empty), `password_hash` (bcrypt), `voice_embedding` (BLOB), `voice_embeddings_list` (BLOB, up to 3 templates), `voice_fail_count`, `voice_locked_until`, `is_enrolled`, `enrolled_at`, `created_at`.
  - `auth_attempts`: `id`, `user_id`, `identifier`, `method` (`voice` | `password`), `success`, `similarity_score`, `ip_address`, `message`, `created_at`.

### 5. Environment Variables & Running the Application
```powershell
$env:SECRET_KEY = "replace-with-a-strong-random-secret-key"
# Optional configuration:
# $env:VOICE_SIMILARITY_THRESHOLD = "0.6993"
# $env:VOICE_MODEL_BACKEND = "resemblyzer"   # resemblyzer | cnn | ecapa-tdnn
python app.py
```
Open **`http://127.0.0.1:5000`** in your browser.

---

## 🔐 Workflows

### Voice Authentication Workflow (Task 16)
1. User enters their **Username or Email** on the Voice Login tab (`/login`).
2. User clicks **Start Recording**, speaks the passphrase (with optional randomized challenge via `/voice/challenge`), and clicks **Stop Recording**.
3. Browser `MediaRecorder` captures audio, converts it to 16 kHz mono 16-bit PCM WAV, and displays an `<audio>` playback preview (with **Retry Recording** available).
4. Clicking **Verify Voice** sends `FormData` to `POST /verify` (alias for `/voice/verify`).
5. Backend validates format & byte size (`45 B – 10 MB`), preprocesses audio (`ml/preprocess.py`), extracts speaker embedding (`ml/model.py`), computes maximum cosine similarity against enrolled templates, and compares against `VOICE_SIMILARITY_THRESHOLD`.
6. On success, creates an authenticated Flask session (`HttpOnly`, `SameSite=Lax`), resets `voice_fail_count`, logs the attempt, and redirects to `/dashboard`.

### Password Fallback Workflow (Task 17)
1. Every failed voice login attempt increments `users.voice_fail_count` in SQLite and updates session tracking.
2. Refreshing the page does **not** reset or bypass the attempt limit (`/voice/status` and `/login` read persisted backend counts).
3. On the **3rd consecutive failed voice attempt**, the backend returns `fallback_required: true` with:
   > `"You have exceeded 3 failed voice authentication attempts. Please log in using your password."`
   and the UI automatically redirects to `/password-login`.
4. Further voice login attempts for that account return HTTP `403` until the user logs in via `/password-login` (supporting **username or email** + bcrypt password verification).
5. Successful password login creates the authenticated session, logs the attempt, resets `voice_fail_count` to `0`, and redirects to `/dashboard`.

---

## 📊 Dataset, Model Setup & Evaluation Procedure (Tasks 18 & 19)

### Dataset Setup
`ml/evaluate.py` automatically searches for a multi-speaker dataset in this order:
1. `--dataset <path>` CLI argument or `EVAL_DATASET_PATH` environment variable
2. `D:\vox1_test_wav\wav` or `D:\vox1_test_wav` (**VoxCeleb1 Test** — recommended if downloaded locally)
3. `data/eval_dataset/LibriSpeech/dev-clean-2` (**OpenSLR Mini-LibriSpeech**, CC BY 4.0)

To download the open-access Mini-LibriSpeech dataset locally (gitignored under `data/`):
```powershell
python -m ml.download_dataset
```
> [!IMPORTANT]
> Datasets (`data/`), model caches (`pretrained_models/`), recordings (`*.wav`, `*.flac`), and `.db` files are excluded via `.gitignore` and must never be committed to GitHub.

### Model Loading & Training
- **Custom `VoiceEmbeddingCNN`:** Trained backbone weights are stored in `ml/model_weights.pth` (128-D normalized embeddings from 40 MFCCs + delta + delta-delta + acoustic stats). To retrain on VoxCeleb1, place the dataset at `D:\vox1_test_wav\wav` and run `python -m ml.train`.
- **Pretrained `ECAPA-TDNN`:** Automatically downloaded from HuggingFace (`speechbrain/spkrec-ecapa-voxceleb`) on first load into `pretrained_models/ecapa-tdnn` using `LocalStrategy.COPY` (avoids Windows symlink permission errors) and produces 192-D L2-normalized embeddings.

### Running EER Evaluation & CNN vs ECAPA-TDNN Comparison
```powershell
python -m ml.evaluate
```
This evaluates both **Custom `VoiceEmbeddingCNN`** and **Pretrained `ECAPA-TDNN`** on the exact same speaker utterances and pairwise trial protocol, saves JSON reports to `results/evaluation_results.json` and `results/comparison_results.json`, and generates 9 Matplotlib graphs in `results/plots/`:
- `far_vs_threshold.png`, `frr_vs_threshold.png`, `far_vs_frr.png`, `confusion_matrix.png`, `roc_curve.png`
- `comparison_eer.png`, `comparison_far_frr.png`, `comparison_inference_time.png`, `comparison_roc.png`

Logged-in users can view and re-run evaluations directly in the UI at `/evaluation` and `/comparison`.

---

## 📈 Measured Results (Actual Experimental Output)

All metrics below were measured locally using `python -m ml.evaluate` on **OpenSLR Mini-LibriSpeech (`dev-clean-2`)** across **20 speakers × 6 utterances (120 audio files)** generating **7,140 pairwise comparisons** (**300 genuine trials**, **6,840 impostor trials**) on CPU.

> **Distinction of Key Terms:**
> - **Voice Similarity Score:** Cosine similarity in `[-1.0, 1.0]` between two L2-normalized speaker embeddings.
> - **Authentication Threshold:** Configurable cutoff (`score >= threshold` accepts the speaker).
> - **Equal Error Rate (EER):** Operating point where False Acceptance Rate (FAR) equals False Rejection Rate (FRR); lower EER means better speaker discrimination.

### Custom `VoiceEmbeddingCNN` vs Pretrained `ECAPA-TDNN` (Same 7,140 Trials)

| Metric | Custom `VoiceEmbeddingCNN` | Pretrained `ECAPA-TDNN` |
| :--- | :---: | :---: |
| **Model Status** | Trained (`ml/model_weights.pth`) | Pretrained (`speechbrain/spkrec-ecapa-voxceleb`) |
| **Embedding Dimension** | 128 | 192 |
| **Equal Error Rate (EER)** | `17.67%` | **`0.25%`** |
| **Optimal EER Threshold** | `0.9611` | `0.3652` |
| **Accuracy (@ EER Threshold)** | `82.37%` | **`99.75%`** |
| **Precision** | `17.00%` | **`94.62%`** |
| **Recall** | `82.33%` | **`99.67%`** |
| **F1-Score** | `28.18%` | **`97.08%`** |
| **FAR (@ EER Threshold)** | `17.63%` | **`0.25%`** |
| **FRR (@ EER Threshold)** | `17.67%` | **`0.33%`** |
| **AUC-ROC** | `0.9041` | **`1.0000`** |
| **Mean Genuine Score** | `0.9720` (std `0.0135`) | `0.7354` (std `0.1066`) |
| **Mean Impostor Score** | `0.9297` (std `0.0336`) | `0.0823` (std `0.0906`) |
| **Separation Margin** | `+0.0423` | **`+0.6532`** |
| **Inference Time (CPU)** | **`62.85 ms / utterance`** (`7.542 s` total) | `440.81 ms / utterance` (`52.897 s` total) |

**Experimental Observations:**
- **Verification Accuracy:** Pretrained **ECAPA-TDNN** outperforms the custom `VoiceEmbeddingCNN` by **17.42 percentage points in EER** (`0.25%` vs `17.67%`) and produces a much wider genuine-vs-impostor separation margin (`+0.6532` vs `+0.0423`), resulting in only 17 false acceptances and 1 false rejection across 7,140 trials.
- **Why:** `VoiceEmbeddingCNN` was trained on a small 35-speaker VoxCeleb1 subset using CrossEntropyLoss, so its cosine embeddings cluster tightly (`0.92–0.97`) on unseen LibriSpeech speakers. ECAPA-TDNN uses channel- and context-dependent attention (SE-Res2Net blocks + attentive statistical pooling + AAM-Softmax) trained on large-scale VoxCeleb data.
- **Latency Trade-off:** `VoiceEmbeddingCNN` is ~`7.0×` faster per utterance on CPU (`62.85 ms` vs `440.81 ms`), making lightweight CNNs attractive for ultra-constrained edge devices, whereas ECAPA-TDNN (`~0.44 s/sample`) remains well within real-time interactive login tolerances with dramatically superior security.

*(Note: Team members' earlier VoxCeleb1 benchmark for Resemblyzer d-vector vs VoiceEmbeddingCNN on `D:\vox1_test_wav` is distinct from the Mini-LibriSpeech benchmark above; always compare models on the exact same dataset.)*

---

## 🧪 Testing Instructions

Run the automated test suite covering Tasks 16–20:
```powershell
python -m pytest -v
```

---

## ⚠️ Known Limitations & Security Considerations

- **Replay & Synthetic Voice (Anti-Spoofing) Limitations:** While `/voice/challenge` provides an optional randomized spoken prompt in the UI, the current acoustic verification backend performs text-independent speaker embedding matching without automatic speech recognition (ASR) verification or dedicated acoustic liveness / deepfake detection (e.g., ASVspoof CM models). Consequently, the system does **not** provide complete protection against audio replay attacks or high-fidelity voice synthesis/deepfakes.
- **Hardware & Environment Sensitivity:** Microphone frequency response differences and strong background noise can lower cosine similarity and increase False Rejection Rate (FRR).
- **Session & Input Hardening:** Passwords are hashed with `bcrypt`, session cookies use `HttpOnly` and `SameSite=Lax`, audio uploads validate extensions/MIME/sizes (`45 B – 10 MB`), and failed attempts are persisted in SQLite.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
