# 🎬 Project Demo Script & Screen-Recording Guide (Tasks 16–20)

> Note: This document is a live presentation and recording script. No demo video file has been recorded automatically.

---

## Part A: Step-by-Step Live Demo Script

### 1. Project Introduction (~30s)
- Introduce the project: **Voice-Based Authentication System Using Deep Learning**.
- Explain the architecture: Flask backend + SQLite (`users` and `auth_attempts` tables), browser `MediaRecorder` audio capture, 16 kHz PCM WAV preprocessing, deep speaker embeddings (Resemblyzer / Custom PyTorch CNN / SpeechBrain ECAPA-TDNN), cosine similarity verification, 3-attempt password fallback, and EER benchmarking.

### 2. User Registration (~30s)
1. Open `http://127.0.0.1:5000/register`.
2. Enter a **Username** (e.g., `pakhi_demo`), **Email** (e.g., `pakhi@example.com`), and **Password**.
3. Click **Register & Proceed** and show the automatic redirect to the protected `/dashboard`.

### 3. Voice Recording & Enrollment (~45s)
1. On `/dashboard`, point out the **Voice Not Enrolled** badge.
2. Under **1. Voice Signature Enrollment**, click the microphone button, allow browser microphone permission, and speak *"My voice is my secure password"* clearly.
3. Click stop, play back the recorded audio preview, and click **Save Voice Signature**.
4. Point out the **Voice Enrolled** status badge update. (Optionally enroll a 2nd/3rd sample.)
5. Click **Log Out** to return to the login screen.

### 4. Voice Login – Recording Controls (~30s)
1. On `/login` (**Voice Login** tab), enter the username or email (`pakhi_demo` or `pakhi@example.com`).
2. Point out the **Status Pill** (`Idle`), **Attempt Counter** (`Attempts left: 3 / 3`), and optional **New Phrase** challenge button.
3. Click **Start Recording**, speak the passphrase, watch the live frequency visualizer and `00:00` timer, then click **Stop Recording**.
4. Play the audio preview and demonstrate **Retry Recording** (resets preview/timer) before recording the final sample.

### 5. Successful Voice Authentication (~20s)
1. Click **Verify Voice** and highlight the loading spinner (`Verifying Voice...`).
2. Show the similarity score bar, measured cosine score vs threshold, `"Voice authentication successful"` banner, and automatic redirect to `/dashboard`.
3. Show the **Recent Authentication Activity** table on `/dashboard` logging the successful `voice` login.
4. Click **Log Out**.

### 6. Failed Voice Authentication (~25s)
1. Return to `/login` -> **Voice Login**, enter `pakhi_demo`.
2. Have a second person speak (or play a different speaker's audio / quiet non-matching voice) and click **Verify Voice**.
3. Show the failure message, score below threshold, and the counter decrementing to `Attempts left: 2 / 3`.

### 7. Three Consecutive Failed Attempts (~30s)
1. Repeat a non-matching voice attempt (Attempt 2 -> `Attempts left: 1 / 3`).
2. Refresh the page (`F5`) and re-enter `pakhi_demo` to demonstrate that the backend DB persists the failure count (refreshing does **not** reset attempts).
3. Submit a 3rd failed voice attempt.
4. Highlight the exact fallback message:
   > *"You have exceeded 3 failed voice authentication attempts. Please log in using your password."*
5. Watch the automatic redirect to `/password-login`.

### 8. Password Fallback Authentication (~30s)
1. On `/password-login`, try entering an **incorrect password** first to demonstrate validation and `"Invalid username/email or password."`.
2. Click **Show/Hide** on the password field to demonstrate the visibility toggle.
3. Enter the user's **email** (`pakhi@example.com`) and the **correct password**, then click **Login with Password**.
4. Verify redirect to `/dashboard` and point out that the **Recent Authentication Activity** logs the password login and resets failed voice attempts back to `0`.

### 9. EER Evaluation Dashboard (~45s)
1. From the dashboard navbar, click **EER Evaluation** (`/evaluation`).
2. Explain the distinction between **Voice Similarity Score**, **Authentication Threshold**, and **Equal Error Rate (EER)**.
3. Point out the dataset protocol (`OpenSLR Mini-LibriSpeech dev-clean-2`, 20 speakers, 120 utterances, 7,140 trials: 300 genuine / 6,840 impostor).
4. Review the measured metrics (EER `0.25%`, Accuracy `99.75%`, Precision `94.62%`, Recall `99.67%`, F1 `97.08%`, Confusion Matrix) and scroll through the 5 Matplotlib graphs (`FAR vs Threshold`, `FRR vs Threshold`, `FAR vs FRR`, `Confusion Matrix`, `ROC Curve`).

### 10. CNN vs ECAPA-TDNN Comparison Dashboard (~45s)
1. Click **CNN vs ECAPA-TDNN** (`/comparison`) in the navbar.
2. Point out the live **Model Readiness & Runtime Status** cards (`VoiceEmbeddingCNN` loaded/trained vs SpeechBrain `ECAPA-TDNN` loaded/cached).
3. Compare the side-by-side metrics table and charts:
   - **ECAPA-TDNN**: `0.25%` EER, `99.75%` accuracy, `1.0000` AUC-ROC, `440.81 ms` latency.
   - **Custom CNN**: `17.67%` EER, `82.37%` accuracy, `0.9041` AUC-ROC, `62.85 ms` latency.
4. Summarize the accuracy-vs-latency trade-off and why ECAPA-TDNN is superior for biometric security.

### 11. Closing Summary (~20s)
- Recap all 5 delivered modules (Tasks 16–20), security practices, automated `pytest` verification, and known anti-spoofing limitations.

---

## Part B: Suggested Screen-Recording Sequence

| Clip # | Screen / Route | Duration | Action to Capture |
| :---: | :--- | :---: | :--- |
| **1** | Terminal + Editor | 0:20 | Start Flask app (`python app.py`) and show `http://127.0.0.1:5000`. |
| **2** | `/register` -> `/dashboard` | 0:45 | Register new account with email, then enroll voice sample on dashboard and log out. |
| **3** | `/login` (Voice tab) | 0:45 | Start/Stop/Retry recording with `MediaRecorder`, verify voice, and capture redirect to `/dashboard`. |
| **4** | `/login` -> `/password-login` | 1:00 | Trigger 3 failed voice attempts, show page-refresh persistence, auto-redirect with 3-attempt message, wrong password error, show/hide toggle, and email+password login reset. |
| **5** | `/evaluation` | 0:45 | Show EER metrics, confusion matrix, and all 5 Matplotlib evaluation plots. |
| **6** | `/comparison` | 0:45 | Show CNN vs ECAPA-TDNN status, comparison table, and 4 comparison charts. |
| **7** | Terminal | 0:20 | Run `python -m pytest -v` showing all automated tests passing. |
