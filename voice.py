"""
Voice enrollment and verification routes for Voice-Based Authentication System.
Handles audio ingestion, ML embedding generation, cosine similarity scoring,
and speaker verification thresholds.
"""

import json
import secrets
from pathlib import Path

import numpy as np
from flask import Blueprint, current_app, request, jsonify, session
from database import (
    get_user_by_id,
    get_user_by_username,
    save_voice_embedding,
    delete_voice_embedding,
    embeddings_list_to_bytes,
    bytes_to_embeddings_list,
    increment_voice_fail,
    reset_voice_fail,
    is_voice_locked,
    store_challenge,
    consume_challenge,
    record_auth_event,
    get_user_auth_history,
)
from auth import login_required
from extensions import limiter
from ml.antispoof import check_liveness_and_spoof
from ml.preprocess import analyze_audio_quality, clean_audio, load_audio, reduce_noise
from ml.spoken_digits import DIGITS, challenge_matches, recognize_digits
from ml.model import (
    extract_embedding,
    compute_similarity,
    embedding_to_bytes,
    bytes_to_embedding,
)

voice_bp = Blueprint("voice", __name__, url_prefix="/voice")

# Best-of-three Resemblyzer cutoff selected on development speakers in ml/login_development.json.
SIMILARITY_THRESHOLD = 0.7575750946998596


def _challenge_subject():
    if "user_id" in session:
        return f"user/{session['user_id']}"
    username = request.form.get("username", "").strip()
    return f"login/{username}" if username else None


@voice_bp.post("/challenge")
@limiter.limit("10 per minute")
def issue_challenge():
    subject = _challenge_subject()
    if not subject:
        return jsonify(success=False, error="Enter your enrolled username first."), 400
    owner = session.setdefault("voice_challenge_owner", secrets.token_urlsafe(24))
    token = secrets.token_urlsafe(24)
    phrase = " ".join(secrets.choice(DIGITS) for _ in range(6))
    store_challenge(owner, subject, token, phrase, lifetime=90)
    response = jsonify(challenge_id=token, phrase=phrase)
    response.headers["Cache-Control"] = "no-store"
    return response

def _get_audio_from_request():
    """Extract audio data from either multipart form upload or raw body."""
    if "audio" in request.files:
        audio_file = request.files["audio"]
        if audio_file.filename == "":
            raise ValueError("No audio file selected.")
        return audio_file.read()

    # Raw audio bytes in request body
    data = request.get_data()
    if data and len(data) > 0:
        return data

    raise ValueError("No audio payload received in request.")


@voice_bp.route("/enroll", methods=["POST"])
@limiter.limit("10 per minute")
@login_required
def enroll():
    """
    Enroll the logged-in user's voice signature.
    Stores up to 3 voice embeddings per user.
    If fewer than 3 samples exist, appends the new embedding to the list.
    If 3 already exist, replaces the oldest (FIFO).
    Maintains backward compatibility with the single voice_embedding column.
    """
    user_id = session.get("user_id")
    user = get_user_by_id(user_id)
    if not user:
        return jsonify({"success": False, "error": "User not found."}), 404

    try:
        audio_data = _get_audio_from_request()

        # Load, analyze quality, denoise, and clean audio
        raw_signal, sr = load_audio(audio_data)
        quality = analyze_audio_quality(raw_signal, sr=sr)
        denoised_signal = reduce_noise(raw_signal, sr=sr)
        cleaned_signal = clean_audio(denoised_signal, sr=sr)

        # Extract normalized embedding
        new_embedding = extract_embedding(cleaned_signal, sr=sr)

        # Retrieve existing embeddings from list column
        existing_embeddings = []
        if "voice_embeddings_list" in user.keys() and user["voice_embeddings_list"]:
            existing_embeddings = bytes_to_embeddings_list(user["voice_embeddings_list"])

        # Backward compatibility: fall back to single voice_embedding if list is empty
        if not existing_embeddings and "voice_embedding" in user.keys() and user["voice_embedding"]:
            try:
                single_emb = bytes_to_embedding(user["voice_embedding"])
                existing_embeddings = [single_emb]
            except Exception:
                existing_embeddings = []

        # If fewer than 3 samples exist append, if 3 already exist replace oldest
        if len(existing_embeddings) < 3:
            existing_embeddings.append(new_embedding)
        else:
            existing_embeddings.pop(0)
            existing_embeddings.append(new_embedding)

        # Serialize list of numpy arrays for voice_embeddings_list column
        list_bytes = embeddings_list_to_bytes(existing_embeddings)
        # Also serialize latest single embedding for backward compatibility with voice_embedding column
        single_bytes = embedding_to_bytes(new_embedding)

        # Save to database
        success = save_voice_embedding(
            user_id,
            embedding_bytes=single_bytes,
            embeddings_list_bytes=list_bytes,
        )

        if not success:
            return jsonify({"success": False, "error": "Database update failed."}), 500

        count = len(existing_embeddings)
        record_auth_event(
            user_id,
            user["username"],
            "voice_enroll",
            True,
            details=f"Sample {count}/3 (SNR {quality['estimated_snr_db']} dB)",
        )
        return jsonify({
            "success": True,
            "message": f"Voice signature sample {count}/3 successfully enrolled!",
            "is_enrolled": 1,
            "samples_count": count,
            "quality": quality,
        })

    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Voice processing error: {str(e)}"}), 500


@voice_bp.route("/verify", methods=["POST"])
@limiter.limit("5 per minute")
def verify():
    """
    Verify voice audio against stored enrollment.
    Supports two modes:
    1. Authenticated user testing voice match from dashboard.
    2. Unauthenticated user logging in via voice ("Login with Voice") with username.
    """
    username = request.form.get("username", "").strip()
    is_login_attempt = False

    owner, token = session.get("voice_challenge_owner"), request.form.get("challenge_id")
    phrase = consume_challenge(owner, _challenge_subject(), token) if owner and token else None
    if not phrase:
        return jsonify(success=False, error="Start a new recording to get a fresh challenge."), 400

    if "user_id" in session:
        # Dashboard test mode
        user = get_user_by_id(session["user_id"])
    elif username:
        # Voice login mode
        user = get_user_by_username(username)
        is_login_attempt = True
    else:
        return jsonify({
            "success": False,
            "error": "Please provide a username or log in first.",
        }), 400

    if not user:
        return jsonify({
            "success": False,
            "error": "Voice verification could not be completed. Check the username and enrollment.",
        }), 401

    # Account-wide failure counters must not let anonymous callers lock out
    # the account owner. Keep the lockout check for authenticated dashboard tests.
    if not is_login_attempt:
        lock_status = is_voice_locked(user["id"])
        if lock_status:
            mins = lock_status.remaining_minutes
            minute_str = f"{mins} minute{'s' if mins != 1 else ''}"
            return jsonify({
                "success": False,
                "error": f"Voice verification is temporarily locked. Try again in {minute_str}.",
                "locked": True,
                "remaining_minutes": mins,
            }), 403

    has_embeddings = bool(
        ("voice_embeddings_list" in user.keys() and user["voice_embeddings_list"])
        or ("voice_embedding" in user.keys() and user["voice_embedding"])
    )
    if not user["is_enrolled"] or not has_embeddings:
        return jsonify({
            "success": False,
            "error": "Voice verification could not be completed. Check the username and enrollment.",
        }), 401

    try:
        audio_data = _get_audio_from_request()

        # Preprocess incoming test audio (denoise, trim silence & normalize amplitude before ASR and embedding)
        signal, sr = load_audio(audio_data)
        if not sr <= len(signal) <= 15 * sr or not np.isfinite(signal).all():
            return jsonify(success=False, reason="invalid_audio",
                           error="Record between 1 and 15 seconds of speech."), 400
        quality = analyze_audio_quality(signal, sr=sr)
        antispoof = check_liveness_and_spoof(signal, sr=sr)
        denoised_signal = reduce_noise(signal, sr=sr)
        cleaned_signal = clean_audio(denoised_signal, sr=sr)
        try:
            spoken = recognize_digits(cleaned_signal)
        except Exception:
            current_app.logger.exception("Spoken challenge recognizer failed")
            return jsonify(success=False, error="Voice verification is temporarily unavailable."), 503
        is_phrase_match, normalized_spoken = challenge_matches(spoken, phrase)
        event_kind = "voice_login" if is_login_attempt else "voice_verify"
        if not is_phrase_match:
            current_app.logger.info(
                "Spoken challenge mismatch: expected=%r, got=%r", phrase, normalized_spoken
            )
            record_auth_event(
                user["id"], user["username"], event_kind, False,
                details=f"Phrase mismatch (heard: {normalized_spoken or 'none'})",
            )
            err_msg = (
                "No digits were recognized. Speak clearly and record a new challenge."
                if not normalized_spoken
                else f'The digits did not match (heard: "{normalized_spoken}"). Record a new challenge.'
            )
            return jsonify(
                success=False,
                error=err_msg,
                heard=normalized_spoken,
                reason="phrase_mismatch",
                checks={
                    "phrase": {"passed": False, "heard": normalized_spoken},
                    "antispoof": antispoof,
                    "speaker": {"passed": None, "skipped": True},
                },
            ), 401
        if not antispoof["passed"]:
            record_auth_event(
                user["id"], user["username"], event_kind, False,
                details=f"Liveness/spoof risk {antispoof['risk_level']} ({antispoof['spoof_score']})",
            )
            return jsonify(
                success=False,
                error="Acoustic liveness check failed. Please speak live into the microphone.",
                reason="spoof_detected",
                checks={
                    "phrase": {"passed": True, "heard": normalized_spoken},
                    "antispoof": antispoof,
                    "speaker": {"passed": None, "skipped": True},
                },
            ), 401

        # Extract embedding from test audio
        test_embedding = extract_embedding(cleaned_signal, sr=sr)

        # Retrieve enrolled reference embeddings
        stored_embeddings = []
        if "voice_embeddings_list" in user.keys() and user["voice_embeddings_list"]:
            stored_embeddings = bytes_to_embeddings_list(user["voice_embeddings_list"])

        # Backward compatibility with existing single voice_embedding BLOB column
        if not stored_embeddings and "voice_embedding" in user.keys() and user["voice_embedding"]:
            try:
                stored_embeddings = [bytes_to_embedding(user["voice_embedding"])]
            except Exception:
                stored_embeddings = []

        if not stored_embeddings:
            return jsonify({
                "success": False,
                "error": "No valid voice embeddings found for user. Please enroll first.",
            }), 400

        # During verification in compute_similarity, compare the test embedding
        # against all stored embeddings and use the maximum cosine similarity score as the final score.
        score = compute_similarity(stored_embeddings, test_embedding)

        # Map score [-1, 1] to human-friendly percentage [0, 100]
        percentage = max(0.0, min(100.0, float((score + 1.0) / 2.0 * 100)))

        is_match = bool(score >= SIMILARITY_THRESHOLD)

        if is_match:
            # On a successful match reset the counter
            reset_voice_fail(user["id"])
            if is_login_attempt:
                session.clear()
                session.permanent = True
                session["user_id"] = user["id"]
                session["username"] = user["username"]
            msg = "Voice verified successfully! Match confirmed."
            is_locked = False
            remaining_mins = 0
            record_auth_event(
                user["id"], user["username"], event_kind, True,
                score=round(float(score), 4), details="Speaker, phrase, and liveness verified",
            )
        else:
            record_auth_event(
                user["id"], user["username"], event_kind, False,
                score=round(float(score), 4), details="Speaker similarity below threshold",
            )
            # Anonymous login attempts are limited by IP, not by a shared
            # account counter, so an attacker cannot lock out another user.
            if is_login_attempt:
                is_locked = False
                remaining_mins = 0
                msg = "Voice verification failed. Speaker does not match enrolled profile."
            else:
                fail_result = increment_voice_fail(user["id"])
                is_locked = fail_result.locked
                remaining_mins = fail_result.remaining_minutes
                if is_locked:
                    minute_str = f"{remaining_mins} minute{'s' if remaining_mins != 1 else ''}"
                    msg = f"Voice verification failed. Maximum attempts exceeded. Verification is locked for {minute_str}."
                else:
                    attempts_left = max(0, 5 - fail_result.count)
                    msg = f"Voice verification failed. Speaker does not match enrolled profile. ({attempts_left} attempt{'s' if attempts_left != 1 else ''} remaining before lock)"

        return jsonify({
            "success": True,
            "matched": is_match,
            "score": round(float(score), 4),
            "percentage": round(percentage, 1),
            "threshold": SIMILARITY_THRESHOLD,
            "message": msg,
            "locked": is_locked,
            "remaining_minutes": remaining_mins,
            "logged_in": is_login_attempt and is_match,
            "redirect_url": "/dashboard" if (is_login_attempt and is_match) else None,
            "quality": quality,
            "checks": {
                "phrase": {"passed": True, "heard": normalized_spoken},
                "antispoof": antispoof,
                "speaker": {"passed": is_match, "score": round(float(score), 4), "threshold": SIMILARITY_THRESHOLD},
            },
        })

    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Verification error: {str(e)}"}), 500


@voice_bp.route("/reset", methods=["POST"])
@login_required
def reset():
    """Reset and delete current user's enrolled voice signature."""
    user_id = session.get("user_id")
    success = delete_voice_embedding(user_id)
    if success:
        return jsonify({"success": True, "message": "Voice profile removed. You can now re-enroll."})
    return jsonify({"success": False, "error": "Failed to reset voice profile."}), 500


@voice_bp.route("/status", methods=["GET"])
@login_required
def status():
    """Get enrollment status for the currently authenticated user."""
    user = get_user_by_id(session["user_id"])

    if not user:
        return jsonify({"enrolled": False, "user_found": False})

    has_embeddings = bool(
        ("voice_embeddings_list" in user.keys() and user["voice_embeddings_list"])
        or ("voice_embedding" in user.keys() and user["voice_embedding"])
    )
    enrolled = bool(user["is_enrolled"] and has_embeddings)
    samples_count = 0
    if "voice_embeddings_list" in user.keys() and user["voice_embeddings_list"]:
        samples_count = len(bytes_to_embeddings_list(user["voice_embeddings_list"]))
    elif "voice_embedding" in user.keys() and user["voice_embedding"]:
        samples_count = 1

    lock_status = is_voice_locked(user["id"])
    return jsonify({
        "user_found": True,
        "username": user["username"],
        "enrolled": enrolled,
        "samples_count": samples_count,
        "enrolled_at": str(user["enrolled_at"]) if user["enrolled_at"] else None,
        "locked": bool(lock_status),
        "remaining_minutes": lock_status.remaining_minutes if lock_status else 0,
    })


@voice_bp.route("/analyze", methods=["POST"])
@login_required
def analyze():
    """Analyze uploaded or recorded audio for quality, SNR, and acoustic liveness."""
    try:
        audio_data = _get_audio_from_request()
        signal, sr = load_audio(audio_data)
        quality = analyze_audio_quality(signal, sr=sr)
        antispoof = check_liveness_and_spoof(signal, sr=sr)
        return jsonify({"success": True, "quality": quality, "antispoof": antispoof})
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Audio analysis error: {str(e)}"}), 500


@voice_bp.route("/history", methods=["GET"])
@login_required
def history():
    """Return recent authentication and voice verification history for the current user."""
    events = get_user_auth_history(session["user_id"], limit=15)
    return jsonify({"success": True, "events": events})


@voice_bp.route("/evaluation", methods=["GET"])
@login_required
def evaluation():
    """Return real ML evaluation reports from ml/*.json (never hardcoded)."""
    ml_dir = Path(__file__).resolve().parent / "ml"
    reports = {}
    for key, filename in [
        ("development", "login_development.json"),
        ("test", "login_test.json"),
        ("noise", "noise_development.json"),
        ("hybrid", "hybrid_evaluation.json"),
    ]:
        path = ml_dir / filename
        if path.is_file():
            try:
                reports[key] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                pass
    return jsonify({"success": True, "reports": reports})
