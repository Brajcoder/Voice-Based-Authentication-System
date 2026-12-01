"""
Voice enrollment and verification routes for Voice-Based Authentication System.
Handles audio ingestion, ML embedding generation, cosine similarity scoring,
and speaker verification thresholds.
"""

from flask import Blueprint, request, jsonify, session
import numpy as np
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
)
from auth import login_required
from extensions import limiter
from ml.preprocess import preprocess_audio
from ml.model import (
    extract_embedding,
    compute_similarity,
    embedding_to_bytes,
    bytes_to_embedding,
)

voice_bp = Blueprint("voice", __name__, url_prefix="/voice")

# Cosine-similarity operating point for Resemblyzer d-vectors.
SIMILARITY_THRESHOLD = 0.6993
# Enrollment keeps at most this many templates per user (FIFO ring buffer).
MAX_VOICE_SAMPLES = 3
# Failure count used in the verification response message.
MAX_VOICE_FAILURES = 5


def _error(message: str, status_code: int):
    """Standard JSON error response for the voice endpoints."""
    return jsonify({"success": False, "error": message}), status_code


def _get_audio_from_request():
    """Read WAV bytes from the multipart `audio` field or the raw request body."""
    if "audio" in request.files:
        audio_file = request.files["audio"]
        if not audio_file or audio_file.filename == "":
            raise ValueError("No audio file selected.")
        data = audio_file.read()
        if not data:
            raise ValueError("Uploaded audio file is empty.")
        return data

    data = request.get_data()
    if not data:
        raise ValueError("No audio payload received in request.")
    return data


def _load_stored_embeddings(user) -> list:
    """
    Collect every usable enrollment template for a user (deliverables 13/15).

    The multi-sample list column is preferred. The legacy single-embedding
    column is used as a fallback so accounts enrolled before multi-sample
    support keep working.
    """
    embeddings = []
    if user is None:
        return embeddings

    try:
        raw_list = user["voice_embeddings_list"] if "voice_embeddings_list" in user.keys() else None
        if raw_list:
            embeddings = bytes_to_embeddings_list(raw_list)
    except Exception:
        embeddings = []

    if not embeddings:
        try:
            raw_single = user["voice_embedding"] if "voice_embedding" in user.keys() else None
            if raw_single:
                embeddings = [bytes_to_embedding(raw_single)]
        except Exception:
            embeddings = []

    return [np.asarray(e, dtype=np.float32) for e in embeddings if np.asarray(e).size > 0]


@voice_bp.route("/enroll", methods=["POST"])
@limiter.limit("10 per minute")
@login_required
def enroll():
    """
    POST /voice/enroll (deliverable 13).

    Receive the browser's WAV upload, preprocess it, extract a normalized
    speaker embedding and persist it. Up to three samples are kept per user;
    a fourth sample replaces the oldest one (FIFO). A copy of the newest
    embedding is also written to the legacy single-embedding column.
    """
    user_id = session.get("user_id")
    user = get_user_by_id(user_id)
    if not user:
        return _error("User not found.", 404)

    try:
        audio_data = _get_audio_from_request()

        # Clean audio and turn it into a fixed-length speaker vector.
        cleaned_signal, sr = preprocess_audio(audio_data)
        new_embedding = np.asarray(extract_embedding(cleaned_signal, sr=sr), dtype=np.float32)
        if new_embedding.size == 0:
            raise ValueError("Could not extract a voice embedding from the recording.")

        # Append the new template and keep the ring buffer within its limit.
        templates = _load_stored_embeddings(user)
        templates.append(new_embedding)
        templates = templates[-MAX_VOICE_SAMPLES:]

        list_bytes = embeddings_list_to_bytes(templates)
        single_bytes = embedding_to_bytes(new_embedding)
        if not save_voice_embedding(
            user_id,
            embedding_bytes=single_bytes,
            embeddings_list_bytes=list_bytes,
        ):
            return _error("Database update failed.", 500)

        count = len(templates)
        return jsonify({
            "success": True,
            "message": f"Voice signature sample {count}/{MAX_VOICE_SAMPLES} successfully enrolled!",
            "is_enrolled": 1,
            "samples_count": count,
        })

    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception as exc:
        return _error(f"Voice processing error: {exc}", 500)


@voice_bp.route("/verify", methods=["POST"])
@limiter.limit("5 per minute")
def verify():
    """
    POST /voice/verify (deliverable 15).

    Two modes are supported: an authenticated user testing their voice from
    the dashboard, and an anonymous visitor logging in with a username plus
    a voice sample. Both end in the same JSON pass/fail response.
    """
    username = request.form.get("username", "").strip()
    login_attempt = False

    if "user_id" in session:
        user = get_user_by_id(session["user_id"])
    elif username:
        user = get_user_by_username(username)
        login_attempt = True
    else:
        return _error("Please provide a username or log in first.", 400)

    if not user:
        return _error("User not found.", 404)

    # Refuse locked accounts before doing any expensive audio processing.
    lock = is_voice_locked(user["id"])
    if lock:
        minutes = lock.remaining_minutes
        return jsonify({
            "success": False,
            "error": (
                "Voice login is locked due to too many failed attempts. "
                f"Try again in {minutes} minute{'s' if minutes != 1 else ''}."
            ),
            "locked": True,
            "remaining_minutes": minutes,
        }), 403

    templates = _load_stored_embeddings(user)
    if not user["is_enrolled"] or not templates:
        return _error("No voice signature enrolled for this user. Please enroll first.", 400)

    try:
        audio_data = _get_audio_from_request()
        cleaned_signal, sr = preprocess_audio(audio_data)
        live_embedding = extract_embedding(cleaned_signal, sr=sr)

        # Score the live sample against every enrolled template (deliverable 14).
        score = compute_similarity(templates, live_embedding)
        percentage = max(0.0, min(100.0, (float(score) + 1.0) / 2.0 * 100.0))
        matched = bool(score >= SIMILARITY_THRESHOLD)

        if matched:
            reset_voice_fail(user["id"])
            if login_attempt:
                session.clear()
                session["user_id"] = user["id"]
                session["username"] = user["username"]
            message = "Voice verified successfully! Match confirmed."
            locked, remaining = False, 0
        else:
            fail_result = increment_voice_fail(user["id"])
            locked = bool(fail_result.locked)
            remaining = int(fail_result.remaining_minutes)
            if locked:
                message = (
                    "Voice verification failed. Maximum attempts exceeded. "
                    f"Voice login is locked for {remaining} minute{'s' if remaining != 1 else ''}."
                )
            else:
                attempts_left = max(0, MAX_VOICE_FAILURES - int(fail_result.count))
                message = (
                    "Voice verification failed. Speaker does not match enrolled profile. "
                    f"({attempts_left} attempt{'s' if attempts_left != 1 else ''} remaining before lock)"
                )

        return jsonify({
            "success": True,
            "matched": matched,
            "score": round(float(score), 4),
            "percentage": round(percentage, 1),
            "threshold": SIMILARITY_THRESHOLD,
            "message": message,
            "locked": locked,
            "remaining_minutes": remaining,
            "logged_in": bool(login_attempt and matched),
            "redirect_url": "/dashboard" if (login_attempt and matched) else None,
        })

    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception as exc:
        return _error(f"Verification error: {exc}", 500)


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
def status():
    """Get enrollment status for current user or specified username."""
    if "user_id" in session:
        user = get_user_by_id(session["user_id"])
    else:
        username = request.args.get("username", "").strip()
        user = get_user_by_username(username) if username else None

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
