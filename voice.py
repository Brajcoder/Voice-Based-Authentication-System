"""
Voice enrollment and verification routes for Voice-Based Authentication System.
Handles audio ingestion, format/size validation, ML embedding generation,
cosine similarity scoring, threshold verification, and 3-attempt fallback enforcement.
"""

import os
import random
from flask import Blueprint, request, jsonify, session, current_app, url_for
from database import (
    get_user_by_id,
    get_user_by_identifier,
    save_voice_embedding,
    delete_voice_embedding,
    embeddings_list_to_bytes,
    bytes_to_embeddings_list,
    increment_voice_fail,
    reset_voice_fail,
    get_voice_fail_count,
    is_voice_locked,
    log_auth_attempt,
)
from auth import login_required, FALLBACK_EXCEEDED_MESSAGE
from extensions import limiter
from ml.preprocess import preprocess_audio
from ml.model import (
    extract_embedding,
    extract_embedding_cnn,
    extract_embedding_ecapa,
    compute_similarity,
    embedding_to_bytes,
    bytes_to_embedding,
)

voice_bp = Blueprint("voice", __name__, url_prefix="/voice")

# Default cosine similarity threshold for Resemblyzer d-vectors (configurable via env/app.config)
SIMILARITY_THRESHOLD = float(os.environ.get("VOICE_SIMILARITY_THRESHOLD", "0.6993"))
MAX_VOICE_FALLBACK_ATTEMPTS = 3
MAX_AUDIO_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per upload
MIN_AUDIO_FILE_BYTES = 45  # Must exceed 44-byte WAV header
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".webm", ".ogg", ".mp3", ".flac", ".m4a"}
CHALLENGE_PHRASES = [
    "My voice is my secure password",
    "Verify my acoustic identity now",
    "Secure access granted by my voice",
    "Biometric voice login check seven four",
    "Confirm speaker identity for access",
]


def get_similarity_threshold() -> float:
    """Return configured voice verification similarity threshold."""
    try:
        return float(
            current_app.config.get("VOICE_SIMILARITY_THRESHOLD", SIMILARITY_THRESHOLD)
        )
    except RuntimeError:
        return SIMILARITY_THRESHOLD


def get_active_model_backend() -> str:
    """Return active speaker embedding backend ('resemblyzer', 'cnn', or 'ecapa-tdnn')."""
    try:
        return str(
            current_app.config.get(
                "VOICE_MODEL_BACKEND",
                os.environ.get("VOICE_MODEL_BACKEND", "resemblyzer"),
            )
        ).lower()
    except RuntimeError:
        return os.environ.get("VOICE_MODEL_BACKEND", "resemblyzer").lower()


def extract_active_embedding(signal, sr: int = 16000):
    """Extract speaker embedding using the configured verification model backend."""
    backend = get_active_model_backend()
    if backend == "cnn":
        return extract_embedding_cnn(signal, sr=sr)
    if backend in ("ecapa", "ecapa-tdnn"):
        return extract_embedding_ecapa(signal, sr=sr)
    return extract_embedding(signal, sr=sr)


def _validate_audio_upload(filename: str | None, content_type: str | None, data: bytes) -> None:
    """Validate uploaded audio format and byte size constraints."""
    if not data or len(data) < MIN_AUDIO_FILE_BYTES:
        raise ValueError("Audio payload is empty or too small to contain valid speech.")
    if len(data) > MAX_AUDIO_FILE_BYTES:
        raise ValueError(
            f"Audio file exceeds maximum allowed size ({MAX_AUDIO_FILE_BYTES // (1024 * 1024)} MB)."
        )

    if filename:
        _, ext = os.path.splitext(filename.lower())
        if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}."
            )

    if content_type:
        ct_lower = content_type.split(";")[0].strip().lower()
        allowed_mime_prefixes = ("audio/", "video/webm", "application/octet-stream")
        if ct_lower and not ct_lower.startswith(allowed_mime_prefixes):
            raise ValueError(f"Unsupported audio MIME type '{ct_lower}'.")


def _get_audio_from_request() -> bytes:
    """Extract and validate audio data from either multipart form upload or raw body."""
    if "audio" in request.files:
        audio_file = request.files["audio"]
        if not audio_file or audio_file.filename == "":
            raise ValueError("No audio file selected.")
        data = audio_file.read()
        _validate_audio_upload(audio_file.filename, audio_file.mimetype, data)
        return data

    # Raw audio bytes in request body
    data = request.get_data()
    if data and len(data) > 0:
        _validate_audio_upload(None, request.content_type, data)
        return data

    raise ValueError("No audio payload received in request.")


@voice_bp.route("/challenge", methods=["GET"])
def challenge():
    """Return a randomized spoken challenge phrase for basic replay awareness."""
    phrase = random.choice(CHALLENGE_PHRASES)
    session["voice_challenge_phrase"] = phrase
    return jsonify({"success": True, "phrase": phrase})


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

        # Preprocess and clean audio
        cleaned_signal, sr = preprocess_audio(audio_data)

        # Extract normalized embedding
        new_embedding = extract_active_embedding(cleaned_signal, sr=sr)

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
        return jsonify({
            "success": True,
            "message": f"Voice signature sample {count}/3 successfully enrolled!",
            "is_enrolled": 1,
            "samples_count": count,
        })

    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Voice processing error: {str(e)}"}), 500


@voice_bp.route("/verify", methods=["POST"])
@limiter.limit("15 per minute")
def verify():
    """
    Verify voice audio against stored enrollment.
    Supports two modes:
    1. Authenticated user testing voice match from dashboard.
    2. Unauthenticated user logging in via voice ("Login with Voice") with username or email.
    Enforces 3 consecutive failed voice attempts -> automatic password fallback redirect.
    """
    identifier = (
        request.form.get("username")
        or request.form.get("identifier")
        or ""
    ).strip()
    is_login_attempt = False

    if "user_id" in session:
        # Dashboard test mode
        user = get_user_by_id(session["user_id"])
        identifier = user["username"] if user else identifier
    elif identifier:
        # Voice login mode (supports username or email)
        user = get_user_by_identifier(identifier)
        is_login_attempt = True
    else:
        return jsonify({
            "success": False,
            "authenticated": False,
            "error": "Please provide a username or email first.",
        }), 400

    if not user:
        return jsonify({
            "success": False,
            "authenticated": False,
            "error": "User not found.",
        }), 404

    fallback_url = url_for("auth.password_login", fallback=1, username=user["username"])
    session_fail_counts = dict(session.get("voice_fail_counts") or {})
    ident_key = user["username"].lower()

    # Check if 3-attempt password fallback is already triggered (persisted in DB & session)
    if is_login_attempt:
        db_fail_count = get_voice_fail_count(user["id"])
        sess_fail_count = int(session_fail_counts.get(ident_key, 0))
        effective_fail_count = max(db_fail_count, sess_fail_count)
        if effective_fail_count >= MAX_VOICE_FALLBACK_ATTEMPTS:
            session["voice_fallback_required"] = True
            session["voice_fallback_identifier"] = user["username"]
            return jsonify({
                "success": False,
                "authenticated": False,
                "matched": False,
                "message": FALLBACK_EXCEEDED_MESSAGE,
                "error": FALLBACK_EXCEEDED_MESSAGE,
                "fail_count": effective_fail_count,
                "attempts_remaining": 0,
                "fallback_required": True,
                "fallback_url": fallback_url,
            }), 403

    # Before processing audio check if the user is locked (5-attempt temporary lockout)
    lock_status = is_voice_locked(user["id"])
    if lock_status:
        mins = lock_status.remaining_minutes
        minute_str = f"{mins} minute{'s' if mins != 1 else ''}"
        return jsonify({
            "success": False,
            "authenticated": False,
            "matched": False,
            "error": f"Voice login is locked due to too many failed attempts. Try again in {minute_str}.",
            "locked": True,
            "remaining_minutes": mins,
            "fallback_required": is_login_attempt,
            "fallback_url": fallback_url if is_login_attempt else None,
        }), 403

    has_embeddings = bool(
        ("voice_embeddings_list" in user.keys() and user["voice_embeddings_list"])
        or ("voice_embedding" in user.keys() and user["voice_embedding"])
    )
    if not user["is_enrolled"] or not has_embeddings:
        return jsonify({
            "success": False,
            "authenticated": False,
            "error": "No voice signature enrolled for this user. Please log in with password and enroll first.",
        }), 400

    try:
        audio_data = _get_audio_from_request()

        # Preprocess incoming test audio
        cleaned_signal, sr = preprocess_audio(audio_data)

        # Extract embedding from test audio
        test_embedding = extract_active_embedding(cleaned_signal, sr=sr)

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
                "authenticated": False,
                "error": "No valid voice embeddings found for user. Please enroll first.",
            }), 400

        threshold = get_similarity_threshold()
        score = compute_similarity(stored_embeddings, test_embedding)

        # Map score [-1, 1] to human-friendly percentage [0, 100]
        percentage = max(0.0, min(100.0, float((score + 1.0) / 2.0 * 100)))
        is_match = bool(score >= threshold)

        if is_match:
            reset_voice_fail(user["id"])
            session_fail_counts.pop(ident_key, None)
            session["voice_fail_counts"] = session_fail_counts
            session.pop("voice_fallback_required", None)
            session.pop("voice_fallback_identifier", None)

            if is_login_attempt:
                session.clear()
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                session["auth_method"] = "voice"

            msg = "Voice authentication successful"
            fail_count = 0
            attempts_remaining = MAX_VOICE_FALLBACK_ATTEMPTS
            fallback_required = False
            is_locked = False
            remaining_mins = 0
            log_auth_attempt(
                identifier=user["username"],
                method="voice",
                success=True,
                user_id=user["id"],
                similarity_score=score,
                ip_address=request.remote_addr,
                message=msg,
            )
        else:
            fail_result = increment_voice_fail(user["id"])
            fail_count = fail_result.count
            is_locked = fail_result.locked
            remaining_mins = fail_result.remaining_minutes

            session_fail_counts[ident_key] = fail_count
            session["voice_fail_counts"] = session_fail_counts

            if is_login_attempt and fail_count >= MAX_VOICE_FALLBACK_ATTEMPTS:
                fallback_required = True
                session["voice_fallback_required"] = True
                session["voice_fallback_identifier"] = user["username"]
                attempts_remaining = 0
                msg = FALLBACK_EXCEEDED_MESSAGE
            elif is_locked:
                fallback_required = is_login_attempt
                attempts_remaining = 0
                minute_str = f"{remaining_mins} minute{'s' if remaining_mins != 1 else ''}"
                msg = f"Voice verification failed. Maximum attempts exceeded. Voice login is locked for {minute_str}."
            else:
                fallback_required = False
                limit = MAX_VOICE_FALLBACK_ATTEMPTS if is_login_attempt else 5
                attempts_remaining = max(0, limit - fail_count)
                label = "password fallback" if is_login_attempt else "lock"
                msg = (
                    f"Voice authentication failed. "
                    f"({attempts_remaining} attempt{'s' if attempts_remaining != 1 else ''} remaining before {label})"
                )

            log_auth_attempt(
                identifier=user["username"],
                method="voice",
                success=False,
                user_id=user["id"],
                similarity_score=score,
                ip_address=request.remote_addr,
                message=msg,
            )

        return jsonify({
            "success": True,
            "authenticated": is_match,
            "matched": is_match,
            "score": round(float(score), 4),
            "percentage": round(percentage, 1),
            "threshold": threshold,
            "model_backend": get_active_model_backend(),
            "message": msg,
            "fail_count": fail_count,
            "attempts_remaining": attempts_remaining,
            "fallback_required": fallback_required,
            "fallback_url": fallback_url if fallback_required else None,
            "locked": is_locked,
            "remaining_minutes": remaining_mins,
            "logged_in": is_login_attempt and is_match,
            "redirect_url": "/dashboard" if (is_login_attempt and is_match) else None,
        })

    except ValueError as e:
        return jsonify({"success": False, "authenticated": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "authenticated": False, "error": f"Verification error: {str(e)}"}), 500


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
    """Get enrollment and fallback status for current user or specified username/email."""
    if "user_id" in session:
        user = get_user_by_id(session["user_id"])
    else:
        identifier = (
            request.args.get("username")
            or request.args.get("identifier")
            or ""
        ).strip()
        user = get_user_by_identifier(identifier) if identifier else None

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
    fail_count = get_voice_fail_count(user["id"])
    fallback_required = fail_count >= MAX_VOICE_FALLBACK_ATTEMPTS
    return jsonify({
        "user_found": True,
        "username": user["username"],
        "enrolled": enrolled,
        "samples_count": samples_count,
        "enrolled_at": str(user["enrolled_at"]) if user["enrolled_at"] else None,
        "fail_count": fail_count,
        "attempts_remaining": max(0, MAX_VOICE_FALLBACK_ATTEMPTS - fail_count),
        "fallback_required": fallback_required,
        "fallback_url": url_for("auth.password_login", fallback=1, username=user["username"]) if fallback_required else None,
        "locked": bool(lock_status),
        "remaining_minutes": lock_status.remaining_minutes if lock_status else 0,
    })
