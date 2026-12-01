"""
Authentication blueprint for Voice-Based Authentication System.
Handles registration, password-based login, logout, and protected dashboard access.
"""

import functools
import re
import bcrypt
from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    jsonify,
)
from database import (
    create_user,
    get_user_by_username,
    get_user_by_identifier,
    get_user_by_id,
    reset_voice_fail,
    get_voice_fail_count,
    log_auth_attempt,
    get_recent_auth_attempts,
)

auth_bp = Blueprint("auth", __name__)

FALLBACK_EXCEEDED_MESSAGE = (
    "You have exceeded 3 failed voice authentication attempts. "
    "Please log in using your password."
)
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str) -> str:
    """Hash password using bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify plain password against bcrypt hash."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"), hashed_password.encode("utf-8")
        )
    except Exception:
        return False


def login_required(view):
    """Decorator to protect routes requiring authentication."""

    @functools.wraps(view)
    def wrapped_view(**kwargs):
        if "user_id" not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("auth.login"))
        return view(**kwargs)

    return wrapped_view


def _clear_voice_fallback_session():
    """Clear session-level voice failure and fallback markers."""
    session.pop("voice_fallback_required", None)
    session.pop("voice_fallback_identifier", None)
    session.pop("voice_fail_counts", None)


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """User registration route."""
    if "user_id" in session:
        return redirect(url_for("auth.dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Validation
        if not username or len(username) < 3:
            flash("Username must be at least 3 characters long.", "danger")
            return render_template("register.html", username=username, email=email)

        if email and not EMAIL_REGEX.match(email):
            flash("Please enter a valid email address.", "danger")
            return render_template("register.html", username=username, email=email)

        if not password or len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("register.html", username=username, email=email)

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html", username=username, email=email)

        pwd_hash = hash_password(password)
        user_id = create_user(username, pwd_hash, email=email or None)

        if user_id is None:
            flash("Username or email is already registered. Please choose another.", "danger")
            return render_template("register.html", username=username, email=email)

        # Log in the newly registered user
        session.clear()
        session["user_id"] = user_id
        session["username"] = username
        session["auth_method"] = "password"
        flash("Registration successful! You can now enroll your voice signature.", "success")
        return redirect(url_for("auth.dashboard"))

    return render_template("register.html")


def _handle_password_login(template_name: str, default_mode: str = "password"):
    """Shared password authentication logic for /login and /password-login."""
    identifier = (
        request.form.get("identifier")
        or request.form.get("username")
        or ""
    ).strip()
    password = request.form.get("password", "")
    fallback_flag = bool(
        session.get("voice_fallback_required")
        or request.args.get("fallback") == "1"
    )

    if not identifier or not password:
        flash("Please enter both username/email and password.", "danger")
        return render_template(
            template_name,
            username=identifier,
            active_mode=default_mode,
            fallback_required=fallback_flag,
            fallback_message=FALLBACK_EXCEEDED_MESSAGE if fallback_flag else None,
        )

    user = get_user_by_identifier(identifier)
    if user is None or not verify_password(password, user["password_hash"]):
        log_auth_attempt(
            identifier=identifier,
            method="password",
            success=False,
            user_id=user["id"] if user else None,
            ip_address=request.remote_addr,
            message="Invalid username/email or password",
        )
        flash("Invalid username/email or password.", "danger")
        return render_template(
            template_name,
            username=identifier,
            active_mode=default_mode,
            fallback_required=fallback_flag,
            fallback_message=FALLBACK_EXCEEDED_MESSAGE if fallback_flag else None,
        )

    # Successful password login resets voice fail attempts
    reset_voice_fail(user["id"])
    _clear_voice_fallback_session()
    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["auth_method"] = "password"

    log_auth_attempt(
        identifier=identifier,
        method="password",
        success=True,
        user_id=user["id"],
        ip_address=request.remote_addr,
        message="Password authentication successful",
    )
    flash(f"Welcome back, {user['username']}!", "success")
    return redirect(url_for("auth.dashboard"))


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Unified login route supporting Voice Login and Password Login."""
    if "user_id" in session:
        return redirect(url_for("auth.dashboard"))

    if request.method == "POST":
        return _handle_password_login("index.html", default_mode="password")

    requested_mode = request.args.get("mode", "").strip().lower()
    fallback_param = request.args.get("fallback") == "1"
    session_fallback = bool(session.get("voice_fallback_required"))
    fallback_required = fallback_param or session_fallback

    identifier_hint = (
        request.args.get("username")
        or session.get("voice_fallback_identifier")
        or ""
    ).strip()

    # Check DB state if username hint provided so page reload cannot bypass limit
    if identifier_hint and not fallback_required:
        user = get_user_by_identifier(identifier_hint)
        if user and get_voice_fail_count(user["id"]) >= 3:
            fallback_required = True

    if fallback_required:
        active_mode = "password"
    elif requested_mode in ("password", "voice"):
        active_mode = requested_mode
    else:
        active_mode = "voice"

    return render_template(
        "index.html",
        username=identifier_hint,
        active_mode=active_mode,
        fallback_required=fallback_required,
        fallback_message=FALLBACK_EXCEEDED_MESSAGE if fallback_required else None,
    )


@auth_bp.route("/password-login", methods=["GET", "POST"])
def password_login():
    """Dedicated password fallback login page."""
    if "user_id" in session:
        return redirect(url_for("auth.dashboard"))

    if request.method == "POST":
        return _handle_password_login("password_login.html", default_mode="password")

    fallback_required = bool(
        request.args.get("fallback") == "1"
        or session.get("voice_fallback_required")
    )
    identifier_hint = (
        request.args.get("username")
        or session.get("voice_fallback_identifier")
        or ""
    ).strip()

    if identifier_hint and not fallback_required:
        user = get_user_by_identifier(identifier_hint)
        if user and get_voice_fail_count(user["id"]) >= 3:
            fallback_required = True

    return render_template(
        "password_login.html",
        username=identifier_hint,
        fallback_required=fallback_required,
        fallback_message=FALLBACK_EXCEEDED_MESSAGE if fallback_required else None,
    )


@auth_bp.route("/logout")
def logout():
    """Log out current user."""
    session.clear()
    flash("You have been logged out successfully.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/dashboard")
@login_required
def dashboard():
    """Protected user dashboard displaying voice enrollment status."""
    user = get_user_by_id(session["user_id"])
    if user is None:
        session.clear()
        return redirect(url_for("auth.login"))

    recent_attempts = get_recent_auth_attempts(user_id=user["id"], limit=8)
    return render_template(
        "dashboard.html",
        user=user,
        recent_attempts=recent_attempts,
        auth_method=session.get("auth_method", "password"),
    )

