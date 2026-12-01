"""
Flask routes for Model Evaluation (Task 18) and CNN vs ECAPA-TDNN Comparison (Task 19).
All dashboard pages and execution endpoints are protected by @login_required.
"""

import os
from flask import (
    Blueprint,
    render_template,
    jsonify,
    request,
    session,
    redirect,
    url_for,
    send_from_directory,
)
from auth import login_required
from database import get_user_by_id
from ml.model import get_models_status
from ml.evaluate import (
    PLOTS_DIR,
    load_saved_evaluation_results,
    load_saved_comparison_results,
    run_full_evaluation_and_comparison,
)

eval_bp = Blueprint("evaluation", __name__)


@eval_bp.route("/evaluation")
@login_required
def evaluation_dashboard():
    """Render the EER Model Evaluation Dashboard (Task 18)."""
    user = get_user_by_id(session["user_id"])
    if user is None:
        session.clear()
        return redirect(url_for("auth.login"))

    results = load_saved_evaluation_results()
    models_status = get_models_status()
    return render_template(
        "evaluation.html",
        user=user,
        results=results,
        models_status=models_status,
    )


@eval_bp.route("/comparison")
@login_required
def comparison_dashboard():
    """Render the Custom CNN vs ECAPA-TDNN Comparison Dashboard (Task 19)."""
    user = get_user_by_id(session["user_id"])
    if user is None:
        session.clear()
        return redirect(url_for("auth.login"))

    comparison = load_saved_comparison_results()
    models_status = get_models_status()
    return render_template(
        "comparison.html",
        user=user,
        comparison=comparison,
        models_status=models_status,
    )


@eval_bp.route("/api/evaluate/run", methods=["POST"])
@login_required
def run_evaluation_api():
    """Trigger live evaluation & comparison on available dataset."""
    payload = request.get_json(silent=True) or {}
    primary = payload.get("primary", "ecapa")
    if primary not in ("ecapa", "cnn"):
        primary = "ecapa"

    try:
        eval_payload, comp_payload = run_full_evaluation_and_comparison(
            primary_eer_model=primary,
            include_resemblyzer=bool(payload.get("include_resemblyzer", False)),
        )
        return jsonify({
            "success": True,
            "evaluation": eval_payload,
            "comparison": comp_payload,
        })
    except FileNotFoundError as e:
        return jsonify({"success": False, "error": str(e)}), 404
    except Exception as e:
        return jsonify({"success": False, "error": f"Evaluation failed: {str(e)}"}), 500


@eval_bp.route("/api/evaluate/results", methods=["GET"])
@login_required
def get_evaluation_results_api():
    """Return saved EER evaluation JSON results."""
    results = load_saved_evaluation_results()
    if results is None:
        return jsonify({
            "success": False,
            "error": "No evaluation results found yet. Run evaluation first.",
            "models_status": get_models_status(),
        }), 404
    return jsonify({"success": True, "results": results, "models_status": get_models_status()})


@eval_bp.route("/api/comparison/results", methods=["GET"])
@login_required
def get_comparison_results_api():
    """Return saved CNN vs ECAPA-TDNN comparison JSON results."""
    comparison = load_saved_comparison_results()
    if comparison is None:
        return jsonify({
            "success": False,
            "error": "No comparison results found yet. Run comparison first.",
            "models_status": get_models_status(),
        }), 404
    return jsonify({"success": True, "comparison": comparison, "models_status": get_models_status()})


@eval_bp.route("/results/plots/<path:filename>")
@login_required
def serve_plot(filename: str):
    """Serve generated Matplotlib PNG plots from results/plots/."""
    if not os.path.isdir(PLOTS_DIR):
        return jsonify({"error": "Plots directory not found"}), 404
    return send_from_directory(PLOTS_DIR, filename)
