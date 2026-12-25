"""API behind the website: server stats, optics simulator and Mathcad converter."""
import math
import os
import sys
import threading
from pathlib import Path

# Must be set before numpy is imported. These matrices are small, and on a busy server
# one simulation took 17 s with a thread per core but 0.5 s with a single thread.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from flask import Flask, jsonify, request
from flask_cors import CORS

import stats_db

REPO = Path(__file__).resolve().parent.parent
# The converter is its own repo, cloned next to this one.
sys.path += [str(REPO), str(REPO.parent / "Mathcad2LaTex")]

from OpticSimProj.simulator import simulate_optical_structure

try:
    from mathcad_to_latex import convert_mathcad_to_latex
except ImportError:
    print("Mathcad2LaTex not found, so the converter is disabled", file=sys.stderr)
    convert_mathcad_to_latex = None

ALLOWED_ORIGINS = ["https://ulriktj.github.io", r"http://localhost:\d+"]

STRUCTURES = ("ar_coating", "flat", "taper")

# JSON name: (simulator argument, default, lowest, highest). Lengths are in metres,
# and glassSize is the radius of the fiber's core.
SIMULATION_PARAMS = {
    "outerRadius": ("outer_radius", 10e-6, 1e-6, 20e-6),
    "innerRadius": ("inner_radius", 1e-6, 1e-8, 10e-6),
    "n1": ("n1", 3.5, 1, 5),
    "n2": ("n2", 1.0, 1, 5),
    "modes": ("number_of_modes", 100, 10, 150),
    "wavelength": ("wavelength", 950e-9, 400e-9, 2000e-9),
    "glassIndex": ("glass_index", 1.49, 1, 5),
    "glassCladdingIndex": ("glass_cladding_index", 1.0, 1, 5),
    "glassSize": ("glass_size", 0.9e-6, 1e-7, 20e-6),
    "glassDistance": ("glass_distance", 1e-9, 0, 10e-6),
    "taperAngle": ("taper_angle", 5.0, 1, 90),
    "arIndex": ("n_ar", 1.9, 1, 5),
    "arThickness": ("thickness_of_ar_coating", 100e-9, 0, 10e-6),
}

# Simulations are CPU heavy, so only run a couple at a time.
simulation_slots = threading.BoundedSemaphore(2)


class BadRequest(ValueError):
    """The request is invalid; the message is shown to the user."""


def json_body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise BadRequest("Expected a JSON object")
    return data


def simulation_args(data):
    structure = data.get("structure", "taper")
    if structure not in STRUCTURES:
        raise BadRequest(f"structure must be one of: {', '.join(STRUCTURES)}")

    args = {"type_of_structure": structure}
    for name, (arg, default, low, high) in SIMULATION_PARAMS.items():
        value = data.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BadRequest(f"{name} must be a number")
        # Allow for rounding when the page converts units, e.g. 20 * 1e-6.
        slack = 1e-9 * high
        if not math.isfinite(value) or not low - slack <= value <= high + slack:
            raise BadRequest(f"{name} must be between {low:g} and {high:g}")
        args[arg] = value

    args["number_of_modes"] = int(args["number_of_modes"])
    if args["inner_radius"] >= args["outer_radius"]:
        raise BadRequest("The inner radius must be smaller than the outer radius")
    if args["glass_size"] >= args["outer_radius"]:
        raise BadRequest("The glass core must be smaller than the outer radius")
    return args


def create_app():
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    CORS(app, origins=ALLOWED_ORIGINS)
    stats_db.init_db()

    @app.errorhandler(BadRequest)
    def bad_request(error):
        return jsonify(error=str(error)), 400

    @app.get("/")
    def health():
        return jsonify(status="ok")

    @app.get("/data.json")
    def stats():
        range_name = request.args.get("range", "day")
        if range_name not in stats_db.RANGES:
            raise BadRequest(f"range must be one of: {', '.join(stats_db.RANGES)}")
        response = jsonify(
            latest=stats_db.get_latest(), history=stats_db.get_history(range_name)
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/simulate")
    def simulate():
        args = simulation_args(json_body())
        if not simulation_slots.acquire(blocking=False):
            return jsonify(error="The simulator is busy, try again in a moment"), 503
        try:
            return jsonify(simulate_optical_structure(**args))
        except Exception:
            app.logger.exception("Simulation failed")
            return jsonify(error="The simulation failed for these parameters"), 500
        finally:
            simulation_slots.release()

    @app.post("/mathcad_to_latex")
    def mathcad_to_latex():
        if convert_mathcad_to_latex is None:
            return jsonify(error="The converter is not installed on the server"), 503
        expression = json_body().get("expression")
        if not isinstance(expression, str) or not expression.strip():
            raise BadRequest("No expression provided")
        try:
            return jsonify(latex=convert_mathcad_to_latex(expression))
        except Exception:
            app.logger.exception("Mathcad conversion failed")
            return jsonify(error="Could not convert that expression"), 422

    return app


if __name__ == "__main__":
    # For local development; the systemd service runs this app with waitress.
    create_app().run(host="127.0.0.1", port=5000, threaded=True)
