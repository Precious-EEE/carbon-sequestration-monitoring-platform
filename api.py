"""
CarbonIQ - REST API Server
============================
Serves the trained ML models via a lightweight HTTP API.
The index.html frontend calls these endpoints.

Start server:
    python api.py

Endpoints:
    POST /predict          → full prediction for a single site
    POST /predict/batch    → predictions for multiple sites
    GET  /predict/grid     → heatmap grid predictions
    GET  /health           → server status
    GET  /methods          → list of available sequestration methods
    GET  /feature-names    → list of input features

Dependencies:
    pip install flask flask-cors

For production deployment (Render, Railway, Heroku):
    gunicorn api:app --bind 0.0.0.0:$PORT
"""

import os
import json
import time
import traceback
from pathlib import Path

# ── Try Flask first, fallback to built-in http.server ─────────────────────────
try:
    from flask import Flask, request, jsonify
    from flask import Response
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False
    print("[API] Flask not found. Using built-in HTTP server (limited).")
    print("      Install Flask: pip install flask flask-cors")

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).parent))

from carboniq_inference import InferenceEngine, METHODS, METHOD_DISPLAY

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_DIR   = "models"
PORT        = int(os.environ.get("PORT", 5000))
DEBUG       = os.environ.get("DEBUG", "false").lower() == "true"

CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:5500",
    "https://carboniq.netlify.app",
    "*"    # allow all during development
]

# ── Load models ────────────────────────────────────────────────────────────────
print(f"[API] Loading models from {MODEL_DIR}/...")
try:
    ENGINE = InferenceEngine.load(MODEL_DIR)
    print("[API] Models loaded successfully")
    MODELS_READY = True
except Exception as e:
    print(f"[API] WARNING: Could not load models: {e}")
    print("[API] Run main.py first to train models")
    ENGINE = None
    MODELS_READY = False


# ══════════════════════════════════════════════════════════════════════════════
# FLASK APP
# ══════════════════════════════════════════════════════════════════════════════

if HAS_FLASK:
    app = Flask(__name__)

    # ── CORS middleware ────────────────────────────────────────────────────────
    @app.after_request
    def add_cors(response):
        origin = request.headers.get("Origin", "*")
        response.headers["Access-Control-Allow-Origin"]  = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        return response

    @app.before_request
    def handle_options():
        if request.method == "OPTIONS":
            from flask import make_response
            resp = make_response()
            resp.headers["Access-Control-Allow-Origin"]  = "*"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
            return resp, 200

    # ── Health check ───────────────────────────────────────────────────────────
    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status":       "ok" if MODELS_READY else "degraded",
            "models_ready": MODELS_READY,
            "version":      "1.0",
            "timestamp":    time.time(),
        })

    # ── Available methods ──────────────────────────────────────────────────────
    @app.route("/methods", methods=["GET"])
    def get_methods():
        return jsonify({
            "methods": [
                {"id": m, "display": METHOD_DISPLAY.get(m, m)}
                for m in METHODS
            ]
        })

    # ── Feature names ──────────────────────────────────────────────────────────
    @app.route("/feature-names", methods=["GET"])
    def get_feature_names():
        if not MODELS_READY:
            return jsonify({"error": "Models not loaded"}), 503
        return jsonify({"features": ENGINE.fe.feature_names_out})

    # ── Single site prediction ─────────────────────────────────────────────────
    @app.route("/predict", methods=["POST"])
    def predict():
        if not MODELS_READY:
            return jsonify({
                "error":   "Models not loaded. Run main.py first.",
                "status":  "error"
            }), 503

        try:
            data = request.get_json(force=True)
            if not data:
                return jsonify({"error": "No JSON body provided"}), 400

            # Extract optional method filter
            methods_filter = data.pop("methods_to_rank", None)
            if isinstance(methods_filter, list) and len(methods_filter) > 0:
                methods_filter = [m for m in methods_filter if m in METHODS]
            else:
                methods_filter = METHODS

            # Run inference
            t0     = time.time()
            result = ENGINE.predict(data, methods_to_rank=methods_filter)
            elapsed = round(time.time() - t0, 3)

            result["inference_time_s"] = elapsed
            result["status"] = "ok"
            return jsonify(result)

        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e), "status": "error"}), 500

    # ── Batch prediction ───────────────────────────────────────────────────────
    @app.route("/predict/batch", methods=["POST"])
    def predict_batch():
        if not MODELS_READY:
            return jsonify({"error": "Models not loaded"}), 503

        try:
            data = request.get_json(force=True)
            if not isinstance(data, list):
                return jsonify({"error": "Expected a JSON array of sites"}), 400

            if len(data) > 100:
                return jsonify({"error": "Batch size limit is 100 sites"}), 400

            t0      = time.time()
            results = ENGINE.predict_batch(data)
            elapsed = round(time.time() - t0, 3)

            return jsonify({
                "results":          results,
                "count":            len(results),
                "inference_time_s": elapsed,
                "status":           "ok"
            })

        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e), "status": "error"}), 500

    # ── Grid prediction (heatmap) ──────────────────────────────────────────────
    @app.route("/predict/grid", methods=["GET"])
    def predict_grid():
        if not MODELS_READY:
            return jsonify({"error": "Models not loaded"}), 503

        try:
            lat_min   = float(request.args.get("lat_min",  -60))
            lat_max   = float(request.args.get("lat_max",   60))
            lon_min   = float(request.args.get("lon_min", -180))
            lon_max   = float(request.args.get("lon_max",  180))
            steps     = min(int(request.args.get("steps",   15)), 30)
            climate   = request.args.get("climate_zone", "temperate")
            landcover = request.args.get("land_cover",   "grassland")

            base_params = {
                "climate_zone":          climate,
                "land_cover":            landcover,
                "geology":               "medium",
                "rainfall_mm":           750,
                "soc_pct":               3.0,
                "temp_c":                12,
                "ndvi":                  0.5,
                "albedo":                0.20,
                "biomass_tha":           20,
                "restoration_potential": 0.6,
                "geology_score":         0.65,
                "seasonality":           0.5,
                "frost_days":            40,
                "dist_coast_km":         300,
                "slope_deg":             5,
                "pop_density":           50,
            }

            t0  = time.time()
            gdf = ENGINE.predict_grid(
                lat_range=(lat_min, lat_max),
                lon_range=(lon_min, lon_max),
                steps=steps,
                base_params=base_params
            )
            elapsed = round(time.time() - t0, 3)

            return jsonify({
                "grid":             gdf.to_dict(orient="records"),
                "shape":            [steps, steps],
                "inference_time_s": elapsed,
                "status":           "ok"
            })

        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e), "status": "error"}), 500

    # ── Error handlers ─────────────────────────────────────────────────────────
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found", "available": [
            "/health", "/predict", "/predict/batch",
            "/predict/grid", "/methods", "/feature-names"
        ]}), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error"}), 500


# ══════════════════════════════════════════════════════════════════════════════
# FALLBACK: Pure Python HTTP server (no Flask)
# ══════════════════════════════════════════════════════════════════════════════

else:
    from http.server import HTTPServer, BaseHTTPRequestHandler
    import urllib.parse

    class CarbonHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # suppress default logging

        def send_json(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type",  "application/json")
            self.send_header("Content-Length", len(body))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(200)
            self.send_header("Access-Control-Allow-Origin",  "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                self.send_json({"status": "ok", "models_ready": MODELS_READY})
            elif path == "/methods":
                self.send_json({"methods": [{"id": m, "display": METHOD_DISPLAY.get(m, m)} for m in METHODS]})
            else:
                self.send_json({"error": "Use POST /predict"}, 404)

        def do_POST(self):
            if self.path == "/predict":
                length = int(self.headers.get("Content-Length", 0))
                body   = self.rfile.read(length)
                try:
                    data   = json.loads(body)
                    result = ENGINE.predict(data) if MODELS_READY else {"error": "Models not ready"}
                    self.send_json(result)
                except Exception as e:
                    self.send_json({"error": str(e)}, 500)
            else:
                self.send_json({"error": "Unknown endpoint"}, 404)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"""
╔══════════════════════════════════════════════════╗
║  CarbonIQ API Server                            ║
║  http://localhost:{PORT}                          ║
║                                                 ║
║  Endpoints:                                     ║
║    POST /predict          Single site           ║
║    POST /predict/batch    Batch (≤100 sites)    ║
║    GET  /predict/grid     Heatmap grid          ║
║    GET  /health           Status                ║
║    GET  /methods          Method list           ║
╚══════════════════════════════════════════════════╝
""")

    if HAS_FLASK:
        app.run(host="0.0.0.0", port=PORT, debug=DEBUG)
    else:
        server = HTTPServer(("0.0.0.0", PORT), CarbonHandler)
        print(f"[API] Listening on http://0.0.0.0:{PORT} (built-in server)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[API] Shutting down")
            server.server_close()