# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Run a Flask REST API exposing one or more YOLOv5s models."""

import argparse
import io
import os
import secrets
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge

DETECTION_URL = "/v1/object-detection/<model>"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"}
MAX_IMAGE_SIZE = 16 * 1024 * 1024  # 16 MB
ROOT = Path(__file__).resolve().parents[2]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_SIZE
models = {}


@app.get("/")
def index():
    """Render the browser-based garbage detection demo."""
    return render_template("index.html", models=sorted(models))


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_):
    """Return a JSON error for uploads rejected by Flask before request parsing."""
    return {"error": "File too large. Maximum size is 16 MB."}, 413


@app.route(DETECTION_URL, methods=["POST"])
def predict(model):
    """Predict and return object detections in JSON format given an image and model name via a Flask REST API POST
    request.
    """
    if (api_key := os.getenv("API_KEY")) and not secrets.compare_digest(
        request.headers.get("X-API-Key", "").encode(), api_key.encode()
    ):
        return {"error": "Unauthorized"}, 401
    if not request.files.get("image"):
        return {"error": "No image file provided"}, 400
    im_file = request.files["image"]

    # Validate file extension against allowlist
    filename = im_file.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return {"error": "Invalid file type. Allowed types: " + ", ".join(sorted(ALLOWED_EXTENSIONS))}, 400

    # Enforce upload size limit
    im_bytes = im_file.read(MAX_IMAGE_SIZE + 1)
    if len(im_bytes) > MAX_IMAGE_SIZE:
        return {"error": "File too large. Maximum size is 16 MB."}, 413

    try:
        with Image.open(io.BytesIO(im_bytes)) as im:
            im.verify()
    except Exception:
        return {"error": "Invalid image file"}, 400
    im = Image.open(io.BytesIO(im_bytes)).convert("RGB")

    if model not in models:
        return {"error": "Model not found. Available models: " + ", ".join(sorted(models))}, 404

    try:
        confidence = float(request.form.get("confidence", 0.24))
    except ValueError:
        return {"error": "Confidence must be a number between 0.01 and 1.00"}, 400
    if not 0.01 <= confidence <= 1.0:
        return {"error": "Confidence must be between 0.01 and 1.00"}, 400

    results = models[model](im, size=640)  # reduce size=320 for faster inference
    detections = results.pandas().xyxy[0]
    detections = detections[detections["confidence"] >= confidence]
    return jsonify(detections.to_dict(orient="records"))


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description="Flask API exposing YOLOv5 model")
    parser.add_argument("--port", default=5000, type=int, help="port number")
    parser.add_argument("--host", default="127.0.0.1", help="server host; use 0.0.0.0 for remote access")
    parser.add_argument("--device", default="", help="CUDA device such as 0, or cpu")
    parser.add_argument("--weights", type=Path, help="local custom .pt weights")
    parser.add_argument("--model-name", default="garbage_yolov5s", help="API name for --weights")
    parser.add_argument("--model", nargs="*", default=[], help="optional PyTorch Hub models, e.g. yolov5n yolov5s")
    opt = parser.parse_args()

    if opt.weights:
        weights = opt.weights.expanduser().resolve()
        if not weights.is_file():
            parser.error(f"weights not found: {weights}")
        custom_model = torch.hub.load(
            str(ROOT), "custom", path=str(weights), source="local", device=opt.device, force_reload=False
        )
        custom_model.conf = 0.01  # retain candidates; the request applies the user-facing threshold
        models[opt.model_name] = custom_model

    for m in opt.model:
        models[m] = torch.hub.load("ultralytics/yolov5", m, force_reload=True, skip_validation=True)

    if not models:
        parser.error("provide --weights for the garbage model or at least one --model")
    app.run(host=opt.host, port=opt.port)  # debug=True causes Restarting with stat
