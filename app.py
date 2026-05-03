import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image
from ultralytics import YOLO
from werkzeug.utils import secure_filename

from translation_utils import translate_supported_languages


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
OUTPUT_DIR = STATIC_DIR / "outputs"

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
REQUIRED_PPE = ["helmet", "gloves", "vest", "boots", "goggles"]
SUPPORTED_LANGUAGES = {
    "en": "English",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
}


def _ensure_dirs() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _pick_model_path() -> Path:
    env = os.getenv("MODEL_PATH")
    if env:
        return Path(env)

    # Per user requirement, default to this file name in project root.
    p1 = APP_DIR / "best (2).pt"
    if p1.exists():
        return p1

    # Some users may rename the model for UI; support it as fallback.
    p2 = APP_DIR / "ModelForUI.pt"
    return p2


def _is_allowed_filename(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTS


def _human_join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _warning_text(missing: list[str]) -> str:
    if not missing:
        return "All required PPE items are present."
    nice = [m.title() for m in missing]
    return f"Warning: {_human_join(nice)} are missing"


def _translate_warning_texts(text: str) -> dict[str, str]:
    """Use Google (deep-translator) first for ta/te/ml/kn; Argos fills gaps when offline models exist."""
    return translate_supported_languages(text, SUPPORTED_LANGUAGES)


def _save_warning_audio(text: str, lang_code: str) -> str:
    try:
        from gtts import gTTS
    except Exception as e:
        raise RuntimeError(
            "gTTS is not available. Install dependencies with: pip install -r requirements.txt"
        ) from e

    tts = gTTS(text=text, lang=lang_code)
    out_path = STATIC_DIR / f"warning_{lang_code}.mp3"
    tts.save(str(out_path))
    return f"/static/warning_{lang_code}.mp3"


def _detect_ppe(model: YOLO, image_path: Path) -> dict:
    results = model(str(image_path))
    r0 = results[0]

    detected: set[str] = set()
    if r0.boxes is not None and r0.boxes.cls is not None:
        for cls_id in r0.boxes.cls.tolist():
            name = r0.names.get(int(cls_id), "")
            norm = str(name).strip().lower()
            if norm in REQUIRED_PPE:
                detected.add(norm)

    missing = sorted(set(REQUIRED_PPE) - detected)
    detected_sorted = sorted(detected)

    plotted = r0.plot()  # numpy array (BGR)
    img_rgb = plotted[:, :, ::-1]
    out_img = Image.fromarray(img_rgb)

    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = OUTPUT_DIR / out_name
    out_img.save(out_path, quality=90, optimize=True)

    warning = _warning_text(missing)
    warning_texts = _translate_warning_texts(warning)
    audio_urls = {
        code: _save_warning_audio(warning_texts[code], code) for code in SUPPORTED_LANGUAGES
    }

    return {
        "processed_image_url": f"/static/outputs/{out_name}",
        "detected": detected_sorted,
        "missing": missing,
        "warning_text": warning_texts["en"],
        "audio_url": audio_urls["en"],
        "warning_texts": warning_texts,
        "audio_urls": audio_urls,
        "languages": SUPPORTED_LANGUAGES,
    }


_ensure_dirs()

app = Flask(__name__)

try:
    _MODEL_PATH = _pick_model_path()
    if not _MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: '{_MODEL_PATH}'. Put your YOLOv8 .pt file in the project folder "
            f"or set MODEL_PATH environment variable."
        )
    model = YOLO(str(_MODEL_PATH))
except Exception as e:
    model = None
    MODEL_LOAD_ERROR = str(e)
else:
    MODEL_LOAD_ERROR = None


@app.get("/")
def index():
    return render_template("index.html", model_error=MODEL_LOAD_ERROR)


@app.post("/detect")
def detect():
    if MODEL_LOAD_ERROR is not None or model is None:
        return jsonify({"ok": False, "error": f"Model loading error: {MODEL_LOAD_ERROR}"}), 500

    if "image" not in request.files:
        return jsonify({"ok": False, "error": "No file uploaded. Please choose an image."}), 400

    f = request.files["image"]
    if not f or not f.filename:
        return jsonify({"ok": False, "error": "No file uploaded. Please choose an image."}), 400

    if not _is_allowed_filename(f.filename):
        return jsonify(
            {
                "ok": False,
                "error": "Invalid file type. Allowed: JPG, PNG, WEBP.",
            }
        ), 400

    safe = secure_filename(f.filename)
    ext = Path(safe).suffix.lower()
    up_name = f"{uuid.uuid4().hex}{ext}"
    up_path = UPLOAD_DIR / up_name
    f.save(up_path)

    try:
        payload = _detect_ppe(model, up_path)
    except Exception as e:
        return jsonify({"ok": False, "error": f"Inference error: {e}"}), 500

    return jsonify({"ok": True, **payload})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

