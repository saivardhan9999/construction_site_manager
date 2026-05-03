import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

from translation_utils import translate_supported_languages

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
}


def _transcribe_english_audio(audio_path: Path) -> str:
    """
    Transcribe English audio to text.

    Offline speech-to-text via Vosk (no API key).

    Notes / constraints:
    - For a dependency-free workflow on Windows, this expects a PCM WAV input.
      (Example: 16kHz mono, 16-bit). If you have MP3/M4A, convert it to WAV first.
    """
    if audio_path.suffix.lower() != ".wav":
        raise RuntimeError(
            "Offline transcription requires a WAV file (PCM). "
            f"Got: {audio_path.suffix}. Convert your audio to WAV and try again."
        )

    try:
        import wave
    except Exception as e:
        raise RuntimeError("Failed to import wave module.") from e

    try:
        from vosk import KaldiRecognizer, Model  # type: ignore
    except Exception as e:
        raise RuntimeError("Missing dependency 'vosk'. Run: pip install -r requirements.txt") from e

    model_dir = _ensure_vosk_model()

    with wave.open(str(audio_path), "rb") as wf:
        if wf.getnchannels() not in (1, 2):
            raise RuntimeError(f"Unsupported WAV channels: {wf.getnchannels()} (expected 1 or 2)")
        if wf.getsampwidth() != 2:
            raise RuntimeError(f"Unsupported WAV sample width: {wf.getsampwidth()} bytes (expected 2)")
        if wf.getcomptype() != "NONE":
            raise RuntimeError(f"Unsupported WAV compression type: {wf.getcomptype()} (expected NONE/PCM)")

        sample_rate = wf.getframerate()
        model = Model(str(model_dir))
        rec = KaldiRecognizer(model, float(sample_rate))
        rec.SetWords(False)

        parts: list[str] = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                try:
                    j = json.loads(rec.Result())
                    t = str(j.get("text", "")).strip()
                    if t:
                        parts.append(t)
                except Exception:
                    pass

        try:
            j = json.loads(rec.FinalResult())
            t = str(j.get("text", "")).strip()
            if t:
                parts.append(t)
        except Exception:
            pass

    text = " ".join(parts).strip()
    if not text:
        raise RuntimeError(
            "Offline transcription returned empty text. "
            "Try a clearer WAV (16kHz mono) with louder speech."
        )
    return text


def _ensure_vosk_model() -> Path:
    """
    Download & extract a small English Vosk model if missing.
    """
    # Keep model inside the project so it works without global installs.
    base = Path(__file__).resolve().parent
    models_dir = base / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Small, widely used English model.
    model_name = os.getenv("VOSK_MODEL_NAME", "vosk-model-small-en-us-0.15")
    model_dir = models_dir / model_name
    if model_dir.exists():
        return model_dir

    url = os.getenv(
        "VOSK_MODEL_URL",
        "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
    )
    zip_path = models_dir / f"{model_name}.zip"

    try:
        import requests  # type: ignore
    except Exception as e:
        raise RuntimeError("Missing dependency 'requests'. Install it with: pip install requests") from e

    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    with zip_path.open("wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

    with ZipFile(str(zip_path), "r") as z:
        z.extractall(str(models_dir))

    try:
        zip_path.unlink(missing_ok=True)  # py3.8+
    except Exception:
        pass

    if not model_dir.exists():
        # Sometimes archives contain a top-level folder with the same name; if not, try best effort.
        # If extraction resulted in a single folder, return it.
        extracted_dirs = [p for p in models_dir.iterdir() if p.is_dir()]
        for d in extracted_dirs:
            if d.name == model_name:
                return d
        raise RuntimeError(f"Vosk model download succeeded but model folder not found at: {model_dir}")

    return model_dir


def _save_audios(texts: dict[str, str], out_dir: Path, base_name: str) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from gtts import gTTS  # type: ignore
    except Exception as e:
        raise RuntimeError("gTTS is not installed. Run: pip install -r requirements.txt") from e

    audio_files: dict[str, str] = {}
    for code in SUPPORTED_LANGUAGES:
        mp3_path = out_dir / f"{base_name}_{code}.mp3"
        gTTS(text=texts.get(code, texts["en"]), lang=code).save(str(mp3_path))
        audio_files[code] = str(mp3_path)
    return audio_files


def main() -> None:
    p = argparse.ArgumentParser(
        description="Transcribe English audio, translate to ta/te/ml/kn, then generate MP3 using gTTS."
    )
    p.add_argument("--in", dest="input_audio", type=str, required=True, help="Input English audio file path")
    p.add_argument("--out", type=str, default="tts_outputs", help="Output directory")
    p.add_argument("--name", type=str, default="", help="Base filename (default: input filename stem)")
    args = p.parse_args()

    audio_path = Path(args.input_audio).expanduser().resolve()
    if not audio_path.exists() or not audio_path.is_file():
        raise SystemExit(f"Input audio not found: {audio_path}")

    base_name = args.name.strip() or audio_path.stem
    out_dir = Path(args.out).expanduser().resolve()

    english_text = _transcribe_english_audio(audio_path)
    texts = translate_supported_languages(english_text, SUPPORTED_LANGUAGES)
    audio_files = _save_audios(texts, out_dir, base_name)

    (out_dir / f"{base_name}_audio_translations.json").write_text(
        json.dumps(
            {
                "input_audio": str(audio_path),
                "languages": SUPPORTED_LANGUAGES,
                "transcript_en": english_text,
                "texts": texts,
                "audio_files": audio_files,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Done.")
    print(f"Transcript (en): {english_text}")
    for code, label in SUPPORTED_LANGUAGES.items():
        print(f"{code} ({label}): {audio_files[code]}")


if __name__ == "__main__":
    main()

