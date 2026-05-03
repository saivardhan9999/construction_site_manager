import argparse
import json
from pathlib import Path

from translation_utils import translate_supported_languages


SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
}


def translate_texts(english_text: str) -> dict[str, str]:
    english_text = (english_text or "").strip()
    if not english_text:
        raise ValueError("Text is empty.")
    return translate_supported_languages(english_text, SUPPORTED_LANGUAGES)


def save_audios(texts: dict[str, str], out_dir: Path, base_name: str) -> dict[str, str]:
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
    p = argparse.ArgumentParser(description="Translate English text and generate MP3 using gTTS.")
    p.add_argument("--text", type=str, default="", help="English text to translate")
    p.add_argument("--out", type=str, default="tts_outputs", help="Output directory")
    p.add_argument("--name", type=str, default="speech", help="Base filename (without language suffix)")
    args = p.parse_args()

    text = args.text.strip()
    if not text:
        text = input("Enter English text: ").strip()

    texts = translate_texts(text)
    out_dir = Path(args.out).resolve()
    audio_files = save_audios(texts, out_dir, args.name)

    (out_dir / f"{args.name}_translations.json").write_text(
        json.dumps(
            {
                "languages": SUPPORTED_LANGUAGES,
                "texts": texts,
                "audio_files": audio_files,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Done.")
    for code, label in SUPPORTED_LANGUAGES.items():
        print(f"{code} ({label}): {audio_files[code]}")


if __name__ == "__main__":
    main()

