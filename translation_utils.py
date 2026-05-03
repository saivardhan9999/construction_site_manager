"""Translation helpers: Google (deep-translator) first for Indian languages, Argos optional offline fill."""

from __future__ import annotations

import os
from typing import Mapping


def translate_supported_languages(english_text: str, supported: Mapping[str, str]) -> dict[str, str]:
    """
    english_text: source message in English.
    supported: ordered map like {"en": "English", "ta": "Tamil", ...}.
    Returns dict with every key in supported; non-English may remain English if all backends fail.
    """
    text = (english_text or "").strip()
    out: dict[str, str] = {"en": text}
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    indic_codes = [c for c in supported if c != "en"]

    def _google_en_to(code: str) -> str | None:
        try:
            from deep_translator import GoogleTranslator

            t = GoogleTranslator(source="en", target=code).translate(text)
            if t and str(t).strip():
                return str(t).strip()
        except Exception:
            return None
        return None

    def _google_auto_to(code: str) -> str | None:
        try:
            from deep_translator import GoogleTranslator

            t = GoogleTranslator(source="auto", target=code).translate(text)
            if t and str(t).strip():
                return str(t).strip()
        except Exception:
            return None
        return None

    for code in indic_codes:
        translated = _google_en_to(code)
        if translated:
            out[code] = translated

    for code in indic_codes:
        if out.get(code, "").strip() == text.strip():
            translated = _google_auto_to(code)
            if translated and translated.strip() != text.strip():
                out[code] = translated

    try:
        from argostranslate import translate as argos_translate

        installed = argos_translate.get_installed_languages()

        def _pick_lang(code: str):
            for lang in installed:
                lc = getattr(lang, "code", "")
                if lc == code or str(lc).startswith(f"{code}_"):
                    return lang
            return None

        from_lang = _pick_lang("en")
        if from_lang is not None:
            for code in indic_codes:
                if out.get(code, "").strip() != text.strip():
                    continue
                to_lang = _pick_lang(code)
                if to_lang is None:
                    continue
                try:
                    t2 = from_lang.get_translation(to_lang).translate(text)
                    if t2 and str(t2).strip():
                        out[code] = str(t2).strip()
                except Exception:
                    pass
    except Exception:
        pass

    for code in supported:
        out.setdefault(code, text)
    return out
