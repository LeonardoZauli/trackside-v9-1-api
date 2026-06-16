"""
normalization.py — Canonicalizzazione nomi + estrazione attributi tecnici.

Parte 1: normalize/normalize_sorted/family — porting fedele del name_normalizer
         v8 (order-preserving). Se il modulo originale è importabile lo riusa,
         altrimenti usa questa implementazione equivalente.

Parte 2: extract_attributes — NOVITÀ. Recupera V/W/Ah/pezzi/mm dal nome grezzo
         *prima* che la normalizzazione li scarti. Serve per attributes_json e
         come feature di similarità nel cold start.
"""
from __future__ import annotations

import re
import unicodedata

from src.config import ATTRIBUTE_PATTERNS

# ──────────────────────────────────────────────────────────────
# Parte 1 — normalizzazione (riuso o fallback)
# ──────────────────────────────────────────────────────────────

try:  # riusa il normalizer di progetto se presente sul path
    from name_normalizer import (  # type: ignore
        normalize as normalize,
        normalize_sorted as normalize_sorted,
        family as family,
    )
    _USING_VENDOR = True
except Exception:  # implementazione equivalente, self-contained
    _USING_VENDOR = False

    _UNIT_PATTERNS = [
        r"\b\d+\s*(?:pezzi|pz|pcs|unita|unità|paia|pair)\b",
        r"\b\d+(?:[.,]\d+)?\s*(?:cm|mm|m|km|kg|g|ml|l|w|v|a|ah|bar|°c|°f|°)\b",
        r"\bø\s*\d+(?:[.,]\d+)?\s*(?:cm|mm)?\b",
        r"\b\d+\s*[xX×]\s*\d+(?:\s*[xX×]\s*\d+)?\b",
        r"\b\d+\s*in\s*\d+\b",
        r"\b\d{2,4}\s*(?:w|watt|volt|v|rpm|db|hz|mah)\b",
        r"\b(?:xs|s|m|l|xl|xxl|xxxl)\b",
    ]
    _NOISE = frozenset({
        "a", "ad", "al", "allo", "alla", "con", "da", "dal", "dalla", "di",
        "del", "della", "dei", "delle", "e", "ed", "il", "la", "lo", "gli",
        "le", "per", "su", "sul", "sulla", "un", "una", "uno",
        "set", "kit", "confezione", "confezioni", "scatola", "pack", "bundle",
        "nuovo", "nuova", "classic", "classico", "basic", "pro", "premium",
        "extra", "plus", "eco", "mini", "maxi", "smart", "super", "high",
        "nero", "nera", "bianco", "bianca", "grigio", "grigia",
        "rosso", "rossa", "blu", "verde", "giallo", "gialla", "arancione",
        "grande", "piccolo", "lungo", "corto", "leggero",
    })
    _ALIAS = {
        "ricaricabile": "batteria", "a batteria": "batteria", "a secco": "",
        "elettrica": "elettrico", "cordless": "batteria",
        "saldatrice inverter": "saldatrice", "compressore d aria": "compressore",
        "soffiatore aspiratore": "soffiatore", "sega a banco": "sega banco",
    }

    def _strip_accents(s: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFD", s)
                       if unicodedata.category(c) != "Mn")

    def _clean_raw(name: str) -> str:
        if not name:
            return ""
        s = _strip_accents(str(name).lower())
        for pat in _UNIT_PATTERNS:
            s = re.sub(pat, " ", s, flags=re.IGNORECASE)
        s = re.sub(r"\b\d+(?:[.,]\d+)?\b", " ", s)
        s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
        return re.sub(r"_+", " ", s)

    def normalize(name: str) -> str:  # type: ignore[no-redef]
        s = _clean_raw(name)
        for src, dst in sorted(_ALIAS.items(), key=lambda x: -len(x[0])):
            if src in s:
                s = s.replace(src, dst)
        seen: set[str] = set()
        out: list[str] = []
        for t in s.split():
            if t and len(t) > 1 and t not in _NOISE and t not in seen:
                seen.add(t)
                out.append(t)
        return " ".join(out)

    def normalize_sorted(name: str) -> str:  # type: ignore[no-redef]
        return " ".join(sorted(normalize(name).split()))

    def family(name: str, max_tokens: int = 2) -> str:  # type: ignore[no-redef]
        return " ".join(normalize(name).split()[:max_tokens])


# ──────────────────────────────────────────────────────────────
# Parte 2 — estrazione attributi tecnici
# ──────────────────────────────────────────────────────────────

_ATTR_COMPILED = [(re.compile(pat, re.IGNORECASE), key)
                  for pat, key in ATTRIBUTE_PATTERNS.items()]


def extract_attributes(name: str) -> dict[str, float | int]:
    """
    Recupera attributi numerici dal nome grezzo.

    Es.: "Trapano avvitatore 20V 2.0Ah set 5 pezzi"
         -> {"voltage_v": 20.0, "capacity_ah": 2.0, "pieces": 5}
    """
    if not name:
        return {}
    s = str(name).lower()
    out: dict[str, float | int] = {}
    for rx, key in _ATTR_COMPILED:
        m = rx.search(s)
        if not m:
            continue
        val = m.group(1).replace(",", ".")
        try:
            num = float(val)
        except ValueError:
            continue
        out[key] = int(num) if key == "pieces" else num
    return out


if __name__ == "__main__":
    print("vendor normalizer:", _USING_VENDOR)
    for n in ["Trapano avvitatore 20V 2.0Ah set 5 pezzi", "Sega circolare 1200W"]:
        print(f"{n!r:55} norm={normalize(n)!r:35} attrs={extract_attributes(n)}")
