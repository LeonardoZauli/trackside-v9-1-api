"""
config.py — Configurazione centralizzata del Lidl/Parkside Predictor.

Single source of truth per: percorsi, schema dati (reale vs canonico),
mappe keyword (categoria/stagione, ereditate dai _OFFER_TAGS del v8),
e parametri di modellazione/validazione.

Nessuna dipendenza pesante: solo stdlib. Importabile ovunque senza side-effect.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# Percorsi
# ──────────────────────────────────────────────────────────────

# Root del progetto = cartella che contiene questo file/../
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_RAW       = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM   = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_EXTERNAL  = PROJECT_ROOT / "data" / "external"
MODELS_DIR     = PROJECT_ROOT / "models"
REPORTS_DIR    = PROJECT_ROOT / "reports"
OUTPUTS_DIR    = PROJECT_ROOT / "outputs"

for _p in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, DATA_EXTERNAL,
           MODELS_DIR, REPORTS_DIR, OUTPUTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────
# Schema dati
# ──────────────────────────────────────────────────────────────

# Contratto REALE del CSV (dedotto da lidl_predictor.py v8).
# Solo `data` e `nome` sono garantiti; gli altri sono opzionali.
RAW_REQUIRED_COLS: tuple[str, ...]  = ("data", "nome")
RAW_OPTIONAL_COLS: tuple[str, ...]  = ("prezzo", "titolo_offerta")

# Alias accettati in input (robustezza verso CSV con nomi colonna diversi).
RAW_COL_ALIASES: dict[str, str] = {
    "date": "data", "launch_date": "data", "data_uscita": "data",
    "name": "nome", "titolo": "nome", "title": "nome", "title_raw": "nome",
    "price": "prezzo", "prezzo_eur": "prezzo",
    "offerta": "titolo_offerta", "campagna": "titolo_offerta", "flyer": "titolo_offerta",
}

DATE_FORMAT = "%Y-%m-%d"

# Schema CANONICO target (quello richiesto dallo spec). I campi non presenti
# nel CSV reale vengono inferiti (vedi data_loader) o lasciati nulli e marcati.
CANONICAL_COLS: tuple[str, ...] = (
    "product_id", "family_id", "title_raw", "title_clean", "brand",
    "category", "subcategory", "product_type", "launch_date",
    "week", "month", "quarter", "year",
    "price", "promo_price", "currency", "availability_flag",
    "flyer_id", "source", "is_new_product", "attributes_json",
    "season_tag", "confidence_score",
)

# Campi che, sui dati reali, NON sono ricavabili in modo affidabile.
# Servono per i warning di Fase 1 e per non promettere modelli senza label.
CANONICAL_NOT_DERIVABLE: tuple[str, ...] = (
    "subcategory",   # nessuna fonte
    "promo_price",   # nessuna distinzione promo nei dati grezzi
)


# ──────────────────────────────────────────────────────────────
# Knowledge: marca, stagione, categoria coarse
# (ereditata e ampliata dai _OFFER_TAGS del v8)
# ──────────────────────────────────────────────────────────────

CURRENCY_DEFAULT = "EUR"

# Brand riconosciuti dal nome/titolo (lowercase, substring match).
BRAND_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Parkside":  ("parkside", "pdss", "pabs", "pkz", "ptk"),
    "Silvercrest": ("silvercrest",),
    "Powerfix":  ("powerfix",),
    "Crivit":    ("crivit",),
    "Florabest": ("florabest",),
}
BRAND_DEFAULT = "Lidl"

# Categoria coarse → keyword (sul nome + titolo_offerta). Best-effort.
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Giardino":   ("giardino", "giardinaggio", "tosaerba", "soffiatore",
                   "idropulitrice", "decespugliatore", "siepe", "irrigazione"),
    "Fai da te":  ("fai da te", "trapano", "avvitatore", "smerigliatrice",
                   "sega", "levigatrice", "saldatrice", "compressore", "fresatrice"),
    "Auto/Moto":  ("auto", "moto", "bici", "officina", "cric", "compressore aria"),
    "Casa":       ("casa", "cucina", "bagno", "pulizia", "aspirapolvere"),
    "Hobby":      ("hobby", "ufficio", "sport", "fitness", "outdoor"),
}

# Stagione → keyword (principalmente da titolo_offerta).
SEASON_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Natale":          ("natale", "christmas"),
    "Pasqua":          ("pasqua", "easter"),
    "Estate":          ("estate", "summer", "grigliata", "bbq", "mare"),
    "Inverno":         ("inverno", "winter", "neve"),
    "Back to school":  ("ritorno a scuola", "back to school", "scuola"),
    "Primavera":       ("primavera", "spring"),
    "Autunno":         ("autunno", "autumn"),
}

# Attributi tecnici recuperabili dal nome (il normalizer v8 li scarta).
# Pattern → chiave attributo.
ATTRIBUTE_PATTERNS: dict[str, str] = {
    r"(\d+(?:[.,]\d+)?)\s*v\b":          "voltage_v",
    r"(\d+(?:[.,]\d+)?)\s*(?:w|watt)\b": "power_w",
    r"(\d+(?:[.,]\d+)?)\s*ah\b":         "capacity_ah",
    r"(\d+)\s*(?:pezzi|pz|pcs)\b":       "pieces",
    r"(\d+(?:[.,]\d+)?)\s*(?:mm|cm)\b":  "size_mm_cm",
}


# ──────────────────────────────────────────────────────────────
# Calendario uscite
# ──────────────────────────────────────────────────────────────

# Lidl pubblica tipicamente lunedì (0) e giovedì (3) — coerente col v8.
RELEASE_WEEKDAYS: tuple[int, ...] = (0, 3)


# ──────────────────────────────────────────────────────────────
# Parametri modellazione / validazione (Fasi 5-6)
# ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelConfig:
    random_seed: int = 42
    # Walk-forward: orizzonte test in settimane, n. di fold rolling.
    wf_test_weeks: int = 8
    wf_n_folds: int = 5
    # Soglia "prodotto raro" (ereditata dal rarity filter v8.1).
    min_appearances: int = 2
    # Orizzonte previsione apparizione (settimane in avanti per il target binario).
    appearance_horizon_weeks: int = 1
    # Fasce prezzo (quantili) per il modello prezzo categorico.
    price_band_labels: tuple[str, ...] = ("basso", "medio", "alto", "premium")


MODEL = ModelConfig()

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
