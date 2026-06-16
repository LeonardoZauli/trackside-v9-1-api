"""
data_loader.py — Caricamento, validazione e mapping allo schema canonico.

Strategia (robusta): il CSV reale ha solo `data,nome[,prezzo][,titolo_offerta]`.
Questo modulo:
  1. carica e normalizza i nomi colonna (alias);
  2. valida le colonne obbligatorie e le date;
  3. costruisce lo schema CANONICO inferendo i campi derivabili
     (family_id, week/month/quarter/year, brand, category/season coarse,
      attributes_json, is_new_product, product_id sintetico…);
  4. USA le colonne ricche se già presenti nel CSV (forward-compatible);
  5. marca esplicitamente i campi non ricavabili (subcategory, promo_price).

Lanciabile stand-alone:
    python -m src.data_loader --csv data/raw/lidl_prodotti.csv
    python -m src.data_loader --synthetic     # genera dati finti e gira
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from src import config as C
from src.normalization import normalize, family, extract_attributes

log = logging.getLogger("data_loader")


# ──────────────────────────────────────────────────────────────
# Caricamento + validazione
# ──────────────────────────────────────────────────────────────

def _rename_aliases(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=lower)
    return df.rename(columns={k: v for k, v in C.RAW_COL_ALIASES.items() if k in df.columns})


def load_raw(csv_path: str | Path) -> pd.DataFrame:
    """Carica il CSV grezzo, applica alias colonne, valida l'obbligatorio."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df = _rename_aliases(df)

    missing = [c for c in C.RAW_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne obbligatorie mancanti: {missing}. "
                         f"Trovate: {list(df.columns)}")

    present_opt = [c for c in C.RAW_OPTIONAL_COLS if c in df.columns]
    rich = [c for c in C.CANONICAL_COLS
            if c in df.columns and c not in ("title_raw",)]
    log.info("Caricate %d righe. Opzionali presenti: %s. Colonne ricche: %s",
             len(df), present_opt or "nessuna", rich or "nessuna")
    return df


def _parse_dates(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Parsing date con report delle righe invalide."""
    dt = pd.to_datetime(df["data"].str.strip(), format=C.DATE_FORMAT, errors="coerce")
    bad = df.loc[dt.isna(), "data"].tolist()
    out = df.loc[dt.notna()].copy()
    out["_dt"] = dt[dt.notna()].values
    return out, bad


# ──────────────────────────────────────────────────────────────
# Helpers di inferenza
# ──────────────────────────────────────────────────────────────

def _synth_product_id(norm_key: str, raw: str) -> str:
    base = norm_key or raw or "unknown"
    return "P" + hashlib.sha1(base.encode("utf-8")).hexdigest()[:12]


def _keyword_match(text: str, mapping: dict[str, tuple[str, ...]]) -> str | None:
    t = (text or "").lower()
    for label, kws in mapping.items():
        if any(k in t for k in kws):
            return label
    return None


def _infer_brand(name: str, titolo: str) -> str:
    blob = f"{name} {titolo}".lower()
    for brand, kws in C.BRAND_KEYWORDS.items():
        if any(k in blob for k in kws):
            return brand
    return C.BRAND_DEFAULT


def _parse_price(raw: str) -> float | None:
    if not raw:
        return None
    import re
    m = re.search(r"\d+(?:[.,]\d+)?", str(raw).replace(" ", ""))
    if not m:
        return None
    try:
        return float(m.group().replace(",", "."))
    except ValueError:
        return None


# ──────────────────────────────────────────────────────────────
# Mapping allo schema canonico
# ──────────────────────────────────────────────────────────────

def to_canonical(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Trasforma il grezzo (post-validazione) nello schema canonico."""
    df, bad_dates = _parse_dates(df_raw)
    if bad_dates:
        log.warning("%d date invalide scartate (es. %s)", len(bad_dates), bad_dates[:3])
    df = df.sort_values("_dt").reset_index(drop=True)

    has_titolo = "titolo_offerta" in df.columns
    has_prezzo = "prezzo" in df.columns

    norm_keys = df["nome"].map(lambda n: normalize(n) or "")
    fam = df["nome"].map(lambda n: family(n) or "")
    titolo = df["titolo_offerta"] if has_titolo else pd.Series([""] * len(df))

    # is_new_product: prima apparizione della norm_key nel tempo (no leakage: usa
    # solo l'ordine cronologico già presente nello storico fornito).
    seen: set[str] = set()
    is_new: list[bool] = []
    for nk in norm_keys:
        is_new.append(nk not in seen)
        seen.add(nk)

    out = pd.DataFrame(index=df.index)
    out["product_id"]   = [
        df.at[i, "product_id"] if "product_id" in df.columns and df.at[i, "product_id"]
        else _synth_product_id(norm_keys[i], df.at[i, "nome"])
        for i in df.index
    ]
    out["family_id"]    = df["family_id"] if "family_id" in df.columns else fam
    out["title_raw"]    = df["nome"]
    out["title_clean"]  = norm_keys
    out["brand"]        = (df["brand"] if "brand" in df.columns
                           else [_infer_brand(df.at[i, "nome"], titolo.iloc[i]) for i in df.index])
    out["category"]     = (df["category"] if "category" in df.columns
                           else [_keyword_match(f"{df.at[i,'nome']} {titolo.iloc[i]}",
                                                 C.CATEGORY_KEYWORDS) for i in df.index])
    out["subcategory"]  = df["subcategory"] if "subcategory" in df.columns else None
    out["product_type"] = df["product_type"] if "product_type" in df.columns else fam

    out["launch_date"]  = df["_dt"].dt.strftime(C.DATE_FORMAT)
    out["week"]         = df["_dt"].dt.isocalendar().week.astype(int)
    out["month"]        = df["_dt"].dt.month
    out["quarter"]      = df["_dt"].dt.quarter
    out["year"]         = df["_dt"].dt.year

    out["price"]        = (df["price"].map(_parse_price) if "price" in df.columns
                           else df["prezzo"].map(_parse_price) if has_prezzo
                           else None)
    out["promo_price"]  = df["promo_price"] if "promo_price" in df.columns else None
    out["currency"]     = C.CURRENCY_DEFAULT
    out["availability_flag"] = 1  # i dati grezzi sono solo apparizioni positive

    out["flyer_id"]     = (df["flyer_id"] if "flyer_id" in df.columns
                           else titolo.map(lambda t: (t or "").strip() or None))
    out["source"]       = df["source"] if "source" in df.columns else "csv_raw"
    out["is_new_product"] = is_new
    out["attributes_json"] = df["nome"].map(lambda n: json.dumps(extract_attributes(n),
                                                                 ensure_ascii=False))
    out["season_tag"]   = (df["season_tag"] if "season_tag" in df.columns
                           else [_keyword_match(titolo.iloc[i], C.SEASON_KEYWORDS) for i in df.index])
    out["confidence_score"] = df["confidence_score"] if "confidence_score" in df.columns else 1.0

    return out[list(C.CANONICAL_COLS)]


# ──────────────────────────────────────────────────────────────
# Sintetico (per smoke test senza dataset reale)
# ──────────────────────────────────────────────────────────────

def make_synthetic(n_dates: int = 60, seed: int = 0) -> pd.DataFrame:
    """Genera un CSV-like minimale (data,nome,prezzo,titolo_offerta)."""
    import random
    from datetime import datetime, timedelta
    rnd = random.Random(seed)
    products = [
        ("Trapano avvitatore 20V", "Fai da te", "19,99 €"),
        ("Smerigliatrice angolare 900W", "Fai da te", "29,99 €"),
        ("Tosaerba elettrico 1200W", "Giardino", "59,00 €"),
        ("Idropulitrice 110 bar", "Giardino", "79,99 €"),
        ("Set 8 chiavi combinate", "Auto/Moto", "9,99 €"),
        ("Aspirapolvere ciclonico", "Casa", "39,99 €"),
    ]
    rows = []
    d = datetime(2024, 1, 1)
    for _ in range(n_dates):
        d += timedelta(days=rnd.choice([3, 4, 7]))
        while d.weekday() not in C.RELEASE_WEEKDAYS:
            d += timedelta(days=1)
        for nome, tema, prezzo in rnd.sample(products, rnd.randint(2, 4)):
            rows.append({"data": d.strftime(C.DATE_FORMAT), "nome": nome,
                         "prezzo": prezzo, "titolo_offerta": tema})
    return pd.DataFrame(rows)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format=C.LOG_FORMAT)
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--save", help="salva il canonico in data/interim/")
    args = ap.parse_args()

    if args.synthetic:
        raw = make_synthetic()
        log.info("Dati sintetici: %d righe", len(raw))
    elif args.csv:
        raw = load_raw(args.csv)
    else:
        ap.error("usa --csv PATH oppure --synthetic")
        return 2

    canon = to_canonical(raw if args.synthetic else _rename_aliases(raw))
    log.info("Canonico: %d righe x %d colonne", *canon.shape)
    log.info("Categoria coverage: %.0f%% | Stagione: %.0f%% | Prezzo: %.0f%%",
             canon["category"].notna().mean() * 100,
             canon["season_tag"].notna().mean() * 100,
             canon["price"].notna().mean() * 100)
    print(canon.head(8).to_string())
    if args.save:
        path = C.DATA_INTERIM / "canonical.parquet"
        canon.to_parquet(path)
        log.info("Salvato %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
