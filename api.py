"""
Lidl Parkside API — v9.1 (metodo nuovo)
=======================================

Stessi endpoint/sicurezza della v9, ma alimentati dal MODELLO v9.1:
  - all'avvio carica il bundle forecaster_v91.pkl (ranking + prezzo ML + artefatti)
  - QUANDO  = calendario Lun/Gio
  - QUANTI  = baseline media-mese (count_month_avg dal bundle)
  - QUALI   = classificatore LightGBM (20 feature) + BLEND con recency
              ranking finale = best_alpha * p_ML + (1 - best_alpha) * recency_norm
  - PREZZO  = regressore LightGBM (log1p) con feature storiche per famiglia
              fallback alla mediana storica famiglia/categoria

Novità del bundle v9.1 rispetto al v9:
  - feature aggiuntive: brand, avg_int_in_season, season_ratio,
    same_wk_ly, same_wk_2yr, doy_dist_peak
  - modello di prezzo ML (price_mdl + PRICE_FE) al posto della sola mediana
  - soglia calibrata (best_thr) e blend ottimizzato (best_alpha)

Il CSV (lidl_prodotti.csv) serve SOLO per gli endpoint descrittivi
(/prodotti, /prodotto, /search-prodotti, statistiche storiche). Se manca,
la previsione funziona comunque dal solo bundle; gli endpoint descrittivi
rispondono 503 con un messaggio chiaro.

Endpoint invariati:
  GET /health
  GET /prossima-uscita?use_gap=
  GET /prossima-uscita/prodotti?top_n=   (firma)  ← prossima uscita + prodotti + prezzi
  GET /prossime-uscite?n=            (firma)
  GET /prodotti?...                  (firma)
  GET /search-prodotti?q=            (firma)
  GET /previsione-giorno/{data}      (firma)
  GET /prodotto/{nome}               (firma)

SETUP (.env, opzionale):
    LIDL_CSV=lidl_prodotti.csv
    MODEL_PKL_PATH=models/forecaster_v91.pkl
    API_SECRET=una-chiave-segreta-lunga
    ALLOWED_ORIGINS=https://tuosito.com
    ENV=production
AVVIO:
    pip install fastapi uvicorn lightgbm scikit-learn pandas numpy joblib python-dotenv
    python api.py
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ──────────────────────────────────────────────────────────────
# Config (auto-discovery di CSV e modello)
# ──────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent


def _find_file(env_name: str, filename: str, subdirs=("", "models", "data/raw", "data")):
    v = os.environ.get(env_name)
    if v and Path(v).exists():
        return str(Path(v).resolve())
    for base in (_HERE, Path.cwd()):
        for sd in subdirs:
            p = (base / sd / filename) if sd else (base / filename)
            if p.exists():
                return str(p.resolve())
    hits = list(_HERE.glob(f"**/{filename}"))
    return str(hits[0].resolve()) if hits else None


CSV_PATH   = _find_file("LIDL_CSV", "lidl_prodotti.csv")
PKL_PATH   = _find_file("MODEL_PKL_PATH", "forecaster_v91.pkl") or ""
API_SECRET = os.environ.get("API_SECRET", "CAMBIAMI-con-una-chiave-segreta-lunga")
ENV        = os.environ.get("ENV", "development")
IS_PROD    = ENV == "production"
_origins_raw = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173")
ALLOWED_ORIGINS = [o.strip() for o in _origins_raw.split(",") if o.strip()]
SIGNATURE_MAX_AGE_SECONDS = 60
RATE_LIMIT_PER_MINUTE = 60
VERSION = "9.1.0-metodo-nuovo"
# Prefisso applicato agli endpoint applicativi (NON a /health, che resta in radice
# per l'health check di Render). Sovrascrivibile con la variabile API_PREFIX ("" = nessun prefisso).
API_PREFIX = os.environ.get("API_PREFIX", "/api/v1").rstrip("/")

DOW_IT  = {0: "lunedì", 1: "martedì", 2: "mercoledì", 3: "giovedì", 4: "venerdì", 5: "sabato", 6: "domenica"}
MESE_IT = {1: "gennaio", 2: "febbraio", 3: "marzo", 4: "aprile", 5: "maggio", 6: "giugno",
           7: "luglio", 8: "agosto", 9: "settembre", 10: "ottobre", 11: "novembre", 12: "dicembre"}
RELEASE_WEEKDAYS = (0, 3)
WEEK = np.timedelta64(7, "D")

# ──────────────────────────────────────────────────────────────
# Knowledge base (identica al notebook v9.1)
# ──────────────────────────────────────────────────────────────
BRAND_KEYWORDS = {
    "Parkside":    ("parkside", "pdss", "pabs", "pkz", "ptk"),
    "Silvercrest": ("silvercrest",),
    "Powerfix":    ("powerfix",),
    "Crivit":      ("crivit",),
    "Florabest":   ("florabest",),
}
BRAND_DEFAULT = "Lidl"
CATEGORY_KEYWORDS = {
    "Giardino": ("giardino", "giardinaggio", "tosaerba", "soffiatore", "idropulitrice",
                 "decespugliatore", "siepe", "irrigazione", "potatura", "prato"),
    "Fai da te": ("fai da te", "trapano", "avvitatore", "smerigliatrice", "sega", "levigatrice",
                  "saldatrice", "compressore", "fresatrice", "cacciavite", "chiavi", "punte",
                  "brugola", "bussola", "officina", "bricolage", "utensile", "mole"),
    "Auto/Moto": ("auto", "moto", "bici", "cric", "gonfiatore"),
    "Casa": ("casa", "cucina", "bagno", "pulizia", "aspirapolvere", "lampadina", "led"),
    "Abbigliamento": ("uomo", "donna", "pantaloni", "giacca", "calze", "shirt", "maglia",
                      "salopette", "scarpe", "ciabatte", "guanti"),
    "Hobby": ("hobby", "ufficio", "sport", "fitness", "outdoor"),
}
SEASON_KEYWORDS = {
    "Natale": ("natale", "christmas"), "Pasqua": ("pasqua",), "Estate": ("estate", "grigliata", "bbq"),
    "Inverno": ("inverno", "neve"), "Back to school": ("scuola", "back to school"),
    "Primavera": ("primavera", "spring"), "Autunno": ("autunno", "autumn"),
}
ATTRIBUTE_PATTERNS = {
    r"(\d+(?:[.,]\d+)?)\s*v\b": "voltage_v",
    r"(\d+(?:[.,]\d+)?)\s*(?:w|watt)\b": "power_w",
    r"(\d+(?:[.,]\d+)?)\s*ah\b": "capacity_ah",
    r"(\d+)\s*(?:pezzi|pz|pcs)\b": "pieces",
    r"(\d+(?:[.,]\d+)?)\s*(?:mm|cm)\b": "size_mm_cm",
}
COL_ALIASES = {"date": "data", "start": "data", "launch_date": "data", "name": "nome", "prod": "nome",
               "title_raw": "nome", "titolo": "titolo_offerta", "offerta": "titolo_offerta",
               "price": "prezzo", "disc_price": "promo_price", "end": "offer_end",
               "title": "titolo_offerta", "campagna": "titolo_offerta", "flyer": "titolo_offerta"}
DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y")
ATTR_KEYS = ["voltage_v", "power_w", "capacity_ah", "pieces", "size_mm_cm"]

# ──────────────────────────────────────────────────────────────
# Normalizzazione / parsing (identici al notebook v9.1)
# ──────────────────────────────────────────────────────────────
_NOISE = frozenset("a ad al allo alla con da dal dalla di del della dei delle e ed il la lo gli le "
                   "per su sul sulla un una uno set kit confezione confezioni scatola pack bundle nuovo nuova "
                   "classic classico basic pro premium extra plus eco mini maxi smart super high nero nera bianco "
                   "bianca grigio grigia rosso rossa blu verde giallo gialla arancione grande piccolo lungo corto "
                   "leggero".split())
_ALIAS = {"ricaricabile": "batteria", "a batteria": "batteria", "cordless": "batteria",
          "elettrica": "elettrico", "saldatrice inverter": "saldatrice",
          "compressore d aria": "compressore", "soffiatore aspiratore": "soffiatore",
          "sega a banco": "sega banco"}
_UNIT_PATTERNS = [r"\b\d+\s*(?:pezzi|pz|pcs|unita|unità|paia)\b",
                  r"\b\d+(?:[.,]\d+)?\s*(?:cm|mm|m|kg|g|ml|l|w|v|a|ah|bar)\b",
                  r"\b\d+\s*[xX×]\s*\d+(?:\s*[xX×]\s*\d+)?\b", r"\b\d{2,4}\s*(?:w|watt|volt|v|rpm|mah)\b"]
_ATTR_COMP = [(re.compile(p, re.I), k) for p, k in ATTRIBUTE_PATTERNS.items()]


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn")


def _clean_raw(name: str) -> str:
    if not name:
        return ""
    s = _strip_accents(str(name).lower())
    for p in _UNIT_PATTERNS:
        s = re.sub(p, " ", s, flags=re.I)
    s = re.sub(r"\b\d+(?:[.,]\d+)?\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"_+", " ", s)


def normalize(name: str) -> str:
    s = _clean_raw(name)
    for src, dst in sorted(_ALIAS.items(), key=lambda x: -len(x[0])):
        if src in s:
            s = s.replace(src, dst)
    seen, out = set(), []
    for t in s.split():
        if t and len(t) > 1 and t not in _NOISE and t not in seen:
            seen.add(t)
            out.append(t)
    return " ".join(out)


def family(name: str, n: int = 2) -> str:
    return " ".join(normalize(name).split()[:n])


def extract_attributes(name: str) -> dict:
    s = str(name or "").lower()
    out = {}
    for rx, k in _ATTR_COMP:
        m = rx.search(s)
        if m:
            try:
                v = float(m.group(1).replace(",", "."))
                out[k] = int(v) if k == "pieces" else v
            except ValueError:
                pass
    return out


def _infer_brand(name: str, titolo: str = "") -> str:
    blob = f"{name} {titolo}".lower()
    for brand, kws in BRAND_KEYWORDS.items():
        if any(k in blob for k in kws):
            return brand
    return BRAND_DEFAULT


def _kw(text: str, mapping: dict):
    t = (text or "").lower()
    for lab, kws in mapping.items():
        if any(k in t for k in kws):
            return lab
    return None


def _price_parse(raw):
    if raw is None or raw == "":
        return np.nan
    m = re.search(r"\d+(?:[.,]\d+)?", str(raw).replace(" ", ""))
    return float(m.group().replace(",", ".")) if m else np.nan


def load_canonical(csv_path: str) -> pd.DataFrame:
    """Schema canonico v9.1: brand, attributi, season_tag, doy."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    df = df.rename(columns={k: v for k, v in COL_ALIASES.items() if k in df.columns})
    if "data" not in df or "nome" not in df:
        raise RuntimeError(f"CSV senza colonne data/nome. Trovate: {list(df.columns)}")
    dt = pd.Series(pd.NaT, index=df.index)
    for fmt in DATE_FORMATS:
        m = dt.isna()
        if not m.any():
            break
        dt.loc[m] = pd.to_datetime(df.loc[m, "data"].str.strip(), format=fmt, errors="coerce")
    df = df.loc[dt.notna()].copy()
    df["_dt"] = dt[dt.notna()].values
    df = df.sort_values("_dt").reset_index(drop=True)
    titolo = df["titolo_offerta"] if "titolo_offerta" in df else pd.Series([""] * len(df))

    out = pd.DataFrame(index=df.index)
    out["title_raw"]   = df["nome"]
    out["title_clean"] = df["nome"].map(lambda n: normalize(n) or "")
    out["family_id"]   = df["nome"].map(family)
    out["brand"]       = [_infer_brand(df.at[i, "nome"], titolo.iloc[i]) for i in df.index]
    out["category"]    = [_kw(f"{df.at[i, 'nome']} {titolo.iloc[i]}", CATEGORY_KEYWORDS) for i in df.index]
    out["launch_date"] = df["_dt"].dt.strftime("%Y-%m-%d")
    out["_dt"]         = df["_dt"]
    out["week_start"]  = (df["_dt"] - pd.to_timedelta(df["_dt"].dt.dayofweek, unit="D")).dt.normalize()
    out["week"]        = df["_dt"].dt.isocalendar().week.astype(int)
    out["month"]       = df["_dt"].dt.month
    out["quarter"]     = df["_dt"].dt.quarter
    out["year"]        = df["_dt"].dt.year
    out["doy"]         = df["_dt"].dt.dayofyear
    out["price"]       = df["prezzo"].map(_price_parse) if "prezzo" in df else np.nan
    out["titolo_offerta"] = titolo.values
    out["season_tag"]  = [_kw(titolo.iloc[i], SEASON_KEYWORDS) for i in df.index]
    for k in ATTR_KEYS:
        out[f"attr_{k}"] = df["nome"].map(lambda n, kk=k: extract_attributes(n).get(kk, np.nan))
    # fam canonico (family_id, fallback title_clean)
    out["fam"] = out["family_id"].where(out["family_id"].astype(str).str.len() > 0, out["title_clean"])
    # dedup ri-scrape identici e prezzi non validi
    keys = [c for c in ["launch_date", "price", "title_raw"] if c in out]
    out = out.drop_duplicates(subset=keys)
    neg = out["price"].notna() & (out["price"] <= 0)
    out.loc[neg, "price"] = np.nan
    return out.sort_values("launch_date").reset_index(drop=True)


# ──────────────────────────────────────────────────────────────
# Feature engineering del ranking (identico al notebook v9.1)
# ──────────────────────────────────────────────────────────────
FE_RANK = ["n_prior", "wsl", "n26", "n52", "same_month", "phase", "avg_int",
           "avg_int_in_season", "season_ratio", "age", "month", "iso", "sinw", "cosw",
           "fam_total", "cat", "brand", "same_wk_ly", "same_wk_2yr", "doy_dist_peak"]


def feats_for_weeks(target_weeks, cands, fam_app, fam_cat, fam_brand, fam_doy):
    rows = []
    tw = np.sort(np.array(target_weeks, dtype="datetime64[ns]"))
    fam_iso_set = {}
    for f in cands:
        A = fam_app[f]
        fam_iso_set[f] = set((pd.Timestamp(a).isocalendar().week, pd.Timestamp(a).year) for a in A)
    for f in cands:
        A = fam_app[f]
        Amonth = pd.DatetimeIndex(A).month.values
        Adoy = pd.DatetimeIndex(A).dayofyear.values
        diffs = (np.diff(A) / WEEK).astype(float) if len(A) > 1 else np.array([])
        avg_int = float(np.mean(diffs)) if len(diffs) else 999.0
        peak_doy = fam_doy.get(f, 180)
        in_season_mask = np.abs(Adoy - peak_doy) < 45
        in_season_diffs = []
        if in_season_mask.sum() > 1:
            isd = A[in_season_mask]
            if len(isd) > 1:
                in_season_diffs = (np.diff(isd) / WEEK).astype(float)
        avg_int_in_season = float(np.mean(in_season_diffs)) if len(in_season_diffs) else avg_int
        season_ratio = float(in_season_mask.mean())
        first = A[0]
        T = tw[tw >= first]
        if len(T) == 0:
            continue
        pos = np.searchsorted(A, T, side="left")
        last = np.where(pos > 0, A[np.clip(pos - 1, 0, len(A) - 1)], np.datetime64("NaT"))
        wsl = np.where(pos > 0, (T - last) / WEEK, 999.0).astype(float)
        n26 = pos - np.searchsorted(A, T - 26 * WEEK, side="left")
        n52 = pos - np.searchsorted(A, T - 52 * WEEK, side="left")
        Tm = pd.DatetimeIndex(T).month.values
        Tiso = pd.DatetimeIndex(T).isocalendar().week.values.astype(int)
        Ty = pd.DatetimeIndex(T).year.values
        Tdoy = pd.DatetimeIndex(T).dayofyear.values
        same_month = np.array([np.sum((A < t) & (Amonth == m)) for t, m in zip(T, Tm)])
        same_wk_ly = np.array([1.0 if (iso, y - 1) in fam_iso_set.get(f, set()) else 0.0
                               for iso, y in zip(Tiso, Ty)])
        same_wk_2yr = np.array([sum(1.0 for yy in [y - 1, y - 2] if (iso, yy) in fam_iso_set.get(f, set()))
                                for iso, y in zip(Tiso, Ty)])
        doy_dist_peak = np.minimum(np.abs(Tdoy - peak_doy), 365 - np.abs(Tdoy - peak_doy)).astype(float)
        phase = np.where(avg_int > 0, wsl / avg_int, 0.0)
        age = ((T - first) / WEEK).astype(float)
        brand_str = str(fam_brand.get(f, "Lidl"))
        for i in range(len(T)):
            rows.append((f, pd.Timestamp(T[i]), pos[i], wsl[i], n26[i], n52[i], same_month[i],
                         phase[i], avg_int, avg_int_in_season, season_ratio, age[i],
                         Tm[i], Tiso[i], np.sin(2 * np.pi * Tiso[i] / 52), np.cos(2 * np.pi * Tiso[i] / 52),
                         len(A), str(fam_cat.get(f, "NA")), brand_str,
                         same_wk_ly[i], same_wk_2yr[i], doy_dist_peak[i]))
    P = pd.DataFrame(rows, columns=["fam", "week_start", "n_prior", "wsl", "n26", "n52", "same_month",
                                    "phase", "avg_int", "avg_int_in_season", "season_ratio", "age",
                                    "month", "iso", "sinw", "cosw", "fam_total", "cat", "brand",
                                    "same_wk_ly", "same_wk_2yr", "doy_dist_peak"])
    if not P.empty:
        P["cat"] = P["cat"].astype("category")
        P["brand"] = P["brand"].astype("category")
    return P


def _normalize_base(group):
    mn, mx = group.min(), group.max()
    if mx - mn < 1e-9:
        return group * 0 + 0.5
    return (group - mn) / (mx - mn)


# ──────────────────────────────────────────────────────────────
# Servizio Forecaster v9.1 (caricato all'avvio dal bundle)
# ──────────────────────────────────────────────────────────────
class ForecasterService:
    VERSION = VERSION

    def __init__(self, pkl_path: str, csv_path: str | None):
        if not pkl_path or not os.path.exists(pkl_path):
            raise SystemExit("❌ Non trovo 'forecaster_v91.pkl'. Mettilo accanto a questo file "
                             "(o in ./models/), oppure imposta MODEL_PKL_PATH.")
        b = joblib.load(pkl_path)
        if not isinstance(b, dict) or "clf" not in b:
            raise SystemExit("❌ Bundle non valido: atteso un dict con almeno la chiave 'clf'.")

        # --- artefatti del bundle (autorevoli per la previsione) ---
        self.clf            = b["clf"]
        self.FE_RANK        = b.get("FE_RANK", FE_RANK)
        self.best_alpha     = float(b.get("best_alpha", 0.95))
        self.best_thr       = float(b.get("best_thr", 0.5))
        self.cands          = b["cands"]
        self.fam_app        = b["fam_app"]
        self.fam_cat        = b["fam_cat"]
        self.fam_brand      = b["fam_brand"]
        self.fam_doy        = b["fam_doy"]
        self.fam_price_stats = b["fam_price_stats"]
        self.cat_price      = b["cat_price"]
        self.glob_price     = float(b["glob_price"])
        self.fam_name       = b["fam_name"]
        self.month_avg      = b["count_month_avg"]
        self.count_glob     = float(b["count_glob"])
        self.count_best     = b.get("count_best", "n/d")
        self.price_mdl      = b["price_mdl"]
        self.PRICE_FE       = b["PRICE_FE"]
        self.bundle_version = b.get("version", "9.1")

        # --- CSV opzionale: solo per gli endpoint descrittivi ---
        self.df = None
        self.all_dates = []
        self.median_gap = 7
        self.dow_probs = {0: 0.5, 3: 0.5}
        if csv_path and os.path.exists(csv_path):
            try:
                self.df = load_canonical(csv_path)
                d = self.df
                self.all_dates = sorted(d["launch_date"].unique())
                wdates = np.sort(d["week_start"].unique())
                gaps = (np.diff(wdates) / np.timedelta64(1, "D")).astype(int)
                self.median_gap = int(np.median(gaps[-20:])) if len(gaps) else 7
                self.dow_probs = (d.drop_duplicates("launch_date")["_dt"].dt.dayofweek
                                  .value_counts(normalize=True).to_dict())
                print(f"[startup] CSV descrittivo caricato: {len(d)} righe, "
                      f"{d['title_clean'].nunique()} nomi unici")
            except Exception as e:
                print(f"[startup] ⚠️ CSV illeggibile ({e}): endpoint descrittivi disattivati")
                self.df = None

    # ---------- guardia per endpoint che richiedono il CSV ----------
    def _require_df(self):
        if self.df is None:
            raise HTTPException(503, detail={
                "errore": "Dati storici non disponibili",
                "dettaglio": "Questo endpoint richiede 'lidl_prodotti.csv'. La previsione "
                             "funziona comunque dal bundle; imposta LIDL_CSV per gli endpoint descrittivi.",
            })
        return self.df

    # ---------- conteggio ----------
    def predict_count(self, week) -> int:
        m = pd.Timestamp(week).month
        return int(round(float(self.month_avg.get(m, self.count_glob))))

    # ---------- prezzo (ML v2 con fallback) ----------
    def price_of(self, fam, cat=None, brand=None, attrs=None):
        if fam in self.fam_price_stats.index:
            row = self.fam_price_stats.loc[fam]
            attrs = attrs or {}
            feat = {
                "category": cat or self.fam_cat.get(fam, "NA"),
                "brand": brand or self.fam_brand.get(fam, "Lidl"),
                "month": datetime.now().month,
                "quarter": (datetime.now().month - 1) // 3 + 1,
                "year": datetime.now().year,
                "attr_voltage_v": attrs.get("voltage_v", 0),
                "attr_power_w": attrs.get("power_w", 0),
                "attr_capacity_ah": attrs.get("capacity_ah", 0),
                "attr_pieces": attrs.get("pieces", 0),
                "attr_size_mm_cm": attrs.get("size_mm_cm", 0),
                "price_prior_median": row["price_prior_median"],
                "price_prior_mean": row["price_prior_mean"],
                "price_prior_std": row.get("price_prior_std", 0),
                "price_cv": row.get("price_cv", 0),
                "price_prior_count": row["price_prior_count"],
                "price_prior_min": row["price_prior_min"],
                "price_prior_max": row["price_prior_max"],
            }
            X = pd.DataFrame([feat])
            for c in ("category", "brand"):
                X[c] = X[c].astype("category")
            pred = float(np.expm1(self.price_mdl.predict(X[self.PRICE_FE])[0]))
            return float(np.clip(pred, 0.99, None)), float(row["price_prior_min"]), float(row["price_prior_max"])
        med = float(self.cat_price.get(cat or self.fam_cat.get(fam, "NA"), self.glob_price))
        return med, med * 0.7, med * 1.4

    # ---------- calendario ----------
    def next_release_dates(self, n=1, from_date=None):
        d0 = pd.Timestamp((from_date or datetime.now()).date())
        out, dd = [], d0 + pd.Timedelta(days=1)
        while len(out) < n:
            if dd.weekday() in RELEASE_WEEKDAYS:
                out.append(dd)
            dd += pd.Timedelta(days=1)
        return out

    # ---------- ranking (blend ML + recency) ----------
    def _rank(self, target_weeks):
        P = feats_for_weeks(target_weeks, self.cands, self.fam_app, self.fam_cat,
                            self.fam_brand, self.fam_doy)
        if P.empty:
            return P
        P = P.copy()
        P["p"] = self.clf.predict_proba(P[self.FE_RANK])[:, 1]
        P["base"] = P["same_month"] / (P["age"] + 1) + 1.0 / (P["wsl"] + 1)
        P["base_norm"] = P.groupby("week_start")["base"].transform(_normalize_base)
        P["blend"] = self.best_alpha * P["p"] + (1 - self.best_alpha) * P["base_norm"]
        return P

    def products_for_date(self, dt, top_n):
        P = self._rank([pd.Timestamp(dt)])
        if P.empty:
            return []
        P = P.sort_values("blend", ascending=False).head(top_n)
        mx = float(P["blend"].iloc[0]) or 1.0
        out = []
        for rank, (_, r) in enumerate(P.iterrows(), 1):
            pm, pmin, pmax = self.price_of(r["fam"], cat=r["cat"], brand=r["brand"])
            out.append({
                "rank": rank,
                "prodotto": self.fam_name.get(r["fam"], r["fam"]),
                "probabilita_pct": round(float(r["p"]) * 100, 1),
                "punteggio_blend_pct": round(float(r["blend"]) * 100, 1),
                "confidenza_pct": round(float(r["blend"]) / mx * 100, 1),
                "sopra_soglia": bool(r["p"] >= self.best_thr),
                "categoria": str(r["cat"]),
                "brand": str(r["brand"]),
                "prezzo_atteso": round(pm, 2),
                "prezzo_min": round(pmin, 2),
                "prezzo_max": round(pmax, 2),
            })
        return out

    # ---------- previsione completa della prossima uscita ----------
    def forecast_next_release(self, top_n=None, from_date=None):
        """Prossima uscita Lun/Gio con QUANDO + QUANTI + QUALI (prodotti) + PREZZI.

        Richiamabile anche fuori dall'API:
            from api import forecaster
            forecaster.forecast_next_release()           # conteggio automatico
            forecaster.forecast_next_release(top_n=15)   # forza N prodotti
        """
        w = self.next_release_dates(1, from_date=from_date)[0]
        n = int(top_n) if top_n else self.predict_count(w)
        prods = self.products_for_date(w, top_n=n)
        tema = Counter(p["categoria"] for p in prods).most_common(1)
        prezzi = [p["prezzo_atteso"] for p in prods if p.get("prezzo_atteso") is not None]
        oggi = pd.Timestamp(datetime.now().date())
        return {
            "data": w.strftime("%Y-%m-%d"),
            "giorno": DOW_IT[w.weekday()],
            "giorni_da_oggi": (w - oggi).days,
            "n_prodotti_attesi": n,
            "tema_principale": tema[0][0] if tema else None,
            "spesa_totale_stimata": round(float(np.sum(prezzi)), 2) if prezzi else None,
            "prezzo_medio_stimato": round(float(np.mean(prezzi)), 2) if prezzi else None,
            "prodotti": prods,
            "metodo": "v9.1 — calendario Lun/Gio + ranking blend + prezzo ML",
            "versione_modello": VERSION,
        }

    # ---------- risoluzione famiglia ----------
    def resolve_family(self, name):
        f = normalize(name)
        if f in self.fam_app.index:
            return f
        toks = set(f.split())
        cand = [k for k in self.fam_app.index if toks and toks <= set(str(k).split())]
        if cand:
            return max(cand, key=lambda k: len(self.fam_app[k]))
        fam = family(name)
        cand = [k for k in self.fam_app.index if str(k).startswith(fam)]
        return max(cand, key=lambda k: len(self.fam_app[k])) if cand else None

    # ---------- date migliori per un prodotto (timing_score v9.1) ----------
    def product_best_dates(self, fam, months=12, top_n=10):
        weeks = self.next_release_dates(n=months * 10)
        weeks = [w for w in weeks if w <= pd.Timestamp(datetime.now()) + pd.DateOffset(months=months)]
        if fam not in self.fam_app.index:
            return []
        P = feats_for_weeks(weeks, [fam], self.fam_app, self.fam_cat, self.fam_brand, self.fam_doy)
        if P.empty:
            return []
        P = P.copy()
        P["score"] = (1.0 / (P["wsl"] + 1) + P["same_wk_ly"] * 2.0
                      + np.exp(-P["doy_dist_peak"] / 30) * P["season_ratio"])
        mx = float(P["score"].max()) or 1.0
        P = P.sort_values("score", ascending=False).head(top_n)
        return [{"data": r["week_start"].strftime("%Y-%m-%d"),
                 "giorno": DOW_IT[pd.Timestamp(r["week_start"]).weekday()],
                 "confidenza_pct": round(float(r["score"]) / mx * 100, 1)} for _, r in P.iterrows()]


# ──────────────────────────────────────────────────────────────
# Startup
# ──────────────────────────────────────────────────────────────
print(f"[startup] Modello: {PKL_PATH or '(NON TROVATO)'}")
print(f"[startup] CSV    : {CSV_PATH or '(assente: solo previsione)'}")
forecaster = ForecasterService(PKL_PATH, CSV_PATH)
print(f"[startup] Bundle v{forecaster.bundle_version} | famiglie candidate: {len(forecaster.cands)} "
      f"| count_best: {forecaster.count_best} | alpha: {forecaster.best_alpha:.2f} thr: {forecaster.best_thr:.3f}")


# ──────────────────────────────────────────────────────────────
# Rate limiter + HMAC + middleware (identici alla v9)
# ──────────────────────────────────────────────────────────────
class RateLimitStore:
    def __init__(self):
        self.requests: dict[str, list[float]] = defaultdict(list)

    def is_allowed(self, ip, limit, window=60):
        now = time.time()
        self.requests[ip] = [t for t in self.requests[ip] if now - t < window]
        if len(self.requests[ip]) >= limit:
            return False
        self.requests[ip].append(now)
        return True

    def remaining(self, ip, limit, window=60):
        now = time.time()
        return max(0, limit - len([t for t in self.requests[ip] if now - t < window]))


rate_store = RateLimitStore()


def verify_signature(request: Request) -> None:
    sig = request.headers.get("X-Signature")
    ts = request.headers.get("X-Timestamp")
    if not IS_PROD and not sig:
        return
    if not sig or not ts:
        raise HTTPException(403, detail="Richiesta non autorizzata")
    try:
        req_time = int(ts)
    except ValueError:
        raise HTTPException(403, detail="Timestamp non valido")
    if abs(time.time() - req_time) > SIGNATURE_MAX_AGE_SECONDS:
        raise HTTPException(403, detail="Richiesta scaduta")
    message = f"{ts}:{request.method.upper()}:{request.url.path}"
    expected = hmac.new(API_SECRET.encode(), message.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise HTTPException(403, detail="Firma non valida")


class SecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        client_ip = request.headers.get("X-Forwarded-For", "").split(",")[0].strip() \
                    or (request.client.host if request.client else "unknown")
        if not rate_store.is_allowed(client_ip, RATE_LIMIT_PER_MINUTE):
            return JSONResponse(status_code=429, content={"detail": "Troppe richieste. Riprova tra poco."},
                                headers={"Retry-After": "60"})
        if IS_PROD:
            origin = request.headers.get("Origin", "")
            referer = request.headers.get("Referer", "")
            ok = (any(origin.startswith(o) for o in ALLOWED_ORIGINS) if origin else False) or \
                 (any(referer.startswith(o) for o in ALLOWED_ORIGINS) if referer else False)
            if request.url.path not in ("/", "/health") and not ok:
                return JSONResponse(status_code=403, content={"detail": "Accesso non autorizzato"})
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["X-RateLimit-Remaining"] = str(rate_store.remaining(client_ip, RATE_LIMIT_PER_MINUTE))
        response.headers["X-RateLimit-Limit"] = str(RATE_LIMIT_PER_MINUTE)
        return response


app = FastAPI(title="Lidl Parkside Predictor API v9.1 (metodo nuovo)", version=VERSION,
              docs_url=None if IS_PROD else "/docs", redoc_url=None if IS_PROD else "/redoc",
              openapi_url=None if IS_PROD else "/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET"],
                   allow_headers=["X-Signature", "X-Timestamp", "Content-Type"],
                   allow_credentials=False, max_age=3600)
app.add_middleware(SecurityMiddleware)


# ──────────────────────────────────────────────────────────────
# Helper descrittivi
# ──────────────────────────────────────────────────────────────
def _clean(name):
    return " ".join(str(name).strip().split()) if name else ""


def _key(name):
    return " ".join(str(name).strip().split()).lower() if name else ""


def _find_product_matches(query, limit=10):
    df = forecaster.df
    if df is None:
        return []
    qn = normalize(query) or query.lower()
    names = df.groupby("title_clean")["title_raw"].agg(lambda s: s.value_counts().index[0])
    scored = []
    for nk, raw in names.items():
        score = SequenceMatcher(None, qn, str(nk)).ratio()
        if qn and qn in str(nk):
            score = max(score, 0.9)
        scored.append({"nome": _clean(raw), "match_score_pct": round(score * 100, 1)})
    scored.sort(key=lambda x: -x["match_score_pct"])
    return scored[:limit]


# ──────────────────────────────────────────────────────────────
# ENDPOINTS (stessi path della v9)
# ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok", "env": ENV, "version": VERSION,
        "bundle_version": forecaster.bundle_version,
        "metodo": "v9.1 — ranking ML (blend) + prezzo ML + baseline conteggio/timing",
        "famiglie_candidate": len(forecaster.cands),
        "best_alpha": round(forecaster.best_alpha, 3),
        "best_thr": round(forecaster.best_thr, 3),
        "count_model": forecaster.count_best,
        "csv_descrittivo": forecaster.df is not None,
        "norm_keys_unici": int(forecaster.df["title_clean"].nunique()) if forecaster.df is not None else None,
        "median_gap_giorni": forecaster.median_gap,
    }


@app.get(f"{API_PREFIX}/prossima-uscita")
def prossima_uscita(use_gap: bool = Query(True)):
    w = forecaster.next_release_dates(1)[0]
    cnt = forecaster.predict_count(w)
    prods = forecaster.products_for_date(w, top_n=cnt)
    tema = Counter(p["categoria"] for p in prods).most_common(1)
    return {"data": w.strftime("%Y-%m-%d"), "giorno": DOW_IT[w.weekday()],
            "giorni_da_oggi": (w - pd.Timestamp(datetime.now().date())).days,
            "n_prodotti_attesi": cnt,
            "tema_principale": tema[0][0] if tema else None, "metodo": "calendario Lun/Gio"}


@app.get(f"{API_PREFIX}/prossima-uscita/prodotti", dependencies=[Depends(verify_signature)])
def prossima_uscita_prodotti(top_n: int = Query(None, ge=1, le=100)):
    """Prossima uscita CON prodotti e prezzi previsti (lista completa).

    A differenza di /prossima-uscita (solo riepilogo), qui torna la lista dei
    prodotti attesi con probabilità, brand, categoria e prezzo stimato. Per
    coerenza con /prossime-uscite la rotta è dietro firma HMAC (in sviluppo,
    ENV!=production, la firma non è richiesta)."""
    return forecaster.forecast_next_release(top_n=top_n)


@app.get(f"{API_PREFIX}/prossime-uscite", dependencies=[Depends(verify_signature)])
def prossime_uscite(n: int = Query(3, ge=1, le=10)):
    today = pd.Timestamp(datetime.now().date())
    results = []
    for w in forecaster.next_release_dates(n):
        cnt = forecaster.predict_count(w)
        prods = forecaster.products_for_date(w, top_n=cnt)
        tema = Counter(p["categoria"] for p in prods).most_common(1)
        results.append({
            "data": w.strftime("%Y-%m-%d"), "giorno": DOW_IT[w.weekday()],
            "giorni_da_oggi": (w - today).days,
            "tema_principale": tema[0][0] if tema else None,
            "n_prodotti_attesi": cnt, "prodotti_previsti": prods,
        })
    basato_su = {"famiglie_candidate": len(forecaster.cands), "versione_modello": VERSION,
                 "bundle": forecaster.bundle_version}
    if forecaster.df is not None:
        basato_su.update({"totale_prodotti_storici": len(forecaster.df),
                          "totale_date_storiche": len(forecaster.all_dates),
                          "range_dati": f"{forecaster.all_dates[0]} → {forecaster.all_dates[-1]}"})
    return {"generato_il": today.strftime("%Y-%m-%d %H:%M"), "basato_su": basato_su,
            "prossime_uscite": results}


@app.get(f"{API_PREFIX}/prodotti", dependencies=[Depends(verify_signature)])
def tutti_i_prodotti(cerca: str = Query(None), mese: int = Query(None, ge=1, le=12),
                     ordina: str = Query("frequenza"), limit: int = Query(100, ge=1, le=1000),
                     offset: int = Query(0, ge=0)):
    d = forecaster._require_df()
    agg = []
    for raw, g in d.groupby("title_raw"):
        prezzi = g["price"].dropna().tolist()
        mesi = Counter(g["month"])
        agg.append({
            "nome": _clean(raw), "apparizioni_totali": int(len(g)),
            "brand": g["brand"].value_counts().index[0] if len(g) else None,
            "mesi_principali": [{"mese": MESE_IT[m], "mese_num": int(m), "frequenza": int(c)}
                                for m, c in mesi.most_common()],
            "n_mesi_diversi": len(mesi), "anni_apparizione": sorted(map(int, g["year"].unique())),
            "n_anni": int(g["year"].nunique()), "ultima_apparizione": g["launch_date"].max(),
            "prezzo_medio": round(float(np.mean(prezzi)), 2) if prezzi else None,
            "prezzo_min": round(float(min(prezzi)), 2) if prezzi else None,
            "prezzo_max": round(float(max(prezzi)), 2) if prezzi else None,
            "_mesi_set": set(mesi),
        })
    if cerca:
        ms = {_key(m["nome"]): m["match_score_pct"] for m in _find_product_matches(cerca, 500)}
        agg = [a for a in agg if _key(a["nome"]) in ms]
        agg.sort(key=lambda x: -ms.get(_key(x["nome"]), 0))
    if mese:
        agg = [a for a in agg if mese in a["_mesi_set"]]
    if not cerca:
        if ordina == "nome":
            agg.sort(key=lambda x: x["nome"])
        elif ordina == "mesi":
            agg.sort(key=lambda x: -x["n_mesi_diversi"])
        else:
            agg.sort(key=lambda x: -x["apparizioni_totali"])
    for a in agg:
        a.pop("_mesi_set", None)
    return {"totale": len(agg), "offset": offset, "limit": limit, "query": cerca,
            "prodotti": agg[offset: offset + limit]}


@app.get(f"{API_PREFIX}/search-prodotti", dependencies=[Depends(verify_signature)])
def search_prodotti(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=50)):
    forecaster._require_df()
    return {"query": q, "risultati": _find_product_matches(q, limit)}


@app.get(f"{API_PREFIX}/previsione-giorno/{{data}}", dependencies=[Depends(verify_signature)])
def previsione_giorno(data: str, top_n: int = Query(30, ge=5, le=100)):
    try:
        target = datetime.strptime(data, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(422, detail={"errore": "Formato data non valido", "atteso": "YYYY-MM-DD"})
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    if target <= today:
        raise HTTPException(422, detail={"errore": "La data deve essere nel futuro", "data_ricevuta": data})
    dow = target.weekday()
    is_release = dow in RELEASE_WEEKDAYS
    dow_prob = forecaster.dow_probs.get(dow, 0.0)
    prods = forecaster.products_for_date(target, top_n)
    if not prods:
        raise HTTPException(404, detail={"errore": "Nessun dato storico disponibile", "data": data})
    basato_su = {"famiglie_candidate": len(forecaster.cands), "versione_modello": VERSION,
                 "bundle": forecaster.bundle_version}
    if forecaster.df is not None:
        basato_su.update({"totale_righe_dataset": len(forecaster.df),
                          "totale_date_storiche": len(forecaster.all_dates),
                          "range_dati": f"{forecaster.all_dates[0]} → {forecaster.all_dates[-1]}"})
    return {
        "data_richiesta": data, "giorno_settimana": DOW_IT[dow], "mese": MESE_IT[target.month],
        "giorni_da_oggi": (target - today).days,
        "analisi_giorno": {
            "e_giorno_di_uscita_tipico": is_release,
            "avviso": None if is_release else
            f"Lidl pubblica di lunedì e giovedì. {DOW_IT[dow].capitalize()} ha {round(dow_prob*100,1)}% delle uscite.",
            "probabilita_uscita_quel_giorno_pct": round(dow_prob * 100, 1),
        },
        "n_prodotti_attesi": forecaster.predict_count(target),
        "prodotti_previsti": {"n_mostrati": len(prods), "lista": prods},
        "basato_su": basato_su,
    }


@app.get(f"{API_PREFIX}/prodotto/{{nome}}", dependencies=[Depends(verify_signature)])
def previsione_prodotto(nome: str):
    fam = forecaster.resolve_family(nome)
    if fam is None:
        raise HTTPException(404, detail={"errore": f"Prodotto '{nome}' non trovato"})
    best = forecaster.product_best_dates(fam, months=12, top_n=10)
    pm, pmin, pmax = forecaster.price_of(fam)
    out = {
        "prodotto": forecaster.fam_name.get(fam, fam),
        "match_fuzzy": normalize(nome) != fam,
        "stringhe_simili": _find_product_matches(nome, 5),
        "brand": str(forecaster.fam_brand.get(fam, "Lidl")),
        "categoria": str(forecaster.fam_cat.get(fam, "NA")),
        "apparizioni_storiche": int(len(forecaster.fam_app[fam])),
        "finestra_previsione_mesi": 12,
        "data_piu_probabile_12_mesi": best[0] if best else None,
        "altre_date_probabili_12_mesi": best[1:11],
        "prossima_uscita_prevista": best[0] if best else None,
        "prezzo_atteso": round(pm, 2),
        "prezzo_range_atteso": f"€{pmin:.2f} - €{pmax:.2f}",
        "versione_modello": VERSION,
    }
    # arricchimento con statistiche storiche se il CSV è disponibile
    if forecaster.df is not None:
        d = forecaster.df
        g = d[d["fam"] == fam]
        prezzi = g["price"].dropna().tolist()
        mesi = Counter(g["month"])
        total = int(len(g))
        appariz = [{"data": r["launch_date"], "giorno": DOW_IT[pd.Timestamp(r["_dt"]).weekday()],
                    "tema": r["titolo_offerta"]} for _, r in g.sort_values("_dt", ascending=False).iterrows()]
        out["statistiche"] = {
            "apparizioni_totali": total, "anni_presenza": sorted(map(int, g["year"].unique())),
            "n_anni": int(g["year"].nunique()),
            "mesi_probabili": [{"mese": MESE_IT[m], "mese_num": int(m), "frequenza": int(c),
                                "probabilita_pct": round(c / total * 100, 1)} for m, c in mesi.most_common()],
            "prezzo_medio": round(float(np.mean(prezzi)), 2) if prezzi else None,
            "prezzo_range": f"€{min(prezzi):.2f} - €{max(prezzi):.2f}" if prezzi else None,
            "ultima_apparizione": appariz[0] if appariz else None,
        }
        out["storico_apparizioni"] = appariz[:20]
    return out


if __name__ == "__main__":
    import uvicorn
    if API_SECRET == "CAMBIAMI-con-una-chiave-segreta-lunga":
        print("⚠️  Stai usando la chiave di default! Imposta API_SECRET in produzione.")
    print(f"🔒 Ambiente: {ENV} | Modello: {VERSION} (bundle v{forecaster.bundle_version})")
    print(f"📊 Famiglie candidate: {len(forecaster.cands)}")
    # Render (e altri PaaS) assegnano la porta tramite la variabile $PORT.
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
