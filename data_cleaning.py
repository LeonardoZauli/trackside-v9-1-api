"""
data_cleaning.py — Diagnostica qualità + riparazioni MINIME (no perdita di segnale).

IMPORTANTE: questo dataset è un REGISTRO DI USCITE NEL TEMPO. Lo stesso prodotto
a date diverse NON è un duplicato: è il segnale di frequenza/ricorrenza/pattern.
Quindi il cleaning NON deduplica la ricorrenza. Rimuove solo ri-scrape byte-identici
(stesso listing: product_id + data + prezzo + titolo identici) e ripara prezzi <= 0.
La ricorrenza nel tempo si traccia per NOME normalizzato (non per product_id, che è
uno slug per-riga unico).
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import config as C

log = logging.getLogger("data_cleaning")

# Identità di un vero ri-scrape (stesso listing osservato due volte identico).
_TRUE_DUP_KEYS = ["product_id", "launch_date", "price", "title_raw"]


def detect_anomalies(df: pd.DataFrame) -> list[str]:
    """Diagnostica senza modificare i dati."""
    issues: list[str] = []
    n = len(df)

    keys = [k for k in _TRUE_DUP_KEYS if k in df.columns]
    n_true_dup = df.duplicated(subset=keys).sum()
    issues.append(f"ri-scrape byte-identici (su {keys}): {n_true_dup}")

    if "price" in df:
        n_null = df["price"].isna().sum()
        n_zero = (df["price"].fillna(-1) == 0).sum()
        if n_null:
            issues.append(f"{n_null}/{n} prezzi mancanti ({n_null/n:.0%})")
        if n_zero:
            issues.append(f"{n_zero} prezzi a zero")

    future = (pd.to_datetime(df["launch_date"]) > datetime.now()).sum()
    if future:
        issues.append(f"{future} date nel futuro")

    cat_cov = df["category"].notna().mean()
    issues.append(f"copertura categoria coarse: {cat_cov:.0%}")

    # Ricorrenza tracciata per NOME normalizzato (non product_id).
    rec = df.groupby("title_clean")["launch_date"].nunique()
    issues.append(f"nomi con uscite su date multiple (ricorrenza): "
                  f"{(rec > 1).sum()} su {df['title_clean'].nunique()}")
    rare = df.groupby("title_clean").size()
    issues.append(f"nomi con < {C.MODEL.min_appearances} apparizioni totali: "
                  f"{(rare < C.MODEL.min_appearances).sum()} (cold-start)")
    return issues


def clean(df: pd.DataFrame, drop_true_duplicates: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Riparazioni minime. NON tocca la ricorrenza temporale."""
    actions: list[str] = []
    n0 = len(df)
    df = df.copy()

    if drop_true_duplicates:
        keys = [k for k in _TRUE_DUP_KEYS if k in df.columns]
        before = len(df)
        df = df.drop_duplicates(subset=keys)
        removed = before - len(df)
        actions.append(f"rimossi {removed} ri-scrape byte-identici (su {keys})"
                       if removed else "nessun ri-scrape byte-identico da rimuovere")

    if "price" in df:
        neg = df["price"].notna() & (df["price"] <= 0)
        if neg.any():
            df.loc[neg, "price"] = pd.NA
            actions.append(f"azzerati {int(neg.sum())} prezzi <= 0 -> NA (riga mantenuta)")

    df = df.sort_values("launch_date").reset_index(drop=True)
    actions.append(f"righe finali: {len(df)} (da {n0}) — ricorrenza preservata")
    return df, actions


def _write_log(path: Path, title: str, lines: list[str]) -> None:
    path.write_text(f"# {title}\n# {datetime.now().isoformat()}\n\n" +
                    "\n".join(f"- {l}" for l in lines) + "\n", encoding="utf-8")


def run(df: pd.DataFrame, write_reports: bool = True) -> pd.DataFrame:
    issues = detect_anomalies(df)
    for i in issues:
        log.info("[anomalia] %s", i)
    cleaned, actions = clean(df)
    for a in actions:
        log.info("[pulizia] %s", a)
    if write_reports:
        _write_log(C.REPORTS_DIR / "validation_log.txt", "Validation log", issues)
        _write_log(C.REPORTS_DIR / "cleaning_log.txt", "Cleaning log", actions)
    return cleaned


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format=C.LOG_FORMAT)
    from src.data_loader import load_raw, to_canonical
    canon = to_canonical(load_raw("data/raw/lidl_prodotti.csv"))
    cleaned = run(canon)
    print(f"\nPulito: {cleaned.shape}")