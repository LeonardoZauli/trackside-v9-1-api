"""
test_data_loader.py — Smoke test della data-pipeline (no dataset reale).

Verifica end-to-end: synthetic -> canonical -> cleaning, controllando schema,
inferenze e assenza di crash. Lanciabile con `python -m tests.test_data_loader`
oppure `pytest tests/`.
"""
from __future__ import annotations

import json

from src import config as C
from src.data_loader import make_synthetic, to_canonical
from src.data_cleaning import run as clean_run
from src.normalization import normalize, extract_attributes


def test_canonical_schema():
    canon = to_canonical(make_synthetic())
    assert list(canon.columns) == list(C.CANONICAL_COLS)
    assert len(canon) > 0
    assert canon["availability_flag"].eq(1).all()
    assert canon["product_id"].str.startswith("P").all()


def test_inference_fields():
    canon = to_canonical(make_synthetic())
    # categoria coarse popolata almeno in parte
    assert canon["category"].notna().mean() > 0.5
    # attributes_json valido e popolato per "Trapano ... 20V"
    attrs = canon.loc[canon["title_raw"].str.contains("20V"), "attributes_json"]
    assert any(json.loads(a).get("voltage_v") == 20.0 for a in attrs)
    # is_new_product True alla prima apparizione
    first = canon.sort_values("launch_date").groupby("title_clean").head(1)
    assert first["is_new_product"].all()


def test_cleaning_runs():
    canon = to_canonical(make_synthetic())
    cleaned = clean_run(canon, write_reports=False)
    assert len(cleaned) <= len(canon)
    assert (cleaned["title_clean"].str.len() > 0).all()


def test_attribute_extractor():
    assert extract_attributes("Trapano 20V 2,0Ah 5 pezzi") == {
        "voltage_v": 20.0, "capacity_ah": 2.0, "pieces": 5,
    }
    assert normalize("Set chiavi combinate 8 pezzi") == normalize("Set 8 chiavi combinate")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[OK] {name}")
    print("\nTutti gli smoke test passati.")
