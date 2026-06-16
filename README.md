# Lidl/Parkside Predictor — progetto ML

Sistema predittivo per le uscite Lidl/Parkside. Estende il predittore statistico
v8/v8.1 esistente con una pipeline ML tabular (LightGBM) **dove i dati lo
consentono**, mantenendo il modello statistico v8 come baseline da battere.

## Realtà dei dati (leggere prima di tutto)

Il CSV reale consumato dalla pipeline v8 ha **solo**:

| colonna          | obbligatoria | uso |
|------------------|:---:|---|
| `data`           | ✅ | `YYYY-MM-DD` |
| `nome`           | ✅ | titolo prodotto grezzo |
| `prezzo`         | ⬜ | stringa tipo `"19,99 €"` |
| `titolo_offerta` | ⬜ | campagna/volantino (unica fonte di tema/stagione) |

Lo schema "ricco" dello spec (24 campi) viene **inferito** da questi (`data_loader.to_canonical`)
o lasciato nullo e marcato. In particolare:

- **Derivabili**: `family_id`, `week/month/quarter/year`, `brand`, `category` coarse,
  `season_tag`, `attributes_json` (V/W/Ah/pezzi recuperati dal nome), `is_new_product`,
  `product_id` (hash sintetico della norm-key).
- **NON derivabili dai dati attuali**: `subcategory`, `promo_price`, e label affidabili
  di **categoria** (solo coarse via keyword), bundle, e i **negativi** di `availability_flag`
  (vanno costruiti col panel settimanale).

### Conseguenze sull'architettura

1. **Launch model** (prob. apparizione settimana t+1): fattibile; il guadagno legittimo
   vs v8 è soprattutto **calibrazione** (Brier) + interazioni, non rivoluzione — il segnale
   `doy_template` v8 è già forte.
2. **Price model**: dipende dalla copertura reale di `prezzo`. MAPE<15% non garantito.
3. **Category/Bundle model**: richiedono label che i dati non hanno → vanno costruiti
   (tassonomia/keyword/zero-shot sul nome) prima di addestrare. Non è plug-and-play.
4. **Baseline obbligatoria**: il v8 statistico + il suo `backtest.py` walk-forward.

## Struttura

```
src/
  config.py            # paths, schema, keyword maps, parametri modello
  normalization.py     # normalize v8 + extract_attributes (recupera V/W/pezzi)
  data_loader.py       # raw CSV -> schema canonico (con inferenza)
  data_cleaning.py     # dedup, anomalie, log qualità
  feature_builder.py   # [next] calendario, lag/rolling, gerarchiche, intermittence
  similarity_engine.py # [next] nearest-neighbor + cluster per cold start
  train_launch_model.py / train_price_model.py / train_category_model.py  # [next]
  evaluate.py / inference.py / export_predictions.py                       # [next]
data/{raw,interim,processed,external}/  models/  reports/  outputs/  tests/
```

## Avvio rapido

```bash
pip install -r requirements.txt

# Smoke test data-pipeline (dati sintetici, nessun CSV necessario)
python -m tests.test_data_loader

# Mapping schema su dati sintetici
python -m src.data_loader --synthetic

# Sul TUO dataset reale
python -m src.data_loader --csv data/raw/lidl_prodotti.csv --save
```

## Stato

- ✅ Fase 1 — analisi input + mapping schema
- ✅ Fase 2 — scaffolding + config
- ✅ Fase 3 (parziale) — loader canonico, cleaning, normalizzazione, attributi
- ⏳ Fase 3 (resto) — panel settimanale con negativi (richiede dati reali per dimensionare)
- ⏳ Fasi 4-7 — feature, modelli, valutazione walk-forward, inference, export

## Cosa serve per proseguire

Il CSV reale (o conferma delle sue colonne). Determina se i modelli
categoria/bundle sono addestrabili o vanno costruiti via tassonomia.
