import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# Aggiungiamo la root del progetto a sys.path cosi' gli import funzionano da qualsiasi cartella
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.create_dataset import DATASET_DIR
from src.data.create_mixed_dataset import MIXED_FEATURE_COLS, build_mixed_dataset

# Dataset predefinito salvato in dataset/
DEFAULT_DATASET_PATH = DATASET_DIR / "mixed_100tickers_training_dataset.csv"

# Cartella centrale dove salvare i modelli gia' allenati (.joblib): <repo_root>/trained_models/
MODELS_DIR = REPO_ROOT / "trained_models"

# Quantili predefiniti sulla distribuzione di P(up) nel TRAIN per calibrare
# le soglie BUY / HOLD / SELL in base alla dispersione reale del modello
# (calcolati SOLO su X_train per evitare data leakage dal test set):
# - p >= quantile(BUY_QUANTILE)  -> BUY  (top 25% piu' fiduciosi che salira')
# - p <= quantile(SELL_QUANTILE) -> SELL (bottom 25% piu' fiduciosi che scendera')
# - valori nel mezzo             -> HOLD (fascia centrale del 50%, piu' incerta)
SELL_QUANTILE = 0.25
BUY_QUANTILE = 0.75


def load_data(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    test_ticker: str | None = None,
    num_tickers_fallback: int = 50,
):
    """
    Carica il dataset e lo divide in train (primi 80% delle date) e test (ultimi 20%).

    Parametri
    ---------
    dataset_path : Path
        Percorso del CSV generato da build_mixed_dataset.
    test_ticker : str | None
        Se specificato (es. "AAPL"), valuta il modello SOLO su quel titolo nel periodo di test.
        Se None, valuta su tutti i titoli del test set.
    num_tickers_fallback : int
        Quanti ticker scaricare se il CSV non esiste ancora.
    """
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
    else:
        df, _, _, _, _ = build_mixed_dataset(num_tickers=num_tickers_fallback)

    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    # Filtro opzionale per testare su un singolo titolo specifico
    if test_ticker is not None:
        test_df = test_df[test_df["ticker"] == test_ticker.upper()]
        if test_df.empty:
            available = sorted(df["ticker"].unique().tolist())
            raise ValueError(
                f"Ticker '{test_ticker}' non trovato nel dataset. Disponibili: {available}"
            )

    missing_cols = [col for col in MIXED_FEATURE_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Il dataset '{dataset_path}' non contiene le feature {missing_cols}. "
            "Rigeneralo eseguendo `python3 src/data/create_mixed_dataset.py`."
        )

    # X = le feature (singolo titolo + regime di mercato SPY/VIX), y = target_up
    X_train, y_train = train_df[MIXED_FEATURE_COLS], train_df["target_up"]
    X_test, y_test = test_df[MIXED_FEATURE_COLS], test_df["target_up"]

    return X_train, X_test, y_train, y_test


def calibrate_thresholds(
    model,
    X_train: pd.DataFrame,
    sell_quantile: float = SELL_QUANTILE,
    buy_quantile: float = BUY_QUANTILE,
) -> tuple[float, float]:
    """
    Calibra le soglie (sell_threshold, buy_threshold) usando i quantili della
    distribuzione di P(up) calcolata SOLO su X_train (nessun leakage da X_test).
    """
    if not (0.0 < sell_quantile < buy_quantile < 1.0):
        raise ValueError(
            "Richiesto 0 < sell_quantile < buy_quantile < 1 "
            f"(ricevuti sell_quantile={sell_quantile}, buy_quantile={buy_quantile})."
        )
    train_probs = model.predict_proba(X_train)[:, 1]
    sell_threshold, buy_threshold = np.quantile(
        train_probs, [sell_quantile, buy_quantile]
    )
    return float(sell_threshold), float(buy_threshold)


def evaluate_model(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str = "Model",
    buy_threshold: float | None = None,
    sell_threshold: float | None = None,
    sell_quantile: float = SELL_QUANTILE,
    buy_quantile: float = BUY_QUANTILE,
):
    """
    Valuta qualsiasi classificatore binario GIA' ALLENATO (con .predict e .predict_proba)
    confrontandolo con la baseline e calcolando i segnali BUY / HOLD / SELL.
    """
    print(f"Train: {len(X_train)} righe | Test: {len(X_test)} righe\n")

    # =========================================================================
    # 1. BASELINE (modello "stupido" di riferimento)
    # =========================================================================
    # Predice SEMPRE la classe piu' frequente nel train (di solito 1 = UP).
    # E' la soglia minima da battere per dimostrare che il modello impara qualcosa.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_acc = accuracy_score(y_test, baseline.predict(X_test))
    print(f"[Baseline - classe piu' frequente] Accuracy: {baseline_acc:.2%}")

    # =========================================================================
    # 2. METRICHE BINARIE DEL MODELLO SU X_test
    # =========================================================================
    # predict() -> 0 o 1 (soglia fissa a 0.5)
    preds = model.predict(X_test)
    # predict_proba()[:, 1] -> P(up) continuo tra 0.0 e 1.0
    probs_up = model.predict_proba(X_test)[:, 1]

    # Accuracy: % di previsioni corrette.
    # ROC-AUC: qualita' dell'ordinamento delle probabilita' (0.50 = caso, 1.00 = perfetto).
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs_up)
    print(f"[{model_name}] Accuracy: {acc:.2%} | ROC-AUC: {auc:.4f}\n")

    # =========================================================================
    # 3. CONVERSIONE IN SEGNALI BUY / HOLD / SELL
    # =========================================================================
    calibrated = buy_threshold is None or sell_threshold is None
    if calibrated:
        cal_sell, cal_buy = calibrate_thresholds(
            model, X_train, sell_quantile=sell_quantile, buy_quantile=buy_quantile
        )
        if sell_threshold is None:
            sell_threshold = cal_sell
        if buy_threshold is None:
            buy_threshold = cal_buy

    signals = np.where(
        probs_up >= buy_threshold,
        "BUY",
        np.where(probs_up <= sell_threshold, "SELL", "HOLD"),
    )

    n_buy = int(np.sum(signals == "BUY"))
    n_hold = int(np.sum(signals == "HOLD"))
    n_sell = int(np.sum(signals == "SELL"))
    threshold_source = "soglie calibrate su train" if calibrated else "soglie"
    print(
        f"Segnali sul test ({threshold_source}: SELL<={sell_threshold:.4f}, BUY>={buy_threshold:.4f}):"
    )
    print(f"  BUY:  {n_buy} ({n_buy / len(signals):.1%})")
    print(f"  HOLD: {n_hold} ({n_hold / len(signals):.1%})")
    print(f"  SELL: {n_sell} ({n_sell / len(signals):.1%})")

    # Accuracy SOLO quando il modello si espone (BUY o SELL, scartando HOLD)
    active_mask = signals != "HOLD"
    active_acc = None
    if active_mask.any():
        active_preds = (signals[active_mask] == "BUY").astype(int)
        active_acc = accuracy_score(y_test.to_numpy()[active_mask], active_preds)
        print(f"  Accuracy solo su BUY/SELL (escluso HOLD): {active_acc:.2%}")

    return {
        "baseline_accuracy": baseline_acc,
        "accuracy": acc,
        "roc_auc": auc,
        "active_accuracy": active_acc,
        "buy_threshold": buy_threshold,
        "sell_threshold": sell_threshold,
        "signals": signals,
        "probs_up": probs_up,
    }
