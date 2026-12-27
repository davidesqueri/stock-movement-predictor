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

from src.data.create_dataset import DATASET_DIR, FEATURE_COLS
from src.data.create_mixed_dataset import build_mixed_dataset

# Dataset predefinito salvato in dataset/
DEFAULT_DATASET_PATH = DATASET_DIR / "mixed_50tickers_training_dataset.csv"

# Cartella centrale dove salvare i modelli gia' allenati (.joblib): <repo_root>/trained_models/
MODELS_DIR = REPO_ROOT / "trained_models"

# Soglie predefinite per trasformare P(up) in un segnale BUY / HOLD / SELL:
# - p >= BUY_THRESHOLD  -> BUY  (il modello e' abbastanza sicuro che salira')
# - p <= SELL_THRESHOLD -> SELL (il modello e' abbastanza sicuro che scendera')
# - valori nel mezzo    -> HOLD (il modello e' incerto, vicino a 0.5)
BUY_THRESHOLD = 0.55
SELL_THRESHOLD = 0.45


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

    # X = le 12 feature (gli indizi), y = target_up (1 = sale tra 5 giorni, 0 = scende)
    X_train, y_train = train_df[FEATURE_COLS], train_df["target_up"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["target_up"]

    return X_train, X_test, y_train, y_test


def evaluate_model(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str = "Model",
    buy_threshold: float = BUY_THRESHOLD,
    sell_threshold: float = SELL_THRESHOLD,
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
    signals = np.where(
        probs_up >= buy_threshold,
        "BUY",
        np.where(probs_up <= sell_threshold, "SELL", "HOLD"),
    )

    n_buy = int(np.sum(signals == "BUY"))
    n_hold = int(np.sum(signals == "HOLD"))
    n_sell = int(np.sum(signals == "SELL"))
    print(f"Segnali sul test (soglie SELL<={sell_threshold}, BUY>={buy_threshold}):")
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
        "signals": signals,
        "probs_up": probs_up,
    }
