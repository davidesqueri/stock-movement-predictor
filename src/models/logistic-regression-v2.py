import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Aggiungiamo la root del progetto a sys.path cosi' lo script si puo' lanciare da qualsiasi cartella
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.evaluate import MODELS_DIR, evaluate_model, load_data

# Il nome del file salvato corrisponde automaticamente al nome di questo script:
# trained_models/logistic-regression-v2.joblib
MODEL_PATH = MODELS_DIR / f"{Path(__file__).stem}.joblib"

# Pesi e intercept impostati manualmente da un LLM (esperimento zero-shot senza training ML)
MANUAL_WEIGHTS = {
    "log_return_1d": -0.06,
    "return_5d": -0.05,
    "lag_1d": -0.03,
    "lag_2d": -0.01,
    "lag_3d": 0.00,
    "lag_4d": 0.00,
    "sma_10_ratio": -0.05,
    "sma_50_ratio": 0.04,
    "volatility_10d": 0.06,
    "high_low_pct": 0.01,
    "volume_ratio": 0.02,
    "rsi_14": -0.05,
    "spy_return_5d": -0.03,
    "spy_sma_50_ratio": 0.05,
    "relative_return_5d": -0.04,
    "vix_level": 0.04,
    "vix_change_5d": 0.03,
}
MANUAL_INTERCEPT = 0.18


def build_model(X_train):
    """
    Costruisce la Pipeline Logistic Regression v2 (pesi manuali LLM):
    - StandardScaler() calibrato SOLO su X_train (niente leakage).
    - LogisticRegression() con coef_ e intercept_ impostati manualmente.
    """
    scaler = StandardScaler().fit(X_train)
    features = list(scaler.feature_names_in_)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.classes_ = np.array([0, 1])
    clf.n_features_in_ = len(features)
    clf.coef_ = np.array([[MANUAL_WEIGHTS.get(f, 0.0) for f in features]], dtype=np.float64)
    clf.intercept_ = np.array([MANUAL_INTERCEPT], dtype=np.float64)

    return make_pipeline(scaler, clf)


def main():
    # Premi invio per testare su tutti i 50 titoli del test set
    ticker = input("Inserisci un ticker o premi invio: ").strip()
    if ticker == "":
        ticker = None
    X_train, X_test, y_train, y_test = load_data(test_ticker=ticker)

    # Passa --retrain da terminale (oppure cancella il .joblib) per rigenerare il modello
    force_rebuild = "--retrain" in sys.argv

    if MODEL_PATH.exists() and not force_rebuild:
        model = joblib.load(MODEL_PATH)
        print(f"Modello caricato da '{MODEL_PATH}'.\n")
    else:
        model = build_model(X_train)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        print(f"Modello costruito con pesi manuali e salvato in '{MODEL_PATH}'.\n")

    # Valutazione (codice condiviso e indipendente dal modello)
    evaluate_model(
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        model_name="LogisticRegression v2 (LLM manual weights)",
    )


if __name__ == "__main__":
    main()
