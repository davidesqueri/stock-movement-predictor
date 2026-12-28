import sys
from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier

# Aggiungiamo la root del progetto a sys.path cosi' lo script si puo' lanciare da qualsiasi cartella
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.evaluate import MODELS_DIR, evaluate_model, load_data

# Il nome del file salvato corrisponde automaticamente al nome di questo script:
# trained_models/hist-gradient-boosting-classifier.joblib
MODEL_PATH = MODELS_DIR / f"{Path(__file__).stem}.joblib"


def build_model():
    """
    Definisce il modello HistGradientBoostingClassifier:
    - Nessuno StandardScaler necessario: gli alberi a istogrammi sono invarianti
      alla scala delle feature e molto veloci su dataset da decine di migliaia di righe.
    - Regolarizzazione forte (max_depth=4, min_samples_leaf=100, l2_regularization=1.0,
      learning_rate=0.05, early_stopping=True) per limitare l'overfitting sul rumore finanziario.
    - class_weight="balanced" compensa lo sbilanciamento tra giorni UP e DOWN.
    """
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_depth=4,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=True,
        n_iter_no_change=15,
        # class_weight="balanced",
        class_weight=None,
        random_state=42,
    )


def main():
    # Lascia vuoto per testare su tutti i 50 titoli del test set
    ticker = input("Inserisci un ticker o premi invio: ").strip()
    if ticker == "":
        ticker = None
    X_train, X_test, y_train, y_test = load_data(test_ticker=ticker)

    # Passa --retrain da terminale (oppure cancella il .joblib) per forzare un nuovo training
    force_retrain = "--retrain" in sys.argv

    if MODEL_PATH.exists() and not force_retrain:
        # Il modello esiste gia': lo carichiamo da disco saltando il training
        model = joblib.load(MODEL_PATH)
        print(f"Modello caricato da '{MODEL_PATH}' (training saltato).\n")
    else:
        # Creazione, training e salvataggio su disco
        model = build_model()
        model.fit(X_train, y_train)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        print(f"Modello allenato e salvato in '{MODEL_PATH}'.\n")

    # Valutazione (codice condiviso e indipendente dal modello)
    evaluate_model(
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        model_name="HistGradientBoostingClassifier",
    )


if __name__ == "__main__":
    main()
