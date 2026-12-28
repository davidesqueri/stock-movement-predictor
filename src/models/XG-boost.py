import sys
from pathlib import Path

import joblib
from xgboost import XGBClassifier

# Aggiungiamo la root del progetto a sys.path cosi' lo script si puo' lanciare da qualsiasi cartella
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.evaluate import MODELS_DIR, evaluate_model, load_data

# Il nome del file salvato corrisponde automaticamente al nome di questo script:
# trained_models/XG-boost.joblib
MODEL_PATH = MODELS_DIR / f"{Path(__file__).stem}.joblib"


def build_model():
    """
    Definisce il modello XGBoost Classifier:
    - Nessuno StandardScaler necessario: gli alberi decisionali sono invarianti
      alla scala delle feature.
    - Regolarizzazione forte (max_depth=4, min_child_weight=50, subsample=0.8,
      colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, learning_rate=0.05)
      per limitare l'overfitting sul rumore finanziario.
    - Nessun ribilanciamento forzato delle classi (scale_pos_weight=1) per mantenere
      probabilita' calibrate sul drift reale del mercato; la fascia HOLD e' gestita
      dalle soglie calibrate sui quantili del train.
    """
    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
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
        model_name="XGBClassifier",
    )


if __name__ == "__main__":
    main()
