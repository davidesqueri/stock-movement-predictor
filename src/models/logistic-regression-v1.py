import sys
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Aggiungiamo la root del progetto a sys.path cosi' lo script si puo' lanciare da qualsiasi cartella
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.evaluate import MODELS_DIR, evaluate_model, load_data

# Il nome del file salvato corrisponde automaticamente al nome di questo script:
# trained_models/logistic-regression-v1.joblib
MODEL_PATH = MODELS_DIR / f"{Path(__file__).stem}.joblib"


def build_model():
    """
    Definisce il modello Logistic Regression v1:
    - StandardScaler(): porta tutte le feature sulla stessa scala (media 0, std 1)
      calcolando i parametri SOLO sul train grazie alla Pipeline (niente leakage).
    - LogisticRegression(): classificatore lineare binario che restituisce
      probabilita' ben calibrate tra 0 e 1, ideali per la fascia HOLD.
      class_weight="balanced" compensa lo sbilanciamento tra giorni UP e DOWN.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            # class_weight="balanced",
            class_weight=None,
            max_iter=1000,
        ),
    )


def main():
    # Cambia test_ticker=None per testare su tutti i 50 titoli del test set
    ticker = input("Inserisci un ticker o premi invio: ")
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
        model_name="LogisticRegression v1",
    )


if __name__ == "__main__":
    main()
