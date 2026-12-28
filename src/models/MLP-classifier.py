import sys
from pathlib import Path

import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Aggiungiamo la root del progetto a sys.path cosi' lo script si puo' lanciare da qualsiasi cartella
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.evaluate import MODELS_DIR, evaluate_model, load_data

# Il nome del file salvato corrisponde automaticamente al nome di questo script:
# trained_models/MLP-classifier.joblib
MODEL_PATH = MODELS_DIR / f"{Path(__file__).stem}.joblib"


def build_model():
    """
    Definisce il modello MLPClassifier (rete neurale feed-forward):
    - StandardScaler(): indispensabile per le reti neurali, porta tutte le feature
      a media 0 e deviazione standard 1 calcolando i parametri SOLO sul train (niente leakage).
    - MLPClassifier(): rete compatta (64 -> 32 neuroni ReLU) con regolarizzazione L2 (alpha=1e-2)
      ed early_stopping=True per evitare overfitting sul rumore finanziario.
    """
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-2,
            learning_rate_init=1e-3,
            batch_size=256,
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=42,
        ),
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
        model_name="MLPClassifier",
    )


if __name__ == "__main__":
    main()
