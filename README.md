# Stock Price Movement Prediction

Progetto di Machine Learning dedicato all'analisi di dati storici azionari per prevedere i futuri movimenti di prezzo o i trend di specifici titoli e indici di mercato. Il modello può essere impostato per stimare il prezzo in un momento futuro oppure per generare un segnale operativo (`buy` / `sell` / `hold`).

## Panoramica del progetto

* **Task:** Regressione o Classificazione (*Time Series Forecasting*)
* **Difficoltà:** Media
* **Obiettivo:** Prevedere l'andamento futuro dei prezzi o classificare segnali di trading a partire da serie storiche finanziarie

## Dataset

Il dataset viene costruito in autonomia raccogliendo i dati tramite API finanziarie:
* **Yahoo Finance**, accessibile in Python tramite la libreria `yfinance`
* **Provider alternativi**, come Alpha Vantage o IEX Cloud

## Installazione e avvio rapido

1. Clona la repository:
   ```bash
   git clone https://github.com/<tuo-username>/<nome-repo>.git
   cd <nome-repo>
   ```
2. Crea un ambiente virtuale e installa le dipendenze (inclusa `yfinance`):
   ```bash
   python -m venv venv
   source venv/bin/activate  # su Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Esegui lo script o il notebook principale:
   ```bash
   python main.py
   ```

## Struttura del progetto

```text
├── data/               # Dati storici scaricati e preprocessati
├── notebooks/          # Analisi esplorativa (EDA) ed esperimenti
├── src/                # Script per data loading, feature engineering e modelli
├── requirements.txt    # Dipendenze Python
└── README.md
```

## Idee aggiuntive e sviluppi futuri

* **Sentiment Analysis:** Integrare come feature aggiuntive l'analisi del sentiment estratta da titoli di notizie finanziarie (ad esempio tramite NewsAPI) o dai social media (come Twitter/X e StockTwits).
* **Backtesting:** Implementare e valutare un semplice framework di backtesting per misurare la profittabilità delle strategie di trading basate sulle predizioni del modello.
* **Modelli avanzati per serie temporali:** Sperimentare approcci specifici per il *time series forecasting* come ARIMA, Prophet o reti LSTM (componente avanzata opzionale).

## Disclaimer

Questo progetto ha scopo puramente didattico e di ricerca: le predizioni generate non costituiscono consulenza finanziaria né raccomandazioni di investimento.
