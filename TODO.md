# ToDo
1. Studiare concetti di base finanza
2. Decidere task esatto:
    - classificazione
        - buy/hold/sell
        - up/down
    - regressione
        - target return
        - prezzo futuro
3. Allenare e confrontare modelli diversi:
    1. definire una baseline contro la quale testare i modelli (basta qualcosa di banale tipo 50% delle volte up, 50% down, oppure sempre up etc), giusto per vedere se il modello fa meglio del caso
    2. costruire dataset per il training, adeguato al task che scegliamo - EDA (exploratory data analysis)
    3. training, diversi modelli, testing
4. sentiment analysis?
5. Interfaccia Web e api Rest con Flask
6. Containerizzazione con Docker compose

# Idee
1. magari un sistema ibrido di regressione per piccole finestre di tempo e di sentiment analysis per finestre temporali piu` lunghe?
2. per esperimento far scrivere i pesi del modello direttamente da un LLM di frontiera, ho letto di un paper che sperimentava proprio su questo
