# ToDo
1. Studiare concetti di base finanza
2. Deciso Task esatto: il modello deve dare confidence su un segnale buy/hold/sell, l'applicazione deve unire questo al sentiment analysis e dare un responso finale sul segnale buy/hold/sell
3. Allenare e confrontare modelli diversi:
    1. definire una baseline contro la quale testare i modelli (basta qualcosa di banale tipo 50% delle volte up, 50% down, oppure sempre up etc), giusto per vedere se il modello fa meglio del caso
    2. costruire dataset per il training, adeguato al task che scegliamo - EDA (exploratory data analysis)
    3. training, diversi modelli, testing
4. Interfaccia Web e api Rest con Flask
5. Containerizzazione con Docker compose
6. Docs e presentazione

# Idee
1. per esperimento far scrivere i pesi del modello direttamente da un LLM di frontiera, ho letto di un paper che sperimentava proprio su questo
2. nel servizio finale, quando l'utente inserisce il ticker su cui fare la predizione, il servizio testa i vari modelli salvati e fa la predizione utilizzando il modell ocon l'accuracy più alta per quel particolare ticker
3. escludere dai dataset dati particolari in seguito a notize grosse che il modello non concepisce (banalmente rimuovere salti troppo grossi)


# finale
1. il servizio ogni giorno aggiorna il dataset (se non è già stato aggiornato)
2. riallena i modelli con il dataset aggiornato una volta alla settimana (oppure pop-up che mostra che il modello selezionato non è stato riallenato quella settimana)
