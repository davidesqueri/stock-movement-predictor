# ToDo

1. Studiare concetti di base finanza
2. Deciso Task esatto: il modello deve dare confidence su un segnale buy/hold/sell, l'applicazione deve unire questo al sentiment analysis e dare un responso finale sul segnale buy/hold/sell
3. Allenare e confrontare modelli diversi:
   1. definire una baseline contro la quale testare i modelli (basta qualcosa di banale tipo 50% delle volte up, 50% down, oppure sempre up etc), giusto per vedere se il modello fa meglio del caso
   2. costruire dataset per il training, adeguato al task che scegliamo
   3. training, diversi modelli, testing
4. Interfaccia Web e api Rest con Flask
5. Containerizzazione con Docker compose
6. Docs e presentazione

# Idee

1. per esperimento far scrivere i pesi del modello direttamente da un LLM di frontiera, ho letto di un paper che sperimentava proprio su questo
2. nel servizio finale, quando l'utente inserisce il ticker su cui fare la predizione, il servizio testa i vari modelli salvati e fa la predizione utilizzando il modell ocon l'accuracy più alta per quel particolare ticker
3. escludere dai dataset dati particolari in seguito a notize grosse che il modello non concepisce (banalmente rimuovere salti troppo grossi)
4. il servizio ogni giorno aggiorna il dataset (se non è già stato aggiornato)
5. riallena i modelli con il dataset aggiornato una volta alla settimana (oppure pop-up che mostra che il modello selezionato non è stato riallenato quella settimana)
6. Altri modelli da provare:
   - `LightGBM` (`LGBMClassifier`): gradient boosting leaf-wise molto veloce su dati tabellari, alternativa diretta a XGBoost
   - `CatBoost` (`CatBoostClassifier`): alberi simmetrici (oblivious trees) naturalmente meno soggetti a overfitting sul rumore finanziario
   - `ExtraTreesClassifier`: variante più randomizzata della Random Forest per ridurre ulteriormente la varianza
   - `VotingClassifier` / `StackingClassifier`: ensemble che combina le probabilità dei modelli migliori (es. Logistic Regression + HistGradientBoosting + XGBoost + Random Forest)
   - `LSTM` / `GRU` o `1D-CNN` in PyTorch (componente avanzata opzionale): modelli sequenziali che leggono direttamente una finestra temporale degli ultimi N giorni invece dei soli indicatori del giorno corrente

# Agenda

## 2026/12/27

- creato il primo modello: logistic-regression-v1, utilizza: close price degli ultimi 5 giorni e altri indici cumulativi (sma, vol, rsi, etc) per restituire 1 se pensa che la stock chiuderà ad un prezzo maggiore di quello attuale fra 5 giorni

## 2026/12/28:

- aggiornato il mockup dell'app finale, creato un look più open rispetto ai contenitori visibili in precedenza
- logistic-regression-v1 predice spesso (troppo spesso?) hold
- abbiamo aggiunto log_return_1d, in teoria non doveva danneggiare il modello tenerlo affianco a return_1d, ma Neon leggendo direttamente i pesi del modello allenato ha concluso che il modello gli ha dato due pesi enormi e contrari, che si cancellano a vicenda.
- adesso calcoliamo le threshold di BUY/SELL in base alla distribuzione di BUY/SELL, prima avevamo >0.55 e <0.45% e il modello prediceva sempre buy (abbiamo centrato il suo output su 0.5)
- test `logistic-regression-v1`, train: 67.742 righe, soglie attuali `SELL<=0.45` / `BUY>=0.55`): (17.050 righe test): Accuracy 50.64% (vs Baseline 51.95%), ROC-AUC 0.5088 — segnali: 346 BUY (2.0%), 16.638 HOLD (97.6%), 66 SELL (0.4%), accuracy su soli BUY/SELL: 49.27%
- re-test `logistic-regression-v1` dopo rigenerazione dataset (`log_return_1d` al posto di `return_1d`), `--retrain` e soglie calibrate sui quantili 25%/75% del train (`SELL<=0.4867`, `BUY>=0.5099`): (17.050 righe test): Accuracy 50.66% (vs Baseline 51.95%), ROC-AUC 0.5061 — segnali: 4.408 BUY (25.9%), 8.643 HOLD (50.7%), 3.999 SELL (23.5%), accuracy su soli BUY/SELL: 50.72%
- esperimento di modifica manuale dei pesi da parte di un LLM (`trained_models/logistic-regression-v2.joblib`, copiato da `v1` e pesi + intercept scritti a mano in zero-shot senza vedere il test set: rimossa collinearità `return_5d`/lag giornalieri, logica "pullback in uptrend" + rimbalzo su volatilità, intercept `+0.18` per riflettere il drift positivo azionario; soglie calibrate su train: `SELL<=0.5167`, `BUY>=0.5653`): (17.050 righe test): Accuracy 51.61% (+0.95 pp vs `v1`, vs Baseline 51.95%), ROC-AUC 0.5067 (+0.0006 vs `v1`) — segnali: 4.796 BUY (28.1%), 8.500 HOLD (49.9%), 3.754 SELL (22.0%), accuracy su soli BUY/SELL: 51.09% (+0.37 pp vs `v1`)
- aggiunto `random-forest-classifier` (`RandomForestClassifier`, 300 alberi, `max_depth=6`, `min_samples_leaf=50`, `class_weight=None`, soglie calibrate su train: `SELL<=0.5374`, `BUY>=0.5580`): (17.050 righe test): Accuracy 51.89% (vs Baseline 51.95%), ROC-AUC 0.5068 — segnali: 4.020 BUY (23.6%), 9.641 HOLD (56.5%), 3.389 SELL (19.9%), accuracy su soli BUY/SELL: 51.56%
- aggiunto `hist-gradient-boosting-classifier` (`HistGradientBoostingClassifier`, `learning_rate=0.05`, `max_depth=4`, `min_samples_leaf=100`, `l2_regularization=1.0`, `early_stopping=True`, `class_weight=None`, soglie calibrate su train: `SELL<=0.5324`, `BUY>=0.5614`): (17.050 righe test): Accuracy 52.06% (vs Baseline 51.95%), ROC-AUC 0.5097 — segnali: 3.966 BUY (23.3%), 9.474 HOLD (55.6%), 3.610 SELL (21.2%), accuracy su soli BUY/SELL: 50.53%
- aggiunto `MLP-classifier` (`StandardScaler` + `MLPClassifier`, layer `(64, 32)` ReLU, `alpha=1e-2`, `early_stopping=True`, soglie calibrate su train: `SELL<=0.5231`, `BUY>=0.5893`): (17.050 righe test): Accuracy 51.26% (vs Baseline 51.95%), ROC-AUC 0.5021 — segnali: 4.064 BUY (23.8%), 8.857 HOLD (51.9%), 4.129 SELL (24.2%), accuracy su soli BUY/SELL: 50.47%
