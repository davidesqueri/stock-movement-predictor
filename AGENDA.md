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
- aggiunte 5 nuove feature per il trainig dei vari modelli che sono: spy_return_5d, spy_sma_50_ratio, relative_return_5d (stock - SPY), vix_level, and vix_change_5d
- aumento del numero di ticker da 50 a 100 per il mixed dataset (sostituito `MMC` con `SPGI`)
- re-train di tutti i 6 modelli sul nuovo dataset da 100 ticker / 17 feature (`mixed_100tickers_training_dataset.csv`, train: 135.592 righe, test: 34.099 righe, Baseline: 52.44%):
  - `logistic-regression-v1` (soglie `SELL<=0.5252`, `BUY>=0.5614`): Accuracy **52.63%** (+0.19 pp vs Baseline), ROC-AUC **0.5161** (+0.0100 vs 50 ticker) — segnali: 5.148 BUY (15.1%), 18.451 HOLD (54.1%), 10.500 SELL (30.8%), accuracy su soli BUY/SELL: 50.42%
  - `random-forest-classifier` (soglie `SELL<=0.5303`, `BUY>=0.5445`): Accuracy **52.59%** (+0.15 pp vs Baseline), ROC-AUC **0.5180** (+0.0112 vs 50 ticker, migliore AUC) — segnali: 3.720 BUY (10.9%), 20.104 HOLD (59.0%), 10.275 SELL (30.1%), accuracy su soli BUY/SELL: 51.25%
  - `hist-gradient-boosting-classifier` (soglie `SELL<=0.4954`, `BUY>=0.6023`): Accuracy 51.46%, ROC-AUC 0.5121 (+0.0024 vs 50 ticker) — segnali: 3.335 BUY (9.8%), 18.223 HOLD (53.4%), 12.541 SELL (36.8%), accuracy su soli BUY/SELL: 49.96%
  - `logistic-regression-v2` (pesi manuali LLM aggiornati con le 5 feature SPY/VIX, soglie `SELL<=0.5088`, `BUY>=0.5721`): Accuracy 51.73%, ROC-AUC 0.5113 — segnali: 8.650 BUY (25.4%), 16.807 HOLD (49.3%), 8.642 SELL (25.3%), accuracy su soli BUY/SELL: **51.57%**
  - `XG-boost` (soglie `SELL<=0.4924`, `BUY>=0.5999`): Accuracy 51.32%, ROC-AUC 0.5068 — segnali: 3.592 BUY (10.5%), 19.488 HOLD (57.2%), 11.019 SELL (32.3%), accuracy su soli BUY/SELL: 49.48%
  - `MLP-classifier` (soglie `SELL<=0.4523`, `BUY>=0.6629`): Accuracy 50.41%, ROC-AUC 0.4998 — segnali: 5.412 BUY (15.9%), 17.778 HOLD (52.1%), 10.909 SELL (32.0%), accuracy su soli BUY/SELL: 48.96%
  - **Osservazione**: le feature SPY/VIX + 100 ticker migliorano nettamente la ROC-AUC di `RandomForest` (`0.5180`) e `LogisticRegression v1` (`0.5161`), che ora battono entrambe la baseline. Tuttavia i modelli allenati producono più `SELL` (~30–37%) che `BUY` (~10–16%) sul test set: probabile regime shift di `vix_level` grezzo tra train (picco COVID 2020) e test recente — da valutare la sostituzione di `vix_level` con una versione stazionaria (`vix / vix_sma_50` o z-score rolling).
