# Tweet Sentiment Analysis

[![en](https://img.shields.io/badge/lang-en-red.svg)](README.md)

Questo progetto implementa una sentiment analysis su dei tweet utilizzando Python, tecniche di NLP e un modello di Logistic Regression. Il sistema classifica i tweet come **Positivi** o **Negativi** e fornisce previsioni in tempo reale tramite un'app web **Streamlit**.

## ![streamlit\_dashboard](img/dashboard.png)

## **Funzionalità**

* Caricamento e preprocessing dei tweet (rimozione di URL, menzioni, punteggiatura, stopword e applicazione della lemmatizzazione).
* Vettorizzazione TF-IDF dei tweet puliti.
* Modello di Logistic Regression per la classificazione del sentimento.
* Dashboard Streamlit con:

  * Area di input per tweet personalizzati
  * Visualizzazione del sentimento previsto
  * Visualizzazione delle probabilità di previsione con codifica a colori
* Salvataggio del modello e del vettorizzatore per utilizzi futuri.

---

## **Installazione e Configurazione**

1. **Clona il repository**:

```bash
git clone https://github.com/luigimarino01/Tweet-sentiment-analysis
cd Tweet-sentiment-analysis
```

2. **Installa le dipendenze**:

```bash
pip install -r requirements.txt
```

3. **Scarica il dataset**:

* Inserisci `sentiment140.csv` nella cartella `data/raw/`.
* Puoi scaricarlo da [Kaggle](https://www.kaggle.com/datasets/kazanova/sentiment140)

4. **Esegui il notebook in**:

* `notebooks/`

---

## **Pipeline**

1. Preprocessing dei tweet (pulizia, tokenizzazione, rimozione stopword, lemmatizzazione).
2. Conversione dei testi in feature TF-IDF.
3. Addestramento del modello Logistic Regression.
4. Valutazione delle performance (accuratezza, F1-score, matrice di confusione).
5. Salvataggio di `tfidf.pkl` e `model.pkl` in `data/processed/`.

---

## **Risultati del Modello**

* **Accuratezza:** 0.87
* **F1-score:** 0.86
* **Matrice di confusione:**
  
  |               | Predetto Positivo | Predetto Negativo |
  |---------------|-----------------|-----------------|
  | Reale Positivo | 215,000         | 15,000           |
  | Reale Negativo | 18,000          | 252,000          |

---
## **Dashboard Streamlit**

1. Assicurati che esistano i seguenti file:

```
data/processed/tfidf.pkl
```

```
data/processed/model.pkl
```

2. Avvia l'app Streamlit:

```bash
streamlit run streamlit_app.py
```

3. Apri il browser (di solito su `http://localhost:8501`).
4. Inserisci un tweet per vedere:

* Sentimento previsto (`Positivo` o `Negativo`)
* Probabilità di previsione

---

## **Configurazione**

* **Percorsi TF-IDF e Modello**: definiti nell'app, possono essere aggiornati per utilizzare versioni diverse.
* **Preprocessing**: la funzione centrale `preprocess_text` può essere modificata per ulteriori pulizie (gestione emoji, stopword aggiuntive, ecc.).

---

## **Dipendenze**

* Python 3.8+
* Pandas
* NumPy
* scikit-learn
* NLTK
* Matplotlib
* Seaborn
* Streamlit
* Pickle (per salvare/caricare modello e vettorizzatore)

Tutte le dipendenze possono essere installate con `pip install -r requirements.txt`.

---

## **Note sull'Uso**

* La pipeline utilizza un campione di 500.000 tweet per un addestramento più veloce.
* L'app Streamlit utilizza il modello addestrato per fornire **previsioni in tempo reale**.
* Sono gestiti solo i sentimenti **Positivo** e **Negativo** (il Neutro non è incluso).
* È possibile riaddestrare il modello eseguendo nuovamente lo script della pipeline dopo aver aggiornato dataset o preprocessing.
