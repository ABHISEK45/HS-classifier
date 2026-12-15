# Hate Speech Classifier

A multi-label toxic comment classifier built with TensorFlow/Keras. Given a comment, the model outputs an independent probability for each of six labels: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`. The model is a stacked bidirectional LSTM trained on the Jigsaw Toxic Comment Classification dataset from Kaggle. The repo also contains a small Streamlit app (`app.py`) that runs the trained model on text you type in.

## Dataset

- Source: [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) on Kaggle. The data is not stored in this repo; the notebooks download it with the Kaggle API.
- `train.csv`: 159,571 labeled comments. 143,346 have no label and 16,225 have at least one label. A comment can have several labels.
- After text cleaning, 1,255 duplicate rows were dropped, leaving 158,316 comments for modeling. The retraining run kept 158,311 (126,648 train / 15,831 validation / 15,832 test).

Label counts in `train.csv`:

| Label | Comments |
|---|---|
| toxic | 15,294 |
| obscene | 8,449 |
| insult | 7,877 |
| severe_toxic | 1,595 |
| identity_hate | 1,405 |
| threat | 478 |

The classes are heavily imbalanced: about 10% of comments carry any label, and `threat` appears in about 0.3%.

## Approach

**EDA** (`hateClassifier_EDA.ipynb`): label counts, the share of clean vs. labeled comments, comment length distribution, how many comments carry more than one label, word clouds per label, and a label correlation heatmap.

**Preprocessing** (`hateClassifier_LSTM.ipynb`): remove URLs, tokenize with NLTK and drop English stopwords, lowercase, expand contractions, strip non-letter characters, and collapse characters repeated three or more times (for example "sooooo" becomes "so").

**Tokenization**: a Keras `Tokenizer` builds the vocabulary (162,502 words). Sequences are padded or truncated to 200 tokens. The fitted tokenizer is saved as `tokenizer.pkl`.

**Split**: 80/10/10 train/validation/test with `random_state=42`, giving 126,652 / 15,832 / 15,832 comments.

**Model**:

```
Embedding(vocab 162,503, dim 128)
Bidirectional LSTM(128, return_sequences=True, dropout=0.1)
Bidirectional LSTM(64,  return_sequences=True, dropout=0.1)
Bidirectional LSTM(32,  dropout=0.1)
Dense(16, LeakyReLU) -> Dropout(0.1)
Dense(6, sigmoid)
```

About 21.3M trainable parameters, most of them in the embedding layer. Trained with Adam (learning rate 0.001) and binary cross-entropy for 5 epochs, batch size 128, on a Colab T4 GPU. A checkpoint keeps the weights with the best validation AUC.

## Results

The model in this repo (`model_TEST.h5`) comes from a retraining run with the same code and settings (`train_model_colab.ipynb`, TensorFlow 2.21 with tf-keras), because the file from the original run was lost.

Retraining run (published model), Keras `AUC` metric over all six labels:

| Epoch | Train loss | Train AUC | Val loss | Val AUC |
|---|---|---|---|---|
| 1 | 0.1103 | 0.8904 | 0.0559 | **0.9744** |
| 2 | 0.0506 | 0.9795 | 0.0523 | 0.9716 |
| 3 | 0.0412 | 0.9878 | 0.0522 | 0.9721 |
| 4 | 0.0361 | 0.9914 | 0.0549 | 0.9672 |
| 5 | 0.0328 | 0.9930 | 0.0588 | 0.9601 |

- Published model: best validation AUC **0.9744** at epoch 1, and those weights were restored. On the held-out test split (15,832 comments), its ROC AUC is **0.9778**, with all six labels pooled together (micro-averaged).
- Original run (`hateClassifier_LSTM.ipynb`): validation AUC per epoch 0.9764, **0.9798**, 0.9737, 0.9705, 0.9700, so the best was 0.9798 at epoch 2. That notebook reports test ROC AUC only rounded, as 0.98.
- In both runs, validation loss rises and validation AUC falls after the first epoch or two, while training AUC keeps climbing. The model overfits quickly, so the checkpoint keeps the best epoch.
- The original notebook also generated predictions for the Kaggle competition test set. They were never submitted, so there is no leaderboard score.

Per-label AUC, precision, recall and F1 were not computed.

## Setup and running

The notebooks were written for Google Colab with a GPU (Python 3.10).

1. Get a Kaggle API token (`kaggle.json`) from your Kaggle account settings and accept the competition rules on the competition page.
2. Open `hateClassifier_EDA.ipynb` in Colab to explore the data (optional). It downloads the data itself.
3. Open `hateClassifier_LSTM.ipynb` in Colab, set the runtime to GPU, and run all cells. When the first cell asks, upload `kaggle.json`. The notebook downloads the data, preprocesses it, trains the model, evaluates it and saves `tokenizer.pkl` and `model_TEST.h5`.

The two notebooks are independent; the LSTM notebook does not need anything from the EDA notebook.

To reproduce the published model, use `train_model_colab.ipynb` instead of step 3. It runs the same pipeline on current Colab (TensorFlow 2.21 with tf-keras). It reads your Kaggle credentials from Colab Secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`), so no key file is uploaded, and it saves `model_TEST.h5` and `tokenizer.pkl`.

To run locally instead, install the packages below, skip the `google.colab` upload cell, and put `kaggle.json` in `~/.kaggle/` yourself.

```
pip install -r requirements.txt
```

### Streamlit demo

```
streamlit run app.py
```

`app.py` loads `model_TEST.h5` and `tokenizer.pkl` from the repo root. Both were saved with tf-keras (Keras 2), so `app.py` sets `TF_USE_LEGACY_KERAS=1` before importing TensorFlow, and `requirements.txt` pins `tensorflow` and `tf-keras` 2.21.0. If you retrain, replace both files together, because the model only works with the tokenizer from its own run.

## Repo structure

```
.
├── hateClassifier_EDA.ipynb    # data download and exploratory analysis
├── hateClassifier_LSTM.ipynb   # preprocessing, tokenizer, BiLSTM training and evaluation
├── app.py                      # Streamlit app for classifying a single comment
├── tokenizer.pkl               # fitted tokenizer from the same run as model_TEST.h5
├── train_model_colab.ipynb     # retraining run that produced the published model
├── model_TEST.h5               # trained model (82 MB, saved without optimizer state)
└── requirements.txt
```

## Limitations

- Results come from a single training run with one random split; no repeated runs or confidence intervals.
- The reported AUC pools all six labels together. Rare labels such as `threat` (478 examples) can perform much worse than the pooled number suggests, and per-label scores were not measured.
- No decision thresholds were tuned; the model outputs probabilities only.
- The tokenizer was fit on the full deduplicated dataset before the split, so the vocabulary includes words that appear only in the validation and test sets.
- Only one architecture was evaluated. There is no simple baseline (for example TF-IDF with logistic regression) to compare against.
- Stopword removal also drops negations such as "not", which can change the meaning of a comment.
- The data is English-only, and models trained on this dataset are known to pick up bias around identity terms. This was not measured here.

## Future work

- Report per-label ROC AUC, precision, recall and F1, and tune a threshold per label.
- Add a TF-IDF + logistic regression baseline.
- Fit the tokenizer on the training split only.
- Try pretrained embeddings (GloVe, fastText) or a fine-tuned transformer such as DistilBERT.
- Handle class imbalance with class weights or resampling.
- Submit to the Kaggle competition to get an independent test score.
