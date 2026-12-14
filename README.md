# Hate Speech Classifier

A multi-label toxic comment classifier built with TensorFlow/Keras. Given a comment, the model outputs an independent probability for each of six labels: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`. The model is a stacked bidirectional LSTM trained on the Jigsaw Toxic Comment Classification dataset from Kaggle. The repo also contains a small Streamlit app (`app.py`) that runs the trained model on text you type in.

## Dataset

- Source: [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) on Kaggle. The data is not stored in this repo; the notebooks download it with the Kaggle API.
- `train.csv`: 159,571 labeled comments. 143,346 have no label and 16,225 have at least one label. A comment can have several labels.
- After text cleaning, 1,255 duplicate rows were dropped, leaving 158,316 comments for modeling.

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

Validation AUC per epoch (Keras `AUC` metric over all six labels):

| Epoch | Train loss | Train AUC | Val loss | Val AUC |
|---|---|---|---|---|
| 1 | 0.1084 | 0.8876 | 0.0522 | 0.9764 |
| 2 | 0.0503 | 0.9793 | 0.0493 | **0.9798** |
| 3 | 0.0424 | 0.9866 | 0.0497 | 0.9737 |
| 4 | 0.0371 | 0.9901 | 0.0512 | 0.9705 |
| 5 | 0.0333 | 0.9925 | 0.0532 | 0.9700 |

- Best validation AUC: **0.9798** at epoch 2. Validation loss rises after epoch 2, so the model starts to overfit; the epoch 2 weights were restored for evaluation.
- Held-out test split (15,832 comments): ROC AUC of **0.98**, computed over all labels pooled together (micro-averaged). The notebook only reports it rounded to two decimals.
- Predictions were also generated for the Kaggle competition test set, but they were not submitted, so there is no Kaggle leaderboard score.

Per-label AUC, precision, recall and F1 were not computed.

## Setup and running

The notebooks were written for Google Colab with a GPU (Python 3.10).

1. Get a Kaggle API token (`kaggle.json`) from your Kaggle account settings and accept the competition rules on the competition page.
2. Open `hateClassifier_EDA.ipynb` in Colab to explore the data (optional). It downloads the data itself.
3. Open `hateClassifier_LSTM.ipynb` in Colab, set the runtime to GPU, and run all cells. When the first cell asks, upload `kaggle.json`. The notebook downloads the data, preprocesses it, trains the model, evaluates it and saves `tokenizer.pkl` and `model_TEST.h5`.

The two notebooks are independent; the LSTM notebook does not need anything from the EDA notebook.

To run locally instead, install the packages below, skip the `google.colab` upload cell, and put `kaggle.json` in `~/.kaggle/` yourself.

```
pip install -r requirements.txt
```

### Streamlit demo

```
streamlit run app.py
```

`app.py` needs `model_TEST.h5` and `tokenizer.pkl` in the repo root. Note: `model_TEST.h5` in this repo is a Git LFS pointer and the model file itself is not currently available, so you need to train the model with the LSTM notebook first to produce it.

## Repo structure

```
.
├── hateClassifier_EDA.ipynb    # data download and exploratory analysis
├── hateClassifier_LSTM.ipynb   # preprocessing, tokenizer, BiLSTM training and evaluation
├── app.py                      # Streamlit app for classifying a single comment
├── tokenizer.pkl               # fitted Keras tokenizer used by app.py
├── model_TEST.h5               # trained model (Git LFS pointer, see note above)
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
