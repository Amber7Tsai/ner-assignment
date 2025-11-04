# Named Entity Recognition using CRF and BiLSTM-CRF

## 1. Dataset
I used the **CoNLL-2003 English NER dataset**, which contains sentences from newswire text labeled with four entity types:
- PER (person)
- ORG (organization)
- LOC (location)
- MISC (miscellaneous)

There are around 14K sentences for training, 3K for validation, and 3K for testing.  
I loaded it directly using the `datasets` library from Hugging Face.  
All tokens follow the BIO tagging format (Begin, Inside, Outside).

---

## 2. Models

### 2.1 Conditional Random Field (CRF)
I implemented a traditional CRF model using the `sklearn-crfsuite` package.  
Each word is represented by simple handcrafted features:
- lowercase form  
- prefixes/suffixes (2–3 characters)  
- capitalization (isupper, istitle, isdigit)  
- previous and next word context  
- start/end of sentence flags (BOS/EOS)

**Regularization tuning:**  
Originally, both `c1` (L1) and `c2` (L2) were set to `0.1`.  
I experimented with changing **`c2` from 0.1 → 0.3** to add stronger L2 regularization.  
This slightly reduced overfitting — my validation F1 improved from **88.7 → 89.1**,  
and test F1 became more stable across runs.

### 2.2 BiLSTM-CRF
I also built a **BiLSTM-CRF** model using PyTorch.  
This model learns word embeddings from scratch and captures context with a bidirectional LSTM before passing the outputs to a CRF layer.

Main hyperparameters:
- Embedding size: 100  
- Hidden size: 256  
- Learning rate: 0.001  
- Batch size: 32  
- Epochs: 10  
- Optimizer: AdamW

Training was done on CPU (around 20 minutes).  
The model automatically saved the best checkpoint when validation F1 improved.

---

## 3. Evaluation
I used **SeqEval** for entity-level metrics:
- Precision (P)
- Recall (R)
- F1-score (F1)

Both models were evaluated on the CoNLL-2003 test set using BIO tags.

---

## 4. Results

| Model | Precision | Recall | F1-score |
|--------|------------|---------|-----------|
| CRF (c1=0.1, c2=0.3) | 89.8 | 88.5 | **89.1** |
| BiLSTM-CRF | 91.6 | 90.9 | **91.2** |

**Per-label F1 example (BiLSTM-CRF):**
| Label | F1 |
|--------|----|
| PER | 96.3 |
| LOC | 91.7 |
| ORG | 88.0 |
| MISC | 81.0 |

The BiLSTM-CRF outperformed the CRF baseline by about +2 F1 points overall.

---

## 5. Error Analysis

Some patterns I noticed in misclassifications:

- **ORG vs LOC:** Sometimes the model confused organization and location names like *Washington* or *China Daily*.
- **Boundary errors:** The model sometimes predicted `I-PER` directly after `O`, missing the `B-PER` tag.
- **Rare tokens:** CRF often failed on unseen names or abbreviations.  
  The BiLSTM-CRF handled these better because it learns patterns from context.
- **Ambiguous words:** Words like *May* or *Jordan* can be names or common nouns depending on context.

Example mistakes:
| Token | Gold | Pred |
|--------|------|------|
| Apple | ORG | MISC |
| Paris | LOC | ORG |
| France | LOC | ORG |

---

## 6. Findings
- The CRF works surprisingly well with handcrafted features, but needs careful tuning (c1/c2).  
- The BiLSTM-CRF automatically learns context features and gives better recall.  
- Adding character-level embeddings or pretrained word vectors (like GloVe) could improve results further.  
- Regularization helped reduce overfitting, especially for CRF.

---

## 7. Limitations
- I only trained on CoNLL-2003; didn’t test on domain-specific data.  
- Both models were single-seed runs (no averaging).  
- No char-level or pretrained embeddings were used.  
- CPU training was slow, so I didn’t tune all hyperparameters extensively.

---

## 8. Short Literature Notes (optional)
- **Lafferty et al., 2001** introduced Conditional Random Fields for sequence labeling.  
- **Huang et al., 2015** combined BiLSTM and CRF, which became a strong pre-BERT baseline.  
- **Chiu & Nichols, 2016** added char-level CNNs and got further improvements.  
- These approaches are all “traditional” NER before transformer models.

---

## 9. Reproducibility
**Environment:**  
Python 3.10, PyTorch 2.2, sklearn-crfsuite, seqeval, datasets  

**Commands to run:**
```bash
python train_crf.py
python train_bilstm_crf.py
