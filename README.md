# NLP Disaster Tweets -- Binary Classification

**Masterschool MSIT Term 10 | July 2026**

Classifying real disaster tweets from social media using classical NLP techniques and sklearn pipelines.

---

## Project Overview

This project applies classical NLP methods to binary classification of ~7,600 tweets: distinguishing real disaster reports from non-disaster posts. The model feeds potential downstream applications like emergency response routing, autolabeling pipelines, and content moderation systems.

**Evaluation metric:** F1 score (penalizes both false positives and false negatives equally; false negatives carry higher real-world cost in disaster detection).

**Best model:** MultinomialNB + stemming + CountVectorizer (unigrams, 3000 features)  
**Test F1:** 0.7732  
**F1 ceiling:** ~0.85 (confirmed; bag-of-words approach limitation)
**Video presentation:** [Presentation video link](https://youtu.be/pydrWZBsFVo)
---

## Dataset

- **Size:** ~7,600 labeled tweets
- **Class balance:** 57% non-disaster / 43% disaster (mild imbalance; no resampling required)
- **Features used:**
  - `text`: raw tweet content (primary)
  - `keyword`: disaster-related keywords with empirical disaster-rate lookup
  - Extracted hashtags (secondary; adds noise in this dataset)
- **Features excluded:**
  - `location`: 33% null rate, high cardinality, inconsistent normalization
- **Data source:**
  - Kaggle dataset: [Disaster Tweets](https://www.kaggle.com/datasets/vstepanenko/disaster-tweets)


---

## Project Structure

```
nlp-disaster-tweets/
├── requirements.txt                   # Pinned dependency versions
├── README.md                          # This file
├── .gitignore                         # Git exclusions
│
├── data/
│   └── train.csv                      # ~7,600 labeled tweets
│
├── src/
│   ├── 01-EDA.ipynb                   # Exploratory data analysis & P1 findings
│   └── 02-classical_pipeline.ipynb  # Main pipeline: preprocessing → GridSearchCV → evaluation
│   └── 03_experimental_svd_stack         # experimental SVD stack
│   └── config.py                         # Path constants, RANDOM_SEED, MLflow config
│
├── utils/
│   ├── text_utils.py                  # Stateless text transforms (clean, tokenize, stem, lemmatize)
│   ├── stack_utils.py                 # Label-derived features (keyword-rate encoder, custom stopwords)
│   ├── eval_utils.py                  # Evaluation tools (decision boundary inspection, error sampling)
│   └── viz_utils.py                   # Visualization (word clouds, top-word charts, confusion matrices)
│
├── models/
│   ├── best_pipeline.pkl               # Serialized best model (joblib)
│   ├── best_pipeline_ext.pkl           # Serialized best model (joblib)
│   ├── csb_fitted.pkl                  # Serialized best model (joblib)
│   ├── p2add_metrics.pkl               # Serialized best model (joblib)
│   └── pipeline_ext_lemma_baseline.pkl # Serialized best model (joblib) 
│
├── docs/
│   ├── Export_tables.pptx                    # audit and, decision summary tables
│   ├── NLP_DisasterTweets_Presentation.pptx  # Final presentation deck
│   └── NLP_DisasterTweets_Presentation.pdf   # Presentation PDF
│
└── exports/
│   ├── nlp-disaster-tweets_eval_20260714_125102.txt    # raw audit data exported from notebook 
│   ├── nlp-disaster-tweets_eval_20260722_101211.txt    # raw audit data exported from notebook
│   ├── train_val_test_split.pkl                        # train, test, val split details for use in eval tools
│   └── Tweet-text-path-cascade.txt                     # audit trail of data preprocessing


```

---

## Setup & Installation

### Requirements
- Python 3.11+
- pip (or conda)
- PostgreSQL (optional; SQLite fallback available -- see MLflow note below)

### Local Setup

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd nlp-disaster-tweets
   ```

2. **Create and activate virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify setup:**
   ```bash
   python -c "import config; print(f'Project path: {config.PROJECT_PATH}')"
   ```

---

## Running the Notebooks

**Run notebooks in order** -- each phase depends on outputs from the previous one.

### Phase 1: Exploratory Data Analysis
```bash
jupyter notebook notebooks/01-EDA.ipynb
```

**Outputs:**
- Feature audit (null rates, cardinality, noise patterns)
- Class balance confirmation
- Word clouds and top-word frequency charts
- TweetTokenizer diagnostic (adopted in Phase 2)

### Phase 2: Classical NLP Pipeline
```bash
jupyter notebook notebooks/02-classical_pipeline.ipynb
```

**Execution:**
1. Restart kernel (critical for joblib canary-variable pattern)
2. Run all cells top-to-bottom
3. GridSearchCV evaluates 240 configurations (4 classifiers × 2 preprocessing paths × 3 n-gram ranges)
4. Best model logged to MLflow and serialized to `outputs/best_pipeline.pkl`

**Outputs:**
- Confusion matrices (best model, baseline comparisons)
- Decision boundary inspection (tweets near 0.5 prediction threshold)
- Error analysis DataFrames (false positives, false negatives)
- MLflow run history (all 240 fits tracked)

---

## MLflow Experiment Tracking

The project logs all model experiments to MLflow for traceability and comparison.

### Primary Backend: PostgreSQL
- **URI:** `http://localhost:5000` (local network)
- **Database:** PostgreSQL (port 5432)
- **Requires:** Local PostgreSQL instance running

### Fallback: SQLite
If PostgreSQL is unavailable (e.g., Colab, remote environments):

```python
import mlflow
mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment("nlp-disaster-tweets")
```

This creates a local `mlflow.db` file in the project root. Functionality is identical; only the backend storage differs.

**View experiments:**
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# Then navigate to http://localhost:5000
```

---

## Key Findings

### What Worked
- **Keyword disaster-rate feature:** Empirical lookup table (e.g., "debris" = 1.0, "disaster" = 0.48) added meaningful signal while remaining leakage-safe
- **sklearn Pipeline with ColumnTransformer:** All preprocessing self-contained, reproducible, inference-ready
- **MLflow integration:** 240 fits tracked automatically; no manual result reconciliation
- **joblib serialization:** Best model persisted and ready for live inference
- **Modular utils architecture:** Reusable across future NLP projects (text_utils, stack_utils, eval_utils, viz_utils)

### What Surprised
- **Stemming outperformed lemmatization** (~0.01 F1 advantage on test set) despite being linguistically cruder -- vocabulary filtering in lemmatization stripped valid signal from short tweet text
- **Hashtag branch added noise, not signal** -- hashtag presence is too sparse and inconsistent in this dataset to be predictive
- **SVD meta-feature stacking matched baseline F1 with 4× the complexity** -- simpler is better when outcomes are equivalent

### Model Limitations
- **Figurative language:** The model cannot distinguish literal from metaphorical use of disaster-adjacent words ("my day was a disaster" vs. "the building collapsed"). This is a bag-of-words ceiling, not a preprocessing failure.
- **Ground-truth label quality:** Manual audit revealed several mislabeled or debatable tweets, suggesting some of the F1 gap to the ~0.85 ceiling reflects dataset noise rather than model shortcomings.

---

## Reproduction & Reproducibility

### Design Principles
- **All paths use `config.py` constants** -- no hardcoded local paths
- **IS_LOCAL detection** in config.py enables seamless local → cloud switching
- **requirements.txt with pinned versions** -- consistent dependency resolution
- **Notebooks run top-to-bottom on clean kernel** -- no hidden state or manual steps
- **Leakage boundary:** Label-derived functions (keyword-rate encoder, custom stopwords builder) use fit/transform patterns and live in `stack_utils.py`; stateless transforms live in `text_utils.py`

### Testing Reproducibility
1. Clone repository on a fresh machine
2. Create venv and install requirements
3. Run notebooks in order (01-EDA → 02-classical_pipeline)
4. Compare outputs:
   - Best model Test F1 should be ~0.7732 (±0.005 due to CV variance)
   - Confusion matrix structure should match provided reference matrices
   - MLflow run count should be 240 (or 0 if using SQLite fallback for first run)

---

## Model Usage

### Inference with Best Pipeline

```python
import joblib
from pathlib import Path
import config

# Load serialized pipeline
pipeline = joblib.load(Path(config.MODELS_PATH) / 'best_pipeline.pkl')

# Prepare input DataFrame
sample_tweets = pd.DataFrame({
    'text': ['Building on fire downtown', 'My day was a disaster'],
    'keyword': ['fire', 'disaster']
})

# Predict
predictions = pipeline.predict(sample_tweets)
probabilities = pipeline.predict_proba(sample_tweets)

print(f"Predictions: {predictions}")  # [1, 0]
print(f"Probabilities: {probabilities}")  # [[prob_non_disaster, prob_disaster], ...]
```

### Pipeline Architecture

```
Raw Input (text, keyword)
    ↓
ColumnTransformer (4 branches in parallel)
    ├─ text_branch: clean → tokenize → stem → CountVectorizer
    ├─ keyword_text_branch: clean → CountVectorizer
    ├─ keyword_rate_branch: lookup table → scalar
    └─ hashtag_branch: extract → CountVectorizer
    ↓
Concatenate all branches
    ↓
Classifier (MultinomialNB / LogisticRegression / LinearSVC / XGBoost)
    ↓
Prediction (0 = non-disaster, 1 = disaster)
```

---

## Future Directions

### Short-term
- **Sentence embeddings (GloVe / fastText):** Bridge from bag-of-words to contextual representations
- **Hugging Face pre-trained pipeline:** Direct transformer-based comparison on same dataset
- **Logit-scaled keyword weighting:** Amplify keyword-rate signal further from 50% threshold using `log(p / (1-p))`

### Medium-term
- **FastAPI interface:** Live tweet input against serialized `best_pipeline.pkl`
- **DistilBERT fine-tuning:** If compute constraints allow (RTX 2060 viable at batch_size=16)
- **Custom stopwords builder refinement:** Update based on audit findings and keyword-rate patterns

### Long-term
- **Local LLM zero-shot classification (Mistral / Qwen):** Contextual understanding of figurative language
- **Multi-label extension:** Allow tweets to belong to multiple disaster types
- **Active learning pipeline:** Iterative labeling to reduce ground-truth noise and improve ceiling

---

## References & Resources

- **Kaggle dataset:** [Disaster Tweets](https://www.kaggle.com/datasets/vstepanenko/disaster-tweets)
- **sklearn documentation:** [Pipeline](https://scikit-learn.org/stable/modules/compose.html#pipeline) | [ColumnTransformer](https://scikit-learn.org/stable/modules/compose.html#columntransformer)
- **MLflow:** [Official docs](https://mlflow.org/docs/latest/index.html)
- **NLTK:** [Text processing & tokenizers](https://www.nltk.org/)
- **XGBoost:** [Python API](https://xgboost.readthedocs.io/en/latest/python/index.html)

---

## Contact & Attribution

**Author:** Jason Zachary Guest  
**Program:** Masterschool MSIT, Term 10  
**Date:** July 2026

---

## License

This project is submitted as part of the Masterschool MSIT curriculum. Please refer to Masterschool's terms for use and distribution.
