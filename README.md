# SentiQ — AI-Powered Product Review Intelligence Platform

An enhanced **AI-powered Product Review Intelligence Platform** built on top of a preserved 3-class (**Positive / Neutral / Negative**) NLP & Machine Learning sentiment analysis pipeline.

SentiQ combines the original **TF-IDF + Logistic Regression** model (**84.18% accuracy**, **0.84 macro F1**) with a modern light-theme SaaS analytics dashboard, open-domain **Aspect-Based Sentiment Analysis (ABSA)**, **Bulk CSV/Excel Analysis**, **Product Comparison**, **Groq API AI Review Summaries** (with local extractive fallback), **SQLite persistence**, and interactive **Plotly** visualizations.

**Repository:** [inbanj/sentiQ](https://github.com/inbanj/sentiQ)  
**Original Base Project:** [abdulrehmanml/sentiment-analysis-system](https://github.com/abdulrehmanml/sentiment-analysis-system)

---

## Features & Navigation

The Streamlit application is organized into **7 sections** via a clean sidebar:

| Section | Capabilities |
| --- | --- |
| **Dashboard** | Live KPI cards (total reviews, positive/negative/neutral %, continuous sentiment score vs. index), sentiment distribution donut chart, daily sentiment trend line, top discussed topics, latest analyzed reviews, and on-demand AI Executive Summary. All metrics come strictly from stored SQLite data. |
| **Analyze Review** | Single-comment and multi-comment analysis with product tagging, predicted class, confidence/class probability bars, exact linear feature-contribution explanations (`TF-IDF × coef_`), extracted aspects, and optional Groq qualitative prediction checks. |
| **Bulk Analysis** | Upload `.csv`, `.xlsx`, or `.xls` files with automatic review/product column detection, missing-value handling, vectorized batch prediction, per-review aspect extraction, interactive sentiment/keyword filters, and CSV/Excel export. |
| **Aspect Analysis** | Open-domain aspect extraction across single and multi-aspect sentences (e.g., `"The camera performs well, but charging is slow."` → `Camera: Positive`, `Charging: Negative`), aspect sentiment stacked bars, mention counts, and **Stored Product Insights** separating positive review % from overall product sentiment score. |
| **Product Comparison** | Side-by-side comparison of two stored products across overall sentiment, shared/unique aspects, and recent complaints. Missing aspect data is explicitly marked `Insufficient data`. |
| **Reports and History** | Filterable review history with export and ID-based delete, bulk upload job logs, saved AI summaries, and the preserved notebook **Model Evaluation** benchmarks and charts. |
| **Settings** | Groq API connectivity check (keys never exposed), ABSA backend status, live Joblib model/vectorizer metadata, and SQLite storage stats/management. |

---

## Preserved Machine Learning Pipeline

All original serialized artifacts, preprocessing rules, notebook, and evaluation images are preserved unchanged:

- **Preprocessing (`src/ml/preprocessing.py`)**: Exact `clean_text()` normalization (lowercasing, URL/mention/hashtag/non-alpha removal, repeated-character reduction, English stopword removal while preserving negations: `no`, `not`, `nor`, `never`).
- **Feature Extraction (`tfidf_vectorizer.pkl`)**: `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` fitted on training data only.
- **Classifier (`sentiment_model.pkl`)**: `LogisticRegression(max_iter=1000)` supporting 3 classes (`Negative`, `Neutral`, `Positive`) and calibrated class probabilities (`predict_proba`).
- **Model Evaluation & Notebook**: `sentiment_analysis_system.ipynb` and `images/` PNGs remain intact and are surfaced in the **Reports and History → Model Evaluation** tab.

### Offline Benchmark Results (Original Notebook)

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| **Logistic Regression** | **84.18%** | **0.84** |
| Multinomial Naive Bayes | 75.00% | 0.75 |

**Final Dataset:** 51,102 cleaned samples (`Negative`: 19,021 · `Positive`: 16,466 · `Neutral`: 15,615)  
**External Validation Accuracy (Logistic Regression):** **84.18%**

| Class | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| Negative | 0.82 | 0.89 | 0.85 |
| Neutral | 0.86 | 0.78 | 0.82 |
| Positive | 0.85 | 0.86 | 0.85 |

![Model Comparison](images/model_comparison.png)
![Logistic Regression Confusion Matrix](images/logistic_regression_confusion_matrix.png)
![Sentiment Distribution](images/sentiment_distribution.png)

---

## Aspect-Based Sentiment Analysis (ABSA)

SentiQ performs open-domain ABSA without relying on hardcoded sentiment keyword lists:

1. Splits each review into sentences and opinion clauses across punctuation and contrast conjunctions (`but`, `however`, `although`, `whereas`, `while`, etc.).
2. Extracts aspect noun phrases using **NLTK POS tagging** (`punkt_tab` + `averaged_perceptron_tagger_eng`), with a structural fallback if corpora are unavailable.
3. Classifies each `(clause, aspect)` pair using:
   - **Optional Primary Backend:** Pretrained Hugging Face ABSA transformer (`yangheng/deberta-v3-base-absa-v1.1`, configurable via `ABSA_MODEL`).
   - **Built-in Default Backend:** The preserved **TF-IDF + Logistic Regression** model evaluated on the isolated aspect clause (transparently labeled in the UI).

---

## Project Structure

```text
sentiQ/
├── app.py                         # Streamlit entry point & sidebar navigation
├── app_config/
│   └── settings.py                # Environment-driven configuration (.env + optional legacy config.py)
├── .streamlit/
│   └── config.toml                # Light SaaS theme configuration
├── src/
│   ├── database.py                # SQLite persistence (reviews, aspects, bulk jobs, summaries)
│   ├── ml/
│   │   ├── preprocessing.py       # Preserved clean_text(), safe NLTK loader, clause splitter, topics
│   │   ├── sentiment_model.py     # Preserved Joblib model wrapper, confidence & linear explanations
│   │   ├── aspect_analyzer.py     # Open-domain ABSA engine (HF transformer / TF-IDF clause backend)
│   │   └── model_info.py          # Preserved offline notebook benchmark metadata
│   ├── services/
│   │   ├── analysis_service.py    # Orchestration for single, multi, bulk, dashboard & comparisons
│   │   ├── data_io.py             # CSV/Excel validation, column detection & export
│   │   └── llm_service.py         # Groq API summaries & validation with local extractive fallback
│   └── ui/
│       ├── styles.py              # Clean SaaS CSS design system
│       ├── components.py          # KPI cards, badges, aspect chips, empty states, feed rows
│       ├── charts.py              # Interactive Plotly charts
│       └── pages/                 # Dashboard, Analyze, Bulk, Aspect, Comparison, Reports, Settings
├── tests/
│   └── test_pipeline.py           # Automated pytest suite
├── images/                        # Original EDA & model evaluation plots
├── sentiment_analysis_system.ipynb
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── requirements-absa.txt          # Optional Hugging Face ABSA dependencies
└── .env.example
```

---

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/inbanj/sentiQ.git
cd sentiQ
```

### 2. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** `scikit-learn==1.7.2` is pinned to match the serialized `sentiment_model.pkl` and `tfidf_vectorizer.pkl` artifacts cleanly without version warnings.

### 3. Download NLTK Corpora (First Run)

The app downloads required NLTK resources safely into a private `data/nltk_data/` directory automatically, or you can pre-download them manually:

```bash
python -c "
import nltk
from src.ml.preprocessing import NLTK_DATA_DIR
for pkg in ['stopwords', 'punkt_tab', 'averaged_perceptron_tagger_eng']:
    nltk.download(pkg, download_dir=str(NLTK_DATA_DIR))
"
```

### 4. Configure Environment Variables (Optional)

Copy `.env.example` to `.env` to enable Groq AI Review Summaries or customize the ABSA backend:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
ABSA_BACKEND=auto
ABSA_MODEL=yangheng/deberta-v3-base-absa-v1.1
DATABASE_PATH=data/reviews.db
```

Without a Groq API key, the app automatically falls back to a grounded local extractive summary computed strictly from analyzed reviews and aspects.

### 5. Optional: Enable Pretrained Hugging Face ABSA Transformer

To upgrade aspect classification from the built-in TF-IDF clause classifier to `yangheng/deberta-v3-base-absa-v1.1` (CPU-only PyTorch avoids multi-GB CUDA downloads):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-absa.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Testing

Run the automated test suite covering preprocessing, preserved 3-class predictions, invalid/empty input handling, batch inference, multi-aspect ABSA extraction, CSV/Excel roundtrips, SQLite persistence, dashboard aggregations, and local summary fallback:

```bash
python -m pytest -v tests/test_pipeline.py
```

---

## Security & Data Hygiene

- API keys (`GROQ_API_KEY`) are read server-side from environment variables / `.env` and are never exposed in frontend code.
- `.env`, `config.py`, `.venv/`, `data/reviews.db`, `data/nltk_data/`, and caches are excluded via `.gitignore`.
- No hardcoded mock analytics or fabricated predictions are shown — an empty database renders clean empty states until reviews are analyzed.

---

## Limitations

- The preserved TF-IDF + Logistic Regression model was trained on English social-media text; domain-specific product vocabulary (e.g., hardware slang or subtle sarcasm) benefits from enabling the optional Hugging Face ABSA transformer and Groq AI summaries.
- LLM-generated summaries and qualitative validation checks are assistive layers and do not replace supervised model evaluation.

---

## Credits

- **Enhanced Platform (`sentiQ`):** [inbanj](https://github.com/inbanj)
- **Original Sentiment Analysis System & Trained Model:** [Abdul Rehman](https://github.com/abdulrehmanml) ([sentiment-analysis-system](https://github.com/abdulrehmanml/sentiment-analysis-system))
