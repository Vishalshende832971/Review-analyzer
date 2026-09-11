# 🔍 AI Customer Experience Intelligence Platform

A domain-flexible web application that ingests any review dataset (product, movie, restaurant, app, or other), performs sentiment analysis and trend detection, generates plain-language GenAI summaries, and produces actionable, domain-aware recommendations through an interactive dashboard with PDF export.

## 🏗️ Architecture

```
Data Input → Column Mapping → Preprocessing → Sentiment Engine → Trends & Stats
    → Theme Extraction → Domain Selector → GenAI Layer → Dashboard → PDF Export
```

## 🛠️ Tech Stack 

| Layer | Tool |
|---|---|
| Language | Python 3.10+ |
| Data handling | pandas, numpy |
| Sentiment (baseline) | NLTK VADER |
| Sentiment (trained) | scikit-learn (TF-IDF + Logistic Regression) |
| Theme extraction | scikit-learn TF-IDF |
| GenAI | Hugging Face Inference API (`facebook/bart-large-cnn`) |
| Visualization | Plotly |
| Dashboard | Streamlit |
| PDF export | fpdf2 + kaleido |

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download NLTK data (auto-downloads on first run)
```bash
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 3. Generate sample datasets (optional — already included)
```bash
python generate_sample_data.py
```

### 4. Run the dashboard
```bash
streamlit run app.py
```

### 5. (Optional) Add your Hugging Face API token
- Get a free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
- Enter it in the sidebar when the app loads
- Without a token, template-based fallback insights are generated

## 📁 Project Structure

```
review-analyzer/
├── data/
│   ├── sample_product_reviews.csv     # 500 synthetic product reviews
│   └── sample_movie_reviews.csv       # 500 synthetic movie reviews
├── src/
│   ├── config.py                      # Thresholds, prompt templates, constants
│   ├── preprocessing.py               # Data loading, cleaning, column mapping
│   ├── sentiment.py                   # VADER + TF-IDF/LogReg classifier
│   ├── trends.py                      # Monthly grouping, % change, anomaly flags
│   ├── keywords.py                    # TF-IDF keyword extraction
│   ├── genai.py                       # Hugging Face API, prompt construction
│   └── pdf_export.py                  # PDF report generation
├── app.py                             # Streamlit main application
├── generate_sample_data.py            # Sample dataset generator
├── requirements.txt
└── README.md
```

## 🎯 Features

### Core Features
1. **Flexible upload** — CSV/Excel with column-mapping UI
2. **Domain selector** — Product, Movies, Restaurant, App, Other
3. **Sentiment classification** — VADER baseline + optional trained classifier
4. **Sentiment distribution** — Interactive pie/donut chart
5. **Monthly trend chart** — Filterable by category
6. **Category breakdown** — Stacked bar with anomaly flags (>15% threshold)
7. **Theme extraction** — TF-IDF keywords per sentiment + word cloud
8. **GenAI Insights** — Plain-English AI summary from computed stats
9. **Recommendations** — Domain-aware action items via GenAI
10. **PDF export** — One-click stakeholder report

### Model Evaluation
- VADER vs. star-rating agreement metrics
- Trained classifier (TF-IDF + Logistic Regression) accuracy
- Confusion matrices and classification reports
- Side-by-side method comparison

## 📊 SIP Training Module Mapping

| Feature | Training Module |
|---|---|
| ML pipeline, preprocessing, model training/evaluation | **Part A** — Applied ML & AI |
| Sentiment classification, review analysis workflow | **Part B** — AICTE-Cisco NetAcad |
| GenAI summarization, prompt engineering | **Part C** — AWS Academy GenAI Foundations |

## ⚙️ Configuration

Edit `src/config.py` to customize:
- VADER sentiment thresholds
- Anomaly detection threshold (default: 15%)
- TF-IDF parameters
- Domain prompt templates
- Chart color scheme

## 📄 License

This project was built as a Summer Internship Program (SIP) project for CSE-AIML.
