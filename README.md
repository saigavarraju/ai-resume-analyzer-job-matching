# 🎯 AI Resume Analyzer & Job Matching Platform

[![Python](https://img.shields.io/badge/Python-3.9%20|%203.10%20|%203.11%20|%203.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0-FF4B4B.svg)](https://streamlit.io/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-all--MiniLM--L6--v2-yellow.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade, end-to-end AI platform that parses resumes (PDF/DOCX), analyzes job descriptions, calculates transparent multi-factor compatibility scores, performs skill gap analysis, evaluates resume ATS quality, and compiles downloadable executive PDF reports.

---

## 🌟 Key Features

- **Multi-Format Document Parsing:** Extract text, contact metadata, and segmented sections (Education, Experience, Projects, Skills) from PDF and DOCX files using `pdfplumber`, `pypdf`, and `python-docx`.
- **Tri-Factor AI Compatibility Scoring:**
  - **Skill Alignment (50%):** Category-aware skill coverage matching against required/preferred job qualifications.
  - **Dense Semantic Similarity (30%):** Pretrained HuggingFace `all-MiniLM-L6-v2` Sentence Transformer embeddings + Cosine Similarity.
  - **Keyword Overlap (20%):** Scikit-learn TF-IDF n-gram vectorization with English stopword filtering.
- **Comprehensive Taxonomy & Alias Engine:** 9 curated technical categories with regex boundary precision and hundreds of alias mappings (`k8s` &rarr; `Kubernetes`, `js` &rarr; `JavaScript`, `scikit learn` &rarr; `Scikit-learn`).
- **ATS Resume Quality Rubric (0–100):** Evaluates section completeness, quantifiable impact metrics (e.g. `%`, `$`, `M+`), technical skill breadth, formatting, and reading time.
- **Evidence-Based Gap Analysis:** Identifies exact matched vs missing skills, generates candidate strengths, and suggests actionable resume revisions.
- **Downloadable PDF Reports:** One-click generation of formatted, multi-page PDF evaluation reports powered by `reportlab`.
- **Optional LLM Advisory:** Built-in rule-based NLP coaching with optional OpenAI GPT integration via `OPENAI_API_KEY`.
- **In-Memory Privacy Guarantee:** Uploaded resumes are processed in-memory without persistent disk or database retention.

---

## 🏗 System Architecture

```text
                                ┌────────────────────────────────────────┐
                                │     User Resume (PDF / DOCX / Text)    │
                                └───────────────────┬────────────────────┘
                                                    │
                                ┌───────────────────▼────────────────────┐
                                │    Document Parser & NLP Segmenter     │
                                │ (Contact, Sections, Stats, Metrics)    │
                                └─────────┬───────────────────┬──────────┘
                                          │                   │
                ┌─────────────────────────▼─────┐       ┌─────▼─────────────────────────┐
                │   Skill Taxonomy & Extractor  │       │ Pretrained SentenceEmbedding  │
                │ (Boundary Regex, 9 Categories)│       │     (all-MiniLM-L6-v2)        │
                └──────────────┬────────────────┘       └──────────────┬────────────────┘
                               │                                       │
                               │        ┌──────────────────────────────┘
                               │        │       ┌───────────────────────────────────────┐
                               │        │       │   Target Job Description (Raw Text)   │
                               │        │       └──────────────────┬────────────────────┘
                               │        │                          │
                               │        │       ┌──────────────────▼────────────────────┐
                               │        │       │   Job Parser & Qualification Splitter │
                               │        │       └──────┬────────────────────┬───────────┘
                               │        │              │                    │
                               ▼        ▼              ▼                    ▼
                        ┌───────────────────────────────────────────────────────────────┐
                        │                Tri-Factor Matching Engine                     │
                        │   • Skill Match (50%) = Matched / Required Skills × 100        │
                        │   • Semantic Match (30%) = Cosine(Embedding_R, Embedding_J)   │
                        │   • Keyword Match (20%) = Cosine(TFIDF_R, TFIDF_J)           │
                        └──────────────────────────────┬────────────────────────────────┘
                                                       │
                               ┌───────────────────────▼────────────────────────┐
                               │       Streamlit Glassmorphic Dashboard         │
                               │   - Interactive Plotly Compatibility Gauge     │
                               │   - Category Skill Comparison Bar Charts       │
                               │   - Matched / Missing Skill Pill Badges        │
                               │   - Candidate Strengths & Gap Advisory         │
                               │   - 1-Click Downloadable PDF Summary Report    │
                               └────────────────────────────────────────────────┘
```

---

## 📁 Project Directory Structure

```text
ai-resume-analyzer/
│
├── app.py                          # Streamlit UI & Interactive Multi-Page Router
├── requirements.txt                # Production Dependencies
├── README.md                       # Comprehensive Documentation
├── .env.example                    # Sample Environment Config (Optional LLM)
├── .gitignore                      # Git Ignore File
│
├── data/
│   ├── skills.json                 # Curated Taxonomy (8+ categories, 150+ skills & aliases)
│   └── sample_data.py              # Sample Resumes & Job Postings for 1-Click Demos
│
├── models/
│   ├── __init__.py
│   └── embeddings.py               # Pretrained SentenceTransformer & Dense Fallback
│
├── utils/
│   ├── __init__.py
│   ├── text_processor.py           # Text Cleaning, Stopword Removal & Metric Detectors
│   ├── resume_parser.py            # PDF/DOCX Parsing, Contact & Section Segmentation
│   ├── job_parser.py               # Job Requirements, Education & Skill Parsing
│   ├── skill_extractor.py          # Category-Aware Skill Matching with Token Boundaries
│   ├── similarity.py               # TF-IDF, Semantic Cosine & Jaccard Similarities
│   ├── scoring.py                  # Weighted Compatibility & Resume Quality Scoring
│   ├── recommendations.py          # Gap-Driven Advisory (Rule-Based + Optional LLM)
│   └── report_generator.py         # ReportLab PDF Report Compilation Engine
│
├── assets/
│   └── styles.css                  # Modern Glassmorphic Dark UI & Custom Pill Badges
│
└── tests/
    ├── __init__.py
    ├── test_parser.py              # Unit Tests for Resume & Job Parsers
    ├── test_skill_extractor.py     # Unit Tests for Taxonomy & Normalization
    ├── test_similarity.py          # Unit Tests for TF-IDF & Semantic Embeddings
    ├── test_scoring.py             # Unit Tests for Scoring Formulations & Quality Rubrics
    └── test_report_generator.py    # Unit Tests for PDF Compilation
```

---

## ⚡ Quick Start & Installation

### 1. Prerequisites
- Python 3.9, 3.10, 3.11, or 3.12 installed.

### 2. Clone or Navigate to the Repository
```bash
cd "AI Resume Analyzer & Job Matching"
```

### 3. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. (Optional) Configure Environment Variables
If you wish to enable OpenAI GPT-powered executive coaching recommendations, copy the example environment file and insert your API key:
```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```
Edit `.env`:
```env
OPENAI_API_KEY=sk-your-actual-api-key-here
OPENAI_MODEL=gpt-3.5-turbo
```
*(Note: If no API key is provided, the application automatically uses its comprehensive built-in NLP rule-based recommendation engine.)*

### 6. Run the Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running the Unit Tests

Execute the automated test suite with `pytest`:
```bash
pytest tests/ -v
```

---

## 🎛 How the AI/ML Pipeline Works

### 1. Skill Extraction & Alias Normalization
The engine matches both canonical skill terms and aliases against the input text using regular expressions with strict boundary lookarounds:
- Multi-word phrases (`Machine Learning`, `Natural Language Processing`) are matched with precedence over single tokens.
- Aliases such as `k8s` map to `Kubernetes`, `js` to `JavaScript`, `sklearn` to `Scikit-learn`.

### 2. TF-IDF Keyword Cosine Similarity
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$
We extract unigram and bigram feature vectors from preprocessed resume and job texts, calculating the normalized cosine angle between them.

### 3. Dense Semantic Vector Embeddings
We encode full contextual representations using the `all-MiniLM-L6-v2` transformer model (384 dimensions). This captures high-level conceptual similarity even when different phrasing is used (e.g. *"deployed deep neural networks"* vs *"trained PyTorch vision models"*).

### 4. Transparent Scoring Formulation
$$\text{Overall Score} = (0.50 \times \text{Skill Match}) + (0.30 \times \text{Semantic Sim}) + (0.20 \times \text{Keyword Sim})$$

---

## 📝 Resume & Interview Talking Points

| Concept | Implementation Details |
|---|---|
| **NLP & Preprocessing** | Unicode normalization, token boundary lookarounds, n-gram tokenization, English stopword removal. |
| **Embeddings & LLMs** | Pretrained Sentence Transformers (`all-MiniLM-L6-v2`), 384-dimensional dense vectors, optional OpenAI GPT API integration. |
| **Vector Similarity** | Cosine similarity across dense transformer embeddings and sparse TF-IDF matrices. |
| **Document Engineering** | Binary stream handling (`pdfplumber`, `pypdf`, `python-docx`), regex section parsing, in-memory PDF generation via `reportlab`. |
| **Full-Stack ML** | Reactive Streamlit dashboard, Plotly data visualizations, glassmorphism design system. |

---

## 📄 License
This project is licensed under the MIT License.
