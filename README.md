<div align="center">

# 🎯 AI Resume Analyzer & Job Matching Platform
### *State-of-the-Art NLP, Sentence Transformer Embeddings & ATS Resume Optimization Engine*

[![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-all--MiniLM--L6--v2-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.0+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-17%20Passed%20(100%25)-success?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

<p align="center">
  <a href="#-key-features">Key Features</a> •
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-tri-factor-matching-algorithm">Matching Algorithm</a> •
  <a href="#-quick-start--installation">Quick Start</a> •
  <a href="#-running-unit-tests">Unit Tests</a> •
  <a href="#-author--connect">Author</a>
</p>

</div>

---

## 📌 Overview

**AI Resume Analyzer & Job Matching Platform** is a production-grade, end-to-end Machine Learning web application designed to bridge the gap between job candidates and modern Applicant Tracking Systems (ATS). 

By leveraging **Sentence Transformers (`all-MiniLM-L6-v2`)**, **TF-IDF N-Gram Vectorization**, and a **9-category Technical Taxonomy**, the platform extracts structured data from multi-format resumes (PDF/DOCX), evaluates job description compatibility across three distinct mathematical dimensions, performs evidence-grounded gap analysis, and exports downloadable executive PDF reports.

---

## 🌟 Key Features

| Feature | Description |
|---|---|
| **📄 Multi-Format Document Ingestion** | Extracts clean text, contact metadata (Email, Phone, LinkedIn, GitHub), and segmented sections (Education, Experience, Projects, Skills) from PDF and DOCX files. |
| **🧠 Tri-Factor AI Compatibility Engine** | Combines **50% Skill Coverage**, **30% Dense Semantic Vectors**, and **20% TF-IDF Keyword Cosine Overlap** for unbiased, transparent scoring. |
| **🔍 Taxonomy-Driven Skill Extraction** | Recognizes 150+ technical skills across 9 categories with lookaround regex boundaries and extensive alias normalization (`k8s` &rarr; `Kubernetes`, `js` &rarr; `JavaScript`, `scikit learn` &rarr; `Scikit-learn`). |
| **📊 ATS Resume Quality Rubric (0–100)** | Evaluates section completeness (30 pts), quantifiable impact metrics (25 pts), technical skill breadth (25 pts), and formatting/readability (20 pts). |
| **⚖️ Dynamic Strengths & Gap Analysis** | Pinpoints exact matching vs missing skills and generates customized candidate strengths and weakness advisories based on actual extracted data. |
| **📥 One-Click Executive PDF Reports** | Generates professional vector PDF analysis reports in memory using `reportlab` with score summaries, skill matrices, and action plans. |
| **✨ Optional LLM Executive Advisory** | Seamless fallback to deterministic NLP rules when offline, with optional OpenAI GPT integration enabled via `OPENAI_API_KEY`. |
| **🔒 Enterprise Privacy Standard** | All resume processing occurs strictly in memory without persistent file or database retention. |

---

## 🖥 Visual Dashboard & User Experience

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  🎯 ResuMatch AI — Compatibility Results Dashboard                                     │
├───────────────────────────────────────────┬────────────────────────────────────────────┤
│  OVERALL COMPATIBILITY GAUGE              │  TRI-FACTOR SCORE BREAKDOWN                │
│                                           │                                            │
│                 82.4%                     │  • Skill Alignment (50%):       88.0% [✓]  │
│          [ Exceptional Match ]            │  • Semantic Match (30%):        79.2% [✓]  │
│                                           │  • Keyword Overlap (20%):       76.5% [✓]  │
├───────────────────────────────────────────┴────────────────────────────────────────────┤
│  SKILLS ALIGNMENT MATRIX                                                               │
│  ✓ Matched:  [Python] [PyTorch] [FastAPI] [Docker] [PostgreSQL] [Git] [AWS]           │
│  ✗ Missing:  [Kubernetes] [Redis] [MLflow]                                            │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  CANDIDATE STRENGTHS & GAP ANALYSIS                                                    │
│  + Strong technical alignment with core machine learning and backend qualifications.   │
│  + Quantifiable metrics detected in 4+ project/work achievements (e.g. 45%, 2M+ users) │
│  - Missing secondary infrastructure tool: Kubernetes.                                 │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  💡 ACTIONABLE IMPROVEMENT PLAN                                                        │
│  1. Highlight hands-on experience with Kubernetes and container orchestration.         │
│  2. Frame bullet points with the Google XYZ formula: Accomplished [X], by doing [Z].   │
│  [ 📄 Download Official PDF Report ]                                                   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🏗 System Architecture

```mermaid
flowchart TD
    A[User Resume\nPDF / DOCX / Text] --> B[Document Parser & Cleaner\nutils/resume_parser.py]
    B --> C[Section Segmenter & Entity Extractor\nName, Email, Phone, Links, Sections]
    
    D[Target Job Description\nRaw Text] --> E[Job Parser & Requirement Splitter\nutils/job_parser.py]
    E --> F[Required vs Preferred Qualifications]
    
    C --> G[Skill Taxonomy Engine\nutils/skill_extractor.py]
    F --> G
    
    C --> H[Dense Vector Encoder\nmodels/embeddings.py\nall-MiniLM-L6-v2]
    F --> H
    
    C --> I[TF-IDF N-Gram Vectorizer\nutils/similarity.py]
    F --> I
    
    G --> J[Tri-Factor Scoring Engine\nutils/scoring.py]
    H --> J
    I --> J
    
    J --> K[Gap Analysis & Recommendation Engine\nutils/recommendations.py]
    
    K --> L[Interactive Streamlit Dashboard\napp.py + assets/styles.css]
    K --> M[Executive PDF Report Compiler\nutils/report_generator.py]
```

---

## 🎛 Tri-Factor Matching Algorithm

The platform implements a transparent, modular scoring formula:

$$\text{Overall Match Score} = \left(0.50 \times \text{Skill Match}\right) + \left(0.30 \times \text{Semantic Sim}\right) + \left(0.20 \times \text{Keyword Sim}\right)$$

### 1. Skill Match Score (50% Weight)
$$\text{Skill Score} = \min\left(100, \left(\frac{|\text{Resume Skills} \cap \text{Required Job Skills}|}{|\text{Required Job Skills}|} \times 100\right) + \text{Preferred Bonus}\right)$$

### 2. Dense Semantic Similarity (30% Weight)
Using the pretrained `all-MiniLM-L6-v2` transformer model (384 dimensions), contextual representations $\vec{u}$ and $\vec{v}$ are generated and evaluated via Cosine Similarity:
$$\text{Semantic Similarity} = \frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\| \|\vec{v}\|} \times 100$$

### 3. Keyword TF-IDF Similarity (20% Weight)
Extracts unigrams and bigrams with sublinear term frequency scaling and inverse document frequency:
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

---

## 📁 Project Directory Structure

```text
ai-resume-analyzer/
│
├── app.py                          # Main Streamlit web application & multi-page router
├── requirements.txt                # Production dependencies
├── README.md                       # Project documentation & portfolio guide
├── .env.example                    # Sample environment configuration (optional LLM keys)
├── .gitignore                      # Git ignore file
│
├── data/
│   ├── skills.json                 # Comprehensive skill taxonomy & alias mapping (9 categories)
│   └── sample_data.py              # Sample resumes & job descriptions for 1-click testing
│
├── models/
│   ├── __init__.py
│   └── embeddings.py               # Pretrained SentenceTransformer (all-MiniLM-L6-v2) & TF-IDF fallback
│
├── utils/
│   ├── __init__.py
│   ├── text_processor.py           # Text cleaning, normalization, tokenization, metrics detection
│   ├── resume_parser.py            # PDF & DOCX extraction, contact & section parser
│   ├── job_parser.py               # Job description analysis, mandatory/preferred skill segmentation
│   ├── skill_extractor.py          # Category-aware skill extractor with regex boundary & alias mapping
│   ├── similarity.py               # TF-IDF cosine similarity & embedding cosine similarity
│   ├── scoring.py                  # Weighted scoring engine & Resume Quality Score (0-100)
│   ├── recommendations.py          # Gap-driven recommendation generator (rule-based + optional LLM)
│   └── report_generator.py         # PDF report generator with ReportLab
│
├── assets/
│   └── styles.css                  # Modern glassmorphism CSS, custom cards, gauges, glowing accents
│
└── tests/
    ├── __init__.py
    ├── test_parser.py              # Tests for document extraction & section parsing
    ├── test_skill_extractor.py     # Tests for skill extraction & alias normalization
    ├── test_similarity.py          # Tests for TF-IDF & semantic similarity
    ├── test_scoring.py             # Tests for matching & resume quality scores
    └── test_report_generator.py    # Tests for PDF report generation
```

---

## ⚡ Quick Start & Installation

### 1. Prerequisites
- **Python 3.9+** (Tested on Python 3.10, 3.11, 3.12, 3.14)
- **Git**

### 2. Clone the Repository
```bash
git clone https://github.com/mangalliharish/ai-resume-analyzer-job-matching.git
cd ai-resume-analyzer-job-matching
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

### 5. (Optional) Configure OpenAI API Key
For AI-generated natural language career coaching recommendations, copy `.env.example` to `.env`:
```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```
Add your key inside `.env`:
```env
OPENAI_API_KEY=sk-your-openai-api-key
OPENAI_MODEL=gpt-3.5-turbo
```
*(Note: If left blank, the app will automatically use its built-in rule-based NLP coaching engine without errors.)*

### 6. Run the Application
```bash
python -m streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 🧪 Running Unit Tests

Execute the automated test suite with `pytest`:
```bash
pytest tests/ -v
```

### Test Suite Coverage:
- `tests/test_parser.py`: PDF/DOCX stream extraction, name heuristics, section regex segmentation.
- `tests/test_skill_extractor.py`: Taxonomy grouping, alias normalization, token boundary lookarounds.
- `tests/test_similarity.py`: TF-IDF cosine similarity, embedding vector distance, Jaccard overlap.
- `tests/test_scoring.py`: Weighted compatibility formula, edge cases, ATS quality score rubrics.
- `tests/test_report_generator.py`: PDF document compilation and byte stream validation.

---

## 🛠 Customizing the Skill Dictionary

To add new domain-specific technologies, edit [`data/skills.json`](data/skills.json):

```json
{
  "categories": {
    "Cloud & DevOps": [
      "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform"
    ]
  },
  "aliases": {
    "k8s": "Kubernetes",
    "tf": "Terraform"
  }
}
```

---

## 💼 Resume & Interview Talking Points

| Domain | Technical Highlights |
|---|---|
| **NLP & Preprocessing** | Unicode normalization, boundary lookarounds (`(?<![a-zA-Z0-9])`), n-gram tokenization, English stopword removal. |
| **Transformer Embeddings** | Integrated HuggingFace `sentence-transformers/all-MiniLM-L6-v2` for 384-dimensional dense semantic vectors with memory caching. |
| **Information Retrieval** | TF-IDF sparse matrix computation combined with dense vector cosine similarity. |
| **Document Processing** | Binary byte stream extraction (`pdfplumber`, `pypdf`, `python-docx`) and in-memory PDF rendering with `reportlab`. |
| **Full-Stack ML** | Modern reactive Streamlit architecture, Plotly data visualizations, custom glassmorphism design system. |

---

## 🚀 Deployment Guide

### Deploying to Streamlit Community Cloud
1. Fork or push this repository to your GitHub account.
2. Visit [share.streamlit.io](https://share.streamlit.io).
3. Connect your repository and select `app.py` as the main entrypoint.
4. (Optional) Add your `OPENAI_API_KEY` under **Advanced Settings &rarr; Secrets**.
5. Click **Deploy!**

---

## 👨‍💻 Author & Connect

**Harish Mangalli**
- **GitHub:** [@mangalliharish](https://github.com/mangalliharish)
- **Project Repository:** [ai-resume-analyzer-job-matching](https://github.com/mangalliharish/ai-resume-analyzer-job-matching)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
