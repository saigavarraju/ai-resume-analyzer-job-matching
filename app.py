"""
AI Resume Analyzer & Job Matching Web Application
Main Streamlit Application File.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from dotenv import load_dotenv

# Load local environment variables if available
load_dotenv()

# Internal module imports
from utils.resume_parser import ResumeParser
from utils.job_parser import JobParser
from utils.skill_extractor import SkillExtractor
from utils.text_processor import get_text_statistics, clean_text
from utils.scoring import calculate_compatibility_score, calculate_resume_quality_score
from utils.recommendations import generate_strengths_and_weaknesses, generate_actionable_recommendations
from utils.report_generator import generate_pdf_report
from models.embeddings import is_transformer_available, get_sentence_transformer
from data.sample_data import SAMPLE_RESUMES, SAMPLE_JOB_DESCRIPTIONS

# Streamlit Page Configuration
st.set_page_config(
    page_title="AI Resume Analyzer & Job Matching",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "assets", "styles.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Cache Skill Extractor
@st.cache_resource
def get_cached_skill_extractor():
    return SkillExtractor()

skill_extractor = get_cached_skill_extractor()
job_parser = JobParser(skill_extractor=skill_extractor)

# Initialize Session State
if "resume_text" not in st.session_state:
    st.session_state["resume_text"] = ""
if "resume_filename" not in st.session_state:
    st.session_state["resume_filename"] = ""
if "parsed_resume" not in st.session_state:
    st.session_state["parsed_resume"] = None
if "resume_skills_data" not in st.session_state:
    st.session_state["resume_skills_data"] = None
if "job_text" not in st.session_state:
    st.session_state["job_text"] = ""
if "job_title" not in st.session_state:
    st.session_state["job_title"] = "Target Job Role"
if "analysis_results" not in st.session_state:
    st.session_state["analysis_results"] = None

# Sidebar Navigation
with st.sidebar:
    st.markdown("### 🎯 ResuMatch AI")
    st.markdown("---")
    
    page = st.radio(
        "Navigation Menu",
        ["🏠 Home & Overview", "📄 Resume Analyzer", "⚡ Job Matcher & Dashboard"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("#### 🧠 AI Model Engine")
    
    # Check Transformer status
    with st.spinner("Checking Sentence Transformers..."):
        transformer_ready = is_transformer_available()
        
    if transformer_ready:
        st.success("✓ `all-MiniLM-L6-v2` Active", icon="🤖")
    else:
        st.info("ℹ TF-IDF Embedding Mode", icon="⚡")
        
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key and len(openai_key.strip()) > 5:
        st.success("✓ LLM Advisory Enabled", icon="✨")
    else:
        st.caption("✨ LLM Advisory: Rule-based (Add `OPENAI_API_KEY` for GPT)")
        
    st.markdown("---")
    st.markdown(
        """
        <div class="privacy-badge">
            <span>🔒</span> <b>Privacy Guarantee:</b> Your uploaded files are analyzed in-memory and never permanently stored.
        </div>
        """,
        unsafe_allow_html=True
    )

# Helper function to plot gauge
def create_gauge_chart(score: float, title: str = "Overall Match Score", color: str = "#2563eb"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={'suffix': "%", 'font': {'size': 38, 'color': "#f8fafc", 'family': "Inter"}},
        title={'text': title, 'font': {'size': 16, 'color': "#94a3b8", 'family': "Inter"}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': color, 'thickness': 0.28},
            'bgcolor': "rgba(30, 41, 59, 0.4)",
            'borderwidth': 1,
            'bordercolor': "rgba(255, 255, 255, 0.1)",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.1)'},
                {'range': [50, 75], 'color': 'rgba(245, 158, 11, 0.1)'},
                {'range': [75, 100], 'color': 'rgba(16, 185, 129, 0.1)'}
            ],
            'threshold': {
                'line': {'color': "#ffffff", 'width': 3},
                'thickness': 0.8,
                'value': score
            }
        }
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "#f8fafc", 'family': "Inter"}
    )
    return fig


# -------------------------------------------------------------
# PAGE 1: HOME & OVERVIEW
# -------------------------------------------------------------
if page == "🏠 Home & Overview":
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-title">AI Resume Analyzer & Job Matching Platform</div>
            <div class="hero-subtitle">
                Harness state-of-the-art NLP, Sentence Transformers (<code>all-MiniLM-L6-v2</code>), and TF-IDF to score candidate-job compatibility, unearth critical skill gaps, evaluate resume quality, and generate actionable optimization reports.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="feature-box">
                <h4>📄 Multi-Format Resume Parser</h4>
                <p style="color: #94a3b8; font-size: 0.9rem;">
                    Extracts structured data from PDF, DOCX, or raw text. Automatically detects contact info, experience, education, and projects.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            """
            <div class="feature-box">
                <h4>🧠 Tri-Factor Matching Engine</h4>
                <p style="color: #94a3b8; font-size: 0.9rem;">
                    Combines 50% Skill Alignment, 30% Dense Semantic Vectors, and 20% TF-IDF Keyword Cosine Similarity for transparent scoring.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            """
            <div class="feature-box">
                <h4>📊 Gap Analysis & PDF Export</h4>
                <p style="color: #94a3b8; font-size: 0.9rem;">
                    Identifies missing mandatory skills, highlights candidate strengths, evaluates ATS metrics, and exports professional PDF reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### ⚡ Quick Start Options")
    c1, c2 = st.columns(2)
    with c1:
        st.info("💡 **Step 1:** Upload your resume or choose one of our industry sample resumes in the **Resume Analyzer**.")
    with c2:
        st.info("🎯 **Step 2:** Paste a target job description and get real-time compatibility metrics in the **Job Matcher**.")

    st.markdown("### 🛠 Architecture & Tech Stack")
    st.markdown(
        """
        - **Frontend UI:** Streamlit & Custom Glassmorphic CSS with Plotly data visualizations.
        - **Natural Language Processing:** Regular expression token boundary matching, NLTK-style stopword filtering, n-gram vectorization.
        - **Dense Semantic Embeddings:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2` generating 384-dimensional dense semantic vectors.
        - **Machine Learning / Similarity:** Scikit-Learn `TfidfVectorizer` and Cosine Similarity.
        - **Document Processing:** `pdfplumber`, `pypdf`, and `python-docx`.
        - **Report Generation:** `reportlab` compiled vector PDF documents.
        """
    )


# -------------------------------------------------------------
# PAGE 2: RESUME ANALYZER
# -------------------------------------------------------------
elif page == "📄 Resume Analyzer":
    st.markdown("## 📄 Resume Parser & Quality Analyzer")
    st.caption("Upload your resume in PDF or DOCX format, or test instantly with a pre-configured sample profile.")

    # Upload or Select Sample
    tab_upload, tab_sample = st.tabs(["📤 Upload Resume (PDF / DOCX)", "🎯 Choose Sample Resume"])
    
    resume_source_text = ""
    source_filename = ""
    
    with tab_upload:
        uploaded_file = st.file_uploader("Upload Resume File", type=["pdf", "docx", "txt"])
        if uploaded_file is not None:
            source_filename = uploaded_file.name
            with st.spinner("Extracting text from resume..."):
                try:
                    if uploaded_file.name.endswith(".pdf"):
                        resume_source_text = ResumeParser.extract_text_from_pdf(uploaded_file.getvalue())
                    elif uploaded_file.name.endswith(".docx"):
                        resume_source_text = ResumeParser.extract_text_from_docx(uploaded_file.getvalue())
                    else:
                        resume_source_text = clean_text(uploaded_file.getvalue().decode("utf-8", errors="ignore"))
                    st.success(f"✓ Successfully extracted text from `{uploaded_file.name}`")
                except Exception as e:
                    st.error(f"Error parsing uploaded file: {str(e)}")
                    
    with tab_sample:
        selected_sample = st.selectbox("Select a Sample Profile", list(SAMPLE_RESUMES.keys()))
        if st.button("Load Selected Sample Resume"):
            resume_source_text = SAMPLE_RESUMES[selected_sample]
            source_filename = selected_sample
            st.success(f"✓ Loaded sample profile: `{selected_sample}`")

    # If text was obtained, store in session_state
    if resume_source_text:
        st.session_state["resume_text"] = resume_source_text
        st.session_state["resume_filename"] = source_filename
        st.session_state["parsed_resume"] = ResumeParser.parse_resume(resume_source_text)
        st.session_state["resume_skills_data"] = skill_extractor.extract_skills(resume_source_text)

    # Display Analysis if Resume is loaded
    if st.session_state["parsed_resume"]:
        parsed = st.session_state["parsed_resume"]
        skills_data = st.session_state["resume_skills_data"]
        raw_text = st.session_state["resume_text"]
        contact = parsed["contact"]
        sections = parsed["sections"]
        
        # Calculate Resume Quality Score
        quality_result = calculate_resume_quality_score(
            resume_text=raw_text,
            contact_info=contact,
            sections=sections,
            detected_skills=skills_data["skills"]
        )
        
        st.markdown("---")
        st.markdown("### 👤 Candidate Overview & Contact Details")
        
        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
        with col_c1:
            st.metric("Name", contact.get("name", "Not detected"))
        with col_c2:
            st.metric("Email", contact.get("email", "Not detected"))
        with col_c3:
            st.metric("Phone", contact.get("phone", "Not detected"))
        with col_c4:
            st.metric("LinkedIn / GitHub", "Detected" if (contact.get("linkedin") != "Not detected" or contact.get("github") != "Not detected") else "Not detected")

        # Stats Cards
        st.markdown("### 📊 Resume Statistics & Section Detection")
        stats = get_text_statistics(raw_text)
        
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Word Count</div>
                    <div class="metric-value">{stats['word_count']}</div>
                    <div class="metric-subtext">~{stats['reading_time_min']} min read</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with s2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Detected Skills</div>
                    <div class="metric-value">{skills_data['skill_count']}</div>
                    <div class="metric-subtext">Across {len([c for c, count in skills_data['category_counts'].items() if count > 0])} categories</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with s3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Impact Metrics</div>
                    <div class="metric-value">{stats['quantifiable_metrics_count']}</div>
                    <div class="metric-subtext">Quantified numbers / %</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with s4:
            q_score = quality_result["total_quality_score"]
            q_color = "#10b981" if q_score >= 75 else "#3b82f6" if q_score >= 60 else "#f59e0b"
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Resume Quality</div>
                    <div class="metric-value" style="color: {q_color};">{q_score}/100</div>
                    <div class="metric-subtext">ATS Structure Rubric</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Quality Score Detailed Breakdown
        with st.expander("🔍 View Resume Quality Score Breakdown & Rubric", expanded=False):
            st.markdown("#### Quality Score Components")
            for key, item in quality_result["breakdown"].items():
                col_b1, col_b2 = st.columns([3, 1])
                with col_b1:
                    st.write(f"**{item['label']}**")
                    st.progress(item["score"] / item["max"])
                with col_b2:
                    st.write(f"`{item['score']} / {item['max']} pts`")
                    
            st.markdown("#### Recommendations for Structure Improvement:")
            for note in quality_result["feedback_notes"]:
                st.markdown(f"- {note}")

        # Detected Skills by Category
        st.markdown("### 🛠 Extracted Technical Skills Taxonomy")
        for category, cat_skills in skills_data["by_category"].items():
            if cat_skills:
                st.markdown(f"**{category}** ({len(cat_skills)}):")
                pills_html = " ".join([f'<span class="skill-pill skill-pill-neutral">{s}</span>' for s in cat_skills])
                st.markdown(pills_html, unsafe_allow_html=True)
                st.markdown("<div style='margin-bottom: 8px;'></div>", unsafe_allow_html=True)

        # Section Preview Accordion
        with st.expander("📄 View Parsed Resume Text & Segmented Sections", expanded=False):
            sec_tabs = st.tabs(["Full Text", "Education", "Experience", "Projects", "Skills Section"])
            with sec_tabs[0]:
                st.text_area("Cleaned Resume Text", raw_text, height=250)
            with sec_tabs[1]:
                st.write(sections.get("education", "Not detected"))
            with sec_tabs[2]:
                st.write(sections.get("experience", "Not detected"))
            with sec_tabs[3]:
                st.write(sections.get("projects", "Not detected"))
            with sec_tabs[4]:
                st.write(sections.get("skills", "Not detected"))
    else:
        st.info("👆 Please upload a resume or select a sample resume above to view the analysis.")


# -------------------------------------------------------------
# PAGE 3: JOB MATCHER & DASHBOARD
# -------------------------------------------------------------
elif page == "⚡ Job Matcher & Dashboard":
    st.markdown("## ⚡ AI Job Matcher & Compatibility Dashboard")
    st.caption("Match your resume against any target Job Description using NLP Skill Extraction, Dense Embeddings, and TF-IDF Cosine Similarity.")

    # Check if resume is loaded
    if not st.session_state["resume_text"]:
        st.warning("⚠️ No resume loaded yet. Please upload a resume below or load a sample resume first.")
        uploaded_resume_inline = st.file_uploader("Upload Resume (PDF/DOCX)", type=["pdf", "docx", "txt"], key="inline_resume")
        if uploaded_resume_inline:
            if uploaded_resume_inline.name.endswith(".pdf"):
                st.session_state["resume_text"] = ResumeParser.extract_text_from_pdf(uploaded_resume_inline.getvalue())
            elif uploaded_resume_inline.name.endswith(".docx"):
                st.session_state["resume_text"] = ResumeParser.extract_text_from_docx(uploaded_resume_inline.getvalue())
            else:
                st.session_state["resume_text"] = clean_text(uploaded_resume_inline.getvalue().decode("utf-8", errors="ignore"))
            st.session_state["resume_filename"] = uploaded_resume_inline.name
            st.session_state["parsed_resume"] = ResumeParser.parse_resume(st.session_state["resume_text"])
            st.session_state["resume_skills_data"] = skill_extractor.extract_skills(st.session_state["resume_text"])
            st.rerun()
            
        st.markdown("**Or load a sample resume:**")
        samp_col1, samp_col2, samp_col3 = st.columns(3)
        with samp_col1:
            if st.button("Load AI/ML Engineer Resume"):
                st.session_state["resume_text"] = SAMPLE_RESUMES["AI & ML Engineer Resume"]
                st.session_state["resume_filename"] = "AI & ML Engineer"
                st.session_state["parsed_resume"] = ResumeParser.parse_resume(st.session_state["resume_text"])
                st.session_state["resume_skills_data"] = skill_extractor.extract_skills(st.session_state["resume_text"])
                st.rerun()
        with samp_col2:
            if st.button("Load Full-Stack Dev Resume"):
                st.session_state["resume_text"] = SAMPLE_RESUMES["Full-Stack Web Developer Resume"]
                st.session_state["resume_filename"] = "Full-Stack Developer"
                st.session_state["parsed_resume"] = ResumeParser.parse_resume(st.session_state["resume_text"])
                st.session_state["resume_skills_data"] = skill_extractor.extract_skills(st.session_state["resume_text"])
                st.rerun()
        with samp_col3:
            if st.button("Load Data Scientist Resume"):
                st.session_state["resume_text"] = SAMPLE_RESUMES["Data Scientist & Analyst Resume"]
                st.session_state["resume_filename"] = "Data Scientist"
                st.session_state["parsed_resume"] = ResumeParser.parse_resume(st.session_state["resume_text"])
                st.session_state["resume_skills_data"] = skill_extractor.extract_skills(st.session_state["resume_text"])
                st.rerun()
        st.stop()

    st.success(f"✓ Active Resume: **{st.session_state.get('resume_filename', 'Uploaded Resume')}** ({st.session_state['resume_skills_data']['skill_count']} skills detected)")

    # Job Description Input Section
    st.markdown("### 📋 Target Job Description")
    
    job_tab1, job_tab2 = st.tabs(["📝 Paste Custom Job Description", "🎯 Select Sample Job Description"])
    
    job_text_input = ""
    with job_tab1:
        job_text_input = st.text_area(
            "Paste the complete Job Description text here:",
            height=200,
            placeholder="Paste job title, requirements, responsibilities, and qualifications..."
        )
        job_role_title = st.text_input("Job Role Title (Optional)", value="Target Position")
        
    with job_tab2:
        selected_job_sample = st.selectbox("Choose a Sample Job Posting", list(SAMPLE_JOB_DESCRIPTIONS.keys()))
        if st.button("Use Sample Job Description"):
            job_text_input = SAMPLE_JOB_DESCRIPTIONS[selected_job_sample]
            job_role_title = selected_job_sample
            st.session_state["job_text"] = job_text_input
            st.session_state["job_title"] = job_role_title
            
    if job_text_input:
        st.session_state["job_text"] = job_text_input
        st.session_state["job_title"] = job_role_title

    # Custom Weights Configuration Expander
    with st.expander("⚙️ Customize Matching Weights (Advanced)", expanded=False):
        c_w1, c_w2, c_w3 = st.columns(3)
        with c_w1:
            skill_w = st.slider("Skill Match Weight", min_value=0.0, max_value=1.0, value=0.50, step=0.05)
        with c_w2:
            sem_w = st.slider("Semantic Similarity Weight", min_value=0.0, max_value=1.0, value=0.30, step=0.05)
        with c_w3:
            kw_w = st.slider("Keyword Similarity Weight", min_value=0.0, max_value=1.0, value=0.20, step=0.05)
            
        total_w = skill_w + sem_w + kw_w
        if abs(total_w - 1.0) > 0.01:
            st.warning(f"Note: Total weight equals {total_w:.2f} (Weights will be normalized to sum to 100%).")
            # Normalize
            skill_w = skill_w / total_w
            sem_w = sem_w / total_w
            kw_w = kw_w / total_w

    custom_weights = {"skill_weight": skill_w, "semantic_weight": sem_w, "keyword_weight": kw_w}

    # Action Button: Run Analysis
    if st.button("🚀 Analyze Resume & Match Job", type="primary", use_container_width=True):
        if not st.session_state["job_text"].strip():
            st.error("Please paste or select a job description first.")
        else:
            with st.spinner("Analyzing semantics, extracting skills, and calculating match scores..."):
                parsed_job = job_parser.parse_job_description(st.session_state["job_text"])
                resume_text = st.session_state["resume_text"]
                resume_skills = st.session_state["resume_skills_data"]["skills"]
                
                # Compatibility calculation
                compatibility = calculate_compatibility_score(
                    resume_text=resume_text,
                    job_text=st.session_state["job_text"],
                    resume_skills=resume_skills,
                    job_skills_data=parsed_job["skills"],
                    weights=custom_weights
                )
                
                # Quality calculation
                quality = calculate_resume_quality_score(
                    resume_text=resume_text,
                    contact_info=st.session_state["parsed_resume"]["contact"],
                    sections=st.session_state["parsed_resume"]["sections"],
                    detected_skills=resume_skills
                )
                
                # Strengths and Weaknesses
                strengths_weaknesses = generate_strengths_and_weaknesses(
                    resume_data=st.session_state["parsed_resume"],
                    job_data=parsed_job,
                    compatibility_data=compatibility,
                    quality_data=quality
                )
                
                # Recommendations
                recommendations = generate_actionable_recommendations(
                    resume_data=st.session_state["parsed_resume"],
                    job_data=parsed_job,
                    compatibility_data=compatibility,
                    quality_data=quality,
                    use_llm=True
                )
                
                st.session_state["analysis_results"] = {
                    "parsed_job": parsed_job,
                    "compatibility": compatibility,
                    "quality": quality,
                    "strengths_weaknesses": strengths_weaknesses,
                    "recommendations": recommendations,
                    "job_title": st.session_state.get("job_title", "Target Job")
                }

    # Display Results Dashboard
    if st.session_state["analysis_results"]:
        results = st.session_state["analysis_results"]
        compat = results["compatibility"]
        quality = results["quality"]
        parsed_job = results["parsed_job"]
        sw = results["strengths_weaknesses"]
        recs = results["recommendations"]
        
        st.markdown("---")
        st.markdown("## 📊 Compatibility Results Dashboard")
        
        # Top Row: Gauge & Score Cards
        gauge_col, metrics_col = st.columns([1.2, 2])
        
        with gauge_col:
            st.plotly_chart(
                create_gauge_chart(
                    score=compat["overall_match_score"],
                    title="Overall Match Score",
                    color=compat["tier_color"]
                ),
                use_container_width=True
            )
            st.markdown(
                f"""
                <div style="text-align: center; margin-top: -15px;">
                    <span style="font-size: 1.1rem; font-weight: 700; color: {compat['tier_color']};">
                        Verdict: {compat['match_tier']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )

        with metrics_col:
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Skill Alignment</div>
                        <div class="metric-value" style="color: #34d399;">{compat['skill_match_score']}%</div>
                        <div class="metric-subtext">Weight: {compat['weights']['skill']}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with m2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Semantic Match</div>
                        <div class="metric-value" style="color: #60a5fa;">{compat['semantic_sim_score']}%</div>
                        <div class="metric-subtext">Weight: {compat['weights']['semantic']}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with m3:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Keyword Overlap</div>
                        <div class="metric-value" style="color: #a78bfa;">{compat['keyword_sim_score']}%</div>
                        <div class="metric-subtext">Weight: {compat['weights']['keyword']}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
            st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div style="background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; padding: 12px 16px; font-size: 0.9rem; color: #cbd5e1;">
                    🎯 <b>Formula:</b> Overall Score = (<b>{compat['weights']['skill']}%</b> × Skill Match) + (<b>{compat['weights']['semantic']}%</b> × Semantic) + (<b>{compat['weights']['keyword']}%</b> × Keyword)
                </div>
                """,
                unsafe_allow_html=True
            )

        # Matched vs Missing Skills Matrix
        st.markdown("### 🎯 Skills Alignment Matrix")
        sk_col1, sk_col2 = st.columns(2)
        
        with sk_col1:
            st.markdown(f"#### ✓ Matched Skills ({len(compat['matched_skills'])})")
            if compat["matched_skills"]:
                matched_html = " ".join([f'<span class="skill-pill skill-pill-matched">✓ {s}</span>' for s in compat["matched_skills"]])
                st.markdown(matched_html, unsafe_allow_html=True)
            else:
                st.write("No matching skills detected between resume and job.")
                
        with sk_col2:
            st.markdown(f"#### ✗ Missing Skills ({len(compat['missing_skills'])})")
            if compat["missing_skills"]:
                missing_html = " ".join([f'<span class="skill-pill skill-pill-missing">✗ {s}</span>' for s in compat["missing_skills"]])
                st.markdown(missing_html, unsafe_allow_html=True)
            else:
                st.success("🎉 Great job! All target job skills are covered in your resume.")

        # Interactive Skill Comparison Visualization
        st.markdown("### 📈 Visual Skill Category Breakdown")
        
        # Build category comparison dataframe
        categories = list(skill_extractor.categories.keys())
        resume_cat_counts = st.session_state["resume_skills_data"]["category_counts"]
        job_cat_counts = parsed_job["skills"]["by_category"]
        
        chart_data = []
        for cat in categories:
            res_count = resume_cat_counts.get(cat, 0)
            job_count = len(job_cat_counts.get(cat, []))
            if res_count > 0 or job_count > 0:
                chart_data.append({
                    "Category": cat,
                    "Resume Skills": res_count,
                    "Job Required Skills": job_count
                })
                
        if chart_data:
            df_chart = pd.DataFrame(chart_data)
            fig_bar = go.Figure(data=[
                go.Bar(name='In Your Resume', x=df_chart['Category'], y=df_chart['Resume Skills'], marker_color='#3b82f6'),
                go.Bar(name='Target Job Demand', x=df_chart['Category'], y=df_chart['Job Required Skills'], marker_color='#f43f5e')
            ])
            fig_bar.update_layout(
                barmode='group',
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(30, 41, 59, 0.2)",
                font=dict(color="#f8fafc", family="Inter"),
                margin=dict(l=20, r=20, t=30, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Strengths & Weaknesses
        st.markdown("### ⚖️ Strengths & Gap Analysis")
        str_col, weak_col = st.columns(2)
        
        with str_col:
            st.markdown("#### 💪 Key Strengths")
            for s in sw["strengths"]:
                st.markdown(f'<div class="strength-card">✓ {s}</div>', unsafe_allow_html=True)
                
        with weak_col:
            st.markdown("#### ⚠️ Potential Gaps")
            for w in sw["weaknesses"]:
                st.markdown(f'<div class="weakness-card">! {w}</div>', unsafe_allow_html=True)

        # Actionable Recommendations
        st.markdown("### 💡 Actionable Improvement Plan")
        for rec in recs["rule_based_recommendations"]:
            st.markdown(f'<div class="recommendation-card">{rec}</div>', unsafe_allow_html=True)
            
        if recs.get("llm_recommendations"):
            st.markdown("#### ✨ AI Executive Coach Advisory (LLM Generated)")
            st.info(recs["llm_recommendations"])

        # PDF Download Section
        st.markdown("---")
        st.markdown("### 📥 Download Official Analysis Report")
        st.caption("Generate a formatted PDF report with score summaries, skill matrices, and recommendations.")
        
        cand_name = st.session_state["parsed_resume"]["contact"].get("name", "Candidate")
        if cand_name == "Not detected":
            cand_name = "Candidate Profile"
            
        pdf_bytes = generate_pdf_report(
            candidate_name=cand_name,
            contact_info=st.session_state["parsed_resume"]["contact"],
            compatibility_data=compat,
            quality_data=quality,
            strengths_weaknesses=sw,
            recommendations_data=recs,
            job_title=results.get("job_title", "Target Position")
        )
        
        st.download_button(
            label="📄 Download Analysis Report (PDF)",
            data=pdf_bytes,
            file_name=f"Resume_Job_Match_Report_{cand_name.replace(' ', '_')}.pdf",
            mime="application/pdf",
            type="primary"
        )
