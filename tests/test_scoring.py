"""
Unit tests for compatibility scoring and resume quality score rubrics.
"""

import pytest
from utils.scoring import calculate_compatibility_score, calculate_resume_quality_score

def test_compatibility_scoring_weighted():
    resume_text = "Software Engineer with Python, FastAPI, Docker, and PostgreSQL experience."
    job_text = "Looking for a Python Backend Engineer with FastAPI, Docker, and PostgreSQL."
    resume_skills = ["Python", "FastAPI", "Docker", "PostgreSQL"]
    job_skills_data = {
        "all_skills": ["Python", "FastAPI", "Docker", "PostgreSQL", "AWS"],
        "required_skills": ["Python", "FastAPI", "Docker", "PostgreSQL"],
        "preferred_skills": ["AWS"]
    }
    
    result = calculate_compatibility_score(
        resume_text=resume_text,
        job_text=job_text,
        resume_skills=resume_skills,
        job_skills_data=job_skills_data
    )
    
    assert result["overall_match_score"] > 70.0
    assert "Python" in result["matched_skills"]
    assert "AWS" in result["missing_skills"]
    assert result["matched_skills_count"] == 4
    assert result["missing_skills_count"] == 1
    assert result["match_tier"] in ["Exceptional Match", "Strong Match"]

def test_resume_quality_score():
    resume_text = """
    Jane Doe
    Email: jane@example.com | Phone: 555-0199 | LinkedIn: linkedin.com/in/janedoe
    EXPERIENCE:
    - Increased revenue by 35% and managed $2M in marketing spend across 500k active users.
    EDUCATION:
    - Bachelor of Science in Data Analytics
    PROJECTS:
    - Built prediction model with 92% accuracy.
    SKILLS:
    - Python, SQL, Tableau, Pandas, Scikit-learn, Docker, AWS, Git
    """
    contact = {
        "email": "jane@example.com",
        "phone": "555-0199",
        "linkedin": "linkedin.com/in/janedoe",
        "github": "Not detected"
    }
    sections = {
        "experience": "experience content",
        "education": "education content",
        "projects": "projects content",
        "skills": "skills content",
        "summary": "Not detected"
    }
    skills = ["Python", "SQL", "Tableau", "Pandas", "Scikit-learn", "Docker", "AWS", "Git"]
    
    quality = calculate_resume_quality_score(
        resume_text=resume_text,
        contact_info=contact,
        sections=sections,
        detected_skills=skills
    )
    
    assert quality["total_quality_score"] >= 70
    assert quality["breakdown"]["section_completeness"]["score"] > 0
    assert quality["breakdown"]["quantifiable_metrics"]["score"] > 0
