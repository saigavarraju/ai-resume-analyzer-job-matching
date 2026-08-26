"""
Unit tests for PDF report generation using ReportLab.
"""

import pytest
from utils.report_generator import generate_pdf_report

def test_generate_pdf_report():
    candidate_name = "Alexander Chen"
    contact_info = {
        "email": "alexander.chen@email.com",
        "phone": "+1 (555) 234-5678",
        "linkedin": "linkedin.com/in/alexanderchen-ai",
        "github": "github.com/alexchen-ml"
    }
    compatibility_data = {
        "overall_match_score": 85.0,
        "skill_match_score": 90.0,
        "semantic_sim_score": 82.0,
        "keyword_sim_score": 78.0,
        "matched_skills": ["Python", "PyTorch", "Docker", "AWS"],
        "missing_skills": ["Kubernetes"],
        "match_tier": "Exceptional Match"
    }
    quality_data = {
        "total_quality_score": 88
    }
    strengths_weaknesses = {
        "strengths": ["Strong technical alignment with key requirements: **Python, PyTorch**."],
        "weaknesses": ["Missing core mandatory qualification: **Kubernetes**."]
    }
    recommendations_data = {
        "rule_based_recommendations": [
            "Prioritize adding hands-on experience with **Kubernetes**.",
            "Quantify achievements with the Google XYZ formula."
        ],
        "llm_recommendations": None
    }
    
    pdf_bytes = generate_pdf_report(
        candidate_name=candidate_name,
        contact_info=contact_info,
        compatibility_data=compatibility_data,
        quality_data=quality_data,
        strengths_weaknesses=strengths_weaknesses,
        recommendations_data=recommendations_data,
        job_title="Senior Machine Learning Engineer"
    )
    
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    # PDF magic header
    assert pdf_bytes.startswith(b"%PDF")
