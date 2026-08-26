"""
Unit tests for ResumeParser and JobParser.
"""

import pytest
from utils.resume_parser import ResumeParser
from utils.job_parser import JobParser

SAMPLE_RESUME_TEXT = """
JOHN DOE
Email: john.doe@example.com | Phone: (555) 123-4567 | New York, NY
LinkedIn: linkedin.com/in/johndoe | GitHub: github.com/johndoe

PROFESSIONAL SUMMARY
Experienced Software Engineer with 4+ years of expertise in Python, FastAPI, and Docker.

WORK EXPERIENCE
Senior Developer | TechCorp, NY
2021 - Present
- Built scalable REST APIs using FastAPI and PostgreSQL, serving 1M+ users.
- Automated deployment pipelines using Docker and GitHub Actions, reducing deploy time by 40%.

EDUCATION
Bachelor of Science in Computer Science
New York University | 2017 - 2021

TECHNICAL SKILLS
Python, JavaScript, FastAPI, Docker, PostgreSQL, Git, AWS
"""

SAMPLE_JOB_TEXT = """
Job Title: Backend Python Engineer
Requirements:
- 3+ years of experience in Python and FastAPI.
- Experience with PostgreSQL and Docker.

Preferred Qualifications:
- Familiarity with AWS and Kubernetes.

Responsibilities:
- Build and maintain high-performance microservices.
"""

def test_extract_contact_info():
    contact = ResumeParser.extract_contact_info(SAMPLE_RESUME_TEXT)
    assert contact["email"] == "john.doe@example.com"
    assert contact["phone"] == "(555) 123-4567"
    assert "johndoe" in contact["linkedin"]
    assert "johndoe" in contact["github"]
    assert "John Doe" in contact["name"]

def test_segment_sections():
    sections = ResumeParser.segment_sections(SAMPLE_RESUME_TEXT)
    assert sections["education"] != "Not detected"
    assert sections["experience"] != "Not detected"
    assert sections["skills"] != "Not detected"
    assert "FastAPI" in sections["skills"]

def test_parse_resume_full():
    parsed = ResumeParser.parse_resume(SAMPLE_RESUME_TEXT)
    assert parsed["contact"]["email"] == "john.doe@example.com"
    assert "education" in parsed["detected_sections_list"]
    assert "experience" in parsed["detected_sections_list"]

def test_job_parser_requirements():
    parser = JobParser()
    job_data = parser.parse_job_description(SAMPLE_JOB_TEXT)
    
    assert len(job_data["experience_requirements"]) > 0
    assert "Python" in job_data["skills"]["all_skills"]
    assert "FastAPI" in job_data["skills"]["all_skills"]
    assert "PostgreSQL" in job_data["skills"]["all_skills"]
