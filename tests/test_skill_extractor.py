"""
Unit tests for SkillExtractor taxonomy and alias normalization.
"""

import pytest
from utils.skill_extractor import SkillExtractor

@pytest.fixture
def extractor():
    return SkillExtractor()

def test_canonical_skill_extraction(extractor):
    text = "Experienced in Python, PyTorch, Docker, and PostgreSQL databases."
    res = extractor.extract_skills(text)
    
    assert "Python" in res["skills"]
    assert "PyTorch" in res["skills"]
    assert "Docker" in res["skills"]
    assert "PostgreSQL" in res["skills"]
    assert res["skill_count"] >= 4

def test_alias_normalization(extractor):
    text = "Strong background in k8s, js, scikit learn, postgres, and genai with llms."
    res = extractor.extract_skills(text)
    
    # Aliases should map to canonical names
    assert "Kubernetes" in res["skills"]
    assert "JavaScript" in res["skills"]
    assert "Scikit-learn" in res["skills"]
    assert "PostgreSQL" in res["skills"]
    assert "Generative AI" in res["skills"]
    assert "LLM" in res["skills"]

def test_case_insensitivity_and_boundary(extractor):
    text = "We need a candidate with PYTHON, c++, and GO programming skills."
    res = extractor.extract_skills(text)
    
    assert "Python" in res["skills"]
    assert "C++" in res["skills"]
    assert "Go" in res["skills"]

def test_category_grouping(extractor):
    text = "Skilled in Python, Pandas, AWS, Docker, React, and MongoDB."
    res = extractor.extract_skills(text)
    
    assert "Python" in res["by_category"]["Programming Languages"]
    assert "Pandas" in res["by_category"]["Data Science"]
    assert "AWS" in res["by_category"]["Cloud & DevOps"]
    assert "React" in res["by_category"]["Frameworks & Web"]
    assert "MongoDB" in res["by_category"]["Databases"]

def test_empty_text_handling(extractor):
    res = extractor.extract_skills("")
    assert res["skills"] == []
    assert res["skill_count"] == 0
