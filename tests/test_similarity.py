"""
Unit tests for TF-IDF and Semantic similarity calculations.
"""

import pytest
from utils.similarity import (
    calculate_keyword_similarity,
    calculate_semantic_similarity,
    calculate_jaccard_similarity,
    extract_top_keyword_overlap
)

def test_keyword_similarity_identical():
    text = "Machine Learning Engineer with Python, PyTorch, and Docker experience."
    score = calculate_keyword_similarity(text, text)
    assert score >= 99.0

def test_keyword_similarity_different():
    text1 = "Chef cooking Italian pasta and pizza recipes."
    text2 = "Kubernetes cluster administration and DevOps CI/CD pipelines."
    score = calculate_keyword_similarity(text1, text2)
    assert score < 20.0

def test_semantic_similarity_range():
    text1 = "Senior Machine Learning Engineer designing transformer models."
    text2 = "AI Engineer specialized in deep neural networks and NLP."
    score = calculate_semantic_similarity(text1, text2)
    assert 0.0 <= score <= 100.0
    # Should have high semantic overlap
    assert score > 40.0

def test_jaccard_similarity():
    s1 = {"Python", "SQL", "Docker"}
    s2 = {"Python", "Docker", "AWS"}
    # 2 in common out of 4 union = 50%
    score = calculate_jaccard_similarity(s1, s2)
    assert pytest.approx(score, 0.1) == 50.0

def test_empty_text_similarity():
    assert calculate_keyword_similarity("", "text") == 0.0
    assert calculate_semantic_similarity("", "text") == 0.0
