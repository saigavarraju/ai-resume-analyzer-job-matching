"""
Similarity calculation module supporting TF-IDF cosine similarity and semantic embedding similarity.
"""

import numpy as np
from typing import Dict, List, Any, Set, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils.text_processor import preprocess_for_nlp
from models.embeddings import encode_texts

def calculate_keyword_similarity(text1: str, text2: str) -> float:
    """
    Calculate keyword similarity using TF-IDF Vectorizer with unigrams and bigrams
    plus Cosine Similarity.
    
    Returns:
        float: Similarity percentage from 0.0 to 100.0.
    """
    clean_t1 = preprocess_for_nlp(text1, remove_stopwords=True)
    clean_t2 = preprocess_for_nlp(text2, remove_stopwords=True)
    
    if not clean_t1 or not clean_t2:
        return 0.0
        
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf_matrix = vectorizer.fit_transform([clean_t1, clean_t2])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(np.clip(sim * 100.0, 0.0, 100.0))
    except Exception:
        return 0.0

def calculate_semantic_similarity(text1: str, text2: str) -> float:
    """
    Calculate semantic similarity using pretrained SentenceTransformer embeddings
    ('all-MiniLM-L6-v2') and Cosine Similarity.
    
    Returns:
        float: Similarity percentage from 0.0 to 100.0.
    """
    if not text1 or not text2:
        return 0.0
        
    try:
        embeddings = encode_texts([text1, text2])
        vec1 = embeddings[0]
        vec2 = embeddings[1]
        
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        sim = np.dot(vec1, vec2) / (norm1 * norm2)
        # Cosine similarity can range from -1 to 1; for sentence embeddings it's typically [0, 1]
        sim = max(0.0, float(sim))
        return float(np.clip(sim * 100.0, 0.0, 100.0))
    except Exception as e:
        print(f"[Warning] Semantic similarity calculation fallback: {e}")
        return calculate_keyword_similarity(text1, text2)

def calculate_jaccard_similarity(set1: Set[str], set2: Set[str]) -> float:
    """
    Calculate Jaccard similarity index between two sets of tokens or skills.
    
    Returns:
        float: Percentage from 0.0 to 100.0.
    """
    if not set1 or not set2:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return float(np.clip((intersection / union) * 100.0, 0.0, 100.0))

def extract_top_keyword_overlap(text1: str, text2: str, top_n: int = 10) -> List[Tuple[str, float]]:
    """
    Extract the top overlapping keywords between two texts ranked by combined TF-IDF importance.
    """
    clean_t1 = preprocess_for_nlp(text1, remove_stopwords=True)
    clean_t2 = preprocess_for_nlp(text2, remove_stopwords=True)
    
    if not clean_t1 or not clean_t2:
        return []
        
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf_matrix = vectorizer.fit_transform([clean_t1, clean_t2]).toarray()
        feature_names = vectorizer.get_feature_names_out()
        
        # Product of scores represents joint importance
        joint_scores = tfidf_matrix[0] * tfidf_matrix[1]
        non_zero_indices = np.where(joint_scores > 0)[0]
        
        overlap = []
        for idx in non_zero_indices:
            term = feature_names[idx]
            score = float(joint_scores[idx])
            overlap.append((term, score))
            
        overlap.sort(key=lambda x: x[1], reverse=True)
        return overlap[:top_n]
    except Exception:
        return []
