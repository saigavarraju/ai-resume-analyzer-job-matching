"""
Embedding model manager for sentence transformers and semantic vector encoding.
"""

import numpy as np
from typing import List, Union, Optional

_SENTENCE_MODEL = None
_MODEL_NAME = "all-MiniLM-L6-v2"
_MODEL_LOAD_ATTEMPTED = False
_MODEL_AVAILABLE = False

def get_sentence_transformer():
    """
    Lazy loader and singleton instance for SentenceTransformer model ('all-MiniLM-L6-v2').
    Returns model instance or None if not available.
    """
    global _SENTENCE_MODEL, _MODEL_LOAD_ATTEMPTED, _MODEL_AVAILABLE
    
    if _MODEL_LOAD_ATTEMPTED:
        return _SENTENCE_MODEL
        
    _MODEL_LOAD_ATTEMPTED = True
    try:
        from sentence_transformers import SentenceTransformer
        # Load lightweight fast model
        _SENTENCE_MODEL = SentenceTransformer(_MODEL_NAME)
        _MODEL_AVAILABLE = True
    except Exception as e:
        print(f"[Warning] Could not initialize SentenceTransformer '{_MODEL_NAME}': {e}. Using TF-IDF fallback for embeddings.")
        _SENTENCE_MODEL = None
        _MODEL_AVAILABLE = False
        
    return _SENTENCE_MODEL

def is_transformer_available() -> bool:
    """Check if the pretrained transformer model is ready."""
    return get_sentence_transformer() is not None

def encode_texts(texts: Union[str, List[str]]) -> np.ndarray:
    """
    Encode text or list of texts into dense vector embeddings.
    If SentenceTransformer is not loaded, uses fallback dense TF-IDF character/word n-gram vectorization.
    """
    if isinstance(texts, str):
        texts = [texts]
        
    model = get_sentence_transformer()
    if model is not None:
        try:
            embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
            return embeddings
        except Exception as e:
            print(f"[Warning] Error during transformer encoding: {e}. Falling back to TF-IDF.")
            
    # Fallback to TF-IDF dense encoding
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=384)
    # Fit or transform
    try:
        matrix = vectorizer.fit_transform(texts)
        return matrix.toarray()
    except Exception:
        # If texts are empty or uniform
        return np.zeros((len(texts), 384))
