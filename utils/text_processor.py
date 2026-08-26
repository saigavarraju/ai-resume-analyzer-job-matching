"""
Text processing and NLP preprocessing utilities.
"""

import re
import string
import unicodedata
from typing import List, Dict, Any, Set

# Comprehensive built-in English stopwords to avoid external download bottlenecks while allowing full NLP functionality
STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", 
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", 
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", 
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", 
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", 
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", 
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's", 
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", 
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", 
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", 
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", 
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", 
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", 
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", 
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", 
    "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", 
    "yours", "yourself", "yourselves"
}

def clean_text(text: str) -> str:
    """
    Clean raw input text by standardizing unicode characters, removing control characters,
    and regularizing whitespaces.
    """
    if not text:
        return ""
    
    # Normalize unicode (convert accents, curly quotes, bullets)
    text = unicodedata.normalize("NFKD", text)
    
    # Replace special bullet characters with standard dash
    text = re.sub(r"[\u2022\u2023\u25E6\u2043\u2219\u00B7\u25AA\u25CF\u25CB]", "\n- ", text)
    
    # Replace non-breaking spaces
    text = text.replace("\u00a0", " ")
    
    # Normalize multiple newlines and spaces
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    
    return text.strip()

def preprocess_for_nlp(text: str, remove_stopwords: bool = True) -> str:
    """
    Preprocess text for NLP / TF-IDF algorithms:
    - Lowercasing
    - Keeping letters, numbers, and tech punctuation (C++, C#, .NET)
    - Stopword removal
    """
    if not text:
        return ""
    
    cleaned = clean_text(text).lower()
    
    # Protect special tech tokens before generic punctuation strip
    cleaned = re.sub(r"\bc\+\+\b", "cplusplus", cleaned)
    cleaned = re.sub(r"\bc#\b", "csharp", cleaned)
    cleaned = re.sub(r"\b\.net\b", "dotnet", cleaned)
    cleaned = re.sub(r"\bnode\.js\b", "nodejs", cleaned)
    cleaned = re.sub(r"\bnext\.js\b", "nextjs", cleaned)
    cleaned = re.sub(r"\bvue\.js\b", "vuejs", cleaned)
    cleaned = re.sub(r"\breact\.js\b", "reactjs", cleaned)
    
    # Replace punctuation (except hyphens inside words) with space
    cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
    
    tokens = cleaned.split()
    
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
        
    return " ".join(tokens)

def tokenize(text: str) -> List[str]:
    """
    Tokenize text into lowercase words.
    """
    cleaned = preprocess_for_nlp(text, remove_stopwords=False)
    return [token for token in re.findall(r"\b[a-zA-Z0-9+#.-]+\b", cleaned) if token]

def get_text_statistics(text: str) -> Dict[str, Any]:
    """
    Calculate text statistics including word count, character count, estimated reading time,
    and detected quantifiable metrics (e.g. 45%, 2M+, $100k).
    """
    if not text:
        return {
            "word_count": 0,
            "char_count": 0,
            "reading_time_min": 0.0,
            "sentence_count": 0,
            "bullet_count": 0,
            "quantifiable_metrics_count": 0,
            "quantifiable_metrics": []
        }
    
    cleaned = clean_text(text)
    words = cleaned.split()
    word_count = len(words)
    char_count = len(cleaned)
    
    # Sentences split by punctuation
    sentences = [s.strip() for s in re.split(r"[.!?]+", cleaned) if len(s.strip()) > 3]
    sentence_count = len(sentences)
    
    # Count bullet points
    bullet_matches = re.findall(r"(?:^|\n)\s*[-*•]\s+.*", cleaned)
    bullet_count = len(bullet_matches)
    
    # Detect quantifiable impact metrics (e.g. 45%, $2M, 500k, 10x, 99.9%, 15 hours)
    metric_pattern = r"(?:\b\d+(?:\.\d+)?%|\$\d+(?:,\d{3})*(?:\.\d+)?(?:[kKmMbB]|k|M|B)?|\b\d+(?:\.\d+)?\s*(?:x|X|hours|ms|sec|users|clients|records|projects|team members|requests)\b|\b\d+(?:[kKmMbB]|\+))\b"
    metrics_found = list(set(re.findall(metric_pattern, cleaned)))
    
    return {
        "word_count": word_count,
        "char_count": char_count,
        "reading_time_min": round(word_count / 200, 1),
        "sentence_count": sentence_count,
        "bullet_count": bullet_count,
        "quantifiable_metrics_count": len(metrics_found),
        "quantifiable_metrics": metrics_found[:10]
    }
