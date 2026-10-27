import math
import re
from typing import Dict, List, Union


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    Args:
        vec1: First embedding vector
        vec2: Second embedding vector
        
    Returns:
        Cosine similarity score (0-1)
    """
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def keyword_match_ratio(student_text: str, reference_text: str) -> float:
    """
    Calculate keyword match ratio between student and reference text.
    
    Args:
        student_text: Student's answer
        reference_text: Reference/expected answer
        
    Returns:
        Keyword match ratio (0-1)
    """
    if not reference_text:
        return 0.0
    
    # Extract keywords (words longer than 3 chars, alphanumeric)
    student_words = set(re.findall(r'\b\w{4,}\b', student_text.lower()))
    reference_words = set(re.findall(r'\b\w{4,}\b', reference_text.lower()))
    
    if not reference_words:
        # If no long keywords, use all words
        student_words = set(re.findall(r'\b\w+\b', student_text.lower()))
        reference_words = set(re.findall(r'\b\w+\b', reference_text.lower()))
        if not reference_words:
            return 0.0
    
    matches = student_words.intersection(reference_words)
    ratio = len(matches) / len(reference_words)
    return ratio


def get_embeddings(texts: Union[str, List[str]], model: str = "nomic-embed-text:latest") -> List[List[float]]:
    """
    Get embeddings using Ollama API.
    
    Args:
        texts: Single text or list of texts
        model: Model name (default: nomic-embed-text:latest)
        
    Returns:
        List of embedding vectors
    """
    try:
        import ollama
        if isinstance(texts, str):
            texts = [texts]
        
        # Try using ollama.embed
        try:
            response = ollama.embed(model=model, input=texts)
            # Handle different response formats
            if hasattr(response, 'embeddings'):
                return response.embeddings
            elif isinstance(response, dict):
                if 'embeddings' in response:
                    return response.embeddings
                elif 'embedding' in response:
                    return [response['embedding']] if texts and len(texts) == 1 else response['embedding']
            # If it's a list
            if isinstance(response, list):
                return response
        except Exception:
            pass
        
        # Try alternative API call
        try:
            embeddings = []
            for text in texts:
                response = ollama.embeddings(model=model, prompt=text)
                if isinstance(response, dict) and 'embedding' in response:
                    embeddings.append(response['embedding'])
                elif hasattr(response, 'embedding'):
                    embeddings.append(response.embedding)
                else:
                    embeddings.append([])
            return embeddings
        except Exception:
            pass
        
    except Exception:
        pass
    
    # Fallback: return empty embeddings if ollama not available
    if isinstance(texts, str):
        texts = [texts]
    return [[] for _ in texts]


def evaluate_answer(student_text: str, reference_answer: str, 
                   embedding_weight: float = 0.6, 
                   keyword_weight: float = 0.4) -> Dict:
    """
    Evaluate student answer against reference using embeddings and keyword matching.
    
    Args:
        student_text: Student's answer
        reference_answer: Reference/expected answer
        embedding_weight: Weight for embedding similarity (default 0.6)
        keyword_weight: Weight for keyword matching (default 0.4)
        
    Returns:
        Dictionary with scores
    """
    # Get embeddings
    try:
        embeddings = get_embeddings([student_text, reference_answer])
        if len(embeddings) == 2 and embeddings[0] and embeddings[1]:
            emb_sim = cosine_similarity(embeddings[0], embeddings[1])
        else:
            emb_sim = 0.0
    except Exception:
        emb_sim = 0.0
    
    # Get keyword match ratio
    kw_ratio = keyword_match_ratio(student_text, reference_answer)
    
    # Combined score
    combined_score = (embedding_weight * emb_sim) + (keyword_weight * kw_ratio)
    
    # Ensure score is between 0 and 1
    combined_score = max(0.0, min(1.0, combined_score))
    
    return {
        'score': combined_score,
        'combined_score': combined_score,
        'total_score': combined_score,
        'embedding_similarity': emb_sim,
        'semantic_similarity': emb_sim,
        'keyword_match_ratio': kw_ratio,
        'keyword_ratio': kw_ratio,
        'keyword_score': kw_ratio
    }


def compute_cosine_similarity(text1: str, text2: str) -> float:
    """Compute cosine similarity between two texts using embeddings"""
    try:
        embeddings = get_embeddings([text1, text2])
        if len(embeddings) == 2 and embeddings[0] and embeddings[1]:
            return cosine_similarity(embeddings[0], embeddings[1])
    except Exception:
        pass
    return 0.0


def evaluate_with_rubric(student_text: str, rubric_items: List[Dict]) -> Dict:
    """
    Evaluate against rubric items
    """
    total_score = 0.0
    details = []
    for item in rubric_items:
        ref = item.get('reference', item.get('answer', ''))
        weight = item.get('weight', 1.0)
        result = evaluate_answer(student_text, ref)
        item_score = result['combined_score'] * weight
        total_score += item_score
        details.append({
            'item': item,
            'result': result,
            'score': item_score
        })
    return {
        'total_score': total_score,
        'details': details,
        'score': total_score
    }


# Aliases
rubric_evaluate = evaluate_answer
score_answer = evaluate_answer
