from src import rubric_evaluator


def test_cosine_similarity():
    """Test cosine similarity calculation"""
    vec1 = [1.0, 0.0, 0.0]
    vec2 = [1.0, 0.0, 0.0]
    sim = rubric_evaluator.cosine_similarity(vec1, vec2)
    assert isinstance(sim, float)
    assert abs(sim - 1.0) < 0.001
    
    vec3 = [1.0, 0.0, 0.0]
    vec4 = [0.0, 1.0, 0.0]
    sim2 = rubric_evaluator.cosine_similarity(vec3, vec4)
    assert abs(sim2 - 0.0) < 0.001


def test_keyword_match_ratio():
    """Test keyword match ratio calculation"""
    student = "Photosynthesis uses sunlight to convert carbon dioxide and water into glucose"
    reference = "Photosynthesis uses sunlight, carbon dioxide and water to produce glucose and oxygen"
    ratio = rubric_evaluator.keyword_match_ratio(student, reference)
    assert isinstance(ratio, float)
    assert 0.0 <= ratio <= 1.0
    assert ratio > 0.0  # Should have some matches


def test_evaluate_answer_combined_score():
    """Test that evaluate_answer combines embeddings and keyword matching"""
    student = "The capital of France is Paris"
    reference = "Paris is the capital city of France"
    result = rubric_evaluator.evaluate_answer(student, reference)
    
    assert isinstance(result, dict)
    # Check for score
    assert any(k in result for k in ['score', 'combined_score', 'total_score'])
    score = result.get('score', result.get('combined_score', result.get('total_score')))
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
    # Check components are present
    assert any(k in result for k in ['embedding_similarity', 'semantic_similarity'])
    assert any(k in result for k in ['keyword_match_ratio', 'keyword_ratio', 'keyword_score'])
