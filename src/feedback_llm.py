from typing import Dict, List, Union


def generate_feedback(student_score: float, missing_keywords: List[str] = None, 
                     reference_answer: str = "", student_answer: str = "") -> str:
    """
    Generate a 2-sentence feedback report using Ollama (qwen2.5-coder:7b or qwen3:8b).
    
    Args:
        student_score: Score achieved by student (0-1 or 0-100)
        missing_keywords: List of keywords missing from student answer
        reference_answer: Reference/expected answer
        student_answer: Student's answer
        
    Returns:
        2-sentence feedback report
    """
    if missing_keywords is None:
        missing_keywords = []
    
    # Normalize score to 0-1 if it's > 1
    score = student_score
    if score > 1.0:
        score = score / 100.0
    
    score_percent = round(score * 100, 1)
    
    # Try to use Ollama
    try:
        import ollama
        
        # Try different models
        models_to_try = ["qwen2.5-coder:7b", "qwen3:8b", "llama3.2", "llama2"]
        
        prompt = f"""You are an educational feedback provider. Generate exactly 2 sentences of constructive feedback.

Student Score: {score_percent}%
Missing Keywords: {', '.join(missing_keywords) if missing_keywords else 'None'}
Reference Answer: {reference_answer[:200]}...
Student Answer: {student_answer[:200]}...

Requirements:
- Generate exactly 2 sentences
- Be constructive and helpful
- Mention the score/performance
- Suggest improvement based on missing keywords if any

Feedback:"""
        
        for model in models_to_try:
            try:
                response = ollama.generate(model=model, prompt=prompt)
                if isinstance(response, dict):
                    feedback = response.get('response', '')
                elif hasattr(response, 'response'):
                    feedback = response.response
                else:
                    feedback = str(response)
                
                # Clean up and ensure it's 2 sentences
                feedback = feedback.strip()
                # Try to extract 2 sentences
                sentences = feedback.replace('\n', ' ').split('. ')
                if len(sentences) >= 2:
                    result = sentences[0].strip() + '. ' + sentences[1].strip()
                    if not result.endswith('.'):
                        result += '.'
                    return result
                elif feedback:
                    # If only 1 sentence, add a second
                    if not feedback.endswith('.'):
                        feedback += '.'
                    if missing_keywords:
                        return feedback + f" Try to include key concepts like {', '.join(missing_keywords[:3])} in your answer."
                    else:
                        return feedback + " Keep up the good work and be more detailed in your explanations."
            except Exception:
                continue
    except Exception:
        pass
    
    # Fallback feedback if Ollama is not available
    if score >= 0.9:
        feedback = f"Excellent work with a score of {score_percent}% - you've demonstrated strong understanding of the material. "
        if missing_keywords:
            feedback += f"To reach perfection, consider including {', '.join(missing_keywords[:2])}."
        else:
            feedback += "Continue maintaining this level of detail and accuracy."
    elif score >= 0.7:
        feedback = f"Good effort with a score of {score_percent}% - you have a solid grasp of the key concepts. "
        if missing_keywords:
            feedback += f"Focus on incorporating missing elements such as {', '.join(missing_keywords[:3])} to strengthen your answer."
        else:
            feedback += "Adding more specific details would help improve your response further."
    elif score >= 0.5:
        feedback = f"You're on the right track with a score of {score_percent}%, but there's room for improvement. "
        if missing_keywords:
            feedback += f"Make sure to cover important concepts like {', '.join(missing_keywords[:3])} that are in the expected answer."
        else:
            feedback += "Try to be more thorough and precise in addressing all aspects of the question."
    else:
        feedback = f"Your score of {score_percent}% shows you need more practice with this topic. "
        if missing_keywords:
            feedback += f"Review the reference material and focus on key terms such as {', '.join(missing_keywords[:3])}."
        else:
            feedback += "Consider breaking down the question and addressing each part more systematically."
    
    return feedback


def generate_feedback_report(evaluation_result: Dict, reference_answer: str = "", 
                            student_answer: str = "", missing_keywords: List[str] = None) -> str:
    """
    Generate feedback from evaluation results
    """
    score = evaluation_result.get('score', evaluation_result.get('combined_score', 0.0))
    if missing_keywords is None:
        # Try to extract missing keywords
        missing_keywords = []
        if 'missing_keywords' in evaluation_result:
            missing_keywords = evaluation_result['missing_keywords']
    
    return generate_feedback(score, missing_keywords, reference_answer, student_answer)


# Alias
create_feedback = generate_feedback
get_feedback = generate_feedback
