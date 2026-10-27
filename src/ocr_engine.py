import re
from typing import Dict, List, Union

import pytesseract
from PIL import Image


def extract_text_with_confidence(image: Image.Image) -> Dict:
    """
    Extract text from image using Tesseract OCR with confidence scores.
    
    Args:
        image: PIL Image object
        
    Returns:
        Dictionary containing text, average confidence, and illegibility flag
    """
    try:
        # Get detailed data including confidence
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        
        confidences = []
        texts = []
        for i, conf in enumerate(data['conf']):
            # conf can be -1 for non-text blocks
            try:
                conf_float = float(conf)
                if conf_float >= 0:  # Only count actual text
                    confidences.append(conf_float)
                    if data['text'][i].strip():
                        texts.append(data['text'][i])
            except (ValueError, TypeError):
                continue
        
        # Get full text
        full_text = pytesseract.image_to_string(image)
        
        # Calculate average confidence
        if confidences:
            avg_confidence = sum(confidences) / len(confidences)
        else:
            avg_confidence = 0.0
        
        # Flag illegible if below 40%
        is_illegible = avg_confidence < 40.0
        
        return {
            'text': full_text,
            'full_text': full_text,
            'average_confidence': avg_confidence,
            'avg_confidence': avg_confidence,
            'confidence': avg_confidence,
            'confidences': confidences,
            'is_illegible': is_illegible,
            'illegible': is_illegible,
            'below_threshold': is_illegible
        }
    except Exception as e:
        # Fallback if tesseract is not properly configured
        try:
            full_text = pytesseract.image_to_string(image)
            return {
                'text': full_text,
                'full_text': full_text,
                'average_confidence': 0.0,
                'avg_confidence': 0.0,
                'confidence': 0.0,
                'confidences': [],
                'is_illegible': True,
                'illegible': True,
                'below_threshold': True,
                'error': str(e)
            }
        except Exception:
            return {
                'text': '',
                'full_text': '',
                'average_confidence': 0.0,
                'avg_confidence': 0.0,
                'confidence': 0.0,
                'confidences': [],
                'is_illegible': True,
                'illegible': True,
                'below_threshold': True
            }


def ocr_image(image: Image.Image) -> Dict:
    """Alias for extract_text_with_confidence"""
    return extract_text_with_confidence(image)


def ocr_images(images: List[Image.Image]) -> List[Dict]:
    """OCR multiple images"""
    results = []
    for img in images:
        results.append(extract_text_with_confidence(img))
    return results


def parse_question_headers(text: str) -> List[Dict]:
    """
    Parse question headers like Q1:, Ans 1:, 1., etc.
    
    Args:
        text: Text to parse
        
    Returns:
        List of dictionaries with question/answer headers found
    """
    headers = []
    
    # Patterns for question headers
    patterns = [
        (r'Q\s*(\d+)\s*:?', 'question', r'Q\s*(\d+)\s*:?', 'question_header'),
        (r'Question\s*(\d+)\s*:?', 'question'),
        (r'(\d+)\s*\.\s+', 'numbered_question'),
        (r'Ans\s*(\d+)\s*:?', 'answer', r'Answer\s*(\d+)\s*:?', 'answer_header'),
        (r'Answer\s*(\d+)\s*:?', 'answer'),
        (r'A\s*(\d+)\s*:?', 'answer'),
    ]
    
    for pattern_info in patterns:
        pattern = pattern_info[0]
        header_type = pattern_info[1]
        for match in re.finditer(pattern, text, re.IGNORECASE):
            headers.append({
                'type': header_type,
                'match': match.group(0),
                'number': match.group(1) if match.groups() else None,
                'position': match.start(),
                'full_match': match.group(0)
            })
    
    # Sort by position
    headers.sort(key=lambda x: x['position'])
    return headers


def extract_questions(text: str) -> List[Dict]:
    """Extract questions based on headers"""
    headers = parse_question_headers(text)
    questions = []
    for header in headers:
        if header['type'] in ['question', 'question_header', 'numbered_question']:
            questions.append(header)
    return questions


def extract_answers(text: str) -> List[Dict]:
    """Extract answers based on headers"""
    headers = parse_question_headers(text)
    answers = []
    for header in headers:
        if header['type'] in ['answer', 'answer_header']:
            answers.append(header)
    return answers


# Common alternative names
get_confidence = lambda result: result.get('average_confidence', result.get('confidence', 0.0))
is_illegible_text = lambda result: result.get('is_illegible', result.get('below_threshold', False))
parse_headers = parse_question_headers
