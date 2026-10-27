from PIL import Image, ImageDraw, ImageFont

from src import ocr_engine


def test_confidence_output():
    """Test that confidence scores are returned and illegible flag works"""
    # Create a simple image with text
    img = Image.new('RGB', (200, 50), color='white')
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    draw.text((10, 10), "Hello World", fill='black', font=font)
    
    result = ocr_engine.extract_text_with_confidence(img)
    assert isinstance(result, dict)
    # Check for confidence
    assert 'average_confidence' in result or 'confidence' in result or 'avg_confidence' in result
    # Check for illegible flag
    assert 'is_illegible' in result or 'illegible' in result or 'below_threshold' in result
    
    conf = result.get('average_confidence', result.get('confidence', result.get('avg_confidence', 0)))
    assert isinstance(conf, (int, float))
    assert conf >= 0  # confidence is percentage


def test_illegible_flag_below_40():
    """Test that text below 40% confidence is flagged as illegible"""
    # Create a very noisy/illegible image
    img = Image.new('RGB', (100, 30), color='white')
    draw = ImageDraw.Draw(img)
    # Add random noise-like pattern
    for i in range(0, 100, 2):
        draw.point((i, 15), fill='black')
    
    result = ocr_engine.extract_text_with_confidence(img)
    conf = result.get('average_confidence', result.get('confidence', result.get('avg_confidence', 100)))
    is_illegible = result.get('is_illegible', result.get('illegible', result.get('below_threshold', False)))
    # If confidence is below 40, should be flagged
    if conf < 40:
        assert is_illegible is True


def test_regex_parsing_question_headers():
    """Test regex parsing for question headers like Q1:, Ans 1:, 1."""
    text = """
    Q1: What is the capital of France?
    Answer: Paris
    
    Q2: Explain photosynthesis.
    Ans 1: Plants use sunlight to convert CO2 and water.
    
    1. What is 2+2?
    2. What is the speed of light?
    """
    
    headers = ocr_engine.parse_question_headers(text)
    assert isinstance(headers, list)
    assert len(headers) > 0
    
    # Check that we found Q patterns
    q_found = any('Q' in str(h.get('match', h.get('full_match', ''))).upper() or 
                  h.get('type') in ['question', 'question_header'] or
                  h.get('number') for h in headers)
    assert q_found
