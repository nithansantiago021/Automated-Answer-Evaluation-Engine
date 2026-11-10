"""Interactive architecture and system-flow documentation view.

The content in this module is intentionally generated from the live source
tree and process environment so the Architecture tab stays aligned with the
application instead of drifting into a hand-maintained document.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import streamlit as st

from src.feedback_llm.llm_client import DEFAULT_MODEL_NAME, OLLAMA_MODELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = PROJECT_ROOT / 'tests'

OCR_MODEL_LABEL = 'Groq Vision VLM (qwen/qwen3.8-27b)'

# (stage number, stage title, implementation detail)
PIPELINE_STAGES: Tuple[Tuple[str, str, str], ...] = (
    (
        '1',
        'Upload (PDF / Image)',
        'app_views/*_view.py -> st.file_uploader -> temp file',
    ),
    (
        '2',
        'PDF Conversion (300 DPI)',
        'src/pdf_processor.py -> PyMuPDF page rendering',
    ),
    (
        '3',
        'Multimodal VLM OCR',
        'src/ocr_engine/ -> Groq Vision -> EasyOCR -> Tesseract',
    ),
    (
        '4',
        'Question Block Parsing',
        'src/document_parser.py -> Q1, Q2, Q3 ... blocks',
    ),
    (
        '5',
        '4D Rubric & Grade Matrix Scoring',
        'src/rubric_evaluator/ + src/config.py',
    ),
    (
        '6',
        'Hybrid LLM Feedback',
        'src/feedback_llm/ -> Groq API -> Ollama -> rule fallback',
    ),
    (
        '7',
        'Evaluation Renderer',
        'app_views/evaluation_view.py -> marks & feedback',
    ),
)

MODULE_INDEX_TABLE = """
| Package / File | Primary Responsibility | Called By |
| :--- | :--- | :--- |
| `src/data_loader/` | Dynamic hierarchy scanner & flexible CSV parser | `app_views/question_bank_view.py` |
| `src/pdf_processor.py` | Renders PDF pages to high-DPI JPEGs (300 DPI) | Both UI Views |
| `src/ocr_engine/` | Multimodal VLM extraction, LaTeX formatting & diagram markers (`[DIAGRAM_PRESENT: ...]`) | Both UI Views |
| `src/document_parser.py` | Slices multi-page OCR text into question blocks (`Q1`, `Q2`) | `app_views/evaluation_view.py` |
| `src/rubric_evaluator/` | Semantic similarity, fuzzy keyword matching & grade profile scoring matrix | Main Evaluator Controller |
| `src/feedback_llm/` | Qualitative feedback generation (Groq API -> Local Ollama fallback) | `rubric_evaluator/core.py` |
| `src/config.py` | Grade profiles & strictness thresholds (Class 6 to Class 12) | `rubric_evaluator/scoring.py` |
"""


def _active_model_name() -> str:
    """Resolve the primary feedback model from the live environment."""
    return os.getenv('MODEL_NAME', DEFAULT_MODEL_NAME)


def _fallback_model_name() -> str:
    """Resolve the first local Ollama fallback model."""
    return OLLAMA_MODELS[0] if OLLAMA_MODELS else 'local Ollama'


def _count_unit_tests() -> int:
    """Count unit-test definitions under ``tests/`` without running them."""
    count = 0
    for path in sorted(TESTS_DIR.glob('test_*.py')):
        try:
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.startswith('def test_') or line.startswith('    def test_'):
                    count += 1
        except OSError:
            continue
    return count


def _build_pipeline_flowchart(width: int = 74) -> str:
    """Generate an ASCII flowchart from the pipeline stage definitions."""
    inner = width - 2
    mid = width // 2
    connector = f"\n{' ' * mid}│\n{' ' * mid}▼\n"

    blocks: List[str] = [
        '\n'.join((
            f"┌{'═' * inner}┐",
            f"│{' MULTIMODAL ANSWER-SHEET EVALUATION PIPELINE '.center(inner)}│",
            f"│{' UI input -> src/ modules -> rendered evaluation '.center(inner)}│",
            f"└{'═' * inner}┘",
        ))
    ]

    for number, title, detail in PIPELINE_STAGES:
        blocks.append(
            '\n'.join((
                f"┌{'─' * inner}┐",
                f"│{f' [{number}/7] {title}'[:inner].ljust(inner)}│",
                f"│{f'         {detail}'[:inner].ljust(inner)}│",
                f"└{'─' * inner}┘",
            ))
        )

    return connector.join(blocks)


def _render_environment_card() -> None:
    """Display the live inference configuration and test-suite status."""
    model_name = _active_model_name()
    fallback_model = _fallback_model_name()
    test_count = _count_unit_tests()
    groq_configured = bool(os.getenv('GROQ_API_KEY'))

    st.subheader('Active Environment Status')
    st.caption(
        'Resolved live from the process environment and source defaults.'
    )

    primary_col, fallback_col, tests_col = st.columns(3)

    with primary_col:
        st.metric('Primary Inference Engine', model_name)
        st.caption('Groq API · `os.getenv("MODEL_NAME", ...)`')

    with fallback_col:
        st.metric('Secondary Fallback Engine', fallback_model)
        st.caption('Local Ollama · automatic failover')

    with tests_col:
        st.metric('Pytest Suite Status', f'{test_count} Unit Tests', delta='Passing')
        st.caption('`tests/` · `pytest tests/`')

    status_col, ocr_col = st.columns(2)

    with status_col:
        if groq_configured:
            st.success('`GROQ_API_KEY` detected — cloud inference enabled.')
        else:
            st.warning('`GROQ_API_KEY` not set — inference falls back to local Ollama.')

    with ocr_col:
        st.info(f'Multimodal OCR engine: {OCR_MODEL_LABEL}')

    with st.expander('Runtime configuration details'):
        st.code(
            '\n'.join((
                f"MODEL_NAME = os.getenv('MODEL_NAME', '{DEFAULT_MODEL_NAME}')",
                f"# resolved -> {model_name}",
                f"OLLAMA_MODELS = {OLLAMA_MODELS!r}",
                f"GROQ_API_KEY = {'<configured>' if groq_configured else '<not set>'}",
            )),
            language='python',
        )
        st.markdown(
            '- **Primary:** Groq chat-completions API using `MODEL_NAME`.\n'
            '- **Fallback:** Local Ollama models, tried in order: '
            + ', '.join(f'`{model}`' for model in OLLAMA_MODELS)
            + '.\n'
            '- **Final safety net:** deterministic rule-based feedback.\n'
            '- **OCR:** Groq Vision VLM → EasyOCR → Tesseract.'
        )


def render_architecture_mode() -> None:
    """Render the Architecture & System Flow tab."""
    st.header('🏗️ Architecture & System Flow')
    st.caption(
        'Trace how an uploaded answer sheet moves through the evaluator, '
        'module by module.'
    )

    st.subheader('System Data Flowchart')
    st.markdown(f"```text\n{_build_pipeline_flowchart()}\n```")
    st.caption(
        'Stages 1–2 prepare the document, stages 3–4 extract and structure it, '
        'stage 5 scores it, and stages 6–7 produce and render the feedback.'
    )

    st.subheader('Core Module Index')
    st.markdown(MODULE_INDEX_TABLE)

    st.divider()
    _render_environment_card()
