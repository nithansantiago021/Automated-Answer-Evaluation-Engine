# Multimodal Automated Answer Sheet Evaluator (Class 6–12 Curriculum)

An end-to-end platform for transcribing handwritten answer sheets, parsing them into
question-level blocks, scoring them against grade-aware rubrics, and generating
qualitative examiner feedback. It is built with **Python 3.10+** (validated on
Python 3.14 in this workspace), **Streamlit**, **PyMuPDF**, **Groq Vision / Groq LLMs**, **EasyOCR**, **Tesseract**, **Ollama**,
**sentence-transformers**, **RapidFuzz**, and **SymPy**.

The application supports the **Class 6–12 school academic curriculum** through the
bundled `sample_data/` paper hierarchy, with strictness profiles for junior,
secondary, and senior/competitive grade bands.

---

## Overview

The evaluator handles the full lifecycle of an answer sheet:

1. A teacher uploads a **PDF or image** through the Streamlit UI.
2. The document is rendered into **300 DPI page images** with PyMuPDF.
3. A **multimodal Vision-Language Model (VLM)** extracts handwritten text, LaTeX,
   chemical SMILES, and `[DIAGRAM_PRESENT: ...]` markers. EasyOCR and Tesseract act
   as offline fallbacks.
4. Multi-page transcripts are assembled into a single document and sliced into
   **question blocks** (`Q1`, `Q2`, ...).
5. A **4-dimensional rubric** scores semantic similarity, fuzzy keyword coverage,
   word count, and OCR quality, then applies grade-profile and subject-specific
   weights (equation accuracy and diagram-label matching where relevant).
6. A **hybrid LLM feedback layer** generates qualitative examiner comments using
   the Groq API, then local Ollama, then a deterministic rule-based fallback.
7. The **evaluation renderer** displays marks, metric breakdowns, detected diagrams,
   and feedback in the Streamlit UI.

Three top-level modes are available from the sidebar:

- **Question Bank Mode** — evaluate against bundled Class → Subject → Paper CSV rubrics.
- **Custom Sandbox Mode** — run ad-hoc questions typed manually or loaded from a CSV.
- **🏗️ Architecture & System Flow** — an interactive, live architecture reference
  containing the execution flowchart, module index, and active environment card.

---

## Key Features

- **Multimodal OCR pipeline:** Groq Vision VLM with EasyOCR and Tesseract fallbacks.
- **Multi-page aggregation:** Question answers may span any number of page boundaries.
- **Grade-aware scoring:** Separate thresholds and weights for Class 6–8, 9–10, and
  11–12 / competitive levels.
- **Subject-aware dimensions:** Equation accuracy (SymPy) and diagram-label matching
  are added for Mathematics/Science and diagram-based questions.
- **Robust question matching:** Exact tag matching with semantic vector fallback for
  missing or reused question IDs.
- **Hybrid inference:** Cloud Groq API → local Ollama → deterministic rule engine.
- **Zero-shot mode:** Questions without a reference answer are assessed by the LLM
  against general domain knowledge.
- **Self-documenting UI:** The Architecture tab is generated from the live source tree
  and environment configuration.

---

## Project Architecture

```text
task_ocr/
├── app.py                              # Streamlit entry point & top-level navigation
├── app_views/                          # Streamlit UI layer
│   ├── __init__.py
│   ├── architecture_view.py            # Architecture & System Flow tab (flowchart, index, env card)
│   ├── custom_eval_view.py             # Custom Sandbox Mode (ad-hoc question + answer sheet)
│   ├── evaluation_view.py              # Shared result, metric, diagram & feedback renderer
│   └── question_bank_view.py           # Question Bank Mode (Class -> Subject -> Paper)
│
├── src/                                # Core processing & evaluation engine
│   ├── __init__.py
│   ├── config.py                       # Grade profiles & strictness thresholds
│   ├── document_parser.py              # Multi-page question-block extraction (Q1, Q2, ...)
│   ├── pdf_processor.py                # PDF/image -> high-DPI page images (300 DPI)
│   │
│   ├── data_loader/
│   │   ├── __init__.py
│   │   ├── core.py                     # Dynamic Class/Subject/Paper hierarchy scanner
│   │   └── parsers.py                  # Flexible CSV header normalizer & question loader
│   │
│   ├── feedback_llm/
│   │   ├── __init__.py
│   │   ├── core.py                     # Hybrid feedback orchestrator (Groq -> Ollama -> rules)
│   │   └── llm_client.py               # Groq/Ollama clients, prompt building & JSON parsing
│   │
│   ├── ocr_engine/
│   │   ├── __init__.py
│   │   ├── core.py                     # Per-page OCR orchestrator & multi-page assembly
│   │   ├── diagram_utils.py            # [DIAGRAM_PRESENT: ...] marker & label normalization
│   │   ├── formatters.py               # LaTeX, SMILES & unified transcript formatting
│   │   └── groq_client.py              # Groq Vision VLM request/response handling
│   │
│   └── rubric_evaluator/
│       ├── __init__.py
│       ├── core.py                     # Main rubric evaluation controller
│       ├── feature_extractors.py       # Cosine similarity, fuzzy keywords, equation parsing
│       ├── payload_mappers.py          # Question-block semantic matching & result payloads
│       └── scoring.py                  # 4D grade/subject scoring matrix
│
├── sample_data/                        # Bundled Class 6-12 paper hierarchy
│   ├── Class 6/ ... Class 12/          # Each: <Subject>/paper_1.csv
│   └── test_data/                      # ECONOMICS, GEOGRAPHY, POLITY & model fixtures
│
├── test_data/                          # Ad-hoc PDFs/images for manual validation
│   ├── ECONOMY/                        # Full paper + Question Q1-Q7 PDFs
│   ├── GEOGRAPHY/                      # Question Q1-Q7 PDFs
│   ├── POLITY/                         # Question Q1-Q7 PDFs
│   ├── class_6_answer.jpg
│   ├── custom_geoid_answer.pdf
│   ├── custom_geoid_answer.png
│   └── custom_questions.csv
│
├── tests/                              # Pytest suite (52 unit tests)
│   ├── __init__.py
│   ├── test_data_loader_hierarchy.py
│   ├── test_data_loader.py
│   ├── test_feedback_llm.py
│   ├── test_grade_profiles.py
│   ├── test_multipage_flow.py
│   ├── test_ocr_engine.py
│   ├── test_pdf_processor.py
│   ├── test_pipeline.py
│   ├── test_rubric_evaluator.py
│   └── test_run_test.py
│
├── assest/                             # Demo GIFs used in this README
│   ├── demo_1.gif
│   └── demo_2.gif
├── .env                                # Local secrets only (git-ignored — never commit)
├── .gitignore                          # Excludes .env, .venv, caches
├── pytest.ini                          # Pytest configuration
├── requirements.txt                    # Runtime & test dependencies
├── run_test.py                         # CLI full-pipeline smoke runner
├── ocr_trials.ipynb                    # OCR experimentation notebook
├── vlm.ipynb                           # VLM experimentation notebook
└── README.md
```

### Core Module Index

| Package / File | Primary Responsibility | Called By |
| :--- | :--- | :--- |
| `src/data_loader/` | Dynamic hierarchy scanner & flexible CSV parser | `app_views/question_bank_view.py` |
| `src/pdf_processor.py` | Renders PDF pages to high-DPI JPEGs (300 DPI) | Both UI Views |
| `src/ocr_engine/` | Multimodal VLM extraction, LaTeX formatting & diagram markers (`[DIAGRAM_PRESENT: ...]`) | Both UI Views |
| `src/document_parser.py` | Slices multi-page OCR text into question blocks (`Q1`, `Q2`) | `app_views/evaluation_view.py` |
| `src/rubric_evaluator/` | Semantic similarity, fuzzy keyword matching & grade profile scoring matrix | Main Evaluator Controller |
| `src/feedback_llm/` | Qualitative feedback generation (Groq API -> Local Ollama fallback) | `rubric_evaluator/core.py` |
| `src/config.py` | Grade profiles & strictness thresholds (Class 6 to Class 12) | `rubric_evaluator/scoring.py` |

---

## Execution Data Flow

The diagram below shows how an uploaded document travels from the Streamlit UI
down into the `src/` engine packages and back to the renderer.

```text
┌──────────────────────────────────────────────────────────────┐
│ Streamlit UI — app.py / app_views/                           │
│ Question Bank · Custom Sandbox · Architecture & System Flow  │
└───────────────────────────┬──────────────────────────────────┘
                            │  upload PDF / JPG / JPEG / PNG
                            ▼
                 src/pdf_processor.py
                 PDF pages -> JPEG @ 300 DPI
                            │  image list
                            ▼
                 src/ocr_engine/
                 Groq Vision VLM
                    └─> EasyOCR fallback
                    └─> Tesseract fallback
                 LaTeX + SMILES + [DIAGRAM_PRESENT: ...]
                            │  page text + diagrams
                            ▼
                 src/document_parser.py
                 full multi-page transcript -> Q1 / Q2 / ... blocks
                            │  question block map
                            ▼
                 src/rubric_evaluator/ + src/config.py
                 semantic similarity · fuzzy keywords
                 word count · OCR quality
                 + grade profile + subject weights
                            │  marks + metric diagnostics
                            ▼
                 src/feedback_llm/
                 Groq API -> local Ollama -> deterministic fallback
                            │  qualitative feedback
                            ▼
                 app_views/evaluation_view.py
                 marks, metric bars, diagrams & feedback -> Streamlit UI
```

### Scoring Model

The core rubric combines four dimensions:

| Dimension | Default Role |
| :--- | :--- |
| Semantic similarity | Sentence-embedding cosine similarity against the reference answer |
| Fuzzy keyword coverage | RapidFuzz matching against required keywords |
| Word count | Length adequacy with grade-specific tolerance and penalty scale |
| OCR quality | Penalty for garbled or low-confidence transcriptions |

Subject and grade profiles adjust the weights and thresholds:

- **Junior (Class 6–8):** 45% keyword threshold, 40% word-count tolerance.
- **Secondary (Class 9–10):** 60% keyword threshold, 10% word-count tolerance.
- **Senior / Competitive (Class 11–12):** 75% keyword threshold, formal technical-term
  validation, and a stricter word-count penalty.
- **Mathematics / Science:** Adds SymPy-based equation accuracy.
- **Diagram-based questions:** Adds diagram-label matching against required labels.

When a question has no reference answer or keywords, the evaluator switches to
**zero-shot LLM mode** and asks the feedback model to estimate marks and provide
qualitative comments against general domain knowledge.

---

## Setup & Installation

### Prerequisites

- Python **3.10+** (validated on Python 3.14 in this workspace).
- Tesseract OCR binary (optional offline fallback):
  - Ubuntu/Debian: `sudo apt install tesseract-ocr`
  - macOS: `brew install tesseract`
- Ollama (optional local fallback): <https://ollama.com>
- A Groq API key for cloud VLM OCR and feedback: <https://console.groq.com>

### 1. Clone and Create a Virtual Environment

```bash
git clone <repository-url> task_ocr
cd task_ocr
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> The first run of `sentence-transformers` may download the embedding model.

### 3. Configure Environment Variables

```bash
export GROQ_API_KEY="your_groq_api_key_here"
export MODEL_NAME="qwen3.8-27b"        # optional; this is the built-in default
```

`MODEL_NAME` is read at runtime by `src/feedback_llm/core.py` through
`os.getenv('MODEL_NAME', ...)`. If `GROQ_API_KEY` is absent, OCR falls back to
EasyOCR/Tesseract and feedback falls back to local Ollama, then to the deterministic
rule engine.

If you prefer a local `.env` file, create it and source it explicitly:

```bash
cat > .env <<'EOF'
GROQ_API_KEY=your_groq_api_key_here
MODEL_NAME=qwen3.8-27b
EOF

set -a
source .env
set +a
```

> **Never commit `.env`.** It is already ignored by `.gitignore` (`.env` and `*.env`).

### 4. Run the Test Suite

```bash
pytest tests/ -v
```

Expected result:

```text
52 passed
```

### 5. Launch the Application

```bash
streamlit run app.py
```

Open the URL printed by Streamlit (usually <http://localhost:8501>).

---

## Using the Application

### Question Bank Mode

1. In the sidebar, choose **Class / Grade**, **Subject**, and **Question Paper**.
2. Choose **All Questions** or a single target question.
3. Upload a PDF or image answer sheet and review the rendered preview.
4. Click **Run Evaluation**.
5. Review per-page OCR confidence, awarded marks, metric breakdowns, detected
   diagrams, and qualitative feedback.

#### Demo

![Question Bank Mode](assest/demo_1.gif)

### Custom Sandbox Mode

1. Select **Custom Sandbox Mode** from the sidebar.
2. Choose a class and subject.
3. Type a question manually or upload a custom question CSV.
4. Set the maximum marks.
5. Upload the handwritten answer sheet and click **Evaluate Custom Answer**.
6. Review the zero-shot or rubric feedback and the extracted answer text.

#### Demo

![Custom Sandbox Mode](assest/demo_2.gif)

### Architecture & System Flow

Select **🏗️ Architecture & System Flow** from the sidebar to view:

- The generated **system data flowchart** for the 7-node execution pipeline.
- The **core module index** showing where each `src/` package is used.
- The **active environment status card** with the resolved `MODEL_NAME`, local
  Ollama fallback, OCR engine, `GROQ_API_KEY` status, and the live unit-test count.

---

## Testing

The repository contains 52 unit tests covering data loading, PDF processing, OCR
orchestration, multi-page question parsing, grade profiles, rubric scoring, feedback
LLM fallbacks, and the CLI smoke runner.

```bash
pytest tests/ -v
```

Useful variants:

```bash
pytest tests/ -q                 # quiet output
pytest tests/ -k rubric -v       # run rubric-related tests only
```

---

## Privacy & Security Policy

- **Never commit `.env` files or API keys to Git.** The repository's `.gitignore`
  excludes `.env` and `*.env`.
- Keep `GROQ_API_KEY` in your local shell environment or an untracked `.env` file.
- Do not paste keys into notebooks, screenshots, issues, or pull requests.
- Rotate any key immediately if it is accidentally exposed.
- Uploaded answer sheets are staged as temporary files for processing and may be sent
  to the configured third-party inference provider (Groq). Handle student documents in
  accordance with your institution's data-protection policy.
- The Architecture tab intentionally shows only whether `GROQ_API_KEY` is configured;
  it never displays the key value.

---

## Troubleshooting

| Issue | Resolution |
| :--- | :--- |
| `GROQ_API_KEY` not set | Export the key or let the app fall back to Ollama/offline OCR. |
| Tesseract not found | Install the `tesseract-ocr` system package. |
| Ollama connection refused | Start the Ollama service and pull the fallback model, e.g. `ollama pull qwen2.5-coder:7b`. |
| Slow first inference | `sentence-transformers` may be downloading its embedding model. |
| No questions parsed | Check that the answer sheet contains `Q1`, `Q2`, or numbered headers, or use the Custom Sandbox mode. |
| Streamlit page not loading | Confirm the virtual environment is active and rerun `streamlit run app.py`. |
