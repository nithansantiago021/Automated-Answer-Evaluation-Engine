import os
import tempfile
from typing import Dict, List

import streamlit as st

from app_views.evaluation_view import render_evaluation
from src import data_loader, ocr_engine, pdf_processor, rubric_evaluator

CUSTOM_CLASS_OPTIONS = [
    f'Class {class_number}' for class_number in range(6, 13)
]
CUSTOM_SUBJECT_OPTIONS = [
    'Geography',
    'Biology',
    'Economics',
    'Mathematics',
    'Physics',
    'Chemistry',
    'History',
    'Political Science',
    'English',
    'Environmental Science',
    'Other',
]


def format_question_option(question_no: str, question_text: str,
                           limit: int = 100) -> str:
    return data_loader.format_question_option(
        question_no,
        question_text,
        limit=limit,
    )


def _question_reference(question: Dict) -> str:
    return (
        question.get('reference_answer')
        or question.get('reference_ans')
        or question.get('reference')
        or ''
    )


def _question_keywords(question) -> str:
    if isinstance(question, dict):
        return question.get('keywords') or question.get('key_words') or ''
    return question or ''


def _stage_uploaded_file(uploaded_file) -> str:
    suffix = os.path.splitext(getattr(uploaded_file, 'name', ''))[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name


def _load_custom_question_csv(uploaded_file, subject: str) -> List[Dict]:
    path = _stage_uploaded_file(uploaded_file)
    try:
        return data_loader.load_questions_csv(
            path,
            subject=subject,
            paper='custom_upload',
        )
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _run_custom_ocr(file_path: str, subject: str, subject_type: str,
                    key_prefix: str = 'custom'):
    proc_images = pdf_processor.process_file(file_path, dpi=300)
    st.success(f"Processed {len(proc_images)} page(s) at 300 DPI")

    page_texts = []
    all_diagrams = []
    all_smiles = []

    st.subheader("OCR Engine Status")
    for index, image in enumerate(proc_images):
        result = ocr_engine.extract_text_with_confidence(
            image,
            page_number=index + 1,
            total_pages=len(proc_images),
            subject_type=subject_type,
            subject=subject,
        )
        unified_text = (
            result.get('student_answer')
            or result.get('markdown')
            or result.get('unified_text')
        )
        raw_text = (
            unified_text
            or result.get('text', result.get('full_text', ''))
        )
        text = unified_text or ocr_engine.extract_unified_text(raw_text)
        page_texts.append(text)

        diagrams = ocr_engine.normalize_diagrams(result.get('diagrams') or [])
        for diagram in diagrams:
            diagram.setdefault('page_number', index + 1)
            all_diagrams.append(diagram)
        all_smiles.extend(result.get('smiles') or [])

        with st.expander(f"Page {index + 1} OCR Results", expanded=(index == 0)):
            engine = result.get('engine', result.get('method', 'Unknown'))
            confidence = result.get(
                'average_confidence',
                result.get('confidence', 0),
            )

            if 'groq' in str(engine).lower() or 'vlm' in str(engine).lower():
                st.success(f"Active OCR Engine: {engine}")
            elif 'easyocr' in str(engine).lower():
                st.warning(f"Active OCR Engine: {engine}")
            else:
                st.info(f"Active OCR Engine: {engine}")

            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Confidence", f"{confidence:.2f}%")
            with col_b:
                is_bad = result.get('is_illegible', confidence < 40)
                st.metric("Status", "Low Quality" if is_bad else "Legible")

            st.text_area(
                "Unified Page Text",
                text,
                height=150,
                key=f"{key_prefix}_page_text_{index}",
            )

    combined_text = ocr_engine.assemble_page_texts(page_texts)
    return combined_text, all_diagrams, all_smiles


def _manual_custom_question(question_text: str, max_marks: float,
                            selected_class: str, subject: str) -> Dict:
    return {
        'question_no': 'Custom Q1',
        'question_id': 'Custom Q1',
        'question_number': 'Custom Q1',
        'question_text': (question_text or '').strip(),
        'max_marks': max_marks,
        'subject_type': rubric_evaluator.resolve_subject_type(
            subject=subject,
        ),
        'required_diagram_labels': '',
        'required_diagram_label_list': [],
        'class_name': selected_class,
        'class': selected_class,
        'subject': subject,
        'paper': 'custom_upload',
    }


def render_custom_evaluation_mode() -> None:
    st.header("Custom Evaluation (Ad-Hoc Testing)")
    st.caption(
        "Evaluate a custom question and handwritten sheet directly. "
        "No sample_data CSV hierarchy is required."
    )

    selected_question = None
    control_col, answer_col = st.columns([1, 1])

    with control_col:
        st.subheader("1. Evaluation Target")
        target_col, subject_col = st.columns(2)
        with target_col:
            selected_class = st.selectbox(
                "Class / Grade",
                CUSTOM_CLASS_OPTIONS,
                key='custom_class',
            )
        with subject_col:
            subject = st.selectbox(
                "Subject",
                CUSTOM_SUBJECT_OPTIONS,
                key='custom_subject',
            )

        question_source = st.radio(
            "Question Input",
            ("Type Question Manually", "Upload Custom Question CSV"),
            key='custom_question_source',
        )

        if question_source == "Type Question Manually":
            question_text = st.text_area(
                "Question Text",
                height=140,
                key='custom_question_text',
                placeholder="e.g. What do you mean by Geoid? Discuss evidence of Earth's sphericity.",
            )
            max_marks = st.number_input(
                "Max Marks",
                min_value=1.0,
                max_value=100.0,
                value=10.0,
                step=0.5,
                key='custom_max_marks',
            )
            selected_question = _manual_custom_question(
                question_text,
                max_marks,
                selected_class,
                subject,
            )
        else:
            question_csv = st.file_uploader(
                "Upload Custom Question CSV",
                type=['csv'],
                key='custom_question_csv',
            )
            if question_csv is not None:
                try:
                    custom_questions = _load_custom_question_csv(
                        question_csv,
                        subject,
                    )
                except Exception as error:
                    custom_questions = []
                    st.error(f"Could not parse question CSV: {error}")

                if custom_questions:
                    selected_index = st.selectbox(
                        "Select Custom Question",
                        options=list(range(len(custom_questions))),
                        format_func=lambda index: format_question_option(
                            custom_questions[index]['question_no'],
                            custom_questions[index].get('question_text', ''),
                        ),
                        key='custom_csv_question_select',
                    )
                    selected_question = dict(custom_questions[selected_index])
                    selected_question['class_name'] = selected_class
                    selected_question['class'] = selected_class
                    selected_question['subject'] = subject
                    selected_question['paper'] = 'custom_upload'
                    if not selected_question.get('subject_type'):
                        selected_question['subject_type'] = (
                            rubric_evaluator.resolve_subject_type(
                                subject=subject,
                            )
                        )
                    st.caption(
                        f"Max marks: {selected_question.get('max_marks', 5.0):g} | "
                        f"Scoring: {selected_question.get('scoring_mode', 'rubric')}"
                    )
                elif question_csv is not None:
                    st.error(
                        "No valid questions were found in the uploaded CSV."
                    )
            else:
                st.info(
                    "Upload a CSV with question, marks, and optional "
                    "reference_answer/keywords columns."
                )

    with answer_col:
        st.subheader("2. Handwritten Sheet Upload")
        uploaded_file = st.file_uploader(
            "Upload PDF or Image",
            type=['pdf', 'jpg', 'jpeg', 'png'],
            key='custom_answer_file',
        )

        file_path = None
        if uploaded_file is not None:
            file_path = _stage_uploaded_file(uploaded_file)
            st.success(f"Uploaded: {uploaded_file.name}")
            st.subheader("Page Thumbnails")
            try:
                preview_images = pdf_processor.process_file(file_path, dpi=150)
                for index, image in enumerate(preview_images):
                    st.image(
                        image,
                        caption=f"Page {index + 1}",
                        width='stretch',
                    )
            except Exception as error:
                st.error(f"Error loading preview: {error}")

        evaluate_btn = st.button(
            "Evaluate Custom Answer",
            type="primary",
            width='stretch',
        )

    if selected_question:
        question_text = selected_question.get('question_text', '').strip()
        reference_answer = _question_reference(selected_question).strip()
        keyword_text = str(_question_keywords(selected_question)).strip()
        scoring_mode = (
            'Rubric'
            if (reference_answer or keyword_text)
            else 'Zero-Shot LLM'
        )
        st.info(
            f"Target: {selected_class} -> {subject} -> Custom Evaluation | "
            f"Scoring: {scoring_mode}"
        )
        if question_text:
            st.caption(f"Question: {question_text}")
        else:
            st.warning("Enter a question before running the evaluation.")

    if not evaluate_btn:
        st.info(
            "Enter or upload a question, upload a handwritten sheet, then "
            "click 'Evaluate Custom Answer'."
        )
        return

    if not selected_question or not selected_question.get('question_text', '').strip():
        st.error("Please enter or select a custom question first.")
        return
    if not file_path:
        st.error("Please upload a PDF or image first.")
        return

    question = dict(selected_question)
    question['question_text'] = question.get('question_text', '').strip()
    question['class_name'] = selected_class
    question['class'] = selected_class
    question['subject'] = subject
    question['paper'] = 'custom_upload'
    if not question.get('subject_type'):
        question['subject_type'] = rubric_evaluator.resolve_subject_type(
            subject=subject,
        )

    try:
        with st.spinner("Extracting the handwritten sheet..."):
            combined_text, all_diagrams, _ = _run_custom_ocr(
                file_path,
                subject,
                question.get('subject_type', ''),
                key_prefix='custom',
            )

        if not combined_text.strip():
            st.warning(
                "No handwritten text was extracted. Check the sheet preview "
                "and try again."
            )
            return

        eval_result = rubric_evaluator.evaluate_question(
            combined_text,
            question,
            min_words=10,
            diagrams=all_diagrams,
            selected_class=selected_class,
        )

        st.subheader("Custom Evaluation Results")
        qid = question.get('question_no') or 'Custom Q1'
        render_evaluation(
            qid,
            question,
            combined_text,
            eval_result,
            selected_class=selected_class,
            diagrams=all_diagrams,
            source_expanded=True,
            source_label="View extracted answer text",
        )
    finally:
        if file_path:
            try:
                os.unlink(file_path)
            except OSError:
                pass
