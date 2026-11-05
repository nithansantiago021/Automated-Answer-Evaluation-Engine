import math
import os
import tempfile
from typing import Dict, List, Optional

import streamlit as st

from app_views.evaluation_view import render_evaluation
from src import data_loader, ocr_engine, pdf_processor, rubric_evaluator

SAMPLE_DIR = data_loader.DEFAULT_SAMPLE_DIR
ALL_QUESTIONS = data_loader.ALL_QUESTIONS


def format_question_option(question_no: str, question: Dict, limit: int = 100) -> str:
    return data_loader.format_question_option(
        question_no,
        question.get('question_text', ''),
        limit=limit,
    )


def _as_question_map(questions) -> Dict[str, Dict]:
    if isinstance(questions, dict):
        return dict(questions)
    result = {}
    for question in questions or []:
        qid = question.get('question_no') or question.get('question_id')
        if qid:
            result[qid] = question
    return result


def _distribute_text(text: str, question_ids: List[str]) -> Dict[str, str]:
    words = text.split()
    if not words or not question_ids:
        return {qid: '' for qid in question_ids}

    chunk_size = math.ceil(len(words) / len(question_ids))
    result = {}
    for index, qid in enumerate(question_ids):
        start = index * chunk_size
        end = start + chunk_size if index < len(question_ids) - 1 else len(words)
        result[qid] = ' '.join(words[start:end]).strip()
    return result


def build_question_text_map(page_texts, questions, mode: str,
                            selected_qid: Optional[str] = None,
                            question_blocks: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """
    Map the full multi-page document to the intended question target(s).

    Parsing is performed on the assembled document, never page-by-page, so an
    answer block may span any number of page boundaries.  Missing question tags
    are handled with semantic block matching and then a full-document
    zero-shot fallback, without dropping the remaining questions.
    """
    question_map = _as_question_map(questions)
    if isinstance(page_texts, str):
        page_blocks = [page_texts]
    else:
        page_blocks = [
            text.strip() for text in (page_texts or [])
            if isinstance(text, str) and text.strip()
        ]
    combined_text = ocr_engine.assemble_page_texts(page_blocks)
    if not combined_text:
        return {}

    expected_ids = list(question_map.keys())
    if question_blocks is None:
        question_blocks = ocr_engine.extract_full_document_questions(
            combined_text,
            expected_ids,
            use_groq=False,
        )

    normalized_blocks = rubric_evaluator.normalize_block_map(question_blocks)

    if mode != ALL_QUESTIONS and selected_qid in question_map:
        block = normalized_blocks.get(selected_qid, '')
        if not block.strip():
            match = rubric_evaluator.find_best_semantic_block(
                question_map[selected_qid].get('question_text'),
                normalized_blocks,
            )
            if match['matched']:
                block = match['text']
        return {selected_qid: block.strip() or combined_text}

    if not expected_ids:
        return {}

    matches = rubric_evaluator.match_questions_to_blocks(
        list(question_map.values()),
        normalized_blocks,
    )

    result = {}
    for qid in expected_ids:
        match = matches.get(qid, {})
        text = (match.get('text') or '').strip()
        if not text:
            text = combined_text
        result[qid] = text
    return result


def render_active_question_context(class_name: str, subject: str, paper: str,
                                   questions: List[Dict],
                                   selected_question: Optional[Dict]) -> None:
    """Show the full active Class/Subject/Paper/Question context."""
    st.subheader("Active Question Context")
    hierarchy = f"{class_name} -> {subject} -> {paper}"

    if selected_question:
        max_marks = selected_question.get('max_marks', 5.0)
        scoring_mode = selected_question.get('scoring_mode', 'rubric')
        with st.container(border=True):
            st.markdown(
                f"**{hierarchy} -> {selected_question['question_no']}**"
            )
            st.markdown(selected_question.get('question_text') or 'No question text available.')
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Max Marks", f"{max_marks:g}")
            with col_b:
                st.metric(
                    "Scoring Mode",
                    "Zero-Shot LLM" if scoring_mode == 'zero_shot_llm' else "Rubric",
                )
        return

    with st.container(border=True):
        st.markdown(f"**All Questions - {hierarchy}**")
        for question in questions:
            max_marks = question.get('max_marks', 5.0)
            question_text = question.get('question_text') or 'No question text available.'
            st.markdown(
                f"- **{question['question_no']}** ({max_marks:g} marks): {question_text}"
            )


def render_question_bank_mode() -> None:
    classes = data_loader.get_available_classes(SAMPLE_DIR)
    if not classes:
        st.error("No Class/Grade folders were found under sample_data/.")
        return

    with st.sidebar:
        st.header("Evaluation Target")
        sb_class = st.selectbox("Class / Grade", classes, key="sb_class")
        selected_class = sb_class

        subjects = data_loader.get_available_subjects(selected_class, SAMPLE_DIR)
        if not subjects:
            st.error(f"No subject folders with CSV papers were found in '{sb_class}'.")
            return
        sb_subject = st.selectbox(
            "Subject",
            subjects,
            key=f"sb_subject::{sb_class}",
        )

        papers = data_loader.get_available_papers(sb_class, sb_subject, SAMPLE_DIR)
        if not papers:
            st.error(f"No CSV papers found for {sb_class} -> {sb_subject}.")
            return
        sb_paper = st.selectbox(
            "Question Paper / Assignment",
            papers,
            key=f"sb_paper::{sb_class}::{sb_subject}",
        )

        questions = data_loader.load_paper_questions(
            sb_class,
            sb_subject,
            sb_paper,
            SAMPLE_DIR,
        )
        if not questions:
            st.error(
                f"No questions could be loaded from "
                f"{sb_class}/{sb_subject}/{sb_paper}.csv."
            )
            return

        options = data_loader.get_question_options(
            sb_class,
            sb_subject,
            sb_paper,
            SAMPLE_DIR,
        )
        sb_question = st.selectbox(
            "Question Mapping Mode",
            options,
            key=f"sb_question::{sb_class}::{sb_subject}::{sb_paper}",
        )
        mode_choice = sb_question

        if mode_choice == ALL_QUESTIONS:
            selected_qid = None
            selected_question = None
            target_label = ALL_QUESTIONS
        else:
            selected_index = options.index(mode_choice) - 1
            selected_question = questions[selected_index]
            selected_qid = selected_question['question_no']
            target_label = mode_choice

        st.markdown("---")
        st.caption(f"{len(questions)} question(s) available in this paper.")
        if selected_question and selected_question.get('scoring_mode') == 'zero_shot_llm':
            st.warning(
                "This question has no reference answer/keywords. "
                "Zero-shot LLM scoring will be used."
            )
        st.caption(
            "All Questions mode groups answer text by question tag across the "
            "entire multi-page document."
        )

    st.info(
        f"Target Question Selected: {sb_class} -> {sb_subject} -> "
        f"{sb_paper} -> {target_label}"
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("Upload & Preview")
        uploaded_file = st.file_uploader("Upload PDF or Image", type=['pdf', 'jpg', 'jpeg', 'png'])

        file_path = None
        if uploaded_file is not None:
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                file_path = tmp.name
            st.success(f"Uploaded: {uploaded_file.name}")

            st.subheader("Page Thumbnails")
            try:
                preview_images = pdf_processor.process_file(file_path, dpi=150)
                for index, image in enumerate(preview_images):
                    st.image(image, caption=f"Page {index + 1}", width='stretch')
            except Exception as error:
                st.error(f"Error loading preview: {error}")

        evaluate_btn = st.button("Run Evaluation", type="primary", width='stretch')

    with col2:
        st.header("OCR & Results")
        render_active_question_context(
            sb_class,
            sb_subject,
            sb_paper,
            questions,
            selected_question,
        )

        if not evaluate_btn:
            st.info("Upload a file and click 'Run Evaluation' to start")
            return
        if not file_path:
            st.error("Please upload a PDF or image first.")
            return

        with st.spinner("Processing... This may take a moment"):
            try:
                proc_images = pdf_processor.process_file(file_path, dpi=300)
                st.success(f"Processed {len(proc_images)} page(s) at 300 DPI")
            except Exception as error:
                st.error(f"Error: {error}")
                return

            page_texts = []
            all_diagrams = []
            all_smiles = []
            paper_subject_type = next(
                (
                    question.get('subject_type')
                    for question in questions
                    if question.get('subject_type')
                ),
                '',
            )
            st.subheader("OCR Engine Status")

            for index, image in enumerate(proc_images):
                with st.expander(f"Page {index + 1} OCR Results", expanded=(index == 0)):
                    result = ocr_engine.extract_text_with_confidence(
                        image,
                        page_number=index + 1,
                        total_pages=len(proc_images),
                        subject_type=paper_subject_type,
                        subject=sb_subject,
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
                    text = (
                        unified_text
                        or ocr_engine.extract_unified_text(raw_text)
                    )
                    page_texts.append(text)
                    all_diagrams.extend(
                        ocr_engine.normalize_diagrams(
                            result.get('diagrams') or []
                        )
                    )
                    all_smiles.extend(result.get('smiles') or [])

                    engine = result.get('engine', result.get('method', 'Unknown'))
                    confidence = result.get('average_confidence', result.get('confidence', 0))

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
                        key=f"unified_text_{index}",
                    )

            combined_text = ocr_engine.assemble_page_texts(page_texts)
            expected_question_ids = [question['question_no'] for question in questions]

            with st.spinner("Tagging questions across the full multi-page document..."):
                question_blocks = ocr_engine.extract_full_document_questions(
                    combined_text,
                    expected_question_ids,
                    use_groq=True,
                )

            question_map = build_question_text_map(
                page_texts,
                questions,
                mode_choice,
                selected_qid,
                question_blocks=question_blocks,
            )

            st.subheader("Question Mapping")
            if not combined_text or not question_map:
                st.warning(
                    "No handwritten text was extracted. Check the OCR preview and try again."
                )
                return

            targeted_ids = (
                [selected_qid] if selected_qid else expected_question_ids
            )
            st.success(
                f"Mapped the extracted document to {len(question_map)} question(s)."
            )
            detected = ', '.join(question_blocks.keys()) if question_blocks else 'none'
            st.caption(f"Detected question tags in full document: {detected}")

            missing_tags = [
                qid for qid in targeted_ids
                if not question_blocks.get(qid, '').strip()
            ]
            if missing_tags:
                st.warning(
                    "No explicit question tag found for "
                    + ", ".join(missing_tags)
                    + ". Those questions used semantic/full-document zero-shot fallback."
                )

            if selected_qid and selected_question:
                st.caption(
                    f"Target: {sb_class} -> {sb_subject} -> {sb_paper} -> "
                    f"{format_question_option(selected_qid, selected_question)}"
                )
            else:
                st.caption(
                    "All paper questions matched against their complete multi-page "
                    "answer blocks."
                )

            st.subheader("Evaluation Results")
            questions_by_id = {question['question_no']: question for question in questions}
            for qid in targeted_ids:
                question = questions_by_id.get(qid, {})
                student_text = question_map.get(qid, '')
                if not student_text.strip():
                    st.warning(
                        f"{qid}: No answer block could be matched; "
                        "routed to zero-shot evaluation."
                    )

                eval_result = rubric_evaluator.evaluate_question(
                    student_text,
                    question,
                    min_words=10,
                    diagrams=all_diagrams,
                    selected_class=selected_class,
                )
                render_evaluation(
                    qid,
                    question,
                    student_text,
                    eval_result,
                    selected_class=selected_class,
                    diagrams=all_diagrams,
                )
