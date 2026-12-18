
import streamlit as st
import pymupdf

from app.citations import generate_validated_answer

from app.ai import (
    generate_notes_with_retry,
    chat_with_pdf
)

from app.query_processor import process_query

from app.retrieval import (
    build_page_index,
    retrieve_multi_query,
    format_context
)

from app.sparse_retrieval import build_sparse_index

from app.token_utils import estimate_tokens


# ===================================
# RETRIEVAL CONFIGURATION
# ===================================

TOP_K = 3
FETCH_K = 10
MAX_CHUNKS = 5
MAX_SUBQUERIES = 3

CONTEXT_TOKEN_BUDGET = 1800

DEFAULT_LAMBDA = 0.8

SINGLE_QUERY_THRESHOLD = 0.30
MULTI_QUERY_THRESHOLD = 0.35

SINGLE_RERANK_THRESHOLD = -6.0
MULTI_RERANK_THRESHOLD = -5.0

HYBRID_MIN_SCORE = 0.30
HYBRID_RERANK_THRESHOLD = -6.0


# ===================================
# TEXT CLEANING
# ===================================

def clean_text(text):

    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:

        line = " ".join(line.split())

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# ===================================
# TEXT SPLITTING FOR NOTES
# ===================================

def split_text(text, chunk_size=10000):

    chunks = []

    for i in range(0, len(text), chunk_size):

        chunk = text[i:i + chunk_size]

        chunks.append(chunk)

    return chunks


# ===================================
# PAGE CONFIGURATION
# ===================================

st.set_page_config(
    page_title="MindForge",
    page_icon="🧠",
    layout="wide"
)


# ===================================
# SESSION STATE
# ===================================

if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = ""

if "document_pages" not in st.session_state:
    st.session_state.document_pages = []

if "ai_notes" not in st.session_state:
    st.session_state.ai_notes = ""

if "completed_chunks" not in st.session_state:
    st.session_state.completed_chunks = []

if "next_chunk_index" not in st.session_state:
    st.session_state.next_chunk_index = 0

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = []

if "document_embeddings" not in st.session_state:
    st.session_state.document_embeddings = None

# NEW: Store the sparse BM25 index.

if "document_bm25_index" not in st.session_state:
    st.session_state.document_bm25_index = None


# ===================================
# APPLICATION HEADER
# ===================================

st.title("🧠 MindForge")

st.write(
    "Your personal AI-powered learning workspace."
)

st.header("Start Learning")

st.write(
    "Upload your learning material and turn it "
    "into structured knowledge."
)


# ===================================
# MATERIAL SELECTION
# ===================================

material_type = st.selectbox(
    "Choose your learning material",
    [
        "PDF Document",
        "YouTube Video",
        "Audio",
        "Image"
    ]
)

st.divider()

st.subheader("📂 Upload Learning Material")

uploaded_file = None

youtube_url = ""


# ===================================
# FILE UPLOAD
# ===================================

if material_type == "PDF Document":

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

elif material_type == "Audio":

    uploaded_file = st.file_uploader(
        "Upload your Audio",
        type=["mp3", "wav", "m4a"]
    )

elif material_type == "Image":

    uploaded_file = st.file_uploader(
        "Upload your Image",
        type=["png", "jpg", "jpeg"]
    )

elif material_type == "YouTube Video":

    youtube_url = st.text_input(
        "Enter YouTube Video URL"
    )


# ===================================
# START LEARNING
# ===================================

if st.button("🚀 Start Learning"):

    # Reset previous document data.

    st.session_state.extracted_text = ""
    st.session_state.document_pages = []
    st.session_state.ai_notes = ""
    st.session_state.completed_chunks = []
    st.session_state.next_chunk_index = 0
    st.session_state.chat_history = []
    st.session_state.document_chunks = []
    st.session_state.document_embeddings = None

    # NEW: Reset the previous BM25 index.

    st.session_state.document_bm25_index = None

    if material_type == "YouTube Video":

        if youtube_url.strip():

            st.success("YouTube link received!")

            st.info(
                "YouTube processing will be added soon."
            )

        else:

            st.warning(
                "Please enter a YouTube URL."
            )

    elif uploaded_file is not None:

        st.success(
            "File uploaded successfully!"
        )

        st.write(
            "File name:",
            uploaded_file.name
        )

        # ===================================
        # PDF TEXT EXTRACTION
        # ===================================

        if material_type == "PDF Document":

            try:

                pdf_bytes = uploaded_file.getvalue()

                doc = pymupdf.open(
                    stream=pdf_bytes,
                    filetype="pdf"
                )

                try:

                    st.write(
                        "Total pages:",
                        len(doc)
                    )

                    extracted_text = ""

                    pages = []

                    for page_number, page in enumerate(
                        doc,
                        start=1
                    ):

                        page_text = page.get_text()

                        cleaned_page_text = clean_text(
                            page_text
                        )

                        # Preserve page metadata.

                        if cleaned_page_text:

                            pages.append({
                                "page": page_number,
                                "text": cleaned_page_text
                            })

                        # Combined text for notes.

                        extracted_text += (
                            f"\n--- Page {page_number} ---\n"
                        )

                        extracted_text += (
                            cleaned_page_text + "\n"
                        )

                    if not pages:

                        raise ValueError(
                            "No readable text found in this PDF."
                        )

                    st.session_state.extracted_text = (
                        extracted_text
                    )

                    st.session_state.document_pages = (
                        pages
                    )

                finally:

                    doc.close()

            except Exception as error:

                st.error(
                    f"PDF processing failed: {error}"
                )

            # ===================================
            # BUILD DOCUMENT INDEXES
            # ===================================

            if st.session_state.document_pages:

                try:

                    with st.spinner(
                        "Building semantic document index..."
                    ):

                        chunks, embeddings = (
                            build_page_index(
                                st.session_state.document_pages
                            )
                        )

                        st.session_state.document_chunks = (
                            chunks
                        )

                        st.session_state.document_embeddings = (
                            embeddings
                        )

                    st.success(
                        "Semantic index created successfully!"
                    )

                    st.write(
                        "Total document chunks:",
                        len(chunks)
                    )

                    st.write(
                        "Embedding shape:",
                        embeddings.shape
                    )

                    print(
                        "\n--- DOCUMENT INDEX DEBUG ---"
                    )

                    print(
                        "Pages with readable text:",
                        len(st.session_state.document_pages)
                    )

                    print(
                        "Total chunks:",
                        len(chunks)
                    )

                    print(
                        "Embedding shape:",
                        embeddings.shape
                    )

                except Exception as error:

                    st.error(
                        f"Document indexing failed: {error}"
                    )

                # ===================================
                # NEW: BUILD BM25 SPARSE INDEX
                # ===================================

                if (
                    st.session_state.document_chunks
                    and st.session_state.document_embeddings
                    is not None
                ):

                    try:

                        with st.spinner(
                            "Building BM25 keyword index..."
                        ):

                            bm25_index = build_sparse_index(
                                st.session_state.document_chunks
                            )

                            st.session_state.document_bm25_index = (
                                bm25_index
                            )

                        st.success(
                            "BM25 index created successfully!"
                        )

                        print(
                            "\n--- BM25 INDEX DEBUG ---"
                        )

                        print(
                            "Indexed chunks:",
                            bm25_index.corpus_size
                        )

                    except Exception as error:

                        st.session_state.document_bm25_index = None

                        st.warning(
                            "BM25 indexing failed. "
                            "Dense retrieval is still available."
                        )

                        print(
                            "BM25 indexing error:",
                            error
                        )

        else:

            st.info(
                "Processing for this file type "
                "will be added soon."
            )

    else:

        st.warning(
            "Please upload your learning material."
        )


# ===================================
# DISPLAY EXTRACTED TEXT
# ===================================

if st.session_state.extracted_text.strip():

    st.divider()

    st.subheader("📄 Extracted PDF Text")

    st.text_area(
        "Extracted Text",
        st.session_state.extracted_text,
        height=400
    )

    st.download_button(
        label="📥 Download Extracted Text",
        data=st.session_state.extracted_text,
        file_name="mindforge_extracted_text.txt",
        mime="text/plain"
    )

    # ===================================
    # AI STUDY NOTES
    # ===================================

    st.divider()

    st.subheader("✨ AI Study Notes")

    chunks = split_text(
        st.session_state.extracted_text
    )

    total_chunks = len(chunks)

    has_progress = (
        0 < st.session_state.next_chunk_index
        < total_chunks
    )

    if has_progress:

        st.info(
            f"{st.session_state.next_chunk_index}/"
            f"{total_chunks} chunks completed. "
            "You can resume generation."
        )

    button_label = (
        "▶️ Resume Generation"
        if has_progress
        else "Generate AI Notes"
    )

    if st.button(button_label):

        if not has_progress:

            st.session_state.completed_chunks = []
            st.session_state.next_chunk_index = 0
            st.session_state.ai_notes = ""

        progress_bar = st.progress(
            st.session_state.next_chunk_index
            / total_chunks
        )

        status = st.empty()

        for index in range(
            st.session_state.next_chunk_index,
            total_chunks
        ):

            status.info(
                f"Generating chunk "
                f"{index + 1}/{total_chunks}"
            )

            try:

                notes = generate_notes_with_retry(
                    chunks[index],
                    st.secrets["GROQ_API_KEY"]
                )

            except Exception as error:

                status.error(
                    f"Failed at chunk "
                    f"{index + 1}/{total_chunks}"
                )

                st.error(str(error))

                break

            st.session_state.completed_chunks.append(
                f"## Part {index + 1}\n\n{notes}"
            )

            st.session_state.next_chunk_index = (
                index + 1
            )

            st.session_state.ai_notes = "\n\n".join(
                st.session_state.completed_chunks
            )

            progress_bar.progress(
                st.session_state.next_chunk_index
                / total_chunks
            )

        else:

            status.success(
                "All notes generated successfully!"
            )


# ===================================
# DISPLAY AI NOTES
# ===================================

if st.session_state.ai_notes:

    st.divider()

    st.subheader("🧠 AI-Generated Notes")

    st.markdown(
        st.session_state.ai_notes
    )

    st.download_button(
        label="📥 Download AI Notes",
        data=st.session_state.ai_notes,
        file_name="mindforge_ai_notes.md",
        mime="text/markdown"
    )


# ===================================
# CHAT WITH PDF
# ===================================

if st.session_state.extracted_text.strip():

    st.divider()

    st.subheader("💬 Chat With Your PDF")

    st.write(
        "Ask questions about your uploaded PDF "
        "using intelligent document retrieval."
    )

    # ===================================
    # RETRIEVAL SETTINGS
    # ===================================

    with st.expander(
        "Retrieval settings",
        expanded=True
    ):

        retrieval_strategy = st.radio(
            "Retrieval strategy",
            [
                "Standard Similarity Search",
                "MMR",
                "Multi-Query MMR",
                "Cross-Encoder",
                "Multi-Query Cross-Encoder",
                "Hybrid + Cross-Encoder",
                "Multi-Query Hybrid + Cross-Encoder"
            ],
            index=4,
            key="retrieval_strategy"
        )

        # ===================================
        # STRATEGY FLAGS
        # ===================================

        use_mmr = retrieval_strategy in [
            "MMR",
            "Multi-Query MMR"
        ]

        use_multi_query = retrieval_strategy in [
            "Multi-Query MMR",
            "Multi-Query Cross-Encoder",
            "Multi-Query Hybrid + Cross-Encoder"
        ]

        use_reranker = retrieval_strategy in [
            "Cross-Encoder",
            "Multi-Query Cross-Encoder",
            "Hybrid + Cross-Encoder",
            "Multi-Query Hybrid + Cross-Encoder"
        ]

        # NEW: Enable hybrid retrieval.

        use_hybrid = retrieval_strategy in [
            "Hybrid + Cross-Encoder",
            "Multi-Query Hybrid + Cross-Encoder"
        ]

        # ===================================
        # SEMANTIC THRESHOLD
        # ===================================

        if use_hybrid:

            default_min_score = HYBRID_MIN_SCORE

            similarity_slider_key = (
                "multi_hybrid_min_score"
                if use_multi_query
                else "single_hybrid_min_score"
            )

        else:

            default_min_score = (
                MULTI_QUERY_THRESHOLD
                if use_multi_query
                else SINGLE_QUERY_THRESHOLD
            )

            similarity_slider_key = (
                "multi_query_min_score"
                if use_multi_query
                else "single_query_min_score"
            )

        min_score = st.slider(
            "Minimum similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=default_min_score,
            step=0.05,
            key=similarity_slider_key
        )

        st.caption(
            "Higher thresholds filter weaker semantic "
            "matches but may exclude relevant information."
        )

        # ===================================
        # MMR CONFIGURATION
        # ===================================

        lambda_mult = DEFAULT_LAMBDA

        if use_mmr:

            lambda_mult = st.slider(
                "Relevance-diversity balance",
                min_value=0.0,
                max_value=1.0,
                value=DEFAULT_LAMBDA,
                step=0.05,
                key="mmr_lambda"
            )

            st.caption(
                "Lower lambda favors diversity; "
                "higher lambda favors relevance."
            )

        # ===================================
        # HYBRID CONFIGURATION
        # ===================================

        if use_hybrid:

            st.info(
                "Hybrid retrieval combines semantic "
                "search and BM25 keyword search using "
                "Reciprocal Rank Fusion."
            )

            st.caption(
                f"Dense candidates: {FETCH_K} | "
                f"BM25 candidates: {FETCH_K} | "
                f"Fused candidate limit: {FETCH_K}"
            )

            st.caption(
                "The similarity threshold applies only "
                "to semantic retrieval, not BM25."
            )

        # ===================================
        # CROSS-ENCODER CONFIGURATION
        # ===================================

        if use_hybrid:

            rerank_threshold = HYBRID_RERANK_THRESHOLD

            rerank_slider_key = (
                "multi_hybrid_rerank_threshold"
                if use_multi_query
                else "single_hybrid_rerank_threshold"
            )

        else:

            rerank_threshold = (
                MULTI_RERANK_THRESHOLD
                if use_multi_query
                else SINGLE_RERANK_THRESHOLD
            )

            rerank_slider_key = (
                "multi_query_rerank_threshold"
                if use_multi_query
                else "single_query_rerank_threshold"
            )

        if use_reranker:

            rerank_threshold = st.slider(
                "Cross-encoder relevance threshold",
                min_value=-12.0,
                max_value=10.0,
                value=rerank_threshold,
                step=0.5,
                key=rerank_slider_key
            )

            st.caption(
                "Higher reranking thresholds apply "
                "stricter relevance filtering. "
                "These scores are not probabilities."
            )

            st.info(
                "Cross-encoder reranking evaluates "
                "the relationship between each search "
                "query and its retrieved candidate chunks."
            )

            st.caption(
                f"Candidate pool: {FETCH_K} | "
                f"Top K per query: {TOP_K}"
            )

        # ===================================
        # MULTI-QUERY CONFIGURATION
        # ===================================

        if use_multi_query:

            st.info(
                "Complex questions may be decomposed "
                "into multiple focused search queries."
            )

            st.caption(
                f"Maximum subqueries: {MAX_SUBQUERIES} | "
                f"Maximum final chunks: {MAX_CHUNKS}"
            )

        else:

            st.caption(
                f"Maximum final chunks: {TOP_K}"
            )

        st.caption(
            f"Estimated context token budget: "
            f"{CONTEXT_TOKEN_BUDGET}"
        )

    # ===================================
    # DISPLAY CHAT HISTORY
    # ===================================

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(
                message["content"]
            )

    # ===================================
    # CHECK DOCUMENT INDEXES
    # ===================================

    dense_index_ready = (
        bool(st.session_state.document_pages)
        and bool(st.session_state.document_chunks)
        and st.session_state.document_embeddings
        is not None
    )

    bm25_index = st.session_state.document_bm25_index

    sparse_index_ready = (
        bm25_index is not None
        and bm25_index.corpus_size
        == len(st.session_state.document_chunks)
    )

    index_ready = (
        dense_index_ready
        and (
            not use_hybrid
            or sparse_index_ready
        )
    )

    if not dense_index_ready:

        st.warning(
            "Document index is not ready. "
            "Please process your PDF again."
        )

    elif use_hybrid and not sparse_index_ready:

        st.warning(
            "BM25 index is not ready. "
            "Process your PDF again or select "
            "a dense retrieval strategy."
        )

    # ===================================
    # USER QUESTION
    # ===================================

    question = st.chat_input(
        "Ask something about your PDF...",
        disabled=not index_ready
    )

    if question and question.strip():

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Processing your question..."
            ):

                try:

                    api_key = st.secrets["GROQ_API_KEY"]

                    # ===================================
                    # UNIFIED QUERY PROCESSING
                    # ===================================

                    query_result = process_query(
                        question=question,
                        chat_history=(
                            st.session_state.chat_history
                        ),
                        api_key=api_key,
                        max_subqueries=MAX_SUBQUERIES,
                        allow_decomposition=use_multi_query
                    )

                    query_status = query_result["status"]

                    search_query = query_result[
                        "rewritten_query"
                    ]

                    search_queries = query_result[
                        "search_queries"
                    ]

                    print(
                        "\n--- QUERY PROCESSING RESULT ---"
                    )

                    print(
                        "Original question:",
                        question
                    )

                    print(
                        "Processing status:",
                        query_status
                    )

                    print(
                        "Requires history:",
                        query_result["requires_history"]
                    )

                    print(
                        "Requires decomposition:",
                        query_result["requires_decomposition"]
                    )

                    print(
                        "Rewritten query:",
                        search_query
                    )

                    print(
                        "Total search queries:",
                        len(search_queries)
                    )

                    # ===================================
                    # HANDLE CLARIFICATION
                    # ===================================

                    if query_status == "needs_clarification":

                        answer = query_result[
                            "clarification_message"
                        ]

                        print(
                            "\n--- CLARIFICATION REQUIRED ---"
                        )

                        print(
                            "Clarification message:",
                            answer
                        )

                        print(
                            "Skipping document retrieval "
                            "and answer generation."
                        )

                    else:

                        # ===================================
                        # SEARCH QUERIES DEBUG
                        # ===================================

                        print(
                            "\n--- SEARCH QUERIES DEBUG ---"
                        )

                        for index, query in enumerate(
                            search_queries,
                            start=1
                        ):

                            print(
                                f"Query {index}:",
                                query
                            )

                        # ===================================
                        # RETRIEVAL CONFIGURATION
                        # ===================================

                        max_final_chunks = (
                            MAX_CHUNKS
                            if use_multi_query
                            else TOP_K
                        )

                        print(
                            "\n--- RETRIEVAL STRATEGY DEBUG ---"
                        )

                        print(
                            "Strategy:",
                            retrieval_strategy
                        )

                        print(
                            "Multi-query enabled:",
                            use_multi_query
                        )

                        print(
                            "MMR enabled:",
                            use_mmr
                        )

                        print(
                            "Cross-encoder enabled:",
                            use_reranker
                        )

                        print(
                            "Hybrid enabled:",
                            use_hybrid
                        )

                        print(
                            "Top K per query:",
                            TOP_K
                        )

                        print(
                            "Minimum relevance:",
                            min_score
                        )

                        print(
                            "Maximum final chunks:",
                            max_final_chunks
                        )

                        print(
                            "Context token budget:",
                            CONTEXT_TOKEN_BUDGET
                        )

                        if use_mmr:

                            print(
                                "Fetch K:",
                                FETCH_K
                            )

                            print(
                                "Lambda:",
                                lambda_mult
                            )

                        if use_hybrid:

                            print(
                                "Dense candidate limit:",
                                FETCH_K
                            )

                            print(
                                "BM25 candidate limit:",
                                FETCH_K
                            )

                        if use_reranker:

                            print(
                                "Cross-encoder candidate pool:",
                                FETCH_K
                            )

                            print(
                                "Reranking threshold:",
                                rerank_threshold
                            )

                        # ===================================
                        # UNIFIED RETRIEVAL PIPELINE
                        # ===================================

                        results = retrieve_multi_query(
                            queries=search_queries,
                            chunks=(
                                st.session_state.document_chunks
                            ),
                            embeddings=(
                                st.session_state.document_embeddings
                            ),
                            top_k=TOP_K,
                            min_score=min_score,
                            use_mmr=use_mmr,
                            fetch_k=FETCH_K,
                            lambda_mult=lambda_mult,
                            max_chunks=max_final_chunks,
                            context_token_budget=(
                                CONTEXT_TOKEN_BUDGET
                            ),
                            use_reranker=use_reranker,
                            rerank_threshold=rerank_threshold,

                            # NEW: Hybrid retrieval parameters.

                            use_hybrid=use_hybrid,
                            bm25_index=(
                                st.session_state.document_bm25_index
                            )
                        )

                        # ===================================
                        # HANDLE EMPTY RETRIEVAL
                        # ===================================

                        if not results:

                            answer = (
                                "I couldn't find sufficiently "
                                "relevant information in your PDF."
                            )

                            print(
                                "\n--- RETRIEVAL REJECTED ---"
                            )

                            print(
                                "No sufficiently relevant "
                                "chunks were retrieved."
                            )

                        else:

                            # ===================================
                            # BUILD CONTEXT WITH METADATA
                            # ===================================

                            context = format_context(
                                results
                            )

                            context_tokens = estimate_tokens(
                                context
                            )

                            print(
                                "\n--- FINAL CONTEXT DEBUG ---"
                            )

                            print(
                                "Retrieved chunks:",
                                len(results)
                            )

                            print(
                                "Context words:",
                                len(context.split())
                            )

                            print(
                                "Estimated context tokens:",
                                context_tokens
                            )

                            print(
                                "Retrieved pages:",
                                sorted({
                                    result["page"]
                                    for result in results
                                })
                            )

                            for result in results:

                                print(
                                    "\nChunk ID:",
                                    result["chunk_id"]
                                )

                                print(
                                    "Page:",
                                    result["page"]
                                )

                                # Handle missing semantic scores.

                                semantic_score = result.get(
                                    "score"
                                )

                                print(
                                    "Similarity score:",
                                    semantic_score
                                    if semantic_score is not None
                                    else "N/A"
                                )

                                # NEW: Hybrid retrieval metadata.

                                if use_hybrid:

                                    print(
                                        "BM25 score:",
                                        result.get("bm25_score")
                                    )

                                    print(
                                        "RRF score:",
                                        result.get("rrf_score")
                                    )

                                # Cross-encoder metadata.

                                if "rerank_score" in result:

                                    print(
                                        "Rerank score:",
                                        result["rerank_score"]
                                    )

                                if "rerank_scores" in result:

                                    print(
                                        "Per-query rerank scores:",
                                        result["rerank_scores"]
                                    )

                                print(
                                    "Matched queries:",
                                    result.get(
                                        "matched_queries",
                                        []
                                    )
                                )

                                print("Chunk content:")

                                print(
                                    result["chunk"]
                                )

                            # ===================================
                            # ANSWER GENERATION
                            # ===================================

                            def generate_answer(
                                correction_instruction
                            ):

                                return chat_with_pdf(
                                    question=question,
                                    pdf_text=context,
                                    api_key=api_key,
                                    chat_history=(
                                        st.session_state.chat_history
                                    ),
                                    correction_instruction=(
                                        correction_instruction
                                    )
                                )

                            # ===================================
                            # CITATION VALIDATION AND CORRECTION
                            # ===================================

                            generation_result = (
                                generate_validated_answer(
                                    generate_answer=(
                                        generate_answer
                                    ),
                                    retrieved_chunks=results,
                                    max_retries=1
                                )
                            )

                            answer = generation_result[
                                "answer"
                            ]

                            print(
                                "\n--- GENERATION RESULT ---"
                            )

                            print(
                                "Status:",
                                generation_result["status"]
                            )

                            print(
                                "Attempts:",
                                generation_result["attempts"]
                            )

                    # ===================================
                    # DISPLAY ANSWER
                    # ===================================

                    st.markdown(answer)

                    # ===================================
                    # UPDATE CHAT HISTORY
                    # ===================================

                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": question
                    })

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    st.error(
                        f"Chat failed: {error}"
                    )
