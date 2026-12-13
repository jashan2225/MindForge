
import streamlit as st
import pymupdf

from app.citations import generate_validated_answer

from app.ai import (
    generate_notes_with_retry,
    chat_with_pdf,
    rewrite_query
)

from app.retrieval import (
    build_page_index,
    retrieve_page_chunks
)


# -----------------------------------
# TEXT CLEANING
# -----------------------------------

def clean_text(text):

    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:

        line = " ".join(line.split())

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# -----------------------------------
# TEXT SPLITTING FOR NOTES
# -----------------------------------

def split_text(text, chunk_size=10000):

    chunks = []

    for i in range(0, len(text), chunk_size):

        chunk = text[i:i + chunk_size]

        chunks.append(chunk)

    return chunks


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="MindForge",
    page_icon="🧠",
    layout="wide"
)


# -----------------------------------
# SESSION STATE
# -----------------------------------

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


# -----------------------------------
# APPLICATION HEADER
# -----------------------------------

st.title("🧠 MindForge")

st.write(
    "Your personal AI-powered learning workspace."
)

st.header("Start Learning")

st.write(
    "Upload your learning material and turn it "
    "into structured knowledge."
)


# -----------------------------------
# MATERIAL SELECTION
# -----------------------------------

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


# -----------------------------------
# FILE UPLOAD
# -----------------------------------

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


# -----------------------------------
# START LEARNING
# -----------------------------------

if st.button("🚀 Start Learning"):

    # Reset previous document data

    st.session_state.extracted_text = ""
    st.session_state.document_pages = []
    st.session_state.ai_notes = ""
    st.session_state.completed_chunks = []
    st.session_state.next_chunk_index = 0
    st.session_state.chat_history = []
    st.session_state.document_chunks = []
    st.session_state.document_embeddings = None

    if material_type == "YouTube Video":

        if youtube_url.strip():

            st.success("YouTube link received!")

        else:

            st.warning("Please enter a YouTube URL.")

    elif uploaded_file is not None:

        st.success("File uploaded successfully!")

        st.write("File name:", uploaded_file.name)

        # -----------------------------------
        # PDF TEXT EXTRACTION
        # -----------------------------------

        if material_type == "PDF Document":

            try:

                pdf_bytes = uploaded_file.getvalue()

                doc = pymupdf.open(
                    stream=pdf_bytes,
                    filetype="pdf"
                )

                try:

                    st.write("Total pages:", len(doc))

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

                        # Preserve individual page metadata

                        if cleaned_page_text:

                            pages.append({
                                "page": page_number,
                                "text": cleaned_page_text
                            })

                        # Preserve combined text for notes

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

                    st.session_state.document_pages = pages

                finally:

                    doc.close()

            except Exception as error:

                st.error(
                    f"PDF processing failed: {error}"
                )

            # -----------------------------------
            # BUILD PAGE-AWARE DOCUMENT INDEX
            # -----------------------------------

            if st.session_state.document_pages:

                try:

                    with st.spinner(
                        "Building document index..."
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
                        "Document indexed successfully!"
                    )

                    st.write(
                        "Total document chunks:",
                        len(chunks)
                    )

                    st.write(
                        "Embedding shape:",
                        embeddings.shape
                    )

                    print("\n--- DOCUMENT INDEX DEBUG ---")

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

        else:

            st.info(
                "Processing for this file type "
                "will be added soon."
            )

    else:

        st.warning(
            "Please upload your learning material."
        )


# -----------------------------------
# DISPLAY EXTRACTED TEXT
# -----------------------------------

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

    # -----------------------------------
    # AI STUDY NOTES
    # -----------------------------------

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


# -----------------------------------
# DISPLAY AI NOTES
# -----------------------------------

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


# -----------------------------------
# CHAT WITH PDF USING
# CONVERSATION-AWARE RAG
# -----------------------------------

if st.session_state.extracted_text.strip():

    st.divider()

    st.subheader("💬 Chat With Your PDF")

    st.write(
        "Ask questions about your uploaded PDF "
        "using intelligent document retrieval."
    )

    # -----------------------------------
    # NEW: RETRIEVAL SETTINGS
    # -----------------------------------

    with st.expander(
        "Retrieval settings",
        expanded=True
    ):

        retrieval_strategy = st.radio(
            "Retrieval strategy",
            [
                "Standard Similarity Search",
                "MMR"
            ],
            index=1,
            key="retrieval_strategy"
        )

        use_mmr = (
            retrieval_strategy == "MMR"
        )

        lambda_mult = st.slider(
            "Relevance-diversity balance",
            min_value=0.0,
            max_value=1.0,
            value=0.8,
            step=0.05,
            disabled=not use_mmr,
            key="mmr_lambda"
        )

        st.caption(
            "Lower lambda favors diversity; "
            "higher lambda favors relevance."
        )

        if use_mmr:

            st.caption(
                "MMR retrieves relevant chunks while "
                "reducing repetitive information."
            )

        else:

            st.caption(
                "Standard similarity search retrieves "
                "chunks based on query relevance."
            )

    # -----------------------------------
    # RETRIEVAL CONFIGURATION
    # -----------------------------------

    top_k = 3
    fetch_k = 10
    min_score = 0.3

    # -----------------------------------
    # DISPLAY CHAT HISTORY
    # -----------------------------------

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # -----------------------------------
    # CHECK DOCUMENT INDEX
    # -----------------------------------

    index_ready = (
        bool(st.session_state.document_pages)
        and bool(st.session_state.document_chunks)
        and st.session_state.document_embeddings is not None
    )

    if not index_ready:

        st.warning(
            "Document index is not ready. "
            "Please process your PDF again."
        )

    # -----------------------------------
    # USER QUESTION
    # -----------------------------------

    question = st.chat_input(
        "Ask something about your PDF...",
        disabled=not index_ready
    )

    if question and question.strip():

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching your document..."
            ):

                try:

                    # -----------------------------------
                    # QUERY REWRITING
                    # -----------------------------------

                    search_query = rewrite_query(
                        question,
                        st.session_state.chat_history,
                        st.secrets["GROQ_API_KEY"]
                    )

                    print(
                        "\n--- QUERY REWRITING DEBUG ---"
                    )

                    print(
                        "Original question:",
                        question
                    )

                    print(
                        "Rewritten query:",
                        search_query
                    )

                    # -----------------------------------
                    # NEW: RETRIEVAL STRATEGY DEBUG
                    # -----------------------------------

                    print(
                        "\n--- RETRIEVAL STRATEGY DEBUG ---"
                    )

                    print(
                        "Strategy:",
                        retrieval_strategy
                    )

                    print(
                        "Top K:",
                        top_k
                    )

                    print(
                        "Minimum relevance:",
                        min_score
                    )

                    if use_mmr:

                        print(
                            "Fetch K:",
                            fetch_k
                        )

                        print(
                            "Lambda:",
                            lambda_mult
                        )

                    # -----------------------------------
                    # METADATA-AWARE RETRIEVAL
                    # STANDARD SIMILARITY OR MMR
                    # -----------------------------------

                    results = retrieve_page_chunks(
                        search_query,
                        st.session_state.document_chunks,
                        st.session_state.document_embeddings,
                        top_k=top_k,
                        min_score=min_score,
                        use_mmr=use_mmr,
                        fetch_k=fetch_k,
                        lambda_mult=lambda_mult
                    )

                    # -----------------------------------
                    # HANDLE NO RELEVANT RESULTS
                    # -----------------------------------

                    if not results:

                        print(
                            "\nNo sufficiently relevant "
                            "document chunks found."
                        )

                        answer = (
                            "I couldn't find sufficiently "
                            "relevant information in your PDF."
                        )

                    else:

                        # -----------------------------------
                        # BUILD CONTEXT WITH METADATA
                        # -----------------------------------

                        context = "\n\n".join(
                            f"[Page {result['page']} | "
                            f"Chunk {result['chunk_id']}]\n"
                            f"{result['chunk']}"
                            for result in results
                        )

                        # -----------------------------------
                        # RAG DEBUGGING
                        # -----------------------------------

                        print("\n--- RAG DEBUG ---")

                        print(
                            "Retrieved chunks:",
                            len(results)
                        )

                        print(
                            "Context words:",
                            len(context.split())
                        )

                        for index, result in enumerate(results):

                            print(
                                f"\n--- Retrieved Chunk "
                                f"{index + 1} ---"
                            )

                            print(
                                "Chunk ID:",
                                result["chunk_id"]
                            )

                            print(
                                "Page:",
                                result["page"]
                            )

                            print(
                                "Similarity score:",
                                result["score"]
                            )

                            print("Chunk content:")

                            print(result["chunk"])

                        # -----------------------------------
                        # GENERATE ANSWER WITH CITATION
                        # VALIDATION AND CORRECTION
                        # IMPORTANT: OUTSIDE THE FOR LOOP
                        # -----------------------------------

                        def generate_answer(
                            correction_instruction
                        ):

                            return chat_with_pdf(
                                question,
                                context,
                                st.secrets["GROQ_API_KEY"],
                                st.session_state.chat_history,
                                correction_instruction=(
                                    correction_instruction
                                )
                            )

                        generation_result = (
                            generate_validated_answer(
                                generate_answer=generate_answer,
                                retrieved_chunks=results,
                                max_retries=1
                            )
                        )

                        # Extract validated answer or fallback

                        answer = generation_result["answer"]

                        # -----------------------------------
                        # FINAL GENERATION DEBUG
                        # -----------------------------------

                        print(
                            "\n--- FINAL GENERATION DEBUG ---"
                        )

                        print(
                            "Final status:",
                            generation_result["status"]
                        )

                        print(
                            "Generation attempts:",
                            generation_result["attempts"]
                        )

                    # -----------------------------------
                    # DISPLAY ANSWER
                    # -----------------------------------

                    st.markdown(answer)

                    # -----------------------------------
                    # SAVE CONVERSATION HISTORY
                    # -----------------------------------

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
