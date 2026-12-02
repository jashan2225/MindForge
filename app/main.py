

import streamlit as st
import pymupdf

from app.ai import generate_notes_with_retry, chat_with_pdf
from app.retrieval import build_document_index, retrieve_chunks


# -----------------------------------
# TEXT PROCESSING FUNCTIONS
# -----------------------------------

def clean_text(text):
    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:
        line = " ".join(line.split())

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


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
# APP HEADER
# -----------------------------------

st.title("🧠 MindForge")

st.write("Your personal AI-powered learning workspace.")

st.header("Start Learning")

st.write(
    "Upload your learning material and turn it into structured knowledge."
)


# -----------------------------------
# MATERIAL SELECTION
# -----------------------------------

material_type = st.selectbox(
    "Choose your learning material",
    ["PDF Document", "YouTube Video", "Audio", "Image"]
)

st.divider()

st.subheader("📂 Upload Learning Material")

uploaded_file = None
youtube_url = ""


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

    # Clear previous results and progress
    st.session_state.extracted_text = ""
    st.session_state.ai_notes = ""
    st.session_state.completed_chunks = []
    st.session_state.next_chunk_index = 0

    # Clear previous conversation
    st.session_state.chat_history = []

    # Clear previous document index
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

                    has_text = False

                    for page_number, page in enumerate(
                        doc, start=1
                    ):

                        page_text = page.get_text()

                        cleaned_page_text = clean_text(page_text)

                        if cleaned_page_text:
                            has_text = True

                        extracted_text += (
                            f"\n--- Page {page_number} ---\n"
                        )

                        extracted_text += cleaned_page_text + "\n"

                    if not has_text:
                        raise ValueError(
                            "No readable text found in this PDF."
                        )

                    st.session_state.extracted_text = extracted_text

                finally:

                    doc.close()

            except Exception as error:

                st.error(f"PDF processing failed: {error}")

            # -----------------------------------
            # BUILD DOCUMENT INDEX
            # -----------------------------------

            if st.session_state.extracted_text.strip():

                try:

                    with st.spinner("Building document index..."):

                        chunks, embeddings = build_document_index(
                            st.session_state.extracted_text
                        )

                        st.session_state.document_chunks = chunks

                        st.session_state.document_embeddings = embeddings

                    st.success("Document indexed successfully!")

                    st.write(
                        "Total document chunks:",
                        len(chunks)
                    )

                    st.write(
                        "Embedding shape:",
                        embeddings.shape
                    )

                except Exception as error:

                    st.error(
                        f"Document indexing failed: {error}"
                    )

        else:

            st.info(
                "Processing for this file type will be added soon."
            )

    else:

        st.warning("Please upload your learning material.")


# -----------------------------------
# DISPLAY EXTRACTED PDF TEXT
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

    st.divider()

    st.subheader("✨ AI Study Notes")

    # -----------------------------------
    # AI NOTES GENERATION AND RESUME
    # -----------------------------------

    chunks = split_text(st.session_state.extracted_text)

    total_chunks = len(chunks)

    has_progress = (
        0 < st.session_state.next_chunk_index < total_chunks
    )

    if has_progress:

        st.info(
            f"{st.session_state.next_chunk_index}/{total_chunks} "
            "chunks completed. You can resume generation."
        )

    button_label = (
        "▶️ Resume Generation"
        if has_progress
        else "Generate AI Notes"
    )

    if st.button(button_label):

        # Start fresh if there is no incomplete run
        if not has_progress:

            st.session_state.completed_chunks = []

            st.session_state.next_chunk_index = 0

            st.session_state.ai_notes = ""

        progress_bar = st.progress(
            st.session_state.next_chunk_index / total_chunks
        )

        status = st.empty()

        for index in range(
            st.session_state.next_chunk_index,
            total_chunks
        ):

            status.info(
                f"Generating chunk {index + 1}/{total_chunks}"
            )

            try:

                notes = generate_notes_with_retry(
                    chunks[index],
                    st.secrets["GROQ_API_KEY"]
                )

            except Exception as error:

                status.error(
                    f"Failed at chunk {index + 1}/{total_chunks}"
                )

                st.error(str(error))
                break

            # Save completed chunk
            st.session_state.completed_chunks.append(
                f"## Part {index + 1}\n\n{notes}"
            )

            # Save next chunk position
            st.session_state.next_chunk_index = index + 1

            # Preserve partial notes
            st.session_state.ai_notes = "\n\n".join(
                st.session_state.completed_chunks
            )

            # Update progress bar
            progress_bar.progress(
                st.session_state.next_chunk_index / total_chunks
            )

        else:

            status.success(
                "All notes generated successfully!"
            )


# -----------------------------------
# DISPLAY AND DOWNLOAD AI NOTES
# -----------------------------------

if st.session_state.ai_notes:

    st.divider()

    st.subheader("🧠 AI-Generated Notes")

    st.markdown(st.session_state.ai_notes)

    st.download_button(
        label="📥 Download AI Notes",
        data=st.session_state.ai_notes,
        file_name="mindforge_ai_notes.md",
        mime="text/markdown"
    )


# -----------------------------------
# CHAT WITH PDF USING RAG
# -----------------------------------

if st.session_state.extracted_text.strip():

    st.divider()

    st.subheader("💬 Chat With Your PDF")

    st.write(
        "Ask questions about your uploaded PDF "
        "using intelligent document retrieval."
    )

    # Display previous conversation
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Check whether document index is ready
    index_ready = (
        bool(st.session_state.document_chunks)
        and st.session_state.document_embeddings is not None
    )

    if not index_ready:

        st.warning(
            "Document index is not ready. "
            "Please process your PDF again."
        )

    # Chat input
    question = st.chat_input(
        "Ask something about your PDF...",
        disabled=not index_ready
    )

    if question and question.strip():

        # Display user's question
        with st.chat_message("user"):

            st.markdown(question)

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("Searching your document..."):

                try:

                    # Retrieve relevant chunks
                    results = retrieve_chunks(
                        question,
                        st.session_state.document_chunks,
                        st.session_state.document_embeddings,
                        top_k=3,
                        min_score=0.3
                    )

                    # Check whether relevant information exists
                    if not results:

                        answer = (
                            "I couldn't find sufficiently relevant "
                            "information in your PDF."
                        )

                    else:

                        # Combine retrieved chunks
                        context = "\n\n".join(
                            result["chunk"]
                            for result in results
                        )

                        # RAG debugging information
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
                                f"Chunk {index + 1} score:",
                                result["score"]
                            )

                        # Send retrieved context to Groq
                        answer = chat_with_pdf(
                            question,
                            context,
                            st.secrets["GROQ_API_KEY"],
                            st.session_state.chat_history
                        )

                    # Display AI response
                    st.markdown(answer)

                    # Save user's question
                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": question
                    })

                    # Save AI response
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    st.error(f"Chat failed: {error}")
