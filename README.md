
# MindForge

MindForge is an AI-powered learning workspace designed to transform learning materials into structured study notes and enable interactive, document-based conversations using Retrieval-Augmented Generation (RAG).

The project focuses on making learning more efficient through artificial intelligence, natural language processing, and semantic information retrieval.

## Features

- PDF text extraction and preprocessing
- AI-generated structured study notes
- Interactive PDF-based question answering
- Conversation history management
- Overlapping text chunking
- Local embedding generation
- Document indexing
- Semantic search using cosine similarity
- Top-K document retrieval
- Relevance-based filtering
- Retrieval-Augmented Generation (RAG)
- Progress tracking during note generation
- Automatic retry mechanism for temporary API failures
- Resume functionality for incomplete note generation
- Downloadable study notes and extracted text

## RAG Architecture

MindForge uses a retrieval-based architecture to provide relevant document context to the language model instead of sending the entire document with every question.

```mermaid
flowchart TD
    A[PDF Upload] --> B[Text Extraction]
    B --> C[Text Preprocessing]
    C --> D[Overlapping Chunking]
    D --> E[Embedding Generation]
    E --> F[Document Index]

    G[User Question] --> H[Query Embedding]
    H --> I[Semantic Search]
    F --> I
    I --> J[Relevance Filtering]
    J --> K[Retrieved Context]
    K --> L[Groq LLM]
    L --> M[Generated Answer]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Application interface |
| PyMuPDF | PDF processing and text extraction |
| Groq API | LLM inference |
| GPT-OSS-20B | Language model |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| NumPy | Vector operations and similarity calculations |

## Retrieval Configuration

| Parameter | Value |
|---|---|
| Chunk size | 150 words |
| Chunk overlap | 30 words |
| Embedding dimensions | 384 |
| Top-K retrieval | 3 chunks |
| Minimum similarity score | 0.3 |
| Similarity metric | Cosine similarity |
| Vector storage | In-memory |

These parameters are currently experimental and may be optimized as development progresses.

## Project Structure

```text
MindForge/
├── app/
│   ├── main.py
│   ├── ai.py
│   ├── embeddings.py
│   └── retrieval.py
├── test_embeddings.py
├── test_retrieval.py
├── test_index.py
├── test_search.py
├── test_groq.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API credentials

Create a `.streamlit` directory in the project root.

Inside it, create a `secrets.toml` file:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

API credentials should never be committed to version control.

### 5. Run the application

```bash
python -m streamlit run app/main.py
```

The embedding model will be downloaded automatically when first required.

## Usage

1. Upload a PDF document.
2. Click Start Learning to extract and index the document.
3. Generate structured AI study notes.
4. Ask questions about the uploaded document.
5. Download generated notes or extracted text.

## Development Roadmap

- [x] PDF text extraction
- [x] AI-powered note generation
- [x] Progress tracking and resume functionality
- [x] PDF-based question answering
- [x] Conversation history
- [x] Embedding generation
- [x] Document indexing
- [x] Semantic search
- [x] Relevance filtering
- [x] Basic RAG integration
- [ ] Conversation-aware retrieval
- [ ] Query rewriting
- [ ] Conversation history optimization
- [ ] Large document optimization
- [ ] Source citations and page references
- [ ] YouTube video processing
- [ ] Audio transcription and processing
- [ ] Image processing
- [ ] User interface improvements
- [ ] Deployment

## Current Limitations

- PDF processing currently requires readable text.
- Document embeddings are stored in memory.
- Context-dependent follow-up questions may fail during retrieval.
- API usage is subject to provider rate limits.
- Retrieval parameters require further evaluation.
- YouTube, audio, and image processing are not yet implemented.

## Project Status

MindForge is currently under active development.

The initial RAG pipeline has been implemented and tested on sample documents. Future development will focus on conversational retrieval, scalability, response quality, and multimodal learning capabilities.

## Project Objective

MindForge is a hands-on AI engineering project focused on exploring large language models, embeddings, semantic search, information retrieval, and the practical implementation of Retrieval-Augmented Generation systems.
