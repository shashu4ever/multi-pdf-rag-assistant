# Multi-PDF Hybrid RAG Assistant

A Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **ChromaDB**, and the **Google Gemini API**. Upload multiple PDFs, index them locally with rate-limit-aware batching, and ask grounded questions with page-level source citations.

## Key Features
- **Hybrid Search (Semantic + Keyword):** Combines `gemini-embedding-001` vector similarity with local `BM25Okapi` keyword scoring via Reciprocal Rank Fusion (RRF).
- **Multi-PDF Management:** Upload multiple documents, filter queries to a single PDF, inspect chunk counts, or delete indexed files from ChromaDB.
- **Follow-Up Chat Memory:** Preserves recent conversation turns to resolve follow-up references accurately.
- **Grounded Citations:** Displays the exact source filename, page number, and retrieval match type (`Hybrid`, `Semantic`, or `Keyword`) for every answer.

## Setup & Run Locally
1. Clone the repository and open the folder:

git clone https://github.com/shashu4ever/multi-pdf-rag-assistant.git
cd multi-pdf-rag-assistant

2. Create a virtual environment and install dependencies:

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

3. Copy `.env.example` to `.env` and add your Gemini API key:
env
GEMINI_API_KEY=your_actual_api_key

4. Launch the Streamlit app:
streamlit run app.py


