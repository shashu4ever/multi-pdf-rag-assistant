from io import BytesIO
import os
import re
import chromadb
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import HashingVectorizer
import streamlit as st


def get_api_key() -> str:
    load_dotenv(override=True)
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            key = ""
    return str(key).strip().strip('"').strip("'")


api_key = get_api_key()
if not api_key:
    st.error("GEMINI_API_KEY not found. Add it in .env locally or Streamlit Cloud Secrets.")
    st.stop()

ai = genai.Client(api_key=api_key)

# Stateless local vectorizer: bypasses ChromaDB's ONNX runtime and API rate limits
vectorizer = HashingVectorizer(
    n_features=512,
    ngram_range=(1, 2),
    norm="l2",
    alternate_sign=False,
)


def embed_texts(texts: list[str]) -> list[list[float]]:
    return vectorizer.transform(texts).toarray().tolist()


db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection(name="my_notes_v3")

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📚")
st.title("📚 Multi-PDF RAG Assistant")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def get_indexed_sources() -> dict[str, int]:
    data = collection.get(include=["metadatas"])
    counts = {}
    for meta in data["metadatas"]:
        if meta and meta.get("source"):
            src = meta["source"]
            counts[src] = counts.get(src, 0) + 1
    return counts


def extract_chunks(file_bytes: bytes, filename: str, chunk_size: int = 1500, overlap: int = 150):
    reader = PdfReader(BytesIO(file_bytes))
    chunks, metadatas = [], []
    step = chunk_size - overlap

    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(piece)
                metadatas.append({"source": filename, "page": page_idx})

    return chunks, metadatas


def hybrid_retrieve(search_text: str, selected_scope: str, top_k: int = 4):
    if selected_scope == "All Documents":
        scoped_data = collection.get(include=["documents", "metadatas"])
    else:
        scoped_data = collection.get(
            where={"source": selected_scope},
            include=["documents", "metadatas"],
        )

    scoped_ids = scoped_data["ids"]
    scoped_docs = scoped_data["documents"]
    scoped_metas = scoped_data["metadatas"]

    if not scoped_ids:
        return []

    doc_map = {
        doc_id: (doc, meta)
        for doc_id, doc, meta in zip(scoped_ids, scoped_docs, scoped_metas)
    }
    candidate_k = min(8, len(scoped_ids))

    # A. Local Vector Similarity Search
    query_vec = embed_texts([search_text])[0]
    if selected_scope == "All Documents":
        vec_matches = collection.query(query_embeddings=[query_vec], n_results=candidate_k)
    else:
        vec_matches = collection.query(
            query_embeddings=[query_vec],
            n_results=candidate_k,
            where={"source": selected_scope},
        )
    vector_ids = vec_matches["ids"][0]

    # B. Local Keyword Search (BM25)
    tokenized_corpus = [tokenize(doc) for doc in scoped_docs]
    query_tokens = tokenize(search_text)
    bm25_ids = []

    if query_tokens and any(tokenized_corpus):
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        bm25_ids = [scoped_ids[i] for i in ranked_indices if scores[i] > 0][:candidate_k]

    # C. Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    for rank, doc_id in enumerate(vector_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (60 + rank + 1)
    for rank, doc_id in enumerate(bm25_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (60 + rank + 1)

    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    results = []
    for doc_id in top_ids:
        doc, meta = doc_map[doc_id]
        meta = meta or {}
        in_vec = doc_id in vector_ids
        in_bm25 = doc_id in bm25_ids
        match_type = (
            "Hybrid (Vector + Keyword)"
            if (in_vec and in_bm25)
            else ("Vector" if in_vec else "Keyword")
        )
        results.append(
            {
                "source": meta.get("source", "Document"),
                "page": meta.get("page", "?"),
                "text": doc,
                "match_type": match_type,
            }
        )
    return results


source_counts = get_indexed_sources()
st.caption(
    f"Local Hybrid Search (Vector + BM25) • **{collection.count()}** chunks across **{len(source_counts)}** document(s)"
)


# Sidebar: Upload, Filter Scope, and Manage Documents
with st.sidebar:
    st.header("1. Add Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Index Uploaded PDFs", disabled=not uploaded_files):
        for pdf in uploaded_files:
            if pdf.name in source_counts:
                st.info(f"{pdf.name} is already indexed (skipped).")
                continue

            with st.spinner(f"Indexing {pdf.name} locally..."):
                chunks, metadatas = extract_chunks(pdf.getvalue(), pdf.name)
                if not chunks:
                    st.warning(f"No selectable text found in {pdf.name} (skipped).")
                    continue

                vectors = embed_texts(chunks)
                collection.upsert(
                    ids=[f"{pdf.name}_chunk_{i}" for i in range(len(chunks))],
                    documents=chunks,
                    embeddings=vectors,
                    metadatas=metadatas,
                )
                st.success(f"Indexed {len(chunks)} chunks from {pdf.name}")
        st.rerun()

    st.divider()
    st.header("2. Search & Manage")

    scope_options = ["All Documents"] + list(source_counts.keys())
    selected_scope = st.selectbox("Search Scope", scope_options)

    if source_counts:
        st.markdown("**Indexed Files:**")
        for doc_name, count in source_counts.items():
            st.caption(f"• {doc_name} ({count} chunks)")

        doc_to_delete = st.selectbox("Remove a Document", list(source_counts.keys()))
        if st.button("Delete Selected Document"):
            collection.delete(where={"source": doc_to_delete})
            st.rerun()

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()


# Main Area: Chat Interface with Follow-Up Memory & Hybrid Citations
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Source Chunks"):
                for src in msg["sources"]:
                    badge = f" — `{src['match_type']}`" if src.get("match_type") else ""
                    st.markdown(f"**{src['source']} (Page {src['page']})**{badge}")
                    st.caption(src["text"])

if question := st.chat_input("Ask a question (or follow-up) about your PDFs..."):
    prior_messages = st.session_state.messages[-4:]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if collection.count() == 0:
            answer = "Your database is empty. Upload and index a PDF in the sidebar first."
            sources = []
            st.warning(answer)
        else:
            with st.spinner("Running hybrid search and generating answer..."):
                prev_user_turns = [m["content"] for m in prior_messages if m["role"] == "user"]
                search_text = f"{prev_user_turns[-1]} — {question}" if prev_user_turns else question

                sources = hybrid_retrieve(search_text, selected_scope, top_k=4)
                context = "\n\n---\n\n".join(
                    f"[{s['source']}, Page {s['page']}]\n{s['text']}" for s in sources
                )
                history_text = "\n".join(
                    f"{m['role'].capitalize()}: {m['content']}" for m in prior_messages
                )

                prompt = f"""Answer the user's question using ONLY the document context below.
Use the recent conversation history only to understand follow-up references (such as "it", "that", or "give an example").
If the answer is not in the context, say "I cannot find that in the selected documents."

Recent Conversation:
{history_text or "None"}

Document Context:
{context}

Current Question: {question}
"""
                reply = ai.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                )
                answer = reply.text

            st.markdown(answer)
            with st.expander("View Source Chunks"):
                for src in sources:
                    st.markdown(f"**{src['source']} (Page {src['page']})** — `{src['match_type']}`")
                    st.caption(src["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )