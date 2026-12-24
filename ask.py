import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(override=True)
api_key = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
ai = genai.Client(api_key=api_key)

# Open the saved search index folder
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_collection(name="my_notes")

# 1. Type your question
question = input("Ask a question about notes.pdf: ")

# 2. Convert your question into numbers and find the 3 closest PDF pieces
q_res = ai.models.embed_content(
    model="gemini-embedding-001",
    contents=question,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
)
matches = collection.query(
    query_embeddings=[q_res.embeddings[0].values],
    n_results=3,
)

best_pieces = "\n\n---\n\n".join(matches["documents"][0])
print(f"\nRetrieved {len(matches['documents'][0])} matching sections from notes.pdf. Generating answer...")

# 3. Hand those 3 pieces + your question to Gemini
prompt = f"""Answer the question using ONLY the notes below.
If the answer is not in the notes, say "I cannot find that in the PDF."

Notes:
{best_pieces}

Question: {question}
"""

reply = ai.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
)

print("\nAnswer:\n", reply.text)