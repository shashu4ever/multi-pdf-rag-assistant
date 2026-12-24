import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

# Load GEMINI_API_KEY from the .env file
load_dotenv()
ai = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Read all text from notes.pdf
reader = PdfReader("notes.pdf")
full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

# 2. Cut the text into small overlapping pieces (800 characters each)
chunks = []
for start in range(0, len(full_text), 650):
    piece = full_text[start : start + 800].strip()
    if piece:
        chunks.append(piece)

print(f"Cut PDF into {len(chunks)} pieces. Creating search index...")

# 3. Convert each text piece into a searchable number list (embedding)
vectors = []
for piece in chunks:
    res = ai.models.embed_content(
        model="gemini-embedding-001",
        contents=piece,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    vectors.append(res.embeddings[0].values)

# 4. Save both the text pieces and their number lists in a local folder
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection(name="my_notes")

collection.upsert(
    ids=[f"id_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=vectors,
)

print("Done! Saved search index in the 'chroma_db' folder.")