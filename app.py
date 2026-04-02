"""
RAG Chatbot - A simple Retrieval-Augmented Generation chatbot with PDF support.

This application allows users to upload PDF documents, processes them into
searchable chunks with embeddings, and answers questions using relevant
context retrieved from the uploaded documents.
"""

import os
import uuid
import numpy as np
from flask import Flask, request, jsonify, render_template, session
from werkzeug.utils import secure_filename
from openai import OpenAI
import PyPDF2

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

app = Flask(__name__)
app.secret_key = os.urandom(24)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXTENSIONS = {"pdf"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# OpenAI client - reads OPENAI_API_KEY from environment automatically
client = OpenAI()

# Model configuration
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

# Chunking configuration
CHUNK_SIZE = 800       # approximate characters per chunk
CHUNK_OVERLAP = 200    # overlap between consecutive chunks

# Number of top chunks to retrieve per query
TOP_K = 5

# ---------------------------------------------------------------------------
# In-memory vector store
# ---------------------------------------------------------------------------
# Each session gets its own store so multiple users don't collide.
# Structure:  { session_id: [ { "text": str, "embedding": list[float] }, ... ] }
vector_stores: dict[str, list[dict]] = {}


def get_store_key() -> str:
    """Return (and lazily create) a unique session key for the current user."""
    if "store_id" not in session:
        session["store_id"] = str(uuid.uuid4())
    return session["store_id"]


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Read a PDF file and return all of its text content as a single string.
    Each page's text is separated by a newline.
    """
    text_parts = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split *text* into overlapping chunks of roughly *chunk_size* characters.

    The overlap ensures that information sitting at a chunk boundary is not
    lost — it will appear in at least two consecutive chunks.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # Only keep chunks that contain meaningful content
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def get_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Call the OpenAI Embeddings API to convert a list of text strings into
    vector embeddings.  Returns a list of float-vectors, one per input text.
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def get_single_embedding(text: str) -> list[float]:
    """Convenience wrapper for embedding a single piece of text."""
    return get_embeddings([text])[0]


# ---------------------------------------------------------------------------
# Vector similarity search
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute the cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


def search_chunks(query: str, store_key: str, top_k: int = TOP_K) -> list[str]:
    """
    Embed the *query*, compare it against every stored chunk embedding,
    and return the *top_k* most similar chunk texts.
    """
    store = vector_stores.get(store_key, [])
    if not store:
        return []

    query_embedding = get_single_embedding(query)

    # Score every chunk
    scored = [
        (cosine_similarity(query_embedding, item["embedding"]), item["text"])
        for item in store
    ]
    # Sort descending by similarity
    scored.sort(key=lambda x: x[0], reverse=True)

    return [text for _, text in scored[:top_k]]


# ---------------------------------------------------------------------------
# LLM answer generation
# ---------------------------------------------------------------------------

def generate_answer(question: str, context_chunks: list[str]) -> str:
    """
    Given a user *question* and a list of relevant *context_chunks*,
    ask the LLM to produce a grounded answer.
    """
    # Build a context block from the retrieved chunks
    context = "\n\n---\n\n".join(context_chunks)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Answer the user's question using "
                "ONLY the provided context. If the context does not contain "
                "enough information to answer, say so honestly. "
                "Cite specific details from the context when possible."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question: {question}"
            ),
        },
    ]

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.3,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    """Return True if the filename has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the main chat page."""
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_pdf():
    """
    Handle PDF file upload:
    1. Save the file to disk
    2. Extract text from the PDF
    3. Chunk the text
    4. Compute embeddings for each chunk
    5. Store chunks + embeddings in the in-memory vector store
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Please upload a valid PDF file"}), 400

    # Save uploaded file
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        # Step 1: Extract text
        text = extract_text_from_pdf(filepath)
        if not text.strip():
            return jsonify({"error": "Could not extract any text from the PDF"}), 400

        # Step 2: Chunk the text
        chunks = chunk_text(text)

        # Step 3: Create embeddings for all chunks in one batch call
        embeddings = get_embeddings(chunks)

        # Step 4: Store in the per-session vector store
        store_key = get_store_key()
        if store_key not in vector_stores:
            vector_stores[store_key] = []

        for chunk, embedding in zip(chunks, embeddings):
            vector_stores[store_key].append({
                "text": chunk,
                "embedding": embedding,
            })

        return jsonify({
            "message": f"Successfully processed '{filename}' — {len(chunks)} chunks indexed.",
            "chunks": len(chunks),
        })

    finally:
        # Clean up the uploaded file — we no longer need it on disk
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route("/chat", methods=["POST"])
def chat():
    """
    Handle a chat message:
    1. Retrieve the most relevant chunks for the question
    2. Pass them as context to the LLM
    3. Return the generated answer
    """
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question"}), 400

    store_key = get_store_key()

    # Check whether any documents have been uploaded
    if store_key not in vector_stores or not vector_stores[store_key]:
        return jsonify({
            "answer": "Please upload a PDF document first so I have something to search through."
        })

    # Retrieve relevant chunks
    relevant_chunks = search_chunks(question, store_key)

    # Generate an answer grounded in those chunks
    answer = generate_answer(question, relevant_chunks)

    return jsonify({"answer": answer})


@app.route("/clear", methods=["POST"])
def clear():
    """Remove all indexed documents for the current session."""
    store_key = get_store_key()
    vector_stores.pop(store_key, None)
    return jsonify({"message": "All documents cleared."})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
