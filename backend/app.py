
# Import necessary libraries
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import RAG utility functions
from rag_utils import retrieve, rag


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"


# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")


# ---------------------------------------------------------
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Request validation helper
# ---------------------------------------------------------

def get_request_data():
    """Read and validate the JSON request body."""
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()

    if not query:
        return None, (
            jsonify({
                "error": "A non-empty query is required."
            }),
            400
        )

    return data, None


# ---------------------------------------------------------
# Default and health routes
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """Return a basic API welcome message."""
    return jsonify({
        "service": "AuroraStay RAG API",
        "status": "available"
    })


@rag_api.get("/health")
def health():
    """Return service health and vector-count information."""
    return jsonify({
        "status": "healthy",
        "vectors_stored": vectorstore.index.ntotal
    })


# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 4
    }

    Returns the most relevant policy chunks.
    """
    data, error_response = get_request_data()

    if error_response:
        return error_response

    query = data["query"].strip()
    k = int(data.get("k", 4))

    chunks = retrieve(
        query=query,
        k=k,
        vectorstore=vectorstore
    )

    return jsonify({
        "query": query,
        "k": k,
        "relevant_chunks": chunks
    })


# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 4,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns the generated answer and its supporting chunks.
    """
    data, error_response = get_request_data()

    if error_response:
        return error_response

    query = data["query"].strip()
    k = int(data.get("k", 4))
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = float(data.get("temperature", 0.0))
    top_p = float(data.get("top_p", 1.0))
    max_tokens = int(data.get("max_tokens", 512))

    answer, chunks = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore
    )

    return jsonify({
        "query": query,
        "k": k,
        "model_name": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "relevant_chunks": chunks,
        "answer": answer
    })


# ---------------------------------------------------------
# Answer-only endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 4,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns only the generated answer.
    """
    data, error_response = get_request_data()

    if error_response:
        return error_response

    query = data["query"].strip()
    k = int(data.get("k", 4))
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = float(data.get("temperature", 0.0))
    top_p = float(data.get("top_p", 1.0))
    max_tokens = int(data.get("max_tokens", 512))

    generated_answer, _ = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore
    )

    return jsonify({
        "answer": generated_answer
    })


# ---------------------------------------------------------
# Local development entry point
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(
        host="0.0.0.0",
        port=7860,
        debug=False
    )
