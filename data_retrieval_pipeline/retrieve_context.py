import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

try:
    from openai import OpenAI
except ImportError as exc:
    raise ImportError(
        "The OpenAI Python package is required. Install it with `pip install openai`."
    ) from exc


def log(message: str) -> None:
    """Print a retrieval status message to the terminal."""
    print(f"[retrieval] {message}")


def load_dotenv(dotenv_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file into environment variables."""
    if not dotenv_path.is_file():
        return

    log(f"Loading environment variables from {dotenv_path}")
    with dotenv_path.open("r", encoding="utf-8") as file_handle:
        for line in file_handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def load_env_password(name: str) -> str:
    """Load environment variables needed for API authentication."""
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(f"Missing environment variable: {name}")
    return value


def convert_query_to_embedding(client: OpenAI, query: str, model: str = "text-embedding-3-small") -> List[float]:
    """Convert a text query into an embedding vector using OpenAI."""
    log(f"Converting query to embedding using model '{model}'")
    response = client.embeddings.create(model=model, input=[query])
    embedding = response.data[0].embedding
    log(f"Generated embedding with dimension {len(embedding)}")
    return embedding


def init_pinecone_client(api_key: str):
    """Initialize the Pinecone client using API key."""
    try:
        from pinecone import Pinecone
    except ImportError as exc:
        raise ImportError(
            "The Pinecone client is required. Install it with `pip install pinecone-client`."
        ) from exc

    log("Initializing Pinecone client")
    return Pinecone(api_key=api_key)


def query_pinecone(client, index_name: str, embedding: List[float], top_k: int = 10) -> List[Dict]:
    """Query Pinecone index to find the most similar vectors."""
    log(f"Querying Pinecone index '{index_name}' for top {top_k} similar vectors")
    index = client.Index(index_name)
    
    results = index.query(
        vector=embedding,
        top_k=top_k,
        include_metadata=True
    )
    
    matches = results.get("matches", [])
    log(f"Found {len(matches)} similar vector(s)")
    
    # Convert to dict format with metadata
    retrieved_docs = []
    for i, match in enumerate(matches, 1):
        doc = {
            "rank": i,
            "score": match.get("score", 0),
            "id": match.get("id", ""),
            "source": match.get("metadata", {}).get("source", ""),
            "page": match.get("metadata", {}).get("page", ""),
            "chunk_index": match.get("metadata", {}).get("chunk_index", ""),
            "text": match.get("metadata", {}).get("text", ""),
        }
        retrieved_docs.append(doc)
    
    return retrieved_docs


def save_query_and_embedding(query: str, embedding: List[float], output_dir: Path) -> None:
    """Save the query and its embedding vector to a JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    query_file = output_dir / "query.json"
    
    query_data = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "embedding": embedding,
        "embedding_dimension": len(embedding),
        "model": "text-embedding-3-small",
    }
    
    log(f"Saving query and embedding to {query_file}")
    with query_file.open("w", encoding="utf-8") as f:
        json.dump(query_data, f, indent=2)


def save_retrieved_context(docs: List[Dict], output_dir: Path, filename: str = "context.txt") -> None:
    """Save retrieved documents to a text file with metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    context_file = output_dir / filename
    
    log(f"Writing retrieved context to {context_file}")
    with context_file.open("w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("RETRIEVED CONTEXT - TOP 10 MOST RELEVANT DOCUMENTS\n")
        f.write("=" * 80 + "\n\n")
        
        for doc in docs:
            f.write(f"RANK #{doc['rank']} | Similarity Score: {doc['score']:.4f}\n")
            f.write(f"Source: {doc['source']}\n")
            f.write(f"Page: {doc['page']} | Chunk: {doc['chunk_index']}\n")
            f.write(f"Document ID: {doc['id']}\n")
            f.write("-" * 80 + "\n")
            f.write(f"{doc['text']}\n")
            f.write("\n\n")
    
    log(f"Saved {len(docs)} retrieved document(s) to context.txt")


def build_context_prompt(query: str, docs: List[Dict]) -> str:
    """Build the prompt for the language model based on retrieved context."""
    prompt_lines = [
        "You are a helpful assistant. Use the retrieved context to answer the query accurately.",
        "If the context does not contain the answer, say that the information is not available in the provided documents.",
        "",
        f"Query: {query}",
        "",
        "Context:",
    ]

    for doc in docs:
        prompt_lines.append("---")
        prompt_lines.append(f"Source: {doc['source']}")
        prompt_lines.append(f"Page: {doc['page']} | Chunk: {doc['chunk_index']}")
        prompt_lines.append(doc['text'])

    prompt_lines.append("---")
    prompt_lines.append("\nAnswer: ")
    return "\n".join(prompt_lines)


def generate_answer_from_context(client: OpenAI, query: str, docs: List[Dict], model: str = "gpt-4.1-nano") -> str:
    """Generate a short answer using a small OpenAI model based on the retrieved context."""
    prompt = build_context_prompt(query, docs)
    log(f"Generating answer using model '{model}'")
    response = client.responses.create(model=model, input=prompt)

    if hasattr(response, "output_text"):
        answer = response.output_text
    else:
        answer = ""
        output = getattr(response, "output", None)
        if isinstance(output, list) and output:
            first = output[0]
            if isinstance(first, dict):
                contents = first.get("content", [])
                if isinstance(contents, list):
                    answer = "".join([item.get("text", "") for item in contents if isinstance(item, dict)])
        if not answer:
            answer = str(response)

    answer = answer.strip()
    log("Answer generation complete")
    return answer


def save_response_text(answer: str, output_dir: Path, filename: str = "response.txt") -> None:
    """Save the generated model response to a text file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    response_file = output_dir / filename
    log(f"Saving generated response to {response_file}")
    with response_file.open("w", encoding="utf-8") as f:
        f.write(answer)
    log(f"Saved response to {response_file}")


def save_retrieval_summary(query: str, docs: List[Dict], output_dir: Path, answer: Optional[str] = None) -> None:
    """Save a JSON summary of the retrieval process."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_file = output_dir / "retrieval_summary.json"
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "results_count": len(docs),
        "generated_answer": answer,
        "retrieved_documents": [
            {
                "rank": doc["rank"],
                "score": doc["score"],
                "source": doc["source"],
                "page": doc["page"],
                "chunk_index": doc["chunk_index"],
                "id": doc["id"],
                "text_preview": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
            }
            for doc in docs
        ],
    }
    
    log(f"Saving retrieval summary to {summary_file}")
    with summary_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the RAG pipeline: convert query to embedding, search Pinecone, and retrieve relevant documents."
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="The search query to find relevant documents.",
    )
    parser.add_argument(
        "--pinecone-index",
        type=str,
        default=None,
        help="Pinecone index name. Falls back to INDEX_NAME from .env if omitted.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of most similar documents to retrieve (default: 10).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "retrieval_results",
        help="Directory to save query, results, and context.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4.1-nano",
        help="OpenAI model to generate the final answer (default: gpt-4.1-nano).",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the RAG retrieval pipeline."""
    script_root = Path(__file__).resolve().parent.parent
    dotenv_path = script_root / ".env"
    load_dotenv(dotenv_path)

    args = parse_args()
    query = args.query
    
    # Load credentials
    openai_api_key = load_env_password("OPENAI_API_KEY")
    pinecone_api_key = load_env_password("PINECONE_API_KEY")
    index_name = args.pinecone_index or os.getenv("INDEX_NAME")
    
    if not index_name:
        raise EnvironmentError(
            "Missing Pinecone index name. Set --pinecone-index or INDEX_NAME in .env."
        )
    
    log(f"Starting RAG retrieval pipeline")
    log(f"Query: '{query}'")
    log(f"Using Pinecone index: {index_name}")
    
    # Initialize clients
    openai_client = OpenAI(api_key=openai_api_key)
    pinecone_client = init_pinecone_client(api_key=pinecone_api_key)
    
    # Convert query to embedding
    query_embedding = convert_query_to_embedding(openai_client, query)
    
    # Save query and embedding
    save_query_and_embedding(query, query_embedding, args.output_dir)
    
    # Query Pinecone for similar vectors
    retrieved_docs = query_pinecone(pinecone_client, index_name, query_embedding, top_k=args.top_k)
    
    # Save results
    save_retrieved_context(retrieved_docs, args.output_dir)
    
    # Generate a final answer from the context
    answer = generate_answer_from_context(openai_client, query, retrieved_docs, model=args.model)
    print("\n=== GENERATED ANSWER ===\n")
    print(answer)
    save_response_text(answer, args.output_dir)
    save_retrieval_summary(query, retrieved_docs, args.output_dir, answer=answer)
    
    log(f"RAG retrieval pipeline complete")
    log(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
