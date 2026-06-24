import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from openai import OpenAI
except ImportError as exc:
    raise ImportError(
        "The OpenAI Python package is required. Install it with `pip install openai`."
    ) from exc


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

try:
    from pinecone import PineconeClient
except ImportError:
    PineconeClient = None

from pypdf import PdfReader


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"
LOCAL_STORE_FILENAME = "embeddings.jsonl"


def log(message: str) -> None:
    """Print a pipeline status message to the terminal."""
    print(f"[pipeline] {message}")


def load_env_password(name: str) -> str:
    """Load environment variables needed for API authentication."""
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(f"Missing environment variable: {name}")
    return value


def list_pdf_files(pdf_directory: Path) -> List[Path]:
    """Return all PDF files from the given directory."""
    log(f"Scanning for PDF files in {pdf_directory}")
    pdf_files = sorted([p for p in pdf_directory.glob("*.pdf") if p.is_file()])
    log(f"Found {len(pdf_files)} PDF file(s)")
    return pdf_files


def extract_pages(pdf_path: Path) -> Iterable[Tuple[int, str]]:
    """Yield each page number and raw text from a PDF file."""
    log(f"Reading pages from {pdf_path.name}")
    reader = PdfReader(pdf_path)
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        yield page_index, text


def clean_text(text: str) -> str:
    """Normalize and clean extracted text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"[\n\u2028\u2029]+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = text.strip()
    text = re.sub(r" {2,}", " ", text)
    return text


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split cleaned text into overlapping chunks based on word count."""
    if not text:
        return []

    words = text.split()
    if not words:
        return []

    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap

    log(f"Created {len(chunks)} chunk(s) from page text")
    return chunks


def create_embeddings(
    client: OpenAI,
    texts: List[str],
    model: str = DEFAULT_OPENAI_MODEL,
) -> List[List[float]]:
    """Use OpenAI embeddings API to convert chunks to embeddings."""
    log(f"Requesting embeddings for {len(texts)} chunk(s) using model '{model}'")
    response = client.embeddings.create(model=model, input=texts)
    embeddings = [item.embedding for item in response.data]
    log(f"Received {len(embeddings)} embedding vector(s)")
    return embeddings


def ensure_local_directory(output_dir: Path) -> None:
    """Create the local output directory if it does not exist."""
    if not output_dir.exists():
        log(f"Creating directory {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)


def persist_locally(records: List[Dict], output_path: Path, overwrite: bool = False) -> None:
    """Write records to a local JSONL file."""
    ensure_local_directory(output_path.parent)
    mode = "w" if overwrite else "a"
    if overwrite:
        log(f"Overwriting local embeddings file at {output_path}")
    else:
        log(f"Appending to local embeddings file at {output_path}")

    with output_path.open(mode, encoding="utf-8") as out_file:
        for record in records:
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    log(f"Persisted {len(records)} record(s) locally")


def init_pinecone_client(api_key: str, environment: str) -> "PineconeClient":
    """Initialize the Pinecone client using environment credentials."""
    if PineconeClient is None:
        raise ImportError(
            "Pinecone client is required for Pinecone uploads. Install it with `pip install pinecone-client`."
        )
    log("Initializing Pinecone client")
    return PineconeClient(api_key=api_key, environment=environment)


def ensure_pinecone_index(
    client: "PineconeClient",
    index_name: str,
    dimension: int,
    metric: str = "cosine",
) -> None:
    """Create the Pinecone index if it does not already exist."""
    log(f"Ensuring Pinecone index '{index_name}' exists")
    if not hasattr(client, "indexes"):
        raise RuntimeError("The Pinecone client does not expose index management APIs.")

    existing = client.indexes.list()
    if index_name not in existing:
        log(f"Creating Pinecone index '{index_name}' with dimension {dimension}")
        client.indexes.create(name=index_name, dimension=dimension, metric=metric)
    else:
        log(f"Pinecone index '{index_name}' already exists")


def push_to_pinecone(
    client: "PineconeClient",
    index_name: str,
    records: List[Dict],
) -> None:
    """Upload vector records to the Pinecone index."""
    log(f"Pushing {len(records)} vectors to Pinecone index '{index_name}'")
    index = client.index(index_name)
    vectors = []

    for record in records:
        vectors.append(
            (
                record["id"],
                record["embedding"],
                {
                    "source": record["source"],
                    "page": record["page"],
                    "chunk_index": record["chunk_index"],
                    "text": record["text"],
                },
            )
        )

    index.upsert(vectors=vectors)
    log(f"Finished pushing vectors to Pinecone index '{index_name}'")


def build_pipeline(
    pdf_dir: Path,
    output_dir: Path,
    chunk_size: int,
    overlap: int,
    embed_model: str,
    pinecone_index: Optional[str] = None,
    overwrite_local: bool = False,
) -> None:
    """Coordinate the full PDF-to-embeddings pipeline."""
    script_root = Path(__file__).resolve().parent.parent
    dotenv_path = script_root / ".env"
    load_dotenv(dotenv_path)

    log("Starting the PDF embeddings pipeline")
    openai_api_key = load_env_password("OPENAI_API_KEY")
    openai_client = OpenAI(api_key=openai_api_key)
    pdf_files = list_pdf_files(pdf_dir)

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    ensure_local_directory(output_dir)
    output_path = output_dir / LOCAL_STORE_FILENAME
    if overwrite_local and output_path.exists():
        log(f"Removing existing local file: {output_path}")
        output_path.unlink()

    local_records: List[Dict] = []
    total_chunks = 0
    for pdf_path in pdf_files:
        log(f"Processing PDF: {pdf_path.name}")
        page_count = 0
        pdf_chunks = 0
        for page_number, raw_text in extract_pages(pdf_path):
            page_count += 1
            cleaned = clean_text(raw_text)
            if not cleaned:
                log(f"Skipping empty page {page_number} in {pdf_path.name}")
                continue

            chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
            if not chunks:
                log(f"No chunks created for page {page_number} of {pdf_path.name}")
                continue

            embeddings = create_embeddings(openai_client, chunks, model=embed_model)
            for chunk_index, (chunk, embedding) in enumerate(zip(chunks, embeddings), start=1):
                local_records.append(
                    {
                        "id": f"{pdf_path.stem}-p{page_number}-c{chunk_index}",
                        "source": pdf_path.name,
                        "page": page_number,
                        "chunk_index": chunk_index,
                        "text": chunk,
                        "embedding": embedding,
                    }
                )
            pdf_chunks += len(chunks)
            total_chunks += len(chunks)

        log(f"Finished {pdf_path.name}: {page_count} page(s), {pdf_chunks} chunk(s)")

    if local_records:
        persist_locally(local_records, output_path, overwrite=overwrite_local)
        log(f"Saved {len(local_records)} total chunk(s) to {output_path}")
    else:
        log("No chunks were generated, so nothing was saved locally")

    if pinecone_index:
        pinecone_api_key = load_env_password("PINECONE_API_KEY")
        pinecone_env = load_env_password("PINECONE_ENVIRONMENT")
        pinecone_client = init_pinecone_client(api_key=pinecone_api_key, environment=pinecone_env)
        if local_records:
            dimension = len(local_records[0]["embedding"])
            ensure_pinecone_index(pinecone_client, pinecone_index, dimension)
            push_to_pinecone(pinecone_client, pinecone_index, local_records)
            log(f"Pinecone upload complete: {len(local_records)} vector(s) pushed")
        else:
            log("Skipping Pinecone upload because no local records exist")

    log("PDF embeddings pipeline complete")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PDF pages into cleaned chunks, embed them locally, and optionally push to Pinecone."
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "documents",
        help="Folder containing PDF files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "embeddings",
        help="Local output directory for embeddings and metadata.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Number of words per chunk.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Number of words to overlap between chunks.",
    )
    parser.add_argument(
        "--openai-model",
        type=str,
        default=DEFAULT_OPENAI_MODEL,
        help="OpenAI embedding model name.",
    )
    parser.add_argument(
        "--pinecone-index",
        type=str,
        default=None,
        help="Pinecone index name to push vectors to. If omitted, skip Pinecone upload.",
    )
    parser.add_argument(
        "--overwrite-local",
        action="store_true",
        help="Overwrite the local embeddings file if it already exists.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_pipeline(
        pdf_dir=args.pdf_dir,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        embed_model=args.openai_model,
        pinecone_index=args.pinecone_index,
        overwrite_local=args.overwrite_local,
    )
