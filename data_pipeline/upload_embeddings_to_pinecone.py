import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List


def log(message: str) -> None:
    print(f"[pinecone-upload] {message}")


def load_dotenv(dotenv_path: Path) -> None:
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
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(f"Missing environment variable: {name}")
    return value


def load_records_from_jsonl(path: Path) -> List[Dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {path}")

    records: List[Dict] = []
    log(f"Reading embeddings from {path}")
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
            records.append(record)

    log(f"Loaded {len(records)} embeddings from local file")
    return records


def init_pinecone_client(api_key: str, environment: str = None):
    try:
        from pinecone import Pinecone
    except ImportError as exc:
        raise ImportError(
            "The Pinecone client is required. Install it with `pip install pinecone-client`."
        ) from exc

    log("Initializing Pinecone client")
    return Pinecone(api_key=api_key)


def ensure_pinecone_index(client, index_name: str, dimension: int, metric: str = "cosine") -> None:
    log(f"Connecting to Pinecone index '{index_name}'")
    try:
        index = client.Index(index_name)
        log(f"Successfully connected to Pinecone index '{index_name}'")
    except Exception as exc:
        log(f"Failed to connect to index '{index_name}': {exc}")
        raise


def batch_records(records: List[Dict], batch_size: int) -> Iterable[List[Dict]]:
    for start in range(0, len(records), batch_size):
        yield records[start : start + batch_size]


def prepare_pinecone_vector(record: Dict) -> tuple:
    """Build a Pinecone vector tuple with metadata for retrieval."""
    return (
        record["id"],
        record["embedding"],
        {
            "source": record.get("source"),
            "page": record.get("page"),
            "chunk_index": record.get("chunk_index"),
            "text": record.get("text"),
        },
    )


def push_to_pinecone(client, index_name: str, records: List[Dict], batch_size: int = 100) -> None:
    """Upload vector records to the Pinecone index."""
    log(f"Pushing {len(records)} vector(s) to Pinecone index '{index_name}'")
    index = client.Index(index_name)
    total = 0
    for batch_number, batch in enumerate(batch_records(records, batch_size), start=1):
        vectors = [prepare_pinecone_vector(record) for record in batch]
        index.upsert(vectors=vectors)
        total += len(vectors)
        log(f"Upserted batch {batch_number}: {len(vectors)} vectors")

    log(f"Finished uploading {total} vector(s) to Pinecone")


def verify_upload(client, index_name: str, records: List[Dict], sample_size: int = 10) -> None:
    """Verify that a sample of uploaded vectors exists in Pinecone."""
    index = client.Index(index_name)
    ids = [record["id"] for record in records[:sample_size]]
    if not ids:
        log("No IDs available for verification")
        return

    log(f"Verifying upload for {len(ids)} sample ID(s)")
    result = index.fetch(ids=ids)
    fetched = result.get("vectors") if isinstance(result, dict) else getattr(result, "vectors", {})
    found = len(fetched)
    log(f"Fetched {found}/{len(ids)} sample vector(s) from Pinecone")
    if found < len(ids):
        missing = [vector_id for vector_id in ids if vector_id not in fetched]
        log(f"Missing IDs from sample verification: {missing}")
    else:
        log("Sample verification succeeded: all sample IDs present")


def show_index_stats(client, index_name: str) -> None:
    """Display the current vector count in the Pinecone index."""
    try:
        index = client.Index(index_name)
        stats = index.describe_index_stats()
        total_vectors = stats.get("total_vector_count", 0)
        log(f"Pinecone index '{index_name}' currently contains {total_vectors} total vector(s)")
    except Exception as exc:
        log(f"Unable to fetch index stats: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload saved embeddings from a local JSONL file into Pinecone."
    )
    parser.add_argument(
        "--embeddings-file",
        type=Path,
        default=Path(__file__).resolve().parent / "embeddings" / "embeddings.jsonl",
        help="Local JSONL file with saved embeddings.",
    )
    parser.add_argument(
        "--pinecone-index",
        type=str,
        default=None,
        help="Name of the Pinecone index to upload embeddings to. Falls back to INDEX_NAME from .env if omitted.",
    )
    parser.add_argument(
        "--pinecone-environment",
        type=str,
        default=None,
        help="Pinecone environment name. Falls back to PINECONE_ENVIRONMENT from .env.",
    )
    parser.add_argument(
        "--pinecone-api-key",
        type=str,
        default=None,
        help="Pinecone API key. Falls back to PINECONE_API_KEY from .env.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of vectors to upload per Pinecone upsert batch.",
    )
    return parser.parse_args()


def main() -> None:
    script_root = Path(__file__).resolve().parent.parent
    dotenv_path = script_root / ".env"
    load_dotenv(dotenv_path)

    args = parse_args()
    records = load_records_from_jsonl(args.embeddings_file)
    if not records:
        log("No embeddings found to upload")
        return

    pinecone_api_key = args.pinecone_api_key or os.getenv("PINECONE_API_KEY")
    pinecone_env = args.pinecone_environment or os.getenv("PINECONE_ENVIRONMENT")
    index_name = args.pinecone_index or os.getenv("INDEX_NAME")

    if not pinecone_api_key:
        raise EnvironmentError(
            "Missing Pinecone API key. Set --pinecone-api-key or PINECONE_API_KEY in .env."
        )
    if not pinecone_env:
        raise EnvironmentError(
            "Missing Pinecone environment. Set --pinecone-environment or PINECONE_ENVIRONMENT in .env."
        )
    if not index_name:
        raise EnvironmentError(
            "Missing Pinecone index name. Set --pinecone-index or INDEX_NAME in .env."
        )

    log(f"Using Pinecone index: {index_name}")
    client = init_pinecone_client(api_key=pinecone_api_key)
    index = ensure_pinecone_index(client, index_name, None)
    push_to_pinecone(client, index_name, records, batch_size=args.batch_size)
    verify_upload(client, index_name, records)
    show_index_stats(client, index_name)


if __name__ == "__main__":
    main()
