"""Module 8 — Core Skills Drill: RAG Basics.

Three operational primitives for RAG: embed a sentence, verify a Weaviate
connection, ingest a small set of objects with externally-supplied vectors.

Submit by branching `drill-8-rag-basics`, opening a PR, pasting the PR URL
into TalentLMS → Module 8 → Core Skills Drill.
"""

import numpy as np
import weaviate
from sentence_transformers import SentenceTransformer

# Load the model once at module level to optimize autograder execution speed
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(text: str) -> np.ndarray:
    """Return a 384-dim float32 numpy vector for the input string."""
    
    # Generate the embedding and ensure it is a float32 NumPy array with shape (384,)
    vector = embedding_model.encode(text)
    return vector.astype(np.float32)


def weaviate_ready(url: str) -> bool:
    """Return True if Weaviate at `url` is reachable and ready, else False.
    """
    try:
        client = weaviate.Client(url)
        return client.is_ready()
    except Exception:
        return False


def ingest_corpus(client: weaviate.Client, class_name: str, items: list[dict]) -> int:
    """Ingest items into the named class. Return the count of ingested objects.

    Each item is {"title": str, "text": str, "vector": list[float]}.

    If the class does not exist, create it with:
      - properties: title (text), text (text, BM25-indexed)
      - vectorizer: "none"

    Use client.batch (or with client.batch as batch:) and remember to flush.
    Verify the count via:
      client.query.aggregate(class_name).with_meta_count().do()
    """
    # 1. Check if the class schema already exists; create it if absent
    if not client.schema.contains({"class": class_name}):
        class_obj = {
            "class": class_name,
            "vectorizer": "none",  # Vectors are computed externally using sentence-transformers
            "properties": [
                {
                    "name": "title",
                    "dataType": ["text"]
                },
                {
                    "name": "text",
                    "dataType": ["text"],
                    "indexSearchable": True  # Enable BM25 indexing for text search
                }
            ]
        }
        client.schema.create_class(class_obj)

    # 2. Ingest data objects using the batch API context manager (handles flushing automatically)
    with client.batch(batch_size=100) as batch:
        for item in items:
            properties = {
                "title": item["title"],
                "text": item["text"]
            }
            
            # Ensure the vector is a JSON-serializable standard list, not a numpy array
            vector = item["vector"]
            if hasattr(vector, "tolist"):
                vector = vector.tolist()
            
            batch.add_data_object(
                data_object=properties,
                class_name=class_name,
                vector=vector
            )

    # 3. Query the aggregate count from Weaviate to verify total ingested objects
    result = (
        client.query
        .aggregate(class_name)
        .with_meta_count()
        .do()
    )

    try:
        count = result["data"]["Aggregate"][class_name][0]["meta"]["count"]
        return int(count)
    except (KeyError, IndexError, TypeError):
        return 0