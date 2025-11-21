"""Qdrant vector database service."""

import uuid
import time
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class QdrantService:
    """Service for interacting with Qdrant vector database."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection: str = "default_collection"
    ):
        self.url = url
        self.api_key = api_key
        self.collection = collection
        self.client = None

    def _get_client(self):
        """Lazy initialization of requests client."""
        if self.client is None:
            try:
                import requests
                self.client = requests.Session()
                self.client.headers.update({
                    "Content-Type": "application/json",
                    "Api-Key": self.api_key
                })
            except ImportError:
                raise ImportError("requests package is required. Install with: pip install requests")
        return self.client

    def create_collection(
        self,
        vector_size: int,
        distance: str = "Cosine",
        hnsw_config: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Create a new collection."""
        if hnsw_config is None:
            hnsw_config = {
                "m": 16,
                "ef_construct": 200,
                "full_scan_threshold": 20000,
                "max_indexing_threads": 0,
                "on_disk": False
            }

        payload = {
            "vectors": {
                "size": vector_size,
                "distance": distance
            },
            "hnsw_config": hnsw_config
        }

        client = self._get_client()
        collection_url = f"{self.url}/collections/{self.collection}"

        try:
            response = client.put(collection_url, json=payload, params={'timeout': 60})
            response.raise_for_status()
            logger.info(f"Collection '{self.collection}' created successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            return False

    def delete_collection(self) -> bool:
        """Delete the collection."""
        client = self._get_client()
        collection_url = f"{self.url}/collections/{self.collection}"

        try:
            response = client.delete(collection_url)
            response.raise_for_status()
            logger.info(f"Collection '{self.collection}' deleted successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False

    def collection_exists(self) -> bool:
        """Check if collection exists."""
        client = self._get_client()
        collection_url = f"{self.url}/collections/{self.collection}"

        try:
            response = client.get(collection_url)
            return response.status_code == 200
        except Exception:
            return False

    def upload_points(
        self,
        data: List[Dict[str, Any]],
        batch_size: int = 100,
        use_original: bool = False,
        progress_callback: Optional[callable] = None
    ) -> int:
        """Upload points to Qdrant."""
        client = self._get_client()
        points_url = f"{self.url}/collections/{self.collection}/points"
        uploaded_count = 0

        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            points_batch = []

            for record in batch:
                embedding = record.get('embedding', [])
                if not isinstance(embedding, list) or len(embedding) == 0:
                    continue  # Skip records without valid embeddings

                # Choose text source
                text_for_payload = record.get('original_text', record['text']) if use_original else record['text']

                points_batch.append({
                    "id": str(uuid.uuid4()),
                    "vector": embedding,
                    "payload": {
                        "text": text_for_payload,
                        "metadata": record.get('metadata', {})
                    }
                })

            if not points_batch:
                continue

            payload = {"points": points_batch}

            try:
                response = client.put(points_url, json=payload, params={'wait': 'true'})
                response.raise_for_status()
                uploaded_count += len(points_batch)
                if progress_callback:
                    progress_callback(uploaded_count)
                time.sleep(0.5)  # Rate limiting
            except Exception as e:
                logger.error(f"Failed to upload batch: {e}")
                break

        return uploaded_count

    def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        score_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors."""
        client = self._get_client()
        search_url = f"{self.url}/collections/{self.collection}/points/search"

        payload = {
            "vector": query_vector,
            "limit": limit
        }

        if score_threshold is not None:
            payload["score_threshold"] = score_threshold

        try:
            response = client.post(search_url, json=payload)
            response.raise_for_status()
            return response.json().get('result', [])
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []