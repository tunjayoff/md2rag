"""Embedding service for generating text embeddings."""

import os
import time
import re
import unicodedata
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings using DeepInfra API."""

    def __init__(self, api_key: Optional[str] = None, model: str = 'Qwen/Qwen3-Embedding-8B'):
        self.api_key = api_key or os.getenv('DEEPINFRA_API_KEY')
        self.model = model
        self.client = None

    def _get_client(self):
        """Lazy initialization of OpenAI client."""
        if self.client is None:
            try:
                from openai import OpenAI
                import logging as log
                log.getLogger("openai").setLevel(logging.WARNING)
                log.getLogger("httpx").setLevel(logging.WARNING)

                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url="https://api.deepinfra.com/v1/openai",
                )
            except ImportError:
                raise ImportError("openai package is required for embeddings. Install with: pip install openai")
        return self.client

    def _normalize_for_embedding(self, text: str) -> str:
        """
        Aggressive normalization specifically for embedding generation.
        Completely independent from core TextProcessor to ensure clean vectors.
        """
        if not text:
            return ""

        # 1. CRITICAL: Turkish Character Handling BEFORE anything else
        # This prevents the 'İ' -> 'i̇' (dotted i) issue that causes regex failures later.
        text = text.replace("İ", "i").replace("I", "ı")
        
        # 2. Convert to lowercase
        text = text.lower()

        # 3. Remove Markdown Code Blocks (content included or excluded based on need)
        # Removing code content to avoid noise
        text = re.sub(r'```[\s\S]*?```', '', text)
        text = re.sub(r'`[^`]*`', '', text)

        # 4. Remove Images completely
        text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', '', text)

        # 5. Fix Links: [Text](url) -> Text
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)

        # 6. Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)

        # 7. Remove Headers (#, ##, etc) but keep text
        text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)

        # 8. Remove Bold/Italic markers
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^*]+)\*', r'\1', text)
        text = re.sub(r'_([^_]+)_', r'\1', text)

        # 9. Remove List Markers (1., a), -, *)
        # Roman numerals at start of lines (iv., ix. etc)
        text = re.sub(r'^\s*[ivx]+\.\s*', '', text, flags=re.MULTILINE)
        # Numbers (1. 2.)
        text = re.sub(r'^\s*\d+[\.)]\s*', '', text, flags=re.MULTILINE)
        # Letters (a) b))
        text = re.sub(r'^\s*[a-z][\.)]\s*', '', text, flags=re.MULTILINE)
        # Bullets
        text = re.sub(r'^\s*[\*\-\+]\s*', '', text, flags=re.MULTILINE)

        # 10. Remove structural noise
        text = text.replace('---', ' ').replace('***', ' ')
        text = text.replace('|', ' ') # Table separators

        # 11. Unicode Normalization (NFD) to handle remaining diacritics if any
        # But keep Turkish chars that we fixed in step 1
        text = unicodedata.normalize('NFKC', text)

        # 12. Remove specific "ghost" characters like the combining dot if it still exists
        text = re.sub(r'\u0307', '', text)

        # 13. Final Whitespace Cleanup
        text = re.sub(r'\s+', ' ', text)
        text = text.replace('\\', '')
        
        return text.strip()

    def generate_embeddings(
        self,
        texts: List[str],
        batch_size: int = 100,
        max_chars: int = 100000,
        progress_callback: Optional[callable] = None
    ) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        if not self.api_key:
            raise ValueError("API key is required.")

        client = self._get_client()
        all_embeddings = []

        # Preprocess texts (Truncation only here, normalization is done before calling this)
        processed_texts = []
        for text in texts:
            if len(text) > max_chars:
                text = text[:max_chars] + "..."
            processed_texts.append(text)

        try:
            for i in range(0, len(processed_texts), batch_size):
                batch = processed_texts[i:i + batch_size]
                try:
                    response = client.embeddings.create(
                        model=self.model,
                        input=batch,
                        encoding_format="float"
                    )
                    batch_embeddings = [item.embedding for item in response.data]
                    all_embeddings.extend(batch_embeddings)
                    if progress_callback:
                        progress_callback(len(all_embeddings))
                    time.sleep(0.5)
                except Exception as e:
                    logger.error(f"Batch embedding failed: {e}")
                    # Fallback to single items
                    for single_text in batch:
                        try:
                            single_response = client.embeddings.create(
                                model=self.model,
                                input=[single_text],
                                encoding_format="float"
                            )
                            all_embeddings.append(single_response.data[0].embedding)
                            if progress_callback:
                                progress_callback(len(all_embeddings))
                            time.sleep(0.1)
                        except Exception as single_error:
                            logger.error(f"Single text embedding failed: {single_error}")
                            all_embeddings.append([])

            return all_embeddings
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            return [[] for _ in texts]

    def add_embeddings_to_data(
        self,
        data: List[Dict[str, Any]],
        batch_size: int = 100,
        keep_original: bool = False,
        progress_callback: Optional[callable] = None
    ) -> List[Dict[str, Any]]:
        """Add embeddings to data records with dedicated normalization."""
        texts_to_embed = []
        
        # Prepare data and normalize
        for item in data:
            original_text = item.get('text', '')
            
            if keep_original:
                # Save the raw MD text to original_text field
                item['original_text'] = original_text
            
            # Use ONLY the local robust normalization
            # We do NOT use TextProcessor.normalize_text anymore
            clean_text = self._normalize_for_embedding(original_text)
            
            # Update the text field to be the clean version (used for embedding)
            item['text'] = clean_text
            texts_to_embed.append(clean_text)

        # Generate embeddings using the clean texts
        embeddings = self.generate_embeddings(
            texts_to_embed, 
            batch_size=batch_size, 
            progress_callback=progress_callback
        )

        # Merge results
        result = []
        for item, embedding in zip(data, embeddings):
            item_with_embedding = item.copy()
            item_with_embedding['embedding'] = embedding
            result.append(item_with_embedding)

        return result