"""Retriever: ties embedder + vector store for query-time retrieval."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paperrag.config import PaperRAGConfig, index_embed_model
from paperrag.embedder import Embedder, resolve_device
from paperrag.vectorstore import VectorStore

logger = logging.getLogger(__name__)

# How many times top_k to fetch when the per-paper limit leaves free places
RERANK_FETCH_FACTOR = 10

# Module-level embedder cache to avoid reloading models, keyed by every
# EmbedderConfig setting: (model_name, resolved device, normalize, batch_size, seed)
_embedder_cache: dict[tuple[str, str, bool, int, int], Embedder] = {}


@dataclass
class RetrievalResult:
    """A single retrieval hit."""

    text: str
    score: float
    paper_title: str
    section_name: str
    file_path: str
    chunk_id: int

    def __str__(self) -> str:
        return (
            f"[{self.score:.4f}] {self.paper_title} | "
            f"{self.section_name} (chunk {self.chunk_id})"
        )


class Retriever:
    """High-level retriever that loads an existing index and answers queries."""

    def __init__(self, config: PaperRAGConfig, store: "VectorStore | None" = None) -> None:
        self.config = config
        index_dir = Path(config.index_dir)

        if store is not None:
            self.store = store
        else:
            if not VectorStore.exists(index_dir):
                raise FileNotFoundError(
                    f"No index found at {index_dir}. Run `paperrag index` first."
                )
            self.store = VectorStore.load(index_dir)

        # Queries must be embedded with the model that the index was built with
        index_model = index_embed_model(Path(self.store.index_dir))
        if index_model and index_model != config.embedder.model_name:
            logger.info("Using the embedding model of the index: %s", index_model)
            config.embedder.model_name = index_model

        # Reuse an embedder only if all of its settings match, not just the model
        cfg = config.embedder
        device = resolve_device(cfg.device)
        cache_key = (cfg.model_name, device, cfg.normalize, cfg.batch_size, cfg.seed)
        if cache_key in _embedder_cache:
            logger.info("Using cached embedder for model: %s", cache_key)
            self.embedder = _embedder_cache[cache_key]
        else:
            # Copy so later changes to the caller's config can't desync the key
            self.embedder = Embedder(cfg.model_copy(update={"device": device}))
            _embedder_cache[cache_key] = self.embedder

        if self.embedder.dimension != self.store.dimension:
            raise ValueError(
                f"Embedder dimension ({self.embedder.dimension}) does not match "
                f"index dimension ({self.store.dimension})."
            )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        file_path: str | None = None,
    ) -> list[RetrievalResult]:
        """Embed *query* and return the top-k results from the vector store.
        
        Results are filtered by score_threshold - only results with similarity
        scores above the threshold are returned.
        
        If use_mmr=True, uses Maximal Marginal Relevance for diversity.
        """
        k = top_k or self.config.retriever.top_k
        query_vec = self.embedder.embed([query])
        
        # Use MMR if configured
        if self.config.retriever.use_mmr:
            return self._retrieve_mmr(query_vec, k, file_path=file_path)
        
        # Standard similarity search
        results = self._search(query_vec, k, file_path)

        # Apply per-paper limit (simple re-ranking)
        # Skip reranking if we're focused on a single paper
        if not file_path:
            limited = self._rerank_by_paper(results)
            if len(limited) < len(results) == k:
                # The limit dropped hits from a full page: fill up from further down
                results = self._search(query_vec, k * RERANK_FETCH_FACTOR, file_path)
                limited = self._rerank_by_paper(results)[:k]
            results = limited

        logger.info("Retrieved %d results for query: %.80s", len(results), query)
        return results

    def _search(
        self, query_vec: np.ndarray, k: int, file_path: str | None
    ) -> list[RetrievalResult]:
        """Return the top-k hits that reach the score threshold."""
        raw = self.store.search(query_vec, top_k=k, file_path=file_path)

        results: list[RetrievalResult] = []
        for meta, score in raw:
            # Filter by score threshold
            if score < self.config.retriever.score_threshold:
                continue
                
            results.append(
                RetrievalResult(
                    text=meta["text"],
                    score=score,
                    paper_title=meta["paper_title"],
                    section_name=meta["section_name"],
                    file_path=meta["file_path"],
                    chunk_id=meta["chunk_id"],
                )
            )
        return results

    def _retrieve_mmr(
        self,
        query_vec: np.ndarray,
        k: int,
        file_path: str | None = None,
    ) -> list[RetrievalResult]:
        """Maximal Marginal Relevance retrieval for diverse results.
        
        MMR iteratively selects results that maximize:
        lambda * sim(query, doc) - (1-lambda) * max(sim(doc, selected))
        
        This ensures diverse results while maintaining relevance.
        """
        lambda_param = self.config.retriever.mmr_lambda
        fetch_k = k * 3  # Fetch more candidates for diversity
        if file_path:
            fetch_k = max(fetch_k, 50)
        
        # Get initial candidates
        raw = self.store.search(query_vec, top_k=fetch_k, file_path=file_path)
        
        if not raw:
            return []
        
        # Extract vectors and metadata
        candidates = []
        for meta, score in raw:
            if score < self.config.retriever.score_threshold:
                continue
            candidates.append((meta, score))
        
        if not candidates:
            return []
        
        # Get embeddings for all candidates
        candidate_texts = [meta["text"] for meta, _ in candidates]
        candidate_vecs = self.embedder.embed(candidate_texts)
        
        # MMR selection
        selected: list[RetrievalResult] = []
        selected_indices: list[int] = []
        
        for _ in range(min(k, len(candidates))):
            best_idx = -1
            best_score = -float('inf')
            
            for i, (meta, relevance_score) in enumerate(candidates):
                if i in selected_indices:
                    continue
                
                # Compute diversity penalty
                if selected_indices:
                    selected_vecs = candidate_vecs[selected_indices]
                    # Cosine similarity with selected docs
                    similarities = np.dot(selected_vecs, candidate_vecs[i])
                    max_sim = float(np.max(similarities))
                else:
                    max_sim = 0.0
                
                # MMR score: balance relevance and diversity
                mmr_score = lambda_param * relevance_score - (1 - lambda_param) * max_sim
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i
            
            if best_idx == -1:
                break
            
            meta, score = candidates[best_idx]
            selected.append(
                RetrievalResult(
                    text=meta["text"],
                    score=score,  # Keep original relevance score
                    paper_title=meta["paper_title"],
                    section_name=meta["section_name"],
                    file_path=meta["file_path"],
                    chunk_id=meta["chunk_id"],
                )
            )
            selected_indices.append(best_idx)
        
        logger.info("MMR retrieved %d diverse results", len(selected))
        return selected
    
    def _rerank_by_paper(self, results: list[RetrievalResult]) -> list[RetrievalResult]:
        """Limit results per paper to avoid over-representation.

        Ensures diversity by limiting how many chunks from same paper.
        Groups by file_path (not paper_title) to handle papers with failed
        title extraction that all share the "Unknown" placeholder.
        """
        max_per_paper = self.config.retriever.max_results_per_paper
        paper_counts: dict[str, int] = {}
        filtered: list[RetrievalResult] = []

        for result in results:
            paper = result.file_path
            count = paper_counts.get(paper, 0)
            
            if count < max_per_paper:
                filtered.append(result)
                paper_counts[paper] = count + 1
        
        if len(filtered) < len(results):
            logger.info("Re-ranking filtered %d → %d results", len(results), len(filtered))
        
        return filtered
    
    def retrieve_file_paths(self, query: str, top_k: int | None = None) -> list[str]:
        """Return list of file_path strings (useful for evaluation)."""
        results = self.retrieve(query, top_k)
        return [r.file_path for r in results]

    def get_all_chunks_for_file(self, file_path: str) -> list[RetrievalResult]:
        """Return all chunks for a given file, ordered by chunk_id.

        Used for full-document context mode where the entire paper is sent
        to the LLM instead of just top-k retrieval hits.
        """
        results = []
        for meta in self.store.chunks:
            if meta["file_path"] == file_path:
                results.append(
                    RetrievalResult(
                        text=meta["text"],
                        score=1.0,  # Full-document mode, no relevance scoring
                        paper_title=meta["paper_title"],
                        section_name=meta["section_name"],
                        file_path=meta["file_path"],
                        chunk_id=meta["chunk_id"],
                    )
                )
        results.sort(key=lambda r: r.chunk_id)
        return results
