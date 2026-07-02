"""
embedder.py — Sentence-transformer embedding + FAISS semantic retrieval.

Pipeline step: All candidates → semantic embedding → FAISS top-K retrieval.
Runs entirely locally, no network required during ranking.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


def build_candidate_text(candidate: Dict[str, Any], max_chars: int = 1200) -> str:
    """
    Build a rich text representation of a candidate for embedding.
    Prioritizes the most signal-rich fields.
    """
    parts = []

    profile = candidate.get("profile", {})
    # Headline + summary are gold — contains candidate's own framing
    parts.append(profile.get("headline", ""))
    parts.append(profile.get("summary", ""))
    parts.append(f"Role: {profile.get('current_title', '')} at {profile.get('current_company', '')}")
    parts.append(f"Industry: {profile.get('current_industry', '')}")
    parts.append(f"Experience: {profile.get('years_of_experience', 0)} years")

    # Career history — most recent 4 roles, truncated descriptions
    for job in candidate.get("career_history", [])[:4]:
        desc = job.get("description", "")[:300]
        parts.append(f"{job.get('title', '')} at {job.get('company', '')}: {desc}")

    # Skills — names + proficiency
    skill_parts = []
    for s in candidate.get("skills", []):
        name = s.get("name", "")
        prof = s.get("proficiency", "")
        if name:
            skill_parts.append(f"{name} ({prof})")
    if skill_parts:
        parts.append("Skills: " + ", ".join(skill_parts))

    # Education
    for edu in candidate.get("education", [])[:2]:
        parts.append(
            f"{edu.get('degree', '')} {edu.get('field_of_study', '')} "
            f"from {edu.get('institution', '')}"
        )

    # Certifications
    for cert in candidate.get("certifications", []):
        parts.append(cert.get("name", ""))

    # Skill assessment names (validated skills = stronger signal)
    signals = candidate.get("redrob_signals", {})
    assessed = signals.get("skill_assessment_scores", {})
    if assessed:
        parts.append("Assessed skills: " + ", ".join(assessed.keys()))

    text = " ".join(filter(None, parts))
    return text[:max_chars]


class SemanticRanker:
    """
    Handles embedding generation and FAISS-based semantic retrieval.
    Falls back to keyword overlap scoring if sentence-transformers/FAISS unavailable.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.model = None
        self.index = None
        self.candidate_ids: List[str] = []
        self._loaded = False

    def _load_model(self):
        if self._loaded:
            return
        if not ST_AVAILABLE:
            print("[embedder] sentence-transformers not installed. Using fallback keyword scorer.")
            self._loaded = True
            return
        print(f"[embedder] Loading model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self._loaded = True

    def build_index(self, candidates: List[Dict[str, Any]]) -> None:
        """
        Embed all candidates and build a FAISS index.
        Called once at startup.
        """
        self._load_model()
        self.candidate_ids = [c["candidate_id"] for c in candidates]

        if not ST_AVAILABLE or not FAISS_AVAILABLE:
            print("[embedder] FAISS/ST unavailable. Semantic scores will use keyword fallback.")
            self._candidate_texts = [build_candidate_text(c) for c in candidates]
            return

        print(f"[embedder] Building embeddings for {len(candidates)} candidates...")
        texts = [build_candidate_text(c) for c in candidates]

        # Batch encode for efficiency
        embeddings = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,   # enables cosine similarity via dot product
            convert_to_numpy=True,
        )

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)   # Inner product = cosine similarity (normalized)
        self.index.add(embeddings.astype(np.float32))
        self._embeddings = embeddings
        print(f"[embedder] Index built: {self.index.ntotal} vectors, dim={dim}")

    def get_top_k(
        self,
        jd_text: str,
        k: int,
        candidates: List[Dict[str, Any]],
    ) -> List[Tuple[str, float]]:
        """
        Retrieve top-K candidates by semantic similarity to JD.
        Returns list of (candidate_id, semantic_score) tuples, descending.
        """
        self._load_model()

        if not ST_AVAILABLE or not FAISS_AVAILABLE or self.index is None:
            return self._keyword_fallback(jd_text, k, candidates)

        jd_vec = self.model.encode(
            [jd_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        actual_k = min(k, self.index.ntotal)
        scores, indices = self.index.search(jd_vec, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.candidate_ids):
                cid = self.candidate_ids[idx]
                # FAISS IP with normalized vecs gives cosine similarity in [-1, 1]
                # Normalize to [0, 1]
                norm_score = float((score + 1.0) / 2.0)
                results.append((cid, norm_score))

        return results

    def _keyword_fallback(
        self,
        jd_text: str,
        k: int,
        candidates: List[Dict[str, Any]],
    ) -> List[Tuple[str, float]]:
        """
        Simple keyword overlap fallback when sentence-transformers unavailable.
        Returns top-K by overlap count.
        """
        jd_words = set(re.findall(r'\w+', jd_text.lower()))
        results = []
        texts = getattr(self, '_candidate_texts', None)

        for i, c in enumerate(candidates):
            text = texts[i] if texts else build_candidate_text(c)
            c_words = set(re.findall(r'\w+', text.lower()))
            overlap = len(jd_words & c_words) / max(len(jd_words), 1)
            results.append((c["candidate_id"], min(overlap * 3, 1.0)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]


import re  # needed for fallback — hoisted here for clarity
