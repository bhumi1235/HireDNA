"""
ranker.py — Core HireDNA ranking pipeline.

Pipeline:
  1. Load all candidates from candidates.jsonl
  2. (Optional) Eligibility pre-filter
  3. Semantic embedding + FAISS -> top-500
  4. Structured multi-dimension scoring -> top-200
  5. (Optional) Gemini reranking -> top-50
  6. Composite score + behavioral multiplier -> final top-100
  7. Output submission CSV

No network calls during ranking unless --use-gemini flag is passed.
Graceful fallback at every layer.
"""

import json
import csv
import yaml
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from scoring import (
    score_title_career,
    score_skills,
    score_experience,
    score_behavioral_multiplier,
    compute_composite,
    build_reasoning,
)
from embedder import SemanticRanker, build_candidate_text
from jd_parser import get_jd_text

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
with open(_CONFIG_PATH, "r", encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

PIPELINE_CFG = CFG["pipeline"]


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_candidates(file_path: str) -> List[Dict[str, Any]]:
    """Load candidates from either a .json array or .jsonl (one object per line)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Candidates file not found: {file_path}")

    print(f"[ranker] Loading candidates from {file_path} ...")
    candidates = []
    
    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            candidates = json.load(f)
            if not isinstance(candidates, list):
                raise ValueError("Expected a JSON array in .json file")
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        candidates.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                        
    print(f"[ranker] Loaded {len(candidates)} candidates.")
    return candidates


# ─── Eligibility Filter ───────────────────────────────────────────────────────

def eligibility_filter(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Lightweight pre-filter to remove candidates with very low fit signals.
    Keeps the pool large enough (passes at least 90% of candidates through).
    
    Hard filters applied:
    - verified_email OR verified_phone must be True (basic legitimacy)
    """
    filtered = []
    removed = 0
    for c in candidates:
        signals = c.get("redrob_signals", {})
        # Keep if at least one contact method is verified
        if signals.get("verified_email", False) or signals.get("verified_phone", False):
            filtered.append(c)
        else:
            removed += 1

    print(f"[ranker] Eligibility filter: {len(filtered)} passed, {removed} removed.")
    return filtered if len(filtered) >= 100 else candidates  # safety: never drop below 100


# ─── Honeypot Filter ──────────────────────────────────────────────────────────

def honeypot_filter(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Removes candidates with logically impossible profiles (data-integrity honeypots).

    Rules:
    1. Expert proficiency claimed in a skill with 0 months of usage.
    2. Stated duration_months exceeds calendar span by more than 24 months.
    3. Employment at a young startup before its founding year.
    """
    from datetime import date as _date

    YOUNG_STARTUPS = {"krutrim": 2023, "sarvam ai": 2023}
    filtered, removed = [], 0

    for c in candidates:
        skills  = c.get("skills", [])
        history = c.get("career_history", [])
        flagged = False

        # Rule 1: expert skill with zero months of use
        if any(s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0
               for s in skills):
            flagged = True

        # Rule 2: duration_months far exceeds calendar span
        if not flagged:
            for j in history:
                start_str = j.get("start_date")
                dur = j.get("duration_months", 0)
                if start_str and dur:
                    try:
                        start_d = _date.fromisoformat(start_str)
                        end_str = j.get("end_date")
                        end_d   = _date.fromisoformat(end_str) if end_str else _date.today()
                        cal     = (end_d.year - start_d.year) * 12 + (end_d.month - start_d.month)
                        if dur > cal + 24:
                            flagged = True
                            break
                    except Exception:
                        pass

        # Rule 3: worked at a startup before it was founded
        if not flagged:
            for j in history:
                company   = j.get("company", "").lower()
                start_str = j.get("start_date")
                for name, founded in YOUNG_STARTUPS.items():
                    if name in company and start_str:
                        try:
                            if _date.fromisoformat(start_str).year < founded:
                                flagged = True
                                break
                        except Exception:
                            pass
                if flagged:
                    break

        if flagged:
            removed += 1
        else:
            filtered.append(c)

    print(f"[ranker] Honeypot filter: {removed} impossible profiles removed, {len(filtered)} remain.")
    return filtered if len(filtered) >= 100 else candidates


# ─── Main Ranking Pipeline ────────────────────────────────────────────────────

class HireDNARanker:
    """
    Full ranking pipeline for the Redrob Intelligent Candidate Discovery Challenge.
    """

    def __init__(
        self,
        jd_path: Optional[str] = None,
    ):
        self.jd_text = get_jd_text(jd_path)
        self.semantic_ranker = SemanticRanker(
            model_name=PIPELINE_CFG["embedding_model"]
        )
        self._candidate_map: Dict[str, Dict] = {}

    def run(
        self,
        candidates_path: str,
        output_path: str,
        apply_filter: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Run the full pipeline end-to-end.
        Optimized for 100K candidates within 5 minutes on CPU.
        Fully deterministic — no external API calls.

        Pipeline order:
          1. Load all candidates
          2. Eligibility filter (drops ~10%)
          3. Honeypot filter (removes impossible profiles)
          4. FAST structured scoring on ALL remaining (pure Python, <60s for 100K)
          5. Take top-700 by structured score for embedding
          6. FAISS semantic search on top-700 only (fast: ~30s)
          7. Combine scores + behavioral multiplier
          8. Output top-100
        """
        t0 = time.time()

        # ── Step 1: Load ──────────────────────────────────────────────────────
        all_candidates = load_candidates(candidates_path)
        self._candidate_map = {c["candidate_id"]: c for c in all_candidates}

        # ── Step 2: Eligibility Filter ────────────────────────────────────────
        if apply_filter and PIPELINE_CFG["apply_eligibility_filter"]:
            pool = eligibility_filter(all_candidates)
        else:
            pool = all_candidates

        # ── Step 2b: Honeypot Filter ──────────────────────────────────────────
        pool = honeypot_filter(pool)

        # ── Step 3: Fast Structured Pre-Scoring on ALL candidates ────────────
        # This is pure Python — runs ~100K candidates in <90 seconds
        pre_top_k = PIPELINE_CFG.get("pre_scoring_top_k", 2000)
        print(f"[ranker] Step 3: Fast pre-scoring {len(pool)} candidates (pure Python)...")

        pre_scores = []
        for i, c in enumerate(pool):
            if (i + 1) % 10000 == 0:
                print(f"[ranker]   ... {i+1}/{len(pool)}")
            tc  = score_title_career(c)
            sk  = score_skills(c)
            exp = score_experience(c)
            beh = score_behavioral_multiplier(c)
            # Quick composite for pre-filtering (no semantic yet)
            pre = (0.35 * tc + 0.35 * sk + 0.20 * exp) * beh
            pre_scores.append((c["candidate_id"], pre, tc, sk, exp, beh))

        # Sort and take top-K for expensive embedding step
        pre_scores.sort(key=lambda x: -x[1])
        top_pre = pre_scores[:pre_top_k]
        top_ids = set(r[0] for r in top_pre)
        top_candidates = [c for c in pool if c["candidate_id"] in top_ids]

        elapsed_pre = time.time() - t0
        print(f"[ranker] Step 3 complete in {elapsed_pre:.1f}s: top {len(top_candidates)} for embedding")

        # Store pre-computed scores
        pre_score_map = {r[0]: {"tc": r[2], "sk": r[3], "exp": r[4], "beh": r[5]}
                         for r in top_pre}

        # ── Step 4: Semantic Embedding + FAISS on top-2000 ───────────────────
        self.semantic_ranker.build_index(top_candidates)
        semantic_k = min(PIPELINE_CFG["semantic_top_k"], len(top_candidates))
        semantic_results = self.semantic_ranker.get_top_k(
            self.jd_text, semantic_k, top_candidates
        )
        semantic_scores_map = {cid: score for cid, score in semantic_results}
        print(f"[ranker] Step 4 complete: {len(semantic_results)} semantic candidates")

        # ── Step 5: Structured Multi-Dimension Scoring (on semantic top-K) ───
        scoring_k = PIPELINE_CFG["scoring_top_k"]
        top_semantic_ids = [cid for cid, _ in semantic_results[:scoring_k]]
        top_semantic_candidates = [
            self._candidate_map[cid]
            for cid in top_semantic_ids
            if cid in self._candidate_map
        ]

        print(f"[ranker] Step 5: Final scoring on {len(top_semantic_candidates)} candidates...")
        structured_results = []

        for candidate in top_semantic_candidates:
            cid = candidate["candidate_id"]
            sem_score  = semantic_scores_map.get(cid, 0.0)
            tc_score   = score_title_career(candidate)
            sk_score   = score_skills(candidate)
            exp_score  = score_experience(candidate)
            beh_mult   = score_behavioral_multiplier(candidate)

            # Preliminary composite score
            prelim = compute_composite(
                semantic_score     = sem_score,
                title_career_score = tc_score,
                skills_score       = sk_score,
                experience_score   = exp_score,
                behavioral_mult    = beh_mult,
            )

            structured_results.append({
                "candidate_id":     cid,
                "prelim_score":     prelim,
                "semantic_score":   sem_score,
                "title_career_score": tc_score,
                "skills_score":     sk_score,
                "experience_score": exp_score,
                "behavioral_mult":  beh_mult,
            })

        # Sort by preliminary score
        structured_results.sort(key=lambda x: x["prelim_score"], reverse=True)
        print(f"[ranker] Step 5 complete. Top {len(structured_results)} scored.")

        # -- Step 6: Final Composite + Behavioral Multiplier ------------------
        print("[ranker] Step 6: Computing final composite scores...")
        final_results = []


        for r in structured_results:
            cid        = r["candidate_id"]

            final_score = compute_composite(
                semantic_score     = r["semantic_score"],
                title_career_score = r["title_career_score"],
                skills_score       = r["skills_score"],
                experience_score   = r["experience_score"],
                behavioral_mult    = r["behavioral_mult"],
            )

            candidate = self._candidate_map[cid]
            dimension_scores = {
                "semantic":      r["semantic_score"],
                "title_career":  r["title_career_score"],
                "skills":        r["skills_score"],
                "experience":    r["experience_score"],
                "behavioral":    r["behavioral_mult"],
            }
            reasoning = build_reasoning(candidate, dimension_scores)

            final_results.append({
                "candidate_id":   cid,
                "final_score":    final_score,
                "reasoning":      reasoning,
                "scores":         dimension_scores,
                "candidate":      candidate,
            })

        # Sort by final score descending; tie-break by candidate_id ascending
        final_results.sort(
            key=lambda x: (-x["final_score"], x["candidate_id"])
        )

        # ── Step 7: Take top 100 and normalize scores ─────────────────────────
        top_100 = final_results[:100]

        # Normalize scores to be non-increasing (required by validate_submission.py)
        # Scale to [0.20, 0.99] range to keep scores meaningful
        if top_100:
            top_score = top_100[0]["final_score"]
            bottom_score = top_100[-1]["final_score"]
            score_range = max(top_score - bottom_score, 0.001)

            for i, result in enumerate(top_100):
                raw = result["final_score"]
                # Linear normalization to [0.20, 0.99]
                normalized = 0.20 + (raw - bottom_score) / score_range * 0.79
                result["submission_score"] = round(normalized, 4)

            # Ensure strictly non-increasing (handle floating point ties)
            for i in range(1, len(top_100)):
                if top_100[i]["submission_score"] >= top_100[i-1]["submission_score"]:
                    top_100[i]["submission_score"] = top_100[i-1]["submission_score"] - 0.0001

        # ── Step 8: Write submission CSV ──────────────────────────────────────
        self._write_submission_csv(top_100, output_path)

        elapsed = time.time() - t0
        print(f"\n[ranker] [OK] Done in {elapsed:.1f}s. Submission written to: {output_path}")
        print(f"[ranker] Top candidate: {top_100[0]['candidate_id']} "
              f"(score={top_100[0]['submission_score']:.4f})")

        return top_100

    def _write_submission_csv(
        self,
        top_100: List[Dict[str, Any]],
        output_path: str,
    ) -> None:
        """Write the official submission CSV (exactly matching required format)."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["candidate_id", "rank", "score", "reasoning"])

            for rank, result in enumerate(top_100, start=1):
                writer.writerow([
                    result["candidate_id"],
                    rank,
                    f"{result['submission_score']:.4f}",
                    result["reasoning"],
                ])

        print(f"[ranker] CSV written: {len(top_100)} rows -> {output_path}")

    def get_candidate_detail(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        """Return full candidate data for a given ID (used by FastAPI)."""
        return self._candidate_map.get(candidate_id)
