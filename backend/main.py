"""
main.py — FastAPI backend server for the HireDNA recruiter dashboard.

Endpoints:
  GET  /              Health check
  GET  /rankings      Return cached rankings (or trigger ranking if not cached)
  GET  /candidate/{id}  Full candidate detail with scores
  GET  /export        Download submission.csv
  POST /rank          Trigger re-ranking (async via background task)
  GET  /stats         Dataset and ranking statistics
"""

import json
import os
import sys
import csv
from pathlib import Path
from typing import List, Optional, Dict, Any

# Load .env from project root so GEMINI_API_KEY is available without manual export
# main.py lives in backend/, so project root is one level up
_ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    _env_file = _ROOT / ".env"
    if _env_file.exists():
        load_dotenv(_env_file, override=False)
except ImportError:
    pass

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))

from ranker import HireDNARanker, load_candidates
from jd_parser import get_jd_text

# ─── Config ───────────────────────────────────────────────────────────────────

BASE_DIR       = Path(__file__).parent.parent
DATA_DIR       = BASE_DIR / "India_runs_data_and_ai_challenge"
CANDIDATES_PATH = DATA_DIR / "candidates.jsonl"
JD_PATH        = DATA_DIR / "job_description.docx"
OUTPUT_PATH    = BASE_DIR / "outputs" / "submission.csv"




# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="HireDNA API",
    description="AI-powered candidate ranking for the Redrob India Runs Challenge",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── State ────────────────────────────────────────────────────────────────────

class AppState:
    ranker: Optional[HireDNARanker] = None
    rankings: List[Dict[str, Any]] = []
    is_ranking: bool = False
    ranking_done: bool = False
    error: Optional[str] = None

state = AppState()


def _get_or_init_ranker() -> HireDNARanker:
    if state.ranker is None:
        state.ranker = HireDNARanker(
            jd_path=str(JD_PATH) if JD_PATH.exists() else None,
        )
    return state.ranker


def _run_ranking_task():
    """Background task to run full ranking pipeline."""
    state.is_ranking = True
    state.error = None
    try:
        ranker = _get_or_init_ranker()
        results = ranker.run(
            candidates_path=str(CANDIDATES_PATH),
            output_path=str(OUTPUT_PATH),
            apply_filter=True,
        )
        state.rankings = results
        state.ranking_done = True
    except Exception as e:
        state.error = str(e)
        print(f"[main] Ranking error: {e}")
    finally:
        state.is_ranking = False


def _load_rankings_from_csv() -> List[Dict[str, Any]]:
    """Load rankings from existing submission CSV."""
    if not OUTPUT_PATH.exists():
        return []
    results = []
    with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append({
                "candidate_id":    row["candidate_id"],
                "rank":            int(row["rank"]),
                "submission_score": float(row["score"]),
                "reasoning":       row["reasoning"],
            })
    return results


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "HireDNA API",
        "ranking_done": state.ranking_done,
        "is_ranking": state.is_ranking,
        "candidates_available": CANDIDATES_PATH.exists(),
    }


@app.get("/stats")
def get_stats():
    """Dataset and ranking statistics."""
    candidate_count = 0
    if CANDIDATES_PATH.exists():
        with open(CANDIDATES_PATH, "r") as f:
            candidate_count = sum(1 for line in f if line.strip())

    return {
        "total_candidates": candidate_count,
        "ranked_candidates": len(state.rankings) or len(_load_rankings_from_csv()),
        "ranking_done": state.ranking_done or OUTPUT_PATH.exists(),
        "gemini_enabled": False,
        "submission_file": str(OUTPUT_PATH),
    }


@app.post("/rank")
def trigger_ranking(background_tasks: BackgroundTasks):
    """Trigger a full re-ranking in the background."""
    if state.is_ranking:
        return {"status": "already_running", "message": "Ranking is already in progress."}
    if not CANDIDATES_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Candidates file not found: {CANDIDATES_PATH}")

    background_tasks.add_task(_run_ranking_task)
    return {"status": "started", "message": "Ranking pipeline started in background."}


@app.get("/rankings")
def get_rankings(limit: int = 100, offset: int = 0):
    """
    Return ranked candidates. Loads from CSV if ranking not in memory.
    """
    rankings = state.rankings
    if not rankings:
        rankings = _load_rankings_from_csv()

    if not rankings:
        raise HTTPException(
            status_code=404,
            detail="No rankings available. POST /rank to trigger ranking."
        )

    # Enrich with candidate profile data if ranker is loaded
    ranker = _get_or_init_ranker()
    enriched = []

    for r in rankings[offset: offset + limit]:
        entry = dict(r)
        # Load candidate details if not already present
        cand = ranker.get_candidate_detail(r["candidate_id"])
        if cand:
            profile = cand.get("profile", {})
            entry["profile"] = {
                "name":        profile.get("anonymized_name", ""),
                "headline":    profile.get("headline", ""),
                "title":       profile.get("current_title", ""),
                "company":     profile.get("current_company", ""),
                "yoe":         profile.get("years_of_experience", 0),
                "location":    profile.get("location", ""),
                "country":     profile.get("country", ""),
                "industry":    profile.get("current_industry", ""),
            }
            entry["scores"] = r.get("scores", {}) or {
                "final_composite": r["submission_score"]
            }
            entry["skills_preview"] = [
                s["name"] for s in cand.get("skills", [])[:8]
            ]
        enriched.append(entry)

    return {
        "total": len(rankings),
        "offset": offset,
        "limit": limit,
        "results": enriched,
    }


@app.get("/candidate/{candidate_id}")
def get_candidate(candidate_id: str):
    """Return full candidate profile with scores."""
    ranker = _get_or_init_ranker()
    candidate = ranker.get_candidate_detail(candidate_id)

    if not candidate:
        raise HTTPException(status_code=404, detail=f"Candidate {candidate_id} not found.")

    # Find scores from rankings
    scores = {}
    reasoning = ""
    rank = None
    sub_score = None

    for r in state.rankings:
        if r.get("candidate_id") == candidate_id:
            scores = r.get("scores", {})
            reasoning = r.get("reasoning", "")
            rank = r.get("rank") or (state.rankings.index(r) + 1)
            sub_score = r.get("submission_score")
            break

    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    return {
        "candidate_id": candidate_id,
        "rank": rank,
        "submission_score": sub_score,
        "reasoning": reasoning,
        "scores": scores,
        "profile": {
            "name":             profile.get("anonymized_name", ""),
            "headline":         profile.get("headline", ""),
            "summary":          profile.get("summary", ""),
            "current_title":    profile.get("current_title", ""),
            "current_company":  profile.get("current_company", ""),
            "years_of_experience": profile.get("years_of_experience", 0),
            "location":         profile.get("location", ""),
            "country":          profile.get("country", ""),
            "industry":         profile.get("current_industry", ""),
            "company_size":     profile.get("current_company_size", ""),
        },
        "career_history": candidate.get("career_history", []),
        "education":      candidate.get("education", []),
        "skills":         candidate.get("skills", []),
        "certifications": candidate.get("certifications", []),
        "redrob_signals": {
            "open_to_work":             signals.get("open_to_work_flag"),
            "last_active_date":         signals.get("last_active_date"),
            "recruiter_response_rate":  signals.get("recruiter_response_rate"),
            "avg_response_time_hours":  signals.get("avg_response_time_hours"),
            "interview_completion_rate": signals.get("interview_completion_rate"),
            "notice_period_days":       signals.get("notice_period_days"),
            "github_activity_score":    signals.get("github_activity_score"),
            "profile_completeness_score": signals.get("profile_completeness_score"),
            "skill_assessment_scores":  signals.get("skill_assessment_scores", {}),
            "willing_to_relocate":      signals.get("willing_to_relocate"),
            "preferred_work_mode":      signals.get("preferred_work_mode"),
            "expected_salary_range_inr_lpa": signals.get("expected_salary_range_inr_lpa", {}),
        },
    }


@app.get("/export")
def export_csv():
    """Download the submission CSV."""
    if not OUTPUT_PATH.exists():
        raise HTTPException(status_code=404, detail="No submission CSV found. Run /rank first.")
    return FileResponse(
        path=str(OUTPUT_PATH),
        filename="ranked_candidates.csv",
        media_type="text/csv",
    )


@app.get("/jd")
def get_jd():
    """Return the job description text."""
    jd_path = str(JD_PATH) if JD_PATH.exists() else None
    return {"jd_text": get_jd_text(jd_path)}
