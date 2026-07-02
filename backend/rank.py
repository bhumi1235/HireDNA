"""
rank.py - CLI entry point for the HireDNA ranking pipeline.

Usage (as per submission spec):
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Optional flags:
    --jd           Path to job_description.docx (defaults to built-in JD text)
    --no-filter    Disable eligibility pre-filter

This script is designed to run:
  - Network-free (fully offline, no external API calls)
  - Within 5 minutes on CPU with 16GB RAM
  - Producing exactly 100 rows in the official submission format
"""

import argparse
import os
import sys
from pathlib import Path

# Force UTF-8 output on Windows consoles (avoids cp1252 UnicodeEncodeError)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Load .env from project root (GEMINI_API_KEY, etc.)
# rank.py lives in backend/, so project root is one level up
_ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    _env_file = _ROOT / ".env"
    if _env_file.exists():
        load_dotenv(_env_file, override=False)
except ImportError:
    pass  # dotenv optional; fall back to system env vars

# Add backend directory to path
sys.path.insert(0, str(Path(__file__).parent))

from ranker import HireDNARanker
from validate_submission import validate_submission  # official validator


def parse_args():
    parser = argparse.ArgumentParser(
        description="HireDNA - AI Candidate Ranking Pipeline"
    )
    parser.add_argument(
        "--candidates",
        default="./India_runs_data_and_ai_challenge/candidates.jsonl",
        help="Path to candidates.jsonl file",
    )
    parser.add_argument(
        "--out",
        default="./outputs/submission.csv",
        help="Output path for ranked submission CSV",
    )
    parser.add_argument(
        "--jd",
        default=None,
        help="Path to job_description.docx (optional, uses built-in JD if not provided)",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Disable eligibility pre-filter",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("[rank] Running in fully local mode (no external API calls).")

    # Auto-detect JD path if not provided
    jd_path = args.jd
    if not jd_path:
        candidates = [
            "./India_runs_data_and_ai_challenge/job_description.docx",
            "./job_description.docx",
            "../India_runs_data_and_ai_challenge/job_description.docx",
        ]
        for p in candidates:
            if Path(p).exists():
                jd_path = p
                print(f"[rank] Auto-detected JD: {jd_path}")
                break
        if not jd_path:
            print("[rank] job_description.docx not found - using built-in JD text.")

    print("\n" + "=" * 60)
    print("  HireDNA - Intelligent Candidate Ranking")
    print("  Redrob India Runs Data & AI Challenge")
    print("=" * 60 + "\n")

    ranker = HireDNARanker(jd_path=jd_path)

    results = ranker.run(
        candidates_path=args.candidates,
        output_path=args.out,
        apply_filter=not args.no_filter,
    )

    # ── Validate output with official validator ────────────────────────────────
    print(f"\n[rank] Validating submission with official validator...")
    # Copy validate_submission.py to output directory context
    errors = validate_submission(args.out)
    if errors:
        print(f"[rank] [FAIL] Validation FAILED ({len(errors)} issue(s)):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("[rank] [OK] Submission valid! Passes all official checks.")

    # -- Print summary -------------------------------------------------------
    print("\n" + "-" * 60)
    print("  TOP 10 RANKED CANDIDATES")
    print("-" * 60)
    for i, r in enumerate(results[:10], 1):
        cid = r["candidate_id"]
        score = r["submission_score"]
        reasoning = r["reasoning"]
        print(f"  #{i:2d}  {cid}  score={score:.4f}  {reasoning[:70]}...")
    print("-" * 60)
    print(f"\n  Full ranking: {args.out}")
    print(f"  Validate:     python validate_submission.py {args.out}")
    print()


if __name__ == "__main__":
    main()
