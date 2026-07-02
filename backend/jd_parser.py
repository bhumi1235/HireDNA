"""
jd_parser.py — Parses the job description from a .docx file.
Returns a structured JD object and a plain-text string for embedding.
"""

import re
from pathlib import Path
from typing import Optional

try:
    import docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


# Fallback: hardcoded JD text extracted from job_description.docx
# This ensures rank.py works even if python-docx is not installed.
HARDCODED_JD_TEXT = """
Senior AI Engineer — Founding Team
Company: Redrob AI (Series A AI-native talent intelligence platform)
Location: Pune/Noida, India (Hybrid) | Open to relocation from Tier-1 Indian cities
Experience Required: 5-9 years

What you'd actually be doing:
Own the intelligence layer — ranking, retrieval, and matching systems.
Ship v2 ranking system using embeddings, hybrid retrieval, LLM-based re-ranking.
Set up evaluation infrastructure: offline benchmarks, A/B testing, recruiter-feedback loops.
Drive long-term architecture for candidate-JD matching at scale.

Things you absolutely need:
- Production experience with embeddings-based retrieval systems (sentence-transformers, OpenAI embeddings, BGE, E5)
- Production experience with vector databases: Pinecone, Weaviate, Qdrant, Milvus, Elasticsearch, FAISS
- Strong Python
- Hands-on experience designing evaluation frameworks for ranking systems: NDCG, MRR, MAP, A/B testing

Things we'd like you to have:
- LLM fine-tuning experience (LoRA, QLoRA, PEFT)
- Experience with learning-to-rank models (XGBoost-based or neural)
- Prior exposure to HR-tech, recruiting tech, or marketplace products
- Background in distributed systems or large-scale inference optimization
- Open-source contributions in AI/ML

Ideal candidate profile:
- 6-8 years total, 4-5 in applied ML/AI at product companies (not services)
- Shipped at least one end-to-end ranking, search, or recommendation system to real users
- Strong opinions about retrieval (hybrid vs dense), evaluation, LLM integration
- Located in or willing to relocate to Noida or Pune
- Active on platform, in job market

Disqualifiers:
- Pure research without production deployment
- AI experience only from recent LangChain/OpenAI wrapper projects
- Senior engineer who hasn't written production code in 18 months
- Entire career at TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini (pure consulting)
- Primary expertise in computer vision, speech, robotics without NLP/IR
- Title-chasers switching companies every 1.5 years
"""


def parse_jd_docx(docx_path: str) -> str:
    """Extract full text from a .docx job description file."""
    if not DOCX_AVAILABLE:
        print("[jd_parser] python-docx not available, using hardcoded JD text.")
        return HARDCODED_JD_TEXT.strip()

    path = Path(docx_path)
    if not path.exists():
        print(f"[jd_parser] File not found: {docx_path}, using hardcoded JD text.")
        return HARDCODED_JD_TEXT.strip()

    try:
        doc = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
    except Exception as e:
        print(f"[jd_parser] Error reading docx: {e}. Using hardcoded JD text.")
        return HARDCODED_JD_TEXT.strip()


def get_jd_text(docx_path: Optional[str] = None) -> str:
    """
    Main entry point. Returns JD text for embedding and scoring.
    Falls back gracefully if docx is unavailable.
    """
    if docx_path:
        return parse_jd_docx(docx_path)
    return HARDCODED_JD_TEXT.strip()
