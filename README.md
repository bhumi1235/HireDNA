# 🧬 HireDNA

> **AI-assisted Candidate Intelligence Platform**
>
> Helping recruiters move beyond keyword matching.

Built for the **Redrob India Runs Data & AI Challenge**.

HireDNA is a hybrid candidate ranking system that combines structured scoring with semantic retrieval to identify the best candidates for a job description. Rather than relying on exact keyword matching, it evaluates conceptual similarity, recruiter-readiness signals, and experience to generate an explainable shortlist.

---

# 🚀 Features

- Hybrid deterministic candidate ranking
- Semantic retrieval using Sentence Transformers + FAISS
- Recruiter-readiness scoring (availability & engagement signals)
- Explainable candidate reasoning
- Offline, CPU-only inference
- FastAPI backend
- Premium Next.js recruiter dashboard
- Fully compliant submission CSV generation

---

# 🏗️ Architecture

```
                   Candidate Dataset
                          │
                          ▼
          Eligibility & Profile Integrity Filter
                          │
                          ▼
              Structured Candidate Scoring
                          │
                          ▼
     Semantic Retrieval (MiniLM + FAISS Embeddings)
                          │
                          ▼
             Composite Ranking Engine
                          │
                          ▼
         Explainable Candidate Reasoning
                          │
                          ▼
                 submission.csv
                          │
                          ▼
            Next.js Recruiter Dashboard
```

---

# ⚙️ Ranking Pipeline

## Stage 1 — Eligibility & Profile Integrity

Filters out candidates that do not satisfy minimum ranking constraints and removes structurally inconsistent profiles before deeper evaluation.

---

## Stage 2 — Structured Candidate Scoring

Calculates deterministic scores using structured profile information including:

- Experience
- Career progression
- Role relevance
- Recruiter-readiness signals

---

## Stage 3 — Semantic Retrieval

Uses **all-MiniLM-L6-v2** together with **FAISS** for efficient semantic retrieval.

Instead of matching exact keywords, HireDNA compares:

- Professional summary
- Skills
- Recent roles
- Experience snippets

against the supplied Job Description.

---

## Stage 4 — Composite Ranking

Combines:

- Semantic similarity
- Experience relevance
- Career progression
- Recruiter-readiness signals

into a final deterministic ranking score.

Each candidate is accompanied by concise, evidence-based reasoning generated entirely from profile data.

No hosted LLM APIs are used during inference.

---

# 📊 Recruiter Dashboard

The web interface provides recruiters with:

- Candidate leaderboard
- Composite score visualization
- Semantic reasoning
- Skill overview
- Exportable rankings

Built with:

- Next.js
- React
- Tailwind CSS
- Framer Motion
- Recharts

---

# 🛠️ Tech Stack

## Backend

- Python 3.11
- FastAPI
- sentence-transformers
- faiss-cpu
- Pandas

## Frontend

- Next.js
- React
- Tailwind CSS
- Framer Motion
- Recharts

---

# ▶️ Getting Started

## Clone the repository

```bash
git clone https://github.com/USERNAME/HireDNA.git
cd HireDNA
```

---

## Create a virtual environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

---

## Install dependencies

```bash
pip install -r backend/requirements.txt
```

---

## Generate the ranked submission

```bash
python backend/rank.py \
  --candidates ./India_runs_data_and_ai_challenge/candidates.jsonl \
  --out ./outputs/submission.csv
```

The ranking pipeline:

- Runs entirely offline
- Uses CPU only
- Produces a deterministic ranking
- Generates a submission compatible with the official validator

---

## Start the backend

```bash
uvicorn backend.main:app --reload
```

---

## Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open:

```
http://localhost:3000
```

---

# 📂 Project Structure

```
backend/
    main.py
    rank.py
    ranker.py
    data_loader.py

frontend/
    Next.js application

outputs/
    submission.csv

README.md
Dockerfile
submission_metadata.yaml
```

---

# 🎯 Project Highlights

- Hybrid semantic + deterministic ranking
- Offline CPU-only execution
- FAISS vector search
- Explainable rankings
- Recruiter-focused workflow
- Reproducible pipeline
- Built for the Redrob India Runs Data & AI Challenge

---

# 📜 License

This project was developed for the **Redrob India Runs Data & AI Challenge**.
