# Build: docker build -t hiredna .
# Run: docker run --rm -v $(pwd)/outputs:/app/outputs hiredna

FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY backend/ backend/
COPY scripts/ scripts/

# By default we assume the data challenge folder is mounted or copied in.
# For a fully self-contained image, uncomment the line below (note: candidates.jsonl is large)
# COPY India_runs_data_and_ai_challenge/ India_runs_data_and_ai_challenge/

# Create outputs directory
RUN mkdir -p outputs

# The single reproducible command required by the spec
CMD ["python", "backend/rank.py", "--candidates", "./India_runs_data_and_ai_challenge/candidates.jsonl", "--out", "./outputs/submission.csv"]
