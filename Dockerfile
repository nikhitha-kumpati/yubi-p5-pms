FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN pip install --no-deps -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./

RUN python -m unittest discover -s tests -v

CMD ["python", "-m", "src.main", "--accounts", "50", "--days", "504", "--seed", "42", "--verify-invariants"]
