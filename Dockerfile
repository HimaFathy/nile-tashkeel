#   docker build -t nile-tashkeel .
#   docker run --rm nile-tashkeel                      # tests only, no data needed
#   docker run --rm nile-tashkeel make data train eval # full reproduction (~300 MB download)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY pyproject.toml README.md Makefile ./
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY models ./models

RUN pip install --no-cache-dir -e ".[test]"

# The committed model is enough to diacritize a sentence without training.
CMD ["python3", "-m", "pytest", "tests/", "-q"]
