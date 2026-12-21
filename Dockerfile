FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only code is copied: no .env, data, CSVs or model artefacts enter the image.
COPY src/*.py src/
COPY api/*.py api/
COPY db/*.py db/
COPY mlops/*.py mlops/

RUN useradd --create-home --uid 10001 acdc && mkdir -p data/cache && chown -R acdc data
USER acdc

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
