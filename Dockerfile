FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
ENV RELIABILITYML_V2_DB=/var/lib/reliabilityml-v2/events.sqlite3

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs/model_constraints.txt ./configs/model_constraints.txt
COPY configs/evaluation/fd001-champion-export.json ./configs/evaluation/fd001-champion-export.json

RUN python -m pip install --no-cache-dir -c configs/model_constraints.txt . "skops==0.16.0"
RUN install -d -o 10001 -g 10001 -m 0700 /var/lib/reliabilityml-v2

USER 10001:10001

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "reliabilityml.api:app", "--host", "127.0.0.1", "--port", "8000"]
