FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY eval ./eval
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

ENV MMRAG_USE_CLIP=0
EXPOSE 8088
CMD ["python", "-m", "mmrag.cli", "serve"]
