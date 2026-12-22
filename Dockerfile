# Single-container Dockerfile for Hugging Face Spaces (port 7860)
FROM node:20-alpine AS frontend_build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
ARG VITE_API_URL=""
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend /app/backend
COPY dataset /app/dataset
COPY model_repository /app/model_repository
COPY storage /app/storage
COPY --from=frontend_build /app/frontend/dist /app/frontend/dist

ENV SERVE_FRONTEND=true \
    USE_CELERY=false \
    LOW_VRAM_MODE=true \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface

WORKDIR /app/backend
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
