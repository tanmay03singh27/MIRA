FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/tmp/numba
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY backend/__init__.py backend/
COPY backend/app/ backend/app/
COPY models/ models/
COPY artifacts/ artifacts/
COPY --from=web /web/dist frontend/dist
RUN useradd --create-home mira
USER mira
EXPOSE 8000
# PORT is set by most hosting services.
CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
