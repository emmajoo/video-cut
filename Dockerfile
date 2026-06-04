FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=10000 \
    HOST=0.0.0.0 \
    STORAGE_ROOT=/opt/render/project/src/storage \
    OUTPUTS_DIR=/opt/render/project/src/storage/outputs \
    VIDEOS_DIR=/opt/render/project/src/storage/videos \
    LOCALHOST_JOB_MODE=full \
    LOCALHOST_RENDER_QUALITY_MODE=preview \
    LOCALHOST_MAX_RENDER_WORKERS=1

WORKDIR /opt/render/project/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

RUN mkdir -p "$OUTPUTS_DIR" "$VIDEOS_DIR"

EXPOSE 10000

CMD ["python", "-m", "src.webapp"]
