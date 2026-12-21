FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    FLASK_APP=app.py

WORKDIR /app

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user

# Install CPU-only PyTorch first so Linux does not pull multi-GB CUDA wheels
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt transformers safetensors gunicorn

# Pre-download and save Falconsai/nsfw_image_detection locally inside the image
RUN python -c "from pathlib import Path; from transformers import AutoImageProcessor, AutoModelForImageClassification; d = Path('/app/models/nsfw_image_detection'); d.mkdir(parents=True, exist_ok=True); AutoImageProcessor.from_pretrained('Falconsai/nsfw_image_detection').save_pretrained(d); AutoModelForImageClassification.from_pretrained('Falconsai/nsfw_image_detection').save_pretrained(d)"

COPY --chown=user:user . .
RUN chown -R user:user /app

USER user

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
