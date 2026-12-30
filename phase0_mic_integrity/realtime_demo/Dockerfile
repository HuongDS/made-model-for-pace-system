FROM python:3.11-slim

WORKDIR /app

# System audio libs (libsndfile)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download PACE WeSpeaker ResNet34-LM ONNX into image cache for instant startup
ENV HF_HOME=/app/.cache/huggingface
RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('onnx-community/wespeaker-voxceleb-resnet34-LM', 'onnx/model.onnx')"

COPY src/ ./src/
COPY server.py index.html mic_integrity.onnx ./

# Hugging Face Spaces Docker SDK uses port 7860 and non-root user (uid 1000)
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
