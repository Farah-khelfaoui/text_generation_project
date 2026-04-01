FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

WORKDIR /app

# Install system dependencies (for sentence-transformers and scientific libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir fastapi uvicorn transformers onnxruntime

# Copy the fine-tuned model checkpoint (assumes it exists or will be mounted)
# In production, we'd copy the baked-in model
# COPY ./models/gpt2-stories-final ./models/gpt2-stories-final

# Copy the server code (assuming app.py from project 3 or custom one)
# For now, let's copy a placeholder for text generation
COPY benchmark_latency.py export_onnx.py ./

EXPOSE 8000

# Start deployment server
# CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
CMD ["python", "benchmark_latency.py"]
