# ← 改：12.8.0 → 13.0.0，GB10 需要 CUDA 13
FROM nvcr.io/nvidia/pytorch:25.09-py3

WORKDIR /app

# Install Python and curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    curl \
    && rm -rf /var/lib/apt/lists/*


RUN pip install --no-cache-dir --break-system-packages \
    fastapi==0.115.0 \
    uvicorn[standard]==0.32.0 \
    sentence-transformers==5.1.2 \
    pydantic==2.10.3


# Copy application
COPY embedding_app.py /app/app.py

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

CMD ["python3", "app.py"]
