# Dockerfile
# =========
# Optimized for Render / Railway / Cloud Run / HF Spaces / local Docker.
#
# Installs CPU-only PyTorch before requirements.txt so sentence-transformers
# does NOT pull ~2 GB of unused NVIDIA CUDA libraries on Linux cloud hosts.
#
# VOLUMES EXPECTED (optional — auto-reseeds if ephemeral):
#   /app/chroma_db   <- ChromaDB persistence (seed docs + pitch cache)

FROM python:3.11-slim

# System dependencies needed by chromadb / tokenizers / native wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first (dramatically smaller & faster builds on Render)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy and install Python dependencies (layer-cache friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

# Ensure chroma_db is writable even on hosts running non-root
RUN mkdir -p /app/chroma_db && chmod -R 777 /app/chroma_db

# Streamlit default port (Render injects PORT=10000 automatically)
EXPOSE 8501

ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ENV PORT=8501

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
