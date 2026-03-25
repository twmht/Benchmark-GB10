#!/usr/bin/env python3
"""
Embedding Server for BGE-M3 (using local model)
Provides OpenAI-compatible API for embeddings
"""
import os
from typing import List, Optional
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn

app = FastAPI(title="Embedding Server", version="1.0.0")

# Model cache
models = {}

# Available models configuration - using Docker mounted paths
MODEL_CONFIG = {
    "bge-m3": {
        "model_id": "/models/bge-m3",
        "dimension": 1024,
        "special_encode": False,
    },
    "embedding-gemma": {
        "model_id": "/models/embeddinggemma-300m",
        "dimension": 768,
        "special_encode": True,  # Supports encode_query/encode_document
    },
}


class EmbeddingRequest(BaseModel):
    model: str
    input: str | List[str]
    input_type: Optional[str] = "document"
    encoding_format: Optional[str] = "float"


class EmbeddingData(BaseModel):
    object: str = "embedding"
    embedding: List[float]
    index: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingData]
    model: str
    usage: dict


def load_model(model_name: str):
    """Load and cache model"""
    if model_name in models:
        return models[model_name]

    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Model {model_name} not supported. Available: {list(MODEL_CONFIG.keys())}")

    config = MODEL_CONFIG[model_name]
    print(f"Loading model: {model_name} from {config['model_id']}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(config["model_id"], device=device)
    models[model_name] = model

    print(f"Model {model_name} loaded on {device}")
    return model


@app.on_event("startup")
async def startup_event():
    """Preload models on startup"""
    print("Starting Embedding Server...")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Preload default model
    default_model = os.getenv("DEFAULT_MODEL", "bge-m3")
    if default_model in MODEL_CONFIG:
        try:
            load_model(default_model)
        except Exception as e:
            print(f"Warning: Could not preload {default_model}: {e}")


@app.get("/")
async def root():
    return {
        "message": "Embedding Server",
        "models": list(MODEL_CONFIG.keys()),
        "cuda_available": torch.cuda.is_available(),
    }


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)"""
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "owned_by": "local",
                "dimension": config["dimension"],
            }
            for model_name, config in MODEL_CONFIG.items()
        ],
    }


@app.post("/v1/embeddings")
async def create_embeddings(request: EmbeddingRequest):
    """Create embeddings (OpenAI-compatible API)"""
    try:
        # Load model
        model = load_model(request.model)

        # Prepare input
        if isinstance(request.input, str):
            texts = [request.input]
        else:
            texts = request.input

        # Generate embeddings
        config = MODEL_CONFIG[request.model]

        if config.get("special_encode") and request.model == "embedding-gemma":
            # EmbeddingGemma uses special encode methods
            if request.input_type == "query":
                embeddings = model.encode_query(texts)
            else:  # document
                embeddings = model.encode_document(texts)
        else:
            # Standard encoding for other models (e.g., BGE-M3)
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

        # Format response
        data = [
            EmbeddingData(
                embedding=embedding.tolist(),
                index=i
            )
            for i, embedding in enumerate(embeddings)
        ]

        return EmbeddingResponse(
            data=data,
            model=request.model,
            usage={
                "prompt_tokens": sum(len(text.split()) for text in texts),
                "total_tokens": sum(len(text.split()) for text in texts),
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": list(models.keys()),
        "cuda_available": torch.cuda.is_available(),
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
