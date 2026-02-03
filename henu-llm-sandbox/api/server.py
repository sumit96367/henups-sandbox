"""
==============================================================================
HENU LLM SANDBOX - FastAPI Gateway (Secure API Server)
==============================================================================

This is the main entry point for all LLM requests. It handles:
- Authentication & Authorization
- Rate Limiting
- Request Routing to appropriate runtime
- Response streaming
- Security enforcement
"""

import os
import time
import asyncio
from typing import Optional, AsyncGenerator, Dict, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import structlog

# JSON serialization (with fallback)
try:
    import orjson
except ImportError:
    import json as orjson

# Internal imports
import sys
sys.path.append('/sandbox')

from core.model_manager import ModelManager
from core.gpu_controller import GPUController
from security.limiter import RateLimiter, rate_limit_dependency
from security.watchdog import Watchdog

# ==============================================================================
# Configuration
# ==============================================================================

class Settings:
    """Application settings from environment variables."""
    SANDBOX_MODE: str = os.getenv("SANDBOX_MODE", "development")
    API_KEY_REQUIRED: bool = os.getenv("API_KEY_REQUIRED", "true").lower() == "true"
    RATE_LIMIT_RPM: int = int(os.getenv("RATE_LIMIT_RPM", "60"))
    MAX_CONCURRENT_REQUESTS: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", "10"))
    MAX_INPUT_TOKENS: int = int(os.getenv("MAX_INPUT_TOKENS", "4096"))
    MAX_OUTPUT_TOKENS: int = int(os.getenv("MAX_OUTPUT_TOKENS", "2048"))
    ALLOWED_MODELS: List[str] = os.getenv("ALLOWED_MODELS", "llama,mistral,deepseek").split(",")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

settings = Settings()

# ==============================================================================
# Logging Setup
# ==============================================================================

structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer()
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
)

logger = structlog.get_logger()

# ==============================================================================
# Global Instances
# ==============================================================================

model_manager: Optional[ModelManager] = None
gpu_controller: Optional[GPUController] = None
rate_limiter: Optional[RateLimiter] = None
watchdog: Optional[Watchdog] = None
request_semaphore: Optional[asyncio.Semaphore] = None

# ==============================================================================
# Lifecycle Management
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle manager."""
    global model_manager, gpu_controller, rate_limiter, watchdog, request_semaphore
    
    logger.info("🚀 Starting HENU LLM Sandbox...")
    
    # Initialize components
    gpu_controller = GPUController()
    model_manager = ModelManager(gpu_controller=gpu_controller)
    rate_limiter = RateLimiter(requests_per_minute=settings.RATE_LIMIT_RPM)
    watchdog = Watchdog()
    request_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_REQUESTS)
    
    # Start watchdog for abuse detection
    await watchdog.start()
    
    logger.info("✅ HENU LLM Sandbox started successfully", 
                mode=settings.SANDBOX_MODE,
                rate_limit=settings.RATE_LIMIT_RPM)
    
    yield
    
    # Cleanup
    logger.info("🛑 Shutting down HENU LLM Sandbox...")
    await watchdog.stop()
    await model_manager.unload_all()
    logger.info("👋 Goodbye!")

# ==============================================================================
# FastAPI Application
# ==============================================================================

app = FastAPI(
    title="HENU LLM Sandbox",
    description="Secure Local LLM Runtime for HENU OS",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.SANDBOX_MODE == "development" else None,
    redoc_url=None,
)

# CORS Middleware (allow local development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001", 
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
        "http://127.0.0.1:8000",
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",  # Allow any local port
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# ==============================================================================
# Security: Authentication
# ==============================================================================

security = HTTPBearer(auto_error=False)

async def verify_api_key(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> str:
    """Verify API key from Authorization header."""
    if not settings.API_KEY_REQUIRED:
        return "anonymous"
    
    if credentials is None:
        raise HTTPException(status_code=401, detail="Missing API key")
    
    # In production, validate against stored keys
    api_key = credentials.credentials
    if not api_key or len(api_key) < 32:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    return api_key

# ==============================================================================
# Request/Response Models
# ==============================================================================

class Message(BaseModel):
    """Chat message."""
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., max_length=50000)

class CompletionRequest(BaseModel):
    """LLM completion request."""
    model: str = Field(..., description="Model identifier (e.g., 'llama3.2', 'mistral')")
    messages: List[Message] = Field(..., min_items=1, max_items=50)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=4096)
    stream: bool = Field(default=False)
    stop: Optional[List[str]] = Field(default=None, max_items=4)

class CompletionResponse(BaseModel):
    """LLM completion response."""
    id: str
    model: str
    created: int
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]

class ModelInfo(BaseModel):
    """Model information."""
    id: str
    name: str
    runtime: str
    loaded: bool
    memory_gb: float

# ==============================================================================
# Health & Status Endpoints
# ==============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint for container orchestration."""
    return {
        "status": "healthy",
        "timestamp": int(time.time()),
        "version": "1.0.0"
    }

@app.get("/status")
async def status(api_key: str = Depends(verify_api_key)):
    """Detailed system status."""
    gpu_status = await gpu_controller.get_status()
    model_status = await model_manager.get_status()
    
    return {
        "status": "operational",
        "mode": settings.SANDBOX_MODE,
        "gpu": gpu_status,
        "models": model_status,
        "limits": {
            "rate_limit_rpm": settings.RATE_LIMIT_RPM,
            "max_concurrent": settings.MAX_CONCURRENT_REQUESTS,
            "max_input_tokens": settings.MAX_INPUT_TOKENS,
            "max_output_tokens": settings.MAX_OUTPUT_TOKENS,
        }
    }

# ==============================================================================
# Model Management Endpoints
# ==============================================================================

@app.get("/v1/models", response_model=Dict[str, Any])
async def list_models(api_key: str = Depends(verify_api_key)):
    """List available models."""
    models = await model_manager.list_models()
    return {
        "object": "list",
        "data": models
    }

@app.post("/v1/models/{model_id}/load")
async def load_model(
    model_id: str,
    api_key: str = Depends(verify_api_key)
):
    """Load a model into memory."""
    try:
        result = await model_manager.load_model(model_id)
        return {"status": "loaded", "model": model_id, "details": result}
    except Exception as e:
        logger.error("Failed to load model", model=model_id, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/models/{model_id}/unload")
async def unload_model(
    model_id: str,
    api_key: str = Depends(verify_api_key)
):
    """Unload a model from memory."""
    try:
        await model_manager.unload_model(model_id)
        return {"status": "unloaded", "model": model_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==============================================================================
# Chat Completion Endpoint (OpenAI-Compatible)
# ==============================================================================

@app.post("/v1/chat/completions")
async def chat_completion(
    request: CompletionRequest,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(verify_api_key),
    _rate_limit: None = Depends(rate_limit_dependency)
):
    """
    OpenAI-compatible chat completion endpoint.
    Supports both streaming and non-streaming responses.
    """
    
    # Acquire semaphore for concurrency control
    async with request_semaphore:
        logger.info("Chat completion request", 
                    model=request.model, 
                    messages=len(request.messages),
                    stream=request.stream)
        
        # Validate model
        if not await model_manager.is_model_available(request.model):
            raise HTTPException(
                status_code=404, 
                detail=f"Model '{request.model}' not found. Use /v1/models to list available models."
            )
        
        # Check GPU availability
        if not await gpu_controller.can_run_inference():
            raise HTTPException(
                status_code=503,
                detail="GPU resources exhausted. Please try again later."
            )
        
        try:
            if request.stream:
                # Streaming response
                return StreamingResponse(
                    generate_stream(request),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                    }
                )
            else:
                # Non-streaming response
                result = await model_manager.generate(
                    model=request.model,
                    messages=[m.model_dump() for m in request.messages],
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    stop=request.stop
                )
                
                return CompletionResponse(
                    id=f"chatcmpl-{int(time.time()*1000)}",
                    model=request.model,
                    created=int(time.time()),
                    choices=[{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": result["content"]
                        },
                        "finish_reason": result.get("finish_reason", "stop")
                    }],
                    usage=result.get("usage", {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0
                    })
                )
                
        except Exception as e:
            logger.error("Chat completion failed", error=str(e))
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


async def generate_stream(request: CompletionRequest) -> AsyncGenerator[str, None]:
    """Generate streaming response in SSE format."""
    try:
        async for chunk in model_manager.generate_stream(
            model=request.model,
            messages=[m.model_dump() for m in request.messages],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stop=request.stop
        ):
            data = {
                "id": f"chatcmpl-{int(time.time()*1000)}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request.model,
                "choices": [{
                    "index": 0,
                    "delta": {"content": chunk},
                    "finish_reason": None
                }]
            }
            yield f"data: {orjson.dumps(data).decode()}\n\n"
        
        # Send final chunk
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        logger.error("Stream generation failed", error=str(e))
        yield f"data: {orjson.dumps({'error': str(e)}).decode()}\n\n"

# ==============================================================================
# Error Handlers
# ==============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": exc.detail,
                "type": "api_error",
                "code": exc.status_code
            }
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.error("Unexpected error", error=str(exc))
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": "Internal server error",
                "type": "internal_error",
                "code": 500
            }
        }
    )


# ==============================================================================
# Main Entry Point
# ==============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.SANDBOX_MODE == "development",
        workers=1,  # Single worker for GPU sharing
        log_level=settings.LOG_LEVEL.lower()
    )
