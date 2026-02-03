"""
==============================================================================
HENU LLM SANDBOX - Model Manager (Brain Inside Sandbox)
==============================================================================

Manages all LLM models across different runtimes:
- Ollama: Easy local models
- vLLM: High-performance serving
- Transformers: Custom HuggingFace models
"""

import os
import asyncio
from typing import Dict, List, Optional, Any, AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum
import structlog

# Runtime imports (lazy loaded)
from runtimes.ollama import OllamaRuntime
from runtimes.vllm import VLLMRuntime
from runtimes.hf import HuggingFaceRuntime

logger = structlog.get_logger()


class RuntimeType(str, Enum):
    """Supported LLM runtimes."""
    OLLAMA = "ollama"
    VLLM = "vllm"
    HUGGINGFACE = "huggingface"
    TGI = "tgi"  # Text Generation Inference


@dataclass
class ModelConfig:
    """Model configuration."""
    id: str
    name: str
    runtime: RuntimeType
    path: Optional[str] = None
    size_gb: float = 0.0
    max_context: int = 4096
    quantization: Optional[str] = None  # q4_0, q8_0, fp16, etc.
    gpu_layers: int = -1  # -1 = all layers on GPU
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedModel:
    """Represents a loaded model instance."""
    config: ModelConfig
    runtime_instance: Any
    loaded_at: float
    memory_used_gb: float
    request_count: int = 0


class ModelManager:
    """
    Central model management system.
    
    Responsibilities:
    - Model discovery and registration
    - Model loading/unloading with memory management
    - Request routing to appropriate runtime
    - Model lifecycle management
    """
    
    # Pre-configured models (can be extended via config file)
    DEFAULT_MODELS = {
        # ======================================================================
        # Ollama Models (Easy Local)
        # ======================================================================
        "llama3.2": ModelConfig(
            id="llama3.2",
            name="Llama 3.2 (3B)",
            runtime=RuntimeType.OLLAMA,
            size_gb=2.0,
            max_context=8192
        ),
        "llama3.2:70b": ModelConfig(
            id="llama3.2:70b",
            name="Llama 3.2 (70B)",
            runtime=RuntimeType.OLLAMA,
            size_gb=40.0,
            max_context=8192
        ),
        "mistral": ModelConfig(
            id="mistral",
            name="Mistral 7B",
            runtime=RuntimeType.OLLAMA,
            size_gb=4.1,
            max_context=32768
        ),
        "deepseek-coder": ModelConfig(
            id="deepseek-coder",
            name="DeepSeek Coder",
            runtime=RuntimeType.OLLAMA,
            size_gb=6.7,
            max_context=16384
        ),
        "codellama": ModelConfig(
            id="codellama",
            name="Code Llama",
            runtime=RuntimeType.OLLAMA,
            size_gb=4.0,
            max_context=16384
        ),
        "phi3": ModelConfig(
            id="phi3",
            name="Phi-3 Mini",
            runtime=RuntimeType.OLLAMA,
            size_gb=2.3,
            max_context=4096
        ),
        "qwen2": ModelConfig(
            id="qwen2",
            name="Qwen 2",
            runtime=RuntimeType.OLLAMA,
            size_gb=4.4,
            max_context=32768
        ),
        
        # ======================================================================
        # HuggingFace Models (Custom/Advanced)
        # ======================================================================
        "microsoft/phi-2": ModelConfig(
            id="microsoft/phi-2",
            name="Phi-2 (2.7B)",
            runtime=RuntimeType.HUGGINGFACE,
            path="microsoft/phi-2",
            size_gb=5.5,
            max_context=2048
        ),
        "Qwen/Qwen2.5-7B-Instruct": ModelConfig(
            id="Qwen/Qwen2.5-7B-Instruct",
            name="Qwen 2.5 (7B Instruct)",
            runtime=RuntimeType.HUGGINGFACE,
            path="Qwen/Qwen2.5-7B-Instruct",
            size_gb=14.0,
            max_context=32768
        ),
        "deepseek-ai/deepseek-coder-6.7b-instruct": ModelConfig(
            id="deepseek-ai/deepseek-coder-6.7b-instruct",
            name="DeepSeek Coder (6.7B)",
            runtime=RuntimeType.HUGGINGFACE,
            path="deepseek-ai/deepseek-coder-6.7b-instruct",
            size_gb=13.0,
            max_context=16384
        ),
        "codellama/CodeLlama-7b-Instruct-hf": ModelConfig(
            id="codellama/CodeLlama-7b-Instruct-hf",
            name="CodeLlama (7B Instruct)",
            runtime=RuntimeType.HUGGINGFACE,
            path="codellama/CodeLlama-7b-Instruct-hf",
            size_gb=13.0,
            max_context=16384
        ),
        
        # ======================================================================
        # vLLM Models (High Performance)
        # ======================================================================
        "vllm/meta-llama/Llama-3.2-3B-Instruct": ModelConfig(
            id="vllm/meta-llama/Llama-3.2-3B-Instruct",
            name="Llama 3.2 (3B) - vLLM",
            runtime=RuntimeType.VLLM,
            path="meta-llama/Llama-3.2-3B-Instruct",
            size_gb=6.0,
            max_context=8192
        ),
        "vllm/mistralai/Mistral-7B-Instruct-v0.3": ModelConfig(
            id="vllm/mistralai/Mistral-7B-Instruct-v0.3",
            name="Mistral 7B - vLLM",
            runtime=RuntimeType.VLLM,
            path="mistralai/Mistral-7B-Instruct-v0.3",
            size_gb=14.0,
            max_context=32768
        ),
    }
    
    def __init__(
        self,
        gpu_controller: Any,
        max_loaded_models: int = 2,
        models_dir: str = "/sandbox/models"
    ):
        self.gpu_controller = gpu_controller
        self.max_loaded_models = max_loaded_models
        self.models_dir = models_dir
        
        # Model registry
        self.available_models: Dict[str, ModelConfig] = dict(self.DEFAULT_MODELS)
        self.loaded_models: Dict[str, LoadedModel] = {}
        
        # Runtime instances
        self._runtimes: Dict[RuntimeType, Any] = {}
        
        # Lock for thread-safe operations
        self._lock = asyncio.Lock()
        
        logger.info("ModelManager initialized", 
                    max_models=max_loaded_models,
                    available=len(self.available_models))
    
    # ==========================================================================
    # Runtime Management
    # ==========================================================================
    
    def _get_runtime(self, runtime_type: RuntimeType) -> Any:
        """Get or create runtime instance."""
        if runtime_type not in self._runtimes:
            if runtime_type == RuntimeType.OLLAMA:
                self._runtimes[runtime_type] = OllamaRuntime()
            elif runtime_type == RuntimeType.VLLM:
                self._runtimes[runtime_type] = VLLMRuntime()
            elif runtime_type == RuntimeType.HUGGINGFACE:
                self._runtimes[runtime_type] = HuggingFaceRuntime()
            else:
                raise ValueError(f"Unsupported runtime: {runtime_type}")
        
        return self._runtimes[runtime_type]
    
    # ==========================================================================
    # Model Discovery
    # ==========================================================================
    
    async def discover_models(self) -> List[ModelConfig]:
        """Discover available models from all runtimes."""
        discovered = []
        
        # Discover from Ollama
        try:
            ollama = self._get_runtime(RuntimeType.OLLAMA)
            ollama_models = await ollama.list_models()
            for model in ollama_models:
                if model["name"] not in self.available_models:
                    config = ModelConfig(
                        id=model["name"],
                        name=model.get("details", {}).get("family", model["name"]),
                        runtime=RuntimeType.OLLAMA,
                        size_gb=model.get("size", 0) / (1024**3)
                    )
                    self.available_models[model["name"]] = config
                    discovered.append(config)
        except Exception as e:
            logger.warning("Failed to discover Ollama models", error=str(e))
        
        # Discover local HuggingFace models
        try:
            if os.path.exists(self.models_dir):
                for model_dir in os.listdir(self.models_dir):
                    model_path = os.path.join(self.models_dir, model_dir)
                    if os.path.isdir(model_path) and model_dir not in self.available_models:
                        config = ModelConfig(
                            id=model_dir,
                            name=model_dir,
                            runtime=RuntimeType.HUGGINGFACE,
                            path=model_path
                        )
                        self.available_models[model_dir] = config
                        discovered.append(config)
        except Exception as e:
            logger.warning("Failed to discover local models", error=str(e))
        
        return discovered
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """List all available models."""
        await self.discover_models()
        
        return [
            {
                "id": config.id,
                "object": "model",
                "created": 0,
                "owned_by": "henu-sandbox",
                "runtime": config.runtime.value,
                "loaded": config.id in self.loaded_models,
                "size_gb": config.size_gb,
                "max_context": config.max_context
            }
            for config in self.available_models.values()
        ]
    
    async def is_model_available(self, model_id: str) -> bool:
        """Check if a model is available."""
        if model_id in self.available_models:
            return True
        
        # Try to discover it
        await self.discover_models()
        return model_id in self.available_models
    
    # ==========================================================================
    # Model Loading/Unloading
    # ==========================================================================
    
    async def load_model(self, model_id: str) -> Dict[str, Any]:
        """Load a model into memory."""
        async with self._lock:
            # Check if already loaded
            if model_id in self.loaded_models:
                logger.info("Model already loaded", model=model_id)
                return {"status": "already_loaded"}
            
            # Get model config
            if model_id not in self.available_models:
                raise ValueError(f"Unknown model: {model_id}")
            
            config = self.available_models[model_id]
            
            # Check GPU memory
            available_memory = await self.gpu_controller.get_available_memory()
            if config.size_gb > available_memory:
                # Try to unload least used model
                if self.loaded_models:
                    await self._evict_model()
                    available_memory = await self.gpu_controller.get_available_memory()
                
                if config.size_gb > available_memory:
                    raise MemoryError(
                        f"Insufficient GPU memory. Need {config.size_gb}GB, "
                        f"available {available_memory}GB"
                    )
            
            # Check model count limit
            if len(self.loaded_models) >= self.max_loaded_models:
                await self._evict_model()
            
            # Load via appropriate runtime
            runtime = self._get_runtime(config.runtime)
            logger.info("Loading model", model=model_id, runtime=config.runtime.value)
            
            import time
            start_time = time.time()
            await runtime.load_model(config)
            load_time = time.time() - start_time
            
            # Track loaded model
            self.loaded_models[model_id] = LoadedModel(
                config=config,
                runtime_instance=runtime,
                loaded_at=time.time(),
                memory_used_gb=config.size_gb
            )
            
            # Update GPU controller
            await self.gpu_controller.allocate_memory(config.size_gb)
            
            logger.info("Model loaded successfully", 
                       model=model_id, 
                       load_time=f"{load_time:.2f}s")
            
            return {
                "status": "loaded",
                "load_time_seconds": load_time,
                "memory_used_gb": config.size_gb
            }
    
    async def unload_model(self, model_id: str) -> None:
        """Unload a model from memory."""
        async with self._lock:
            if model_id not in self.loaded_models:
                logger.warning("Model not loaded", model=model_id)
                return
            
            loaded = self.loaded_models[model_id]
            runtime = loaded.runtime_instance
            
            logger.info("Unloading model", model=model_id)
            await runtime.unload_model(loaded.config)
            
            # Free GPU memory
            await self.gpu_controller.free_memory(loaded.memory_used_gb)
            
            del self.loaded_models[model_id]
            logger.info("Model unloaded", model=model_id)
    
    async def unload_all(self) -> None:
        """Unload all models."""
        model_ids = list(self.loaded_models.keys())
        for model_id in model_ids:
            await self.unload_model(model_id)
    
    async def _evict_model(self) -> None:
        """Evict least recently used model."""
        if not self.loaded_models:
            return
        
        # Find LRU model (lowest request count)
        lru_model = min(
            self.loaded_models.items(),
            key=lambda x: x[1].request_count
        )[0]
        
        logger.info("Evicting LRU model", model=lru_model)
        await self.unload_model(lru_model)
    
    # ==========================================================================
    # Inference
    # ==========================================================================
    
    async def generate(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Generate completion (non-streaming)."""
        
        # Ensure model is loaded
        if model not in self.loaded_models:
            await self.load_model(model)
        
        loaded = self.loaded_models[model]
        loaded.request_count += 1
        
        runtime = loaded.runtime_instance
        
        result = await runtime.generate(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop
        )
        
        return result
    
    async def generate_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None
    ) -> AsyncGenerator[str, None]:
        """Generate completion (streaming)."""
        
        # Ensure model is loaded
        if model not in self.loaded_models:
            await self.load_model(model)
        
        loaded = self.loaded_models[model]
        loaded.request_count += 1
        
        runtime = loaded.runtime_instance
        
        async for chunk in runtime.generate_stream(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop
        ):
            yield chunk
    
    # ==========================================================================
    # Status
    # ==========================================================================
    
    async def get_status(self) -> Dict[str, Any]:
        """Get model manager status."""
        return {
            "available_models": len(self.available_models),
            "loaded_models": list(self.loaded_models.keys()),
            "max_loaded_models": self.max_loaded_models,
            "models": {
                model_id: {
                    "name": loaded.config.name,
                    "runtime": loaded.config.runtime.value,
                    "memory_gb": loaded.memory_used_gb,
                    "request_count": loaded.request_count
                }
                for model_id, loaded in self.loaded_models.items()
            }
        }
