"""
==============================================================================
HENU LLM SANDBOX - vLLM Runtime
==============================================================================

Adapter for vLLM - High-performance LLM serving.
vLLM provides optimized inference with continuous batching.
"""

import os
import asyncio
from typing import Dict, List, Optional, Any, AsyncGenerator
import structlog

logger = structlog.get_logger()


class VLLMRuntime:
    """
    vLLM runtime adapter.
    
    vLLM is a high-performance library for LLM inference.
    Features:
    - PagedAttention for memory efficiency
    - Continuous batching for throughput
    - Tensor parallelism for multi-GPU
    """
    
    def __init__(
        self,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
        max_model_len: Optional[int] = None
    ):
        """
        Initialize vLLM runtime.
        
        Args:
            tensor_parallel_size: Number of GPUs for tensor parallelism
            gpu_memory_utilization: Fraction of GPU memory to use
            max_model_len: Maximum sequence length
        """
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        
        # vLLM engine (lazy loaded)
        self._engine = None
        self._tokenizer = None
        
        # Loaded models
        self._loaded_model: Optional[str] = None
        
        logger.info("vLLM runtime initialized",
                   tp_size=tensor_parallel_size,
                   gpu_util=gpu_memory_utilization)
    
    async def is_available(self) -> bool:
        """Check if vLLM is available."""
        try:
            import vllm
            return True
        except ImportError:
            logger.warning("vLLM not installed")
            return False
    
    async def load_model(self, config: Any) -> Dict[str, Any]:
        """
        Load a model with vLLM.
        
        Args:
            config: Model configuration
            
        Returns:
            Load status
        """
        model_path = config.path or config.id
        
        logger.info("Loading model with vLLM", model=model_path)
        
        try:
            from vllm import LLM, SamplingParams
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.engine.async_llm_engine import AsyncLLMEngine
            
            # Configure engine args
            engine_args = AsyncEngineArgs(
                model=model_path,
                tensor_parallel_size=self.tensor_parallel_size,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_len or config.max_context,
                dtype="auto",
                trust_remote_code=True
            )
            
            # Create async engine
            self._engine = AsyncLLMEngine.from_engine_args(engine_args)
            self._loaded_model = config.id
            
            logger.info("Model loaded with vLLM", model=config.id)
            
            return {
                "status": "loaded",
                "model": config.id,
                "runtime": "vllm",
                "tensor_parallel_size": self.tensor_parallel_size
            }
            
        except ImportError as e:
            logger.error("vLLM not available", error=str(e))
            raise RuntimeError("vLLM not installed. Install with: pip install vllm")
        except Exception as e:
            logger.error("Failed to load model with vLLM", error=str(e))
            raise
    
    async def unload_model(self, config: Any) -> None:
        """Unload the current model."""
        if self._engine:
            # vLLM doesn't have explicit unload, delete engine
            del self._engine
            self._engine = None
            self._loaded_model = None
            
            # Force garbage collection
            import gc
            gc.collect()
            
            try:
                import torch
                torch.cuda.empty_cache()
            except:
                pass
            
            logger.info("Model unloaded from vLLM")
    
    def _format_messages(self, messages: List[Dict[str, str]]) -> str:
        """Format messages into a prompt string."""
        # Simple chat format - can be customized per model
        prompt_parts = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                prompt_parts.append(f"System: {content}\n")
            elif role == "user":
                prompt_parts.append(f"User: {content}\n")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}\n")
        
        # Add assistant prefix for generation
        prompt_parts.append("Assistant: ")
        
        return "".join(prompt_parts)
    
    async def generate(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Generate completion (non-streaming).
        """
        if not self._engine:
            raise RuntimeError("No model loaded")
        
        try:
            from vllm import SamplingParams
            
            # Format prompt
            prompt = self._format_messages(messages)
            
            # Create sampling params
            sampling_params = SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop or []
            )
            
            # Generate
            import uuid
            request_id = str(uuid.uuid4())
            
            results = []
            async for output in self._engine.generate(prompt, sampling_params, request_id):
                results.append(output)
            
            # Get final output
            if results:
                final_output = results[-1]
                generated_text = final_output.outputs[0].text
                
                return {
                    "content": generated_text,
                    "finish_reason": "stop",
                    "usage": {
                        "prompt_tokens": len(prompt.split()),  # Approximate
                        "completion_tokens": len(generated_text.split()),
                        "total_tokens": len(prompt.split()) + len(generated_text.split())
                    }
                }
            else:
                return {"content": "", "finish_reason": "error"}
                
        except Exception as e:
            logger.error("vLLM generation failed", error=str(e))
            raise
    
    async def generate_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None
    ) -> AsyncGenerator[str, None]:
        """
        Generate completion (streaming).
        """
        if not self._engine:
            raise RuntimeError("No model loaded")
        
        try:
            from vllm import SamplingParams
            
            # Format prompt
            prompt = self._format_messages(messages)
            
            # Create sampling params
            sampling_params = SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop or []
            )
            
            # Generate with streaming
            import uuid
            request_id = str(uuid.uuid4())
            
            prev_text = ""
            async for output in self._engine.generate(prompt, sampling_params, request_id):
                current_text = output.outputs[0].text
                
                # Yield only new tokens
                if len(current_text) > len(prev_text):
                    new_text = current_text[len(prev_text):]
                    yield new_text
                    prev_text = current_text
                    
        except Exception as e:
            logger.error("vLLM stream failed", error=str(e))
            raise
    
    async def get_model_info(self) -> Optional[Dict[str, Any]]:
        """Get information about the loaded model."""
        if not self._engine:
            return None
        
        try:
            return {
                "model": self._loaded_model,
                "runtime": "vllm",
                "tensor_parallel_size": self.tensor_parallel_size,
                "gpu_memory_utilization": self.gpu_memory_utilization
            }
        except:
            return None
