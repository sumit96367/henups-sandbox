"""
==============================================================================
HENU LLM SANDBOX - Ollama Runtime
==============================================================================

Adapter for Ollama - Easy local models.
Ollama provides a simple way to run models like Llama, Mistral, etc.
"""

import os
import asyncio
from typing import Dict, List, Optional, Any, AsyncGenerator
import structlog
import httpx

logger = structlog.get_logger()


class OllamaRuntime:
    """
    Ollama runtime adapter.
    
    Ollama is the easiest way to run local LLMs.
    This adapter communicates with Ollama's HTTP API.
    """
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = 300.0
    ):
        """
        Initialize Ollama runtime.
        
        Args:
            base_url: Ollama API URL (default: http://localhost:11434)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url or os.getenv(
            "OLLAMA_URL", 
            "http://localhost:11434"
        )
        self.timeout = timeout
        
        # HTTP client
        self._client: Optional[httpx.AsyncClient] = None
        
        # Track loaded models
        self._loaded_models: Dict[str, bool] = {}
        
        logger.info("Ollama runtime initialized", url=self.base_url)
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout, connect=10.0)
            )
        return self._client
    
    async def is_available(self) -> bool:
        """Check if Ollama is available."""
        try:
            client = await self._get_client()
            response = await client.get("/api/tags")
            return response.status_code == 200
        except Exception as e:
            logger.warning("Ollama not available", error=str(e))
            return False
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """List available models in Ollama."""
        try:
            client = await self._get_client()
            response = await client.get("/api/tags")
            response.raise_for_status()
            
            data = response.json()
            return data.get("models", [])
            
        except Exception as e:
            logger.error("Failed to list Ollama models", error=str(e))
            return []
    
    async def pull_model(self, model_name: str) -> bool:
        """
        Pull a model from Ollama registry.
        
        Args:
            model_name: Name of model to pull (e.g., "llama3.2")
            
        Returns:
            True if pull was successful
        """
        logger.info("Pulling model from Ollama", model=model_name)
        
        try:
            client = await self._get_client()
            
            async with client.stream(
                "POST",
                "/api/pull",
                json={"name": model_name}
            ) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if line:
                        import json
                        data = json.loads(line)
                        status = data.get("status", "")
                        
                        if "pulling" in status:
                            logger.debug("Pull progress", 
                                       model=model_name,
                                       status=status)
                        elif "success" in status:
                            logger.info("Model pulled successfully", model=model_name)
                            return True
            
            return True
            
        except Exception as e:
            logger.error("Failed to pull model", model=model_name, error=str(e))
            return False
    
    async def load_model(self, config: Any) -> Dict[str, Any]:
        """
        Load a model into memory.
        
        For Ollama, this means ensuring the model is pulled
        and warming it up with a dummy request.
        """
        model_name = config.id
        
        # Check if model exists locally
        models = await self.list_models()
        model_exists = any(m.get("name", "").startswith(model_name) for m in models)
        
        if not model_exists:
            logger.info("Model not found locally, pulling...", model=model_name)
            success = await self.pull_model(model_name)
            if not success:
                raise RuntimeError(f"Failed to pull model: {model_name}")
        
        # Warm up the model
        logger.info("Warming up model", model=model_name)
        try:
            await self.generate(
                model=model_name,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=1
            )
        except Exception as e:
            logger.warning("Warmup request failed (may be normal)", error=str(e))
        
        self._loaded_models[model_name] = True
        
        return {
            "status": "loaded",
            "model": model_name,
            "runtime": "ollama"
        }
    
    async def unload_model(self, config: Any) -> None:
        """
        Unload a model from memory.
        
        Ollama doesn't have explicit unload, but we can track state.
        """
        model_name = config.id
        self._loaded_models.pop(model_name, None)
        logger.info("Model marked as unloaded", model=model_name)
    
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
        
        Args:
            model: Model name
            messages: Chat messages
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stop: Stop sequences
            
        Returns:
            Completion response
        """
        client = await self._get_client()
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        if stop:
            payload["options"]["stop"] = stop
        
        try:
            response = await client.post("/api/chat", json=payload)
            response.raise_for_status()
            
            data = response.json()
            
            return {
                "content": data.get("message", {}).get("content", ""),
                "finish_reason": "stop" if data.get("done") else "length",
                "usage": {
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "total_tokens": (
                        data.get("prompt_eval_count", 0) + 
                        data.get("eval_count", 0)
                    )
                }
            }
            
        except httpx.HTTPStatusError as e:
            logger.error("Ollama generation failed", 
                        status=e.response.status_code,
                        error=e.response.text)
            raise
        except Exception as e:
            logger.error("Ollama generation failed", error=str(e))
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
        
        Args:
            model: Model name
            messages: Chat messages
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stop: Stop sequences
            
        Yields:
            Content chunks
        """
        client = await self._get_client()
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        if stop:
            payload["options"]["stop"] = stop
        
        try:
            import json
            
            async with client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if line:
                        try:
                            data = json.loads(line)
                            content = data.get("message", {}).get("content", "")
                            if content:
                                yield content
                            
                            if data.get("done"):
                                break
                        except json.JSONDecodeError:
                            continue
                            
        except Exception as e:
            logger.error("Ollama stream failed", error=str(e))
            raise
    
    async def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get detailed model information."""
        try:
            client = await self._get_client()
            response = await client.post("/api/show", json={"name": model_name})
            
            if response.status_code == 200:
                return response.json()
            return None
            
        except Exception as e:
            logger.error("Failed to get model info", model=model_name, error=str(e))
            return None
    
    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
