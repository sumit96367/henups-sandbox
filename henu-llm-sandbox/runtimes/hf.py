"""
==============================================================================
HENU LLM SANDBOX - HuggingFace Transformers Runtime
==============================================================================

Adapter for HuggingFace Transformers - Custom LLM loading.
Provides direct access to HF models with full control.
"""

import os
import asyncio
from typing import Dict, List, Optional, Any, AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
import structlog

logger = structlog.get_logger()


class HuggingFaceRuntime:
    """
    HuggingFace Transformers runtime adapter.
    
    Direct access to HuggingFace models for:
    - Custom model loading
    - Full control over inference
    - Support for any transformers-compatible model
    """
    
    def __init__(
        self,
        device: str = "auto",
        dtype: str = "auto",
        max_workers: int = 2
    ):
        """
        Initialize HuggingFace runtime.
        
        Args:
            device: Device to use ("auto", "cuda", "cpu")
            dtype: Data type ("auto", "float16", "bfloat16", "float32")
            max_workers: Thread pool size for async execution
        """
        self.device = device
        self.dtype = dtype
        
        # Model and tokenizer
        self._model = None
        self._tokenizer = None
        self._loaded_model_id: Optional[str] = None
        
        # Thread pool for CPU-bound tokenization
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        
        # Generation config
        self._generation_config = None
        
        logger.info("HuggingFace runtime initialized",
                   device=device,
                   dtype=dtype)
    
    async def is_available(self) -> bool:
        """Check if transformers is available."""
        try:
            import transformers
            import torch
            return True
        except ImportError:
            logger.warning("transformers or torch not installed")
            return False
    
    def _get_torch_dtype(self):
        """Get PyTorch dtype from string."""
        import torch
        
        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map.get(self.dtype, "auto")
    
    async def load_model(self, config: Any) -> Dict[str, Any]:
        """
        Load a model from HuggingFace.
        
        Args:
            config: Model configuration
            
        Returns:
            Load status
        """
        model_path = config.path or config.id
        
        logger.info("Loading model with Transformers", model=model_path)
        
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig
            )
            
            # Determine device
            if self.device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.device
            
            # Load tokenizer
            logger.info("Loading tokenizer...")
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                use_fast=True
            )
            
            # Set pad token if not set
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            
            # Quantization config (if specified)
            quantization_config = None
            if config.quantization == "4bit":
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16
                )
            elif config.quantization == "8bit":
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True
                )
            
            # Load model
            logger.info("Loading model weights...")
            load_kwargs = {
                "pretrained_model_name_or_path": model_path,
                "trust_remote_code": True,
                "device_map": "auto" if device == "cuda" else None,
            }
            
            if quantization_config:
                load_kwargs["quantization_config"] = quantization_config
            elif self.dtype != "auto":
                load_kwargs["torch_dtype"] = self._get_torch_dtype()
            
            self._model = AutoModelForCausalLM.from_pretrained(**load_kwargs)
            
            # Move to device if not using device_map
            if device != "cuda" or "device_map" not in load_kwargs:
                self._model = self._model.to(device)
            
            # Set evaluation mode
            self._model.eval()
            
            self._loaded_model_id = config.id
            
            logger.info("Model loaded successfully",
                       model=config.id,
                       device=device,
                       dtype=str(self._model.dtype))
            
            return {
                "status": "loaded",
                "model": config.id,
                "runtime": "huggingface",
                "device": device,
                "dtype": str(self._model.dtype)
            }
            
        except ImportError as e:
            logger.error("Transformers not available", error=str(e))
            raise RuntimeError("transformers not installed. Install with: pip install transformers")
        except Exception as e:
            logger.error("Failed to load model", error=str(e))
            raise
    
    async def unload_model(self, config: Any) -> None:
        """Unload the current model."""
        if self._model:
            del self._model
            self._model = None
        
        if self._tokenizer:
            del self._tokenizer
            self._tokenizer = None
        
        self._loaded_model_id = None
        
        # Force garbage collection
        import gc
        gc.collect()
        
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass
        
        logger.info("Model unloaded from HuggingFace runtime")
    
    def _format_chat(self, messages: List[Dict[str, str]]) -> str:
        """Format messages using the tokenizer's chat template."""
        if hasattr(self._tokenizer, 'apply_chat_template'):
            try:
                return self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except:
                pass
        
        # Fallback: Simple format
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
        if not self._model or not self._tokenizer:
            raise RuntimeError("No model loaded")
        
        try:
            import torch
            
            # Format prompt
            prompt = self._format_chat(messages)
            
            # Tokenize
            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self._model.device)
            
            prompt_length = inputs.input_ids.shape[1]
            
            # Generate
            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature if temperature > 0 else None,
                    do_sample=temperature > 0,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                )
            
            # Decode
            generated_tokens = outputs[0][prompt_length:]
            generated_text = self._tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True
            )
            
            # Handle stop sequences
            if stop:
                for stop_seq in stop:
                    if stop_seq in generated_text:
                        generated_text = generated_text.split(stop_seq)[0]
            
            return {
                "content": generated_text.strip(),
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": prompt_length,
                    "completion_tokens": len(generated_tokens),
                    "total_tokens": prompt_length + len(generated_tokens)
                }
            }
            
        except Exception as e:
            logger.error("HuggingFace generation failed", error=str(e))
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
        Generate completion (streaming) using TextIteratorStreamer.
        """
        if not self._model or not self._tokenizer:
            raise RuntimeError("No model loaded")
        
        try:
            import torch
            from transformers import TextIteratorStreamer
            import threading
            
            # Format prompt
            prompt = self._format_chat(messages)
            
            # Tokenize
            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self._model.device)
            
            # Create streamer
            streamer = TextIteratorStreamer(
                self._tokenizer,
                skip_prompt=True,
                skip_special_tokens=True
            )
            
            # Generation kwargs
            generation_kwargs = dict(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
                streamer=streamer
            )
            
            # Start generation in background thread
            thread = threading.Thread(
                target=self._model.generate,
                kwargs=generation_kwargs
            )
            thread.start()
            
            # Stream tokens
            accumulated = ""
            for text in streamer:
                accumulated += text
                
                # Check stop sequences
                should_stop = False
                if stop:
                    for stop_seq in stop:
                        if stop_seq in accumulated:
                            # Yield up to stop sequence
                            text = accumulated.split(stop_seq)[0]
                            if text and not text == accumulated.split(stop_seq)[0]:
                                yield text.replace(accumulated.replace(text + stop_seq, ""), "")
                            should_stop = True
                            break
                
                if should_stop:
                    break
                
                yield text
            
            thread.join()
            
        except ImportError:
            # Fallback to non-streaming
            result = await self.generate(model, messages, temperature, max_tokens, stop)
            yield result["content"]
        except Exception as e:
            logger.error("HuggingFace stream failed", error=str(e))
            raise
    
    async def get_model_info(self) -> Optional[Dict[str, Any]]:
        """Get information about the loaded model."""
        if not self._model:
            return None
        
        try:
            import torch
            
            # Calculate model size
            param_count = sum(p.numel() for p in self._model.parameters())
            
            return {
                "model": self._loaded_model_id,
                "runtime": "huggingface",
                "device": str(self._model.device),
                "dtype": str(self._model.dtype),
                "parameters": param_count,
                "parameters_billions": param_count / 1e9
            }
        except:
            return None
