"""
==============================================================================
HENU LLM SANDBOX - GPU Controller
==============================================================================

Simple but powerful GPU resource management:
- Monitor GPU memory usage
- Allocate/free GPU memory for models
- Enforce GPU quotas
- Multi-GPU support
"""

import os
import asyncio
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import structlog

logger = structlog.get_logger()


@dataclass
class GPUInfo:
    """GPU device information."""
    index: int
    name: str
    total_memory_gb: float
    used_memory_gb: float
    free_memory_gb: float
    temperature: int
    utilization: int
    
    @property
    def available_memory_gb(self) -> float:
        """Memory available for new allocations (with safety margin)."""
        safety_margin = 0.5  # Keep 500MB free
        return max(0, self.free_memory_gb - safety_margin)


class GPUController:
    """
    GPU Resource Controller for HENU LLM Sandbox.
    
    Features:
    - Real-time GPU monitoring via NVML
    - Memory quota enforcement
    - Multi-GPU load balancing
    - Graceful fallback when no GPU available
    """
    
    def __init__(
        self,
        max_memory_gb: Optional[float] = None,
        gpu_indices: Optional[List[int]] = None
    ):
        """
        Initialize GPU Controller.
        
        Args:
            max_memory_gb: Maximum GPU memory to use (quota)
            gpu_indices: Specific GPU indices to use (None = all)
        """
        self.max_memory_gb = max_memory_gb or float(
            os.getenv("MAX_GPU_MEMORY_GB", "8")
        )
        self.gpu_indices = gpu_indices
        
        # Track allocations
        self._allocated_memory_gb: float = 0.0
        self._allocations: Dict[str, float] = {}
        
        # NVML handle
        self._nvml_initialized = False
        self._gpus: List[GPUInfo] = []
        
        # Lock for thread-safe operations
        self._lock = asyncio.Lock()
        
        # Initialize GPU monitoring
        self._init_nvml()
    
    def _init_nvml(self) -> None:
        """Initialize NVIDIA Management Library."""
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml_initialized = True
            
            # Get GPU count
            device_count = pynvml.nvmlDeviceGetCount()
            logger.info("NVML initialized", gpu_count=device_count)
            
            # Get GPU info
            for i in range(device_count):
                if self.gpu_indices and i not in self.gpu_indices:
                    continue
                    
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode('utf-8')
                    
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                
                gpu_info = GPUInfo(
                    index=i,
                    name=name,
                    total_memory_gb=memory.total / (1024**3),
                    used_memory_gb=memory.used / (1024**3),
                    free_memory_gb=memory.free / (1024**3),
                    temperature=0,
                    utilization=0
                )
                self._gpus.append(gpu_info)
                
                logger.info("GPU detected",
                           index=i,
                           name=name,
                           total_gb=f"{gpu_info.total_memory_gb:.1f}",
                           free_gb=f"{gpu_info.free_memory_gb:.1f}")
                
        except ImportError:
            logger.warning("pynvml not installed, running in CPU mode")
            self._nvml_initialized = False
        except Exception as e:
            logger.warning("NVML initialization failed, running in CPU mode", error=str(e))
            self._nvml_initialized = False
    
    async def refresh_gpu_info(self) -> None:
        """Refresh GPU information from NVML."""
        if not self._nvml_initialized:
            return
            
        try:
            import pynvml
            
            for gpu in self._gpus:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu.index)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                
                gpu.used_memory_gb = memory.used / (1024**3)
                gpu.free_memory_gb = memory.free / (1024**3)
                
                try:
                    gpu.temperature = pynvml.nvmlDeviceGetTemperature(
                        handle, pynvml.NVML_TEMPERATURE_GPU
                    )
                    utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    gpu.utilization = utilization.gpu
                except:
                    pass
                    
        except Exception as e:
            logger.error("Failed to refresh GPU info", error=str(e))
    
    async def get_status(self) -> Dict[str, Any]:
        """Get GPU status."""
        await self.refresh_gpu_info()
        
        if not self._gpus:
            return {
                "available": False,
                "mode": "cpu",
                "message": "No GPU available, running in CPU mode"
            }
        
        return {
            "available": True,
            "mode": "gpu",
            "gpus": [
                {
                    "index": gpu.index,
                    "name": gpu.name,
                    "total_memory_gb": round(gpu.total_memory_gb, 2),
                    "used_memory_gb": round(gpu.used_memory_gb, 2),
                    "free_memory_gb": round(gpu.free_memory_gb, 2),
                    "temperature_c": gpu.temperature,
                    "utilization_percent": gpu.utilization
                }
                for gpu in self._gpus
            ],
            "quota": {
                "max_memory_gb": self.max_memory_gb,
                "allocated_memory_gb": round(self._allocated_memory_gb, 2),
                "remaining_quota_gb": round(self.max_memory_gb - self._allocated_memory_gb, 2)
            },
            "allocations": dict(self._allocations)
        }
    
    async def get_available_memory(self) -> float:
        """Get available GPU memory (considering quota)."""
        await self.refresh_gpu_info()
        
        # Quota-based available memory
        quota_available = self.max_memory_gb - self._allocated_memory_gb
        
        if not self._gpus:
            # CPU mode - use quota as limit
            return quota_available
        
        # Actual GPU memory available (sum of all GPUs)
        gpu_available = sum(gpu.available_memory_gb for gpu in self._gpus)
        
        # Return minimum of quota and actual
        return min(quota_available, gpu_available)
    
    async def can_run_inference(self) -> bool:
        """Check if we can run inference (have resources)."""
        available = await self.get_available_memory()
        
        # Need at least 0.5GB for inference overhead
        min_memory_needed = 0.5
        
        return available >= min_memory_needed
    
    async def allocate_memory(
        self,
        size_gb: float,
        allocation_id: Optional[str] = None
    ) -> bool:
        """
        Allocate GPU memory for a model.
        
        Args:
            size_gb: Memory to allocate in GB
            allocation_id: Optional ID to track this allocation
            
        Returns:
            True if allocation successful
        """
        async with self._lock:
            available = await self.get_available_memory()
            
            if size_gb > available:
                logger.warning("Allocation failed - insufficient memory",
                              requested=size_gb,
                              available=available)
                return False
            
            self._allocated_memory_gb += size_gb
            
            if allocation_id:
                self._allocations[allocation_id] = size_gb
            
            logger.info("Memory allocated",
                       size_gb=size_gb,
                       allocation_id=allocation_id,
                       total_allocated=self._allocated_memory_gb)
            
            return True
    
    async def free_memory(
        self,
        size_gb: Optional[float] = None,
        allocation_id: Optional[str] = None
    ) -> None:
        """
        Free allocated GPU memory.
        
        Args:
            size_gb: Memory to free (or None if using allocation_id)
            allocation_id: ID of allocation to free
        """
        async with self._lock:
            if allocation_id and allocation_id in self._allocations:
                size_gb = self._allocations.pop(allocation_id)
            
            if size_gb:
                self._allocated_memory_gb = max(0, self._allocated_memory_gb - size_gb)
                
                logger.info("Memory freed",
                           size_gb=size_gb,
                           allocation_id=allocation_id,
                           total_allocated=self._allocated_memory_gb)
    
    async def get_best_gpu(self) -> Optional[int]:
        """Get GPU index with most available memory."""
        await self.refresh_gpu_info()
        
        if not self._gpus:
            return None
        
        # Find GPU with most free memory
        best_gpu = max(self._gpus, key=lambda g: g.available_memory_gb)
        return best_gpu.index
    
    def is_gpu_available(self) -> bool:
        """Check if GPU is available."""
        return self._nvml_initialized and len(self._gpus) > 0
    
    async def wait_for_memory(
        self,
        size_gb: float,
        timeout_seconds: int = 60
    ) -> bool:
        """
        Wait for sufficient GPU memory to become available.
        
        Args:
            size_gb: Required memory in GB
            timeout_seconds: Maximum time to wait
            
        Returns:
            True if memory became available
        """
        start_time = asyncio.get_event_loop().time()
        
        while True:
            available = await self.get_available_memory()
            if available >= size_gb:
                return True
            
            elapsed = asyncio.get_event_loop().time() - start_time
            if elapsed >= timeout_seconds:
                return False
            
            # Wait and retry
            await asyncio.sleep(1)
    
    def cleanup(self) -> None:
        """Cleanup NVML resources."""
        if self._nvml_initialized:
            try:
                import pynvml
                pynvml.nvmlShutdown()
                logger.info("NVML shutdown complete")
            except:
                pass
