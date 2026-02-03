"""
==============================================================================
HENU LLM SANDBOX - Supervisor
==============================================================================

Main entry point that manages all services:
- Starts FastAPI server
- Manages Ollama process
- Handles graceful shutdown
- Monitors health of all components
"""

import os
import sys
import signal
import asyncio
import subprocess
from typing import Optional
import structlog

# Setup logging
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


class Supervisor:
    """
    HENU LLM Sandbox Supervisor.
    
    Manages the lifecycle of all sandbox components:
    - FastAPI server (main API)
    - Ollama service (if running locally)
    - Health monitoring
    - Graceful shutdown
    """
    
    def __init__(self):
        self.running = False
        self.api_process: Optional[asyncio.subprocess.Process] = None
        self.ollama_process: Optional[subprocess.Popen] = None
        
        # Configuration
        self.api_host = os.getenv("API_HOST", "0.0.0.0")
        self.api_port = int(os.getenv("API_PORT", "8000"))
        self.start_ollama = os.getenv("START_OLLAMA", "true").lower() == "true"
        
        logger.info("Supervisor initialized",
                   api_host=self.api_host,
                   api_port=self.api_port,
                   start_ollama=self.start_ollama)
    
    async def start(self) -> None:
        """Start all services."""
        self.running = True
        
        logger.info("=" * 60)
        logger.info("HENU LLM SANDBOX - Starting")
        logger.info("=" * 60)
        
        # Setup signal handlers (Unix only, skip on Windows)
        try:
            loop = asyncio.get_event_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, lambda: asyncio.create_task(self.shutdown()))
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass
        
        try:
            # Start Ollama (if configured)
            if self.start_ollama:
                await self._start_ollama()
            
            # Start FastAPI server
            await self._start_api()
            
            logger.info("All services started successfully")
            
            # Keep running and monitor health
            while self.running:
                await self._health_check()
                await asyncio.sleep(30)
                
        except Exception as e:
            logger.error("Supervisor error", error=str(e))
            await self.shutdown()
    
    async def _start_ollama(self) -> None:
        """Start Ollama service."""
        logger.info("Starting Ollama service...")
        
        try:
            # Check if Ollama is already running
            import httpx
            async with httpx.AsyncClient() as client:
                try:
                    response = await client.get("http://localhost:11434/api/tags", timeout=2.0)
                    if response.status_code == 200:
                        logger.info("Ollama already running")
                        return
                except:
                    pass
            
            # Start Ollama
            self.ollama_process = subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True
            )
            
            # Wait for Ollama to be ready
            for i in range(30):  # Wait up to 30 seconds
                await asyncio.sleep(1)
                try:
                    async with httpx.AsyncClient() as client:
                        response = await client.get("http://localhost:11434/api/tags", timeout=2.0)
                        if response.status_code == 200:
                            logger.info("Ollama started successfully")
                            return
                except:
                    pass
            
            logger.warning("Ollama startup timeout - may still be loading")
            
        except FileNotFoundError:
            logger.warning("Ollama not installed - skipping")
        except Exception as e:
            logger.error("Failed to start Ollama", error=str(e))
    
    async def _start_api(self) -> None:
        """Start FastAPI server."""
        logger.info("Starting API server...",
                   host=self.api_host,
                   port=self.api_port)
        
        import uvicorn
        
        # Configure uvicorn
        config = uvicorn.Config(
            "api.server:app",
            host=self.api_host,
            port=self.api_port,
            log_level="info",
            workers=1,  # Single worker for GPU sharing
            reload=False
        )
        
        server = uvicorn.Server(config)
        
        # Run server in background
        asyncio.create_task(server.serve())
        
        # Wait for server to be ready
        await asyncio.sleep(2)
        logger.info("API server started")
    
    async def _health_check(self) -> None:
        """Perform health checks on all services."""
        try:
            import httpx
            
            # Check API health
            async with httpx.AsyncClient() as client:
                try:
                    response = await client.get(
                        f"http://localhost:{self.api_port}/health",
                        timeout=5.0
                    )
                    if response.status_code != 200:
                        logger.warning("API health check failed",
                                      status=response.status_code)
                except Exception as e:
                    logger.warning("API health check error", error=str(e))
            
            # Check Ollama health (if started)
            if self.start_ollama:
                async with httpx.AsyncClient() as ollama_client:
                    try:
                        response = await ollama_client.get(
                            "http://localhost:11434/api/tags",
                            timeout=5.0
                        )
                        if response.status_code != 200:
                            logger.warning("Ollama health check failed")
                    except Exception as e:
                        logger.warning("Ollama health check error", error=str(e))
                    
        except Exception as e:
            logger.error("Health check error", error=str(e))
    
    async def shutdown(self) -> None:
        """Graceful shutdown of all services."""
        if not self.running:
            return
        
        self.running = False
        logger.info("Shutting down services...")
        
        # Stop Ollama
        if self.ollama_process:
            logger.info("Stopping Ollama...")
            try:
                self.ollama_process.terminate()
                # Use run_in_executor to avoid blocking
                loop = asyncio.get_event_loop()
                await asyncio.wait_for(
                    loop.run_in_executor(None, self.ollama_process.wait),
                    timeout=10
                )
            except asyncio.TimeoutError:
                self.ollama_process.kill()
            except Exception:
                self.ollama_process.kill()
        
        logger.info("=" * 60)
        logger.info("HENU LLM SANDBOX - Stopped")
        logger.info("=" * 60)


async def main():
    """Main entry point."""
    supervisor = Supervisor()
    await supervisor.start()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error("Fatal error", error=str(e))
        sys.exit(1)
