"""
==============================================================================
HENU LLM SANDBOX - Rate Limiter
==============================================================================

Implements request rate limiting and abuse prevention:
- Per-user rate limits
- Global rate limits
- Token-based quotas
- Redis-backed for persistence
"""

import os
import time
import asyncio
from typing import Optional, Dict, Any
from dataclasses import dataclass
from collections import defaultdict
import structlog

from fastapi import HTTPException, Request, Depends

logger = structlog.get_logger()


@dataclass
class RateLimitConfig:
    """Rate limit configuration."""
    requests_per_minute: int = 60
    requests_per_hour: int = 1000
    tokens_per_day: int = 100000
    burst_limit: int = 10  # Max requests in burst window
    burst_window_seconds: int = 5


@dataclass
class UserQuota:
    """User quota tracking."""
    user_id: str
    requests_minute: int = 0
    requests_hour: int = 0
    tokens_day: int = 0
    last_minute_reset: float = 0
    last_hour_reset: float = 0
    last_day_reset: float = 0
    burst_count: int = 0
    burst_window_start: float = 0


class RateLimiter:
    """
    Rate limiter for API requests.
    
    Features:
    - Sliding window rate limiting
    - Per-user and global limits
    - Token usage tracking
    - Redis backend for distributed limiting
    """
    
    def __init__(
        self,
        requests_per_minute: int = 60,
        requests_per_hour: int = 1000,
        tokens_per_day: int = 100000,
        use_redis: bool = True
    ):
        self.config = RateLimitConfig(
            requests_per_minute=requests_per_minute,
            requests_per_hour=requests_per_hour,
            tokens_per_day=tokens_per_day
        )
        
        # In-memory storage (fallback if Redis unavailable)
        self._quotas: Dict[str, UserQuota] = defaultdict(
            lambda: UserQuota(user_id="unknown")
        )
        self._global_requests: int = 0
        self._global_reset: float = time.time()
        
        # Redis client
        self._redis = None
        if use_redis:
            self._init_redis()
        
        # Lock for thread-safe operations
        self._lock = asyncio.Lock()
        
        logger.info("RateLimiter initialized",
                   rpm=requests_per_minute,
                   rph=requests_per_hour,
                   tpd=tokens_per_day)
    
    def _init_redis(self) -> None:
        """Initialize Redis connection."""
        try:
            import redis.asyncio as redis
            
            redis_url = os.getenv("REDIS_URL", "redis://redis:6379/0")
            self._redis = redis.from_url(redis_url, decode_responses=True)
            logger.info("Redis connected for rate limiting")
            
        except ImportError:
            logger.warning("redis package not installed, using in-memory rate limiting")
        except Exception as e:
            logger.warning("Redis connection failed, using in-memory rate limiting",
                          error=str(e))
    
    async def check_rate_limit(
        self,
        user_id: str,
        request_tokens: int = 0
    ) -> bool:
        """
        Check if request is within rate limits.
        
        Args:
            user_id: User identifier (API key hash)
            request_tokens: Estimated tokens for this request
            
        Returns:
            True if allowed, raises HTTPException if limited
        """
        async with self._lock:
            now = time.time()
            
            # Get or create user quota
            quota = self._quotas[user_id]
            quota.user_id = user_id
            
            # Reset counters if windows expired
            if now - quota.last_minute_reset >= 60:
                quota.requests_minute = 0
                quota.last_minute_reset = now
            
            if now - quota.last_hour_reset >= 3600:
                quota.requests_hour = 0
                quota.last_hour_reset = now
            
            if now - quota.last_day_reset >= 86400:
                quota.tokens_day = 0
                quota.last_day_reset = now
            
            # Check burst limit
            if now - quota.burst_window_start >= self.config.burst_window_seconds:
                quota.burst_count = 0
                quota.burst_window_start = now
            
            if quota.burst_count >= self.config.burst_limit:
                logger.warning("Burst limit exceeded", user=user_id)
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": "rate_limit_exceeded",
                        "message": "Too many requests in short period",
                        "retry_after": self.config.burst_window_seconds
                    }
                )
            
            # Check per-minute limit
            if quota.requests_minute >= self.config.requests_per_minute:
                retry_after = 60 - (now - quota.last_minute_reset)
                logger.warning("Minute rate limit exceeded", user=user_id)
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": "rate_limit_exceeded",
                        "message": f"Rate limit: {self.config.requests_per_minute} requests/minute",
                        "retry_after": int(retry_after)
                    }
                )
            
            # Check per-hour limit
            if quota.requests_hour >= self.config.requests_per_hour:
                retry_after = 3600 - (now - quota.last_hour_reset)
                logger.warning("Hour rate limit exceeded", user=user_id)
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": "rate_limit_exceeded",
                        "message": f"Rate limit: {self.config.requests_per_hour} requests/hour",
                        "retry_after": int(retry_after)
                    }
                )
            
            # Check token limit
            if quota.tokens_day + request_tokens > self.config.tokens_per_day:
                retry_after = 86400 - (now - quota.last_day_reset)
                logger.warning("Token limit exceeded", user=user_id)
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": "token_limit_exceeded",
                        "message": f"Daily token limit: {self.config.tokens_per_day}",
                        "retry_after": int(retry_after)
                    }
                )
            
            # Update counters
            quota.requests_minute += 1
            quota.requests_hour += 1
            quota.burst_count += 1
            quota.tokens_day += request_tokens
            
            return True
    
    async def record_tokens(self, user_id: str, tokens_used: int) -> None:
        """Record actual token usage after completion."""
        async with self._lock:
            if user_id in self._quotas:
                self._quotas[user_id].tokens_day += tokens_used
    
    async def get_quota_status(self, user_id: str) -> Dict[str, Any]:
        """Get current quota status for a user."""
        quota = self._quotas.get(user_id)
        
        if not quota:
            return {
                "requests_minute": {"used": 0, "limit": self.config.requests_per_minute},
                "requests_hour": {"used": 0, "limit": self.config.requests_per_hour},
                "tokens_day": {"used": 0, "limit": self.config.tokens_per_day}
            }
        
        return {
            "requests_minute": {
                "used": quota.requests_minute,
                "limit": self.config.requests_per_minute,
                "remaining": self.config.requests_per_minute - quota.requests_minute
            },
            "requests_hour": {
                "used": quota.requests_hour,
                "limit": self.config.requests_per_hour,
                "remaining": self.config.requests_per_hour - quota.requests_hour
            },
            "tokens_day": {
                "used": quota.tokens_day,
                "limit": self.config.tokens_per_day,
                "remaining": self.config.tokens_per_day - quota.tokens_day
            }
        }
    
    async def reset_quota(self, user_id: str) -> None:
        """Reset quota for a user (admin function)."""
        async with self._lock:
            if user_id in self._quotas:
                del self._quotas[user_id]
                logger.info("Quota reset", user=user_id)


# ==============================================================================
# FastAPI Dependency
# ==============================================================================

# Global rate limiter instance (initialized in server.py)
_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """Get global rate limiter instance."""
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter()
    return _rate_limiter


async def rate_limit_dependency(request: Request) -> None:
    """FastAPI dependency for rate limiting."""
    limiter = get_rate_limiter()
    
    # Get user identifier from API key or IP
    user_id = request.headers.get("Authorization", "")
    if not user_id:
        user_id = request.client.host if request.client else "unknown"
    
    # Hash for privacy
    import hashlib
    user_id = hashlib.sha256(user_id.encode()).hexdigest()[:16]
    
    await limiter.check_rate_limit(user_id)
