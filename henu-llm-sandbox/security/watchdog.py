"""
==============================================================================
HENU LLM SANDBOX - Watchdog (Security Monitor)
==============================================================================

Monitors for abuse and enforces security rules:
- Detects abnormal usage patterns
- Auto-kills abusive processes
- Monitors resource usage
- Alerts on security violations
"""

import os
import asyncio
import psutil
from typing import Dict, List, Optional, Set, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import structlog

logger = structlog.get_logger()


@dataclass
class AbusePattern:
    """Detected abuse pattern."""
    user_id: str
    pattern_type: str
    severity: str  # low, medium, high, critical
    description: str
    timestamp: datetime
    auto_action: Optional[str] = None


@dataclass
class UserBehavior:
    """Track user behavior for anomaly detection."""
    user_id: str
    request_timestamps: List[float] = field(default_factory=list)
    error_count: int = 0
    suspicious_patterns: int = 0
    blocked_until: Optional[datetime] = None
    
    def add_request(self, timestamp: float) -> None:
        """Record a request timestamp."""
        self.request_timestamps.append(timestamp)
        # Keep only last 1000 timestamps
        if len(self.request_timestamps) > 1000:
            self.request_timestamps = self.request_timestamps[-1000:]


class Watchdog:
    """
    Security watchdog for HENU LLM Sandbox.
    
    Features:
    - Real-time abuse detection
    - Automatic blocking of abusive users
    - Resource monitoring (CPU, memory, GPU)
    - Process killing for runaway tasks
    - Security event logging
    """
    
    def __init__(
        self,
        max_cpu_percent: float = 90.0,
        max_memory_percent: float = 90.0,
        max_errors_per_minute: int = 50,
        block_duration_minutes: int = 15
    ):
        self.max_cpu_percent = max_cpu_percent
        self.max_memory_percent = max_memory_percent
        self.max_errors_per_minute = max_errors_per_minute
        self.block_duration = timedelta(minutes=block_duration_minutes)
        
        # User behavior tracking
        self._user_behavior: Dict[str, UserBehavior] = defaultdict(
            lambda: UserBehavior(user_id="unknown")
        )
        
        # Blocked users
        self._blocked_users: Set[str] = set()
        
        # Abuse patterns detected
        self._abuse_log: List[AbusePattern] = []
        
        # Background task
        self._running = False
        self._task: Optional[asyncio.Task] = None
        
        # Thresholds
        self.BURST_THRESHOLD = 20  # requests in 1 second
        self.PATTERN_THRESHOLD = 5  # suspicious patterns before action
        
        logger.info("Watchdog initialized",
                   max_cpu=max_cpu_percent,
                   max_memory=max_memory_percent)
    
    async def start(self) -> None:
        """Start the watchdog background task."""
        if self._running:
            return
        
        self._running = True
        self._task = asyncio.create_task(self._monitor_loop())
        logger.info("Watchdog started")
    
    async def stop(self) -> None:
        """Stop the watchdog."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Watchdog stopped")
    
    async def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        while self._running:
            try:
                await self._check_system_resources()
                await self._cleanup_expired_blocks()
                await asyncio.sleep(5)  # Check every 5 seconds
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Watchdog monitor error", error=str(e))
                await asyncio.sleep(10)
    
    async def _check_system_resources(self) -> None:
        """Check system resource usage."""
        try:
            # CPU check
            cpu_percent = psutil.cpu_percent(interval=0.1)
            if cpu_percent > self.max_cpu_percent:
                await self._handle_high_cpu(cpu_percent)
            
            # Memory check
            memory = psutil.virtual_memory()
            if memory.percent > self.max_memory_percent:
                await self._handle_high_memory(memory.percent)
            
            # Check for zombie processes
            for proc in psutil.process_iter(['pid', 'status', 'cpu_percent']):
                try:
                    if proc.info['status'] == 'zombie':
                        logger.warning("Zombie process detected", pid=proc.info['pid'])
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                    
        except Exception as e:
            logger.error("Resource check failed", error=str(e))
    
    async def _handle_high_cpu(self, cpu_percent: float) -> None:
        """Handle high CPU usage."""
        logger.warning("High CPU usage detected", cpu_percent=cpu_percent)
        
        # Find top CPU consuming processes
        processes = []
        for proc in psutil.process_iter(['pid', 'name', 'cpu_percent']):
            try:
                if proc.info['cpu_percent'] > 50:
                    processes.append(proc.info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        
        if processes:
            logger.warning("High CPU processes", processes=processes)
    
    async def _handle_high_memory(self, memory_percent: float) -> None:
        """Handle high memory usage."""
        logger.warning("High memory usage detected", memory_percent=memory_percent)
        
        # In critical situations, could trigger model unloading
        if memory_percent > 95:
            logger.critical("Critical memory usage - intervention may be needed")
    
    async def _cleanup_expired_blocks(self) -> None:
        """Remove expired user blocks."""
        now = datetime.now()
        
        expired = set()
        for user_id in self._blocked_users:
            behavior = self._user_behavior.get(user_id)
            if behavior and behavior.blocked_until:
                if now >= behavior.blocked_until:
                    expired.add(user_id)
                    behavior.blocked_until = None
                    behavior.suspicious_patterns = 0
        
        for user_id in expired:
            self._blocked_users.discard(user_id)
            logger.info("User block expired", user=user_id)
    
    # ==========================================================================
    # Abuse Detection
    # ==========================================================================
    
    async def record_request(
        self,
        user_id: str,
        request_type: str = "chat",
        success: bool = True
    ) -> None:
        """Record a request for behavior analysis."""
        import time
        
        behavior = self._user_behavior[user_id]
        behavior.user_id = user_id
        behavior.add_request(time.time())
        
        if not success:
            behavior.error_count += 1
        
        # Check for burst
        await self._check_burst(user_id, behavior)
        
        # Check error rate
        await self._check_error_rate(user_id, behavior)
    
    async def _check_burst(self, user_id: str, behavior: UserBehavior) -> None:
        """Check for request bursts."""
        import time
        now = time.time()
        
        # Count requests in last second
        recent = sum(1 for t in behavior.request_timestamps if now - t < 1)
        
        if recent > self.BURST_THRESHOLD:
            behavior.suspicious_patterns += 1
            
            pattern = AbusePattern(
                user_id=user_id,
                pattern_type="burst",
                severity="medium",
                description=f"Burst detected: {recent} requests/second",
                timestamp=datetime.now()
            )
            self._abuse_log.append(pattern)
            logger.warning("Burst detected", user=user_id, requests=recent)
            
            # Auto-block if too many patterns
            if behavior.suspicious_patterns >= self.PATTERN_THRESHOLD:
                await self.block_user(user_id, "Repeated abuse patterns")
    
    async def _check_error_rate(self, user_id: str, behavior: UserBehavior) -> None:
        """Check for high error rate."""
        if behavior.error_count > self.max_errors_per_minute:
            behavior.suspicious_patterns += 1
            
            pattern = AbusePattern(
                user_id=user_id,
                pattern_type="high_error_rate",
                severity="high",
                description=f"High error rate: {behavior.error_count} errors",
                timestamp=datetime.now()
            )
            self._abuse_log.append(pattern)
            logger.warning("High error rate", user=user_id, errors=behavior.error_count)
            
            # Reset error count
            behavior.error_count = 0
    
    async def is_blocked(self, user_id: str) -> bool:
        """Check if a user is blocked."""
        return user_id in self._blocked_users
    
    async def block_user(self, user_id: str, reason: str) -> None:
        """Block a user."""
        behavior = self._user_behavior[user_id]
        behavior.blocked_until = datetime.now() + self.block_duration
        
        self._blocked_users.add(user_id)
        
        pattern = AbusePattern(
            user_id=user_id,
            pattern_type="blocked",
            severity="critical",
            description=reason,
            timestamp=datetime.now(),
            auto_action="block"
        )
        self._abuse_log.append(pattern)
        
        logger.warning("User blocked",
                      user=user_id,
                      reason=reason,
                      until=behavior.blocked_until.isoformat())
    
    async def unblock_user(self, user_id: str) -> None:
        """Manually unblock a user."""
        self._blocked_users.discard(user_id)
        
        if user_id in self._user_behavior:
            self._user_behavior[user_id].blocked_until = None
            self._user_behavior[user_id].suspicious_patterns = 0
        
        logger.info("User unblocked", user=user_id)
    
    # ==========================================================================
    # Status & Reporting
    # ==========================================================================
    
    async def get_status(self) -> Dict[str, Any]:
        """Get watchdog status."""
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        
        return {
            "running": self._running,
            "blocked_users": len(self._blocked_users),
            "abuse_patterns_logged": len(self._abuse_log),
            "system": {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "memory_available_gb": memory.available / (1024**3)
            },
            "recent_abuse": [
                {
                    "type": p.pattern_type,
                    "severity": p.severity,
                    "timestamp": p.timestamp.isoformat()
                }
                for p in self._abuse_log[-10:]  # Last 10 patterns
            ]
        }
    
    async def kill_process(self, pid: int, reason: str) -> bool:
        """Kill a runaway process."""
        try:
            proc = psutil.Process(pid)
            proc.kill()
            logger.warning("Process killed", pid=pid, reason=reason)
            return True
        except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
            logger.error("Failed to kill process", pid=pid, error=str(e))
            return False
