"""
WebSocket Streaming for LFM3-1.7B inference servers.

Provides:
  * WebSocket endpoint for streaming chat completions
  * Token-by-token streaming with low latency
  * Connection management with heartbeats
  * Integration with the main inference server

Usage:
    from lfm3_npu.streaming import WebSocketStreamingManager

    manager = WebSocketStreamingManager()
    await manager.handle_websocket(websocket, request)
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import anyio

logger = logging.getLogger(__name__)


@dataclass
class StreamSession:
    """Represents a streaming WebSocket session."""

    session_id: str
    websocket: Any
    model: str = "lfm3-1.7b"
    max_tokens: int = 50
    temperature: float = 0.7
    top_p: float = 0.9
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    tokens_sent: int = 0
    total_tokens: int = 0
    completed: bool = False
    cancelled: bool = False


class WebSocketStreamingManager:
    """Manages WebSocket streaming connections for LFM3 inference."""

    def __init__(
        self,
        inference_callback=None,
        max_sessions: int = 100,
        heartbeat_interval: float = 30.0,
        session_timeout: float = 300.0,
    ):
        """
        Initialize the WebSocket streaming manager.

        Args:
            inference_callback: Callback function for inference.
            max_sessions: Maximum concurrent streaming sessions.
            heartbeat_interval: Heartbeat interval in seconds.
            session_timeout: Session timeout in seconds.
        """
        self.inference_callback = inference_callback
        self.max_sessions = max_sessions
        self.heartbeat_interval = heartbeat_interval
        self.session_timeout = session_timeout

        self._sessions: Dict[str, StreamSession] = {}
        self._lock = asyncio.Lock()
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._running = False

    async def start(self) -> None:
        """Start the streaming manager."""
        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info("WebSocket streaming manager started")

    async def stop(self) -> None:
        """Stop the streaming manager."""
        self._running = False
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass

        # Close all active sessions
        async with self._lock:
            for session in self._sessions.values():
                try:
                    await session.websocket.close()
                except Exception:
                    pass
            self._sessions.clear()

    async def handle_connection(
        self,
        websocket: Any,
        request_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        """Handle a WebSocket connection for streaming inference.

        Args:
            websocket: WebSocket connection.
            request_headers: HTTP request headers.
        """
        session_id = str(uuid.uuid4())
        session = StreamSession(
            session_id=session_id,
            websocket=websocket,
        )

        async with self._lock:
            if len(self._sessions) >= self.max_sessions:
                await websocket.close(code=1013, reason="Server at capacity")
                return
            self._sessions[session_id] = session

        logger.info(f"WebSocket session {session_id} connected")

        try:
            await self._handle_session(session)
        except Exception as e:
            logger.error(f"Error handling WebSocket session {session_id}: {e}")
        finally:
            await self._cleanup_session(session_id)

    async def _handle_session(self, session: StreamSession) -> None:
        """Handle a single WebSocket session."""
        websocket = session.websocket

        while self._running and not session.completed and not session.cancelled:
            try:
                message = await asyncio.wait_for(websocket.recv(), timeout=self.heartbeat_interval)
            except asyncio.TimeoutError:
                # Send heartbeat
                await websocket.send(
                    json.dumps({"type": "heartbeat", "session_id": session.session_id})
                )
                continue
            except Exception as e:
                logger.error(f"WebSocket receive error: {e}")
                break

            # Parse message
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                await websocket.send(
                    json.dumps({"error": "Invalid JSON", "session_id": session.session_id})
                )
                continue

            # Handle message
            await self._handle_message(session, data)

    async def _handle_message(
        self,
        session: StreamSession,
        data: Dict[str, Any],
    ) -> None:
        """Handle a single WebSocket message."""
        variant_id = data.get("variant_id", "control")
        model = data.get("model", "lfm3-1.7b")
        prompt = data.get("prompt", "")
        max_tokens = data.get("max_tokens", 50)
        temperature = data.get("temperature", 0.7)
        top_p = data.get("top_p", 0.9)
        stream = data.get("stream", True)

        # Send acknowledgment
        await websocket.send(
            json.dumps(
                {
                    "type": "generation_started",
                    "session_id": session.session_id,
                    "model": model,
                }
            )
        )

        # Generate tokens
        try:
            async for token in self._stream_generate(
                session_id=session.session_id,
                prompt=prompt,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            ):
                await websocket.send(
                    json.dumps(
                        {
                            "type": "token",
                            "session_id": session.session_id,
                            "token": token,
                        }
                    )
                )
        except Exception as e:
            logger.error(f"Generation error: {e}")
            await websocket.send(
                json.dumps(
                    {
                        "type": "error",
                        "session_id": session.session_id,
                        "message": str(e),
                    }
                )
        finally:
            await websocket.send(
                json.dumps(
                    {
                        "type": "generation_complete",
                        "session_id": session.session_id,
                    }
                )
            session.completed = True

    async def _stream_generate(
        self,
        session_id: str,
        prompt: str,
        model: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ):
        """Stream tokens from the inference server.

        This would call the actual inference server.
        For now, simulate token generation.
        """
        import random

        words = prompt.split() + ["hello", "world", "this", "is", "a", "test", "response"]
        for word in words[:max_tokens]:
            await asyncio.sleep(0.05)  # Simulate generation time
            yield word + " "

    async def _cleanup_session(self, session_id: str) -> None:
        """Clean up a session."""
        async with self._lock:
            if session_id in self._sessions:
                session = self._sessions.pop(session_id, None)
                if session:
                    try:
                        await session.websocket.close()
                    except Exception:
                        pass
        logger.info(f"Session {session_id} cleaned up")

    def get_status(self) -> Dict[str, Any]:
        """Get streaming manager status."""
        active_sessions = len(self._sessions)
        total_tokens = sum(s.total_tokens for s in self._sessions.values())
        return {
            "active_sessions": active_sessions,
            "max_sessions": self.max_sessions,
            "total_tokens": total_tokens,
            "running": self._running,
        }


# Global instance
_streaming_manager: Optional[WebSocketStreamingManager] = None


def get_streaming_manager() -> WebSocketStreamingManager:
    """Get or create the streaming manager instance."""
    global _streaming_manager
    if _streaming_manager is None:
        _streaming_manager = WebSocketStreamingManager()
    return _streaming_manager
