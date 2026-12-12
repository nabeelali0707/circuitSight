"""Small in-process rate limit for the public endpoints that cost CPU or LLM money.

One container runs one process, so memory is enough. Client IPs are kept only as dictionary keys
for the length of the window; they are never logged or stored.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque

from fastapi import HTTPException, Request


class RateLimit:
    def __init__(self, per_client: int, total: int, window_s: float) -> None:
        self.per_client, self.total, self.window_s = per_client, total, window_s
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            for key in list(self._hits):
                q = self._hits[key]
                while q and q[0] <= now - self.window_s:
                    q.popleft()
                if not q:
                    del self._hits[key]
            mine = self._hits.get(client, deque())
            if len(mine) >= self.per_client or sum(map(len, self._hits.values())) >= self.total:
                return False
            mine.append(now)
            self._hits[client] = mine
            return True

    def __call__(self, request: Request) -> None:
        # behind a host's proxy every request has the proxy's address; the host names the header
        # that carries the real one (CLIENT_IP_HEADER, e.g. Fly-Client-IP)
        header = os.environ.get("CLIENT_IP_HEADER")
        client = request.headers.get(header) if header else None
        if not self.allow(client or (request.client.host if request.client else "unknown")):
            raise HTTPException(429, "too many requests, please wait a few minutes")
