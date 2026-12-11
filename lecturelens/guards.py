"""In-process answer cache and per-client rate limiting.

Both are in memory, which is right for one free Render instance. With several
instances they would move to Redis (same interfaces).
"""

import re
import threading
import time
from collections import OrderedDict


class TTLCache:
    """LRU + TTL cache. Repeat questions (very common in a class) skip both LLM calls."""

    def __init__(self, max_items=500, ttl_s=24 * 3600):
        self.max, self.ttl = max_items, ttl_s
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(course_id: str, question: str) -> str:
        q = re.sub(r"[^\w\s^]", "", question.lower())
        return course_id + "|" + re.sub(r"\s+", " ", q).strip()

    def get(self, k):
        with self._lock:
            item = self._d.get(k)
            if not item or item[0] < time.time():
                self._d.pop(k, None)
                return None
            self._d.move_to_end(k)
            return item[1]

    def set(self, k, v):
        with self._lock:
            self._d[k] = (time.time() + self.ttl, v)
            self._d.move_to_end(k)
            while len(self._d) > self.max:
                self._d.popitem(last=False)


class RateLimiter:
    """Token bucket per client: `burst` requests at once, refilling at `per_min`/minute.
    Protects the free LLM quota from one student (or a script) draining it for everyone."""

    def __init__(self, per_min=10, burst=5):
        self.rate, self.burst = per_min / 60, burst
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> tuple[bool, int]:
        now = time.time()
        with self._lock:
            tokens, last = self._b.get(client, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._b[client] = (tokens - 1, now)
                return True, 0
            self._b[client] = (tokens, now)
            return False, int((1 - tokens) / self.rate) + 1
