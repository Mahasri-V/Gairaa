"""Short-lived, process-local conversation-to-batch binding."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from threading import RLock


class ConversationRegistry:
    """Issue opaque IDs and prevent a checkpoint thread crossing upload batches."""

    def __init__(self, ttl_seconds: int = 3600, max_entries: int = 1000, clock=time.monotonic):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._items: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._lock = RLock()

    def _purge(self):
        now = self._clock()
        removed = []
        for key in list(self._items):
            if now - self._items[key][1] > self.ttl_seconds:
                self._items.pop(key, None)
                removed.append(key)
        while len(self._items) > self.max_entries:
            key, _ = self._items.popitem(last=False)
            removed.append(key)
        return removed

    def purge(self) -> list[str]:
        with self._lock:
            return self._purge()

    def resolve(self, requested_id: str | None, batch_id: str) -> tuple[str, bool]:
        """Return a valid thread ID and whether a fresh thread was created."""
        with self._lock:
            self._purge()
            if requested_id and requested_id in self._items:
                prior_batch, _ = self._items[requested_id]
                if prior_batch == batch_id:
                    self._items[requested_id] = (batch_id, self._clock())
                    self._items.move_to_end(requested_id)
                    return requested_id, False
            # Unknown caller-supplied IDs are never used as LangGraph thread IDs.
            # Changing datasets automatically receives a clean conversation.
            new_id = str(uuid.uuid4())
            self._items[new_id] = (batch_id, self._clock())
            self._purge()
            return new_id, True

    def clear(self, conversation_id: str) -> bool:
        with self._lock:
            return self._items.pop(conversation_id, None) is not None
