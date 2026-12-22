"""Kostenledger und Zuordnung von PCM-Offsets zu Aufnahmezeitpunkten."""

from collections import deque
from decimal import Decimal


class CaptureTimeline:
    def __init__(self):
        self.spans = deque()

    def append(self, size, capture_ms, client_ms=None):
        if size:
            self.spans.append((size, capture_ms, client_ms))

    def at(self, offset=0):
        for size, capture, client in self.spans:
            if offset < size:
                shift = offset / 32  # Byte pro Millisekunde bei 16 kHz PCM16
                return capture + shift, None if client is None else client + shift
            offset -= size
        return None, None

    def consume(self, size):
        while size and self.spans:
            count, capture, client = self.spans.popleft()
            if count > size:
                self.spans.appendleft((count - size, capture + size / 32,
                                       None if client is None else client + size / 32))
            size = max(0, size - count)


class CostLedger:
    def __init__(self, usd_to_eur):
        self.rate = usd_to_eur
        self.rows = {}

    def record(self, stage, model, cost):
        known, unknown = self.rows.get((stage, model), (Decimal(0), 0))
        self.rows[stage, model] = (known + cost, unknown) if cost is not None else (known, unknown + 1)

    def snapshot(self):
        total = sum((cost for cost, _ in self.rows.values()), Decimal(0))
        return {"usd": str(total), "eur": str(total * self.rate), "usd_to_eur": str(self.rate), "rows": [
            {"stage": stage, "model": model, "usd": str(cost), "eur": str(cost * self.rate), "unknown": unknown}
            for (stage, model), (cost, unknown) in sorted(self.rows.items())
        ]}
