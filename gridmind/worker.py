"""Runs a dispatch cycle whenever a new half-hour of market data arrives. Run exactly one per fleet."""
from __future__ import annotations

import logging
import os
import signal
import sys
import threading

import httpx

log = logging.getLogger("gridmind.worker")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    url, poll = os.environ.get("GRIDMIND_API_URL", "http://127.0.0.1:8000"), float(os.environ.get("GRIDMIND_POLL_SECONDS", "15"))
    stop, done = threading.Event(), None
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    with httpx.Client(base_url=url, headers={"X-API-Key": os.environ.get("GRIDMIND_OPERATOR_KEY", "")}, timeout=120) as api:
        while not stop.is_set():
            try:
                now = api.get("/fleet/summary").raise_for_status().json()["as_of"]
                if now and now != done:
                    r = api.post("/dispatch")
                    if r.status_code == 409:
                        log.warning("waiting for data: %s", r.json()["detail"])
                    else:
                        out = r.raise_for_status().json()
                        done = now
                        log.info("cycle %s: %s of %s homes, %s, %ss", now, out["controlled"], out["homes"], out["controller"], out["seconds"])
            except httpx.HTTPError as e:
                log.error("cycle failed, will retry: %s", e)
            stop.wait(poll)
    return 0


if __name__ == "__main__":
    sys.exit(main())
