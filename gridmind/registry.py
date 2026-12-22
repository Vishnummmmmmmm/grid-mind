"""Model bundle integrity: every artifact is hashed at release and verified before it is loaded."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from .forecast import ART

FILES = ("tft_home.pt", "tft_price.pt", "xgb_home_0.ubj", "xgb_home_1.ubj", "xgb_price_0.ubj", "champion.json", "anomaly.pkl", "agent.zip")


def digest(name: str) -> str:
    return hashlib.sha256((ART / name).read_bytes()).hexdigest()


def release(metrics: dict | None = None) -> dict:
    files = {f: digest(f) for f in FILES}
    version = hashlib.sha256("".join(files.values()).encode()).hexdigest()[:12]
    manifest = {"version": version, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": files, "metrics": metrics or {}}
    (ART / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def verify() -> dict:
    manifest = json.loads((ART / "manifest.json").read_text())
    bad = [f for f, h in manifest["files"].items() if digest(f) != h]
    if bad:
        raise RuntimeError(f"model files do not match the manifest: {bad}")
    return manifest


if __name__ == "__main__":
    print(json.dumps(release(), indent=2))
