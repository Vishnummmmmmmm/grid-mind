"""Create infra/.env with fresh random secrets. Refuses to overwrite an existing file."""
import secrets
from pathlib import Path

path = Path(__file__).with_name(".env")
with open(path, "x") as f:
    for name in ("POSTGRES_PASSWORD", "GRIDMIND_OPERATOR_KEY", "GRIDMIND_VIEWER_KEY"):
        f.write(f"{name}={secrets.token_urlsafe(32)}\n")
    f.write("GRIDMIND_CONTROLLER=milp\n")
    f.write("GRIDMIND_CONTACT_EMAIL=\n")
print(f"wrote {path}. Add your GRIDMIND_CONTACT_EMAIL to it before starting.")
