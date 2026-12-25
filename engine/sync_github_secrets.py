"""Push local .env and YouTube OAuth JSONs to GitHub Actions Secrets via `gh secret set` (stdin only, never prints values)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
SECRETS_DIR = ROOT_DIR / "secrets"


def load_dotenv(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def set_secret(name: str, value: str, repo: str | None = None) -> None:
    cmd = ["gh", "secret", "set", name]
    if repo:
        cmd += ["--repo", repo]
    proc = subprocess.run(cmd, input=value, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to set {name}: {proc.stderr.strip()}")
    print(f"  [OK] {name} ({len(value)} chars)")


def main() -> None:
    if not shutil.which("gh"):
        print("ERROR: GitHub CLI (`gh`) not found in PATH.", file=sys.stderr)
        sys.exit(1)

    repo = sys.argv[1] if len(sys.argv) > 1 else None
    env = load_dotenv(ENV_PATH)

    secrets_to_push: Dict[str, str] = {}
    yt_cs = Path(env.get("YT_CLIENT_SECRETS") or (SECRETS_DIR / "yt_client_secrets.json"))
    yt_tk = Path(env.get("YT_TOKEN_FILE") or (SECRETS_DIR / "yt_token.json"))
    if yt_cs.exists():
        secrets_to_push["YT_CLIENT_SECRETS_JSON"] = yt_cs.read_text(encoding="utf-8")
    else:
        print(f"  [SKIP] YT_CLIENT_SECRETS_JSON (missing {yt_cs})")
    if yt_tk.exists():
        secrets_to_push["YT_TOKEN_JSON"] = yt_tk.read_text(encoding="utf-8")
    else:
        print(f"  [SKIP] YT_TOKEN_JSON (missing {yt_tk})")

    for key in [
        "META_PAGE_ID",
        "META_IG_USER_ID",
        "META_ACCESS_TOKEN",
        "TIKTOK_CLIENT_KEY",
        "TIKTOK_CLIENT_SECRET",
        "TIKTOK_ACCESS_TOKEN",
        "TIKTOK_REFRESH_TOKEN",
    ]:
        val = env.get(key, "")
        if val:
            secrets_to_push[key] = val
        else:
            print(f"  [SKIP] {key} (empty in .env)")

    if not secrets_to_push:
        print("ERROR: No secrets found to sync.", file=sys.stderr)
        sys.exit(1)

    print(f"Syncing {len(secrets_to_push)} secret(s) to GitHub Actions{f' ({repo})' if repo else ''}...")
    for k, v in secrets_to_push.items():
        set_secret(k, v, repo=repo)
    print("Done! All available secrets synced safely.")


if __name__ == "__main__":
    main()
