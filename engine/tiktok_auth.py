"""One-time TikTok OAuth2 PKCE helper supporting HTTPS redirect URIs (TikTok rejects localhost).

Usage:
  1) Generate & open the authorize URL (saves PKCE verifier to secrets/tt_pkce.json):
     python engine/tiktok_auth.py --url

  2) After authorizing, copy the FULL redirected browser URL (even if page shows 404/example.com)
     and exchange it for TIKTOK_ACCESS_TOKEN:
     python engine/tiktok_auth.py --callback-url "https://example.com/callback?code=...&state=..."
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import secrets
import sys
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Dict

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
PKCE_PATH = ROOT_DIR / "secrets" / "tt_pkce.json"
DEFAULT_REDIRECT_URI = "https://example.com/callback"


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


def upsert_env(path: Path, updates: Dict[str, str]) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    seen = set()
    new_lines = []
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k = s.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        new_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")
    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def gen_url(redirect_uri: str) -> None:
    env = load_dotenv(ENV_PATH)
    client_key = env.get("TIKTOK_CLIENT_KEY", "")
    if not client_key:
        print("ERROR: Missing TIKTOK_CLIENT_KEY in e:\\Anti-short\\.env", file=sys.stderr)
        sys.exit(1)

    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    state = secrets.token_urlsafe(16)

    PKCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PKCE_PATH.write_text(
        json.dumps({"verifier": verifier, "state": state, "redirect_uri": redirect_uri}, indent=2),
        encoding="utf-8",
    )

    params = {
        "client_key": client_key,
        "scope": "video.upload",
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    auth_url = "https://www.tiktok.com/v2/auth/authorize/?" + urllib.parse.urlencode(params)
    print(f"AUTH_URL:\n{auth_url}", flush=True)
    webbrowser.open(auth_url)


def exchange_callback(callback_url: str) -> None:
    env = load_dotenv(ENV_PATH)
    client_key = env.get("TIKTOK_CLIENT_KEY", "")
    client_secret = env.get("TIKTOK_CLIENT_SECRET", "")
    if not client_key or not client_secret:
        print("ERROR: Missing TIKTOK_CLIENT_KEY or TIKTOK_CLIENT_SECRET in e:\\Anti-short\\.env", file=sys.stderr)
        sys.exit(1)
    if not PKCE_PATH.exists():
        print(f"ERROR: Missing PKCE state file {PKCE_PATH}. Run --url first.", file=sys.stderr)
        sys.exit(1)

    pkce = json.loads(PKCE_PATH.read_text(encoding="utf-8"))
    parsed = urllib.parse.urlparse(callback_url.strip())
    qs = urllib.parse.parse_qs(parsed.query)
    if "error" in qs:
        print(f"ERROR: Authorization error: {qs.get('error_description', qs['error'])[0]}", file=sys.stderr)
        sys.exit(1)
    if "code" not in qs:
        print("ERROR: No 'code' query parameter found in callback URL.", file=sys.stderr)
        sys.exit(1)
    if qs.get("state", [""])[0] != pkce["state"]:
        print("ERROR: State mismatch — use the exact redirected URL from the latest --url run.", file=sys.stderr)
        sys.exit(1)

    code = urllib.parse.unquote(qs["code"][0])
    resp = requests.post(
        "https://open.tiktokapis.com/v2/oauth/token/",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "client_key": client_key,
            "client_secret": client_secret,
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": pkce["redirect_uri"],
            "code_verifier": pkce["verifier"],
        },
        timeout=30,
    )
    if resp.status_code >= 400:
        print(f"ERROR: Token exchange failed ({resp.status_code}): {resp.text}", file=sys.stderr)
        sys.exit(1)
    data = resp.json()
    access_token = data.get("access_token") or data.get("data", {}).get("access_token")
    refresh_token = data.get("refresh_token") or data.get("data", {}).get("refresh_token")
    if not access_token:
        print(f"ERROR: No access_token in response: {data}", file=sys.stderr)
        sys.exit(1)

    updates = {"TIKTOK_ACCESS_TOKEN": access_token}
    if refresh_token:
        updates["TIKTOK_REFRESH_TOKEN"] = refresh_token
    upsert_env(ENV_PATH, updates)
    PKCE_PATH.unlink(missing_ok=True)
    expires_in = data.get("expires_in") or data.get("data", {}).get("expires_in")
    print(f"OK: Saved TIKTOK_ACCESS_TOKEN to {ENV_PATH} (expires_in={expires_in}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="TikTok OAuth2 PKCE helper (HTTPS redirect)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", action="store_true", help="Generate & open TikTok authorize URL")
    group.add_argument("--callback-url", type=str, help="Full redirected callback URL containing ?code=...")
    parser.add_argument("--redirect-uri", type=str, default=DEFAULT_REDIRECT_URI, help="Registered HTTPS redirect URI")
    args = parser.parse_args()

    if args.url:
        gen_url(args.redirect_uri)
    else:
        exchange_callback(args.callback_url)


if __name__ == "__main__":
    main()
