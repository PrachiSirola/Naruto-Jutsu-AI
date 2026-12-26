"""Phase 5: local web app. Open the printed address in a browser on this computer."""

from __future__ import annotations

import argparse
import secrets
import socket
import subprocess
from pathlib import Path

import uvicorn

from jutsu_engine.config import REPO_ROOT, get_settings
from jutsu_engine.server import create_app


def lan_address() -> str:
    """This computer's address on the current network. Connecting a UDP socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect(("192.0.2.1", 9))
        return sock.getsockname()[0]


def certificate(folder: Path, host: str) -> tuple[Path, Path]:
    """Self-signed certificate for `host`, made once. Browsers give the camera to HTTPS pages only."""
    cert, private = folder / f"{host}.crt", folder / f"{host}.key"
    if not (cert.is_file() and private.is_file()):
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-subj", "/CN=Hand Seal Jutsu", "-addext", f"subjectAltName=IP:{host}",
                        "-keyout", str(private), "-out", str(cert)], check=True, capture_output=True)
        private.chmod(0o600)
    return cert, private


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default=None, help="seal classifier to try, e.g. v005 (default: latest)")
    p.add_argument("--lan", action="store_true",
                   help="serve other devices on this Wi-Fi, each using its own camera; the printed link holds a secret key")
    args = p.parse_args()
    s = get_settings()
    if args.model:
        s.seal_model = args.model
    if not s.seal_model_path.is_file():
        print(f"No model at {s.seal_model_path}")
        return 1
    if not (REPO_ROOT / "frontend" / "dist" / "index.html").is_file():
        print("The page is not built yet. Run: (cd frontend && npm install && npm run build)")
        return 1
    # 127.0.0.1 unless --lan is given: the camera must not be reachable from the network by default.
    host = lan_address() if args.lan else "127.0.0.1"
    key = secrets.token_urlsafe(12) if args.lan else None
    tls = {}
    if args.lan:
        cert, private = certificate(s.data_dir / "tls", host)
        tls = {"ssl_certfile": str(cert), "ssl_keyfile": str(private)}
    print(f"Open {'https' if tls else 'http'}://{host}:{args.port}{f'/?key={key}' if key else ''}   (Ctrl+C to stop)", flush=True)
    app = create_app(s, lan_host=host if args.lan else None, key=key)
    uvicorn.run(app, host=host, port=args.port, log_level="warning", **tls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
