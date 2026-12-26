"""Local web server: live stream over WebSocket, Jutsu library over REST, and the built page."""

from __future__ import annotations

import asyncio
import json
import secrets
import struct
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from jutsu_engine.capture import BrowserCamera
from jutsu_engine.config import REPO_ROOT, Settings, get_settings
from jutsu_engine.jutsu import load_jutsus

from .pipeline import Pipeline
from .runner import PipelineLike, Runner

LOCAL_HOSTS = ("127.0.0.1", "localhost")


def pack(state: dict, jpeg: bytes, mask: bytes = b"") -> bytes:
    """One message per frame: 4-byte big-endian JSON length, JSON, person mask, camera JPEG."""
    head = json.dumps({**state, "mask_bytes": len(mask)}).encode()
    return struct.pack(">I", len(head)) + head + mask + jpeg


def create_app(settings: Settings | None = None,
               make_pipeline: Callable[..., PipelineLike] | None = None,
               page_dir: Path = REPO_ROOT / "frontend" / "dist",
               lan_host: str | None = None, key: str | None = None) -> FastAPI:
    """With `lan_host`, that address is accepted too, the stream demands `key`, and every page sends
    the frames of its own camera: the camera of this computer is never opened."""
    if lan_host and not key:
        raise ValueError("Serving the network needs a key.")
    hosts = [*LOCAL_HOSTS, *([lan_host] if lan_host else [])]
    s = settings or get_settings()
    make = make_pipeline or (lambda camera=None: Pipeline(s, camera))
    shared = Runner(make)
    app = FastAPI(title="Hand Seal Jutsu")
    app.state.runner = shared
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.get("/api/jutsus")
    def jutsus() -> list[dict]:
        return [{"id": j.id, "name": j.name, "sequence": j.sequence}
                for j in load_jutsus(s.jutsus_path)]

    @app.websocket("/ws/stream")
    async def stream(ws: WebSocket) -> None:
        # Browsers let any website open a WebSocket to this computer. Without this check, a
        # page on the internet could watch the camera.
        origin = ws.headers.get("origin")
        if origin and urlsplit(origin).hostname not in hosts:
            await ws.close(code=1008)
            return
        if key and not secrets.compare_digest(ws.query_params.get("key", "").encode(), key.encode()):
            await ws.close(code=1008)
            return
        await ws.accept()
        camera = BrowserCamera(mirror=s.mirror) if lan_host else None
        runner = Runner(lambda: make(camera)) if camera else shared
        wake = await runner.join()

        async def listen() -> None:
            """Text: {"preview": "<jutsu id>"} plays an effect. Bytes: a JPEG from the page's camera."""
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("bytes") is not None:
                    if camera:
                        camera.feed(message["bytes"])
                    continue
                try:
                    wanted = json.loads(message["text"]).get("preview")
                except (ValueError, AttributeError):
                    continue
                if isinstance(wanted, str):
                    runner.preview(wanted)

        listener = asyncio.create_task(listen())
        listener.add_done_callback(lambda _: wake.set())
        last_id: int | None = None
        try:
            while True:
                await wake.wait()
                wake.clear()
                if listener.done():
                    return
                if runner.error:
                    await ws.send_json({"error": runner.error})
                    await ws.close(code=1011)
                    return
                snap = runner.latest
                if snap is None:
                    continue
                # A slow page skips frames, but never events.
                newest = snap.events[-1]["id"] if snap.events else 0
                fresh = [] if last_id is None else [e for e in snap.events if e["id"] > last_id]
                last_id = newest
                await ws.send_bytes(pack({**snap.state, "events": fresh}, snap.jpeg, snap.mask))
        except WebSocketDisconnect:
            pass
        finally:
            listener.cancel()
            await runner.leave(wake)

    if page_dir.is_dir():
        app.mount("/", StaticFiles(directory=page_dir, html=True), name="page")
    return app
