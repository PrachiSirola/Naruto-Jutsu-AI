import json
import struct
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from jutsu_engine.config import get_settings
from jutsu_engine.server import create_app
from jutsu_engine.server.pipeline import Snapshot


STREAM = "ws://127.0.0.1/ws/stream"


class FakePipeline:
    """Frame n carries n events so far, so a viewer that skips frames must still get them all."""

    def __init__(self):
        self.n, self.closed, self.previews = 0, False, []

    def step(self):
        time.sleep(0.002)
        self.n += 1
        events = tuple({"id": i, "kind": "seal", "name": "ox", "confidence": 0.9}
                       for i in range(max(1, self.n - 49), self.n + 1))
        return Snapshot(b"\xff\xd8jpeg", {"label": "ox"}, events)

    def preview(self, jutsu_id):
        self.previews.append(jutsu_id)

    def close(self):
        self.closed = True


def make_client(tmp_path, factory):
    return TestClient(create_app(get_settings(), factory, page_dir=tmp_path / "none"),
                      base_url="http://127.0.0.1")


def unpack(data):
    n = struct.unpack(">I", data[:4])[0]
    return json.loads(data[4:4 + n]), data[4 + n:]


def test_stream_sends_state_image_and_every_event_then_releases_the_camera(tmp_path):
    made = []

    def factory():
        made.append(FakePipeline())
        return made[-1]

    with make_client(tmp_path, factory) as client:
        assert made == []                                   # no page open: camera stays off
        with client.websocket_connect(STREAM) as ws:
            ids = []
            for i in range(8):
                state, jpeg = unpack(ws.receive_bytes())
                ids += [e["id"] for e in state["events"]]
                time.sleep(0.01)                            # slow page: frames are skipped
            assert state["label"] == "ox" and jpeg == b"\xff\xd8jpeg"
            assert ids and ids == list(range(ids[0], ids[0] + len(ids)))
        deadline = time.monotonic() + 3
        while client.app.state.runner.running and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(made) == 1 and made[0].closed


def test_two_pages_share_one_camera(tmp_path):
    made = []
    with make_client(tmp_path, lambda: made.append(1) or FakePipeline()) as client:
        with client.websocket_connect(STREAM) as a, client.websocket_connect(STREAM) as b:
            a.receive_bytes(), b.receive_bytes()
        assert len(made) == 1


def test_camera_failure_is_reported_and_the_next_page_retries(tmp_path):
    tries = []

    def factory():
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError("Cannot open camera index 0.")
        return FakePipeline()

    with make_client(tmp_path, factory) as client:
        with client.websocket_connect(STREAM) as ws:
            assert ws.receive_json() == {"error": "Cannot open camera index 0."}
        with client.websocket_connect(STREAM) as ws:
            assert unpack(ws.receive_bytes())[0]["label"] == "ox"


def test_other_websites_and_hosts_are_refused(tmp_path):
    made = []
    with make_client(tmp_path, lambda: made.append(1) or FakePipeline()) as client:
        for origin in ("https://evil.example", "http://localhost.evil.example", "null"):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(STREAM, headers={"origin": origin}):
                    pass
        assert client.get("/api/jutsus", headers={"host": "evil.example"}).status_code == 400
        assert made == []
        with client.websocket_connect(STREAM, headers={"origin": "http://localhost:5173"}) as ws:
            ws.receive_bytes()


def test_network_mode_needs_the_key_and_uses_the_camera_of_each_page(tmp_path):
    with pytest.raises(ValueError):
        create_app(get_settings(), FakePipeline, page_dir=tmp_path / "none", lan_host="192.168.1.5")
    made = []

    class CameraPipeline(FakePipeline):
        def __init__(self, camera):
            super().__init__()
            made.append(self)
            self.camera = camera

        def step(self):
            frame = self.camera.read()
            return Snapshot(b"", {"frame": self.camera.frames_read,
                                  "left": int(frame[:, :20].mean())}, ())

    def picture(left, right):
        image = np.full((48, 64, 3), right, np.uint8)
        image[:, :32] = left
        return cv2.imencode(".jpg", image)[1].tobytes()

    app = create_app(get_settings(), CameraPipeline,
                     page_dir=tmp_path / "none", lan_host="192.168.1.5", key="secret")
    url = "ws://192.168.1.5/ws/stream"
    with TestClient(app, base_url="http://192.168.1.5") as client:
        for query, origin in (("", "http://192.168.1.5"), ("?key=wrong", "http://192.168.1.5"),
                              ("?key=secret", "https://evil.example")):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(url + query, headers={"origin": origin}):
                    pass
        assert made == []
        with client.websocket_connect(url + "?key=secret",
                                      headers={"origin": "https://192.168.1.5"}) as a, \
             client.websocket_connect(url + "?key=secret") as b:
            a.send_bytes(picture(0, 200))                   # each page sees only its own camera
            b.send_bytes(picture(200, 0))
            first, second = unpack(a.receive_bytes())[0], unpack(b.receive_bytes())[0]
            assert first["frame"] == second["frame"] == 1
            assert first["left"] > 190 and second["left"] < 10    # mirrored
            b.send_bytes(b"not a picture")
            assert "not an image" in b.receive_json()["error"]
        deadline = time.monotonic() + 5
        while not all(p.closed for p in made) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(made) == 2 and all(p.closed for p in made)


def test_jutsu_library(tmp_path):
    with make_client(tmp_path, FakePipeline) as client:
        body = client.get("/api/jutsus").json()
    assert {j["id"] for j in body} == {"ember_burst", "stone_rampart", "storm_fang", "shadow_clone"}
    assert body[0]["sequence"] == ["tiger", "hare", "monkey"]


def test_preview_requests_reach_the_engine_and_bad_ones_are_ignored(tmp_path):
    made = []
    with make_client(tmp_path, lambda: made.append(FakePipeline()) or made[-1]) as client:
        with client.websocket_connect(STREAM) as ws:
            ws.receive_bytes()
            for text in ("not json", "[1]", '{"preview": 5}', '{"preview": "storm_fang"}'):
                ws.send_text(text)
            deadline = time.monotonic() + 3
            while not made[0].previews and time.monotonic() < deadline:
                ws.receive_bytes()
            assert made[0].previews == ["storm_fang"]
