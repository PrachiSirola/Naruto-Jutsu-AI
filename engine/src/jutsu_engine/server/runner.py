"""Run one pipeline in a thread, only while at least one page is watching."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Callable, Protocol

from .pipeline import Snapshot

log = logging.getLogger(__name__)


class PipelineLike(Protocol):
    def step(self) -> Snapshot: ...
    def close(self) -> None: ...
    def preview(self, jutsu_id: str) -> None: ...


class Runner:
    def __init__(self, make_pipeline: Callable[[], PipelineLike]) -> None:
        self._make = make_pipeline
        self._viewers: set[asyncio.Event] = set()
        self._changing = asyncio.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._pipeline: PipelineLike | None = None
        self.latest: Snapshot | None = None
        self.error: str | None = None

    async def join(self) -> asyncio.Event:
        """Add a viewer. The returned event is set whenever `latest` or `error` changes."""
        async with self._changing:
            if self._thread is None or not self._thread.is_alive():
                self.latest, self.error = None, None
                self._stop.clear()
                self._thread = threading.Thread(
                    target=self._run, args=(asyncio.get_running_loop(),), daemon=True)
                self._thread.start()
            wake = asyncio.Event()
            self._viewers.add(wake)
            return wake

    async def leave(self, wake: asyncio.Event) -> None:
        async with self._changing:
            self._viewers.discard(wake)
            if not self._viewers and self._thread is not None:
                self._stop.set()
                await asyncio.to_thread(self._thread.join, 5.0)

    def preview(self, jutsu_id: str) -> None:
        pipeline = self._pipeline
        if pipeline is not None:
            pipeline.preview(jutsu_id)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _wake_all(self) -> None:
        for wake in self._viewers:
            wake.set()

    def _run(self, loop: asyncio.AbstractEventLoop) -> None:
        pipeline = None
        try:
            pipeline = self._pipeline = self._make()
            while not self._stop.is_set():
                self.latest = pipeline.step()
                loop.call_soon_threadsafe(self._wake_all)
        except Exception as exc:  # any failure must reach the page, not die silently in a thread
            if not self._stop.is_set():  # a page that left stops sending frames: not a fault
                log.exception("Recognition stopped")
            self.error = str(exc) or type(exc).__name__
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._wake_all)
        finally:
            self._pipeline = None
            if pipeline is not None:
                pipeline.close()
