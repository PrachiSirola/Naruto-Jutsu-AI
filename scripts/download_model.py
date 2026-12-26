"""Download MediaPipe's pre-trained hand landmark model into data/models/ (one time)."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from jutsu_engine.config import HAND_MODEL_URL, PERSON_MODEL_URL, get_settings


def download(url: str, dest: Path, min_bytes: int) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > min_bytes:
        print(f"Model already present: {dest}")
        return True
    print(f"Downloading {url}")
    tmp = dest.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception as exc:  # noqa: BLE001 - show any network problem plainly
        print(f"Download failed: {exc}")
        print(f"Download it manually from the URL above and save it as: {dest}")
        return False
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        print("Downloaded file looks too small; try again.")
        return False
    tmp.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return True


def main() -> int:
    s = get_settings()
    hand = download(HAND_MODEL_URL, s.hand_model_path, 1_000_000)
    person = download(PERSON_MODEL_URL, s.person_model_path, 100_000)
    return 0 if hand and person else 1


if __name__ == "__main__":
    sys.exit(main())
