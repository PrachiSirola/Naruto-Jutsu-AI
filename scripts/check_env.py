"""Quick health check: Python, packages, camera devices, hand model file."""

from __future__ import annotations

import importlib
import sys


def check_import(name: str) -> bool:
    try:
        mod = importlib.import_module(name)
        print(f"  OK   {name} {getattr(mod, '__version__', '')}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL {name}: {exc}")
        return False


def main() -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        print("  FAIL need Python 3.10 or newer")
        ok = False

    print("Packages:")
    for name in ("numpy", "cv2", "mediapipe", "sklearn", "jutsu_engine"):
        ok &= check_import(name)

    print("Cameras:")
    try:
        from jutsu_engine.capture import list_cameras

        cams = list_cameras()
        if cams:
            print(f"  found camera indices: {cams}")
        else:
            print("  FAIL no cameras found (/dev/video*). Is a webcam connected?")
            ok = False
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL {exc}")
        ok = False

    print("Hand model:")
    try:
        from jutsu_engine.config import get_settings

        path = get_settings().hand_model_path
        if path.is_file():
            print(f"  OK   {path}")
        else:
            print(f"  MISSING {path}  ->  run: python scripts/download_model.py")
            ok = False
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL {exc}")
        ok = False

    print("\nAll good." if ok else "\nFix the items above, then run this again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
