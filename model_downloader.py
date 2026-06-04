"""
model_downloader.py
-------------------
Downloads the face_landmarker.task model on first run.
The file is cached next to this script so subsequent runs are instant.
"""

import os
import sys
import urllib.request
import hashlib

MODEL_FILENAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
# Approximate expected size — used to detect a partial/corrupt download
MIN_BYTES = 3_000_000   # ~3 MB


def get_model_path(base_dir: str = None) -> str:
    """
    Returns the local path to face_landmarker.task,
    downloading it first if it does not exist.
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))

    dest = os.path.join(base_dir, MODEL_FILENAME)

    if os.path.exists(dest) and os.path.getsize(dest) >= MIN_BYTES:
        return dest

    print(f"[MODEL] Downloading face_landmarker.task (~4 MB) ...")
    print(f"        From : {MODEL_URL}")
    print(f"        To   : {dest}")

    try:
        def _progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(100, int(downloaded * 100 / total_size))
                bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
                print(f"\r        [{bar}] {pct}%", end="", flush=True)

        urllib.request.urlretrieve(MODEL_URL, dest, _progress)
        print()  # newline after progress bar

        if os.path.getsize(dest) < MIN_BYTES:
            raise RuntimeError(f"Download too small ({os.path.getsize(dest)} bytes) — may be corrupt.")

        print(f"[MODEL] Saved to: {dest}")
        return dest

    except Exception as e:
        # Clean up partial file
        if os.path.exists(dest):
            os.remove(dest)
        print(f"\n[ERROR] Could not download model: {e}")
        print()
        print("  Manual download:")
        print(f"    1. Open: {MODEL_URL}")
        print(f"    2. Save as '{MODEL_FILENAME}' in the same folder as main.py")
        sys.exit(1)


if __name__ == "__main__":
    path = get_model_path()
    print(f"Model ready: {path}")
