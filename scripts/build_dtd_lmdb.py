"""Build a DocTamper-format LMDB from the AIForge-Doc forged test list.

Keys: image-000000000 (encoded PNG), label-000000000 (encoded PNG mask), num-samples.
Run inside WSL with:  pip install lmdb && python build_dtd_lmdb.py --out /path/DocTamperV1-AIFORGE
"""
import argparse
from pathlib import Path

import cv2
import lmdb

ROOT = Path("/mnt/c/Users/LEGION/Desktop/ai-forged-doc")
IMAGES = ROOT / "data/raw/AIForge-Doc-v2/TestingSet/images"
MASKS = ROOT / "data/raw/AIForge-Doc-v2/TestingSet/masks"
LIST = ROOT / "results/eval_lists/gpt_forged.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output LMDB directory")
    ap.add_argument("--map-size", type=int, default=4 * 1024**3)
    args = ap.parse_args()

    stems = [s.strip() for s in LIST.read_text(encoding="utf-8").splitlines() if s.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(out), map_size=args.map_size)

    n = 0
    with env.begin(write=True) as txn:
        for i, stem in enumerate(stems):
            img = cv2.imread(str(IMAGES / f"{stem}.png"), cv2.IMREAD_COLOR)
            msk = cv2.imread(str(MASKS / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if img is None or msk is None:
                print("skip", stem)
                continue
            ok1, b1 = cv2.imencode(".png", img)
            ok2, b2 = cv2.imencode(".png", (msk > 0).astype("uint8") * 255)
            if not (ok1 and ok2):
                continue
            txn.put(f"image-{i:09d}".encode(), b1.tobytes())
            txn.put(f"label-{i:09d}".encode(), b2.tobytes())
            n += 1
            if n % 100 == 0:
                print("added", n)
        txn.put(b"num-samples", str(n).encode())
    env.close()
    print("done:", n, "pairs ->", out)


if __name__ == "__main__":
    main()
