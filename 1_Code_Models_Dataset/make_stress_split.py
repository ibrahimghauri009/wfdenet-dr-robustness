"""
Materialise the failure-case / stress-test split as image files.

Reads the IDRiD *test* images (27), resizes to the evaluation size (640x960) and writes
every degraded variant to  <out_dir>/<scenario>/<image_id>.jpg  together with the 4 binary
lesion masks (shared by all scenarios) under <out_dir>/masks/<image_id>_<CLS>.png.

Usage:
    python make_stress_split.py --data_dir data/idrid --out_dir stress_test_split
"""
import argparse
from pathlib import Path

import cv2

from src.data.idrid_dataset import (
    download_and_extract_idrid, discover_idrid_samples, LESION_CLASSES,
)
from src.data.stress_test import STRESS_SCENARIOS, apply_stress_scenario


def main(args):
    seg_root = download_and_extract_idrid(args.data_dir)
    samples = discover_idrid_samples(str(seg_root), split="test")
    out = Path(args.out_dir)
    h, w = args.height, args.width
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for scen in STRESS_SCENARIOS:
        (out / scen).mkdir(parents=True, exist_ok=True)

    for idx, s in enumerate(samples):
        img = cv2.cvtColor(cv2.imread(str(s["image"])), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        for scen in STRESS_SCENARIOS:
            # seed 42+idx is exactly what evaluate/train code uses
            deg = apply_stress_scenario(img, scen, seed=42 + idx)
            cv2.imwrite(str(out / scen / f"{s['id']}.jpg"),
                        cv2.cvtColor(deg, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        for cls in LESION_CLASSES:
            mp = s["masks"].get(cls)
            if mp is None:
                continue
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is None:
                from PIL import Image
                import numpy as np
                m = np.array(Image.open(mp).convert("L"))
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out / "masks" / f"{s['id']}_{cls}.png"), (m > 0).astype("uint8") * 255)
    print(f"Wrote {len(samples)} images x {len(STRESS_SCENARIOS)} scenarios to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/idrid")
    ap.add_argument("--out_dir", default="stress_test_split")
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--width", type=int, default=960)
    main(ap.parse_args())
