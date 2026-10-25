"""
File index for the MVTec AD dataset.
"""

from pathlib import Path

import pandas as pd

MVTEC_AD_ROOT = Path(__file__).resolve().parents[2] / "data" / "mvtec_ad"
TEXTURES = ("carpet", "grid", "leather", "tile", "wood")


def index_mvtec_ad(root: Path = MVTEC_AD_ROOT) -> pd.DataFrame:
    """
    One row per image: category, kind (object/texture),
    split, defect type, image path and mask path.

    Normal images have defect == "good" and no mask.
    """
    rows = []
    for path in sorted(Path(root).glob("*/*/*/*.png")):
        category, split, defect = path.parts[-4:-1]
        if split == "ground_truth":
            continue
        mask = None
        if defect != "good":
            mask_dir = path.parents[2] / "ground_truth" / defect
            mask = mask_dir / f"{path.stem}_mask.png"
        rows.append(
            {
                "category": category,
                "kind": "texture" if category in TEXTURES else "object",
                "split": split,
                "defect": defect,
                "path": path,
                "mask": mask,
            }
        )
    return pd.DataFrame(rows)

if __name__ == "__main__":
    print(index_mvtec_ad())
