"""
File indexes for the MVTec AD and MVTec AD 2 datasets.
"""

from pathlib import Path

import pandas as pd

MVTEC_AD_ROOT = Path(__file__).resolve().parents[2] / "data" / "mvtec_ad"
MVTEC_AD_2_ROOT = MVTEC_AD_ROOT.parent / "mvtec_ad_2"
TEXTURES = ("carpet", "grid", "leather", "tile", "wood")
# Splits of MVTec AD 2 with public labels. test_private and
# test_private_mixed are only evaluated on the official server.
MVTEC_AD_2_SPLITS = ("train", "validation", "test_public")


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


def index_mvtec_ad_2(
    root: Path = MVTEC_AD_2_ROOT, include_private: bool = False
) -> pd.DataFrame:
    """
    One row per image of the labeled splits (train, validation,
    test_public): scenario (as category), split, defect ("good" or "bad"),
    lighting, object number, image path and mask path.

    File names are <object>_<lighting>.png. train and validation only have
    the regular lighting; test_public photographs each object under every
    lighting (regular, overexposed, underexposed, shift_1 to shift_4).
    Normal images have no mask.

    With include_private, also the unlabeled test_private (regular lighting)
    and test_private_mixed (mixed lightings) images, with defect "unknown":
    they may hold defects, so they can never count as normal images.
    """
    paths = sorted(Path(root).glob("*/*/*/*.png"))
    if include_private:
        paths += sorted(Path(root).glob("*/test_private*/*.png"))
    rows = []
    for path in paths:
        if path.parent.name.startswith("test_private"):
            category, split = path.parts[-3:-1]
            defect = "unknown"
        else:
            category, split, defect = path.parts[-4:-1]
            if split not in MVTEC_AD_2_SPLITS:
                continue
        number, lighting = path.stem.split("_", 1)
        mask = None
        if defect == "bad":
            mask = path.parent.parent / "ground_truth" / defect
            mask = mask / f"{path.stem}_mask.png"
        rows.append(
            {
                "category": category,
                "split": split,
                "defect": defect,
                "lighting": lighting,
                "object": int(number),
                "path": path,
                "mask": mask,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(index_mvtec_ad())
