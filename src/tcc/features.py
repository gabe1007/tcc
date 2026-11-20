"""DINOv2 patch features with the official AnomalyDINO preprocessing.

Mirrors dammsi/AnomalyDINO (src/backbones.py, src/utils.py): smaller edge
resized with bicubic interpolation, ImageNet normalization, crop to a
multiple of the patch size, rotation augmentation and PCA background mask.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from torchvision import transforms

# Pinned commit of facebookresearch/dinov2 (see D006)
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINOV2_REPO = f"facebookresearch/dinov2:{DINOV2_COMMIT}"
ROTATION_ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def select_device() -> torch.device:
    """
    MPS (Apple Silicon GPU) when available, CPU otherwise.
    """
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(name: str, device: torch.device) -> torch.nn.Module:
    """
    Frozen DINOv2 backbone from the pinned commit, in eval mode on device.
    """
    model = torch.hub.load(DINOV2_REPO, name, trust_repo=True)
    return model.eval().to(device)


def load_image(path: Path) -> np.ndarray:
    """
    RGB uint8 array; grayscale images get three identical channels
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate around the center, mirroring the border (as in the official
    code)
    """
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    image_trans = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_DEFAULT,
    )

    return image_trans


def make_transform(resolution: int) -> transforms.Compose:
    """
    Smaller edge resized to `resolution` (bicubic), ImageNet normalization.
    """
    transform = transforms.Compose([
            transforms.Resize(
                resolution,
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    return transform


def prepare(
    image: np.ndarray, transform: transforms.Compose, patch_size: int
) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Image tensor (C, H, W) cropped to a multiple of the patch size.
    """
    tensor = transform(Image.fromarray(image))
    height, width = tensor.shape[1:]
    height -= height % patch_size
    width -= width % patch_size
    grid = (height // patch_size, width // patch_size)

    return tensor[:, :height, :width], grid


def patch_grid(
    height: int, width: int, resolution: int, patch_size: int
) -> tuple[int, int]:
    """
    Patch grid of an image of that size, without resizing it: the rule of
    make_transform and prepare (smaller edge to `resolution`, the other one
    scaled and truncated as torchvision does, then whole patches only).
    """
    short, long = sorted((height, width))
    long = int(resolution * long / short)
    if height <= width:
        return resolution // patch_size, long // patch_size
    return long // patch_size, resolution // patch_size


@torch.inference_mode()
def extract_features(
    model: torch.nn.Module,
    images: list[np.ndarray],
    resolution: int,
    batch_size: int = 16,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Patch features (n_images, n_patches, dim) on CPU, and the patch grid.
    All images must have the same size, so that they share one grid.
    """
    device = next(model.parameters()).device
    transform = make_transform(resolution)
    prepared = [
        prepare(image, transform, model.patch_size) for image in images
    ]
    grids = {grid for _, grid in prepared}
    assert len(grids) == 1, f"images with different grids: {grids}"

    features = []
    for start in range(0, len(prepared), batch_size):
        batch = [tensor for tensor, _ in prepared[start:start + batch_size]]
        batch = torch.stack(batch).to(device)
        tokens = model.get_intermediate_layers(batch)[0]  # last layer, normed
        features.append(tokens.float().cpu())
        
    return torch.cat(features), grids.pop()


def background_mask(
    features: np.ndarray,
    grid: tuple[int, int],
    threshold: float = 10,
    border: float = 0.2,
    kernel_size: int = 3,
) -> np.ndarray:
    """
    Foreground patches from the first PCA component of one image.
    Same rule as the official code. The only change is a fixed random_state,
    so that the randomized PCA is deterministic.
    """
    pca = PCA(n_components=1, svd_solver="randomized", random_state=0)
    first_pc = pca.fit_transform(features.astype(np.float32)).squeeze()
    mask = first_pc > threshold

    # The object is assumed centered: if the center is mostly background,
    # the sign of the component is flipped
    rows, cols = grid
    center = mask.reshape(grid)[
        int(rows * border):int(rows * (1 - border)),
        int(cols * border):int(cols * (1 - border)),
    ]
    if center.sum() <= center.size * 0.35:
        mask = -first_pc > threshold

    # Enlarge slightly and fill small holes
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.dilate(mask.reshape(grid).astype(np.uint8), kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool).ravel()


if __name__ == "__main__":
    import sys

    import matplotlib.pyplot as plt

    from tcc.data import MVTEC_AD_ROOT

    path = MVTEC_AD_ROOT / "screw" / "test" / "good" / "000.png"
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])

    image = load_image(path)
    model = load_model("dinov2_vits14", select_device())
    features, grid = extract_features(model, [image], resolution=672)
    mask = background_mask(features[0].numpy(), grid).reshape(grid)

    height, width = image.shape[:2]
    upscaled = cv2.resize(
        mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image)
    axes[0].set_title(path.relative_to(path.parents[3]))
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title(f"mask {grid[0]}x{grid[1]}, {mask.mean():.0%} foreground")
    axes[2].imshow(image)
    axes[2].imshow(np.ma.masked_equal(upscaled, 0), cmap="autumn", alpha=0.4)
    axes[2].set_title("overlay")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()

    output_dir = MVTEC_AD_ROOT.parents[1] / "outputs" / "masks"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "_".join(path.parts[-4:])
    fig.savefig(output, dpi=100)
    print(f"saved {output}")
    plt.show()
