"""
Tests of image loading, preprocessing, rotation, feature extraction and the
PCA background mask (tcc.features).

They check that each step behaves as the official AnomalyDINO code does
(D006). None loads DINOv2 or the dataset: images are synthetic, and a fake
backbone stands in for the model. The real chain is covered by the slow
regression in test_reproduce.py.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from tcc.features import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    background_mask,
    extract_features,
    load_image,
    make_transform,
    patch_grid,
    prepare,
    rotate,
)


def test_load_image_returns_rgb(tmp_path):
    """
    A pure red image is read back as red.

    OpenCV reads files as BGR; without the conversion, red and blue would
    be swapped and DINOv2 would see wrong colors.
    """
    red = np.zeros((4, 4, 3), dtype=np.uint8)
    red[..., 0] = 255
    Image.fromarray(red).save(tmp_path / "red.png")
    np.testing.assert_array_equal(load_image(tmp_path / "red.png"), red)


def test_load_image_gives_grayscale_three_identical_channels(tmp_path):
    """
    A grayscale file becomes an image with 3 equal channels.

    grid, screw and zipper are grayscale, and DINOv2 expects 3 channels.
    """
    gray = np.arange(16, dtype=np.uint8).reshape(4, 4) * 10
    Image.fromarray(gray).save(tmp_path / "gray.png")
    image = load_image(tmp_path / "gray.png")
    assert image.shape == (4, 4, 3)
    for channel in range(3):
        np.testing.assert_array_equal(image[..., channel], gray)


def test_square_image_at_672_gives_48x48_grid():
    """
    A square image resized to 672 px gives a 48 x 48 patch grid
    (672 / 14), the setting of the paper's main results.
    """
    image = np.zeros((900, 900, 3), dtype=np.uint8)
    tensor, grid = prepare(image, make_transform(672), patch_size=14)
    assert tensor.shape == (3, 672, 672)
    assert grid == (48, 48)


@pytest.mark.parametrize(
    "size, shape, grid",
    [
        ((400, 610), (3, 448, 672), (32, 48)),  # 448 x 683 after resize
        ((610, 400), (3, 672, 448), (48, 32)),  # 683 x 448 after resize
    ],
)
def test_smaller_edge_is_resized_and_crop_is_multiple_of_patch(
    size, shape, grid
):
    """
    In a non-square image, the smaller edge goes to the resolution (448) and
    the larger one (683) is cropped down to a multiple of 14 (672).

    Runs twice, wide and tall, so that the crop of the width and the crop
    of the height are both checked. Matters for MVTec AD 2, whose images
    are not square.
    """
    image = np.zeros((*size, 3), dtype=np.uint8)
    tensor, tensor_grid = prepare(image, make_transform(448), patch_size=14)
    assert tensor.shape == shape
    assert tensor_grid == grid


def test_transform_applies_imagenet_normalization():
    """
    A black image (pixel 0) comes out as -mean / std in each channel, the
    result of the ImageNet normalization that DINOv2 was trained with.
    """
    image = np.zeros((28, 28, 3), dtype=np.uint8)
    tensor, _ = prepare(image, make_transform(28), patch_size=14)
    expected = -torch.tensor(IMAGENET_MEAN) / torch.tensor(IMAGENET_STD)
    assert torch.allclose(tensor[:, 0, 0], expected)


def test_transform_resizes_with_bicubic_interpolation():
    """
    The resize is bicubic, as in the official code.

    The image has a step from 64 to 192. Bicubic interpolation overshoots
    at a step (values below 64 and above 192 appear), while bilinear never
    leaves the range. The test undoes the normalization of the red channel
    and looks for the overshoot.
    """
    # Bicubic overshoots at a step edge; bilinear stays within [64, 192]
    image = np.full((16, 16, 3), 64, dtype=np.uint8)
    image[:, 8:] = 192
    tensor, _ = prepare(image, make_transform(56), patch_size=14)
    red = tensor[0] * IMAGENET_STD[0] + IMAGENET_MEAN[0]
    assert red.min() < 64 / 255 - 1e-3
    assert red.max() > 192 / 255 + 1e-3


def test_rotation_by_zero_keeps_image():
    """
    Rotating by 0 degrees returns the same pixels.

    The first of the 8 rotations of a reference is 0 degrees, so that view
    must be the original image.
    """
    image = np.random.default_rng(0).integers(0, 256, (64, 64, 3))
    image = image.astype(np.uint8)
    np.testing.assert_array_equal(rotate(image, 0), image)


def test_positive_rotation_is_counterclockwise():
    """
    A positive angle rotates counterclockwise: a white blob to the right of
    the center ends up above it after 90 degrees.

    The tolerance of 1.5 px absorbs the half-pixel offset of the rotation
    center.
    """
    image = np.zeros((65, 65, 3), dtype=np.uint8)
    image[30:35, 50:55] = 255  # blob to the right of the center
    rows, cols = np.nonzero(rotate(image, 90)[..., 0] > 128)
    assert rows.mean() == pytest.approx(13, abs=1.5)  # now above the center
    assert cols.mean() == pytest.approx(32, abs=1.5)


def test_rotation_mirrors_the_border():
    """
    The corners uncovered by a 45-degree rotation are filled by mirroring
    the image, not with black.

    Every pixel of the input is at least 100. A black border would bring
    zeros into the corners, which DINOv2 would see as part of the object.
    """
    # A constant (black) border would bring zeros into the corners
    image = np.random.default_rng(0).integers(100, 256, (64, 64, 3))
    rotated = rotate(image.astype(np.uint8), 45)
    assert rotated.min() >= 100


class FakeBackbone(torch.nn.Module):
    """
    Stands in for DINOv2: each patch token is the patch's mean color.

    Has what extract_features uses from the real model: patch_size, a
    parameter (to find the device) and get_intermediate_layers.
    """

    patch_size = 14

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def get_intermediate_layers(self, batch):
        tokens = torch.nn.functional.avg_pool2d(batch, self.patch_size)
        return (tokens.flatten(2).transpose(1, 2),)


@pytest.mark.parametrize("height, width", [
    (900, 900), (1900, 1400), (1400, 1900), (101, 257), (257, 101),
    (673, 1000), (56, 2000), (700, 729),
])
def test_patch_grid_from_the_size_equals_the_grid_of_prepare(height, width):
    """
    The grid computed from the image size alone, which serving checks
    before running the model, is the grid of the resized and cropped
    tensor, for square, portrait, landscape and odd sizes. At 700 x 729 the
    longer edge becomes 699.84 px: truncated, 49 patches; rounded, 50.
    """
    resolution, patch_size = 672, 14
    image = np.zeros((height, width, 3), np.uint8)
    _, grid = prepare(image, make_transform(resolution), patch_size)
    assert patch_grid(height, width, resolution, patch_size) == grid


def test_extract_features_keeps_image_order_across_batches():
    """
    Features come back in the order of the input images, with the right
    shape and grid, when the images are split in batches.

    Five flat images of different gray levels go through in batches of 2
    (2 + 2 + 1). With the fake backbone, the feature of image i must be its
    own gray level: a swap between batches would mix scores of different
    images.
    """
    levels = [0, 50, 100, 150, 200]
    images = [np.full((28, 42, 3), v, dtype=np.uint8) for v in levels]
    features, grid = extract_features(
        FakeBackbone(), images, resolution=28, batch_size=2
    )
    assert grid == (2, 3)
    assert features.shape == (5, 6, 3)
    red = features[:, :, 0] * IMAGENET_STD[0] + IMAGENET_MEAN[0]
    expected = torch.tensor(levels) / 255
    assert torch.allclose(red, expected[:, None].expand(5, 6), atol=1e-5)


def synthetic_features(grid, object_patches, sign=1.0, weak_patches=None):
    """
    Features whose first PCA component separates object from background.
    Weak patches sit between the two, below the mask threshold.

    Helper of the mask tests: dimension 0 is +40 on the object and -40 on
    the background (times `sign`), plus a little noise in all dimensions.
    """
    rng = np.random.default_rng(0)
    features = rng.normal(scale=0.1, size=(grid[0] * grid[1], 32))
    values = np.where(object_patches.ravel(), 40.0, -40.0)
    if weak_patches is not None:
        values[weak_patches.ravel()] = -5.0
    features[:, 0] += sign * values
    return features


def centered_square(grid, half_width):
    """
    Boolean grid with a square around the center of a 20 x 20 grid.
    half_width 6 gives rows and columns 4 to 15.
    """
    rows, cols = np.indices(grid)
    return (abs(rows - 9.5) < half_width) & (abs(cols - 9.5) < half_width)


# The sign of a PCA component is arbitrary: both must give the same mask
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_background_mask_is_the_object_dilated_by_one_patch(sign):
    """
    The mask is the object plus a ring of one patch around it, whichever
    sign the PCA component comes out with.

    Runs with the features as they are and negated. PCA may return the
    object as the positive or the negative side; the code assumes the
    object is centered and flips the sign when the center looks like
    background. The exact comparison also checks the 3 x 3 dilation.
    """
    grid = (20, 20)
    square = centered_square(grid, 6)  # rows and columns 4 to 15
    mask = background_mask(synthetic_features(grid, square, sign), grid)
    expected = centered_square(grid, 7)  # rows and columns 3 to 16
    np.testing.assert_array_equal(mask.reshape(grid), expected)


def test_background_mask_fills_small_holes():
    """
    A 3 x 3 hole inside the object is filled, so the whole object stays in
    the foreground.

    Checks the dilation followed by the morphological closing: a defect in
    the middle of a part must not be thrown away as background.
    """
    grid = (20, 20)
    square = centered_square(grid, 6)
    with_hole = square & ~centered_square(grid, 1.6)  # 3 x 3 hole
    mask = background_mask(synthetic_features(grid, with_hole), grid)
    assert mask.reshape(grid)[square].all()


def test_background_mask_drops_patches_below_the_threshold():
    """
    Patches only slightly on the object side of the component stay out of
    the mask: the threshold is 10, not 0.

    Three patches in a corner get a component value of about +6, between
    the background (-29) and the object (+51). They are far from the
    object, so the dilation cannot reach them.
    """
    # Centered first component: object +51, background -29, weak +6 (< 10)
    grid = (20, 20)
    square = centered_square(grid, 6)
    weak = np.zeros(grid, dtype=bool)
    weak[0, :3] = True
    features = synthetic_features(grid, square, weak_patches=weak)
    mask = background_mask(features, grid).reshape(grid)
    assert mask[square].all()
    assert not mask[weak].any()
