import numpy as np

from tcc.features import background_mask, make_transform, prepare, rotate


def test_square_image_at_672_gives_48x48_grid():
    image = np.zeros((900, 900, 3), dtype=np.uint8)
    tensor, grid = prepare(image, make_transform(672), patch_size=14)
    assert tensor.shape == (3, 672, 672)
    assert grid == (48, 48)


def test_smaller_edge_is_resized_and_crop_is_multiple_of_patch():
    image = np.zeros((400, 610, 3), dtype=np.uint8)  # 448 x 683 after resize
    tensor, grid = prepare(image, make_transform(448), patch_size=14)
    assert tensor.shape == (3, 448, 672)
    assert grid == (32, 48)


def test_rotation_by_zero_keeps_image():
    image = np.random.default_rng(0).integers(0, 256, (64, 64, 3))
    image = image.astype(np.uint8)
    np.testing.assert_array_equal(rotate(image, 0), image)


def test_background_mask_keeps_centered_object():
    grid = (20, 20)
    rows, cols = np.indices(grid)
    center = (abs(rows - 9.5) < 6) & (abs(cols - 9.5) < 6)
    rng = np.random.default_rng(0)
    features = rng.normal(scale=0.1, size=(400, 32))
    features[:, 0] += np.where(center.ravel(), 40.0, -40.0)

    mask = background_mask(features, grid)
    assert mask.shape == (400,)
    assert mask[center.ravel()].all()  # object kept
    assert not mask[0]  # corner discarded
