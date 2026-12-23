"""Tests for data_gen/degrade.py (Bangla plan Step 5)."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from data_gen import degrade as d  # noqa: E402

EFFECTS = [d.low_resolution, d.blur, d.glare, d.jpeg, d.lighting, d.noise, d.fade,
           d.color_cast, d.sharpen, d.scratches]


def text_strip(gray: bool = False) -> np.ndarray:
    """A light strip with dark 'text' bars on it, like a rendered line."""
    img = np.full((48, 320, 3), (243, 238, 220), np.uint8)
    for x in range(20, 300, 24):
        img[12:36, x:x + 12] = 25
    return img[..., 0].copy() if gray else img


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


@pytest.mark.parametrize("effect", EFFECTS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("gray", [False, True], ids=["rgb", "gray"])
def test_effect_keeps_shape_and_dtype(effect, gray):
    img = text_strip(gray)
    out = effect(img, rng=rng())
    assert out.shape == img.shape
    assert out.dtype == np.uint8


@pytest.mark.parametrize("effect", EFFECTS, ids=lambda f: f.__name__)
def test_same_seed_same_image(effect):
    img = text_strip()
    assert np.array_equal(effect(img, rng=rng(5)), effect(img, rng=rng(5)))


@pytest.mark.parametrize("effect", EFFECTS, ids=lambda f: f.__name__)
def test_effect_changes_image_and_leaves_input_alone(effect):
    img = text_strip()
    before = img.copy()
    out = effect(img, rng=rng(1))
    assert np.array_equal(img, before)
    assert not np.array_equal(out, img)


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        d.blur(np.zeros((10, 10, 3), np.float32))
    with pytest.raises(ValueError):
        d.blur(np.zeros((10, 10, 4), np.uint8))


def test_low_resolution_no_change_if_text_already_small():
    img = text_strip()
    out = d.low_resolution(img, (12, 20), text_px=10, rng=rng())
    assert np.array_equal(out, img)


def test_low_resolution_loses_detail():
    img = text_strip()
    out = d.low_resolution(img, (10, 10), text_px=40, rng=rng())
    assert np.abs(out.astype(int) - img).mean() > 1


def test_blur_keeps_average_brightness():
    img = text_strip()
    out = d.blur(img, rng=rng())
    assert abs(out.mean() - img.mean()) < 3


def test_glare_never_darkens():
    img = text_strip()
    out = d.glare(img, rng=rng())
    assert (out.astype(int) >= img.astype(int) - 1).all()


def test_fade_lightens_ink_keeps_paper():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, 5:] = 255
    out = d.fade(img, ink=(0.6, 0.6), tint=(0, 0), rng=rng())
    assert out[0, 0, 0] == round(255 * 0.4)
    assert (out[:, 5:] == 255).all()


def test_fade_tint_is_yellow():
    img = np.full((10, 10, 3), 255, np.uint8)
    r, g, b = d.fade(img, tint=(0.2, 0.2), rng=rng())[0, 0]
    assert r > g > b


def test_lighting_gamma_darkens():
    img = np.full((10, 10, 3), 128, np.uint8)
    out = d.lighting(img, brightness=(1, 1), shadow_prob=0, gamma=(2, 2), rng=rng())
    assert out.mean() < 128


def test_jpeg_quality_100_is_close():
    img = text_strip()
    out = d.jpeg(img, quality=(100, 100), rng=rng())
    assert np.abs(out.astype(int) - img).mean() < 2


def test_clean_level_is_unchanged():
    img = text_strip()
    assert d.damage_plan("clean", rng()) == []
    assert np.array_equal(d.random_damage(img, "clean", rng=rng()), img)


@pytest.mark.parametrize("level", ["light", "medium", "heavy"])
def test_plan_count_and_order(level):
    lo, hi = d.LEVELS[level]["count"]
    r = rng()
    for _ in range(200):
        plan = d.damage_plan(level, r)
        assert lo <= len(plan) <= hi
        assert len(set(plan)) == len(plan)
        assert plan == sorted(plan, key=d.EFFECT_ORDER.index)


@pytest.mark.parametrize("level", ["light", "medium", "heavy"])
def test_random_damage_works(level):
    img = text_strip()
    out = d.random_damage(img, level, rng=rng(2))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out, d.random_damage(img, level, rng=rng(2)))


def test_heavy_is_worse_than_light_on_average():
    img = text_strip()
    r = rng(4)
    diff = {lv: np.mean([np.abs(d.random_damage(img, lv, rng=r).astype(int) - img).mean()
                         for _ in range(40)])
            for lv in ("light", "heavy")}
    assert diff["heavy"] > diff["light"]


def test_every_level_has_settings_for_every_effect():
    for level, cfg in d.LEVELS.items():
        if level != "clean":
            assert set(cfg) - {"count", "always"} == set(d.EFFECTS)


def test_unknown_level_rejected():
    with pytest.raises(ValueError):
        d.random_damage(text_strip(), "extreme")
    with pytest.raises(ValueError):
        d.apply_effects(text_strip(), ["blur"], "clean")


def test_blur_scales_with_text_height():
    img = text_strip()
    small = d.blur(img, (5, 5), (2, 2), text_px=16, rng=rng(3))
    large = d.blur(img, (5, 5), (2, 2), text_px=64, rng=rng(3))
    assert np.abs(large.astype(int) - img).mean() > np.abs(small.astype(int) - img).mean()


@pytest.mark.parametrize("level", ["clean", "light", "medium", "heavy"])
def test_always_effects_are_in_every_plan(level):
    r = rng()
    for _ in range(100):
        assert set(d.LEVELS[level]["always"]) <= set(d.damage_plan(level, r))


def test_pick_level_follows_mix():
    r = rng()
    picks = [d.pick_level(r) for _ in range(4000)]
    for level, share in d.LEVEL_MIX.items():
        assert abs(picks.count(level) / 4000 - share) < 0.03
    assert d.pick_level(r, {"heavy": 1.0}) == "heavy"


def test_color_cast_gray_unchanged():
    img = text_strip(gray=True)
    assert np.array_equal(d.color_cast(img, rng=rng()), img)


def test_sharpen_adds_halo():
    img = text_strip()
    out = d.sharpen(img, amount=(1.5, 1.5), rng=rng())
    assert out.max() >= img.max() and out.min() <= img.min()


# ---------------------------------------------------------------- perspective_scene (Execution Plan Step 12)

def _marked_card() -> np.ndarray:
    """Gray card with a red top-left patch and a blue top-right patch, to check corner order."""
    card = np.full((101, 160, 3), 128, np.uint8)
    card[:20, :20] = (255, 0, 0)
    card[:20, -20:] = (0, 0, 255)
    return card


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


@pytest.mark.parametrize("seed", range(8))
def test_perspective_scene_corners_in_card_order(seed):
    bg = np.zeros((300, 400, 3), np.uint8)
    scene, corners = d.perspective_scene(_marked_card(), bg, rng=np.random.default_rng(seed))
    assert scene.shape == bg.shape and scene.dtype == np.uint8
    assert corners.shape == (4, 2)
    assert (corners >= 0).all() and (corners[:, 0] <= 399).all() and (corners[:, 1] <= 299).all()
    # clockwise in image coordinates (y down) = not mirrored
    assert _signed_area(corners) > 0
    # the pixel just inside corner 0 is red (card top-left), inside corner 1 is blue (top-right)
    center = corners.mean(axis=0)
    for k, color in [(0, (255, 0, 0)), (1, (0, 0, 255))]:
        x, y = (corners[k] + 0.08 * (center - corners[k])).round().astype(int)
        assert tuple(int(v) for v in scene[y, x]) == pytest.approx(color, abs=40)


def test_perspective_scene_is_repeatable_and_keeps_background():
    bg = np.full((240, 320, 3), 7, np.uint8)
    a = d.perspective_scene(_marked_card(), bg, rng=np.random.default_rng(3))
    b = d.perspective_scene(_marked_card(), bg, rng=np.random.default_rng(3))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert (a[0] == 7).all(axis=2).any()  # some background is still visible
