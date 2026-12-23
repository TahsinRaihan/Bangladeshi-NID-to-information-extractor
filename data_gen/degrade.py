"""Damage effects that make synthetic images look like real phone photos.

Shared by generate_cards.py (Execution Plan Step 12) and generate_ocr_strips.py
(Bangla plan Step 6).

Images are uint8 numpy arrays: RGB (H x W x 3, as from Pillow) or gray (H x W).
Every effect returns a new array with the same shape and dtype.
Every effect takes rng (numpy Generator), so the same seed gives the same image.
Written with OpenCV + numpy only, so results don't change with albumentations versions.

Most important first for text lines: low resolution, blur, glare/lamination haze,
JPEG, uneven light/shadow, noise, fading. About 10% of samples stay clean (LEVEL_MIX).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

Range = tuple[float, float]


def _rng(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def _check(img: np.ndarray) -> None:
    if img.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {img.dtype}")
    if not (img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 3)):
        raise ValueError(f"image must be H x W or H x W x 3, got shape {img.shape}")


def _to_uint8(f: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def _per_pixel(field: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Make an H x W field broadcast against img (gray or RGB)."""
    return field if img.ndim == 2 else field[..., None]


def low_resolution(img: np.ndarray, text_height_px: Range = (12, 20), *,
                   text_px: int | None = None,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Shrink so the text is 12-20 px tall, then scale back up to the old size.

    text_px: how tall the text is now. Default: 3/4 of the image height (a text strip
    with some padding). If the text is already that small, nothing changes.
    """
    _check(img)
    rng = _rng(rng)
    h, w = img.shape[:2]
    text_px = text_px or max(1, round(h * 0.75))
    scale = rng.uniform(*text_height_px) / text_px
    if scale >= 1:
        return img.copy()
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    back = int(rng.choice([cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    return cv2.resize(small, (w, h), interpolation=back)


def _motion_kernel(size: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((size, size), np.float32)
    k[size // 2, :] = 1
    turn = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, turn, (size, size))
    return k / k.sum()


def _disk_kernel(radius: float) -> np.ndarray:
    half = math.ceil(radius)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    k = np.clip(radius + 0.5 - np.sqrt(xx ** 2 + yy ** 2), 0, 1).astype(np.float32)
    return k / k.sum()


BLUR_TEXT_PX = 32  # text height the blur sizes are meant for


def blur(img: np.ndarray, motion_kernel: tuple[int, int] = (3, 9),
         defocus_radius: Range = (1, 3), *, text_px: int | None = None,
         rng: np.random.Generator | None = None) -> np.ndarray:
    """Motion blur (kernel 3-9 px, any direction) or defocus (radius 1-3 px), 50/50.

    The sizes are for text about 32 px tall. If text_px is given, they grow or shrink
    with it, so small and large text get the same amount of blur relative to their size.
    """
    _check(img)
    rng = _rng(rng)
    scale = text_px / BLUR_TEXT_PX if text_px else 1.0
    if rng.random() < 0.5:
        size = max(3, round(rng.uniform(motion_kernel[0], motion_kernel[1]) * scale)) | 1  # odd
        kernel = _motion_kernel(size, rng.uniform(0, 180))
    else:
        kernel = _disk_kernel(max(0.5, rng.uniform(*defocus_radius) * scale))
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)


def glare(img: np.ndarray, haze: Range = (0.05, 0.3), spots: tuple[int, int] = (0, 3),
          spot_strength: Range = (0.3, 0.8), *,
          rng: np.random.Generator | None = None) -> np.ndarray:
    """A milky low-contrast lamination layer, plus 0-3 soft white spots or streaks."""
    _check(img)
    rng = _rng(rng)
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    a = rng.uniform(*haze)
    f = f * (1 - a) + 255 * a

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shine = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(spots[0], spots[1] + 1))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        long_r = max(2.0, w * rng.uniform(0.05, 0.4))
        short_r = max(2.0, h * rng.uniform(0.15, 0.8))
        t = rng.uniform(-0.6, 0.6)  # tilt in radians
        dx, dy = xx - cx, yy - cy
        u = dx * math.cos(t) + dy * math.sin(t)
        v = -dx * math.sin(t) + dy * math.cos(t)
        spot = rng.uniform(*spot_strength) * np.exp(-((u / long_r) ** 2 + (v / short_r) ** 2))
        shine = np.maximum(shine, spot)
    f = f + (255 - f) * _per_pixel(shine, f)
    return _to_uint8(f)


def jpeg(img: np.ndarray, quality: tuple[int, int] = (30, 90), *,
         rng: np.random.Generator | None = None) -> np.ndarray:
    """Save as JPEG at a random quality and load it back."""
    _check(img)
    rng = _rng(rng)
    q = int(rng.integers(quality[0], quality[1] + 1))
    bgr = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    if img.ndim == 2:
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def lighting(img: np.ndarray, brightness: Range = (0.6, 1.15), shadow_prob: float = 0.5,
             shadow_strength: Range = (0.5, 0.85), gamma: Range = (1.0, 1.8), *,
             rng: np.random.Generator | None = None) -> np.ndarray:
    """Uneven brightness across the image, a soft shadow edge, and low-light gamma.

    shadow_strength is how much light stays inside the shadow (0.5 = half).
    gamma > 1 darkens the mid tones, like a dim room.
    """
    _check(img)
    rng = _rng(rng)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Brightness goes smoothly from b1 to b2 in a random direction.
    t = rng.uniform(0, 2 * math.pi)
    proj = xx * math.cos(t) + yy * math.sin(t)
    proj = (proj - proj.min()) / max(float(np.ptp(proj)), 1e-6)
    b1, b2 = rng.uniform(*brightness), rng.uniform(*brightness)
    field = b1 + (b2 - b1) * proj

    # A shadow: one side of a random line is darker, with a blurred edge.
    if rng.random() < shadow_prob:
        s = rng.uniform(0, 2 * math.pi)
        px, py = rng.uniform(0, w), rng.uniform(0, h)
        side = ((xx - px) * math.cos(s) + (yy - py) * math.sin(s)) > 0
        soft = max(1.0, 0.08 * max(h, w))
        side = cv2.GaussianBlur(side.astype(np.float32), (0, 0), soft)
        field = field * (1 - (1 - rng.uniform(*shadow_strength)) * side)

    f = img.astype(np.float32) / 255 * _per_pixel(field, img)
    f = np.clip(f, 0, 1) ** rng.uniform(*gamma)
    return _to_uint8(f * 255)


def noise(img: np.ndarray, sigma: Range = (2, 12), color_prob: float = 0.3, *,
          rng: np.random.Generator | None = None) -> np.ndarray:
    """Gaussian sensor grain. Usually the same in all channels; sometimes colored."""
    _check(img)
    rng = _rng(rng)
    sd = rng.uniform(*sigma)
    if img.ndim == 3 and rng.random() < color_prob:
        grain = rng.normal(0, sd, img.shape)
    else:
        grain = _per_pixel(rng.normal(0, sd, img.shape[:2]), img)
    return _to_uint8(img.astype(np.float32) + grain)


def fade(img: np.ndarray, ink: Range = (0.55, 0.85), tint: Range = (0.0, 0.15), *,
         rng: np.random.Generator | None = None) -> np.ndarray:
    """Lower ink contrast and add a yellow tint (old cards).

    ink: how much of the ink darkness is left (1 = no fading). White paper stays white.
    tint: how much blue is taken out (yellowing). Gray images get no tint.
    """
    _check(img)
    rng = _rng(rng)
    f = img.astype(np.float32)
    f = 255 - (255 - f) * rng.uniform(*ink)
    if img.ndim == 3:
        y = rng.uniform(*tint)
        f = f * np.array([1.0, 1 - 0.35 * y, 1 - y], np.float32)
    return _to_uint8(f)


def color_cast(img: np.ndarray, strength: Range = (0.03, 0.15), *,
               rng: np.random.Generator | None = None) -> np.ndarray:
    """Wrong white balance: warm (bulb), cool (daylight/shade) or green (tube light).

    Gray images are returned unchanged.
    """
    _check(img)
    rng = _rng(rng)
    if img.ndim == 2:
        return img.copy()
    s = rng.uniform(*strength)
    direction = {
        "warm": (1.0, 0.3, -1.0),
        "cool": (-0.8, 0.0, 1.0),
        "green": (-0.5, 1.0, -0.5),
    }[str(rng.choice(["warm", "cool", "green"]))]
    gains = 1 + s * np.array(direction, np.float32)
    return _to_uint8(img.astype(np.float32) * gains)


def sharpen(img: np.ndarray, amount: Range = (0.5, 1.5), radius: Range = (0.8, 2.0), *,
            rng: np.random.Generator | None = None) -> np.ndarray:
    """Phone over-sharpening (unsharp mask): bright halos around dark letters."""
    _check(img)
    rng = _rng(rng)
    f = img.astype(np.float32)
    soft = cv2.GaussianBlur(f, (0, 0), rng.uniform(*radius))
    return _to_uint8(f + rng.uniform(*amount) * (f - soft))


def scratches(img: np.ndarray, lines: tuple[int, int] = (1, 5), smudges: tuple[int, int] = (0, 2),
              strength: Range = (0.15, 0.4), *,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Thin scratches on the lamination (mostly light, some dark) and greasy smudges.

    A smudge is a soft patch where the image is blurred and a bit milky (finger print).
    """
    _check(img)
    rng = _rng(rng)
    h, w = img.shape[:2]
    f = img.astype(np.float32)

    for _ in range(int(rng.integers(smudges[0], smudges[1] + 1))):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rx, ry = max(2.0, w * rng.uniform(0.05, 0.25)), max(2.0, h * rng.uniform(0.3, 1.0))
        mask = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)) * rng.uniform(0.5, 1.0)
        smeared = cv2.GaussianBlur(f, (0, 0), max(1.0, h * 0.04)) * 0.85 + 255 * 0.15
        m = _per_pixel(mask, f)
        f = f * (1 - m) + smeared * m

    for _ in range(int(rng.integers(lines[0], lines[1] + 1))):
        mask = np.zeros((h, w), np.float32)
        p1 = (int(rng.uniform(-0.2, 1.2) * w), int(rng.uniform(-0.2, 1.2) * h))
        p2 = (int(rng.uniform(-0.2, 1.2) * w), int(rng.uniform(-0.2, 1.2) * h))
        cv2.line(mask, p1, p2, 1.0, int(rng.integers(1, 3)), cv2.LINE_AA)
        m = _per_pixel(mask * rng.uniform(*strength), f)
        target = 255.0 if rng.random() < 0.75 else 40.0
        f = f * (1 - m) + target * m
    return _to_uint8(f)


def perspective_scene(card: np.ndarray, background: np.ndarray, *, max_tilt_deg: float = 35.0,
                      scale: Range = (0.3, 0.9),
                      rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Paste a flat card on a background with tilt (<=35 deg), any rotation, scale 30-90%.

    The card is tilted in 3D around a random axis and seen through a pinhole camera, then
    turned by any angle in the image plane (upside-down and sideways cards happen).
    scale: the card's long side as a share of the background's short side.

    Returns (scene image, 4 corners in CARD order: top-left, top-right, bottom-right,
    bottom-left of the card itself, whatever way up it lies). Execution Plan Step 12.
    """
    _check(card)
    _check(background)
    if card.ndim != background.ndim:
        raise ValueError("card and background must both be gray or both be RGB")
    rng = _rng(rng)
    bh, bw = background.shape[:2]
    h, w = card.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)

    # card in 3D, centered, long side = s
    s = rng.uniform(*scale) * min(bh, bw)
    pts = (src - [(w - 1) / 2, (h - 1) / 2]) * (s / max(w, h))
    tilt = math.radians(rng.uniform(0, max_tilt_deg))
    axis = rng.uniform(0, 2 * math.pi)
    ax, ay = math.cos(axis), math.sin(axis)
    # rotate (x, y, 0) by `tilt` around the in-plane axis (ax, ay, 0) (Rodrigues formula)
    d = pts[:, 0] * ax + pts[:, 1] * ay                      # part along the axis
    px, py = pts[:, 0] - d * ax, pts[:, 1] - d * ay          # part across the axis
    x3 = d * ax + px * math.cos(tilt)
    y3 = d * ay + py * math.cos(tilt)
    z3 = (ax * pts[:, 1] - ay * pts[:, 0]) * math.sin(tilt)
    focal = s * rng.uniform(1.0, 2.0)                        # phone-like field of view
    proj = np.stack([x3, y3], axis=1) * (focal / (focal + z3))[:, None]

    # any in-plane rotation, then shrink if needed and place fully inside the background
    turn = rng.uniform(0, 2 * math.pi)
    c, sn = math.cos(turn), math.sin(turn)
    proj = proj @ np.array([[c, sn], [-sn, c]])
    span = proj.max(axis=0) - proj.min(axis=0)
    fit = min(1.0, 0.96 * bw / span[0], 0.96 * bh / span[1])
    proj *= fit
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    margin_x, margin_y = bw - 1 - (hi[0] - lo[0]), bh - 1 - (hi[1] - lo[1])
    dst = proj - lo + [rng.uniform(0, margin_x), rng.uniform(0, margin_y)]
    dst = dst.astype(np.float32)

    homography = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
    warped = cv2.warpPerspective(card, homography, (bw, bh), flags=cv2.INTER_AREA
                                 if fit * s < max(w, h) else cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), homography, (bw, bh))
    alpha = _per_pixel(mask.astype(np.float32) / 255.0, background)
    scene = background.astype(np.float32) * (1 - alpha) + warped.astype(np.float32) * alpha
    return _to_uint8(scene), dst


EFFECTS = {
    "fade": fade, "scratches": scratches, "lighting": lighting, "glare": glare,
    "color_cast": color_cast, "blur": blur, "low_resolution": low_resolution,
    "noise": noise, "sharpen": sharpen, "jpeg": jpeg,
}

# Order they are applied in: the card first (fade, scratches), then the room (light, glare,
# light color), then the camera (blur, resolution, sensor noise, phone sharpening),
# then saving the file (JPEG).
EFFECT_ORDER = list(EFFECTS)

# How often each effect is picked (the most important ones for text lines are higher).
EFFECT_WEIGHTS = {
    "fade": 1, "scratches": 1, "lighting": 2, "glare": 2, "color_cast": 2,
    "blur": 3, "low_resolution": 3, "noise": 2, "sharpen": 1, "jpeg": 3,
}

# Per level: how many effects (min, max), which effects are always used, and how strong
# each one is. Every photo sent from a phone is compressed, so medium and heavy always
# get JPEG; heavy is also always low resolution.
LEVELS: dict[str, dict] = {
    "clean": {"count": (0, 0), "always": []},
    "light": {
        "count": (1, 3), "always": [],
        "fade": {"ink": (0.7, 0.95), "tint": (0.0, 0.1)},
        "scratches": {"lines": (0, 2), "smudges": (0, 1), "strength": (0.1, 0.25)},
        "lighting": {"brightness": (0.75, 1.1), "shadow_prob": 0.3,
                     "shadow_strength": (0.7, 0.9), "gamma": (1.0, 1.4)},
        "glare": {"haze": (0.05, 0.18), "spots": (0, 1), "spot_strength": (0.25, 0.55)},
        "color_cast": {"strength": (0.02, 0.08)},
        "blur": {"motion_kernel": (3, 5), "defocus_radius": (1.0, 1.8)},
        "low_resolution": {"text_height_px": (14, 22)},
        "noise": {"sigma": (3, 8)},
        "sharpen": {"amount": (0.3, 0.8), "radius": (0.8, 1.5)},
        "jpeg": {"quality": (50, 90)},
    },
    "medium": {
        "count": (3, 4), "always": ["jpeg"],
        "fade": {"ink": (0.55, 0.85), "tint": (0.0, 0.15)},
        "scratches": {"lines": (1, 3), "smudges": (0, 1), "strength": (0.15, 0.35)},
        "lighting": {"brightness": (0.55, 1.1), "shadow_prob": 0.5,
                     "shadow_strength": (0.55, 0.85), "gamma": (1.0, 1.7)},
        "glare": {"haze": (0.08, 0.28), "spots": (0, 2), "spot_strength": (0.35, 0.75)},
        "color_cast": {"strength": (0.05, 0.14)},
        "blur": {"motion_kernel": (3, 7), "defocus_radius": (1.2, 2.5)},
        "low_resolution": {"text_height_px": (11, 17)},
        "noise": {"sigma": (5, 14)},
        "sharpen": {"amount": (0.5, 1.2), "radius": (0.8, 1.8)},
        "jpeg": {"quality": (30, 70)},
    },
    "heavy": {
        "count": (4, 6), "always": ["low_resolution", "jpeg"],
        "fade": {"ink": (0.4, 0.75), "tint": (0.05, 0.22)},
        "scratches": {"lines": (2, 6), "smudges": (0, 2), "strength": (0.2, 0.45)},
        "lighting": {"brightness": (0.4, 1.1), "shadow_prob": 0.7,
                     "shadow_strength": (0.45, 0.75), "gamma": (1.2, 2.2)},
        "glare": {"haze": (0.15, 0.4), "spots": (1, 3), "spot_strength": (0.5, 0.9)},
        "color_cast": {"strength": (0.1, 0.22)},
        "blur": {"motion_kernel": (5, 11), "defocus_radius": (2.0, 3.5)},
        "low_resolution": {"text_height_px": (9, 14)},
        "noise": {"sigma": (10, 24)},
        "sharpen": {"amount": (0.8, 1.8), "radius": (1.0, 2.2)},
        "jpeg": {"quality": (15, 45)},
    },
}

# Default share of each level in generated data (the generator can change it).
LEVEL_MIX = {"clean": 0.10, "light": 0.25, "medium": 0.40, "heavy": 0.25}


def pick_level(rng: np.random.Generator | None = None, mix: dict[str, float] | None = None) -> str:
    """Pick a damage level using LEVEL_MIX (or the given mix)."""
    rng = _rng(rng)
    mix = mix or LEVEL_MIX
    names = list(mix)
    p = np.array([mix[n] for n in names], np.float64)
    return str(rng.choice(names, p=p / p.sum()))


def damage_plan(level: str, rng: np.random.Generator | None = None) -> list[str]:
    """Pick which effects to use for one image, in the order they will be applied."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; use one of {list(LEVELS)}")
    rng = _rng(rng)
    lo, hi = LEVELS[level]["count"]
    picked = set(LEVELS[level]["always"])
    extra = int(rng.integers(lo, hi + 1)) - len(picked)
    others = [name for name in EFFECT_ORDER if name not in picked]
    if extra > 0:
        weights = np.array([EFFECT_WEIGHTS[name] for name in others], np.float64)
        picked |= set(rng.choice(others, size=extra, replace=False, p=weights / weights.sum()))
    return [name for name in EFFECT_ORDER if name in picked]


def apply_effects(img: np.ndarray, names: list[str], level: str, *,
                  text_px: int | None = None,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply the named effects with the strength of the given level."""
    _check(img)
    if level not in LEVELS or (level == "clean" and names):
        raise ValueError(f"level {level!r} can't apply effects {names}")
    rng = _rng(rng)
    out = img.copy()
    for name in names:
        kwargs = dict(LEVELS[level][name])
        if name in ("low_resolution", "blur"):
            kwargs["text_px"] = text_px
        out = EFFECTS[name](out, rng=rng, **kwargs)
    return out


def random_damage(img: np.ndarray, level: str, *, text_px: int | None = None,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply a random mix. level: 'clean' | 'light' | 'medium' | 'heavy'.

    clean: no change. light: 1-3 weak effects. medium: 3-4 (always JPEG).
    heavy: 4-6 strong (always low resolution + JPEG). See LEVELS.
    text_px: text height in the image (used by low_resolution and blur; see there).
    """
    rng = _rng(rng)
    return apply_effects(img, damage_plan(level, rng), level, text_px=text_px, rng=rng)
