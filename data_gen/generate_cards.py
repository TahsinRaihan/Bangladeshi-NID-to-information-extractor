"""Generate synthetic NID card images + YOLO labels (Execution Plan Step 12).

For each image:
  1. Pick a template (data_gen/templates/*.json + .png) and fill fields with fake data.
  2. Add fake portrait, scribble signature, and a REAL decodable PDF417 barcode.
  3. Save the flat card + field boxes      -> <out>/yolo_fields  (field model)
  4. Paste on a background with tilt/rotation -> <out>/yolo_card (card model, 4 corners)
  5. Damage (30% light / 50% medium / 20% heavy) via data_gen/degrade.py
  Also saves the true text per field -> <out>/cards/<split>/<stem>.json (for cut_yolo_crops.py).

Counts: 8,000 scenes + 8,000 flat cards (2,000 per class), plus 500 val each.

Templates:
  - Real templates (made from real cards at the office) need <variant>.png next to the JSON.
  - Templates with "test_only": true are MADE-UP layouts for smoke tests. They are used only
    with --test-cards, and then nothing else is used. Their output goes to data/synthetic_test
    by default so it can never mix with real training data.

Run in env-paddle (Bangla shaping, fonts, bijoy-unicode, zxing-cpp). Training is in env-yolo.

  python -m data_gen.generate_cards --test-cards --per-class 100 --val-per-class 10   # GPU day smoke
"""

from __future__ import annotations

from data_gen.text_render import enable_bangla_shaping

enable_bangla_shaping()  # must run before PIL.ImageFont is imported

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from data_gen.corpora.build_corpora import (  # noqa: E402
    _default_places, fake_address_bn, fake_blood_group, fake_dob, fake_issue_date, fake_name,
    fake_nid, to_bn_digits,
)
from data_gen.degrade import perspective_scene, pick_level, random_damage  # noqa: E402
from data_gen.generate_ocr_strips import FONTS_DIR, FontChoice, _font, find_fonts, pick_font  # noqa: E402
from nid.bangla_text import normalize  # noqa: E402
from nid.fields import CARD_CLASSES, FIELDS_BY_NAME  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "data_gen" / "templates"
OUT_DIR = REPO_ROOT / "data" / "synthetic"
TEST_OUT_DIR = REPO_ROOT / "data" / "synthetic_test"
CARD_SIZE = (1600, 1009)
CARD_CLASS_IDS = {c.value: i for i, c in enumerate(CARD_CLASSES)}

DAMAGE_MIX = {"light": 0.30, "medium": 0.50, "heavy": 0.20}
REFERENCE_DAY = date(2026, 12, 1)  # fixed, so the same seed gives the same cards every year
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
SCENE_SIZES = [(960, 1280), (1280, 960), (1080, 1440), (1440, 1080)]  # (h, w)
BOX_PAD = 4          # px around the ink of a text field
MIN_FONT_SHARE = 0.6  # shrink a too-long value down to 60% of its size before cutting words
LINE_SPACING = 1.35

# ---------------------------------------------------------------- templates


@dataclass
class Template:
    variant: str
    card_class: str
    fields: dict[str, dict]
    labels: list[dict] = field(default_factory=list)
    background: str = "#EEEEEE"
    test_only: bool = False
    image: np.ndarray | None = None  # real template picture (personal data erased)


def load_templates(templates_dir: Path, test_cards: bool) -> list[Template]:
    """Load the layouts. test_cards=True: only test_only layouts; False: only real ones."""
    out = []
    for path in sorted(templates_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if bool(raw.get("test_only")) != test_cards:
            continue
        name = path.name
        if raw.get("card_class") not in CARD_CLASS_IDS:
            raise ValueError(f"{name}: card_class {raw.get('card_class')!r} not in {list(CARD_CLASS_IDS)}")
        if list(raw.get("size", [])) != list(CARD_SIZE):
            raise ValueError(f"{name}: size must be {list(CARD_SIZE)}")
        for fname, spec in raw["fields"].items():
            if fname not in FIELDS_BY_NAME:
                raise ValueError(f"{name}: unknown field {fname!r} (see nid/fields.py)")
            x1, y1, x2, y2 = spec["box"]
            if not (0 <= x1 < x2 <= CARD_SIZE[0] and 0 <= y1 < y2 <= CARD_SIZE[1]):
                raise ValueError(f"{name}: box of {fname} is outside the card")
        image = None
        png = path.with_suffix(".png")
        if png.exists():
            image = np.asarray(Image.open(png).convert("RGB").resize(CARD_SIZE))
        elif not test_cards:
            raise FileNotFoundError(f"{png} missing: real templates need their picture (office only)")
        out.append(Template(raw["variant"], raw["card_class"], raw["fields"], raw.get("labels", []),
                            raw.get("background", "#EEEEEE"), bool(raw.get("test_only")), image))
    if not out:
        kind = "test (test_only)" if test_cards else "real (non-test)"
        hint = "" if test_cards else " Real templates are made at the office; for a smoke test use --test-cards."
        raise FileNotFoundError(f"no {kind} templates in {templates_dir}.{hint}")
    return out


# ---------------------------------------------------------------- fake values


def fake_card_values(card_type: str, rng: random.Random) -> dict[str, str]:
    """Made-up text for every field. Bangla values are normalized (= the training truth)."""
    gender = rng.choice("mf")
    name_bn, name_en = fake_name(gender, rng=rng)
    dob = fake_dob(rng, today=REFERENCE_DAY)
    issue = fake_issue_date(dob, card_type, rng, today=REFERENCE_DAY)
    nid = fake_nid(card_type, dob, rng)
    if card_type == "smart" and rng.random() < 0.5:
        nid = f"{nid[:3]} {nid[3:6]} {nid[6:]}"
    places = _default_places()
    values = {
        "name_bn": name_bn,
        "name_en": name_en.upper() if rng.random() < 0.5 else name_en,
        "father_bn": fake_name("m", rng=rng)[0],
        "mother_bn": fake_name("f", rng=rng)[0],
        "spouse_bn": fake_name("f" if gender == "m" else "m", rng=rng)[0],
        "dob": f"{dob.day:02d} {MONTHS[dob.month - 1]} {dob.year}",
        "nid_no": nid,
        "address_bn": fake_address_bn(places, rng),
        "blood_group": fake_blood_group(rng),
        "birth_place": rng.choice(sorted(places.districts.values()))[1],
        "issue_date": to_bn_digits(f"{issue.day:02d}/{issue.month:02d}/{issue.year}"),
    }
    bangla = [n for n, f in FIELDS_BY_NAME.items() if f.reader.value in ("bn", "bn_lines")]
    return {k: normalize(v) if k in bangla else v for k, v in values.items()}


# ---------------------------------------------------------------- drawing


@dataclass
class CardFonts:
    bangla: list[FontChoice]
    english: Path


def load_fonts(fonts_dir: Path = FONTS_DIR) -> CardFonts:
    bangla = find_fonts(fonts_dir)
    english = sorted(fonts_dir.glob("Arimo*"))
    if not bangla or not english:
        raise FileNotFoundError(f"need Bangla fonts and Arimo in {fonts_dir} (scripts/download_fonts.py)")
    return CardFonts(bangla, english[0])


def _hex(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


def _ink_box(mask: Image.Image, pad: int = BOX_PAD) -> list[int] | None:
    ys, xs = np.nonzero(np.asarray(mask))
    if len(xs) == 0:
        return None
    w, h = mask.size
    return [max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(w - 1, int(xs.max()) + pad), min(h - 1, int(ys.max()) + pad)]


def _wrap(text: str, font, width: float) -> list[str]:
    """Greedy word wrap by measured pixel width."""
    lines: list[str] = []
    for word in text.split(" "):
        if lines and font.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def layout_text(text: str, spec: dict, font_for, rng: random.Random) -> tuple[object, list[str]]:
    """Pick a font size and line breaks so the value fits its box.

    Shrinks the font first (down to MIN_FONT_SHARE). If it still does not fit, drops words
    from the end: the truth is always exactly what is drawn.
    """
    x1, y1, x2, y2 = spec["box"]
    width, height = x2 - x1, y2 - y1
    max_lines = int(spec.get("max_lines", 1))
    base = spec["size_px"] * rng.uniform(0.92, 1.08)
    size = base
    while True:
        font = font_for(max(8, round(size)))
        lines = _wrap(text, font, width)
        fits = len(lines) <= max_lines and all(font.getlength(ln) <= width for ln in lines) \
            and len(lines) * font.size * LINE_SPACING <= height * 1.15
        if fits or size < base * MIN_FONT_SHARE:
            break
        size *= 0.93
    while not fits and len(lines) > 0:
        lines = lines[:max_lines]
        if font.getlength(lines[-1]) > width:
            words = lines[-1].split(" ")
            lines[-1] = " ".join(words[:-1])
        lines = [ln for ln in lines if ln]
        fits = all(font.getlength(ln) <= width for ln in lines) and len(lines) <= max_lines
    return font, lines


def draw_lines(card: Image.Image, lines: list[str], font, spec: dict, color, convert=None) -> list[int] | None:
    """Draw left-aligned lines, vertically centered in the box. Return the ink box."""
    x1, y1, _, y2 = spec["box"]
    mask = Image.new("L", card.size, 0)
    draw = ImageDraw.Draw(mask)
    step = font.size * LINE_SPACING
    top = (y1 + y2) / 2 - step * len(lines) / 2
    for i, line in enumerate(lines):
        draw.text((x1, top + step * (i + 0.5)), convert(line) if convert else line,
                  font=font, fill=255, anchor="lm")
    card.paste(color, (0, 0, *card.size), mask)
    return _ink_box(mask)


def draw_portrait(card: Image.Image, box: list[int], rng: random.Random) -> list[int]:
    """A plain made-up silhouette (head + shoulders). Not a face."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    tile = Image.new("RGB", (w, h), tuple(rng.randint(185, 235) for _ in range(3)))
    draw = ImageDraw.Draw(tile)  # drawn on its own tile, so nothing spills out of the box
    tone = tuple(rng.randint(60, 140) for _ in range(3))
    cx = w / 2 + rng.uniform(-0.05, 0.05) * w
    draw.ellipse([cx - 0.22 * w, 0.15 * h, cx + 0.22 * w, 0.55 * h], fill=tone)
    draw.ellipse([cx - 0.48 * w, 0.62 * h, cx + 0.48 * w, 1.35 * h], fill=tone)
    card.paste(tile, (x1, y1))
    return [x1, y1, x2 - 1, y2 - 1]


def draw_signature(card: Image.Image, box: list[int], rng: random.Random) -> list[int] | None:
    """A random scribble inside the box."""
    x1, y1, x2, y2 = box
    mask = Image.new("L", card.size, 0)
    draw = ImageDraw.Draw(mask)
    w, h = x2 - x1, y2 - y1
    x, y = x1 + rng.uniform(0.05, 0.3) * w, y1 + rng.uniform(0.3, 0.7) * h
    points = [(x, y)]
    for _ in range(rng.randint(25, 60)):
        x = min(x2 - 5, max(x1 + 5, x + rng.uniform(-0.02, 0.06) * w))
        y = min(y2 - 5, max(y1 + 5, y + rng.uniform(-0.25, 0.25) * h))
        points.append((x, y))
    draw.line(points, fill=255, width=rng.randint(2, 5), joint="curve")
    card.paste(rng.choice([(20, 20, 30), (20, 30, 110)]), (0, 0, *card.size), mask)
    return _ink_box(mask)


def draw_barcode(card: Image.Image, box: list[int], payload: str) -> list[int]:
    """A real PDF417 with a made-up payload, scaled to fit the box (left-aligned)."""
    import zxingcpp  # env-paddle (requirements/env-paddle.txt)

    code = np.asarray(zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.PDF417).to_image(scale=1))
    x1, y1, x2, y2 = box
    k = min((x2 - x1) / code.shape[1], (y2 - y1) / code.shape[0])
    size = (max(1, int(code.shape[1] * k)), max(1, int(code.shape[0] * k)))
    img = Image.fromarray(code).resize(size, Image.NEAREST).convert("RGB")
    top = y1 + ((y2 - y1) - size[1]) // 2
    card.paste(img, (x1, top))
    return [x1, top, x1 + size[0] - 1, top + size[1] - 1]


def plain_background(color: str, rng: np.random.Generator) -> np.ndarray:
    """Made-up card background: flat color, faint wave lines, light grain."""
    w, h = CARD_SIZE
    img = np.empty((h, w, 3), np.float32)
    img[:] = _hex(color)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(rng.integers(2, 5)):
        period, phase, amp = rng.uniform(60, 220), rng.uniform(0, 6.3), rng.uniform(5, 30)
        wave = np.abs(np.sin((yy + amp * np.sin(xx / period + phase)) / rng.uniform(8, 25)))
        img -= (wave > 0.97)[..., None] * rng.uniform(6, 16)
    img += rng.normal(0, 2.5, (h, w, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def scene_background(rng: np.random.Generator) -> np.ndarray:
    """A made-up table/desk: gradient color, maybe wood-like stripes, a few objects, grain."""
    h, w = SCENE_SIZES[rng.integers(len(SCENE_SIZES))]
    c1, c2 = rng.uniform(20, 235, 3), rng.uniform(20, 235, 3)
    t = np.linspace(0, 1, h)[:, None, None] if rng.random() < 0.5 else np.linspace(0, 1, w)[None, :, None]
    img = np.broadcast_to(c1 * (1 - t) + c2 * t, (h, w, 3)).astype(np.float32).copy()
    if rng.random() < 0.4:  # wood grain
        xx = np.arange(w)[None, :]
        yy = np.arange(h)[:, None]
        img *= (0.9 + 0.1 * np.sin(xx / rng.uniform(6, 20) + 3 * np.sin(yy / rng.uniform(50, 200))))[..., None]
    for _ in range(rng.integers(0, 5)):  # papers, phones, books
        x, y = rng.integers(0, w), rng.integers(0, h)
        bw, bh = rng.integers(w // 10, w // 2), rng.integers(h // 10, h // 2)
        img[y:y + bh, x:x + bw] = rng.uniform(0, 255, 3)
    img += rng.normal(0, rng.uniform(1, 6), (h, w, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- one card


@dataclass
class CardSample:
    template: Template
    flat: np.ndarray            # clean flat card (RGB uint8, 1009 x 1600)
    fields: dict[str, dict]     # name -> {"box": [x1, y1, x2, y2], "text": str | None, "lines": [...]}
    text_px: int


def make_card(template: Template, fonts: CardFonts, rng: random.Random,
              np_rng: np.random.Generator) -> CardSample:
    card_type = template.card_class.split("_")[0]  # smart | old
    values = fake_card_values(card_type, rng)
    base = template.image if template.image is not None else plain_background(template.background, np_rng)
    card = Image.fromarray(base.copy())

    bangla_text = " ".join(values[n] for n in template.fields if FIELDS_BY_NAME[n].reader.value in ("bn", "bn_lines"))
    bn_font = pick_font(fonts.bangla, bangla_text + " " + " ".join(lb["text"] for lb in template.labels
                                                                    if lb.get("font") == "bn"), rng)
    convert = None
    if bn_font.bijoy:
        from data_gen.unicode_to_bijoy import unicode_to_bijoy
        convert = unicode_to_bijoy

    def font_for(kind: str):
        if kind == "bn":
            return lambda size: _font(str(bn_font.path), size, bn_font.bijoy)
        return lambda size: _font(str(fonts.english), size, False)

    for lb in template.labels:  # printed labels: part of the card, not fields
        f = font_for(lb.get("font", "en"))(lb["size_px"])
        mask = Image.new("L", card.size, 0)
        ImageDraw.Draw(mask).text(tuple(lb["xy"]), convert(lb["text"]) if convert and lb.get("font") == "bn"
                                  else lb["text"], font=f, fill=255, anchor="lm")
        card.paste(_hex(lb.get("color", "#333333")), (0, 0, *card.size), mask)

    fields: dict[str, dict] = {}
    sizes = []
    for name, spec in template.fields.items():
        if name == "portrait":
            fields[name] = {"box": draw_portrait(card, spec["box"], rng), "text": None}
        elif name == "signature":
            box = draw_signature(card, spec["box"], rng)
            if box:
                fields[name] = {"box": box, "text": None}
        elif name == "barcode":
            payload = f"NID:{values['nid_no'].replace(' ', '')};NAME:{values['name_en']};DOB:{values['dob']};TEST"
            fields[name] = {"box": draw_barcode(card, spec["box"], payload), "text": payload}
        else:
            kind = spec.get("font", "en")
            font, lines = layout_text(values[name], spec, font_for(kind), rng)
            if not lines:
                continue
            box = draw_lines(card, lines, font, spec, _hex(spec.get("color", "#111111")),
                             convert if kind == "bn" else None)
            if box:
                fields[name] = {"box": box, "text": " ".join(lines), "lines": lines}
                sizes.append(font.size)
    return CardSample(template, np.asarray(card), fields, int(np.median(sizes)) if sizes else 40)


# ---------------------------------------------------------------- YOLO labels


def yolo_box(cls: int, box: list[float], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def yolo_pose(cls: int, corners: np.ndarray, w: int, h: int) -> str:
    """Box around the 4 corners + each corner (x, y, visible=2), all normalized, card order."""
    x1, y1 = corners.min(axis=0)
    x2, y2 = corners.max(axis=0)
    kpts = " ".join(f"{x / w:.6f} {y / h:.6f} 2" for x, y in corners)
    return f"{yolo_box(cls, [x1, y1, x2, y2], w, h)} {kpts}"


def _save(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, quality=92)


def write_sample(out: Path, split: str, stem: str, sample: CardSample, rng: random.Random,
                 np_rng: np.random.Generator) -> None:
    w, h = CARD_SIZE
    # flat card -> field model
    flat = random_damage(sample.flat, pick_level(np_rng, DAMAGE_MIX), text_px=sample.text_px, rng=np_rng)
    _save(out / "yolo_fields" / "images" / split / f"{stem}.jpg", flat)
    rows = [yolo_box(FIELDS_BY_NAME[n].class_id, f["box"], w, h) for n, f in sample.fields.items()]
    lab = out / "yolo_fields" / "labels" / split / f"{stem}.txt"
    lab.parent.mkdir(parents=True, exist_ok=True)
    lab.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")

    # scene -> card model
    scene, corners = perspective_scene(sample.flat, scene_background(np_rng), rng=np_rng)
    shrink = float(np.linalg.norm(corners[1] - corners[0])) / w
    scene = random_damage(scene, pick_level(np_rng, DAMAGE_MIX), text_px=max(6, round(sample.text_px * shrink)),
                          rng=np_rng)
    _save(out / "yolo_card" / "images" / split / f"{stem}.jpg", scene)
    lab = out / "yolo_card" / "labels" / split / f"{stem}.txt"
    lab.parent.mkdir(parents=True, exist_ok=True)
    lab.write_text(yolo_pose(CARD_CLASS_IDS[sample.template.card_class], corners, scene.shape[1], scene.shape[0])
                   + "\n", encoding="utf-8", newline="\n")

    # truth (for cut_yolo_crops.py and checks)
    truth = {"variant": sample.template.variant, "card_class": sample.template.card_class,
             "test_only": sample.template.test_only, "fields": sample.fields,
             "corners": corners.round(2).tolist(), "scene_size": [scene.shape[1], scene.shape[0]]}
    t = out / "cards" / split / f"{stem}.json"
    t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")


def write_data_yaml(out: Path) -> None:
    """<out>/yolo_card/data.yaml and <out>/yolo_fields/data.yaml: the configs/ files, path -> out."""
    for sub, cfg in [("yolo_card", "configs/card_pose.yaml"), ("yolo_fields", "configs/fields.yaml")]:
        data = yaml.safe_load((REPO_ROOT / cfg).read_text(encoding="utf-8"))
        data["path"] = str((out / sub).resolve()).replace("\\", "/")
        (out / sub).mkdir(parents=True, exist_ok=True)
        (out / sub / "data.yaml").write_text(
            f"# GENERATED by data_gen/generate_cards.py from {cfg}\n"
            + yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------- main


def generate(out: Path, templates: list[Template], per_class: int, val_per_class: int, seed: int,
             fonts: CardFonts | None = None) -> int:
    enable_bangla_shaping()
    fonts = fonts or load_fonts()
    by_class: dict[str, list[Template]] = {}
    for t in templates:
        by_class.setdefault(t.card_class, []).append(t)
    n = 0
    for split, count in [("train", per_class), ("val", val_per_class)]:
        for card_class in sorted(by_class):
            for _ in range(count):
                rng = random.Random(seed * 1_000_003 + n)
                np_rng = np.random.default_rng([seed, n])
                template = rng.choice(by_class[card_class])
                write_sample(out, split, f"{template.variant}_{n:06d}", make_card(template, fonts, rng, np_rng),
                             rng, np_rng)
                n += 1
    write_data_yaml(out)
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--templates", type=Path, default=TEMPLATES_DIR)
    parser.add_argument("--out", type=Path, default=None, help=f"default {OUT_DIR} ({TEST_OUT_DIR} with --test-cards)")
    parser.add_argument("--per-class", type=int, default=2000)
    parser.add_argument("--val-per-class", type=int, default=125)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-cards", action="store_true", help="use ONLY the made-up test_only layouts")
    args = parser.parse_args()
    out = args.out or (TEST_OUT_DIR if args.test_cards else OUT_DIR)
    templates = load_templates(args.templates, args.test_cards)
    n = generate(out, templates, args.per_class, args.val_per_class, args.seed)
    print(f"wrote {n} cards (flat + scene) to {out}")


if __name__ == "__main__":
    main()
