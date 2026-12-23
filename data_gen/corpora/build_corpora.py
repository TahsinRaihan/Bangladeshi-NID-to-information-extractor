"""Build text corpora for synthetic data (Bangla_OCR_Training_Plan.md Step 4, Execution Plan Step 9).

Outputs (data/corpora/, gitignored):
  names_bn.txt         Bangla full names (generated from name_parts.tsv + faruk list as-is)
  names_bn_en.tsv      generated names with their English spelling (bn<TAB>en)
  prefixes_bn.txt      name prefixes (মোঃ, মোছাঃ, মৃত, শ্রী ...)
  places_bn.txt        Bangla names of divisions, districts, upazilas, unions, city corporations
  places_bbs.csv       places + post codes, format of nid/resources/README.md
                       (also written to nid/resources/places_bbs.csv, which is committed)
  streets_bn.txt       village / road names (built from parts)
  addresses_bn.txt     full fake addresses in the card pattern
  general_bn.txt       general Bangla text lines from Bangla Wikipedia (max 70 characters)
Raw downloads go to data/corpora/raw/. Sources and licenses: data/corpora/SOURCES.md.

Also provides fake value makers: NID numbers (10/13/17 digits, 17 starts with DOB year),
DOB (1930..today-18y), issue dates (2008..today), blood groups, names, addresses.
All text is passed through nid.bangla_text.normalize().
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESOURCES_PLACES = REPO_ROOT / "nid" / "resources" / "places_bbs.csv"  # read by nid/postprocess.py
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nid.bangla_text import (  # noqa: E402
    ASCII_DIGITS, BANGLA_DIGITS, from_visual_order, has_only_label_chars, normalize, to_visual_order,
)
from nid.fields import BLOOD_GROUPS  # noqa: E402

NAME_PARTS_FILE = Path(__file__).resolve().parent / "name_parts.tsv"
_TO_BN_DIGITS = str.maketrans(ASCII_DIGITS, BANGLA_DIGITS)

OLD_CARDS_FROM = date(2008, 1, 1)
SMART_CARDS_FROM = date(2016, 1, 1)

_default_rng = random.Random()


def to_bn_digits(text: str) -> str:
    """0123456789 -> ০১২৩৪৫৬৭৮৯"""
    return text.translate(_TO_BN_DIGITS)


def _add_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 February in a non-leap year
        return d.replace(year=d.year + years, day=28)


def _random_date(start: date, end: date, rng: random.Random) -> date:
    return start + timedelta(days=rng.randint(0, max(0, (end - start).days)))


# ---------------------------------------------------------------- fake values

def fake_nid(card_type: str, dob: date, rng: random.Random | None = None) -> str:
    """Fake NID number (ASCII digits, no spaces).

    smart: 10 digits. old: 13 digits, or 17 digits starting with the birth year.
    """
    rng = rng or _default_rng
    if card_type == "smart":
        return str(rng.randint(1, 9)) + "".join(rng.choice(ASCII_DIGITS) for _ in range(9))
    if card_type == "old":
        if rng.random() < 0.5:
            return str(rng.randint(1, 9)) + "".join(rng.choice(ASCII_DIGITS) for _ in range(12))
        return f"{dob.year:04d}" + "".join(rng.choice(ASCII_DIGITS) for _ in range(13))
    raise ValueError(f"card_type must be 'smart' or 'old', not {card_type!r}")


def fake_dob(rng: random.Random | None = None, today: date | None = None) -> date:
    """Birth date between 1930-01-01 and today minus 18 years."""
    rng = rng or _default_rng
    today = today or date.today()
    return _random_date(date(1930, 1, 1), _add_years(today, -18), rng)


def fake_issue_date(dob: date, card_type: str = "old", rng: random.Random | None = None,
                    today: date | None = None) -> date:
    """Issue date after the 18th birthday, from 2008 (old cards) or 2016 (smart cards) to today."""
    rng = rng or _default_rng
    today = today or date.today()
    start = max(_add_years(dob, 18), SMART_CARDS_FROM if card_type == "smart" else OLD_CARDS_FROM)
    return _random_date(min(start, today), today, rng)


def fake_blood_group(rng: random.Random | None = None) -> str:
    rng = rng or _default_rng
    return rng.choice(sorted(BLOOD_GROUPS))


# ---------------------------------------------------------------- names

@dataclass(frozen=True)
class NamePart:
    bn: str
    en: str
    role: str        # prefix | initials | lead | core | given | second | family
    community: str   # muslim | hindu | christian | indigenous | any
    gender: str      # m | f | any


def load_name_parts(path: Path = NAME_PARTS_FILE) -> list[NamePart]:
    parts = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 5:
            raise ValueError(f"{path.name} line {n}: expected 5 columns, got {len(cols)}")
        bn, en, role, community, gender = cols
        parts.append(NamePart(normalize(bn), en.strip(), role, community, gender))
    return parts


ABDUL_LEADS = {"আব্দুর", "আবদুর", "আব্দুল", "আবদুল"}
COMMUNITY_WEIGHTS = {"muslim": 0.60, "hindu": 0.25, "christian": 0.05, "indigenous": 0.10}


class NameMaker:
    """Mixes name parts into full names. Parts are matched by community and gender."""

    def __init__(self, parts: list[NamePart] | None = None):
        self.parts = parts if parts is not None else load_name_parts()

    def pool(self, role: str, community: str, gender: str, *, shared: bool = True) -> list[NamePart]:
        """Parts for one role. 'given' also includes 'core' names (রহমান, করিম ...)."""
        roles = {"given", "core"} if role == "given" else {role}
        communities = {community, "any"} if shared else {community}
        return [p for p in self.parts
                if p.role in roles and p.community in communities and p.gender in (gender, "any")]

    def make(self, gender: str | None = None, community: str | None = None,
             rng: random.Random | None = None) -> tuple[str, str]:
        """Return (bangla, english) for one made-up name. No word is used twice."""
        rng = rng or _default_rng
        gender = gender or rng.choice("mf")
        community = community or rng.choices(list(COMMUNITY_WEIGHTS), list(COMMUNITY_WEIGHTS.values()))[0]
        for _ in range(50):
            chosen = self._pick(gender, community, rng)
            words = [w for p in chosen for w in p.bn.split()]
            if len(words) == len(set(words)):
                return " ".join(p.bn for p in chosen), " ".join(p.en for p in chosen)
        raise RuntimeError(f"could not make a name for {community}/{gender}")

    def _pick(self, g: str, c: str, rng: random.Random) -> list[NamePart]:
        def one(role, community=c, shared=True):
            return rng.choice(self.pool(role, community, g, shared=shared))

        def lead_and_given():
            lead = one("lead")
            # আব্দুর / আব্দুল must be followed by an attribute name: আব্দুর রহমান, not আব্দুর শাকিল
            follow = one("core") if lead.bn in ABDUL_LEADS else one("given")
            return [lead, follow]

        out: list[NamePart] = []
        if rng.random() < 0.06:
            out.append(next(p for p in self.parts if p.bn == "মৃত"))
        prefix_p = {"muslim": 0.45, "hindu": 0.25, "christian": 0.05, "indigenous": 0.05}[c]
        if rng.random() < prefix_p:
            # community prefixes + shared ones (ডাঃ, ড., অধ্যাপক); মৃত only comes from the line above
            prefixes = [p for p in self.pool("prefix", c, g) if p.bn != "মৃত"]
            out.append(rng.choice(prefixes))

        if c == "muslim" and g == "m":
            shape = rng.choices(["initials", "lead", "given_second", "given", "lead_second"],
                                [0.08, 0.30, 0.35, 0.12, 0.15])[0]
            if shape == "initials":
                out += [one("initials"), one("given")]
            elif shape == "lead":
                out += lead_and_given()
            elif shape == "given_second":
                out += [one("given"), one("second")]
            elif shape == "given":
                out += [one("given")]
            else:
                out += lead_and_given() + [one("second")]
            if rng.random() < 0.25:
                out.append(one("family", shared=False))
        elif c == "muslim":
            shape = rng.choices(["given_second", "given", "lead", "lead_second"], [0.5, 0.25, 0.15, 0.1])[0]
            if shape.startswith("lead"):
                out.append(one("lead"))
            out.append(one("given"))
            if shape.endswith("second"):
                out.append(one("second"))
            if rng.random() < 0.10:
                out.append(one("family", shared=False))
        elif c == "hindu":
            out.append(one("given"))
            if g == "f" and rng.random() < 0.3:
                out.append(one("second"))
            elif g == "m" and rng.random() < 0.1:
                out.append(one("given"))
            if rng.random() < 0.95:
                out.append(one("family", shared=False))
        elif c == "christian":
            out.append(one("given") if rng.random() < 0.7 else one("given", "hindu"))
            out.append(one("family", shared=False))
        else:  # indigenous
            if rng.random() < 0.45 and self.pool("lead", c, g, shared=False):
                out.append(one("lead", shared=False))
                short = [p for p in self.pool("given", c, g, shared=False) if len(p.bn) <= 4]
                out += rng.sample(short, k=min(len(short), rng.randint(1, 2)))
            else:
                out.append(one("given", shared=False) if rng.random() < 0.8 else one("given"))
            if rng.random() < 0.9:
                out.append(one("family", shared=False))
        return out


_default_name_maker: NameMaker | None = None


def fake_name(gender: str | None = None, community: str | None = None,
              rng: random.Random | None = None) -> tuple[str, str]:
    """(bangla, english) made-up name."""
    global _default_name_maker
    if _default_name_maker is None:
        _default_name_maker = NameMaker()
    return _default_name_maker.make(gender, community, rng)


def fake_name_bn(gender: str, rng: random.Random | None = None) -> str:
    """Optional prefix + first name + optional family name."""
    return fake_name(gender, rng=rng)[0]


# ---------------------------------------------------------------- downloads (pinned versions)

GEOCODE_COMMIT = "708b2db722bef3d79776f43551e01ac03d999fd3"  # nuhil/bangladesh-geocode, MIT
GEOCODE_BASE = f"https://raw.githubusercontent.com/nuhil/bangladesh-geocode/{GEOCODE_COMMIT}"
GEOCODE_FILES = ["divisions", "districts", "upazilas", "unions", "postcodes", "city_corporations"]
FARUK_REV = "ca5782a21d5111b3c8a8d0046c70c5e490bb3b02"  # faruk/bengali-names-vs-gender, AFL-3.0
FARUK_URL = f"https://huggingface.co/datasets/faruk/bengali-names-vs-gender/resolve/{FARUK_REV}/bengali-names.csv"
WIKI_REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"  # wikimedia/wikipedia 20231101.bn, CC BY-SA
WIKI_FILES = {
    "train-00000-of-00002.parquet": "98a8189cf1d0e4b41d647b3d88bd6201e571e002344b5648496c6bfda402841b",
    "train-00001-of-00002.parquet": "47c0095c58d6595f68d4bccc257ae6646f27a4669a7d259369c11626bd39565a",
}
WIKI_BASE = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{WIKI_REV}/20231101.bn"


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str | None = None) -> Path:
    """Download once into dest (skipped if already there and the checksum matches)."""
    import requests
    if dest.exists() and (sha256 is None or _sha256(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    if sha256 is not None and _sha256(tmp) != sha256:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {url}")
    tmp.replace(dest)
    return dest


def download_all(raw: Path, with_wiki: bool = True) -> dict:
    manifest = {}
    for name in GEOCODE_FILES:
        url = f"{GEOCODE_BASE}/{name}/{name}.csv"
        manifest[f"geocode/{name}.csv"] = {"url": url, "sha256": _sha256(download(url, raw / "geocode" / f"{name}.csv"))}
    manifest["bengali-names.csv"] = {"url": FARUK_URL, "sha256": _sha256(download(FARUK_URL, raw / "bengali-names.csv"))}
    if with_wiki:
        for name, sha in WIKI_FILES.items():
            url = f"{WIKI_BASE}/{name}"
            download(url, raw / "wiki_bn" / name, sha)
            manifest[f"wiki_bn/{name}"] = {"url": url, "sha256": sha}
    return manifest


# ---------------------------------------------------------------- places

def _read_csv(path: Path) -> list[list[str]]:
    import csv
    with path.open(encoding="utf-8", newline="") as f:
        return [row for row in csv.reader(f) if row]


@dataclass
class Places:
    """Public geography from nuhil/bangladesh-geocode (CSV files have no header row)."""
    divisions: dict[str, tuple[str, str]]               # id -> (bn, en)
    districts: dict[str, tuple[str, str, str]]          # id -> (division_id, bn, en)
    upazilas: dict[str, tuple[str, str, str]]           # id -> (district_id, bn, en)
    unions: dict[str, list[str]]                        # upazila_id -> [bn]
    postcodes: list[tuple[str, str, str, str, str]]     # (district_id, upazila_id, thana_en, post_office_en, code)
    city_corps: dict[str, list[str]]                    # district_id -> [bn]

    @classmethod
    def load(cls, geocode_dir: Path) -> "Places":
        g = lambda name: _read_csv(geocode_dir / f"{name}.csv")  # noqa: E731
        divisions = {r[0]: (normalize(r[2]), r[1]) for r in g("divisions")}
        districts = {r[0]: (r[1], normalize(r[3]), r[2]) for r in g("districts")}
        upazilas = {r[0]: (r[1], normalize(r[3]), r[2]) for r in g("upazilas")}
        unions: dict[str, list[str]] = {}
        for r in g("unions"):
            if r[3].strip():
                unions.setdefault(r[1], []).append(normalize(r[3]))
        postcodes = [(r[2], r[3], r[5], r[6], r[7]) for r in g("postcodes") if r[7].strip().isdigit()]
        city_corps: dict[str, list[str]] = {}
        for r in g("city_corporations"):
            city_corps.setdefault(r[2], []).append(normalize(r[4]))
        return cls(divisions, districts, upazilas, unions, postcodes, city_corps)

    def all_names_bn(self) -> list[str]:
        names = [v[0] for v in self.divisions.values()] + [v[1] for v in self.districts.values()]
        names += [v[1] for v in self.upazilas.values()]
        names += [n for ns in self.unions.values() for n in ns]
        names += [n for ns in self.city_corps.values() for n in ns]
        return sorted(set(n for n in names if n))

    def bbs_rows(self) -> list[list[str]]:
        """Rows for places_bbs.csv (see nid/resources/README.md). post_office_bn is unknown (empty)."""
        rows = []
        for district_id, upazila_id, thana_en, po_en, code in self.postcodes:
            if district_id not in self.districts:
                continue
            division_id, district_bn, district_en = self.districts[district_id]
            division_bn, division_en = self.divisions.get(division_id, ("", ""))
            upazila_bn, upazila_en = "", thana_en
            if upazila_id in self.upazilas:
                _, upazila_bn, upazila_en = self.upazilas[upazila_id]
            rows.append([division_bn, district_bn, upazila_bn, "", code,
                         division_en, district_en, upazila_en, po_en])
        return rows


# ---------------------------------------------------------------- streets and addresses

VILLAGE_ENDINGS = ["পুর", "পাড়া", "নগর", "গ্রাম", "চর", "কান্দি", "হাট", "বাড়ি", "ডাঙ্গা", "তলা",
                   "দিয়া", "খালী", "গাঁও", "টোলা", "বাগ", "গঞ্জ", "পল্লী", "কাঠি", "বাজার", "আটি"]
VILLAGE_ROOTS = ["চন্দন", "বড়ই", "আম", "জাম", "কাঁঠাল", "বট", "শিমুল", "পলাশ", "কৃষ্ণ", "রাম",
                 "লক্ষ্মী", "দুর্গা", "হরি", "নারায়ণ", "শ্যাম", "গোবিন্দ", "সোনা", "রূপা", "কাশি",
                 "শ্রী", "চাঁদ", "সূর্য", "বাঁশ", "খেজুর", "তাল", "নারিকেল", "হিজল", "কদম", "বকুল",
                 "ধান", "মধু", "দক্ষিণ", "নতুন", "পুরান", "বড়", "ছোট", "খৃষ্টান", "ব্রাহ্মণ", "কুমার",
                 "জেলে", "তাঁতী", "কামার", "মুন্সী", "মোল্লা", "ভূঁইয়া", "সৈয়দ", "শাহ্"]
DIRECTIONS = ["উত্তর", "দক্ষিণ", "পূর্ব", "পশ্চিম", "মধ্য"]
ROAD_WORDS = ["রোড", "সড়ক", "লেন", "বাইলেন", "এভিনিউ", "স্ট্রিট", "গলি"]
HOUSE_LETTERS = ["ক", "খ", "গ", "ঘ", "এ", "বি", "সি", "ডি"]


def _bn_num(rng: random.Random, lo: int, hi: int) -> str:
    return to_bn_digits(str(rng.randint(lo, hi)))


def fake_house_no(rng: random.Random | None = None) -> str:
    """১২ / ৩/১ / ৪৫/এ / ১২/৩/খ / গ-১২/৪ / বি-৭"""
    rng = rng or _default_rng
    n, m, letter = _bn_num(rng, 1, 250), _bn_num(rng, 1, 20), rng.choice(HOUSE_LETTERS)
    return rng.choice([n, f"{n}/{m}", f"{n}/{letter}", f"{n}/{m}/{letter}", f"{letter}-{n}/{m}", f"{letter}-{n}"])


def fake_village(places: Places | None = None, upazila_id: str | None = None,
                 rng: random.Random | None = None) -> str:
    rng = rng or _default_rng
    unions = places.unions.get(upazila_id, []) if places and upazila_id else []
    r = rng.random()
    if unions and r < 0.3:
        return rng.choice(unions)
    if r < 0.55:
        root = rng.choice(VILLAGE_ROOTS)
    elif r < 0.8 and unions:
        root = rng.choice([u for u in unions if " " not in u] or VILLAGE_ROOTS)
    else:
        root = fake_name(rng=rng)[0].split()[-1]
    # a union name like ঘড়িয়ালডাঙ্গা already has an ending: do not make ঘড়িয়ালডাঙ্গাডাঙ্গা
    # (compare normalized: ড় can be stored as one or two code points)
    has_ending = normalize(root).endswith(tuple(normalize(e) for e in VILLAGE_ENDINGS))
    village = root if has_ending else root + rng.choice(VILLAGE_ENDINGS)
    if rng.random() < 0.15:
        village = f"{rng.choice(DIRECTIONS)} {village}"
    return village


def fake_road(places: Places | None = None, rng: random.Random | None = None) -> str:
    rng = rng or _default_rng
    r = rng.random()
    if r < 0.25:
        words = fake_name(rng=rng)[0].split()
        name = " ".join(words[-2:]) if len(words) > 1 else words[0]
    elif r < 0.6:
        name = fake_name(rng=rng)[0].split()[-1]
    elif r < 0.75:
        name = rng.choice(VILLAGE_ROOTS) + rng.choice(VILLAGE_ENDINGS)
    else:
        n = _bn_num(rng, 1, 30)
        if places and rng.random() < 0.4:
            area = rng.choice([u[1] for u in places.upazilas.values() if " " not in u[1]])
            return f"{area}-{n}"
        return rng.choice([f"রোড নং-{n}", f"{n} নং রোড", f"সেক্টর-{n}", f"ব্লক-{rng.choice(HOUSE_LETTERS)}",
                           f"লেন-{n}"])
    return f"{name} {rng.choice(ROAD_WORDS)}"


def fake_address_bn(places: Places | None = None, rng: random.Random | None = None) -> str:
    """'বাসা/হোল্ডিং: ..., গ্রাম/রাস্তা: ..., ডাকঘর: ... - ১২০৭, <upazila>, <district>'

    Post office names are only published in English, so the Bangla post office is the union or
    upazila name of that area, with a real post code of that upazila (or district).
    """
    rng = rng or _default_rng
    places = places or _default_places()
    upazila_id = rng.choice(list(places.upazilas))
    district_id, upazila_bn, _ = places.upazilas[upazila_id]
    district_bn = places.districts[district_id][1]

    codes = [p[4] for p in places.postcodes if p[1] == upazila_id] or \
            [p[4] for p in places.postcodes if p[0] == district_id] or [str(rng.randint(1000, 9499))]
    unions = places.unions.get(upazila_id, [])
    post_office = rng.choice(unions) if unions and rng.random() < 0.55 else upazila_bn
    if rng.random() < 0.12:
        post_office += rng.choice([" বাজার", " হাট"])

    area = upazila_bn
    if places.city_corps.get(district_id) and rng.random() < 0.15:
        area = rng.choice(places.city_corps[district_id])
    street = fake_road(places, rng) if rng.random() < 0.35 else fake_village(places, upazila_id, rng)

    parts = []
    if rng.random() < 0.55:
        parts.append(f"বাসা/হোল্ডিং: {fake_house_no(rng)}")
    parts.append(f"গ্রাম/রাস্তা: {street}")
    parts.append(f"ডাকঘর: {post_office} - {to_bn_digits(rng.choice(codes))}")
    parts.append(area)
    if district_bn != area:
        parts.append(district_bn)
    return normalize(", ".join(parts))


_places_cache: Places | None = None


def _default_places() -> Places:
    global _places_cache
    if _places_cache is None:
        geocode = REPO_ROOT / "data" / "corpora" / "raw" / "geocode"
        if not (geocode / "upazilas.csv").exists():
            raise FileNotFoundError(f"{geocode} is missing. Run: python data_gen/corpora/build_corpora.py")
        _places_cache = Places.load(geocode)
    return _places_cache


# ---------------------------------------------------------------- general text (Bangla Wikipedia)

MAX_LINE = 70
_SENTENCE_SPLIT = re.compile(r"[।॥!?\n]+")
_BN_LETTER = re.compile(r"[\u0985-\u09b9\u09ce\u09dc-\u09df]")


def line_chunks(sentence: str, max_len: int = MAX_LINE) -> list[str]:
    """Cut a sentence into pieces of whole words, each at most max_len characters."""
    out, cur = [], ""
    for word in sentence.split():
        if len(word) > max_len:
            continue
        if cur and len(cur) + 1 + len(word) > max_len:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    if cur:
        out.append(cur)
    return out


def good_general_line(line: str) -> bool:
    if not (8 <= len(line) <= MAX_LINE) or " " not in line:
        return False
    if not has_only_label_chars(line):  # only characters that can be on a card (see LABEL_CHARS)
        return False
    if len(_BN_LETTER.findall(line)) < 0.6 * len(line.replace(" ", "")):
        return False
    return from_visual_order(to_visual_order(line)) == line


def general_lines(parquet_files: list[Path], n: int, rng: random.Random) -> tuple[list[str], dict]:
    """Random sample (reservoir) of n unique clean lines from all of Bangla Wikipedia."""
    import pyarrow.parquet as pq
    k = int(n * 1.15)  # extra room for duplicates
    reservoir: list[str] = []
    stats = {"articles": 0, "candidates": 0, "rejected": 0}
    for path in parquet_files:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=1000):
            for text in batch.column(0).to_pylist():
                stats["articles"] += 1
                for sentence in _SENTENCE_SPLIT.split(text):
                    for line in line_chunks(normalize(sentence)):
                        if not good_general_line(line):
                            stats["rejected"] += 1
                            continue
                        stats["candidates"] += 1
                        if len(reservoir) < k:
                            reservoir.append(line)
                        else:
                            j = rng.randrange(stats["candidates"])
                            if j < k:
                                reservoir[j] = line
    unique = list(dict.fromkeys(reservoir))
    rng.shuffle(unique)
    return unique[:n], stats


# ---------------------------------------------------------------- build

def faruk_names(path: Path) -> list[str]:
    """Rows of the faruk list kept AS-IS (only normalized), never mixed with other parts."""
    import csv
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    names = (normalize(r[0]) for r in rows[1:] if r)
    return list(dict.fromkeys(n for n in names if n and has_only_label_chars(n)))


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")
    print(f"  {path.name}: {len(lines):,} lines")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/corpora")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--names", type=int, default=25_000, help="generated names (faruk rows are added on top)")
    parser.add_argument("--streets", type=int, default=6_000)
    parser.add_argument("--addresses", type=int, default=20_000)
    parser.add_argument("--general", type=int, default=60_000)
    parser.add_argument("--skip-wiki", action="store_true", help="skip the 345 MB Wikipedia download")
    args = parser.parse_args()

    out = Path(args.out)
    raw = out / "raw"
    rng = random.Random(args.seed)

    print("Downloading sources (pinned versions)")
    manifest = download_all(raw, with_wiki=not args.skip_wiki)
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Writing corpora")
    maker = NameMaker()
    global _default_name_maker
    _default_name_maker = maker

    pairs: dict[str, str] = {}
    for _ in range(args.names * 20):
        if len(pairs) >= args.names:
            break
        bn, en = maker.make(rng=rng)
        pairs.setdefault(bn, en)
    faruk = faruk_names(raw / "bengali-names.csv")
    _write_lines(out / "names_bn.txt", list(dict.fromkeys(list(pairs) + faruk)))
    _write_lines(out / "names_bn_en.tsv", [f"{bn}\t{en}" for bn, en in pairs.items()])
    _write_lines(out / "prefixes_bn.txt", list(dict.fromkeys(p.bn for p in maker.parts if p.role == "prefix")))

    places = Places.load(raw / "geocode")
    _write_lines(out / "places_bn.txt", places.all_names_bn())
    header = "division_bn,district_bn,upazila_bn,post_office_bn,post_code,division_en,district_en,upazila_en,post_office_en"
    bbs = [header] + [",".join(r) for r in places.bbs_rows()]
    _write_lines(out / "places_bbs.csv", bbs)
    _write_lines(RESOURCES_PLACES, bbs)  # the copy the pipeline ships (nid/resources/README.md)

    streets: dict[str, None] = {}
    upazila_ids = list(places.upazilas)
    for _ in range(args.streets * 20):
        if len(streets) >= args.streets:
            break
        s = fake_road(places, rng) if rng.random() < 0.4 else fake_village(places, rng.choice(upazila_ids), rng)
        streets[normalize(s)] = None
    _write_lines(out / "streets_bn.txt", list(streets))

    addresses = list(dict.fromkeys(fake_address_bn(places, rng) for _ in range(args.addresses)))
    _write_lines(out / "addresses_bn.txt", addresses)

    if not args.skip_wiki:
        print("Reading Bangla Wikipedia (takes a few minutes)")
        files = [raw / "wiki_bn" / name for name in WIKI_FILES]
        lines, stats = general_lines(files, args.general, rng)
        _write_lines(out / "general_bn.txt", lines)
        print(f"  articles {stats['articles']:,}, usable lines {stats['candidates']:,}, "
              f"skipped {stats['rejected']:,}")
    print("Done.")


if __name__ == "__main__":
    main()
