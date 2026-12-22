"""Build text corpora for synthetic data (Bangla_OCR_Training_Plan.md Step 4, Laptop prep Step 3).

Outputs (data/corpora/, gitignored):
  names_bn.txt         Bangla full names (generated from name_parts.tsv + faruk list as-is)
  names_bn_en.tsv      generated names with their English spelling (bn<TAB>en)
  prefixes_bn.txt      name prefixes (মোঃ, মোছাঃ, মৃত, শ্রী ...)
  places_bn.txt        Bangla names of divisions, districts, upazilas, unions, city corporations
  places_bbs.csv       places + post codes, format of nid/resources/README.md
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
import random
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nid.bangla_text import ASCII_DIGITS, BANGLA_DIGITS, normalize  # noqa: E402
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


def fake_address_bn() -> str:
    """'বাসা/হোল্ডিং: ..., গ্রাম/রাস্তা: ..., ডাকঘর: ... - ১২০৭, <upazila>, <district>'"""
    raise NotImplementedError("Laptop prep Step 3: places")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/corpora")
    parser.parse_args()
    raise NotImplementedError("Laptop prep Step 3: build")


if __name__ == "__main__":
    main()
