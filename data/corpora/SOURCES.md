# Corpora Sources

Every word list used to generate synthetic text must be listed here **before** it is used.
Built by `data_gen/corpora/build_corpora.py` (Execution Plan Step 9, Bangla plan Step 4).

The built list files are committed; `raw/` downloads are not (over GitHub's 100 MB limit). Downloads are pinned to exact
versions in `build_corpora.py`; their checksums are written to `data/corpora/raw/manifest.json`.

**Never** use names or addresses taken from real NID cards in these lists.

## Downloaded sources

| Source | Used for | License | Pinned version | Date collected | Attribution |
|---|---|---|---|---|---|
| [nuhil/bangladesh-geocode](https://github.com/nuhil/bangladesh-geocode) (divisions, districts, upazilas, unions, city corporations, postcodes CSV) | `places_bn.txt`, `places_bbs.csv`, address places and post codes, village roots | MIT (repo). Its own sources: BBS geocodes via [UN OCHA HDX COD-AB](https://data.humdata.org/dataset/cod-ab-bgd), CC BY-IGO; post codes from [GeoNames](https://download.geonames.org/export/zip/), CC BY 4.0 | commit `708b2db722bef3d79776f43551e01ac03d999fd3` | 2026-12-22 | "Bangladesh geocode data: nuhil/bangladesh-geocode (MIT); Bangladesh Bureau of Statistics via UN OCHA HDX (CC BY-IGO); GeoNames (CC BY 4.0)" |
| [faruk/bengali-names-vs-gender](https://huggingface.co/datasets/faruk/bengali-names-vs-gender) (2,030 names) | `names_bn.txt`, rows kept **as-is** (only normalized), never mixed with other parts | AFL-3.0 | revision `ca5782a21d5111b3c8a8d0046c70c5e490bb3b02` | 2026-12-22 | "Bengali names: faruk/bengali-names-vs-gender (AFL-3.0)" |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), `20231101.bn` (Bangla Wikipedia, 2 parquet files, ~345 MB) | `general_bn.txt` | CC BY-SA 3.0 / GFDL (Wikipedia text). `general_bn.txt` is redistributed in this repo **under CC BY-SA 3.0** (that file only; it keeps this license, https://creativecommons.org/licenses/by-sa/3.0/). Lines were cut from articles and filtered (Bangla only, max 70 characters) | revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` (sha256 of both files checked) | 2026-12-22 | "Text from Bangla Wikipedia (bn.wikipedia.org), CC BY-SA" |

## Output files (`data/corpora/`, committed)

| File | What it holds | Target size | Built from | License |
|---|---|---|---|---|
| `names_bn.txt` | Bangla full names | 20,000+ | `name_parts.tsv` mixed by community/gender + faruk rows as-is | Own work + AFL-3.0 |
| `names_bn_en.tsv` | Generated names with English spelling (`bn<TAB>en`) | matches the generated names | `name_parts.tsv` | Own work |
| `prefixes_bn.txt` | মোঃ, মো:, মোছাঃ, মৃত, শ্রী, ডাঃ, ড. ... | full list | `name_parts.tsv` (typed by hand) | Own work |
| `places_bn.txt` | Bangla names of divisions, districts, upazilas, unions, city corporations | full official list | nuhil/bangladesh-geocode | MIT / CC BY-IGO |
| `places_bbs.csv` | Division, district, upazila, post code (Bangla + English) in the `nid/resources/README.md` format. `post_office_bn` is empty: post office names are only published in English | 1,349 post codes | nuhil/bangladesh-geocode | MIT / CC BY-IGO / CC BY 4.0 |
| `streets_bn.txt` | Village and road names | 5,000+ | Hand-typed endings/roots in `build_corpora.py` + union names + name parts | Own work + MIT |
| `addresses_bn.txt` | Full fake addresses in the card pattern | 20,000 | All of the above. Post office in Bangla = union or upazila name of that area | Own work + MIT |
| `general_bn.txt` | General Bangla text lines, max 70 characters, Bangla only (no Latin) | 50,000+ | Bangla Wikipedia | CC BY-SA |

## Hand-typed files (tracked in git)

| File | What it holds | Size | License | Date | Notes |
|---|---|---|---|---|---|
| `data_gen/corpora/name_parts.tsv` | Name parts with English spelling, role, community, gender. Includes NID spelling variants (মোঃ/মো:, হোসেন/হোসাইন ...), initials (এ.কে.এম.), apostrophes and hyphens (ডি'কস্তা, আল-মামুন), heavy-conjunct surnames | 639 parts | Own work | 2026-12-22 | Parts only, no real person |
| `data_gen/corpora/seeds/*.txt` | Hand-typed hard-case seeds: names from all communities, address lines, card wording, English card lines + MRZ | ~100 lines | Own work | 2026-12-22 | Invented names only (no real people, nothing from real cards). Used as hard-case text in Step 6 |
