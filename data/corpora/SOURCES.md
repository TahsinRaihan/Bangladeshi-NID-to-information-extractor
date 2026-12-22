# Corpora Sources

Every word list used to generate synthetic text must be listed here **before** it is used.
Built by `data_gen/corpora/build_corpora.py` (Execution Plan Step 9, Bangla plan Step 4).

The list files themselves are not committed. Only this record is.

**Never** use names or addresses taken from real NID cards in these lists.

| File | What it holds | Target size | Source (link) | License | Date collected | Notes |
|---|---|---|---|---|---|---|
| `names_bn.txt` | Bangla given names + family names | 20,000+ | | | | |
| `prefixes_bn.txt` | মোঃ, মোছাঃ, মৃত, শেখ, ... | full list | Typed by hand | Own work | | |
| `names_en.txt` | English spellings of the names | 20,000+ | | | | |
| `places_bn.txt` | Division, district, upazila/thana, union, post office + post code | full official list | BBS geocode data | | | Also used at runtime (see `nid/resources/README.md`) |
| `streets_bn.txt` | Village / road / house words | 5,000+ | Public geocode/village lists + made-up road names | | | |
| `general_bn.txt` | General Bangla text lines (for rare characters) | | | | | |
| `data_gen/corpora/seeds/*.txt` (tracked) | Hand-typed hard-case seeds: names from all communities, address lines, card wording, English card lines + MRZ | ~100 lines | Typed by hand | Own work | 2026-12-22 | Invented names only (no real people, nothing from real cards). Used as hard-case text in Step 6 |
