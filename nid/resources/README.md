# nid/resources

Small reference files the pipeline needs at runtime. They ship inside the `nid` package and the Docker image.

Only **public** reference data goes here. Never real NID data.

| File | Used by | Contents | Source |
|---|---|---|---|
| `places_bbs.csv` | `nid/postprocess.py` (`match_place`, `parse_address`) | division, district, upazila/thana, post office, post code (Bangla + English) | BBS geocode data + post office list. Record the source and date in `data/corpora/SOURCES.md` |

Format: UTF-8 without BOM, LF line endings, one header row:

```
division_bn,district_bn,upazila_bn,post_office_bn,post_code,division_en,district_en,upazila_en,post_office_en
```

Written by `data_gen/corpora/build_corpora.py` (from nuhil/bangladesh-geocode, see `data/corpora/SOURCES.md`) together with `data/corpora/places_bbs.csv`; the two copies are identical. `post_office_bn` is empty (only published in English). Execution Plan Steps 9 and 23.
