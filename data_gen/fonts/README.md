# Fonts

Font files (`*.ttf`, `*.otf`) are **gitignored**. Put them in this folder locally. Fill in the license column before using any font. Copy the result into `LICENSES.md`.

| Font | Unicode? | Use | License | Source | Checked by Bangla reader |
|---|---|---|---|---|---|
| SutonnyMJ | **No, Bijoy encoding.** Draw via `data_gen/unicode_to_bijoy.py`; keep labels in Unicode | Main candidate | TBD | | |
| Nikosh | Yes | Main candidate | TBD | | |
| SolaimanLipi | Yes | Main candidate | TBD | | |
| Kalpurush | Yes | Other | TBD | | |
| Siyam Rupali | Yes | Other | TBD | | |
| Noto Sans Bengali | Yes | Other | OFL (verify) | | |
| Noto Serif Bengali | Yes | Other | OFL (verify) | | |
| Hind Siliguri | Yes | Other | OFL (verify) | | |
| Mukti | Yes | Other | TBD | | |

The final "main fonts" (70% of lines) are the 2–3 closest to real card print, picked by side-by-side comparison (Bangla plan Step 5).

**Rendering check (before generating anything):**
- `PIL.features.check("raqm")` must be `True`.
- Render the conjunct test page in every font: ক্ষ জ্ঞ ন্ত স্ট ক্ষ্ম ন্ত্র র্কি ক্যা প্র কো কৌ মোছাঃ ড় য় ৎ.
