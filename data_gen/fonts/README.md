# Fonts

Font files (`*.ttf`, `*.otf`) are **gitignored**. Put them in this folder locally. Fill in the license column before using any font. Copy the result into `LICENSES.md`.

| Font | Unicode? | Use | License | Source | Checked by Bangla reader |
|---|---|---|---|---|---|
| SutonnyMJ | **No, Bijoy encoding.** Draw via `data_gen/unicode_to_bijoy.py`; keep labels in Unicode | Main candidate | TBD | | |
| Nikosh | Yes | Main candidate | TBD | | |
| SolaimanLipi | Yes | Main candidate | TBD | | |
| Kalpurush | Yes | Other | TBD | | |
| Siyam Rupali | Yes | Other | TBD | | |
| Noto Sans Bengali | Yes | Other | OFL (verify) | github.com/notofonts/notofonts.github.io | Renders correctly (2026-12-22, Claude check; needs Bangla reader). **No Latin letters, no ASCII digits, no punctuation** (`/ : , - . +` all draw as boxes), so it can only draw pure-Bangla lines; never address/date lines or English fields |
| Nirmala UI (`C:\Windows\Fonts\Nirmala.ttc`) | Yes | Test only for now | Microsoft Windows font EULA: **legal must confirm** before using it for training images | Ships with Windows | Renders correctly, no missing characters on the test page (2026-12-22, needs Bangla reader) |
| Noto Serif Bengali | Yes | Other | OFL (verify) | | |
| Hind Siliguri | Yes | Other | OFL (verify) | | |
| Mukti | Yes | Other | TBD | | |

The final "main fonts" (70% of lines) are the 2–3 closest to real card print, picked by side-by-side comparison (Bangla plan Step 5).

**Rendering check (before generating anything):**
- `PIL.features.check("raqm")` must be `True`. On Windows, run `python scripts/setup_fribidi.py` once, and call `data_gen.text_render.enable_bangla_shaping()` before importing `PIL.ImageFont`.
- Render the test pages: `python -m data_gen.render_test_page` → one image per font in `data/samples/render_test/`. Part A checks letters (alphabet, conjuncts, phalas, normalization pairs, punctuation, A–Z); Part B shows card-like lines. Missing characters are listed in red at the top. `00_no_shaping.png` shows what broken Bangla looks like, for comparison.
- A Bangla reader must approve the page for every font we keep.
- A font with missing characters can only draw lines that don't use them. The generator must check this per line.
