# Fonts

Font files (`*.ttf`, `*.otf`) and their license texts (`licenses/`) are **gitignored**.
Get the open-license ones with `python scripts/download_fonts.py` (pinned, checked by sha256).
Fill in the license column before using any font. Copy the result into `LICENSES.md`.

## Status (checked 2026-12-22)

"Missing" = characters of the test page the font cannot draw (shown as boxes). The generator must
skip a font for any line that uses one of its missing characters.

| Font | File(s) | Unicode? | License | Source (pinned) | Missing on test page | Status |
|---|---|---|---|---|---|---|
| **Kalpurush** | `Kalpurush.ttf` | Yes | **OFL-1.1** | github.com/potasiyam/Kalpurush @212bef1, `release/Kalpurush0.258ship.ttf` | none | Downloaded. Looks right (Claude check); needs Bangla reader |
| **Hind Siliguri** (Regular, Medium, SemiBold, Bold) | `HindSiliguri-*.ttf` | Yes | **OFL-1.1** | github.com/google/fonts @ba5b6e5, `ofl/hindsiliguri` | none | Downloaded; needs Bangla reader |
| **Noto Sans Bengali** (variable weight + width) | `NotoSansBengali-Variable.ttf` | Yes | **OFL-1.1** | github.com/google/fonts @ba5b6e5, `ofl/notosansbengali` | none (this Google Fonts build has Latin and punctuation, unlike the static Noto build tried in Step 1) | Downloaded; needs Bangla reader |
| **Noto Serif Bengali** (variable weight + width) | `NotoSerifBengali-Variable.ttf` | Yes | **OFL-1.1** | github.com/google/fonts @ba5b6e5, `ofl/notoserifbengali` | none | Downloaded; needs Bangla reader |
| **Mukti** (Regular, Bold) | `Mukti-Regular.otf`, `Mukti-Bold.otf` | Yes | **GPL-3.0-or-later WITH font exception** | freebangfont.nongnu.org/dl (not versioned: pinned by sha256). License text from github.com/mitradranirban/fonts-mukti @5c7ec1e | **A–Z, a–z** (Bangla-only lines) | Downloaded. Notes for the Bangla reader: ঙ্ক্ষ (আকাঙ্ক্ষা) and হ্ণ show a visible hasant; ত্+ZWJ draws broken (no problem: `normalize()` always turns it into ৎ first) |
| **Arimo** (variable weight) | `Arimo-Variable.ttf` | Latin only | **OFL-1.1** | github.com/google/fonts @ba5b6e5, `ofl/arimo` | all Bangla (English font) | Downloaded. Same letter widths as Arial: for the English fields |
| **Nikosh** | — | Yes | **Unclear. A mirror says CC BY-NC-ND 3.0 (non-commercial)**. Made by the Bangladesh Election Commission, which also issues the NID, so it is a strong candidate for the real card font | No official download page found | — | **Not downloaded. Legal must confirm** we may use it for training images |
| **SolaimanLipi** | — | Yes | GPL (Ekushey; older release, before Ekushey moved to OFL) | ekushey.org / omicronlab.com | — | Not downloaded. Probably fine for drawing training images (the GPL covers the font, not pictures drawn with it); **legal to confirm** |
| **Siyam Rupali** | — | Yes | Unclear (GPL with font exception on one mirror) | omicronlab.com | — | Not downloaded. **Legal to confirm** from the license inside the official download |
| **SutonnyMJ** | — | **No, Bijoy encoding** | **Commercial** (Bijoy / Ananda Computers) | Only with a paid Bijoy license | — | **Not downloaded.** Needs a licensed copy from the office. Converter: `data_gen/unicode_to_bijoy.py`; labels stay Unicode |
| **OCR-B** (for the MRZ lines on smart cards) | — | Latin only | Unclear: CTAN `ocr-b` / `ocr-b-outline` = "free license not otherwise listed"; the original notice says "free non commercial use"; Matthew Skala's digitization is public domain | ctan.org/pkg/ocr-b-outline | — | Not downloaded. **Legal to confirm** |
| Nirmala UI (`C:\Windows\Fonts\Nirmala.ttc`) | (Windows) | Yes | Microsoft Windows font EULA | Ships with Windows | none | Test page only. **Legal must confirm** before using it for training images |

**Picking the 2–3 "main" fonts** (70% of lines) needs a side-by-side look at real cards, at the
office (Bangla plan Step 5). Until then the pilot uses the open fonts above. If Nikosh or SutonnyMJ
turn out to be the real card fonts, getting them cleared is the most useful font task.

## Rendering check (before generating anything)

- `PIL.features.check("raqm")` must be `True`. On Windows, run `python scripts/setup_fribidi.py` once, and call `data_gen.text_render.enable_bangla_shaping()` before importing `PIL.ImageFont`.
- Render the test pages: `python -m data_gen.render_test_page` → one image per font in `data/samples/render_test/`. Part A checks letters (alphabet, conjuncts, phalas, normalization pairs, punctuation, A–Z); Part B shows card-like lines. Missing characters are listed in red at the top. `00_no_shaping.png` shows what broken Bangla looks like, for comparison.
- A Bangla reader must approve the page for every font we keep.
- A font with missing characters can only draw lines that don't use them. The generator must check this per line.
- Bijoy fonts (file name ending in `MJ`, e.g. `SutonnyMJ.ttf`): drop the licensed file here and run the test page. Each line is converted with `data_gen/unicode_to_bijoy.py`; lines with English letters or forms Bijoy cannot hold (র‍্য, ক্ষ্ম, visible hasant) are left out and listed. The generator must call `can_draw_in_bijoy(line)` before using a Bijoy font, and draw the English parts with another font. If letters look wrong, try `flavour="classic"` (older SutonnyMJ files).
- Always draw `normalize()`d text (some fonts, e.g. Mukti, break on the old ত্+ZWJ form of ৎ).
- Variable fonts (`*-Variable.ttf`) hold every weight in one file. Pillow: `font.set_variation_by_axes([weight])` or `font.set_variation_by_name("Bold")`.
