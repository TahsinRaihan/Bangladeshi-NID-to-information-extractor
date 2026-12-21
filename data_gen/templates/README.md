# Card Templates

Execution Plan Step 11.

- **Template images (`*.png`) are gitignored.** They are made from real cards, even after personal data is erased. Keep them on the secure server.
- **Layout files (`*.json`) are tracked.** They hold no personal data.

## One template per card variant

`smart_front`, `smart_back`, and one per old-card print variant (`old_front_v1`, `old_back_v1`, ...).

## How to make one

1. Take the cleanest consented photo or scan of that card variant.
2. Flatten it to **1600 × 1009 px**.
3. Erase all personal text, the portrait, signature and barcode. Keep printed labels, logos and background.
4. Save `<variant>.png` (local only) and `<variant>.json` (tracked).

## Layout JSON format

```json
{
  "variant": "old_front_v1",
  "card_class": "old_front",
  "size": [1600, 1009],
  "fields": {
    "name_bn":  {"box": [x1, y1, x2, y2], "font": "SutonnyMJ", "size_px": 40, "color": "#111111", "align": "left"},
    "nid_no":   {"box": [x1, y1, x2, y2], "font": "Arial", "size_px": 44, "color": "#C00000", "align": "left"},
    "portrait": {"box": [x1, y1, x2, y2]}
  }
}
```

Field names must match `nid/fields.py`.
