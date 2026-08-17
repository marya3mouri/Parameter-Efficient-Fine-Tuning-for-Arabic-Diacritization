# DATA_CARD.md

**Generated:** 2026-06-08 19:17 UTC

## Dataset

- **Source:** Misraj/Sadeed_Tashkeela (HuggingFace Hub)
- **Task:** Arabic Text Diacritization (Tashkeel)
- **License:** CC BY 4.0

## Splits

| Split     | Examples  | Purpose       |
|-----------|-----------|---------------|
| Train     | 80,000 | Fine-tuning   |
| Val       | 5,000 | Early stopping |
| Test      | 5,000 | Final evaluation |
| **Total** | **90,000** |              |

## Statistics

| Metric                  | Value                                              |
|-------------------------|----------------------------------------------------|
| Avg source words        | 51.5 ± 16.4 |
| Avg target words        | 51.5 ± 16.4 |
| Avg source chars        | 268.3 ± 84.5 |
| Avg target chars        | 445.5 ± 141.9 |
| Min / max source words  | 2 / 511                 |
| Avg diacritics / word   | 3.43                                 |

## Preprocessing

1. Downloaded from HuggingFace Hub (`42` seed, revision=main)
2. All splits merged into a single corpus
3. **Filter — min length:** 15 characters (source and target)
4. **Filter — diacritics:** target must contain at least one haraka
5. **Filter — skeleton match:** `strip_diacritics(target_word) == source_word`
   for every word pair
6. Deterministic shuffle + split (seed=42)

## Schema

| Column   | Description               |
|----------|---------------------------|
| `source` | Undiacritized Arabic text |
| `target` | Fully diacritized text    |

**Invariant:** `strip_diacritics(target_word) == source_word` for all word pairs.
