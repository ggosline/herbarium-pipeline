# Flora ↔ classifier link — handoff

Status as of 2026-09-29. Written on the Windows side (no git credentials, no
Anthropic API key there); continue from the Linux boot, where E: is `/mnt/e`.

## State

- Commit `f88aa34` on `main` adds `flora_link.py` and `second_opinion.py`.
  **Not pushed** — `main` is 1 ahead of `origin/main`. First thing: `git push origin main`.
- Outputs for Diospyros are in `/mnt/e/Diospyros/review/flora_link/`
  (model_classes, blind_spots, citations, citation_matches, flora_verified,
  reranked, summary.md). `second_opinion.py` has only been dry-run: no API
  calls made, nothing spent.
- Tested on Windows with pandas 3.0 + anthropic 1.9 in a throwaway venv, not
  yet in `p12`. `second_opinion.py` needs `pip install anthropic` (deliberately
  not in pyproject.toml — changing it rebuilds the pod image).

## What the scripts do

`flora_link.py` (read-only on the wiki and the project):
- `names` — model classes ↔ flora wiki pages; blind spots (flora taxa the
  model cannot predict).
- `citations` — specimens cited in the flora (Specimens examined, types)
  matched to GBIF by collector surname + number → `flora_verified.csv`
  (sheets with a flora determination), indets the flora names, GBIF/flora
  disagreements. Matches with conflicting initials are flagged and kept out
  of the verified set.
- `rerank` — top-5 re-ranked by range fit (GBIF records + wiki countries,
  half country / half region, own record left out), plus blind-spot
  candidates (flora "compares with" links, or the class the model files the
  species' own sheets under; country must be in its recorded range).
- `all` — all three.

`second_opinion.py` — sends Claude Opus 5.5 the sheet, the candidates
(alphabetical, no scores) and their flora descriptions + plates; gets per-
candidate consistent/inconsistent/cannot_tell with characters,
`best_match`, `outside_candidates`, and `label_name_seen` (to audit label
leakage). Server-side refusal fallback (`fallbacks: "default"`) is on.
Resumable via `second_opinion.jsonl`.

## Diospyros results so far

- 43/91 model classes have a wiki page (the other 48 are outside Lower Guinea).
- 11 blind spots, incl. *D. moutsambotei* (2025 split from *D. ferrea*),
  *D. onanae*, *D. platanoides*.
- 432 citations parsed, 250 matched to GBIF → 668 flora-verified imaged
  sheets; 50 indets named by the flora; 14 gatherings where GBIF's name
  differs from the flora's.
- Re-rank, top-1 accuracy:

  | w | GBIF labels | flora-verified |
  |---|---|---|
  | 0 | 73.0% | 69.1% |
  | 0.25 | 76.9% | 74.6% |
  | 0.5 (default) | 76.2% | 75.3% |
  | 1 | 73.3% | 72.4% |

  Optimistic: labels are mostly training images and ranges come from the
  same GBIF records.

## Next steps

1. Push.
2. Re-run `flora_link.py all` in `p12` to confirm it behaves the same there:

   ```bash
   cd /mnt/e/herbarium-pipeline
   python flora_link.py all --wiki /mnt/e/flora-ocr/wiki \
     --nameslist /mnt/e/Diospyros/runs/nameslist.json \
     --specsin /mnt/e/Diospyros/specsin.csv \
     --gbif /mnt/e/Diospyros/GBIF-Africa-Feb2025.csv \
            /mnt/e/Diospyros/GBIFLeiden/occurrence.csv \
            /mnt/e/Diospyros/GBIFMeise/occurrence.csv \
            /mnt/e/Diospyros/GBIFParis/occurrence.txt \
     --predictions /mnt/e/Diospyros/review/predictions.csv \
     --out /mnt/e/Diospyros/review/flora_link
   ```

3. Calibration run of the second opinion (~$2–4): 20 flora-verified sheets.
   Needs `ANTHROPIC_API_KEY` or `ant auth login`.

   ```bash
   python second_opinion.py --wiki /mnt/e/flora-ocr/wiki \
     --reranked /mnt/e/Diospyros/review/flora_link/reranked.csv \
     --images /mnt/e/Diospyros/images_cropped \
     --out /mnt/e/Diospyros/review/flora_link \
     --select verified --limit 20
   ```

   Check: agreement with the flora determination; how many sheets had a
   legible name (`label_name_seen`) and whether those verdicts leaned on it;
   how often fine characters (glands, hairs) come back cannot_tell; actual
   cost per sheet (the $ estimate's output side is a guess).
4. If calibration looks sound: indets (default selection, `--limit 20`, then
   more). All 317 qualifying indets estimated at $28–59.

## Open issues / ideas

- Sheets are sent at ~1.15 MP. If fine characters come back cannot_tell, add
  zoomed leaf crops alongside the whole sheet.
- 4 described Diospyros pages in the wiki lost their specimen lists
  (e.g. *D. mespiliformis*, *D. zenkeri*); listed in `summary.md`. A
  flora-ocr fix, not a pipeline one.
- ~42% of citations don't match GBIF, mostly Paris sheets whose export has no
  collector numbers (only `fieldNumber` on ~20%).
- `predictions.csv` for Diospyros predates the `top{k}_genus` columns; 5,341
  of 9,459 rows are `flagged`, too many for triage — check the threshold.
- Accuracy numbers need a real held-out split: keep `flora_verified.csv`
  sheets out of the next training run.
- *D. blancoi*, *D. cleistantha*, *D. whitei* never trigger as blind-spot
  candidates (nothing links them to a model class).
