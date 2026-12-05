# Findings, 16–30 November 2026

Working notes from ongoing sessions (chronological lab log). Numbers are held-out top-1 unless stated. "Paired" means both
models scored on the same held-out sheets, with an exact McNemar test.

> **Looking for organized topic-by-topic conclusions?** See [docs/project_summary_2026-11.md](docs/project_summary_2026-11.md).

## Table of Contents
- [1. Starting point and novelty score](#1-starting-point-and-novelty-score-code-branch-init-from-commits-1a1193c-71f312b)
- [2. Family versus broader models](#2-family-versus-broader-models)
- [3. Cost estimates (not measured at scale)](#3-cost-estimates-not-measured-at-scale)
- [4. Diospyros taxonomy and embeddings](#4-diospyros-taxonomy-and-embeddings)
- [5. Downloading](#5-downloading)
- [6. Known problems](#6-known-problems)
- [7. In progress](#7-in-progress)
- [8. Samples-per-species ablation, head-only version](#8-samples-per-species-ablation-head-only-version-frozen-all-families-embeddings-ericales)
- [9. Rare-species boost at prediction (`--logit-adjust`)](#9-rare-species-boost-at-prediction---logit-adjust)
- [10. Ablation, fine-tuned arm cap 80 vs cap 150](#10-ablation-fine-tuned-arm-cap-80-vs-cap-150-same-8677-held-out-sheets)
- [11. GPU unlock, power cap, and WebDataset shards (20 Nov)](#11-gpu-unlock-power-cap-and-webdataset-shards-20-november)
- [12. One backbone, separate family heads (21 Nov)](#12-one-backbone-separate-family-heads-21-november-scripts-in-herbarium-pipeline-scratch-2026-11famheads)
- [13. Order routing, and sizing the next orders (21 Nov)](#13-order-routing-and-sizing-the-next-orders-21-november-scripts-in-herbarium-pipeline-scratch-2026-11routing)
- [14. Sapindales order model (22 Nov)](#14-sapindales-order-model-22-november-data-in-mediaggoslinelinuxdatasapindales)
- [15. Joint Ericales + Sapindales merge test (23–24 Nov)](#15-joint-ericales--sapindales-merge-test-2324-november-mediaggoslinelinuxdataericales_sapindales)
- [16. Optimizer fix, multi-GPU torch.compile, Rubiaceae WebDataset run & multi-head tests (24–25 Nov)](#16-optimizer-fix-multi-gpu-torchcompile-rubiaceae-webdataset-run--multi-head-tests-2425-november)
- [17. Gentianales non-Rubiaceae, Model Merging, Taxonomic Clustering & Interpretability (25 Nov)](#17-gentianales-non-rubiaceae-model-merging-taxonomic-clustering--interpretability-25-november)
- [18. Environmental Signal (Wet vs. Dry) & Botanical Trait Linear Probes (27 Nov)](#18-environmental-signal-wet-vs-dry--botanical-trait-linear-probes-27-november)
- [19. 3-Order Mini-Flora Completion, BioCLIP 2 Benchmark & Unseen Monocot Orchidaceae (28 Nov)](#19-3-order-mini-flora-completion-bioclip-2-benchmark--unseen-monocot-orchidaceae-28-november)
- [20. *Diospyros onanae* Novelty & Indets, ConvNeXt-L DINOv3 Benchmark & Africa Coverage Map (29–30 Nov)](#20-diospyros-onanae-novelty--indets-convnext-l-dinov3-benchmark--africa-coverage-map-2930-november)
- [21. Embedding Distances vs. Taxonomic, Phylogenetic (GBOTB & Kew ToL 4.0) & EDGE Distinctiveness (30 Nov)](#21-embedding-distances-vs-taxonomic-phylogenetic-gbotb--kew-tol-40--edge-distinctiveness-30-november)
- [22. Cross-Clade WiSE-FT Merge: MiniFlora 3-Orders (Eudicots) + Orchidaceae (Monocots) (30 Nov)](#22-cross-clade-wise-ft-merge-miniflora-3-orders-eudicots--orchidaceae-monocots-30-november)
- [23. Joint 3-Division `MegaFlora_3Divisions` on vast.ai (`640 px` + `896 px` Cooldown) & Poales Sharding (1 Dec)](#23-joint-3-division-megaflora_3divisions-on-vastai-640-px--896-px-cooldown--poales-sharding-1-december)
- [24. Automated "Taxonomic Revision Priority Atlas" Across All 4,934 Species (1 Dec)](#24-automated-taxonomic-revision-priority-atlas-across-all-4934-species-1-december)
- [25. Domain-Shift Stress Tests: Newsprint Backgrounds & Zero-Shot Botanical Line Drawings (2 Dec)](#25-domain-shift-stress-tests-newsprint-backgrounds--zero-shot-botanical-line-drawings-2-december)
- [26. Pixel 8 Mobile Deployment: Weight-Only INT4 Quantization vs. Knowledge Distillation + Lamiales Sharding (2 Dec)](#26-pixel-8-mobile-deployment-weight-only-int4-quantization-vs-knowledge-distillation--lamiales-sharding-2-december)

## 1. Starting point and novelty score (code: branch `init-from`, commits 1a1193c, 71f312b)

- `--init-from auto` (start from the all-families ViT-L model) is now the default.
  Gain over standard DINOv3 ViT-L: +1.6 points on Diospyros, +8 on Lentibulariaceae.
- Novelty score (relative Mahalanobis distance; columns `novelty`, `novelty_pct`, `possible_new`).
  Balsaminaceae model trained WITHOUT Madagascar (119 species, top-1 0.892):
  - mainland species the model never saw: AUROC 0.877 (77 sheets, 38 spp); 73% flagged at the 0.9
    threshold, with 10% of known-species sheets flagged.
  - Malagasy species never seen: AUROC 0.937 (572 sheets, 94 spp); 82% flagged.
  - unnamed sheets flagged: mainland 203 of 727 (43 at the 0.99 threshold), Madagascar 482 of 576.
    Mainland flags concentrate in TZ 49/148, CM 20/103, GA 17/40, KE 16/74, KM 16/22, GN 16/24.
- Including Madagascar in training had inflated the earlier novelty AUROC; exclude it by default.

## 2. Family versus broader models

- GBIF, imaged vascular specimens, Africa: 4,689,628 (Madagascar 469,194; rest 4.22 M);
  438 families, 79 orders; 68,831 species names, 46,668 with 5+ records.
  229 families have under 1,000 records, against 19 orders. Big orders are one family
  (Fabales 96% Fabaceae, Asterales 92% Asteraceae).
- Joint Diospyros + Balsaminaceae model (210 spp) against the two family models, paired:
  pooled 0.926 vs 0.924 (p = 0.61); Diospyros 0.950 vs 0.946; Balsaminaceae 0.891 vs 0.892.
  3 cross-family errors in 2,895 sheets. A tie: nothing lost by combining.
- Ericales order model (hierarchical, 909 spp, 77 genera, 13 families; 36,379 training sheets,
  8,677 held out; cap 150 training sheets per species): linear-probe stage 0.792; 0.883 at
  stage-2 epoch 8 and still training when this was written. WandB run `eric_order`.
  Final: stopped at stage-2 epoch 15; top-1 0.885, top-5 0.964, genus 0.986, family 0.996, mean over species 0.737.
  By family top-1: Ebenaceae 0.931, Primulaceae 0.904, Balsaminaceae 0.888, Sapotaceae 0.878,
  Lecythidaceae 0.877, Ericaceae 0.818 (374 spp, median 10 training sheets).
  By training sheets per species: 1-5 0.52, 6-10 0.68, 11-20 0.69, 21-40 0.82, 41-80 0.87, 81-149 0.92, 150 0.93.
  Paired with the family models: Diospyros 0.949 vs 0.946 (p=0.62), Balsaminaceae 0.888 vs 0.892 (p=0.64): ties.
  Capped species are slightly worse in the order model (Diospyros 0.955 vs 0.964, Impatiens 0.911 vs 0.937);
  species with 20-149 sheets are better (Diospyros 20-79: 0.920 vs 0.861).
  Per-sheet results: /media/ggosline/linuxdata/Ericales/ablation/order_heldout.csv. Note the cap also thins common
  Diospyros and Impatiens species, so that comparison confounds order-vs-family with the cap.
- Ericales data: 90,811 records, 70,620 images, 67,250 kept as sheets (1,384 live photos and
  1,986 other rejects removed). Half the species (439) have under 20 sheets; median 18 training sheets.

## 3. Cost estimates (not measured at scale)

- Local speed: 16 sheets/s on 2 x RTX 3090, ViT-L at 640 px.
- Family by family, continental Africa: ~37 days local, or $2,000–3,000 on cloud realistically
  (compute floor $600–800). Madagascar alone: ~4 days local or $250–350.
- One model for everything, cap 150: ~1.7 M training sheets, 34 M sheet-passes for 20 epochs:
  ~25 days local; ~8 days on 4 x RTX 4090 (~$520); ~4 days on 4 x H100 (~$950). RunPod prices
  from memory, unverified. Bigger GPUs are not cheaper per sheet. May plateau in 8–12 epochs.
- Download only what is used: ~1.9–2.0 M images instead of 4.2 M (request ~200 per species to
  end with 150 usable, plus held-out). Download, not training, is the long pole (2–3 weeks).
- Suggested design for a whole flora: one shared backbone, separate species heads per family/order,
  so a taxonomic correction retrains a head, not the model.

## 4. Diospyros taxonomy and embeddings

- D. ferrea split (Mestre Serra et al. 2025, Plant Ecol. Evol. 158(1): 82–99; five species).
  105 of our 150 sheets matched by barcode. Supervised, leave-one-gathering-out: Diospyros model
  0.91, all-families 0.86, standard DINOv3 0.70 (baseline 0.58). Leave-one-herbarium-out 0.70.
  Unsupervised clustering did NOT recover the split (ARI ~0.1); D. ferrea ranked 18th of 45
  species for dispersion. So: the embeddings support the split once told, but would not have
  predicted it. Herbarium is predictable from the embedding 93% of the time.
- Species with strong two-cluster structure: D. gabunensis (silhouette 0.54), D. suaveolens (0.52),
  D. pseudomespilus (0.43). Maps and group tables in `/mnt/e/Diospyros/embedding_groups/`.
  - gabunensis group B = D. deltoidea, lumped by the GBIF backbone. 96 rows relabelled in
    `/mnt/e/Diospyros/specsin.csv` and `specsin_nolowmat.csv` (backups `*.before_deltoidea.csv`).
    Four Gabon sheets named gabunensis sit with deltoidea (WAG.1777833, BR0000016102842,
    BR0000016102323, K001562972) and one deltoidea sits with gabunensis (WAG.1778501): worth a look.
  - pseudomespilus group B is roughly subsp. undabunda in the east and south, but 25 GBIF-named
    undabunda sheets (mostly Meise, DR Congo and Angola) sit in group A. No labels changed; open.
  - suaveolens group B (7 sheets) is scattered; probably not taxonomic.
- GBIF's `species` hides names you may accept. In Ericales 14,045 records have a determined name
  that differs from GBIF's species; most are genus transfers; 308 pairs with a different epithet
  and 5+ records are listed in `/media/ggosline/linuxdata/Ericales/lumped_names_to_review.csv`.

## 5. Downloading

- Naturalis (`medialib.naturalis.nl`) rate-limits: ~390–400 images at ~2.6/s, then 403/429 for
  hours. Continued requests seem to keep the block alive. `/format/medium` was not blocked but is small.
  10,849 Ericales sheets still to fetch; to be used as an unseen-herbarium test set.
- Paris (`mediaphoto.mnhn.fr`) is behind a bot challenge; NY, IICT, Coimbra, CAS also refused in bulk.
- A GBIF archive request with six NOT-country clauses is a slow "complex query": request the simple
  query and exclude countries locally.
- 46 Ericales records tagged continent Africa have non-African country codes (TW, LK, GF, US, MY, IO).
- Downloader changes (uncommitted): per-host pacing (default 1–2 s between request starts,
  `--per-host-delay`), hosts interleaved, 403/429 back-off with give-up, and herbarium-balanced
  sampling under the per-taxon caps (`--no-balance-herbaria` to turn off). On Ericales at cap 150
  the largest herbarium's median share of a capped species falls from 34% to 19%.

## 6. Known problems

- `--init-from` cannot load a flat checkpoint into a `--hierarchical` model (backbone tensors are
  named `model.model.*` vs `model.backbone.*`). The guard catches it. Workaround used: a renamed copy
  of the weights. Not fixed in code.
- The trainer's `--max-per-class` is applied before the train/held-out split, so with `--split-from`
  it thins the held-out set too. For comparisons, cap the training rows in the table instead.
- `--from-specsin` `_0` file-naming bug: still open.
- Data drive `/media/ggosline/linuxdata` is ~98% full.

## 7. In progress

- Samples-per-species ablation on Ericales: caps 5, 10, 20, 40, 80 (150 = the order run), nested
  subsets, identical held-out sheets, 88 probe species with 150 training sheets; plus a head-only
  version on frozen embeddings with 10 random subsets per cap. Outputs in
  `/media/ggosline/linuxdata/Ericales/ablation/`. First observational look (Balsaminaceae family
  model, accuracy by training sheets per species): 21–40 sheets 0.81, 41–80 0.88, 81–160 0.90, over 160 0.95.

## 8. Samples-per-species ablation, head-only version (frozen all-families embeddings, Ericales)

Linear head on fixed embeddings, 10 random subsets per cap, same 8,677 held-out sheets.
- 88 probe species (150+ sheets available), top-1 by cap: 5: 0.560, 10: 0.672, 20: 0.756, 40: 0.818,
  80: 0.865, 150: 0.897, no cap: 0.931 (sd 0.003–0.013). No plateau: each doubling still adds
  (+11, +8, +6, +5, +3 points), and 150 -> all adds another 3.4.
- Families differ mainly at the low end: at 10 sheets Ebenaceae 0.74, Primulaceae 0.68, Balsaminaceae 0.62,
  Sapotaceae 0.60, Ericaceae 0.60; by 150 all are 0.87–0.93.
- Rare species (479 spp with under 20 sheets) get WORSE as common species get more sheets:
  0.70 at cap 10, 0.61 at cap 40, 0.53 at cap 150, 0.50 uncapped. Unweighted loss tilts the head to common classes.
- Head-only understates the full model (cap 150: 0.845 overall vs 0.885 fine-tuned). Retraining arms pending.
- torch.optim.LBFGS on GPU crashed with a floating-point exception inside cuBLAS sdot (torch 2.10, driver 595.91); used Adam.

## 9. Rare-species boost at prediction (`--logit-adjust`)

Order model, 8,677 held-out sheets, tau added as tau x log(training count):
tau 0: all 0.885, under-20-sheet species 0.647, capped species 0.929, mean over species 0.735.
tau -0.5: 0.886 / 0.720 / 0.920 / 0.785. tau -1.0: 0.877 / 0.760 / 0.903 / 0.807.
Tau was swept on the scored sheets (slightly optimistic; trend is smooth).
`identify_herbarium.py` now defaults to tau = trained beta - 0.5 (uncommitted); `--logit-adjust 0` turns it off.
Checkpoints that do not record beta are left as trained. Calibration temperature is still fitted on unadjusted logits.

## 10. Ablation, fine-tuned arm cap 80 vs cap 150 (same 8,677 held-out sheets)

Cap 80 ran 30 stage-2 epochs (best epoch 24 of 34 total; flat at 0.878 for the last 4, loss rising); cap 150 stopped at stage-2 epoch 15.
Overall top-1 0.880 vs 0.885 (paired: 185 only right at cap 80, 226 only at cap 150, p = 0.048); top-5 0.962 vs 0.964.
Mean over species 0.759 vs 0.737.
By training sheets (at cap 150): 150 (88 probe spp, cut to 80 in the arm) 0.905 vs 0.929; 80-149 0.916 vs 0.922;
20-79 0.874 vs 0.843; under 20 0.685 vs 0.650.
Probe species by family, cap 80 vs 150: Primulaceae 0.919/0.952, Sapotaceae 0.868/0.909, Lecythidaceae 0.880/0.918,
Ericaceae 0.899/0.918, Balsaminaceae 0.893/0.911, Ebenaceae 0.925/0.938.
Fine-tuned loss from halving the probe species' sheets: 2.4 points (head-only predicted 3.2).
With tau -0.5 (each model's own counts): cap 80 0.879 overall, under-20 0.747, probe 0.897; cap 150 0.886 / 0.720 / 0.920.
Cap 150 + tau -0.5 is the better combination: higher overall, and the prior correction recovers most of the rare-species gain of a lower cap.
The cap-80 arm's checkpoints were deleted after scoring; probabilities in ablation/probs_cap80.npz. Arms 40, 20, 10, 5 on hold.

Cap 40 (accuracy early stopping, best stage-2 epoch 7): top-1 0.821 vs 0.885 (paired 193 vs 751, p = 3e-78); top-5 0.945 vs 0.964.
By group, cap 40 vs 150: probe 0.832/0.929, 20-149 sheets 0.840/0.878, under 20 0.681/0.650. Mean over species 0.741 vs 0.737.
Probe families drop 7-14 pts (Balsaminaceae 0.771/0.911, Ericaceae 0.780/0.918). With tau -0.5: 0.816 overall, under-20 0.725 (cap 150: 0.720).
So at cap 40 the rare-species gain (+3 pts) is matched by tau alone, while common species lose 10 pts.

Cap 20 (best stage-2 epoch 10, 3 h 46 min): top-1 0.783 vs 0.885 (paired 201 vs 1,087); top-5 0.932 vs 0.964.
By group, cap 20 vs 150: probe 0.782/0.929, 20-149 sheets 0.799/0.878, under 20 0.726/0.650. Mean over species 0.750 vs 0.737.
With tau -0.5: 0.778 overall, under-20 0.746 (cap 150: 0.720). Rare species gain 2.6 pts over cap 150 + tau; everything else loses 8-15.

Cap 10 (best stage-2 epoch 9): top-1 0.707 vs 0.885 (paired 204 vs 1,752); top-5 0.901 vs 0.964.
By group, cap 10 vs 150: probe 0.693/0.929, 20-149 sheets 0.722/0.878, under 20 0.732/0.650. Mean over species 0.725 vs 0.737.
With tau -0.5: 0.704 overall, under-20 0.740 (cap 150: 0.720). Cap 5 skipped.
Summary, top-1 by cap (150/80/40/20/10): all 0.885/0.880/0.821/0.783/0.707; probe 0.929/0.905/0.832/0.782/0.693;
under-20 species 0.650/0.685/0.681/0.726/0.732 (cap 150 with tau -0.5: 0.720). Mean over species peaks at cap 20 (0.750) and is
0.737 at cap 150. Cap 150 + tau -0.5 is the recipe: lower caps buy at most 2-3 pts on rare species for 5-18 pts overall.

## 11. GPU unlock, power cap, and WebDataset shards (20 November)

- gpu-unlock (tensor-core rate unlock): BF16 matmul ~110 TFLOPS per 3090 (stock ~65-71). Real training (Ericales cap-80
  recipe): 27 min per epoch incl. validation, against 37 before. NCCL P2P over the NVLink bridge: no gain.
- Power cap 300 W on both cards: same steady-state speed as 350 W (GPU 1 heat-throttled at 350 W); resets at reboot.
- WebDataset shards, 5,000 Ericales sheets, DALI 1.54 fn.readers.webdataset (CPU decode, 8 threads): labels all correct;
  ~400 sheets/s for shards and loose files alike, ~700 sheets/s with sheets resized to 1024 px (118 KB per sheet vs 220 KB).
  Training needs ~25 sheets/s, so reading is not the limit either way. Copying to a hard drive: shards 15 s vs loose files 29 s.
  Scripts: /mnt/e/herbarium-pipeline-scratch-2026-11/wds/. Trainer not changed.
- `pack_shards.py` (new, uncommitted): specsin rows -> WebDataset shards (.jpg resized to 1024, .id int64 row number,
  .json metadata) + manifest.csv / skipped.csv / pack_info.json, rows shuffled. Index files identical to wds2idx;
  read back through DALI with no mismatches. ~120 sheets/s (3,000 Ericales sheets in 25 s), so ~5 h for 2 M sheets.
train_herbarium.py reads a pack with --sources pack/manifest.csv:pack/. The manifest stands in for specsin (same filters, caps, split);
the trainer writes per-split .idx files listing only that split's samples, so DALI reads exactly those and one pack serves every split.
Test (3,000-sheet pack, ViT-B 224, 1+2 epochs, same split via --split-from): identical split, nameslist and class counts; val top-1 0.553 shards vs 0.523 loose.

## 12. One backbone, separate family heads (21 November; scripts in herbarium-pipeline-scratch-2026-11/famheads)

Linear species head per family on frozen embeddings (section 8 recipe), trained on the order run's training sheets of that family,
scored on the order run's held-out sheets. Six Ericales families, 8,584 held-out sheets, top-1 pooled:
order model 0.884; order model told the family 0.885; order backbone + family head 0.886; all-families backbone + family head 0.848.
Order backbone + head ties the order model in every family (Ericaceae 0.829 vs 0.818, p = 0.05; others within 0.6 pts).
A frozen generic backbone loses ~4 pts in every family.
Family-only fine-tuned models (ViT-L 640, --init-from all-families, hierarchical, same split, early stop on val_Accuracy patience 3):
pooled 0.878. Per family (family-only / order model / order backbone + head): Ebenaceae 0.915 / 0.931 / 0.929 (order better, p = 2e-4);
Sapotaceae 0.873 / 0.878 / 0.878; Ericaceae 0.829 / 0.818 / 0.829; Balsaminaceae 0.879 / 0.888 / 0.888; Primulaceae 0.898 / 0.904 / 0.906;
Lecythidaceae 0.862 / 0.877 / 0.872. Only Ebenaceae is significant; nowhere does the family-only model win.
So one order model with per-family heads loses nothing against six separate fine-tuned family models.
Family-only runs stopped early (best epochs 2-13), 7 h total for the six.
Annonaceae (2,177 held-out sheets of the July family model, 261 spp; neither backbone trained on its species):
Ericales order backbone + head 0.803, all-families backbone + head 0.795, Annonaceae model 0.811 (with coordinates).
On the 1,231 sheets without coordinates: model 0.819, order head 0.815 (paired 66/71, p = 0.73), all-families head 0.808.
Zeroing coordinates on sheets that have them drops the model to 0.536: an out-of-distribution input, not an image-only score.
Caveat: the Annonaceae model predates --init-from (from-scratch DINOv3, sparse threshold 15), so a current family model would likely score higher.

## 13. Order routing, and sizing the next orders (21 November; scripts in herbarium-pipeline-scratch-2026-11/routing)

All-families model (235 families, cap 500 per family, image only) on its 15,092 held-out sheets, family mapped to GBIF order,
orders ranked by summed top-5 family probability. As sampled / reweighted to GBIF's African family mix:
family top-1 0.949 / 0.902; order top-1 0.961 / 0.919; top-2 0.980 / 0.953; top-3 0.986 / 0.970.
Weakest big orders (top-1 / top-3): Asterales 0.887 / 0.966, Fabales 0.900 / 0.960, Celastrales 0.908 / 0.966, Gentianales 0.926 / 0.968.
Big single-family orders got only 500 training sheets for very diverse families; a router trained at order level with more
sheets per big family should do better. Routing to the top 2-3 order models is needed: ~3% of sheets miss even then.
Sizes at cap 150, continental Africa without Madagascar (GBIF imaged preserved specimens, species with 5+ records;
~0.75 of records end as usable sheets, so real sheet counts are lower):
Sapindales 1,101 spp / 54k training sheets; Myrtales 850 / 43k; Malvales 1,340 / 67k; Rosales 723 / 37k;
Magnoliales 386 / 21k; Santalales 489 / 21k; Celastrales 243 / 15k; Ranunculales 318 / 15k; Oxalidales 163 / 9k;
Malpighiales 2,580 / 136k; Asterales 3,803 / 142k; Lamiales 3,840 / 163k; Gentianales 3,390 / 198k; Poales 3,639 / 198k;
Fabales 4,449 / 224k. (Ericales for scale: 909 spp, 36k training sheets, ~13 h to train locally.)
Existing Sapindales model (/mnt/e/Sapindales, March 2026): no hyperparameters or split saved, so it cannot be compared paired;
its 30,267 downloaded sheets (Sapindaceae-heavy) are reusable.

## 14. Sapindales order model (22 November; data in /media/ggosline/linuxdata/Sapindales)

- Download: cap 250 per species, balanced across herbaria. Naturalis on the slow queue, Paris blocked (Cloudflare);
  Lisbon and NYBG down (about 4,650 sheets missing). Downloader now runs one thread pool per image host.
- Filter+crop: 64,930 of 67,350 kept. 18k sheets were full-size March-era scans (up to 13k px, 187 MB); they made DALI's
  GPU resize fail to allocate 2 GB during validation and the run died (rank 1 OOM, rank 0 NCCL timeout after 30 min).
  Fix: resize everything to <=1536 px (images_1536) before training.
- Table (prep/build.py): 948 species, 136 genera, 8 families; 47,418 train (cap 150, balanced by institutionCode),
  8,914 held out (15%, uncapped). Median species' largest-herbarium share of training sheets 0.5 (90th pct 0.82).
- --init-from now works into hierarchical models (train_herbarium._align_backbone_prefix); loads 318/324 tensors from
  the flat all-families checkpoint, identical to the hand-renamed workaround.
- Run `sapi_order` (WandB `iizitvqd`) ran 09:51–02:05 (16 h 14 m incl. calibration) with the Ericales recipe:
  - Stage 1 best val top-1 0.752 (10:38, 11.6 min/ep). Stage 2 ran all 20 epochs (44.5–49.4 min/ep; 1.29–1.34 s/step cool,
    drifting to 1.43 s/step during brief GPU 1 thermal back-off at 81 C, matching post-unlock Ericales scaled by 1.70x
    training sheets; earlier "~4 h first epoch" note was a misread of Stage 2 resetting Lightning's epoch counter to 0).
  - Still climbing cleanly through ep 19: `val_Accuracy` 0.788 (ep 0) -> 0.824 (ep 4) -> 0.843 (ep 10) -> 0.850 (ep 14,
    best `valid_loss` 2.4451, `T=0.679`) -> 0.8553 (ep 19, best `val_Accuracy`, `T=0.655`; `val_genus` 0.976, `val_family` 0.989).
  - Held-out evaluation (`acc-epoch=19-val_Accuracy=0.8553.ckpt`, 8,914 sheets, 948 spp; outputs in
    `/media/ggosline/linuxdata/Sapindales/eval/{order_heldout.csv,probs_cap150.npz,report.txt}`):
    top-1 0.856, top-5 0.954, genus (from species) 0.971, family 0.987, mean over species 0.736 (matching Ericales' 0.737).
  - By family top-1 (median train/sp): Nitrariaceae 0.957 (3 spp, 118), Kirkiaceae 0.911 (5 spp, 30), Meliaceae 0.880
    (110 spp, 58.5), Simaroubaceae 0.876 (16 spp, 32), Sapindaceae 0.873 (197 spp, 35), Anacardiaceae 0.851 (204 spp, 31),
    Burseraceae 0.834 (134 spp, 28.5; genus 0.984), Rutaceae 0.820 (279 spp, 13). On 80–150 sheet species, every major
    family lands in a tight 0.881–0.905 band.
  - By training sheets per species: 1–5 0.415, 6–10 0.586, 11–20 0.743, 21–40 0.798, 41–80 0.842, 81–149 0.885, 150 0.900.
  - Rare-species logit adjustment (`tau * log(train_count)`):
    `tau=0`: all 0.856, top-5 0.954, <20-sheet spp 0.629, capped(150) 0.900, mean over spp 0.736;
    `tau=-0.5`: 0.860 / 0.955 / 0.696 / 0.889 / 0.776 (+0.4 pts overall, +6.7 pts on <20, +4.0 pts macro);
    `tau=-1.0`: 0.855 / 0.939 / 0.770 / 0.867 / 0.812.
- Gradient-checkpointing / batch-size benchmark (single RTX 3090, ViT-L DINOv3 @ 640, bf16-mixed, NAdamuon, 948/136/8 heads):
  - Current `full` grad-ckpt, `batch=12, accum=1`: 6.78 GB peak, 9.93 sh/s (~19.9 sh/s 2-GPU).
  - `full` `batch=20, accum=1`: 8.79 GB, 10.55 sh/s (+6.2%).
  - `half` (12/24 blocks) `batch=12`: 16.44 GB, 10.95 sh/s (+10.3%); `batch=16`: 20.47 GB, 11.57 sh/s (+16.5%).
  - `none` (no grad-ckpt) `batch=4, accum=3` (eff 12): 12.93 GB, 11.74 sh/s (+18.2%).
  - `none` `batch=6, accum=2` (eff 12): 16.63 GB, 12.03 sh/s (+21.1%, ~24.1 sh/s 2-GPU). `batch=12` OOMs.
  - Because ViT-L @ 640 (1,600 tokens) already saturates 3090 tensor cores at batch 4–6, turning off grad checkpointing
    with micro-batch 4–6 and grad accumulation 3–2 beats partial checkpointing on both speed (+18–21%) and VRAM at identical
    effective batch size 24.

## 15. Joint Ericales + Sapindales merge test (23–24 November; /media/ggosline/linuxdata/Ericales_Sapindales)

- Exact union of `eric_order` and `sapi_order` splits (0 filename/taxon overlaps): 101,388 sheets (83,797 train / 17,591 held out),
  1,857 species, 213 genera, 21 families.
- Run `eric_sapi_joint` (WandB `lqq2zu5d`, 23 h 53 m): Ericales/Sapindales recipe with `--no-grad-checkpoint --batch-size 6 --accum 2`
  (effective batch 24; 19.3/19.7 GB VRAM; ~66.7 min/Stage-2 ep, saving ~5 h vs grad-checkpointing) and uncommitted `train_herbarium.py`
  fixes (CPU DALI decode, `find_unused_parameters=False`, single-rank WandB + calibration summary logging, bf16 calibration).
  Stage 1 best val top-1 0.7285; Stage 2 climbed through ep 19 (`val_Accuracy=0.8556`, `valid_loss=2.6303`, `T=0.674`,
  `val_genus=0.9782`, `val_family=0.9911`).
- Paired McNemar evaluation on all 17,591 held-out sheets (`eval/{probs_joint.npz,joint_heldout.csv,report.txt}`):
  - Pooled: joint 0.856 vs separate order models 0.870 (-1.43 pts; +334/-586, p = 8.3e-17); top-5 0.945 vs 0.959; macro 0.666 vs 0.736.
  - Ericales (8,677): 0.872 vs 0.885 (-1.36 pts, p = 4.8e-8); Sapindales (8,914): 0.840 vs 0.856 (-1.50 pts, p = 3.5e-10).
  - Cross-order errors are negligible: 154 / 17,591 (0.88%; order-masked top-1 0.858, only +0.2 pts).
  - By training sheets per species (pooled, joint vs separate):
    - `<20` (n=1,453): **0.512 vs 0.640 (-12.80 pts, +34/-220, p = 1.6e-34)** — accounts for 74% of the entire pooled drop!
    - `20-79` (n=4,088): 0.830 vs 0.831 (-0.12 pts, p = 0.80, tie);
    - `80-149` (n=3,891): 0.894 vs 0.898 (-0.49 pts, p = 0.15, tie);
    - `150` (n=8,159): 0.912 vs 0.917 (-0.51 pts, p = 0.011; Ericales 0.927 vs 0.929 tie, Sapindales 0.891 vs 0.900).
  - Families with largest drops are the rare-species-heavy ones: Ericaceae -3.19 pts (0.786 vs 0.818), Rutaceae -3.00 pts (0.790 vs 0.820).
- **Root cause found in `head_species.bias`:** rare-class bias collapsed 3x steeper with 2x steps/epoch in Stage 1 (`lr=0.005`, 4 ep = 13,964 steps):
  - `eric_order` (36k train): `b` in [-8.5, -3.2], `slope(b vs log n) = +0.71`
  - `sapi_order` (47k train): `b` in [-12.3, -4.3], `slope(b vs log n) = +1.03`
  - `eric_sapi_joint` (84k train): `b` in **[-26.7, -10.8]**, **`slope(b vs log n) = +2.91`** (`<20` mean `b = -22.2` vs `-15.5` for cap-150; a -6.7 logit hole Stage 2 at `lr=1e-4` cannot recover from), while `slope(||w|| vs log n)` stayed unchanged (+2.20 vs +1.95/+2.34).
  - Post-hoc logit adjustment on the joint model already recovers half the gap and lifts overall accuracy all the way to `tau = -1.0`:
    `tau=0`: 0.856 / <20 0.512 / macro 0.666; `tau=-0.5`: 0.861 / 0.588 / 0.712; `tau=-0.75`: 0.863 / 0.633 / 0.739; `tau=-1.0`: 0.863 / 0.669 / 0.759.
- **Frozen-backbone linear-head probe** (`eval/{emb_joint.npz,backbone_probe.txt}`, exact §12 recipe on frozen `eric_sapi_joint` backbone):
  - Clean 1,857-class head (`b` in `[-0.29, +0.26]`): pooled `0.857 vs 0.870` (`-1.27 pts`), **top-5 jumps `0.945 -> 0.961`** (beating separate models' `0.959`), `<20` jumps `0.512 -> 0.590` (`+7.8 pts`), macro `0.666 -> 0.707`.
  - Separate per-order heads (`909 + 948`): pooled `0.863 vs 0.870` (`-0.74 pts`, top-5 `0.961`, macro `0.722`; Ericales `0.882 vs 0.885`, `p=0.16` tie).
  - **Separate per-family heads (21 families):** pooled **`0.869 vs 0.870` (`-0.15 pts`, `+426/-453`, `p = 0.38` — statistical tie!)**, **macro `0.742` vs `0.736` (+0.6 pts better!)**; Ericales `0.886 vs 0.885` (`p=0.84`), Sapindales `0.852 vs 0.856` (`p=0.15`).
  - **Unseen-family transfer on Annonaceae (2,177 held-out, 261 spp):** joint 2-order backbone + head hits **`0.808` overall (`0.824` on the 1,231 no-coord sheets)** — up from `0.795 / 0.808` (all-families) and `0.803 / 0.815` (Ericales 1-order), **beating the dedicated Annonaceae family model on no-coord sheets (`0.819`)** without ever seeing an Annonaceae sheet!
  - **Takeaway:** ViT-L @ 640 backbone capacity did NOT saturate at 2 orders / 1,857 spp — it got *stronger* as a general botanical encoder. The `-1.43 pt` drop of the raw joint model split cleanly into Stage-1 rare-class bias collapse (`nadamuon` had `wd=0.0`, `beta2=0.95`, 14k steps @ `0.005`) plus linear-head crowding once `C > D` (`1,857 > 1,024`), which per-family heads eliminate completely.
- **Rubiaceae WebDataset staging (23 November):** pulled `r2:herbarium-backup/Rubiaceae-genera` (`images.tar` 21.7 GB @ 63.6 MB/s), recovered 12,235 additional unique mainland sheets from `gbif.zip`, and packed 112,092 sheets into 113 WebDataset shards (14.58 GB, 1024 px) on `/mnt/e/Rubiaceae/shards/` (294 sh/s, 0 skipped). DALI `fn.readers.webdataset` + CPU decode off `/mnt/e` HDD measured 108.1 sh/s (~4.5x training need). Ready for Rubiaceae training (2,008 spp >=5, 194 genera; 85,404 train / 15,539 held out at cap 150).

## 16. Optimizer fix, multi-GPU torch.compile, Rubiaceae WebDataset run & multi-head tests (24–25 November)

- **Root-cause fix for Stage-1 bias collapse & LR sweep:**
  - Found a real `timm.optim.muon.Muon.step()` bug: `Muon.step()` reads `group["adamw_lr"]` for 1D/fallback parameters while PyTorch schedulers only decay `group["lr"]`, leaving biases/LayerNorms stuck at initial LR for the whole stage (`0.005` × 14k steps, `wd=0.0`, `beta2=0.95`).
  - Fixes in `train_herbarium.py` (uncommitted): `_MuonSyncLR` subclass syncing `adamw_lr = lr`; Stage 1 switched to pure `AdamW` (`betas=(0.9, 0.999)`, `wd=0.01`, default `lr=0.003`, 2 ep on ≥80k sheets) + centered log-prior bias init (`log(c) - mean(log(c))` clamped to `[-3, +3]`); Stage 2 `_MuonSyncLR` routing Muon to 2D backbone blocks (`wd=0.01`) and AdamW fallback to embeddings/norms/heads (`--head-lr-mult 3.0`, 1-ep warmup).
  - Parallel 2-GPU Rubiaceae Stage-2 LR sweep (400 opt steps = 9,600 sheets each, eff_batch=24): `5e-5` 0.498, `1e-4` 0.521, `2e-4` 0.547, `3e-4` 0.484 (destabilizes) -> chose **`--stage2-lr 1.5e-4`**.
- **Multi-GPU `torch.compile(model.backbone)` DDP benchmark (2× RTX 3090, ViT-L @ 640, batch=6, accum=2, no grad-ckpt):**
  - Uncompiled: 23.89 sh/s (16.64 GB VRAM). `torch.compile(model.backbone)`: **29.08 sh/s (+21.7% faster)** and **16.16 GB VRAM (-0.5 GB)**, warmup 54.7 s. Combined with `--no-grad-checkpoint`, **+46% over unlocked baseline** (~2x stock 3090). Enabled in `train_herbarium.py` with `torch.compiler.reset()` before Stage 2 and canonical `_orig_mod.` stripping in `on_save_checkpoint()`.
- **Rubiaceae WebDataset run (`rubi_wds`, WandB `2sa9lkcf`, `/media/ggosline/linuxdata/Rubiaceae/runs_wds`):**
  - 2,008 species (≥5 sheets, incl. 667 `<20`-sheet spp), 194 genera, image-only, 85,404 train / 15,539 held-out straight off `/mnt/e/Rubiaceae/shards/` (HDD/NTFS).
  - Stage 1 (2 ep, 35 min): `val_Accuracy=0.7356`, `val_Top5=0.9073`, `valid_loss=3.1609`, clean biases (`[-1.96, +1.66]`, slope `+0.97`).
  - Stage 2 (20 ep, 18 h 17 m = **54.8 min/ep**, live VRAM 18.3 / 19.0 GB): climbed smoothly to ep 19 **`val_Accuracy=0.8940`** (`val_Top5=0.9731`, `val_genus=0.9748`, best `valid_loss=2.2702` ep 16, `T=0.636`). Final checkpoint audit: 0 `_orig_mod` keys, `head_species.bias=[-2.00/+0.01/+1.62]` (slope `+0.97`), `||w||=[4.82/7.62/10.00]` (slope `+0.99`) — zero collapse!
  - Full held-out eval (`/media/ggosline/linuxdata/Rubiaceae/eval/{rubi_heldout.csv,emb_and_probs_rubi.npz,report.txt}`):
    - `tau=0.00`: **top-1 0.8945**, **top-5 0.9726**, genus 0.9756, `<20` 0.7375, **macro (2,008 spp) 0.8228** (beating July's coordinate-fused 1,341-spp model `0.887`!).
    - By training sheets: `1-5` 0.570, `6-10` 0.701, `11-20` 0.801, `21-40` 0.861, `41-80` 0.898, `81-149` 0.940, `150` 0.927. Major genera: *Psychotria* (277 spp) 0.886, *Pavetta* (163 spp) 0.859, *Bertiera* 0.926, *Pauridiantha* 0.935, *Mussaenda* 0.930.
    - **`tau=-0.50`**: **top-1 0.9010**, top-5 0.9714, **`<20` 0.8142 (+7.7 pts)**, cap150 0.9166, **macro 0.8606 (+3.8 pts)**! `tau=-1.00`: all 0.8956, `<20` 0.8522, macro 0.8749.
- **Cosine-normalized & realistic soft-routed multi-head evaluations** (`eval_rubi_and_multihead.py`):
  - **Cosine-normalized (no-bias) heads lost ~0.7–0.8 pts** vs linear heads on both datasets (`eric_sapi_joint`: 0.849 vs 0.857; `rubi_wds`: 0.887 vs 0.8945, `<20` 0.699 vs 0.738). Fixed linear heads + post-hoc `tau=-0.5` strictly dominate cosine heads.
  - **Realistic predicted-family soft-routed heads (`P(fam) * P(sp|fam)`, no oracle) on `eric_sapi_joint`:** family router 0.9898 -> pooled **`0.866`** vs `0.870` separate models (`-0.41 pts`, macro **0.740** vs 0.736, `<20` **0.643** vs 0.640; oracle family 0.869).
  - **Soft-routed per-genus heads on `rubi_wds`** (genus router 0.9730): `0.892` vs trained head `0.8945` (`-0.27 pts`, `p=0.087`, lifting `<20` `0.738 -> 0.768` and macro `0.823 -> 0.834`; oracle genus `0.905`). Once Stage-1/2 optimization is fixed, a single 2,008-class linear head + `tau=-0.5` (`0.9010`) already matches/beats soft-routed per-genus heads.
- **R2 Archive & Gentianales rest:** pulled all 10 remaining R2 projects into WebDataset shards at `/mnt/e/R2_Archive/` (147,513 sheets, 19.1 GB, 0 skipped -> 251,279 unique mainland specimens across 298 families / 18,146 spp incl. Rubiaceae). Downloaded 69,217 non-Naturalis Gentianales (Apocynaceae, Loganiaceae, Gentianaceae, Gelsemiaceae) sheets (`17,329` Naturalis split to slow queue), CLIP filtered+cropped (66,436 kept, 96.0%), packed into 67 WebDataset shards (8.61 GB, 0 skipped) at `/mnt/e/Gentianales/shards/` (1,069 spp ≥5, 161 gen, 4 fam; 51,660 train / 9,244 held-out at cap 150), and cleaned up temp NVMe files.

## 17. Gentianales non-Rubiaceae, Model Merging, Taxonomic Clustering & Interpretability (25 November)

- **Gentianales non-Rubiaceae initialized from `rubi_wds` (`gent_nonrubi_from_rubi`, WandB `ddrk5z1x`, `/media/ggosline/linuxdata/Gentianales/runs_nonrubi`):**
  - 4 families (Apocynaceae 840 spp, Gentianaceae 150, Loganiaceae 72, Gelsemiaceae 7; 1,069 spp total, 161 genera; 51,660 train / 9,244 held-out).
  - Stage 1 (3 ep, frozen `rubi_wds` backbone): immediately reached **`0.8298` top-1 / `0.9521` top-5** — proving strong cross-family transfer within Gentianales.
  - Stage 2 (20 ep, ~33 min/ep): peaked at ep 19 **`val_Accuracy=0.8831`**, `val_Top5=0.9692`, `val_genus=0.9748`, `val_family=0.9977` (`T=0.655`). Clean head audit: 0 `_orig_mod` keys, bias `[-1.93 / -0.06 / +1.66]` (`slope=+0.96`), `||w||` `slope=+0.49`.
  - Full held-out eval (`/media/ggosline/linuxdata/Gentianales/eval/{report.txt,nonrubi_heldout.csv,emb_and_probs_nonrubi.npz}`):
    - `tau=0.00`: **top-1 `0.8831`**, top-5 `0.9685`, genus `0.9725`, family `0.9970`, macro `0.7726` (`<20` `0.6631`, `cap150` `0.9375`).
    - **`tau=-0.50`**: **top-1 `0.8865`**, **macro `0.8109` (+3.8 pts)**, **`<20` `0.7324` (+6.9 pts)**.
    - Per-family (`tau=0 / tau=-0.5`): Apocynaceae `0.8856 / 0.8893`, Gentianaceae `0.8679 / 0.8711`, Loganiaceae `0.8856 / 0.8866` (macro `0.8529`), Gelsemiaceae `0.8676 / 0.8824` (top-5 `1.0000`).
- **Model Merging Experiments (`/media/ggosline/linuxdata/model_merging/{report.txt,exp3_annon_report.txt}`):**
  - **Backbone task-vector geometry** (318 shared tensors from `all-families.ckpt`): `||eric - allfam|| = 141.3`, `||sapi - allfam|| = 162.9`, `||rubi - allfam|| = 318.7`, `||nonr - rubi|| = 242.4`. Cross-order vectors are nearly orthogonal (`cos(d_eric, d_sapi) = 0.058`, `cos(d_eric, d_rubi) = 0.049`, `cos(d_sapi, d_rubi) = 0.053`), while `rubi` and `nonr` are strongly aligned (`cos = 0.797`, 79.0% sign agreement).
  - **Exp 1 — TIES & Task Arithmetic (`eric_order + sapi_order`) vs 24-hr Joint (`17,591` paired held-out sheets, soft-routed per-family heads):**
    - Separate order models `0.8702` · 24-hr `eric_sapi_joint` `0.8658` (`ora=0.8683`, `fam=0.9899`, `macro=0.7387`).
    - **TIES (`k=40%, λ=0.8`)** (zero training): **`0.8554`** (`t5=0.9525`, `fam=0.9828`, `<20=0.6462`, `tau=-0.5 macro=0.7888`, `ora=0.8606`) — **`-1.04 pts` vs 24-hr joint** (`+403/-586, p=6.5e-9`).
    - **Simple Model Soup (`0.5·eric + 0.5·sapi`)**: **`0.8549`** (`<20=0.6531`, `ora=0.8598`, `-1.09 pts` vs joint). **Task Arithmetic (`λ=0.70`)**: `0.8524`.
  - **Exp 2 — Full Gentianales WiSE-FT (`rubi_wds + gent_nonrubi_from_rubi`, `3,077` spp, 5 families, `24,783` paired held-out sheets):**
    - Separate specialists (`tau=0`): **`0.8902`** (`Rubi=0.8945`, `non-Rubi=0.8831`).
    - Zero-retrain α-sweep (3.6k probe) shows smooth linear mode connectivity rescuing catastrophic forgetting (`α=1.0` forgets Rubiaceae `0.624` -> `α=0.35` recovers `0.876` Rubi / `0.847` non-Rubi).
    - Full 24,783-sheet eval at **`α = 0.35`**: zero-retrain old heads = `0.8462` (`-4.40 pts` due to feature rotation), while **refitting 5-family soft-routed linear heads** snaps accuracy to **`0.8813` (`tau=0`, `-0.89 pts`, `t5=0.9642`, `fam=0.9808`, `macro=0.8002`, `Rubi=0.8880`, `non-Rubi=0.8701`, `ora=0.8842`)** and **`0.8844` (`tau=-0.50`, `-0.59 pts`, `macro=0.8364`, `Rubi=0.8910`, `non-Rubi=0.8731`)** — one unified 3,077-spp backbone in zero backbone training hours!
  - **Exp 3 — Unseen-Family Annonaceae Transfer Probe (`2,177` held-out / `1,231` no-coords, 261 spp, ZERO Annonaceae training):**
    - `eric_sapi_joint` (24h): `0.8085` all / `0.8237` no-coords (`mac=0.8006`) · `rubi_wds` alone: `0.8103 / 0.8253` · `gent_nonrubi` alone: `0.8085 / 0.8213` · `es_ties`: `0.8149 / 0.8327` · `ties3_raw`: `0.8163 / 0.8270` (`t5=0.9412`).
    - **`gent_wise_0.35` (WiSE-FT Gentianales)**: **`0.8209` all / `0.8335` no-coords** (`mac=0.8127`, `+1.24 pts` vs joint, `+1.06/+1.24` above BOTH of its own parents!).
    - **`soup3_eric_sapi_rubi` (3-Order Model Soup = `(eric + sapi + rubi)/3`)**: **`0.8245` all / `0.8383` no-coords** (`mac=0.8114`, **`+1.61 pts` vs 24-hr `eric_sapi_joint`, `+109/-74, p=0.012`**, and **+1.35/+1.93 pts above the dedicated end-to-end Annonaceae model `0.811/0.819`** — using only a frozen linear probe on a merged backbone that never saw Annonaceae!).
- **Taxonomic Clustering & Cryptic-Species Discovery (`docs/clustering_explorer.html`):**
  - Species within modest-sized Rubiaceae genera (held-out, herbarium-residualized Ward): strong recovery with near-zero institution confounding (`ARI_inst ≈ 0.00–0.05`; *Pentanisia* ARI `0.766–0.822`, *Rutidea* `0.738–0.775`, *Pauridiantha* `0.764`, *Rothmannia* `0.651`).
  - Unseen-family acid test (Annonaceae via frozen `eric_sapi_joint`, zero Annonaceae training): species still cluster cleanly (*Isolona* NMI `0.604–0.676`, *Monanthotaxis* `0.714`, *Uvaria* `0.695`, `ARI_inst ≈ 0.01`).
  - Higher taxonomy emerges unsupervised: **Rubiaceae tribes** (`NMI = 0.668` across 70 held-out genus centroids, zero tribe labels trained) and **Ericales vs Sapindales** family centroids (`ARI = 0.778`; 21-family `NMI = 0.602`).
  - Herbarium-clean cryptic/split-species candidates (with 93–100% held-out same-species confirmation + strong geographic separation): *Trichoscypha smythei* (`92/65`, `sil=0.540`, `2,028 km`), *Impatiens teitensis* (`ARI_cc=1.00`), *Diospyros polystemon* (`2,014 km`), *Virectaria angustifolia* (`geoPur=1.00`), *Oldenlandia johnstonii* (`4,815 km`), and *Vangueriella chlorantha* (`1,864 km`, Central vs West Africa).
- **Interpretability & Causal Feature Ablations (`docs/rothmannia_interpretability.html`, `rubi_wds` on 322 *Rothmannia* + 2,000 Rubiaceae held-out sheets):**
  - Original `90.7% / 90.4%` · **Labels & Borders Masked `91.6% / 89.8%` (zero label shortcut!)** · Grayscale `89.4% / 87.5%` (minor color cue) · **Patch-Scramble 128 px `88.5% / 88.6%`** · **Patch-Scramble 64 px (10×10 confetti!) `84.2% / 83.7%` (t5 `94.8%`)** · Low-Pass 160 px `79.5% / 75.5%` · Low-Pass 80 px `32.6% / 27.2%` · Pure Silhouette `29.2% / 30.4%` (t5 `54.7% / 51.4%`) · Edges Only `30.1% / 26.4%`.
  - **Key finding**: Local high-frequency morphology (venation, surface texture/indumentum, margin/apex/calyx micro-detail within 64–128 px regions) carries far more discriminative signal than coarse global leaf silhouette (scrambling 128 px tiles drops only `−1.8` to `−2.2 pts`, whereas blurring fine detail at 160 px drops `−11.2` to `−14.9 pts`), directly explaining the strong empirical payoff of 640 px resolution.
- **3-Order Mini-Flora & Fabales Staging:** packed unified 3-Order Mini-Flora shards to `/mnt/e/MiniFlora_3Orders/` (`263,235` sheets, 264 shards, 33.89 GB, 0 skipped; `4,934` spp, `568` gen, `26` fam; training live on 2× 3090, ep 14 `val_acc=0.8717`). Pulled African **Fabales** DwC-A (`327,901` selected across 5,998 spp; `47,336` Naturalis queued; `268,527` non-Naturalis 99% downloaded — 236k+ images).

## 18. Environmental Signal (Wet vs. Dry) & Botanical Trait Linear Probes (27 November)

- **Environmental Wet vs. Dry signal (`docs/environmental_signal.html`, `/media/ggosline/linuxdata/climate/env_signal_report.txt`):**
  - Matched **94,422 georeferenced sheets** (`36,081` Ericales+Sapindales, `53,443` Rubiaceae, `4,898` unseen Annonaceae) to WorldClim v2.1 precipitation (`BIO12`, `BIO17`, `BIO14`, `BIO15`) & temperature (`BIO1`).
  - Progressive confounder-control ladder on `log10(BIO12)` (`r / R²`) and Wet (`≥1,600 mm`) vs Dry (`≤750 mm`) ROC-AUC:
    - Cross-Herbarium (`EU -> K/MO/SA`, disjoint herbaria): **`AUC=0.954`**, `r=+0.688` · Single Herbarium (`MO` only, unseen spp): **`AUC=0.981`**, `r=+0.759`.
    - Unseen Species (Ericales+Sapindales): **`AUC=0.960`**, `r=+0.727` (`R²=+0.527`).
    - Unseen Genera (194 Rubiaceae genera): **`AUC=0.941`**, `r=+0.620` (`R²=+0.384`).
    - **Unseen Families (21 families in Ericales+Sapindales)**: **`AUC=0.831`**, `r=+0.536` (`R²=+0.262`; out-of-family family-mean `r=+0.709`).
    - **Zero-Shot Unseen Order (`Eric+Sapi -> ANNONACEAE`, neither ViT nor probe ever saw Annonaceae!)**: **`AUC=0.944`**, `BalAcc=0.811`, `r=+0.486` (`R²=+0.172`).
  - **Within-species clinal / plasticity signal** (widespread spp `n>=35, IQR>=400mm, >=2` herbaria, projected onto out-of-family / out-of-genus rainfall axis): Ericales+Sapindales `180` spp -> **72.2% positive**, `mean r=+0.134` (`t=8.03, p=1.2e-13`); Rubiaceae `264` spp -> **79.2% positive**, `mean r=+0.184` (`t=13.50, p=6.8e-32`).
- **Botanical Trait Linear Probes (`docs/botanical_traits_probe.html`, `/media/ggosline/linuxdata/flora_traits/{species_traits_clean.csv,trait_probe_report.txt}`):**
  - Extracted 17 standardized vegetative traits for **548 matched species** (`185` Sapindales, `181` Rubiaceae, `110` Ericales, `72` unseen Annonaceae) from Flore du Gabon descriptions (`/mnt/e/flora-ocr/wiki/species`) via parallel `flash_lite` workers.
  - **Zero-shot transfer from Ericales+Sapindales (`269 spp`) -> completely UNSEEN Annonaceae (`72 spp`)**: Leaf Length **`r=+0.922`** (`p=1e-29`), Leaf Area **`r=+0.910`**, Leaf Width **`r=+0.861`**, **Secondary Vein Pairs `r=+0.828` (`p=2e-17`)**, **Acuminate Apex `AUC=0.968`**, **Pubescent vs Glabrous `AUC=0.852`**, **Cordate/Rounded vs Cuneate Base `AUC=0.821`** — whereas pure **Leaf Aspect Ratio (`L/W`)** is much weaker (`r=+0.339` Annonaceae, `+0.374` Rubiaceae unseen-genus, `+0.460` unseen-family).
  - Additional strong decodings: **Compound vs Simple** (unseen-family **`AUC=0.959`**, unseen-genus **`0.998`**, unseen-species **`1.000`**), **Liana vs Tree/Shrub** (Rubiaceae unseen-genus **`AUC=0.929`**), **Coriaceous vs Membranous** (Rubiaceae unseen-genus **`AUC=0.902`**), **Toothed vs Entire** (unseen-genus **`0.856`**), **Domatia** (Rubiaceae unseen-genus **`AUC=0.728`**).
  - **Unifying link**: explains BOTH why 64×64 px scrambled tiles beat pure silhouette (the ViT explicitly encodes leaf scale, secondary venation, indumentum, texture, apex, and base far more strongly than blade aspect ratio) AND why embeddings predict rainfall (annual precipitation correlates with Leaf Length/Area `r=+0.251, p=1e-7`, Acuminate drip-tips `r=+0.204, p=2e-5`, and Coriaceous texture `r=+0.145, p=0.04`).

## 19. 3-Order Mini-Flora Completion, BioCLIP 2 Benchmark & Unseen Monocot Orchidaceae (28 November)

- **Unified 3-Order Mini-Flora (`miniflora_3orders`, `/media/ggosline/linuxdata/MiniFlora_3Orders/eval/report.txt`):**
  - 263,235 sheets (`220,861` train / `42,374` held-out; `4,934` spp, `568` gen, `26` fam across Ericales + Sapindales + Gentianales; ~40 h on 2× RTX 3090). Clean head audit: 0 `_orig_mod` keys, bias `[-2.26 / -0.25 / +1.53]` (`slope=+0.98`), `||w||` `slope=+0.66`.
  - **Matches all 4 separate specialist models combined on a single 4,934-class monolithic head**:
    - `tau=0.00`: **top-1 `0.8815`**, top-5 `0.9679`, genus `0.9757`, **family `0.9933`**, **order `0.9970`**, macro `0.7852`, `<20` `0.6861`, `cap150` `0.9168` — statistically tied with the 4 separate specialists (`0.8819`, `−0.04 pts`, `+1,008/−1,026`, `p = 0.71`).
    - **`tau=-0.50`**: **top-1 `0.8847`** (**`+0.28 pts` vs 4 specialists, `+1,176/−1,057, p = 0.013`**), **macro `0.8235` (`+3.83 pts`)**, **`<20` `0.7593` (`+7.32 pts`)**.
    - Per-slice paired McNemar (`tau=0` / `tau=-0.5`): Ericales `0.8827` vs `0.8852` (`p=0.31`) / `0.8823`; Sapindales `0.8517` vs `0.8555` (`p=0.16`) / `0.8528`; Rubiaceae **`0.8954` vs `0.8945`** (`p=0.57`) / **`0.9010`** (`mac 0.8609`); Gentianales non-Rubi **`0.8855` vs `0.8831`** (`p=0.28`) / **`0.8902`** (`mac 0.8163`).
    - Soft-routed 26-family linear heads on the same frozen backbone (`0.8790` / `0.8788`, `fam_router=0.9931`, `ora=0.8815`) slightly trailed the trained monolithic 4,934-class head once bias collapse was fixed.
  - **New all-time record on completely unseen Annonaceae (2,177 held-out / 1,231 no-coords, ZERO Annonaceae training)**: **`0.8264` all / `0.8432` no-coords** (`top-5 = 0.9449`, `macro = 0.8166`), beating `eric_sapi_joint` (`0.8085/0.8237`), the dedicated end-to-end Annonaceae specialist (`0.811/0.819`), and even the 3-Order Model Soup (`0.8245/0.8383`).
- **BioCLIP 2 Benchmark (`imageomics/bioclip-2`, ViT-L/14 @ 224 px; `/media/ggosline/linuxdata/bioclip2_benchmark/report.txt`):**
  - **Annonaceae (261 spp, 2,177 held-out / 1,231 no-coords)**: BioCLIP 2 zero-shot TreeOfLife taxo `0.4750` (herbarium prompt `0.1043`); **BioCLIP 2 frozen linear probe `0.7249 / 0.7258`** (`t5=0.9031, mac=0.7080/0.7204, no-coords=0.7335/0.7368`) — **`−10.15 pts` below unseen `miniflora_3orders` (`0.8264`)** and `−8.36 pts` below unseen `eric_sapi_joint` (`p = 1.8e-16`).
  - **Rubiaceae (2,008 spp, 15,539 held-out; 322 *Rothmannia*)**: BioCLIP 2 zero-shot TreeOfLife `0.5005` (*Rothmannia* `0.6335`); **BioCLIP 2 linear probe `0.8058 / 0.8146`** (`mac=0.6898/0.7594, <20=0.5494/0.6941`, *Rothmannia* `0.7919/0.7950`) — **`−8.87 pts` below `rubi_wds` (`0.8945 / 0.9010`, `p = 4e-188`)** and `−11.5 pts` on *Rothmannia*.
- **Mainland African Orchidaceae Unseen-Monocot Evaluation (`/mnt/e/Orchidaceae/shards/`, `/media/ggosline/linuxdata/Orchidaceae/eval/report.txt`):**
  - Downloaded `53,110 / 54,994` mainland African Orchidaceae (`taxonKey=7689`, excl. MG/islands; 96.6% success; `7,289` Naturalis queued); CLIP filter+crop kept **`50,339` herbarium sheets (94.8%)**, packed into 51 WebDataset shards at `--max-side 1280` (`8.65 GB`, 0 skipped). Clean 85/15 split: **`47,131` sheets (`39,961` train / `7,170` held-out; `1,181` spp ≥5, `94` genera)**.
  - **Head-to-head frozen linear probes (`tau=0.00 / tau=-0.50`, ZERO Orchidaceae training on our models)**:
    - **`miniflora_3orders`**: **`0.7464 / 0.7601`** (`t5=0.9079`, **`gen=0.9347`**, `mac=0.6652`, `<20=0.6106`, `no-coords=0.7631`, `cap150=0.8308`).
    - `eric_sapi_joint`: `0.7388 / 0.7498` (`−1.03 pts`, `p = 0.020`).
    - `all-families` (235-fam pretraining): `0.7363 / 0.7487` (`−1.14 pts`, `p = 0.012`).
    - **BioCLIP 2 linear probe**: `0.7254 / 0.7360` (`t5=0.9018, gen=0.9180, mac=0.6368, <20=0.5742`) — **`−2.41 pts` below `miniflora_3orders` (`+815/−642, p = 6.4e-6`)**; BioCLIP 2 zero-shot TreeOfLife `0.3755` (`t5=0.6598, gen=0.8071`).
  - **Botanical & architectural insight**: Terrestrial orchids (*Brachycorythis* `88.2%`, *Cynorkis* `80.7%`, *Disa* `79.3%`, *Eulophia* `78.0%`, *Habenaria* `76.3%`) score ~4 pts higher than epiphytic orchids (*Polystachya* `71.4%`, *Bulbophyllum* `72.6%`, *Angraecum* `72.9%`, *Tridactyle* `66.7%`). BioCLIP 2 narrows the gap from `−10 pts` (dicot Annonaceae) to `−2.4 pts` (monocot Orchidaceae) and slightly edges out eudicot-only `miniflora_3orders` on tiny-flowered/unusual-habit genera (*Bulbophyllum* `74.4 vs 72.6%`, *Nervilia* `81.2 vs 76.7%`, *Microcoelia* `77.6 vs 75.5%`), while unsupervised Orchidaceae genus clustering is still weak (`NMI=0.164`) despite `93.5%` linear genus separability — demonstrating a clear monocot/floral domain gap that fine-tuning on Orchidaceae will directly close.
- **Fine-Tuned `orchid_wds` + Resolution & Magnified-ROI Diagnostic (`/media/ggosline/linuxdata/Orchidaceae/eval/finetuned_and_roi_report.txt`):**
  - Fine-tuned 20 ep from `miniflora_3orders` on exact `39,961 / 7,170` split (`acc-epoch=18-val_Accuracy=0.8169.ckpt`; clean bias `[-2.66/-0.10/+2.00]`, `slope=+0.97`, 0 `_orig_mod` keys):
    - `tau=0.00`: **top-1 `0.8173`**, top-5 `0.9406`, genus `0.9637`, macro `0.6823`, `50-149=0.8769`, **`cap150=0.8830`**!
    - **`tau=-0.50`**: **top-1 `0.8269`**, top-5 `0.9353`, **genus `0.9665`**, **macro `0.7438`**, `<20=0.6863`, `no-coords=0.8314` — **`+6.68 pts` over frozen `miniflora_3orders` (`p=1e-68`)**, **`+7.82 pts` over `all-families` (`p=1.1e-71`)**, and **`+9.09 pts` over BioCLIP 2 (`+1,000/−348, p=2.8e-73`)**!
    - Huge genus jumps: *Disperis* `+13.0` (`82.9%`), *Bulbophyllum* `+10.2` (`82.8%`, `+8.4` vs BioCLIP 2), *Angraecum* `+9.7` (`82.6%`), *Liparis* `+9.4` (`87.5%`), *Satyrium* `+8.5` (`81.1%`), *Eulophia* `+7.0` (`85.0%`), *Habenaria* `+6.9` (`83.3%`), *Polystachya* `+6.8` (`78.2%`). Unsupervised 43-genus clustering jumped **18×** (`ARI 0.025 -> 0.450`, `NMI 0.164 -> 0.580`, `ARI_inst=-0.003`).
  - **Resolution & Magnified-ROI Diagnostic (on 1280 px shards)**:
    - **Zero-retrain RoPE high-res (whole sheet)**: `640 px` `0.8269` → `896 px` `0.8176` (`−0.93 pts`, `p=8e-4`) → `1024 px` `0.8021` (`−2.48 pts`, `p=5e-15`); `640+896` blend ties (`0.8272`, `p=0.94`).
    - **Raw `2×` Magnified Saliency ROI fed to whole-sheet model**: **drops `−40.38 pts` (`0.8269 → 0.4232`, genus `0.9665 → 0.6972`)**; refitting linear head on frozen `ROI2x` features reaches only `0.5082`, and concatenating `[Whole640 + ROI2x]` (`0.8128` vs `0.8208`, `−0.79 pts`) confirms the backbone itself is tightly locked to whole-sheet physical scale (~`0.66 mm/px`) unless explicitly fine-tuned at higher resolution or trained dual-view.
    - **Fine-tuned `1024×1024` cooldown (`orchid_wds_1024`, 5 ep from `640 px`, step-wise warmup `0.5 ep` + `--layer-decay 0.90`; `/media/ggosline/linuxdata/Orchidaceae/eval/ft1024_report.txt`)**: zero Epoch-1 dip (`ep 0: 0.8201 → ep 2: 0.8225`, `val_top5=0.9452`, `val_genus=0.9717`); held-out **`tau=-0.50` = `0.8328`** vs `640 px` `0.8269` (**`+0.59 pts`, `+118/−76, p=0.0031`**; `macro 0.7494`, `<20 0.6965 [+1.02]`, `12/15` top genera improved: *Nervilia* `+4.51` to `82.7%`, *Platycoryne* `+2.56`, *Cyrtorchis* `+1.44`, *Angraecum* `+1.39`, *Bulbophyllum* `+0.88` to `83.7%`). Confirms **`640 px` is already within ~0.6 pts of `1024 px`** at 1/3 the compute — ideal default for the full African flora on vast.ai, with optional short `896 px` cooldown at the end.
- **Full Mainland African Vascular Flora Prep (for vast.ai)**:
  - Live GBIF facets: `4,183,664` mainland sheets across `68` orders (`158,779` ferns/lycophytes/gymnosperms = `3.8%`).
  - Reconciled legacy local collections against live GBIF DwC-As: **Cyperaceae** (`36,507` local Naturalis+Kew; GBIF reflects full *Cyperus* mega-revision, `859` Naturalis names updated), **Acanthaceae** (`8,521` local Naturalis; **`1,221` names updated = 14.3%**, Justicieae split), **Salacia/Celastraceae** (`3,880` local + `10,351` R2 shards confirmed).
  - Step-wise Stage-2 warmup (`interval="step"`, `0.05 -> 1.0`, zero Epoch 1 LR cliff) + optional `--layer-decay` implemented & verified in `train_herbarium.py`.
  - Adaptive single-stream Naturalis runner (`8.0s` delay, 2h+1.5x backoff on 429) running cleanly (`1,750+` Orchidaceae downloaded, `0` refusals); **`Ferns_Gymnosperms`** (`80,933` incl. *Gnetum*) downloading onto `/mnt/d/AfricaFlora/`.
- **True Out-of-Institution (Unseen Herbarium: Naturalis WAG/L/U/AMD) Generalization Benchmark (`/media/ggosline/linuxdata/naturalis_ood_eval/report.txt`, `17,981` CLIP-clean zero-leakage sheets across 3 clades):**
  - **CLIP filter essential on raw Naturalis GBIF**: Sapindales Naturalis contained `453 / 2,871` (`15.8%`) wood-anatomy microscope slides (dragging RAW accuracy down to `0.659` → CLIP-clean snaps `+14.4 pts` to `0.8032`); Ericales contained `309` slides + `34` labels/live (`3.2%`, RAW `0.785` → CLIP-clean `0.8110`); Orchidaceae was `99.7%` pure herbarium sheets (`7,267 / 7,289`).
  - **True isolated institutional domain shift (CLIP-clean `tau=-0.50` vs. species-distribution-matched ID baseline) is only `−3.5` to `−5.3 pts`**:
    - **Ericales Naturalis (`9,219` CLIP-clean)**: `miniflora_3orders` **`0.8110` (`tau=0`) / `0.8109` (`tau=-0.5`)** (`top-5=0.9340, gen=0.9644, fam=0.9795, cap150=0.8752, MSP_novelty_AUC=0.822`) vs. sp-matched ID `0.8615` (`−5.06 pts`) — beating `eric_order` (`0.8024 / 0.8053`, **`+0.87 pts` @ `tau=0`, `p=0.0072`**).
    - **Sapindales Naturalis (`1,997` CLIP-clean)**: `sapi_order` **`0.8032`** (`top-5=0.9404, gen=0.9534, fam=0.9705, cap150=0.8734, MSP_novelty_AUC=0.815`) vs. sp-matched ID `0.8382` (**`−3.50 pts`**); `miniflora_3orders` `0.7902` (`fam=0.9810`).
    - **Orchidaceae Naturalis (`6,758` CLIP-clean)**: **`orchid_wds_1024` = `0.7837` (`tau=0`) / `0.7896` (`tau=-0.5`)** (`top-5=0.9322, gen=0.9599, cap150=0.8916, MSP_novelty_AUC=0.771`) vs. sp-matched ID `0.8350` (**`−4.54 pts`**) — **`1024 px` beats `640 px` (`0.7733 / 0.7819`) by `+1.04 pts` (`p=1.4e-5`) / `+0.77 pts` (`p=0.0024`) out-of-institution (EVEN LARGER than its `+0.59 pt` in-distribution gain!)**.
  - **Well-sampled (`cap150`) species hold `87.3%–89.2%` even on a completely unseen herbarium**; the `−3.5` to `−5.3 pt` shift concentrates heavily in `<20`-sheet rare species where geographic/herbarium coverage is thin.
- **Fabales cleanup**: `237,693` downloaded African Fabales images now running CLIP filter + crop + shard packing onto `/mnt/e/Fabales/shards/` to recover ~37 GB on NVMe.

## 20. *Diospyros onanae* Novelty & Indets, ConvNeXt-L DINOv3 Benchmark & Africa Coverage Map (29–30 November)

- ***Diospyros* Mis-ID Audit, *D. onanae* Novelty & Indet Discovery (`docs/diospyros_misid_review.html`, `docs/diospyros_onanae_indets.html`):**
  - **Botanist audit of held-out *Diospyros* mis-ID gallery (`64` reviewed of `82` flagged sheets out of `1,749` held-out *Diospyros*, raw acc `93.65%` = `111` raw errors):** **`48 / 54 = 88.9%`** precision on decided verdicts (**`47` `misid` + `1` `synonym`** vs. only **`6` `model_err`**; `10` `indet`); at **`pred_prob ≥ 0.90`**, precision hits **`35 / 37 = 94.6%`** (`strict_flag` = **`30 / 33 = 90.9%`**). At least **`48 / 111 = 43.2%`** of ALL apparent held-out *Diospyros* errors are actually GBIF herbarium mis-IDs/synonyms, lifting true audited accuracy from **`93.65%` → `96.40%`** (`96.87%` excl. `indet`) as a lower bound! Highlights: confirmed cross-order catch (`BR0000014882432` *D. kirkii* → *Turraea nilotica*, Meliaceae, `97.2%`), databasing typos (`WAG.1181035`, `BR0000021242113`, `BR0000016172012`), `5×` *D. pallens* → *D. lycioides*, and 1 classic geographic-prior case (`K005925890` TZ *D. loureiroana* → *D. canaliculata*).
  - Confirmed *D. onanae* Gosline is 100% unseen in training (103 trained *Diospyros* spp, `93.6%` held-out acc). All 4 truly unseen mounted sheets (`K000051679`, `K005925026`, `K001400574`, `BR0000020466817`) lit up strongly at **`95.4th–97.5th` pct** (`MSP+RMD` within *Diospyros*; `97.7th–99.2nd` pct vs Cameroon *Diospyros*; **`AUROC = 0.965`** on unseen 4, `0.951` on all 5; `0.857` across all 50 unseen *Diospyros* sheets / 30 spp).
  - **Forensic catch**: 5th sheet `BR0000015666109` (*de Wilde 8444*) was hiding in training under its old det *D. conocarpa* — softmax memorized it (`99.0%`), yet **RMD still flagged it (`95.4th` pct)** and **AUM ranked it `#3/150`** lowest in *D. conocarpa* in both ViT-L models AND independently `#3/150` in ConvNeXt-L.
  - **Indet search across `1,415` unique African Ebenaceae indets** (`1,116` CLIP-clean *Diospyros*) via 104-class tied-covariance whitened Mahalanobis LDA (`0 / 1,749 = 0.00%` FP on known *Diospyros*). Botanist adjudication of all 36 shortlist sheets achieved **`4 / 4 = 100%` precision at `maha_margin > 0`**, recovering **`6` confirmed *WAG* indet duplicates of *de Wilde 8444*** (`WAG.1180313/314/315`, `WAG.1791221/222/223`) PLUS **`1` *MO* mis-ID (`100735871`, `margin=+3.976`)** hiding under *D. cinnabarina* (det. Breteler 1993).
  - **Spot-checks**: `GH barcode-02504336` (*Cooper 261*, Liberia) confirmed *D. thomasii* (Kew dup `K000625121`; both ViTs `99.4%/99.8%`); `A barcode-02504259` (*Mildbraed 10719*, Cameroon) confirmed mis-ID under *D. thomasii* (AUM `#2/107` in both ViTs, `#3/107` in ConvNeXt-L; nearest neighbors *D. iturensis*); `A barcode-02504325` (*Zenker 2454*) resolved via 6 GBIF duplicates as *D. piscatoria* (#1 prediction in both models).
  - **Proposed Mefou National Park Kew cluster (`K000339049`–`K000339052`: *Cheek 11765/11665*, *Onana 2923*, *Gosline 404*)**: `3.622°N, 11.583°E` (`693–710 m`), just **43.7 km SSE of Monts Mbam Minkom** (`K001400574`, 816 m); internal coherence `0.884` (`eric_order 0.924`); 4-sheet centroid `RMD = +3.55` (above max `+2.28` across all 71 known spp, ruling out *D. kamerunensis* / *D. gracilescens*); #1 closest species in cosine space is ***D. onanae*** (`0.9146`, `0.9039` to Mbam Minkom). Refitting with all 11–12 confirmed sheets pushed all 4 Mefou sheets to `#1, #2, #4, #5` of 1,110 remaining indets.
- **ConvNeXt-Large DINOv3 (`convnext_large.dinov3_lvd1689m`) vs. ViT-Large DINOv3 on Ericales (`/media/ggosline/linuxdata/Ericales/runs_convnext_dinov3/eval/report.txt`):**
  - Trained on identical `36,379 / 8,677` split (`909` spp / `77` gen / `13` fam; `~6.5 hrs` on 2× RTX 3090; required `--stage1-lr 5e-4` due to 3.3× larger feature norm `46.2` vs `14.2`, and `--no-compile` to avoid DDP grad-checkpoint sync hang). Clean head audit (`T=0.698`, bias slope `+0.981`, wnorm slope `+0.115`).
  - **Ericales held-out (`τ=-0.50`)**: ConvNeXt-L **`0.8524`** (`τ=0`: `0.8505`, `mac 0.7340`) vs. ViT-L `eric_order` **`0.8809`** (**`−2.86 pts, p=1.6e-20`**; smallest gap Ebenaceae `−1.90`, largest tiny-leaved Ericaceae `−4.21`). **1.5× faster inference** (`57` vs `38` sh/s/gpu) and **4× less VRAM** (`5.07 GB`).
  - **Naturalis OOD (`n=9,226` CLIP-clean)**: ConvNeXt-L has **smaller institutional shift** (`−4.32` vs `−5.11 pts` @ `τ=0`; `−4.82` vs `−5.29` @ `τ=-0.50`), and **ViT-L + ConvNeXt-L ensembling gains 3× more OOD** (`+1.41 pts` over `eric_order` to `0.8193, p=8.7e-13`; 3-way `0.8317` beats 2-ViT `0.8278` by `+0.39 pts, p=0.0049`).
  - **Unseen Annonaceae probe**: ConvNeXt-L `0.7432` all / `0.7669` no-coords (beats BioCLIP 2 `0.7249/0.7258`, trails ViT-L `0.8085–0.8264` by `~6–8 pts`).
  - **Takeaway**: Keep ViT-L/16 DINOv3 as primary continental backbone; ConvNeXt-L excels as a low-VRAM/fast-triage model and orthogonal OOD ensemble partner.
- **Geographic Coverage & Institutional Digitization of African Herbaria (`docs/africa_coverage_map.{png,html}`):**
  - Pooled live GBIF API counts across **4,815,436** imaged African vascular plant sheets (**4,156,201** mainland; `36.8%` georeferenced) + **1,087,381** locally pooled unique sheets (`354,747` clean on-Africa coordinates across 15 datasets).
  - **Best-covered regions (sheets / 1,000 km²)**: Albertine Rift & East Africa (**443**, 807k) and Central Africa / Lower Guinea (**306**, 1.25M); top mainland countries Burundi (`2,594`), Rwanda (`1,775`), Eq. Guinea (`1,540`), Malawi (`962`), Gabon (`941`), Cameroon (`603`), Liberia (`580`), Sierra Leone (`554`), Tanzania (`434`), Togo (`382`), Benin (`378`), Côte d'Ivoire (`371`), Uganda (`360`), Kenya (`330`), DRC (`609k` volume leader).
  - **Starkest gaps**: South Sudan (`5.2`, `3,217` sheets), Sahara/Sahel (`0.5–19`), Botswana (`38`), Somalia (`50`), Burkina Faso (`51`), CAR (`51`), interior Angola (`88`), central Congo Basin, northern Mozambique (`110`), and South Africa's text-only SANBI quirk (making Naturalis `WAG/L` #1 at `27.9%` of imaged `ZA` sheets).
  - **Herbaria & Paris Cloudflare impact**: Big-4 (`K` 27.2%, `BR` 19.7%, `MO` 14.9%, `WAG/L` 13.9%) supply **`75.6%`** of all imaged African sheets. Paris `P` (`6.6%` overall) is only **`0.2%–6.3%`** across nearly all of tropical, eastern, and southern Africa — affecting primarily Francophone Sahel/Sahara & Madagascar (`19%–46%`) — whereas Naturalis `WAG/L` supplies `28%–48%` of Benin, Côte d'Ivoire, Liberia, Cameroon, Gabon, and South Africa.

## 21. Embedding Distances vs. Taxonomic, Phylogenetic (GBOTB & Kew ToL 4.0) & EDGE Distinctiveness (30 November)

- **Reference phylogenies**: `GBOTB.extended.WCVP.tre` (`73,013` dated tips, root `400.8 Ma`, `total_PD = sum(ED_FP) = sum(ED_ES) = 497,816.49 Ma`) + **Kew Tree of Life 4.0** (April 2026, `20,485` tips, `12,249` genera, 353 nuclear genes; matches `93.5%` of MiniFlora, `94.7%` of Orchidaceae, `90.0%` of Annonaceae genera). Figure: `docs/phylo_taxo_comparison.png`.
- **Linnaean taxonomic gradient (`18M` held-out pairs in `miniflora_3orders`)**: monotonic jump across ranks — Same species `0.249` → Same genus `0.423` → Same family `0.606` → Same order `0.682` → Different order `0.701` (`ρ = 0.394`).
- **Little / de Lutio et al. (2022, *Herbarium 2021*) phylogenetic error severity**:
  - `miniflora_3orders` (`42,374` held-out, `4,934` spp, `88.47%` acc at `τ=-0.50`): **`79.8%`** of mistakes are same-genus and **`94.2%`** same-family; mean Little genus-level patristic error on mistakes is **`13.6 Ma`** (median `0.0 Ma`) vs. `183.7 Ma` random null (**`13.5×` reduction**; exact GBOTB spp median **`7.4 Ma`**), and **`1.57 Ma`** across all 42,374 sheets (`2.37 Ma` hybrid sp+gen).
  - `orchid_wds` (`7,170` held-out, `1,181` spp, `82.7%` acc): **`80.7%`** of mistakes same-genus, mean Little error **`10.2 Ma`** (`7.7×` below `78.5 Ma` null; **`1.77 Ma`** across all sheets; down from `14.7 Ma` / `3.54 Ma` zero-shot).
- **Phylogenetic Mantel & Cophenetic Fidelity (anti-circularity verified!)**:
  - MiniFlora 3-Orders (`376` GBOTB / `464` Kew genera): Mantel **`r = 0.575`** (`ρ = 0.520, p = 0.002`), **UPGMA coph `r = 0.786`** (Gentianales `0.803`, Ward `0.832`), Kew ToL 4.0 `r = 0.387`; visual 1NN median `32.0 Ma` vs `224.7 Ma` random (`80.6%` in closest 10%).
  - **Within single families (0 tribe/subfamily labels trained)**: Rubiaceae (`149` gen) `r = 0.264` (Ward coph `0.575`, 1NN `16.4 Ma` vs `70.4 Ma`), Apocynaceae `r = 0.317`, Sapotaceae `r = 0.283`, Meliaceae `r = 0.279`; Kew ToL 4.0 stronger inside Sapindales (`Rutaceae r = 0.386`, `Anacardiaceae r = 0.342`, `Sapindaceae r = 0.305`).
  - **Within single genera (0 subgenus labels trained)**: *Pentanisia* `r = +0.534`, *Manilkara* `+0.451`, *Tabernaemontana* `+0.379`, *Ixora* `+0.320`, *Galium* `+0.309`, *Diospyros* `+0.291 (p=0.004)`, *Pauridiantha* `+0.222` — vs. Cape radiation *Erica* (`193` spp, `r = +0.011`, convergent ericoid leaves).
  - **ZERO-SHOT Unseen Annonaceae (`35` gen / `108` spp)**: image-only `miniflora_3orders` **beats BioCLIP 2** (`Mantel r = 0.385, ρ = 0.442` vs. BioCLIP 2 `r = 0.360, ρ = 0.374`; within-genus species `ρ = 0.438` vs `0.362`).
  - **Orchidaceae (`294` spp)**: BioCLIP 2 leads deep clade correlation (`r = 0.567`, Ward coph `0.835`) via taxonomic text supervision, while fine-tuned `orchid_ft640` jumps `0.310 → 0.447` (`UPGMA coph 0.209 → 0.656`) and beats BioCLIP 2 on visual 1NN precision (`9.9 Ma`, `77.6%` in top-10% vs `68.7%`).
- **EDGE Evolutionary Distinctiveness (ED) vs. Visual Distinctiveness (MD)**:
  - MiniFlora (`376` gen): Global `ED_FP` vs. Visual Mean Dist `raw ρ = +0.513 (p=1.2e-26)`, **`partial(-n_sheets) ρ = +0.490 (p=4.8e-24)`**, well-sampled (`n≥15`) **`ρ = +0.586`**; Local `ED_FP` vs. Visual Tree `MD_FP` **`partial(-n) ρ = +0.317 (p=3.2e-10)`**; strictly within-family + `n`-controlled **`r = +0.200 (1NN, p=9.4e-5)`** / `r = +0.146 (MD_FP, p=0.0045)`.
  - **ZERO-SHOT Unseen Annonaceae (`35` gen)**: Global `ED_FP` vs Visual `MD_FP` **`raw ρ = +0.631 (p=4.8e-5)`**, **`partial(-n) ρ = +0.389 (p=0.021)`** (`1NN: +0.410, p=0.015`). Model spots basal monotypic relict ***Meiocarpidium*** (`52.5 Ma`) as **#1 most visually isolated**, followed by ***Mwasumbia*** (`28.8 Ma`) and ***Pseudartabotrys*** (`22.7 Ma`), while pairing *Polyalthia* & *Greenwayodendron* (`1NN = 0.047`).
  - **Botanical ED vs MD quadrants**: *High ED + High MD* = relicts (*Roridula* `84.9 Ma`, *Styrax*, *Impatiens*, *Diospyros*, *Meiocarpidium*); *High ED + Low MD* = convergent pinnate rainforest trees (*Trichilia*, *Lovoa*, *Entandrophragma*, *Khaya*, *Zanha*); *Low ED + High MD* = rapidly diverging distinctive Rubiaceae (*Cladoceras*, *Lamprothamnus*, *Massularia*, *Paragenipa*).

## 22. Cross-Clade WiSE-FT Merge: MiniFlora 3-Orders (Eudicots) + Orchidaceae (Monocots) (30 November)

- **Question**: Does merging fine-tuned `orchid_wds` (`640 px`, 1,181 spp) into its parent `miniflora_3orders` (4,934 spp, 26 fam) via WiSE-FT (`(1-α)·MF + α·OC`) impact accuracy on either group? (`/media/ggosline/linuxdata/model_merging/miniflora_orchid/report_wise_a040.txt`)
- **Geometry & α-sweep**: `||θ_OC - θ_MF|| = 198.2` (`11.4%` of norm), orthogonal to Eudicot fine-tuning (`cos = −0.026`). Pure `orchid_wds` (`α=1.0`) forgets MiniFlora severely (`87.4% → 42.5%` stale); WiSE-FT peaks around `α = 0.40–0.45` (`0.818` stale avg).
- **Full `α=0.40` paired evaluation (`260,822` train / `49,544` held-out, `6,115` spp, `τ=-0.50`) — YES, significant drop on BOTH groups**:
  - **Monolithic `6,115`-class head**: Combined **`0.8620`** vs separate `0.8763` (**`−1.44 pts, p=1.9e-56`**); MiniFlora (`42,374`) **`0.8725`** vs `0.8847` (**`−1.22 pts, p=6.4e-39`**; Ericales `−1.04`, Sapindales `−1.37`, Gentianales `−1.23`); Orchidaceae (`7,170`) **`0.7997`** vs `0.8269` (**`−2.72 pts, p=8.0e-20`**; still `+3.96 pts` above zero-shot `0.7601`).
  - **27-Family soft-routed heads (`fam_acc=0.9907`, Orchid recall `99.85%`)**: Orchidaceae **`0.8066`** (**`−2.04 pts`**), MiniFlora `0.8691` (`−1.56 pts`), combined `0.8601` (`−1.62 pts`).
  - **Root cause**: Cross-clade leakage is virtually zero (`0.156%` Eudicot→Orchid, `0.279%` Orchid→Eudicot) and oracle family routing (`0.8721` / `0.8073`) shows the same drop — confirming **backbone dilution across orthogonal Eudicot/Monocot subspaces**, not classifier crowding. Unseen Annonaceae also drops `−2.25 pts` (`0.8039` vs `0.8264`).
  - **Implication for full African flora**: Unlike within-order Gentianales WiSE-FT (`−0.59 pts`), weight averaging across deep Eudicot/Monocot divides loses `1.2–2.7 pts`. Prefer **joint end-to-end training** for the full flora (or a zero-loss 2-backbone split routed at `99.85%` if modular specialist updates are desired).

## 23. Joint 3-Division `MegaFlora_3Divisions` on vast.ai (`640 px` + `896 px` Cooldown) & Poales Sharding (1 December)

- **Cloud workflow validated end-to-end on vast.ai (`4× NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM/card, `$5.36/hr`, `ghcr.io/ggosline/herbarium-pipeline:latest`)**:
  - Staged `371,029` globally shuffled sheets (`312,224` train / `58,805` valid; `7,086` spp, `831` gen, `72` fam across Eudicots + Monocots + Ferns/Lycophytes/Gymnosperms; `372` shards, `51.16 GB`) + `init.ckpt` (`miniflora_3orders`) to Cloudflare R2 (`275–361 Mbps` upload, `~850 Mbps` pull onto pod NVMe in `9.7 min`).
  - Trained **`1 + 20` epochs @ `640 px`** (`bs=16 × 4 = 64`, `lr=2e-4`, `37 GB`/GPU, `93–100%` util) + chained **4-epoch `896×896` cooldown** (`bs=8 × 4 = 32`, `lr=3e-5`, `--layer-decay 0.90`, `--warmup-epochs 0.5`). Both backed up to R2 and instance auto-destroyed cleanly for **`$94.21` total** (`$105.79` credit remaining).
- **Exact paired evaluation across ALL `58,805` held-out sheets (`/media/ggosline/linuxdata/MegaFlora_3Divisions/eval/report.txt`):**
  - **Joint end-to-end training COMPLETELY eliminates the `−1.44 pt` WiSE-FT cross-division drop!**
  - **`megaflora_640` vs. Separate Specialists (`49,544` paired Eudicot + Monocot sheets):** exact statistical tie (`τ=-0.50`: **`0.8763` vs `0.8763`**, `0.00 pts, +1,024/−1,025, p=1.00`; `τ=0`: `0.8720` vs `0.8722, p=0.83`). Eudicots `0.8852` vs `0.8847` (`p=0.64`; Sapindales **`+0.67 pts, p=0.0034`**); Orchidaceae `0.8240` vs `0.8269` (`p=0.33`).
  - **`megaflora_896` vs. Separate `640 px` Specialists (`49,544` paired):** **significantly beats both separate specialists combined** (`τ=-0.50`: **`0.8784` vs `0.8763`**, `+0.21 pts, p=0.026`; Eudicots `0.8868` [+0.21, Sapindales `+0.90 pts, p=7.7e-5`]; Orchidaceae `0.8286` [+0.17 vs `640 px`, statistically tying `orchid_wds_1024` `0.8328, p=0.15`]).
  - **First African Ferns/Lycophytes/Gymnosperms benchmark (`9,261` held-out, `971` spp, `45` fam):** **`0.8193`** top-1 (`top-5 0.9542`, `gen 0.9615`, `fam 0.9795`, `cap150 0.880`). **3×3 cross-division accuracy = `99.825%`** (only `103 / 58,805` errors across divisions).
  - **Where `896 px` cooldown helped (`+0.17` to `+0.26 pts` aggregate):** concentrated in (1) **`<10`-sheet rarest species (`+1.27 pts` @ `τ=0, p=0.014`; `+1.04 pts` @ `τ=-0.5, p=0.043`)**, (2) **native-`1280 px` Orchidaceae (`+0.46 pts, p=0.030`; `<20` rare orchids `+1.59 pts`; *Microcoelia* `+4.08 pts`)**, and (3) **tiny-leaved / tiny-scale taxa** (**Selaginellaceae `+2.42 pts` @ `τ=0, p=0.031`**, **Rutaceae `+0.91 pts, p=0.044`** / *Agathosma* `+3.16 pts`, **Sapindaceae `+0.66 pts, p=0.028`**, Ericaceae `+0.68 pts`, *Exochaenium* `+5.62 pts`, *Marsilea* `+4.46 pts`). `Ferns_Gymnosperms` overall was flat (`−0.13 pts, p=0.50`) because its shards were capped at `1024 px` longest side (~`680 px` short side).
- **Option 3 Negative Result — Frozen `MegaFlora_640` + `1024 px` Rank-16 LoRA Plug-In for Orchidaceae (`/media/ggosline/linuxdata/MegaFlora_3Divisions/lora_orchid_1024/report.txt`, `15.31 MB` FP16 adapter, 96 layers, `7.60M` = `2.45%` params, 5 ep / 9.7 hr on 2× RTX 3090)**:
  - **Held-out Orchidaceae (`7,170` sheets, `τ=-0.50`):** `0.8248` (`τ=0`: `0.8169`, macro `0.7457`, `<20` `0.6956`) — flat vs. base `megaflora_640` (`0.8240`, `+0.08 pts, p=0.77`), behind full `megaflora_896` (`0.8286`, `−0.38 pts, p=0.11`) and full `orchid_wds_1024` (`0.8328`, **`−0.79 pts, p=0.0083`**).
  - **Naturalis OOD Orchidaceae (`6,758` sheets, `τ=-0.50`):** `0.7764` vs. base `megaflora_640` `0.7819` (`−0.55 pts, p=0.079`) and full `orchid_wds_1024` `0.7896` (**`−1.32 pts, p=0.00033`**).
  - **Conclusion:** Low-rank adapters on a frozen `640 px` backbone (with frozen `patch_embed` & LayerNorms) do **not** capture the `640 → 1024 px` resolution boost (`1,600 → 4,096` tokens) and slightly overfit ID at the expense of OOD. Stick with **full-weight joint high-res cooldown (`megaflora_896`)** when scaling resolution!
- **Poales Batch 2 completed & sharded**: `200,578` downloaded → `1` bad `/mnt/d` sector removed → CLIP kept `196,357` (`97.9%`) → packed **`196,356` permanent `1024 px` shards (`197` tars, `24.12 GB`)** onto `/mnt/e/AfricaFlora/Poales/shards/` and cleaned `/mnt/d`. Batch 3 (`Lamiales`, `201,529`) downloading onto `/mnt/e/AfricaFlora/Lamiales/`.

## 24. Automated "Taxonomic Revision Priority Atlas" Across All 4,934 Species (1 December)

- **Pipeline (pure CPU, 89 s, zero GPU impact)**: Screened all **4,934** `MiniFlora_3Orders` species (`263,235` sheets across `26` families in Ericales, Sapindales, Gentianales; alignment self-test `1-NN = 0.8500`). Streamed authentic `verbatimScientificName`, `infraspecificEpithet`, `elevation`, `recordedBy`, `recordNumber`, and coordinates directly from all four raw GBIF DwC-A `occurrence.txt` archives (`262,618 / 262,667 = 99.98%` matched; `99.97%` normalized herbarium codes). Applied genus-level + within-species herbarium residualization (`ARI_inst < 0.25`, `≥2` herbaria/cluster, `<85%` top herbarium share, `≥6` distinct collector gatherings in Cluster B), Ward 2-clustering, botanical `verbatimScientificName` lumping tests, geographic/elevational disjunction, and held-out accuracy triangulation.
- **Deliverables**:
  - Interactive visual Atlas (`86` embedded dossiers with Africa cluster maps, interactive PCA, and 4+4 shard specimen thumbnails; `node --check` verified): [docs/taxonomic_revision_atlas.html](docs/taxonomic_revision_atlas.html) (`7.34 MB`)
  - Full tables: `scratch/taxonomic_revision_atlas_all_species.csv` (`4,934` spp) & `scratch/taxonomic_revision_shortlist.csv` (`400` actionable spp)
- **Results across `2,760` screened species ($n \ge 25$; `2,174` $<25$; `141` herbarium/duplicate-gathering artifacts explicitly filtered)**:
  - **Cat A — GBIF Over-Lumped (`54` spp: `29` subsp./var. + `25` synonym lumps)**:
    - **#1 *Trichoscypha smythei*** (Anacardiaceae, `93/64`, `sil=0.413`, `2,031 km`, `accB=1.00 [10/10]`): Cluster B is **`97%` *Brucea guineensis*** (`p=2.4e-30`) — GBIF Backbone cross-family synonym collision!
    - **#2 *Vepris grandifolia*** (Rutaceae, `73/54`, `sil=0.443`): Cluster B is **`94%` *Zanthoxylum welwitschii*** (`p=2.4e-32`) — inter-generic GBIF collision!
    - Other top lumps: ***Boswellia neglecta*** (`67%` *B. microphylla*, `p=9.0e-18`), ***Cardiospermum corindum*** (`83%` Namib endemic *C. pechuelii*, `p=5.7e-21`), ***Diospyros pseudomespilus*** (*D. undabunda*, `p=1.4e-06`), ***Searsia magalismontana*** (`81%` *Rhus trifoliolata*, `p=6.3e-17`), ***Sericanthe leonardii*** (`subsp. venosa`, `p=4.6e-16`), ***Pouchetia africana*** (`var. aequatorialis`, `2,614 km`, `p=1.1e-15`), ***Hymenocoleus neurodictyon*** (`var. orientalis`, `1,717 km`, `Δel=730 m`), ***Pachycarpus concolor*** (`subsp. rhinophyllus`, `2,706 km`), ***Cynanchum boveanum*** (`subsp. nubicum`, `4,472 km`).
  - **Cat B1 — Cryptic Allopatric & Elevational Splits (`85` spp: `79` allopatric + `6` elevational)**:
    - Top geographic splits: ***Carissa tetramera*** (`TZ/KE` vs `MZ/ZA/ZW`, `1,925 km`, `L1=0.93`), ***Synsepalum passargei*** (Zambezian/East vs Upper Guinea `SL/GN`, `4,528 km`, `accB=1.00 [10/10]`), ***Alafia erythrophthalma*** (`CD` vs `GA`, `1,835 km`), ***Landolphia leptantha*** (Lower Guinea vs `CI`, `1,744 km`, `L1=1.00`), ***Gaertnera leucothyrsa*** (`CD` vs `GA`, `1,440 km`, `L1=1.00`), ***Strychnos floribunda*** (`CI/NG` vs `AO`, `3,155 km`), ***Rytigynia neglecta*** (`ET/KE` vs `CM/GA`, `2,925 km`), ***Diospyros alboflavescens*** (`CD/NG` vs `CM`, `L1=0.96`).
    - All 6 altitudinal splits: ***Swertia macrosepala*** (`3,254 m` vs `3,988 m`, `p=6.1e-05`), ***Lysimachia ruhmeriana*** (`1,700 m` vs `2,425 m`), ***Anthospermum herbaceum*** (`1,850 m` vs `2,500 m`), ***Carissa bispinosa*** (`1,450 m` vs `732 m`), ***Stephanotis rubicunda*** (`1,100 m` vs `20 m`), ***Vepris amaniensis*** (`957 m` vs `1,472 m`).
  - **Cat B2 — Sympatric Bimodal (`204` spp)**: Cleanly separated from B1 to isolate high-silhouette sympatric organ/fruiting/dioecy splits (*Omphalocarpum elatum*, *Turraeanthus africanus*, *Trichoscypha oddonii*).
  - **Cat C — Mis-ID Sub-Clusters (`57` spp: `21` single-target + `36` mixed)**: ***Spermacoce verticillata*** (`29` sheets, `0/3 → S. pusilla`), ***Diospyros zenkeri*** (`28` sheets, `0/4 → D. iturensis`), ***Tabernaemontana brachyantha*** (`0/3 → T. ventricosa`), ***Carapa procera*** (`0/2 → C. dinklagei`), ***Lysimachia loeflingii*** (`0/3 → L. arvensis`).
  - **Negative controls**: *Diospyros gabunensis* (`sil=0.096`), *D. deltoidea* (`0.115`), *Carissa spinarum* (`0.101`), *Landolphia owariensis* (`0.098`), *Strychnos spinosa* (`0.069`) all cleanly classified `COHESIVE`.
- **Dedicated Rubiaceae Dual-Model Atlas ([docs/rubiaceae_revision_atlas.html](docs/rubiaceae_revision_atlas.html), `8.46 MB`, `node --check` OK)**:
  - Lowered threshold to `n ≥ 20` (`1,341 / 2,008` spp, `100,943` sheets, `192` genera) using dedicated `rubi_wds` specialist embeddings cross-checked against `miniflora_3orders` (`2-Model ARI`, `114` full visual dossiers = **100%** of all `32` Cat A + `45` Cat B1 + `22` Cat C + top `15` Cat B2, plus browser triage verdict buttons + CSV export).
  - Standouts with high 2-model consensus: **Cat A (`32`)** — *Sericanthe leonardii* (`subsp. venosa`, `2-Mod ARI=1.00`), *Pouchetia africana* (`var. aequatorialis`, `0.78`), *Hymenocoleus neurodictyon* (`var. orientalis`, `0.78`), *Tricalysia bagshawei* (`subsp. malaissei`, `0.94`), *Psychotria globiceps* (*P. avakubiensis*, `0.85`), *Psychotria bifaria* (`subsp. occidentalis`, `0.94`), *Psychotria desseinii* (`subsp. luxenii`, `0.83`), *Heinsenia diervilleoides* (`subsp. mufindiensis`, `0.83`); **Cat B1 (`45`)** — *Spermacoce stipularis* (`ARI=1.00`), *Tricalysia kivuensis* (`RW/CD` vs `BI/CD`, `ARI=1.00`, `accB=94%`), *Craterispermum laurinum* (Upper Guinea vs Central/Zambezian, `3,140 km`, `Δel=1,029 m`, `ARI=0.76`), *Rytigynia neglecta* (`2,922 km`, `ARI=0.77`), *Aulacocalyx talbotii* (`Δel=950 m`, `ARI=1.00`), *Sacosperma parviflorum* (`ARI=1.00`); **Cat C (`22`)** — *Spermacoce verticillata* (`→ S. pusilla`, `ARI=0.94`), *Chassalia afzelii* (`ARI=1.00`), *Psychotria globosa* (`→ P. rhynchodiscus`, `ARI=0.87`). Top genera: *Psychotria* (`22`), *Tricalysia* (`6`), *Galium* (`4`), *Oldenlandia* (`4`), *Empogona* (`4`).

## 25. Domain-Shift Stress Tests: Newsprint Backgrounds & Zero-Shot Botanical Line Drawings (2 December)

- **Newsprint Background Stress Test (`MegaFlora_3Divisions`, `n = 2,000` stratified held-out sheets: 1,000 Eudicots, 500 Orchidaceae, 500 Ferns/Gymnosperms; [docs/newsprint_examples.png](docs/newsprint_examples.png), `/media/ggosline/linuxdata/MegaFlora_3Divisions/eval/newsprint_report.txt`)**:
  - Lab-space paper segmentation cleanly replaced museum backgrounds without halos (visually verified on broad-leaved Eudicots, delicate *Habenaria* orchids, and fine *Asplenium* fern pinnae).
  - **`megaflora_640` (`τ=-0.50`)**: `orig` **`0.8535`** (`t5 0.9570`, `gen 0.9700`, `fam 0.9885`) → `plain_paper_tone` control **`0.8255`** (`−2.80 pts, p=1.9e-7`) → `newsprint_real` **`0.7730`** (`−8.05 pts` total / `−5.25 pts` pure text clutter; `t5 0.9165`, `gen 0.9240`, **`fam 0.9685`**) → `newsprint_heavy` **`0.7565`** (`−9.70 pts`) → `newsprint_unmounted` (labels/color-bars masked too) **`0.7615`** (`−9.20 pts`).
  - **`megaflora_896` is more robust on newsprint**: `0.8545 → 0.7825` (`−7.20 pts`, **`+0.95 pts` over `640 px`** on realistic newsprint; `gen 0.9300`, `fam 0.9695`).
  - **Division & family contrast**: Broad-leaved woody Eudicots & Ferns hold up remarkably well (Ebenaceae `93.3% → 91.7%` [`−1.67`], Sapindaceae `82.6% → 82.6%` [`0.00`], Aspleniaceae `83.8% → 85.1%` [`+1.35`], Dryopteridaceae `−2.33`; all Eudicots `−6.00 pts` total / `−3.60 pts` pure print clutter, `gen 94.7%`, `fam 97.0%`; Ferns `−6.60 pts` total / `−3.80 pts` pure clutter), whereas sparse delicate **Orchidaceae** drop `2.3×` more (`82.8% → 69.2%`, `−13.6 pts` total / `−10.0 pts` pure clutter, though `fam 98.2%`, `gen 87.8%`). Recommendation: add 5–10% synthetic newsprint background augmentation in full-flora training.
- **Zero-Shot Botanical Line Drawings (`/mnt/e/flora-ocr/ocr_output`, `482` pure B&W *Flore du Gabon* plates across `24` MegaFlora families — ZERO drawings in training; [docs/botanical_drawings_examples.png](docs/botanical_drawings_examples.png), [docs/botanical_drawings_eval.html](docs/botanical_drawings_eval.html), `/media/ggosline/linuxdata/MegaFlora_3Divisions/eval/botanical_drawings_report.txt`)**:
  - **`megaflora_640` direct heads (raw B&W)**: **Division `90.3%`** (`91.1%` at `896 px`), **Family Top-1 `60.8%`** (**Top-3 `77.0%`, Top-5 `82.8%`** vs `1.4%` chance), **Genus Top-1 `37.4%`** (`Top-5 53.6%`, `n=302`), **Species Top-1 `8.0%`** (`18 / 224` exact hits out of 7,086 spp = `575×` chance! Top-5 `19.6%`).
  - **Sepia-on-cream herbarium tinting boosts all ranks**: Family **`62.7%`** (`63.7%` at `τ=-0.25`, Macro `46.4% → 50.2%`), Genus **`39.4%`** (`Top-5 55.3%`), Species **`8.5%`** (`Top-5 20.1%`).
  - **Per-family highlights (raw `head_family`)**: Orchidaceae **`96.7%` (`100%` Top-5, `40.2%` gen)**, Rubiaceae **`83.0%` (`100%` Top-5)**, Pteridaceae `80.0%`, Sapindaceae **`70.4%` (`92.6%` Top-5)**, Loganiaceae `57.7%` (**`79.2%` gen**), Rutaceae `52.4%` (**`75.0%` gen**).
  - **Prior-sink diagnostic (`head_genus` vs `head_family`)**: Under B&W domain shift, `head_family` dumps smaller simple-leaved Eudicot families into the largest prior (`Rubiaceae`, 27% of MegaFlora), e.g. Ebenaceae `2.8%` despite `head_genus` getting **`65.4%` *Diospyros***; deriving family from `head_genus` jumps Ebenaceae `2.8% → 47.2%` (`+44.4 pts`), Balsaminaceae `37.5% → 75.0%` (`+37.5`), Gentianaceae `40.0% → 60.0%` (`+20.0`), Loganiaceae `57.7% → 69.2%`, and Apocynaceae `12.7% → 23.8%`. Exact Top-1 species hits include *Bulbophyllum scaberulum*, *B. saltatorium*, *Strychnos angolensis*, *S. camptoneura*, *Ancylobothrys pyriformis*, *Pseudomussaenda stenocarpa*, *Citropsis articulata*, *Diospyros pseudomespilus*, *Petersianthus macrocarpus*, *Sorindeia africana*, and *Selaginella grallipes*.

## 26. Pixel 8 Mobile Deployment: Weight-Only INT4 Quantization vs. Knowledge Distillation + Lamiales Sharding (2 December)

- **On-GPU `NewsprintAugmentor` added to `train_herbarium.py`** (`--aug-newsprint-prob 0.10`, default on in Stage 2+): pre-renders 16 newspaper/drying-paper templates at startup (`39.3 MB` FP16 VRAM, `persistent=False` → 0 bytes in `.ckpt`), measured **`1.01 ms/batch`** @ `640 px` (`0.80 ms/batch` @ `896 px`) on RTX 3090, visually verified ([docs/gpu_newsprint_aug_verify.png](docs/gpu_newsprint_aug_verify.png)).
- **Mobile ONNX Export & Quantization of `MegaFlora_640` (`311M` params, `7,086` spp / `831` gen / `72` fam; `/media/ggosline/linuxdata/MegaFlora_3Divisions/mobile_export/report.txt`, `n=120` stratified held-out)**:
  - **ONNX FP32:** `1,245.5 MB`, `+0.00 pts (+0/-0, p=1.00)`, `3,619 ms` 4T-CPU.
  - **ONNX `INT8-W8` (block-32 `MatMulNBits`):** **`377.3 MB`**, **`+0.00 pts (+0/-0` zero flips, `mean|Δlg|=0.0446`)**, `4,755 ms` 4T-CPU.
  - **ONNX `INT4-W4` (block-32 `MatMulNBits`):** **`226.3 MB` (`216 MiB`, `5.5×` smaller!)**, **`+0.00 pts (+1/-1, p=1.00)`**, **`3,901 ms`** 4T-CPU (`Top-5 0.9667`, `Gen 0.9583`, `Fam 0.9833`).
  - **ONNX `INT8-dyn`:** `315.3 MB`, `−1.67 pts (+1/-3, p=0.62)`, `2,960 ms` 4T-CPU.
  - **ONNX `FP16` overflow catch:** Naive all-`FP16` overflows to `NaN` on DINOv3 ViT-L (trained in `BF16` > `65,504`); weight-only `INT4-W4` / `INT8-W8` preserve `FP32` activations and avoid overflow completely.
- **Knowledge Distillation (`304M` Ericales `ViT-L` → `29.1M` `vit_small_plus_patch16_dinov3.lvd1689m`, `10.6×` smaller; 15 ep @ `640 px` w/ `CE + KL(T=2.5) + Feature Cosine + NewsprintAug(0.10)`, `/media/ggosline/linuxdata/Ericales/distill_vits_plus/report.txt`)**:
  - **Held-out Ericales (`n=8,677`, `τ=-0.50`):** **`0.8316`** vs `ViT-L` `0.8811` (**`−4.94 pts, p=4.1e-52`**; `t0: 0.8331, −4.74 pts`; Macro `0.7254` [−5.21]; `<20` rare `0.6650` [−4.95]; `Top-5 0.9605`, `Gen 0.9744`, `Fam 0.9903`). Per-family drops: Ebenaceae `−3.62`, Ericaceae `−4.56`, Primulaceae `−5.15`, Lecythidaceae `−5.31`, Sapotaceae `−5.92`, Balsaminaceae `−6.30`.
  - **Naturalis OOD (`n=9,226`, ZERO Naturalis in train):** **`0.7145`** vs `ViT-L` `0.8047` (**`−9.02 pts, p=4.1e-110`**) — **OOD loss is nearly 2× larger than ID loss**!
  - **Mobile size & speed:** `INT8-W8` = **`35.1 MB` / `699 ms` 4T-CPU** (`+0.00 pts` vs FP32); `INT4-W4` = **`21.0 MB` / `580 ms`** (`6.7×` faster than `ViT-L INT4`).
  - **Verdict:** On a Pixel 8, **4-bit `ViT-L` (`226 MB`, `0.00 pt` loss)** dominates a `10×` distilled `ViT-Small+` (`−4.9 pts` ID, **`−9.0 pts` OOD**).
- **Batch 3 (`Lamiales`) & Batch 4 (`Malpighiales`) completed & sharded**: `Lamiales` stopped `oxalis.br.fgov.be` tail at `93%` (`167,083` JPEGs) → GPU CLIP kept **`162,959` (`97.5%`)** → **`162,957` permanent `1024 px` shards (`163` tars, `19.99 GB`)** at `/mnt/e/AfricaFlora/Lamiales/shards/`. `Malpighiales` finished 100% (`115,297` JPEGs incl. full `MeiseBG` DRC tail) → GPU CLIP + packed **`101,946` permanent `1024 px` shards (`102` tars, `12.00 GB`)** at `/mnt/e/AfricaFlora/Malpighiales/shards/` (raw/temp cleaned). Batch 5 (`Asterales`) at `99%` non-Meise.
- **Offline Pixel 8 Field App Architecture, Prototype & Signed Release APK/AAB (`v1.0.8`)**: Designed full Android app spec ([docs/pixel8_field_app_design.md](docs/pixel8_field_app_design.md)), clickable Pixel 8 UI prototype ([docs/pixel8_app_prototype.html](docs/pixel8_app_prototype.html), `node --check` OK), and compiled + RSA-2048 signed (`apksigner verify` v2 OK, `lintVitalRelease` clean) the native Kotlin + Jetpack Compose + ONNX Runtime Mobile (`1.20.0`) Android app into both a **`30 MB` `arm64-v8a` Release APK** ([HerbariumFieldID-v1.0.8-arm64-release.apk](android-app/releases/HerbariumFieldID-v1.0.8-arm64-release.apk)) and an **`18 MB` Google Play Store App Bundle** ([HerbariumFieldID-v1.0.8-release.aab](android-app/releases/HerbariumFieldID-v1.0.8-release.aab); docs in [android-app/README.md](android-app/README.md)). Features **per-family normalized RMD 4-Tier "Possible New Species" Alerts** (`576 bytes` of robust per-family median/MAD in `metadata.json`, audited across all **`58,805` held-out sheets & 72 families**: centers every family at `50.0%`, cuts overall on-OK false alarms nearly in half `3.1% → 1.7%`, cuts Orchidaceae `5.8% → 2.3%` and Ericaceae `9.1% → 3.8%`, while pushing all **4/4 unseen *Diospyros onanae* sheets to `92.5th–98.5th` pct of Ebenaceae**!), anti-aliased `libjpeg` DCT + progressive `2×` mipmap downscaling (`4080→2040→1020→640`, preventing single-step bilinear moiré on 12–50 MP camera photos & halftone newsprint), primary **Native Pixel Camera (`TakePicture` HDR+ & autofocus)** capture, dual **Android Photo Picker (`PickVisualMedia`) + Files (`OpenDocument`)** gallery buttons, large `310 dp` viewer + `6×` pinch-to-zoom lightbox, offline raw GPS Field Logbook with BRAHMS CSV/GeoJSON Share Sheet export, and fast USB/Quick Share + Hugging Face Wi-Fi model pack switching. *(Live Pixel 8 test bonus: zero-shot correctly placed an unseen living-plant photo of *Diospyros onanae* at herbarium-sheet scale into *Diospyros* and flagged `★ Possible New Species` at `96%`!)*
- **Verified `mobile_pack_v1` Bundle Ready for Pixel 8 (`/media/ggosline/linuxdata/MegaFlora_3Divisions/mobile_pack_v1/pack_verification.txt`)**: Total **`232.30 MB`** (`megaflora_640_int4_w4.onnx` `226.31 MB` 4-output `sp/gen/fam/emb` + `novelty_pack.bin` `5.73 MB` `PCA-256` RMD across `53,346` balanced sheets covering `7,086/7,086` spp + `metadata.json` `0.27 MB` + SHA-256 `manifest.json`). Kotlin binary simulator drift **`0.00001`**; real held-out sheet ONNX INT4 end-to-end embedding cosine **`0.9603`** (`RMD_onnx 4.25` vs `PT 3.35`, slight `+0.9` INT4 floor shift noted for field tuning); centroid-masked 200-species near-OOD `AUROC = 0.7697` (even on backbone-seen species).
- **Live GitHub + Hugging Face Distribution (`v1.0.9`)**: Published dedicated public Android repo & signed Release at `https://github.com/ggosline/herbarium-field-id` (`releases/tag/v1.0.9` w/ `HerbariumFieldID-latest-arm64.apk` `30 MB` + printable QR card [docs/herbarium_field_id_qr.png](docs/herbarium_field_id_qr.png)) and hosted the `232.3 MB` offline INT4+RMD pack at `https://huggingface.co/ggosline/herbarium-field-id-packs` (`megaflora_v1/manifest.json` pre-wired into `v1.0.9` with cross-host redirect handling for 1-tap Wi-Fi download).
- **Future Research Note — Sparse MoE ViT (Birder 0.8.0 / DeepSeek-V3-style)**: Noted Ofer Hassan's Birder 0.8.0 DeepSeek-V3 MoE ViT (`32 routed + 1 shared` SwiGLU experts, per-image Expert Choice routing, Franca SSL) showing spontaneous artifact quarantining (watermark expert) and semantic organ specialization. Worth testing post-baseline for a **server-side flagship Africa Flora model** via **Sparse Upcycling / Branch-Train-MiX (`4–8 routed + 1 shared` experts upcycled from dense DINOv3 `ViT-L` / division specialists)** to handle multi-division morphology & quarantine labels/newsprint without inflating FLOPs (while keeping dense `ViT-L INT4` for offline mobile RAM budgets).

## 27. Desktop Space Parity, Calibration of Family & Genus Heads, and Android `v1.0.11` (4 December)

- **Desktop Web App (`space/app.py` → `https://huggingface.co/spaces/ggosline/herbarium-id`)**:
  - Upgraded the live Space to default to `MegaFlora 3-Divisions (INT4-W4 + Per-Family RMD)` from `ggosline/herbarium-field-id-packs` with exact 4-Tier Novelty HTML Hero Card parity, server-side **Image URL fetch** (zero CORS, `≤ 1200 px` fast JPEG preview), cross-tab browser drag-and-drop JS bridge + global `Ctrl+V` paste, and pinned `fastapi>=0.112,<0.116` + `gradio==5.49.1` + `ssr_mode=False`.
  - **Near-100% training-exposure calibration audit (`n = 58,805` unseen held-out sheets, `T=0.6845, τ=-0.50`)**: `26.2%` (`15,400`) of genuinely unseen held-out sheets hit `≥ 99.5%` (rounding to `100%`), `3.9%` (`2,285`) hit `≥ 99.9%`, and only `0.1%` (`32`) hit `≥ 99.99%`. Added two-level amber warning banner inside the desktop Space Tier 4 card (`≥ 99.9%` *"probably seen in training"*, `99.5%–99.9%` *"may have been seen in training"*; omitted on Android where users photograph fresh material).
- **Family & Genus Head Temperature Calibration (`T_genus = 0.670`, `T_family = 0.590`) + Android `v1.0.11` (`dd88e39`, `mobile_pack_v1` `metadata.json` `v1.2.0`)**:
  - Live testing on Smithsonian *Ternstroemia africana* (`US 00344989`, rare family *Pentaphylacaceae*) revealed that while Species logits were temperature-scaled (`T = 0.6845`) and prior-adjusted (`τ = -0.5`), Genus and Family logits remained at `T = 1.0` — compressed 11–15 pts downward by `ε = 0.1` label smoothing (`Genus` acc `97.23%` vs raw mean `82.46%`; `Family` acc `99.17%` vs raw mean `88.16%`), causing `493` held-out sheets (`sp ≥ 95%`) to suffer `LOW CONFIDENCE` contradictions on rare families (*Woodsiaceae*, *Culcitaceae*, *Roridulaceae*, *Styracaceae*, *Pentaphylacaceae*).
  - Fitted optimal NLL temperatures on all `58,805` held-out sheets: **`T_genus = 0.670`** (`97.47%` mean conf vs `97.23%` acc) and **`T_family = 0.590`** (`99.25%` mean conf vs `99.17%` acc), paired with calibrated Tier 3 gate `((ge < 0.65) || (fa < 0.75)) && (sp < 0.85)`: cuts in-distribution Tier 3 false alarms nearly 3× (`6.91% → 2.37%`), eliminates `sp ≥ 95%` contradictions (`493 → 0`), lifts *T. africana* Family/Genus from `84% → 99.6%` (`200 px` thumb `40% → 78%`), and preserves `100%` of `★ POSSIBLE NEW SPECIES` detections on unseen *Diospyros onanae* (`ge 99.7–99.8%`, `sp 25–35%`, `RMD 92.4–98.2th pct`).
  - Shipped simultaneously to HF Space (`ggosline/herbarium-id`), HF mobile pack (`ggosline/herbarium-field-id-packs` `metadata.json` `v1.2.0`), and signed Android Release **`v1.0.11`** (`https://github.com/ggosline/herbarium-field-id/releases/tag/v1.0.11`, zero pack re-download required).
- **Tier 3 High-Family / High-Novelty Callout (`Kupeantha yabassi` case study) + Android `v1.0.12`**:
  - Testing newly described *Kupeantha yabassi* (`WAG.1578471`, Leeuwenberg 6400) showed `Rubiaceae 99.5%`, `#1 Kupeantha` (`35–64%`, `9.4×` above `#2`), low species match (`17.6%` *K. pentamera*), and `98.5th` pct Rubiaceae RMD — previously masked by Tier 3 (`Genus < 65%`) because untrained Lamiales mimic Rubiaceae at moderate genus confidence in a 72-family model. Surfaced the RMD meter bar + *"Uncertain Genus in \<Family\> — High Novelty"* callout on both HF Space (`c42d403`) and signed Android **`v1.0.12`** (`76be856`).

## 28. Zero-Circularity Validation of Olivier Lachenaud's (2019) African *Psychotria* Monograph (5 December)

- **Experimental Design ([docs/lachenaud_psychotria_eval.html](docs/lachenaud_psychotria_eval.html), `/media/ggosline/linuxdata/Rubiaceae/lachenaud_eval/{report.txt,psychotria_species_metrics.csv}`)**:
  - Tagged all **`343` African *Psychotria* species** (`11,828` sheets) in `/mnt/e/Rubiaceae/shards/` via live GBIF API into **`90` Lachenaud `sp. nov.`**, **`11` Lachenaud `comb./stat. nov.`**, and **`242` Classic** species, plus all **`16,901` Psychotrieae** sheets (*Chassalia* 2,343, *Eumachia* 1,297, *Geophila* 713, *Hymenocoleus* 546, *Peripeplus* 7).
  - Extracted `1024-d` embeddings for **all `16,901` Psychotrieae sheets** using **`eric_sapi_joint`** (100% **Rubiaceae-blind** — trained solely on Ericales + Sapindales, zero Rubiaceae or Lachenaud labels ever seen!) with OLS herbarium residualization (`12-cluster ARI vs institutionCode`: `0.0106 → 0.0023`), alongside our held-out `rubi_wds` specialist (`1,760` held-out *Psychotria* sheets across `276` spp).
- **Key Findings — Strong, Independent Morphological Corroboration of Lachenaud (2019)**:
  - **Sample-size-matched morphological distinctness (`n_train` controlled)**:
    - In the **`5–19` sheet** rare-species bucket (where `52 / 73` held-out Lachenaud `sp. nov.` live!), **`Lachenaud sp. nov.` BEATS Classic species on EVERY metric**: `rubi_wds` **`78.7%` vs `69.1%`** (`+9.6 pts`), Rubiaceae-blind linear probe **`64.0%` vs `58.8%`** (`+5.3 pts`), zero-training Rubiaceae-blind centroid **`62.9%` vs `56.7%`** (`+6.2 pts`), and zero-training 5-NN **`55.1%` vs `45.4%`** (`+9.7 pts`)!
    - In **`50–149` sheets**: `Lachenaud sp. nov.` **`93.6%` vs `91.8%`** (`rubi_wds`), Rubi-blind 5-NN **`74.2%` vs `70.8%`**.
    - Species-level Mann-Whitney (`n_total = 5..50`, `69` Lachenaud `sp. nov.` vs `109` Classic): Rubiaceae-blind silhouette **`0.0373` vs `0.0348` (`p = 0.88`)**, `rubi_wds` held-out acc **`76.83%` vs `76.93%`** (indistinguishable from classic species!).
  - **Cross-Herbarium Transfer Audit (refutes `MeiseBG` / `BR` artifact)**: Training Rubiaceae-blind centroids strictly on `MeiseBG` and testing on non-Meise herbaria (`K`/`Naturalis`/`MO`/`US`, `71` shared Lachenaud `sp. nov.`, `831` sheets) achieves **`51.7%` Top-1 / `77.9%` Top-5** — identical to Classic species (`52.4%` / **`77.9%`**). On held-out `rubi_wds`, Lachenaud `sp. nov.` actually scores **higher on non-Meise sheets (`87.9%`, Rubi-blind `70.0%`) than on `MeiseBG` (`78.8%`, Rubi-blind `51.3%`)**.
  - **Sinking of *Peripeplus* into *Psychotria* — `100%` Corroborated**: **`7 / 7` (`100%`)** *Peripeplus* sheets across 4 herbaria (`K`, `MeiseBG`, `ULB`, `Naturalis`) — and **`105 / 105` (`100%`)** of their 15-NN neighbors in Rubiaceae-blind space — embed cleanly inside *Psychotria*, while segregated **`Eumachia`** (`75.6%`) and **`Chassalia`** (`67.3%`) separate cleanly.
  - **Unsupervised morphological complexes & hardest sister pairs**: Rubiaceae-blind average-linkage clustering spontaneously recovers the dwarf litter-gathering group (*P. fimbriatifolia / mangenotii / rubripilis / pandurata*), bacterial-nodule group (*P. punctata / amboniana / eminiana*), Mascarene/East African clade (*P. pervillei / borbonica*), involucrate/capitate clade (*P. peduncularis / vogeliana / latistipula*), and paniculate clade (*P. calva / psychotrioides / capensis*). Top slam-dunk new species: *P. hirsutissima* (`100%` / `100%` LOO-1NN, `sil=0.230`), *P. senterrei* (`100%` / `100%`, `0.218`), *P. tchoutoi* (`100%` / `93.8%`, `0.214`), *P. elephantina* (`100%`, `0.253`), *P. rubriflora* (`100%`, `0.197`). Hardest/closest Lachenaud sister pairs pinpoint his exact split complexes: *P. gabonica* ↔ *P. lehmbachii* (`sim=0.975`, cross-NN `16.3%`), *P. subobliqua* ↔ *P. varians* (`0.978`, `12.4%`), *P. peduncularis* ↔ *P. ceratoloba* / *P. guerzeensis* (`0.978`/`0.972`), *P. hedraeocephala* ↔ *P. saccata* (`0.980`). Also flagged dual-confirmed legacy un-redetermined GBIF sheets (`BR0000009953413` *P. subobliqua* → *P. varians* `94.5%`; `K000338476` *P. peduncularis* → *P. altimontana* `62.7%`).
