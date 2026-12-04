# Herbarium Pipeline — Organized Research & Engineering Summary

*Updated: 2026-12-02*

This is the master topical summary of the African herbarium vision pipeline. It organizes all verified experiments, architectural comparisons, botanical case studies, geographic coverage analyses, and engineering lessons into self-contained topics. For the day-by-day chronological lab log, see [FINDINGS_2026-11.md](../FINDINGS_2026-11.md).

---

## Table of Contents

1. [Training, Scaling & Pipeline Engineering](#1-training-scaling--pipeline-engineering)
   - [Speed, Storage & WebDataset Engineering](#speed-storage--webdataset-engineering)
   - [Root-Cause Training Fixes](#root-cause-training-fixes)
   - [Master Held-Out Model Benchmark Table](#master-held-out-model-benchmark-table)
   - [Monolithic Multi-Order Scaling & Resolution Findings](#monolithic-multi-order-scaling--resolution-findings)
   - [Full Mainland African Vascular Flora Prep](#full-mainland-african-vascular-flora-prep)
2. [Model Architectures & Foundation-Model Benchmarks](#2-model-architectures--foundation-model-benchmarks)
   - [Classifier Head Design & Routing](#classifier-head-design--routing)
   - [ConvNeXt-Large DINOv3 vs. ViT-Large DINOv3](#convnext-large-dinov3-vs-vit-large-dinov3)
   - [BioCLIP 2 vs. Fine-Tuned DINOv3 (Dicots & Unseen Monocots)](#bioclip-2-vs-fine-tuned-dinov3-dicots--unseen-monocots)
3. [Out-of-Institution Generalization (Unseen Herbarium: Naturalis)](#3-out-of-institution-generalization-unseen-herbarium-naturalis)
4. [Weight-Space Model Merging](#4-weight-space-model-merging)
5. [Novel Species Detection, Indet Discovery & AUM Mis-ID Triage (*Diospyros onanae*)](#5-novel-species-detection-indet-discovery--aum-mis-id-triage-diospyros-onanae)
   - [AUM Mis-ID Curation, Taxonomist Audit & GBIF Label-Noise Floor](#aum-mis-id-curation-taxonomist-audit--gbif-label-noise-floor)
   - [*Diospyros onanae* Novelty Detection & Forensic Catch](#diospyros-onanae-novelty-detection--forensic-catch)
   - [Indet Discovery Across 1,415 African Ebenaceae Sheets & Botanist Adjudication](#indet-discovery-across-1415-african-ebenaceae-sheets--botanist-adjudication)
   - [Proposed Mefou National Park Kew Cluster](#proposed-mefou-national-park-kew-cluster)
6. [Taxonomic Clustering & Cryptic-Species Discovery](#6-taxonomic-clustering--cryptic-species-discovery)
7. [Phylogenetic, Taxonomic & EDGE Distinctiveness Comparison](#7-phylogenetic-taxonomic--edge-distinctiveness-comparison)
   - [Linnaean Taxonomic Gradient & Little / de Lutio (2022) Error Severity](#linnaean-taxonomic-gradient--little--de-lutio-2022-error-severity)
   - [Phylogenetic Fidelity of Embedding & Cluster Distances (GBOTB & Kew ToL 4.0)](#phylogenetic-fidelity-of-embedding--cluster-distances-gbotb--kew-tol-40)
   - [EDGE Evolutionary Distinctiveness (ED) vs. Visual Distinctiveness (MD)](#edge-evolutionary-distinctiveness-ed-vs-visual-distinctiveness-md)
8. [Interpretability, Botanical Traits & Environmental Signal](#8-interpretability-botanical-traits--environmental-signal)
   - [Causal Feature Ablations (What Characters Does the Model Use?)](#causal-feature-ablations-what-characters-does-the-model-use)
   - [Botanical Trait Linear Probes (Flore du Gabon)](#botanical-trait-linear-probes-flore-du-gabon)
   - [Environmental Signal (Wet vs. Dry Climate)](#environmental-signal-wet-vs-dry-climate)
9. [Geographic Coverage & Institutional Digitization of African Herbaria](#9-geographic-coverage--institutional-digitization-of-african-herbaria)
   - [Best-Covered Regions & Fine-Scale Hotspots](#best-covered-regions--fine-scale-hotspots)
   - [Digitization & Sampling Deserts](#digitization--sampling-deserts)
   - [Institutional Dominance, Paris `P` Cloudflare Impact & Naturalis `WAG/L`](#institutional-dominance-paris-p-cloudflare-impact--naturalis-wagl)
10. [Related Literature, Novelty Positioning & Key Citations](#10-related-literature-novelty-positioning--key-citations)
11. [Index of Interactive Dashboards, Figures & Raw Reports](#11-index-of-interactive-dashboards-figures--raw-reports)

---

## 1. Training, Scaling & Pipeline Engineering

### Speed, Storage & WebDataset Engineering
- **Compute**: 2× RTX 3090 (300 W). Disabling gradient checkpointing (`--no-grad-checkpoint --batch-size 6 --accum 2`) gained **+21.1%**, and enabling multi-GPU `torch.compile(model.backbone)` gained another **+21.7%** while reducing VRAM by 0.5 GB — a combined **+46% speedup** (**54.8 min/epoch** on 85k Rubiaceae sheets; **~33 min/epoch** on 51k Gentianales non-Rubi; **~40 hr** total for the 263k-sheet 3-Order Mini-Flora).
- **WebDataset Shards**: Packing `.tar` + `.idx` shards onto `/mnt/e` (SATA HDD) streams via CPU DALI decode at **108 sheets/s** (0 skipped), keeping NVMe free for downloads and checkpoints.
- **Storage hygiene**: `/mnt/d` (`/dev/sda3`) has physical bad sectors; all permanent shards and future downloads are routed to `/mnt/e/AfricaFlora/`.
- **Mainland Africa policy**: Active training datasets strictly exclude Madagascar and Indian Ocean islands (`MG, RE, MU, SC, KM, YT`), as including Madagascar artificially inflated mainland novelty AUROC.

### Root-Cause Training Fixes
Diagnosing a `−1.43 pt` drop on early `eric_sapi_joint` (74% concentrated in `<20`-sheet rare species) uncovered severe `head_species.bias` collapse (`[-26.7, -10.8]`, slope `+2.91`), caused by (1) `timm.optim.muon.Muon` reading `adamw_lr` instead of scheduler-updated `lr`, (2) routing head weights through Muon, and (3) uncentered log-prior bias clamping. Fixes (in `train_herbarium.py`, intentionally kept uncommitted until ready):
- `_MuonSyncLR` subclass synchronizing `adamw_lr = lr` on every scheduler step.
- **Stage 1**: pure `AdamW(lr=0.003, wd=0.01, betas=(0.9, 0.999))` + centered log-prior bias init (`log(c) - mean(log(c))`, clamped `[-3, +3]`). *(Note: for ConvNeXt-Large DINOv3, whose 1536-D features have `||f||₂ = 46.2` vs. ViT-L's `14.2`, Stage-1 LR must be reduced to `5e-4` to prevent logit explosion.)*
- **Stage 2**: `_MuonSyncLR` (`stage2_lr=1.5e-4`, `wd=0.01`, `head_lr_mult=3.0`), step-wise linear warmup (`interval="step"`, `0.05 → 1.0`, eliminating the Epoch-1 LR cliff), optional `--layer-decay`, `torch.compiler.reset()` before Stage 2, canonical `_orig_mod.` stripping on save, post-split herbarium-balanced `--max-per-class 150`, and on-GPU **`NewsprintAugmentor` (`--aug-newsprint-prob 0.10`, default on in Stage 2+)** (`1.0 ms/batch` @ `640 px`, `39 MB` VRAM, `0` checkpoint bytes).

### Master Held-Out Model Benchmark Table
| Model | Backbone | Scope | Held-out | Top-1 (`τ=0`) | Top-1 (`τ=-0.5`) | Top-5 | Genus | Family | Macro (`τ=-0.5`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `eric_order` | ViT-L/16 DINOv3 | Ericales (13 fam, 909 spp) | 8,677 | 0.8806 | **0.8809** | 0.9604 | 0.9851 | 0.9945 | 0.7775 |
| `eric_convnext_l` | **ConvNeXt-L DINOv3** | Ericales (13 fam, 909 spp, exact split) | 8,677 | 0.8505 | **0.8524** | 0.9500 | 0.9789 | 0.9919 | 0.7340 |
| `sapi_order` | ViT-L/16 DINOv3 | Sapindales (8 fam, 948 spp) | 8,914 | 0.856 | 0.860 | 0.954 | 0.971 | 0.987 | 0.776 |
| `eric_sapi_joint` (soft-routed) | ViT-L/16 DINOv3 | 21 fam, 1,857 spp | 17,591 | 0.866 | — | 0.961 | — | 0.990 | 0.740 |
| `rubi_wds` (all fixes) | ViT-L/16 DINOv3 | Rubiaceae (2,008 spp, 194 gen) | 15,539 | 0.8945 | **0.9010** | 0.9726 | 0.9756 | — | 0.8606 |
| `gent_nonrubi_from_rubi` | ViT-L/16 DINOv3 | 4 non-Rubi Gentianales fam (1,069 spp) | 9,244 | 0.8831 | **0.8865** | 0.9685 | 0.9725 | 0.9970 | 0.8109 |
| **`miniflora_3orders`** | **ViT-L/16 DINOv3** | **3 Orders (26 fam, 4,934 spp, 568 gen)** | **42,374** | **0.8815** | **0.8847** | **0.9679** | **0.9767** | **0.9933** | **0.8235** |
| `orchid_wds` (640 px) | ViT-L/16 DINOv3 | Orchidaceae (1,181 spp, 94 gen) | 7,170 | 0.8173 | 0.8269 | 0.9406 | 0.9665 | — | 0.7438 |
| `orchid_wds_1024` | ViT-L/16 DINOv3 | Orchidaceae 5-ep `1024 px` cooldown | 7,170 | 0.8208 | 0.8328 | 0.9444 | 0.9668 | — | 0.7494 |
| **`megaflora_640`** | **ViT-L/16 DINOv3** | **3 Divisions (72 fam, 7,086 spp, 831 gen)** | **58,805** | **0.8631** | **0.8673** | **0.9633** | **0.9723** | **0.9917** | **0.7955** |
| **`megaflora_896`** | **ViT-L/16 DINOv3** | **3 Divisions + 4-ep `896 px` cooldown** | **58,805** | **0.8654** | **0.8689** | **0.9629** | **0.9730** | **0.9919** | **0.7989** |

### Monolithic Multi-Order Scaling & Resolution Findings
- **5,000-species monolithic scaling (`miniflora_3orders`)**: A single 4,934-class head statistically tied all 4 separate specialist models combined at `τ=0` (`0.8815` vs `0.8819`, `p=0.71`), **beat them at `τ=-0.50`** (`0.8847`, `+0.28 pts, p=0.013`; order `0.9970`, family `0.9933`, `<20`-sheet rare spp `0.7593`), beat soft-routed 26-family heads (`0.8790`), and set an all-time record on completely unseen **Annonaceae** (**`0.8264` all / `0.8432` no-coords**, `top-5=0.9449`, `macro=0.8166`).
- **7,086-species 3-Division Joint Scaling (`megaflora_3divisions`, vast.ai `4× RTX PRO 6000 Blackwell`, `$94.21` total; [report.txt](file:///media/ggosline/linuxdata/MegaFlora_3Divisions/eval/report.txt))**:
  - **Completely eliminates the `−1.44 pt` WiSE-FT Eudicot↔Monocot merge penalty!** On all `49,544` paired Eudicot + Monocot sheets (`τ=-0.50`), `megaflora_640` **exact-ties** the separate specialists (`0.8763` vs `0.8763`, `0.00 pts, p=1.00`; Eudicots `0.8852` vs `0.8847, p=0.64`, Sapindales `+0.67 pts, p=0.0034`; Orchidaceae `0.8240` vs `0.8269, p=0.33`). Adding the 4-ep `896 px` cooldown (`megaflora_896`) **significantly beats both separate specialists combined** (`0.8784` vs `0.8763`, `+0.21 pts, p=0.026`; Eudicots `0.8868`, Sapindales `+0.90 pts, p=7.7e-5`; Orchidaceae `0.8286`, tying `orchid_wds_1024` `0.8328, p=0.15`).
  - **First-ever African Ferns, Lycophytes & Gymnosperms benchmark (`9,261` held-out, `971` spp, `45` fam):** **`0.8193`** top-1 (`top-5 0.954`, `gen 0.962`, `fam 0.980`, `cap150 0.880`; Blechnaceae `93.9%`, Cyatheaceae `86.5%`, Polypodiaceae `86.1%`, Cupressaceae `85.9%`). **3×3 cross-division accuracy = `99.825%`** (only `103 / 58,805` cross-division errors).
  - **Where `896 px` cooldown actually helps:** Modest in aggregate (`+0.17` to `+0.26 pts`), but concentrates strongly in (a) **`<10`-sheet rarest species** (**`+1.27 pts` @ `τ=0, p=0.014`**, **`+1.04 pts` @ `τ=-0.5, p=0.043`**), (b) **native-`1280 px` Orchidaceae** (`+0.46 pts, p=0.030`; `<20` rare orchids **`+1.59 pts`**; leafless *Microcoelia* `+4.08 pts`), and (c) **tiny-leaved / tiny-scale taxa** (**Selaginellaceae `+2.42 pts` @ `τ=0, p=0.031`**, **Rutaceae `+0.91 pts, p=0.044`** led by *Agathosma* `+3.16 pts`, **Sapindaceae `+0.66 pts, p=0.028`**, Ericaceae `+0.68 pts`, tiny *Exochaenium* `+5.62 pts`, *Marsilea* `+4.46 pts`). `Ferns_Gymnosperms` overall was flat (`−0.13 pts, p=0.50`) because its shards were `1024 px` longest side (~`680 px` short side), leaving no extra native pixels for `resize_shorter=896`.
  - **Full-flora cloud validation:** First end-to-end vast.ai + Cloudflare R2 pipeline (`ghcr.io/ggosline/herbarium-pipeline:latest`, `4× RTX PRO 6000 96 GB`, `$5.36/hr`, `99–100%` GPU util, periodic R2 checkpoint backups, automatic instance destruction on verified upload) ran 100% unattended — confirming **one unified monolithic ViT-L model trained jointly at `640 px` on vast.ai** is the right architecture for the full mainland African vascular flora!
- **Option 3 Experiment — Zero-Forgetting `1024 px` Rank-16 LoRA Plug-In on Frozen `MegaFlora_640` (Orchidaceae, `15.31 MB` FP16 adapter = `2.45%` params, 5 ep / 9.7 hr on 2× RTX 3090; [report.txt](file:///media/ggosline/linuxdata/MegaFlora_3Divisions/lora_orchid_1024/report.txt))**:
  - **Held-out Orchidaceae (`n=7,170`, `τ=-0.50`):** `0.8248` (macro `0.7457`, `<20` `0.6956`, `top-5 0.9441`) — statistically flat vs. base `megaflora_640` (`0.8240`, `+0.08 pts, p=0.77`), behind full `megaflora_896` (`0.8286`, `−0.38 pts, p=0.11`) and significantly behind full `orchid_wds_1024` (`0.8328`, **`−0.79 pts, p=0.0083`**).
  - **Out-of-institution Naturalis Orchidaceae (`n=6,758`, `τ=-0.50`):** `0.7764` vs. base `megaflora_640` `0.7819` (`−0.55 pts, p=0.079`) and vs. full `orchid_wds_1024` `0.7896` (**`−1.32 pts, p=3.3e-4`**).
  - **Takeaway:** While frozen-backbone rank-16 LoRA achieves strict zero-forgetting (`15.3 MB`), it **does not replicate full-weight high-res cooldown gains** — adapting from `640 → 1024 px` (`1,600 → 4,096` tokens) requires updating `patch_embed`, LayerNorms, and full-rank attention/MLP weights (`megaflora_896` / `orchid_wds_1024`), not just low-rank linear residuals.
- **Resolution & Magnified-ROI Diagnostic (`orchid_wds` on 1280 px shards)**:
  - Zero-retrain RoPE upscaling degrades accuracy (`640 px 0.8269 → 896 px 0.8176 → 1024 px 0.8021`).
  - Feeding raw `2×` magnified saliency ROIs into a whole-sheet model drops accuracy by **`−40.38 pts`** (`0.8269 → 0.4232`), proving the backbone is tightly calibrated to whole-sheet physical scale (~`0.66 mm/px`).
  - A short 5-epoch **`1024×1024` fine-tuning cooldown** (`orchid_wds_1024`) adds **`+0.59 pts`** in-distribution (`0.8269 → 0.8328, p=0.0031`) and **`+1.04 pts`** out-of-institution on Naturalis (`p=1.4e-5`). Thus **`640 px`** is within ~0.6 pts of `1024 px` at 1/3 the compute — the right default for continental-scale training, with an optional short high-res cooldown at the end.

### Full Mainland African Vascular Flora Prep
- **Target**: `4.16M` mainland African imaged GBIF vascular plant records across `68` orders (`158.8k` ferns/lycophytes/gymnosperms = `3.8%`), capped per species (~150 train) for cloud training (vast.ai).
- **Taxonomy reconciliation**: Legacy local collections reconciled against live GBIF DwC-As — Cyperaceae (`36,507` local; `859` Naturalis names updated under *Cyperus* revision), Acanthaceae (`8,521` local; `1,221` = `14.3%` updated under Justicieae split), Celastraceae/Salacia (`3,880` local + `10,351` R2 shards).
- **Batch status (as of 2026-12-02)**:
  - **Completed & sharded**: Ericales, Sapindales, Rubiaceae, Gentianales non-Rubi, Orchidaceae, Fabales (`232.6k`), Ferns & Gymnosperms (`68.5k`), **Poales (`196,356` sheets in `197` shards, `24.1 GB`)**, **Lamiales (`162,957` sheets in `163` shards, `19.99 GB`, `97.5%` CLIP-clean)**, plus 11 R2 archive families (`~1.41M` total pooled local sheets).
  - **In progress**: Batch 4 **`Malpighiales`** (`154,468` downloading onto `/mnt/e/AfricaFlora/Malpighiales/`; Batch 5 `Asterales` DwC-A already pre-staged).
  - **Naturalis adaptive daemon** (`naturalis_adaptive_queue.py`): Single-stream polite fetcher (`12s` adaptive delay; Orchidaceae `7,289/7,289` done, Gentianales `17,329/17,329` done, Fabales `5,250+ / 47,336` with `0` errors).

---

## 2. Model Architectures & Foundation-Model Benchmarks

### Classifier Head Design & Routing
- **Standard linear head + post-hoc logit adjustment (`τ=-0.5`)**: Consistently the strongest single-head design once bias collapse is fixed (`rubi_wds`: **0.9010** top-1, **0.8606** macro; `miniflora_3orders`: **0.8847**).
- **Cosine-normalized (no-bias) heads**: Consistently underperformed by **`−0.7` to `−0.8 pts`** (`eric_sapi_joint` `0.849` vs `0.857`; `rubi_wds` `0.887` vs `0.8945`).
- **Soft-routed per-family heads (`P(fam) × P(sp|fam)`)**: Recovered nearly the entire pre-fix multi-order drop on `eric_sapi_joint` (`0.866` vs separate `0.870`), and enables 5-second head-only taxonomic updates. Once the optimizer bias collapse was fixed, a single monolithic 4,934-class head (`0.8847`) outperformed soft-routed 26-family heads (`0.8790`).

### ConvNeXt-Large DINOv3 vs. ViT-Large DINOv3
Trained **`convnext_large.dinov3_lvd1689m`** on the exact Ericales split (`36,379` train / `8,677` held-out; 909 spp / 77 gen / 13 fam; `--no-compile`, `--stage1-lr 5e-4`, `--stage2-lr 1e-4`, 20 ep, ~6.5 hrs on 2× RTX 3090; [report.txt](file:///media/ggosline/linuxdata/Ericales/runs_convnext_dinov3/eval/report.txt)):

| Metric (`τ=-0.50` unless noted) | ConvNeXt-L DINOv3 | ViT-L/16 DINOv3 (`eric_order`) | ViT-L + ConvNeXt-L Ensemble | Takeaway |
|---|---:|---:|---:|---|
| **Ericales held-out Top-1** | 0.8524 | **0.8809** *(+2.86 pts, p=1.6e-20)* | **0.8858** *(+0.47 pts, p=0.0032)* | ViT-L decisively stronger standalone |
| **Ericales Macro / `<20` rare** | 0.7340 / 0.6574 | **0.7775 / 0.7145** | — | ViT-L stronger on fine/rare taxa |
| **Per-family gap** | Ebenaceae `−1.90`, Sapotaceae `−2.77`, Primulaceae `−2.86`, Balsam. `−3.07`, **Ericaceae `−4.21`** | — | **Ericaceae `+0.85 pts`** | Largest ViT-L advantage on tiny-leaved Ericaceae |
| **Naturalis OOD (`n=9,226`, `τ=0` / `τ=-0.5`)** | 0.7762 / 0.7749 | **0.8023 / 0.8052** | **0.8144 / 0.8193** (**`+1.41 pts, p=8.7e-13`**) | **3× larger ensemble gain OOD than ID!** |
| **Institutional shift (Naturalis vs matched ID)** | **`−4.32` / `−4.82 pts`** | `−5.11` / `−5.29 pts` | — | **ConvNeXt-L has smaller institutional shift** |
| **3-way OOD Ensemble** (`ViT-mini + ViT-eric + CN-L`) | — | 2-ViT: `0.8278` | **3-way: `0.8317`** (**`+0.39 pts, p=0.0049`**) | Genuine cross-architecture diversity |
| **Unseen Annonaceae probe (`n=2,177`)** | `0.7432` all / `0.7669` no-coords | `0.8085–0.8264` all | — | Beats BioCLIP 2 (`0.7249`), trails ViT-L by `~6–8 pts` |
| **Inference speed & VRAM (`640 px`)** | **57 sh/s/gpu · 5.07 GB** | 38 sh/s/gpu · ~20 GB | — | **1.5× faster, 4× less VRAM** |
| **AUM mis-ID replication** | `BR0000015666109` **`#3/150`**, `02504259` **`#3/107`** | `#3/150`, `#2/107` | — | Confirms mis-IDs are data truth, not ViT quirks |

- **Engineering gotchas documented**: (1) ConvNeXt-L features have `3.3×` larger L2 norm than ViT-L (`46.2` vs `14.2`), so Stage-1 `lr=5e-3` explodes (`loss 15–30`) → use `--stage1-lr 5e-4`; (2) `torch.compile` + `grad_checkpoint` hung at post-val DDP sync → use `--no-compile` with `ulimit -n 65536`.
- **Conclusion**: **Keep ViT-L/16 DINOv3 as the primary full-flora backbone** (`+2.9 pts` ID, `+6–8 pts` cross-family transfer, superior on fine/small-leaved morphologies like Ericaceae). **ConvNeXt-L DINOv3** is valuable specifically as (a) a **low-VRAM/edge/fast-triage** backbone (5 GB VRAM, 1.5× faster) and (b) an **orthogonal ensemble partner** (11.5% prediction disagreement vs. 8.0% between two ViTs) whose diversity pays off **3× more out-of-institution** (`+1.41 pts` on Naturalis; significant `+0.39 pt` gain even atop a 2-ViT ensemble).

### On-Device Mobile Deployment (Pixel 8): Weight-Only Quantization vs. Knowledge Distillation
Benchmarked exporting **`MegaFlora_640` ViT-L/16** (`311M` params, `7,086` spp, `831` gen, `72` fam) directly to mobile ONNX ([mobile_export/report.txt](file:///media/ggosline/linuxdata/MegaFlora_3Divisions/mobile_export/report.txt)) vs. distilling our `304M` Ericales `ViT-L` teacher into **`vit_small_plus_patch16_dinov3.lvd1689m`** (`29.1M`, `10.6×` smaller; 15 ep @ `640 px` with `CE + KL(T=2.5) + Feature Cosine + NewsprintAug(0.10)`; [distill_vits_plus/report.txt](file:///media/ggosline/linuxdata/Ericales/distill_vits_plus/report.txt)):
- **4-bit Weight-Only Quantization (`INT4-W4`, block-32 `MatMulNBits`) is lossless on ViT-L:** Shrinks the full `311M`-param, `7,086`-species model **`5.5×` (`1,245 MB → 226.3 MB / 216 MiB`)** with **`+0.00 pts`** accuracy loss (`+1/−1, p=1.00` on 120 stratified sheets; `Top-5 96.7%`, `Gen 95.8%`, `Fam 98.3%`, `3.9 s` on 4 desktop CPU threads). `INT8-W8` (`377.3 MB`) had literally **`+0/−0` zero flips**.
- **Critical DINOv3 FP16 overflow catch:** Naive all-`FP16` (`623 MB`) overflows to **`NaN`** on DINOv3 ViT-L (which was trained in `BF16`, dynamic range `10^38` vs. `FP16` `65,504`). Weight-only `INT4-W4` / `INT8-W8` keep `FP32` activations, avoiding overflow completely while being `2–3×` smaller than `FP16`.
- **Knowledge Distillation (`304M ViT-L → 29.1M ViT-Small+`, `10.6×` smaller):**
  - **Size & speed:** **`35.1 MB`** (`INT8-W8`, `0.70 s` 4T-CPU, `0` flips) / **`21.0 MB`** (`INT4-W4`, **`0.58 s`** — **`6.7×` faster than ViT-L**!).
  - **What we lose:** **`−4.94 pts`** held-out ID (`0.8811 → 0.8316`, `n=8,677`; `t0: −4.74 pts`, Macro `−5.21`, `<20` rare `−4.95`; `Top-5` stays **`0.9605`**, `Gen 0.9744`, `Fam 0.9903`) and **`−9.02 pts`** on true unseen-herbarium **Naturalis OOD** (`0.8047 → 0.7145`, `n=9,226`) — nearly **2× worse OOD** than ID!
  - **Pixel 8 field verdict:** Ship **`ViT-L INT4-W4` (`226 MB`, `0.00 pt` loss)** for final shutter ID (`~4–8 s` on Pixel 8) rather than paying a `−9 pt` OOD distillation penalty; reserve `ViT-Small+` (`35 MB`, `0.7 s`) only for live viewfinder preview or ultra-low-RAM phones.

### BioCLIP 2 vs. Fine-Tuned DINOv3 (Dicots & Unseen Monocots)
Head-to-head against `imageomics/bioclip-2` (ViT-L/14 @ `224 px`, pretrained on TreeOfLife-200M) across three clades ([bioclip2_benchmark/report.txt](file:///media/ggosline/linuxdata/bioclip2_benchmark/report.txt), [Orchidaceae/eval/report.txt](file:///media/ggosline/linuxdata/Orchidaceae/eval/report.txt)):
- **Annonaceae (unseen dicot family, 261 spp, `n=2,177`)**: `miniflora_3orders` frozen linear probe **`0.8264`** (`0.8432` no-coords) vs. BioCLIP 2 linear probe **`0.7249 / 0.7258`** (**`+10.15 pts`**; BioCLIP 2 zero-shot `0.4750`).
- **Rubiaceae (2,008 spp, `n=15,539`)**: `miniflora_3orders` / `rubi_wds` **`0.8954 / 0.9010`** vs. BioCLIP 2 linear probe **`0.8058 / 0.8146`** (**`+8.87 pts, p=4e-188`**; *Rothmannia* `90.7%` vs `79.2%`; zero-shot `0.5005`).
- **Mainland African Orchidaceae (unseen monocots, 1,181 spp, `n=7,170`)**:
  - **Zero orchid training**: `miniflora_3orders` **`0.7601`** (`gen=0.9347`) beats `eric_sapi_joint` (`0.7498, p=0.020`), `all-families` (`0.7487, p=0.012`), and **BioCLIP 2 linear probe** (`0.7360`, **`+2.41 pts, p=6.4e-6`**; zero-shot `0.3755`).
  - **After fine-tuning (`orchid_wds` / `orchid_wds_1024`)**: jumps to **`0.8269 / 0.8328`** (**`+9.09 / +9.68 pts`** over BioCLIP 2, `p=2.8e-73`), and unsupervised 43-genus clustering jumps **18×** (`ARI 0.025 → 0.450`, `NMI 0.164 → 0.580`).
  - BioCLIP 2 narrows the gap on tiny-flowered/specialized monocot genera (*Bulbophyllum*, *Nervilia*, *Microcoelia*) prior to orchid fine-tuning, highlighting both the value of `640 px` resolution and the payoff of including monocots in continental fine-tuning.

---

## 3. Out-of-Institution Generalization (Unseen Herbarium: Naturalis)

Because Naturalis (`WAG/L/U/AMD`) was excluded from initial training via rate-limiting, it provided a **zero-leakage out-of-institution testbed** (`17,981` CLIP-clean sheets across 3 clades; [naturalis_ood_eval/report.txt](file:///media/ggosline/linuxdata/naturalis_ood_eval/report.txt)):
- **Critical preprocessing catch**: Raw Naturalis Sapindales contained **`453 / 2,871` (`15.8%`) wood-anatomy microscope slides**, dragging raw accuracy down to `0.659`; CLIP sheet filtering snapped accuracy **`+14.4 pts`** to `0.8032`. Ericales had `3.2%` slides/non-sheets (`0.785 → 0.8110`); Orchidaceae was `99.7%` pure sheets.
- **True isolated institutional domain shift is only `−3.5` to `−5.3 pts`** (CLIP-clean `τ=-0.50` vs. species-distribution-matched ID baseline):
  - **Ericales (`n=9,219`)**: `miniflora_3orders` **`0.8110`** (`top-5 0.934, fam 0.980, cap150 0.875, MSP_nov_AUC 0.822`) vs. matched ID `0.8615` (`−5.06 pts`), beating `eric_order` (`0.8024`, `+0.87 pts, p=0.0072`).
  - **Sapindales (`n=1,997`)**: `sapi_order` **`0.8032`** (`top-5 0.940, cap150 0.873, MSP_nov_AUC 0.815`) vs. matched ID `0.8382` (**`−3.50 pts`**).
  - **Orchidaceae (`n=6,758`)**: **`orchid_wds_1024` = `0.7896`** (`top-5 0.932, gen 0.960, cap150 0.892, MSP_nov_AUC 0.771`) vs. matched ID `0.8350` (`−4.54 pts`), beating `640 px` by **`+1.04 pts` (`τ=0, p=1.4e-5`)** — an even larger resolution gain OOD than ID.
- **Takeaway**: Well-sampled (`cap150`) species hold **`87.3%–89.2%`** accuracy on a completely unseen herbarium; the institutional shift concentrates in `<20`-sheet rare species where geographic/herbarium diversity is thin.

---

## 4. Weight-Space Model Merging

Can independently trained order/family specialists be merged in weight space — matching 24–45 hours of joint retraining in minutes? ([report.txt](file:///media/ggosline/linuxdata/model_merging/report.txt), [exp3_annon_report.txt](file:///media/ggosline/linuxdata/model_merging/exp3_annon_report.txt))
- **Task-vector geometry (318 shared backbone tensors)**: Cross-order deltas from `all-families` are nearly orthogonal (`cos = 0.049–0.058`), while sequential fine-tunes (`rubi_wds → gent_nonrubi_from_rubi`) are strongly aligned (`cos = 0.797`, `79.0%` sign agreement) — textbook regimes for TIES/Soup and WiSE-FT respectively.
- **Exp 1 — Ericales + Sapindales (`17,591` paired sheets)**: **TIES (`k=40%, λ=0.8`)** reaches **`0.8554`** (`ora 0.8606`, `macro 0.7888`) and **Simple Model Soup (`0.5/0.5`)** reaches **`0.8549`** — within **`−1.04 pts`** of 24-hr joint training (`0.8658`) with zero backbone training.
- **Exp 2 — Full Gentianales WiSE-FT (`rubi_wds + gent_nonrubi_from_rubi`, `3,077` spp, 5 families, `24,783` paired sheets)**: Interpolating at **`α = 0.35`** cures catastrophic forgetting (`α=1.0` forgets Rubiaceae to `0.624` → `α=0.35` recovers `0.876`). Refitting 5-family soft-routed linear heads jumps accuracy from `0.8462` (stale heads) to **`0.8813` (`τ=0`) / `0.8844` (`τ=-0.50`, `−0.59 pts` vs separate specialists `0.8902`, `macro 0.8364`)**.
- **Exp 3 — Unseen-Family Annonaceae Transfer (`2,177` held-out / `1,231` no-coords, ZERO Annonaceae training)**:
  - **`soup3_eric_sapi_rubi` (`(eric + sapi + rubi)/3`)**: **`0.8245` all / `0.8383` no-coords** (`macro 0.8114`) — beats 24-hr `eric_sapi_joint` (`0.8085/0.8237`) by **`+1.61 pts` (`p=0.012`)** and beats the dedicated end-to-end Annonaceae specialist (`0.811/0.819`)!
  - **`gent_wise_0.35`**: **`0.8209 / 0.8335`** — beats *both* of its own parents (`0.8103` and `0.8085`).
- **Exp 4 — Cross-Clade Eudicot + Monocot WiSE-FT (`miniflora_3orders` + `orchid_wds 640 px` → `6,115` spp, 27 families, `49,544` paired held-out sheets; [report_wise_a040.txt](file:///media/ggosline/linuxdata/model_merging/miniflora_orchid/report_wise_a040.txt))**:
  - **Geometry**: Fine-tuning `orchid_wds` from `miniflora_3orders` moved the backbone orthogonally (`||Δ|| = 198.2 = 11.4%`, `cos(MF−allfam, OC−MF) = −0.026`). Pure `orchid_wds` (`α=1.0`) suffers severe forgetting on MiniFlora (`87.4% → 42.5%` stale), which WiSE-FT cures smoothly (peak stale avg at `α=0.45`).
  - **Full `α=0.40` paired evaluation (`τ=-0.50`) — significant interference tax on BOTH clades**:
    - **Monolithic `6,115`-class head**: Combined **`0.8620`** vs separate specialists `0.8763` (**`−1.44 pts, p=1.9e-56`**); **MiniFlora (`42,374`)** **`0.8725`** vs `0.8847` (**`−1.22 pts, p=6.4e-39`**; Ericales `−1.04`, Sapindales `−1.37`, Gentianales `−1.23`); **Orchidaceae (`7,170`)** **`0.7997`** vs `0.8269` (**`−2.72 pts, p=8.0e-20`**; still `+3.96 pts` above zero-shot `0.7601`, recovering ~59% of orchid fine-tuning).
    - **27-Family soft-routed heads (`fam_acc=0.9907`, Orchid recall `99.85%`)**: Orchidaceae improves slightly to **`0.8066`** (**`−2.04 pts`**), MiniFlora `0.8691` (`−1.56 pts`), combined `0.8601` (`−1.62 pts`).
    - **Zero cross-clade confusion**: Only **`0.156%`** (`66/42,374`) of Eudicots leaked into Orchidaceae and **`0.279%`** (`20/7,170`) of Orchids leaked into Eudicots; oracle family routing (`0.8721` MF / `0.8073` OC) still shows the same drop — proving the penalty is **orthogonal backbone dilution under linear weight averaging**, NOT classifier crowding.
    - **Unseen Annonaceae (`2,177`)**: drops **`−2.25 pts`** (`0.8039 / 0.8237` vs `miniflora_3orders` `0.8264 / 0.8432`).
  - **Takeaway**: WiSE-FT excels *within* a morphologically coherent order (Gentianales `−0.59 pts`), but pays a real `−1.2` to `−2.7 pt` interference penalty across the deep **Eudicot ↔ Monocot** divide. For full-flora accuracy without loss, use **joint end-to-end training** (which gained `+0.28 pts` on `miniflora_3orders`) — or, since Orchidaceae routes at **`99.85%`** accuracy, a trivial zero-loss 2-backbone split (Eudicots vs. Monocots/Ferns) if modular updates are needed.

---

## 5. Novel Species Detection, Indet Discovery & AUM Mis-ID Triage (*Diospyros onanae*)

### AUM Mis-ID Curation, Taxonomist Audit & GBIF Label-Noise Floor
- Built interactive ***Diospyros* Mis-ID Review Gallery** ([diospyros_misid_review.html](diospyros_misid_review.html)) flagging high-confidence disagreements (`pred_prob ≥ 0.50`, `82` held-out sheets out of `1,749` total held-out African *Diospyros* in `miniflora_3orders`, raw top-1 `93.65%` = `111` raw errors).
- **Specialist taxonomist audit (`64` sheets reviewed across 6 herbaria: `BR`, `K`, `WAG/L/U`, `MO`, `E`, `US`; [diospyros_misid_verdicts.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/diospyros_misid_verdicts.csv)):**
  - **Detector precision (decided verdicts, `n=54`, excl. `10` unassignable `indet`):** **`48 / 54 = 88.9%`** confirmed label errors (**`47` `misid` (`87.0%`)** + **`1` `synonym`** *D. rubicunda* → *D. barteri*) vs. only **`6` `model_err` (`11.1%`)**.
  - **High-confidence calibration:** At **`pred_prob ≥ 0.90`**, precision reaches **`35 / 37 = 94.6%`** (`17/18 = 94.4%` at `≥0.98`, `13/14 = 92.9%` at `0.95–0.98`, `5/5 = 100%` at `0.90–0.95`); on **`strict_flag`** (`pred_prob ≥ 0.85, label_prob < 0.02`), precision is **`30 / 33 = 90.9%`**.
  - **True audited accuracy vs. GBIF label-noise floor:** At least **`48 / 111 = 43.2%`** of ALL apparent held-out *Diospyros* "errors" are actually **GBIF herbarium misidentifications or outdated synonyms**, lifting true botanical accuracy from **`93.65%` → `96.40%`** (**`96.87%`** excluding `indet`) as a **lower bound** (`18` unreviewed sheets remain in `0.50–0.80` plus `29` below `0.50`). This proves our ~94% well-sampled accuracy is already hitting the ~3–5% real-world herbarium curation noise floor.
  - **Notable catches:** Cross-order misfiling **`BR0000014882432`** (DR Congo, filed under *D. kirkii* → confirmed ***Turraea nilotica***, Meliaceae, `97.2%`); databasing/transcription errors (`WAG.1181035` *D. lycioides* typed as *D. pallens*; `BR0000021242113` *D. mespiliformis* slip for *D. pseudomespilus*; `BR0000016172012` already redetermined to *D. bipindensis*); recurring confusion pairs (`5×` *D. pallens* → *D. lycioides*, `2×` each *D. physocalycina* → *D. canaliculata*, *D. fischeri* → *D. truncatifolia*, *D. iturensis* → *D. zenkeri*, *D. gilletii* → *D. dendo*, *D. mespiliformis* ↔ *D. kirkii*).
  - **Instructive `model_err` cases (6 total):** `K005925890` (TZ *D. loureiroana* → *D. canaliculata* `99.2%`, *"way out of range for D. canaliculata"* — textbook justification for an optional geographic range prior at inference) and `BR0000015608543` (*D. hoyleana* subsp. *angustifolia* → *D. ferrea* `96.4%`, narrow-leaved subspecies).
- **Additional AUM spot-checks verified by botanist:**
  - `GH barcode-02504336` (*Cooper 261*, Liberia): Confirmed ***D. thomasii*** (both ViT models `99.4% / 99.8%`, verified against Kew duplicate `K000625121` det. Hutchinson & Dalziel).
  - `A barcode-02504259` (*Mildbraed 10719*, Cameroon): Confirmed **mis-ID** under *D. thomasii* — AUM ranked it **`#2 / 107`** in both ViT models and **`#3 / 107`** independently in ConvNeXt-L; RMD `93.0th` pct; nearest neighbors overwhelmingly *D. iturensis*.

### *Diospyros onanae* Novelty Detection & Forensic Catch
Tested the recently described rare Cameroonian species ***Diospyros onanae* Gosline** (100% unseen in training; `103` trained *Diospyros* spp at `93.6%` held-out accuracy):
- **All 4 truly unseen mounted sheets** (`K000051679` *Thomas 4889*, `K005925026` *de Wilde 8444*, `K001400574` *Deblauwe 345*, `BR0000020466817` *Sonke 6978*) lit up strongly as novel: **`95.4th–97.5th` percentile** (`MSP + RMD` within *Diospyros*; **`97.7th–99.2nd` percentile** vs. Cameroon *Diospyros*; **`AUROC = 0.965`** on the 4 unseen sheets, `0.951` on all 5; `0.857` across all 50 unseen *Diospyros* sheets / 30 spp).
- **Forensic catch**: A 5th sheet (`BR0000015666109`, *de Wilde 8444*) was hiding inside the training set under its old determination *D. conocarpa*. Softmax memorized it (`99.0%`), yet **RMD still flagged it at `95.4th` percentile** AND **AUM ranked it `#3 / 150` lowest in *D. conocarpa*** in both ViT-L models **and** independently `#3 / 150` in ConvNeXt-L!

### Indet Discovery Across 1,415 African Ebenaceae Sheets & Botanist Adjudication
- Screened **1,415 unique African Ebenaceae indets** (`1,116` CLIP-clean *Diospyros*) plus all named *Diospyros* sheets using a 104-class tied-covariance whitened Mahalanobis LDA (`0 / 1,749 = 0.00%` false-positive rate on known *Diospyros*), producing interactive gallery [diospyros_onanae_indets.html](file:///mnt/e/herbarium-pipeline/docs/diospyros_onanae_indets.html).
- **Botanist adjudication of all 36 shortlist indets** ([diospyros_onanae_indet_verdicts.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/onanae_indet_search/diospyros_onanae_indet_verdicts.csv)):
  - **`4 / 4 = 100%` precision at `maha_margin > 0`** (all 4 top-ranked indets confirmed *D. onanae*!).
  - Total newly discovered sheets of *D. onanae*: **`6` unmounted/indet *WAG* duplicates of *de Wilde 8444*** (`WAG.1180315, 1791221, 1791223, 1180313, 1791222, 1180314` — 4 at `margin > 0`, 2 further down shortlist) **PLUS `1` misidentified *MO* sheet (`100735871`, `margin = +3.976`)** hiding under *D. cinnabarina* (det. Breteler 1993) — bringing known imaged sheets from 5 to **12**!
  - Resolved `A barcode-02504325` (*Zenker 2454*, marked `possible`) via 6 GBIF duplicates (det. F. White / G. Schatz) as *D. piscatoria* (which both models predicted #1).

### Proposed Mefou National Park Kew Cluster
- Four Cameroon indet Kew sheets marked `possible` by the botanist (`K000339049` *Cheek 11765*, `K000339050` *Cheek 11665*, `K000339051` *Onana 2923*, `K000339052` *Gosline 404*) from the **Proposed Mefou National Park** survey near Yaoundé (`3.622°N, 11.583°E`, `693–710 m`):
  - **Geography**: Only **43.7 km SSE** of the Monts Mbam Minkom *D. onanae* locality (`K001400574`, 816 m) and `~80 km` from the Ebolowa and Sanaga localities.
  - **Embedding geometry**: High internal cluster coherence (`0.884` on `miniflora_3orders`, `0.924` on `eric_order`); 4-sheet centroid **`RMD = +3.55`** (far above the max `+2.28` across all 71 known *Diospyros* spp — ruling out 2010 pencil dets *D. kamerunensis* / *D. gracilescens*).
  - **Closest species in embedding space**: **#1 is *D. onanae* (`cos = 0.9146`, and `0.9039` specifically to Monts Mbam Minkom `K001400574`)**. Refitting the LDA with all 11–12 confirmed *D. onanae* sheets found 0 additional `maha_margin > 0` sheets and pushed all 4 Mefou sheets to **`#1, #2, #4, #5`** out of all 1,110 remaining indets under balanced 3-locality prototype scoring.

---

## 6. Taxonomic Clustering & Cryptic-Species Discovery

Interactive 4-tab visual dashboard: [clustering_explorer.html](file:///mnt/e/herbarium-pipeline/docs/clustering_explorer.html).

- **Species within modest-sized genera** (held-out sheets, herbarium-residualized cosine Ward clustering): Strong recovery with **near-zero herbarium confounding** (`ARI_inst ≈ 0.00–0.05`): *Pentanisia* (12 spp, ARI **0.766–0.822**, NMI 0.860), *Rutidea* (14 spp, **0.738–0.775**), *Pauridiantha* (34 spp, **0.764**), *Psydrax* (22 spp, **0.754**), *Oldenlandia* (22 spp, **0.748**), *Rothmannia* (21 spp, **0.651–0.661**), *Vangueriella* (13 spp, **0.568**). Low-ARI contrast (*Craterispermum* ARI **0.350**) flags morphological overlap or heavy GBIF mis-ID.
- **Unseen-family acid test (Annonaceae via frozen `eric_sapi_joint`, ZERO Annonaceae training)**: Species still cluster cleanly with zero institution bias (`ARI_inst ≈ 0.01`): *Isolona* (NMI **0.604–0.676**), *Monanthotaxis* (**0.714**), *Uvaria* (**0.695**), *Xylopia* (**0.662**), *Artabotrys* (**0.653**).
- **Unsupervised higher taxonomy**: Held-out **Rubiaceae genus centroids** (70 genera) recover real tribes without ever seeing tribe labels (**`NMI = 0.668`**, `ARI = 0.374`: *Spermacoceae*, *Coffeeae*, *Vanguerieae*, *Gardenieae*, *Pavetteae*, *Rubieae*, *Mussaendeae*). Family centroids in Ericales+Sapindales recover **Ericales vs. Sapindales at `ARI = 0.778`** (21-family `NMI = 0.602`).
- **Cryptic / split-species screen** (`n ≥ 40`, minor cluster ≥ 14 sheets & ≥ 12%, `sil ≥ 0.16`, `ARI_inst < 0.22`, ≥ 2 herbaria/cluster, cross-checked against held-out model accuracy):

| Species | Family | Split (A/B) | Silhouette | Geographic Separation | Held-out Acc (A / B) |
|---|---|---:|---:|---|---:|
| ***Trichoscypha smythei*** | Anacardiaceae | 92 / 65 | **0.540** | **2,028 km** (`5NN=0.77`) | 93% / **100%** |
| ***Impatiens teitensis*** | Balsaminaceae | 22 / 21 | 0.282 | `ARI_cc=1.00`, `5NN=1.00` | 100% / 100% |
| ***Diospyros polystemon*** | Ebenaceae | 80 / 42 | 0.191 | **2,014 km** (`ARI_cc=0.53`) | 100% / 100% |
| ***Virectaria angustifolia*** | Rubiaceae | 28 / 26 | 0.212 | 514 km (`5NN=1.00`) | 100% / 100% |
| ***Oldenlandia johnstonii*** | Rubiaceae | 38 / 25 | 0.210 | **4,815 km** (`5NN=0.83`) | 100% / 100% |
| ***Vangueriella chlorantha*** | Rubiaceae | 136 / 22 | **0.520** | **1,864 km** (Central vs West) | 94% / 43% *(4 pred V. discolor)* |

### Automated "Taxonomic Revision Priority Atlas" Across All 4,934 Species
Scaled the herbarium-residualized clustering screen across **all `4,934` `MiniFlora_3Orders` species** (`263,235` sheets, `26` families, `3` orders), enriched by streaming authentic **`verbatimScientificName`**, `infraspecificEpithet`, `elevation`, `recordedBy`/`recordNumber`, and coordinates directly from all four raw GBIF DwC-A `occurrence.txt` archives (**`99.98%` matched**, `262,618 / 262,667` `gbifID`s; embedding alignment verified at `1-NN = 85.0%`):
- **Interactive Atlas (86 visual dossiers w/ Africa cluster maps, interactive PCA, and 8 shard thumbnails each):** [taxonomic_revision_atlas.html](file:///mnt/e/herbarium-pipeline/docs/taxonomic_revision_atlas.html)
- **Dedicated Rubiaceae Dual-Model Atlas (`2,008` spp / `1,341` screened $n \ge 20$, `rubi_wds` + `miniflora_3orders` consensus, `114` full visual dossiers = 100% of Cat A/B1/C + triage export):** [rubiaceae_revision_atlas.html](file:///mnt/e/herbarium-pipeline/docs/rubiaceae_revision_atlas.html) · [rubiaceae_revision_shortlist.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/rubiaceae_revision_shortlist.csv)
- **Full tables:** [taxonomic_revision_atlas_all_species.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/taxonomic_revision_atlas_all_species.csv) · [taxonomic_revision_shortlist.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/taxonomic_revision_shortlist.csv)
- **Atlas breakdown (`2,760` screened with $n \ge 25$; `2,174` $< 25$ sheets; `141` herbarium/duplicate-gathering artifacts explicitly filtered):**
  - **Category A — GBIF Over-Lumped Taxa (`54` spp: `29` subsp./var. + `25` synonym lumps):** Uncovers major GBIF Backbone lumping collisions — **#1 *Trichoscypha smythei*** (`sil=0.413`, `2,031 km`, Cluster B is **`97%` *Brucea guineensis***, $p=2.4 \times 10^{-30}$!), **#2 *Vepris grandifolia*** (`sil=0.443`, Cluster B **`94%` *Zanthoxylum welwitschii***, $p=2.4 \times 10^{-32}$!), ***Boswellia neglecta*** (`67%` *B. microphylla*, $p=9.0 \times 10^{-18}$), ***Cardiospermum corindum*** (`83%` Namib endemic *C. pechuelii*, $p=5.7 \times 10^{-21}$), ***Diospyros pseudomespilus*** (*D. undabunda*, $p=1.4 \times 10^{-6}$), ***Sericanthe leonardii*** (`subsp. venosa`, $p=4.6 \times 10^{-16}$), ***Pouchetia africana*** (`var. aequatorialis`, `2,614 km`, $p=1.1 \times 10^{-15}$), ***Hymenocoleus neurodictyon*** (`var. orientalis`, `1,717 km`, `Δel=730 m`, $p=7.7 \times 10^{-13}$), and ***Pachycarpus concolor*** (`subsp. rhinophyllus`, `2,706 km`, $p=3.3 \times 10^{-13}$).
  - **Category B1 — Cryptic Allopatric & Elevational Splits (`85` spp: `79` allopatric + `6` elevational):** Multi-herbarium bimodal splits sharing the same accepted name with high held-out accuracy in Cluster B and strong biogeographic disjunction — e.g., ***Carissa tetramera*** (`TZ/KE` vs `MZ/ZA/ZW`, `1,925 km`, `L1=0.93`), ***Synsepalum passargei*** (Zambezian/East vs Upper Guinea `SL/GN`, **`4,528 km`**, `accB=100% [10/10]`), ***Alafia erythrophthalma*** (DRC vs Gabon, `1,835 km`), ***Landolphia leptantha*** (Lower Guinea vs Côte d'Ivoire, `1,744 km`, `L1=1.00`), ***Gaertnera leucothyrsa*** (`CD` vs `GA`, `1,440 km`, `L1=1.00`), ***Strychnos floribunda*** (West Africa vs Angola, `3,155 km`), ***Rytigynia neglecta*** (Ethiopia/East vs Cameroon/Gabon, `2,925 km`), and 6 altitudinal splits led by ***Swertia macrosepala*** (`3,254 m` vs `3,988 m`, $p=6.1 \times 10^{-5}$), ***Lysimachia ruhmeriana*** (`1,700 m` vs `2,425 m`), and ***Stephanotis rubicunda*** (`1,100 m` vs `20 m` coastal).
  - **Category B2 — Sympatric Bimodal (`204` spp):** High-silhouette sympatric splits (`sil ≥ 0.24`), cleanly separated from B1 because in canopy trees they frequently capture fruiting/carpological vs. foliage sheets or dioecy (e.g., *Omphalocarpum elatum*, *Turraeanthus africanus*, *Trichoscypha oddonii*).
  - **Category C — Mis-ID / Contaminated Sub-Clusters (`57` spp: `21` single-target + `36` mixed):** Systematic herbarium mis-filing clusters where Cluster B held-out accuracy collapses — e.g., ***Spermacoce verticillata*** (`29` sheets, `0/3` → *S. pusilla*), ***Diospyros zenkeri*** (`28` sheets, `0/4` → *D. iturensis*), ***Tabernaemontana brachyantha*** (`14` sheets, `0/3` → *T. ventricosa*), ***Carapa procera*** (`22` sheets, `0/2` → *C. dinklagei*), ***Lysimachia loeflingii*** (`0/3` → *L. arvensis*).
  - **Negative controls:** Post-split *Diospyros gabunensis* (`sil=0.096`), *D. deltoidea* (`sil=0.115`), *Carissa spinarum* (`0.101`), *Landolphia owariensis* (`0.098`), and *Strychnos spinosa* (`0.069`) all cleanly classify as `COHESIVE`.
  - **Top revision-priority families (% screened in A+B1+C):** Burseraceae (`32.1%` total actionable / `27` spp), Anacardiaceae (`27.4%` / `34`), Meliaceae (`25.6%` / `22`), Loganiaceae (`23.0%` / `14`), Sapotaceae (`21.2%` / `18`), Ebenaceae (`18.6%` / `16`), Apocynaceae (`16.1%` / `72`), Rubiaceae (`10.2%` / `124`).

---

## 7. Phylogenetic, Taxonomic & EDGE Distinctiveness Comparison

Compared held-out embedding & hierarchical cluster distances directly against **Linnaean taxonomic step distance**, **dated molecular patristic distance (Ma)** from `GBOTB.extended.WCVP.tre` (`73,013` tips, Smith & Brown 2018 / Jin & Qian 2022), **Kew Tree of Life 4.0** (April 2026, 353 nuclear genes, `12,249` genera), **EDGE Evolutionary Distinctiveness** (Isaac et al. 2007; Forest et al. 2018; Gumbs et al. 2023), and **Little / de Lutio et al. (2022, *Herbarium 2021*) phylogenetic error severity**.
- **4-panel publication figure:** [phylo_taxo_comparison.png](phylo_taxo_comparison.png)
- **Analysis script & CSV tables:** [compare_phylo_taxo_distances.py](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/phylo/compare_phylo_taxo_distances.py) · [miniflora_genera_edge_vs_md.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/phylo/miniflora_genera_edge_vs_md.csv) · [annonaceae_genera_edge_vs_md.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/phylo/annonaceae_genera_edge_vs_md.csv)

### Linnaean Taxonomic Gradient & Little / de Lutio (2022) Error Severity
- **Monotonic Linnaean distance gradient (`18.0M` held-out pairs in `miniflora_3orders`)**: median sheet cosine distance increases cleanly across every taxonomic rank — **Same species `0.249`** → **Same genus `0.423`** → **Same family `0.606`** → **Same order `0.682`** → **Different order `0.701`** (Spearman `ρ = 0.394`).
- **Phylogenetic severity of classification errors (Little / de Lutio et al. 2022 protocol)**:
  - **`miniflora_3orders` (`42,374` held-out sheets, `4,934` spp, `88.47%` acc at `τ=-0.50`)**: **`79.8%`** of mistakes stay in the **same genus** and **`94.2%`** stay in the **same family** (only `3.0%` cross-family within order, `2.8%` cross-order). Mean patristic error on mistakes is **`13.6 Ma`** (Little genus-level; median `0.0 Ma`) vs. **`183.7 Ma`** random null (**`13.5×` reduction**; hybrid sp+gen median **`7.9 Ma`**, exact GBOTB spp median **`7.4 Ma`**). Across **all 42,374 sheets** (0 Ma for correct), mean phylogenetic error is just **`1.57 Ma`** (Little) / **`2.37 Ma`** (hybrid).
  - **Orchidaceae (`7,170` held-out sheets, `1,181` spp)**: Fine-tuning (`orchid_wds` `82.7%` vs. zero-shot `miniflora` `76.0%`) lifts same-genus error share from `72.8%` → **`80.7%`**, cutting mean Little error distance from `14.7 Ma` → **`10.2 Ma`** (**`7.7×` below** `78.5 Ma` random null; **`1.77 Ma`** across all sheets; exact GBOTB spp median **`7.7 Ma`**).

### Phylogenetic Fidelity of Embedding & Cluster Distances (GBOTB & Kew ToL 4.0)
| Clade / Model | Scope | GBOTB Mantel $r$ ($\rho$) | UPGMA / Ward Coph. $r$ | Kew ToL 4.0 Mantel $r$ | Visual 1NN Phylo Dist (vs. Rand) |
|---|---|---:|---:|---:|---:|
| **MiniFlora 3-Orders** | `376` GBOTB / `464` Kew genera | **0.575** (0.520) | **0.786** / 0.662 | **0.387** | **32.0 Ma** vs 224.7 Ma (`80.6%` top-10%) |
| **Within-Family (0 tribe labels)** | Rubiaceae (`149` gen) / Apocynaceae (`77`) | **0.264 / 0.317** | **0.575** / 0.341 | — | **16.4 / 21.6 Ma** vs 70.4 / 43.8 Ma |
| **Within-Family Sapindales** | Rutaceae / Anacardiaceae / Sapindaceae | 0.20–0.27 | 0.18–0.25 | **0.386 / 0.342 / 0.305** | *(353-gene Kew ToL beats GBOTB!)* |
| **Within-Genus Species** | *Pentanisia* `0.53`, *Manilkara* `0.45`, *Tabernaem.* `0.38`, *Diospyros* `0.29`, *Erica* `0.01` | up to **+0.534** | — | — | *Erica* (`193` spp, `r=0.01`) = convergent Cape radiation |
| **UNSEEN Annonaceae (0-shot)** | `35` genera · `miniflora` vs **BioCLIP 2** | **0.385 (0.442)** vs 0.360 (0.374) | **0.370** vs 0.313 | 0.196 vs 0.222 | Spp within-gen `ρ`: **0.438** vs 0.362 |
| **Orchidaceae (0-shot → FT)** | `294` spp · `miniflora` → `orchid_ft640` → **BioCLIP 2** | 0.310 → **0.447** vs **0.567** | 0.584 → **0.656** vs **0.835** | 0.216 → 0.264 vs **0.450** | FT 1NN **`9.9 Ma`** (`77.6%` top-10%) > BioCLIP 2 (`68.7%`) |

- **Key anti-circularity takeaway**: Phylogenetic correlation is **not** an artifact of supervised genus/family heads — it holds strongly **within single families** (where tribe/subfamily labels were never trained), **within single genera** (*Diospyros* `r=+0.291, p=0.004`; *Pentanisia* `r=+0.534, p=0.004`), and **zero-shot on completely unseen Annonaceae** where image-only `miniflora_3orders` actually **beats text-supervised BioCLIP 2** (`ρ = 0.442` vs `0.374`). On monocot **Orchidaceae**, BioCLIP 2's taxonomic text supervision yields stronger deep-clade correlation (`r=0.567`), while fine-tuned `orchid_ft640` achieves tighter nearest-neighbor phylogenetic precision (`9.9 Ma`, `77.6%` in top 10% vs BioCLIP 2's `68.7%`).

### EDGE Evolutionary Distinctiveness (ED) vs. Visual Distinctiveness (MD)
Computed global (`73k`-tip) and clade-local **Fair-Proportion ED** & **Equal-Splits ED** (Ma) and compared against **Visual Fair-Proportion Distinctiveness ($\text{MD}_{\text{FP}}$, exact EDGE formula on the UPGMA embedding dendrogram)**, **1NN/5NN isolation**, and **mean visual isolation**, explicitly controlling for sample size (`n_sheets`) and family:
- **MiniFlora 3-Orders (`376` genera)**: Global EDGE ED correlates strongly with Visual Mean Isolation (**`raw ρ = +0.513, p = 1.2e-26`**; **partial controlling for `n_sheets` `ρ = +0.490, p = 4.8e-24`**; well-sampled `n ≥ 15` genera **`ρ = +0.586, p = 3.9e-26`**), and Local ED correlates with Visual Tree `MD_FP` at **`partial ρ = +0.317 (p = 3.2e-10)`**. Even after removing **both family means and `n_sheets`**, within-family correlation remains significant (**`r = +0.200, p = 9.4e-5`** for 1NN; **`r = +0.146, p = 0.0045`** for `MD_FP`; Rubiaceae alone `ρ = +0.286, p = 4.2e-4`).
- **ZERO-SHOT Unseen Annonaceae (`35` genera, ZERO training)**: Global EDGE ED correlates with Visual `MD_FP` at **`raw ρ = +0.631 (p = 4.8e-5)`**, holding at **`partial(-n) ρ = +0.389 (p = 0.021)`** (`1NN: +0.410, p = 0.015`). Without ever seeing Annonaceae, the model independently ranks monotypic basal relict ***Meiocarpidium*** (Global ED `52.5 Ma`) **#1 most visually isolated** (`MD_FP=0.158, 1NN=0.228`), followed by relicts ***Mwasumbia*** (`28.8 Ma`) and ***Pseudartabotrys*** (`22.7 Ma`), while pairing recently split *Polyalthia* & *Greenwayodendron* as closest visual neighbors (`1NN=0.047`) and clustering speciose low-ED crown genera (*Uvaria*, *Friesodielsia*, *Isolona*, *Monodora*) tightly together.
- **Three diagnostic ED vs. MD botanical quadrants**:
  - **High ED + High MD (Ancient & Visually Unique Relicts)**: *Roridula* (`84.9 Ma` global ED, Cape flypaper relict), *Styrax*, *Impatiens*, *Cobaea*, *Ternstroemia*, *Diospyros*, *Euclea*, *Meiocarpidium*.
  - **High ED + Low MD (Ancient Convergent Lineages)**: Pinnate-leaved rainforest timber trees in Meliaceae & Sapindaceae (*Trichilia*, *Lovoa*, *Leplaea*, *Entandrophragma*, *Khaya*, *Zanha*) — deep Paleogene/Cretaceous branches (`20–40 Ma` ED) that converge visually (`1NN = 0.08–0.13`).
  - **Low ED + High MD (Young Lineages with Radical Morphology)**: Rapidly diverging Rubiaceae genera (*Cladoceras*, *Lamprothamnus*, *Massularia*, *Plectroniella*, *Paragenipa*, *Hyperacanthus* — young `1–4.5 Ma` ED, high `1NN = 0.21–0.30`).

---

## 8. Interpretability, Botanical Traits & Environmental Signal

### Causal Feature Ablations (What Characters Does the Model Use?)
Zero-retraining causal perturbations on `rubi_wds` ([rothmannia_interpretability.html](file:///mnt/e/herbarium-pipeline/docs/rothmannia_interpretability.html), `322` held-out *Rothmannia* + `2,000` held-out Rubiaceae sheets):

| Perturbation (zero retraining) | *Rothmannia* (`n=322`) | All Rubiaceae (`n=2,000`) | Takeaway |
|---|---:|---:|---|
| **Original (`640 px`)** | **90.7%** (t5 96.6%) | **90.4%** (t5 97.0%) | Baseline |
| **Labels & Borders Masked** | **91.6%** *(+0.9)* | **89.8%** *(−0.6)* | **Zero label/barcode shortcut** |
| **Grayscale (no color)** | **89.4%** *(−1.3)* | **87.5%** *(−2.9)* | Minor color/drying-stain reliance |
| **Patch-Scramble `128 px` (5×5)** | **88.5%** *(−2.2)* | **88.6%** *(−1.8)* | Whole-leaf outline broken; local venation/texture intact |
| **Patch-Scramble `64 px` (10×10)** | **84.2%** *(−6.5)* | **83.7%** *(−6.7)* | **Even 64×64 px (~3–4 cm) confetti tiles hit 84% / t5 94.8%!** |
| **Low-Pass `160 px` (coarse shape)** | **79.5%** *(−11.2)* | **75.5%** *(−14.9)* | Fine venation/hairs blurred; drops 5–8× more than `128 px` scramble |
| **Pure Silhouette (outline only)** | 29.2% (t5 54.7%) | 30.4% (t5 51.4%) | Real shape signal (~600× chance), not the primary driver |

- **Headline discovery**: **High-frequency local morphology** (secondary/tertiary venation, indumentum, margin/apex fragments, stipule/calyx micro-features inside `64–128 px` tiles) drives the vast majority of accuracy, far outweighing coarse global leaf silhouette — directly explaining why `640 px` DINOv3 beats `224 px` foundation models.

### Domain-Shift Stress Tests: Newsprint Backgrounds & Zero-Shot Botanical Line Drawings
Tested real-world field & archival domain shifts on **`MegaFlora_3Divisions`** (`72` fam, `831` gen, `7,086` spp — ZERO newsprint or botanical-drawing training):
- **Newsprint Background Stress Test (`n = 2,000` stratified held-out sheets: 1,000 Eudicots, 500 Orchidaceae, 500 Ferns/Gymnosperms; [newsprint_examples.png](newsprint_examples.png), [newsprint_report.txt](file:///media/ggosline/linuxdata/MegaFlora_3Divisions/eval/newsprint_report.txt)):**
  - Cleanly segmented cream herbarium paper in Lab space and composited onto blank newsprint-tone paper (control), realistic multi-column newspaper, heavy high-contrast tabloid newsprint, and unmounted newsprint (museum labels/color bars also masked).
  - **Overall (`megaflora_640`, `τ=-0.50`):** Orig **`0.8535`** (`t5 0.9570`, `gen 0.9700`, `fam 0.9885`) → Blank paper tone **`0.8255`** (`−2.80 pts`) → Realistic newsprint **`0.7730`** (`−8.05 pts` total / `−5.25 pts` pure print clutter; `t5 0.9165`, `gen 0.9240`, **`fam 0.9685`**) → Heavy tabloid **`0.7565`** (`−9.70 pts`) → Unmounted (labels masked) **`0.7615`** (`−9.20 pts`). `megaflora_896` is more resilient on newsprint (**`0.7825`**, `−7.20 pts`, `+0.95 pts` over `640 px`).
  - **Strong morphological split:** Broad-leaved woody Eudicots & Ferns barely flinch (**Ebenaceae `−1.67 pts`**, **Sapindaceae `0.00 pts`**, **Aspleniaceae `+1.35 pts`**, **Dryopteridaceae `−2.33 pts`**; all Eudicots `−3.60 pts` pure print clutter above blank-paper control, `gen 94.7%`, `fam 97.0%`; all Ferns `−3.80 pts` pure clutter, `fam 95.2%`), whereas sparse delicate **Orchidaceae** take a `2.3×` larger hit (`82.8% → 69.2%`, `−13.6 pts` total / `−10.0 pts` pure print clutter, though `fam 98.2%`, `gen 87.8%`). Adding 5–10% synthetic newsprint augmentation during full-flora training will easily close this gap.
- **Zero-Shot Botanical Line Drawings (`482` pure B&W *Flore du Gabon* plates across `24` families from `/mnt/e/flora-ocr/ocr_output`; [botanical_drawings_examples.png](botanical_drawings_examples.png), [botanical_drawings_eval.html](botanical_drawings_eval.html), [botanical_drawings_report.txt](file:///media/ggosline/linuxdata/MegaFlora_3Divisions/eval/botanical_drawings_report.txt)):**
  - **Overall (`megaflora_640`, direct heads, random = `1.4%` fam / `0.12%` gen / `0.014%` sp):** **Division `90.3%`** (`91.1%` at `896 px`), **Family Top-1 `60.8%`** (**Top-3 `77.0%`, Top-5 `82.8%`**), **Genus Top-1 `37.4%`** (`Top-5 53.6%`, `n=302`), **Species Top-1 `8.0%`** (`18 / 224` exact hits — `575×` chance! Top-5 `19.6%`).
  - **Simple sepia-on-cream herbarium tinting helps across all ranks:** Family Top-1 **`62.7%`** (`63.7%` at `τ=-0.25`, Macro `46.4% → 50.2%`), Genus **`39.4%`** (`Top-5 55.3%`), Species **`8.5%`** (`Top-5 20.1%`).
  - **Best families (raw B&W `head_family`):** Orchidaceae **`96.7%` (`100%` Top-5, `40.2%` gen)**, Rubiaceae **`83.0%` (`100%` Top-5)**, Pteridaceae **`80.0%`**, Sapindaceae **`70.4%` (`92.6%` Top-5)**, Loganiaceae **`57.7%` (`79.2%` gen)**, Rutaceae **`52.4%` (`75.0%` gen)**.
  - **Prior-sink insight (`head_genus` beats `head_family` on small Eudicot families):** Under B&W domain shift, `head_family` pulls simple-leaved dicots toward the largest training prior (`Rubiaceae`, 27% of MegaFlora), dropping Ebenaceae to `2.8%` even though `head_genus` simultaneously gets **`65.4%` (*Diospyros*)** (`+44.4 pts` family accuracy when derived from `head_genus`: Ebenaceae `2.8% → 47.2%`, Balsaminaceae `37.5% → 75.0%`, Loganiaceae `57.7% → 69.2%`, Apocynaceae `12.7% → 23.8%`).

### Botanical Trait Linear Probes (Flore du Gabon)
Extracted 17 standardized vegetative characters across `548` matched species (`185` Sapindales, `181` Rubiaceae, `110` Ericales, `72` unseen Annonaceae; [botanical_traits_probe.html](file:///mnt/e/herbarium-pipeline/docs/botanical_traits_probe.html), [species_traits_clean.csv](file:///media/ggosline/linuxdata/flora_traits/species_traits_clean.csv)):

| Botanical Character | Zero-Shot on **Unseen Annonaceae** (`72 spp`) | Unseen-Family (`Eric+Sapi`) | Unseen-Genus (`Rubiaceae`) |
|---|---:|---:|---:|
| **Leaf Length (`log₁₀ cm`)** | **`r = +0.922`** (`p = 1e-29`) | `r = +0.619` | **`r = +0.789`** (`sp +0.833`) |
| **Leaf Area (`log₁₀ L×W`)** | **`r = +0.910`** (`p = 1e-27`) | `r = +0.579` | **`r = +0.758`** (`sp +0.820`) |
| **Secondary Vein Pairs (`log₁₀`)** | **`r = +0.828`** (`p = 2e-17`) | **`r = +0.737`** | `r = +0.666` (`sp +0.705`) |
| **Apex (Acuminate vs. Acute/Obtuse)** | **`AUC = 0.968`** | `AUC = 0.658` | **`AUC = 0.807`** |
| **Indumentum (Pubescent vs. Glabrous)** | **`AUC = 0.852`** | `AUC = 0.687` | **`AUC = 0.859`** |
| **Base (Cordate/Rounded vs. Cuneate)** | **`AUC = 0.821`** | `AUC = 0.671` | **`AUC = 0.782`** |
| **Leaf Aspect Ratio (`L/W`, pure shape)** | *`r = +0.339`* | *`r = +0.460`* | *`r = +0.374`* |

- Additional linearly encoded characters: **Compound vs. Simple** (unseen-family **`AUC = 0.959`**, unseen-genus **`0.998`**, unseen-species **`1.000`**), **Liana vs. Tree/Shrub** (`AUC = 0.929`), **Coriaceous vs. Membranous** (`AUC = 0.902`), **Toothed vs. Entire** (`AUC = 0.936 / 0.856`), and **Domatia** (`AUC = 0.728`).

### Environmental Signal (Wet vs. Dry Climate)
Matching `94,422` georeferenced sheets (`36,081` Ericales+Sapindales, `53,443` Rubiaceae, `4,898` unseen Annonaceae) to WorldClim v2.1 precipitation (`BIO12`, `BIO17`, `BIO14`, `BIO15`) and temperature (`BIO1`) ([environmental_signal.html](file:///mnt/e/herbarium-pipeline/docs/environmental_signal.html)):
- **Confounder-control ladder** (Wet Forest `≥1,600 mm` vs. Dry `≤750 mm` ROC-AUC / continuous `log₁₀(BIO12)` `r`):
  - Cross-Herbarium (`EU → K/MO/SA`, disjoint institutions): **`AUC = 0.954`**, `r = +0.688` · Single Herbarium (`MO` only, unseen spp): **`AUC = 0.981`**, `r = +0.759`.
  - Unseen Species (`Eric+Sapi`): **`AUC = 0.960`**, `r = +0.727` (`R² = 0.527`).
  - Unseen Genera (`194` Rubiaceae genera): **`AUC = 0.941`**, `r = +0.620` (`R² = 0.384`).
  - Unseen Families (`21` families): **`AUC = 0.831`**, `r = +0.536` (`R² = 0.262`; family-mean `r = +0.709`).
  - **Zero-Shot Unseen Order (`Eric+Sapi → ANNONACEAE`)**: **`AUC = 0.944`**, `r = +0.486` (`R² = 0.172`).
  - **Zero-Shot Unseen Monocots (Orchidaceae)**: **`AUC = 0.674`** (`p=9.9e-49`), realistically reading xeromorphic canopy epiphytes as drier (`z = −0.13`, median `1,594 mm`) than broadleaf terrestrials (`z = +0.10`, `1,210 mm`).
- **Within-species clinal / plasticity signal**: Widespread species (`n ≥ 35, IQR ≥ 400 mm, ≥ 2` herbaria) projected onto the out-of-family / out-of-genus rainfall axis are **72.2% positive** in Ericales+Sapindales (`180` spp, `mean r = +0.134, p = 1.2e-13`) and **79.2% positive** in Rubiaceae (`264` spp, `mean r = +0.184, p = 6.8e-32`).
- **Trait link**: Annual rainfall correlates directly with **Leaf Length/Area (`r = +0.251, p = 1e-7`)**, **Acuminate drip-tips (`r = +0.204, p = 2e-5`)**, and **Coriaceous texture (`r = +0.145, p = 0.04`)**.

---

## 9. Geographic Coverage & Institutional Digitization of African Herbaria

Combined all **4,815,436** live GBIF imaged African vascular plant sheets (**4,156,201** mainland) with our **1,087,381** locally pooled unique sheets (`354,747` clean on-Africa georeferenced points across 15 datasets; `4,003` ocean/Null-Island/swapped points filtered via Natural Earth 50m).
- **4-panel publication figure (220 DPI):** [africa_coverage_map.png](africa_coverage_map.png)
- **Interactive dashboard (zoomable map + sortable 57-country table + CSV export):** [africa_coverage_map.html](africa_coverage_map.html)
- **Raw country CSV:** [africa_country_stats.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/africa_country_stats.csv)

### Best-Covered Regions & Fine-Scale Hotspots
| Region | Imaged sheets (GBIF) | Density (/ 1,000 km²) | Georeferenced |
|---|---:|---:|---:|
| **Albertine Rift & East Africa** | 807k | **443** | 32.6% |
| **Central Africa / Lower Guinea** | 1,250k | **306** | 50.0% |
| **Southern & Zambezian Africa** | 897k | 150 | 20.5% |
| **Sahel & West Africa** *(dense rainforest vs. sparse Sahel)* | 618k | 97 | 41.4% |
| **Horn & NE Africa** | 266k | 61 | 41.8% |
| **North Africa & Sahara** | 293k | 42 | 27.2% |

- **Top mainland countries (imaged sheets / 1,000 km²)**: Burundi (**2,594**, 72k), Rwanda (**1,775**, 47k), Equatorial Guinea (**1,540**, 43k), Malawi (**962**, 114k), Gabon (**941**, 252k), Cameroon (**603**, 287k), Liberia (**580**, 65k), Sierra Leone (**554**, 40k), Tanzania (**434**, 410k), Eswatini (**419**, 7k), Togo (**382**, 22k), Benin (**378**, 43k), Côte d'Ivoire (**371**, 120k), Uganda (**360**, 87k), Kenya (**330**, 192k), and DR Congo (**260**, **609k** total — #1 in Africa by volume, concentrated in Kivu/Albertine Rift, Katanga, Bas-Congo, and Yangambi). *(Offshore: São Tomé `14,153`, Cabo Verde `2,800`, Madagascar `809` / `475k`.)*
- **Fine-scale (~28 km) hotspots**: Mt Cameroon / SW Cameroon / Yaoundé, Gabon, Nimba–Côte d'Ivoire–Liberia–SW Ghana, Albertine Rift (RW/BI/Kivu), Katanga (SE DRC), Eastern Arc & coastal TZ/KE, Ethiopian Highlands, Cape Floristic Region, and KwaZulu-Natal.

### Digitization & Sampling Deserts
- **Biodiversity / tropical gaps (sheets / 1,000 km²)**: **South Sudan (`5.2`, only `3,217` imaged sheets total)**, Botswana (`38.2`), Somalia (`50.2`), Burkina Faso (`51.3`), Central African Republic (`51.4`), **Angola (`87.5`, heavily coastal/historic `LISC`, interior very sparse)**, the **central Congo Basin** (Tshuapa/Sankuru), and **northern Mozambique (`110`)**.
- **Sahara & arid Sahel**: Western Sahara (`0.5`), Mauritania (`3.7`), Niger (`5.9`), Chad (`7.1`), Mali (`15.1`), Libya (`16.9`), Sudan (`18.9`), Egypt (`24.2`), Algeria (`44.2`).
- **South Africa quirk (`ZA`, `203 / 1,000 km²`, `247k` imaged)**: SANBI/PRE publishes >1M *text* GBIF records without `StillImage`, so among *imaged* GBIF sheets **Naturalis (`WAG/L`, `27.9%`)** is actually #1 for South Africa (heavily Cape Floristic Region & KwaZulu-Natal), leaving the arid interior thinly imaged.
- **Coordinate gap**: Only **`36.8%`** of mainland African imaged GBIF sheets carry coordinates (lowest in Southern Africa at **`20.5%`**), so point-density maps systematically under-represent un-georeferenced legacy sheets relative to country totals.

### Institutional Dominance, Paris `P` Cloudflare Impact & Naturalis `WAG/L`
- **Big-4 accessible herbaria supply `75.6%` of all imaged African sheets**: Kew `K` (**1.31M**, 27.2% — dominates East, Horn, Zambezian, Anglophone West), MeiseBG `BR` (**947k**, 19.7% — dominates DRC 75%, RW 61%, BI 47%, GQ 34%), Missouri `MO` (**716k**, 14.9% — Gabon 44%, Guinea 34%, Madagascar 27%, Malawi 24%), and Naturalis `WAG/L` (**667k**, 13.9%). Secondary hubs: Paris `P` (`318k`, 6.6%), Smithsonian `US` (`137k`), NYBG `NY` (`89k`), Florence `FT` (`73k` — Libya 67%, Egypt 21%, Algeria 17%), Lisbon `LISC` (`38k` — Angola 31%), Madrid `MA` (`32k`).
- **Why the adaptive Naturalis queue is high-leverage**: `WAG/L` supplies **48.0%** of Benin, **40.2%** of Côte d'Ivoire, **31.9%** of Liberia, **28.9%** of Cameroon, **28.1%** of Gabon, **27.9%** of South Africa, **25.1%** of Ethiopia, and **23.6%** of Mozambique.
- **How small the Paris MNHN (`P`) Cloudflare gap is in core tropical Africa**: Across almost all of tropical, eastern, and southern Africa (`TZ, KE, UG, RW, BI, CD, ZA, MW, ZM, ZW, NG, GH, SL, LR, ET, AO, MZ, NA, BW, CM, GA`), Paris `P` is only **`0.2%–6.3%`** of GBIF imaged sheets — meaning our pipeline already accesses **`93–99%`** of digitized sheets there. Paris `P` matters heavily only in the **Francophone Sahel/Sahara & Madagascar** (Mali `46.0%`, Western Sahara `44.4%`, Djibouti `43.0%`, Chad `41.6%`, Mauritania `39.1%`, Madagascar `29.0%`, Burkina Faso `24.0%`, Niger `22.7%`, CAR `19.8%`, Guinea `18.9%`, Algeria `14.2%`).

---

## 10. Related Literature, Novelty Positioning & Key Citations

### Closely Related Work (2020–2026)
- **Large-scale herbarium benchmarks**: Little et al. (*APPS* 2020) and de Lutio et al. (*Frontiers in Plant Science* 2022, *Herbarium 2021/2022 Half-Earth Challenges*, 15k–64k spp, long-tailed) plus follow-up IJCNN long-tail logit-adjustment studies. *Contrast*: static Americas/Oceania-dominated competition snapshots vs. our herbarium-balanced **mainland African flora** with paired scaling ablations and true unseen-herbarium (Naturalis) testing.
- **Biology vision foundation models & PlantCLEF**: **BioCLIP** (Stevens et al., CVPR 2024) and **BioCLIP 2** (2025, TreeOfLife-200M, 952k taxa, `224–336 px`); **PlantCLEF 2024–2025** (Goëau et al., DINOv2 fine-tuning + patch tiling).
- **Herbarium preprocessing, label-bias warnings & Grad-CAM**: *New Phytologist* (2025) AI-in-herbaria review & *Herbariograph*; *HESPI*, *PlantSAM* (2025), *FocusDeiT* (2025), ReColNat *e-Col+*, and genus case studies (*Kirganelia*, *Ecological Informatics* 2026).
- **Post-hoc logit adjustment**: Menon et al. (2021), *Long-Tail Learning via Logit Adjustment*, ICLR 2021 (`arXiv:2007.07314`).

### Core Novel Contributions
1. **Quantitative Causal Feature Ablations (beyond Grad-CAM)**: Disproves label shortcuts on unsegmented sheets (*Labels Masked* 91.6% vs 90.7% on *Rothmannia*) and proves **local high-frequency morphology inside 64×64 px scrambled tiles (84.2% / 83.7%) overwhelmingly outweighs coarse global leaf silhouette (29.2% / 30.4%)**, directly explaining why `640 px` DINOv3 beats `224 px` BioCLIP 2 by `+8.9` to `+10.2 pts`.
2. **Weight-Space Model Merging (WiSE-FT, TIES, Model Soups) for Modular Flora Scaling**: Unites 5 Gentianales families (3,077 spp) within `−0.59 pts` of separate specialists in zero backbone training hours, while 3-Order Model Soup beats 24-hr joint training (`+1.61 pts, p=0.012`) and even the dedicated Annonaceae model on unseen Annonaceae.
3. **Controlled Multi-Scale Paired Progression, Architecture & OOD Generalization**: Exact paired McNemar progression (family → 1 order → 2 orders → 3 orders / 4,934 spp), root-cause fix of `timm` Muon bias collapse, ViT-L vs. ConvNeXt-L cross-architecture ensembling (3× larger gain OOD), and true out-of-institution Naturalis benchmarking (`−3.5` to `−5.3 pts` shift).
4. **End-to-End Novel-Species & Indet Discovery Workflow Validated by a Taxonomist**: Demonstrated on *Diospyros onanae* (`AUROC = 0.965` unseen novelty, `4/4 = 100%` precision on indets at `maha_margin > 0`, 7 newly recovered sheets + Mefou NP candidate cluster + cross-architecture AUM mis-ID consensus).
5. **Multi-Rank Unsupervised Taxonomic Structure, Trait Encoding & Convergent Rainfall Signal**: Unsupervised Rubiaceae tribes (`NMI=0.668`), unseen-order Annonaceae trait (`r=0.92` leaf length, `AUC=0.97` acuminate apex) and rainfall (`AUC=0.944`) transfer, plus within-species clines across 444 widespread species (`p=6.8e-32`).

---

## 11. Index of Interactive Dashboards, Figures & Raw Reports

| Topic | File / Interactive Viewer |
|---|---|
| **Chronological Lab Log (Nov 16–30)** | [FINDINGS_2026-11.md](../FINDINGS_2026-11.md) · [training_findings_2026-11.html](training_findings_2026-11.html) |
| **Phylogenetic, Taxonomic & EDGE Distinctiveness** | [phylogenetic_analysis_guide.md](phylogenetic_analysis_guide.md) (grad-level guide) · [phylo_taxo_comparison.png](phylo_taxo_comparison.png) · [miniflora_genera_edge_vs_md.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/phylo/miniflora_genera_edge_vs_md.csv) · [annonaceae_genera_edge_vs_md.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/phylo/annonaceae_genera_edge_vs_md.csv) |
| **Africa Herbarium Geographic Coverage** | [africa_coverage_map.html](africa_coverage_map.html) · [africa_coverage_map.png](africa_coverage_map.png) · [africa_country_stats.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/africa_country_stats.csv) |
| **ConvNeXt-L vs. ViT-L DINOv3 Benchmark** | [eval/report.txt](file:///media/ggosline/linuxdata/Ericales/runs_convnext_dinov3/eval/report.txt) |
| ***Diospyros* Mis-ID Review & *D. onanae* Indets** | [diospyros_misid_review.html](diospyros_misid_review.html) · [diospyros_onanae_indets.html](diospyros_onanae_indets.html) · [diospyros_onanae_indet_verdicts.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/onanae_indet_search/diospyros_onanae_indet_verdicts.csv) |
| **Taxonomic Revision Priority Atlas (4,934 spp)** | [taxonomic_revision_atlas.html](taxonomic_revision_atlas.html) · [rubiaceae_revision_atlas.html](rubiaceae_revision_atlas.html) (Rubiaceae dual-model, 114 dossiers) · [taxonomic_revision_shortlist.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/taxonomic_revision_shortlist.csv) · [rubiaceae_revision_shortlist.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/rubiaceae_revision_shortlist.csv) |
| **Taxonomic Clustering & Cryptic Splits** | [clustering_explorer.html](clustering_explorer.html) |
| **Interpretability (*Rothmannia* & Rubiaceae)** | [rothmannia_interpretability.html](rothmannia_interpretability.html) |
| **Newsprint & Botanical Line Drawings Stress Tests** | [newsprint_examples.png](newsprint_examples.png) · [newsprint_report.txt](file:///media/ggosline/linuxdata/MegaFlora_3Divisions/eval/newsprint_report.txt) · [botanical_drawings_examples.png](botanical_drawings_examples.png) · [botanical_drawings_eval.html](botanical_drawings_eval.html) · [botanical_drawings_report.txt](file:///media/ggosline/linuxdata/MegaFlora_3Divisions/eval/botanical_drawings_report.txt) |
| **Pixel 8 Offline Field App Design, Prototype & Live Releases** | [pixel8_field_app_design.md](pixel8_field_app_design.md) · [pixel8_app_prototype.html](pixel8_app_prototype.html) · [herbarium_field_id_qr.png](herbarium_field_id_qr.png) · [GitHub App Repo & Releases (`ggosline/herbarium-field-id`)](https://github.com/ggosline/herbarium-field-id/releases/latest) · [Hugging Face Model Packs (`ggosline/herbarium-field-id-packs`)](https://huggingface.co/ggosline/herbarium-field-id-packs) · [HerbariumFieldID-v1.0.10-arm64-release.apk](../android-app/releases/HerbariumFieldID-v1.0.10-arm64-release.apk) (`30 MB`) · [HerbariumFieldID-v1.0.10-release.aab](../android-app/releases/HerbariumFieldID-v1.0.10-release.aab) (`18 MB`) |
| **Botanical Trait Probes (Flore du Gabon)** | [botanical_traits_probe.html](botanical_traits_probe.html) · [species_traits_clean.csv](file:///media/ggosline/linuxdata/flora_traits/species_traits_clean.csv) |
| **Environmental Signal (Wet vs. Dry)** | [environmental_signal.html](environmental_signal.html) |
| **Naturalis OOD, BioCLIP 2 & Orchidaceae Reports** | [naturalis_ood_eval/report.txt](file:///media/ggosline/linuxdata/naturalis_ood_eval/report.txt) · [bioclip2_benchmark/report.txt](file:///media/ggosline/linuxdata/bioclip2_benchmark/report.txt) · [Orchidaceae/eval/report.txt](file:///media/ggosline/linuxdata/Orchidaceae/eval/report.txt) |
| **Model Merging Raw Reports** | [model_merging/report.txt](file:///media/ggosline/linuxdata/model_merging/report.txt) · [exp3_annon_report.txt](file:///media/ggosline/linuxdata/model_merging/exp3_annon_report.txt) |
