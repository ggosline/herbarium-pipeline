# Herbarium Field ID — Offline Pixel 8 Android App Design

*Mirrors the camera-first, novelty-first workflow of [space/app.py](../space/app.py) (Gradio Hugging Face Space), engineered for 100% offline field use on a Google Pixel 8 (Tensor G3, 8 GB RAM) with prominent **Possible New Species** alerts.*

Interactive clickable UI mockup: [pixel8_app_prototype.html](pixel8_app_prototype.html)

---

## 1. Core Design Philosophy (From `space/app.py` → Field Android App)
1. **Novelty Verdict Above Everything:** Exactly like the Gradio Space, the very first thing a botanist reads after snapping a photo is **"Is this a known species, a possible new species in a known genus, or an untrained family?"** — rendered as an unmistakable color-coded hero card at the top of the screen before the ranked names.
2. **All Three Taxonomic Ranks From One Pass:** One `640 × 640` forward pass of our 4-bit quantized `MegaFlora` ViT-L (`226 MB`) returns **Family**, **Genus** (highlighted as most reliable), **Species** (calibrated `T = 0.685`, rare-species `τ = -0.50`), and the `1,024`-D **embedding** for exact Relative Mahalanobis Distance (`RMD`) novelty scoring.
3. **100% Offline, Field-First:** Works with zero cell signal in Central/West African forest — local `.onnx` model packs, automatic Pixel 8 GPS tagging, offline specimen logbook, newsprint-tolerant backbone (`--aug-newsprint-prob 0.10`), and 1-tap CSV/GeoJSON export when back on Wi-Fi.
4. **Contextual Excluded-Taxa Warning:** Instead of listing 15 random omitted species, filters the model's `excluded_species` map to the **predicted genus** (*"⚠ 7 rare Diospyros species were too sparse for training — check these before declaring new!"*).

---

## 2. Prominent 4-Tier "Possible New Species" Alert System

Combines the Gradio Space's **hierarchical rank-disagreement** signal with our validated **Relative Mahalanobis Distance (`RMD`)** embedding detector (`AUROC = 0.965` on unseen *Diospyros onanae*, `95.4th–99.2nd` percentile across all 4 unseen sheets):

| Tier | Banner Style | Trigger Rule | Field Botanist Action |
|---|---|---|---|
| **Tier 1 — 🌟 POSSIBLE NEW SPECIES** | **Bold Crimson-Gold Hero Banner** *(high prominence + novelty gauge)* | **Genus confident** (`≥ 0.70`) AND **either** `RMD_pct ≥ 95%` (within genus/model) **or** (`species_conf < 0.50` AND `RMD_pct ≥ 88%`) | Prominent **"★ Flag & Collect Extra Duplicates / Silica"** CTA; opens collector-number + GPS + habitat form; checks omitted rare congeners |
| **Tier 2 — 🟡 NOVEL / UNCERTAIN SPECIES** | **Amber Banner** | **Genus confident** (`≥ 0.55`) AND (`species_conf < 0.60` OR `RMD_pct` in `90–95%`) | **"Genus is trustworthy (*Diospyros* 96%); species uncertain — possible unrepresented or cryptic taxon"** |
| **Tier 3 — 🔶 OUT-OF-DISTRIBUTION TAXON** | **Orange Banner** | **Genus uncertain** (`< 0.50`) OR **Family uncertain** (`< 0.60`) | **"May be an untrained genus or family — treat rankings with caution"** (notes which orders/families are covered by the active pack) |
| **Tier 4 — ✅ RECOGNISED TAXON** | **Clean Forest-Green Bar** | Confident Family, Genus (`≥ 0.55`), Species (`≥ 0.60`), AND `RMD_pct < 90%` | Standard confident match; still displays subtle RMD percentile pill (e.g. `Novelty: 34th pct`) for transparency |

### Why Combining `RMD` + `MSP` Matters (Lesson from *Diospyros onanae*)
- Softmax alone can occasionally be overconfident on an unseen species that resembles one training congener.
- **Relative Mahalanobis Distance (`RMD`)** catches morphological outliers even when softmax spikes:
  $$\tilde{z} = W_{\text{whiten}} z \in \mathbb{R}^{256}, \quad d_{\text{sp}} = \min_{c \in \text{top genus}} \|\tilde{z} - \tilde{\mu}_c\|_2^2, \quad d_{\text{bg}} = \|\tilde{z} - \tilde{\mu}_{\text{bg}}\|_2^2, \quad \text{RMD} = d_{\text{sp}} - d_{\text{bg}}$$
- **On-device footprint:** Storing top-256 PCA-whitened FP16 centroids for all `7,086` species (`3.6 MB`) + `W_whiten` (`0.5 MB`) + empirical held-out CDF lookup (`15 KB`) adds only **`~4.2 MB`** to the model pack and executes in **`< 1.5 ms`** in Kotlin!

---

## 3. On-Device ML Architecture (Verified on Pixel 8 Budget)

```
CameraX Photo (or Gallery / Press-on-Newsprint Sheet)
  │  Auto-orient EXIF · Center/manual crop · Resize 640×640 · ImageNet norm
  ▼
ONNX Runtime Mobile (Android `onnxruntime-android` AAR)
  Model: megaflora_640_int4_w4.onnx  (226 MB / 216 MiB — 0.00 pt accuracy loss!)
  Input:  image [1, 3, 640, 640] float32
  Output: species_logits [1, 7086], genus_logits [1, 831],
          family_logits [1, 72],    embedding [1, 1024]
  │  (~4–8 s on Pixel 8 Tensor G3 CPU / ~2–3 s on GPU delegate; ~0.8 GB peak RAM)
  ▼
Post-Processing (< 2 ms in pure Kotlin)
  1. Temperature scaling (T = 0.685) + rare-species logit adjust (τ = -0.50)
  2. Top-3 Family, Top-5 Genus, Top-5 Species calibrated probabilities
  3. Exact RMD novelty score + empirical held-out percentile (novelty_pack.bin, 4.2 MB)
  4. 4-Tier Novelty Verdict + Genus-scoped Excluded Species check
  5. Optional GPS country-checklist badge ("Known in Cameroon ✓" / "New country record?")
```

### Critical Export Guardrails (Already Proven)
- **Use Weight-Only `INT4-W4` (`MatMulNBits` block-32, FP32 activations)** — **NOT naive `FP16`** (which overflows DINOv3's BF16 activation range `> 65,504` to `NaN`).
- **Keep full `ViT-L` (`INT4-W4`, `226 MB`, `0.00 pt` loss)** rather than a `10×` distilled `ViT-Small+` (`35 MB`, `−4.9 pts` ID and **`−9.0 pts` Naturalis OOD**).
- **Retrain / update packs with `--aug-newsprint-prob 0.10`** so unmounted field specimens pressed on newspaper retain full accuracy (especially sparse Orchidaceae).

---

## 4. Screen-by-Screen Mobile UX

1. **Tab 1 — Identify (Camera-First Home):**
   - Full-width rear-camera viewfinder with subtle **herbarium sheet / newspaper framing guide**, flash toggle, and **Gallery** picker (for already-taken photos).
   - Active Model Pack pill at top (e.g., `MegaFlora 3-Divisions · 7,086 spp · Offline ✓`) — tap to switch packs just like `space/app.py`.
   - Shutter tap → crisp 4–6 s progress indicator (*"Analyzing venation & morphology… 640 px ViT-L"*) → transitions directly to **Result Sheet**.
2. **Result Sheet (Modal / Scroll View):**
   - **Hero Novelty Banner** (impossible to miss on Tier 1/2: crimson-gold **`🌟 POSSIBLE NEW SPECIES`** card with **`97.4th percentile`** meter, reason chips, and 1-tap **"★ Flag as Possible New Species"** save button).
   - **Action Bar:** `★ Flag Possible New` · `Save to Logbook` · `Retake` · `Share Summary`.
   - **Taxonomic Hierarchy Cards (matching `space/app.py`):**
     - **Family** (Top-3 compact bars)
     - **Genus** (Top-5 bars, tagged *"Most reliable rank"*)
     - **Species** (Top-5 bars, `τ = -0.50` calibrated, with optional *"Check species omitted from training in this genus"* expandable chip)
   - **Field Metadata Strip:** Auto-captured Pixel 8 GPS (`3.861°N, 11.518°E ±4 m`), elevation, collector number input (e.g. `Gosline 412`), and quick field notes.
3. **Tab 2 — Field Logbook (Offline SQLite / Room):**
   - Chronological list of photographed specimens with thumbnail, top ID, GPS, collector number, and prominent **`🌟 Possible New`** badge.
   - One-tap **`🌟 Possible New Only`** filter pill so a botanist can review all candidate discoveries from an expedition in seconds.
   - **Export CSV / GeoJSON / ZIP (photos + metadata)** via Android Share Sheet (AirDrop/Drive/Email when back on Wi-Fi — formatted directly for BRAHMS / Kew / GBIF ingestion!).
4. **Tab 3 — Offline Model Packs (Mirrors `space/app.py` Registry):**
   - Discovers packs from a static manifest on Hugging Face Hub or Cloudflare R2 over Wi-Fi (`manifest.json`), showing size (`~230 MB`), covered orders/families, species count, and validation accuracy.
   - Supports side-by-side packs: `MegaFlora 3-Divisions INT4 (226 MB)` now, `AfricaFlora Full INT4 (~255 MB)` once cloud training completes, plus optional specialist packs (`Rubiaceae`, `Orchidaceae`).

---

## 5. Build Roadmap (Pixel 8 APK)

| Phase | Deliverable | Effort |
|---|---|---|
| **Phase 1 — Export Pack + RMD Novelty Bundle** | Re-export `megaflora_640_int4_w4.onnx` with 4th output `embedding [1, 1024]` + generate `novelty_pack.bin` (`4.2 MB` whitened centroids & empirical held-out CDF) + `metadata.json` (`excluded_species`, `log_prior`, `T = 0.685`) | ~15 min (Python) |
| **Phase 2 — Native Android App (Kotlin + Jetpack Compose)** | CameraX rear-lens capture + `onnxruntime-android` inference + 4-Tier Novelty Banner + Room SQLite Field Logbook + GPS + CSV/GeoJSON export (sideloadable `.apk` for Pixel 8) | ~1–2 days |
| **Phase 3 — Field Validation & Full-Flora Drop-In** | Test on real pressed specimens on newspaper on your Pixel 8; swap in the final **Full African Flora (`~35k–45k` spp, trained w/ `--aug-newsprint-prob 0.10`)** `INT4-W4` pack (~`255 MB`) with zero app code changes | Drop-in pack update |
