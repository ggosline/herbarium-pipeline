---
title: Herbarium ID
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.49.1
python_version: "3.11"
app_file: app.py
pinned: false
license: cc-by-4.0
---

# Herbarium Specimen Identification (Desktop & Mobile Web)

Drag-and-drop, paste (`Ctrl+V`), or upload a Tropical African herbarium sheet (or fresh cutting on newspaper) to get **Family**, **Genus**, and **Species** predictions plus calibrated **Per-Family RMD Possible New Species** alerts.

- **Default Model:** `MegaFlora 3-Divisions` (`7,086` spp · `831` genera · `72` families across Ericales, Gentianales, Sapindales, Orchidaceae, and Ferns & Gymnosperms), powered by our lossless 4-bit `INT4-W4` DINOv3 ViT-L + per-family calibrated `RMD` novelty pack from [`ggosline/herbarium-field-id-packs`](https://huggingface.co/ggosline/herbarium-field-id-packs).
- **Offline Android Field App:** [`ggosline/herbarium-field-id`](https://github.com/ggosline/herbarium-field-id/releases/latest)
- **Training Pipeline:** [`ggosline/herbarium-pipeline`](https://github.com/ggosline/herbarium-pipeline)
