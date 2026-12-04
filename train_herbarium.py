"""
Standalone herbarium image classifier training script.
Generalised from Herbarium_lightning_2GPU_DALI.ipynb.

Sources are specified as colon-separated pairs: specsin_csv:image_dir
Multiple sources are supported and combined automatically.

Usage:
  python train_herbarium.py \\
      --sources specsin.csv:images/ specsinAsia.csv:imagesAsia/ \\
      --output-dir ./runs/ebenaceae/ \\
      --model vit_large_patch16_dinov3.lvd1689m \\
      --image-sz 640 --batch-size 4 \\
      --stage1-epochs 4  --stage1-lr 0.005 \\
      --stage2-epochs 15 --stage2-lr 0.0001 \\
      --num-gpus 2 --wandb-project HerbariumPipeline

Resume after crash:
  python train_herbarium.py ... --resume ./runs/ebenaceae/checkpoints/last.ckpt
"""

import sys as _sys
_print = _sys.stderr.write  # stderr is unbuffered; visible before torch swallows stdout

import argparse
import json
import math
import re
import os
import sys
from collections import Counter
from pathlib import Path

# Must be set before torch initializes the CUDA allocator. Reduces fragmentation
# from variable-size activations (DALI + gradient checkpointing), letting batch=12
# fit on 24 GB cards at ViT-Large / 640px.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_print("Loading numpy/pandas...\n")
import numpy as np
import pandas as pd
_print("Loading torch...\n")
import torch
import torch.nn as nn
_print("Loading timm...\n")
import timm
import timm.optim
import jem_backbone  # noqa: F401  registers the JEM PlantNet ViT with timm
_print("Loading pytorch_lightning...\n")
import pytorch_lightning as pl
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger, CSVLogger
from pytorch_lightning.strategies import DDPStrategy
from sklearn.model_selection import train_test_split
from torchmetrics import MetricCollection, Accuracy, Precision, Recall, F1Score

# Pre-flight image validation, shared with filter_and_crop_herbarium.py (which is
# where bad files are meant to be caught and marked in specsin). Kept here as a
# guard for sources that never went through the filter step: DALI's decoder has
# no per-sample error tolerance, so one bad file kills the run mid-epoch.
from image_checks import scan_images as _scan_images

import nvidia.dali as dali
from nvidia.dali import pipeline_def
import nvidia.dali.fn as fn
import nvidia.dali.types as types
from nvidia.dali.auto_aug import trivial_augment
from nvidia.dali.plugin.pytorch import DALIClassificationIterator, LastBatchPolicy


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _encode_coords(df: pd.DataFrame) -> torch.Tensor:
    """
    Encode decimalLatitude / decimalLongitude as a (N, 4) float32 tensor.
    Encoding: (cos(lat)*cos(lon), cos(lat)*sin(lon), sin(lat), has_location)
    Missing / invalid coords → all-zero row (model learns to ignore them).
    """
    lat = pd.to_numeric(df.get("decimalLatitude",  pd.Series(dtype=float)), errors="coerce").values
    lon = pd.to_numeric(df.get("decimalLongitude", pd.Series(dtype=float)), errors="coerce").values
    valid = np.isfinite(lat) & np.isfinite(lon)
    lat_r = np.where(valid, np.radians(lat), 0.0)
    lon_r = np.where(valid, np.radians(lon), 0.0)
    coords = np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r),
        valid.astype(np.float32),
    ], axis=1)
    return torch.from_numpy(coords.astype(np.float32))


def make_early_stop(config: dict, patience: int) -> EarlyStopping:
    """Early stopping on the metric we actually select checkpoints by.

    It used to monitor valid_loss, which never fired: late in training the model
    grows more confident and the loss drifts up on the few hard examples while
    accuracy is flat or still improving. So the loss keeps twitching, patience
    keeps resetting, and the run goes to max_epochs. On the 16-epoch Rubiaceae run
    it never fired once — and epochs 12-15 bought 0.0 accuracy.

    Monitoring val_Accuracy instead (mode="max") tracks what identify actually
    picks (the acc-*.ckpt), and min_delta stops noise-level wobbles from resetting
    the counter. Across past runs (Rubiaceae, Opiliaceae, Icacinales) accuracy
    reaches ~99% of its peak by roughly epoch 8-9 and then flatlines, so this
    typically saves 3-5 epochs.

    Set --early-stop-metric valid_loss to restore the old behaviour.
    """
    metric = config.get("early_stop_metric") or "val_Accuracy"
    mode = "min" if "loss" in metric else "max"
    # 0 = use this stage's own default patience; anything else overrides it.
    pat = int(config.get("early_stop_patience", 0) or 0) or patience
    return EarlyStopping(
        monitor=metric,
        patience=pat,
        min_delta=float(config.get("early_stop_min_delta", 0.005)),
        mode=mode,
        verbose=True,
    )


def getweights(series, beta: float = 0.0):
    """Per-class loss weights, ordered to match the sorted nameslist.

        w_c  ∝  (1 / n_c) ** beta,  normalised to mean 1

    beta = 0.0  no weighting (plain cross-entropy). Optimises overall accuracy
                against the true class prior — for curation this is usually what
                you want: a specimen that looks like the commonest genus most
                likely *is* the commonest genus.
    beta = 0.5  square-root inverse frequency — a mild nudge toward rare taxa.
    beta = 1.0  full inverse frequency. Optimises *balanced* accuracy, and on a
                long-tailed herbarium it is a trap.

    Weighted CE makes the model learn p(c|x) ∝ w_c · p_true(c|x), so the ratio
    between the largest and smallest weight is a straight logit bias at
    prediction time. At beta=1 on Rubiaceae that ratio was 11050/5 = 2210x: the
    loss valued one image of a 5-image genus as much as 2210 images of
    Psychotria. The tail ate the head — Psychotria recall fell to 11% while six
    5-image genera absorbed 12% of all predictions. Keep the ratio small.

    Normalising to mean 1 also keeps the loss value comparable across beta and
    stops a single rare, high-weight sample from dominating a batch's gradient.
    """
    namescount = Counter(series)
    counts = torch.tensor(
        [v for (_, v) in sorted(namescount.items(), key=lambda x: x[0])],
        dtype=torch.float32,
    )
    if beta <= 0:
        return torch.ones_like(counts)
    w = counts.pow(-float(beta))
    return w / w.mean()


def _load_split(ckpt_path: str | None) -> dict | None:
    """The {"train": [...], "valid": [...]} payload a checkpoint carries (--split-from)."""
    if not ckpt_path:
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    split = ckpt.get("split") or {}
    if not split.get("valid"):
        raise ValueError(f"{ckpt_path} has no embedded split to reuse (it predates split recording)")
    return split


class HerbariumData:
    """
    Loads one or more (specsin_csv, image_dir) source pairs and combines them
    into a single stratified train/val split.

    label_level: "species" | "genus" | "family"  — used in single-head mode.
    hierarchical: if True, always indexes by species and builds genus/family
                  mapping tensors for use with multi-head models.
    """

    def __init__(self, sources: list[tuple[Path, Path]],
                 label_level: str = "species",
                 hierarchical: bool = False,
                 sparse_threshold: int = 5, train_val_split: float = 0.2, seed: int = 42,
                 max_per_class: int = 0, class_weight_beta: float = 0.0,
                 split_seed: int | None = None, check_images: bool = True,
                 test_split: float = 0.0, split_from: dict | None = None,
                 exclude_low_material: bool = False):
        # `seed` drives initialisation and data order; `split_seed` decides WHICH
        # specimens land in train vs held-out. They default to the same value, so
        # every existing invocation — and every checkpoint written before this
        # split existed — behaves exactly as before.
        #
        # Separating them is what makes an init-only rerun possible. With a single
        # seed, changing it reshuffles the held-out set at the same time as the
        # starting weights, so a difference in final accuracy cannot be attributed
        # to either one. Hold split_seed fixed and vary seed to measure run-to-run
        # variance on a constant evaluation set.
        if split_seed is None:
            split_seed = seed
        self.split_seed = split_seed
        # path → why it is unusable; written to a sidecar by train() so the bad
        # rows can be re-downloaded or marked hasfile=False in specsin.
        self.bad_images: dict[str, str] = {}
        keep_cols = {"fname", "species"}
        coord_cols = {"decimalLatitude", "decimalLongitude"}
        frames = []
        # A source whose image directory is a pack_shards.py output (it holds
        # pack_info.json) is read from its tar shards instead of loose files. Its
        # manifest.csv stands in for specsin, so every filter, cap and split below
        # applies unchanged; the manifest's `id` column (the number stored in each
        # sample's .id member) is what ties a selected row back to its shard sample.
        self.pack_dir: Path | None = None
        self.pack_info: dict = {}
        is_pack = [(Path(d) / "pack_info.json").exists() for _, d in sources]
        if any(is_pack):
            if len(sources) > 1:
                raise ValueError(
                    "A shard pack must be the only source: shard samples carry ids that "
                    "are unique within one pack only, and loose files and shards cannot "
                    "share one DALI reader. Pack all sources together with "
                    "pack_shards.py --sources A B C instead.")
            self.pack_dir = Path(sources[0][1])
            self.pack_info = json.loads((self.pack_dir / "pack_info.json").read_text())
            print(f"  Reading shards from {self.pack_dir} ({self.pack_info.get('sheets', '?'):,} sheets "
                  f"in {self.pack_info.get('shards', '?')} shards, max side "
                  f"{self.pack_info.get('max_side', '?')} px)")
        for specsin_path, img_dir in sources:
            df = pd.read_csv(specsin_path, low_memory=False)
            if self.pack_dir is not None:
                if "id" not in df.columns:
                    raise ValueError(f"{specsin_path} has no `id` column — for a shard pack, "
                                     f"pass its manifest.csv as the CSV")
                keep_cols = keep_cols | {"id"}
            def _as_bool(series):
                return series.astype("boolean").fillna(False).astype(bool)
            mask = ~_as_bool(df["indet"]) & _as_bool(df["hasfile"])
            for col in ("outlier", "invalid"):
                if col in df.columns:
                    mask &= ~_as_bool(df[col])
            if exclude_low_material and "low_material" in df.columns:
                mask &= ~_as_bool(df["low_material"])
            available = keep_cols | ({"family"} if "family" in df.columns else set())
            available |= coord_cols & set(df.columns)
            available |= {"low_material", "institutionCode"} & set(df.columns)
            df = df.loc[mask, list(available)].copy()
            df["abs_path"] = df["fname"].apply(lambda f: str(img_dir / f))
            # Shard samples were checked by pack_shards.py, and the path is only a
            # handle (its name is what the recorded split matches on).
            defects = ({} if self.pack_dir is not None else
                       _scan_images(list(df["abs_path"]), check_headers=check_images))
            if defects:
                bad = df["abs_path"].isin(defects)
                n_missing = sum(1 for r in defects.values() if r == "missing")
                if n_missing:
                    print(f"  [warn] {n_missing} files listed in CSV but missing on disk — skipping")
                if len(defects) > n_missing:
                    print(f"  [warn] {len(defects) - n_missing} files present but not decodable "
                          f"— skipping (they would abort the DALI pipeline mid-run)")
                    shown = [(p_, r) for p_, r in defects.items() if r != "missing"]
                    for p_, r in shown[:5]:
                        print(f"           {Path(p_).name}: {r}")
                    if len(shown) > 5:
                        print(f"           ... and {len(shown) - 5} more")
                self.bad_images.update(defects)
                df = df[~bad]
            frames.append(df)
            print(f"  {str(img_dir)[-30:]:>30s}: {len(df):5,} specimens")

        combined = pd.concat(frames, ignore_index=True)

        # Genus-only determinations ("Psychotria sp.") name a genus but no
        # species, and must never become a species class. Review writes them with
        # indet=True so the mask above already drops them; this is an explicit
        # guard so the invariant does not depend on that flag surviving.
        sp_only = combined["species"].astype(str).str.match(
            r"^\s*\S+\s+spp?\.?\s*$", case=False, na=False)
        if sp_only.any():
            print(f"  Dropping {int(sp_only.sum()):,} genus-only determinations "
                  f"(e.g. 'Psychotria sp.') — no species to learn")
            combined = combined[~sp_only].reset_index(drop=True)

        # Derive genus from species (first word)
        combined["genus"] = combined["species"].str.split().str[0]

        # Filter by sparse_threshold at the rank we'll actually train on.
        # Hierarchical models always index by species, so use species there.
        rank_col = "species" if hierarchical else label_level
        if rank_col not in combined.columns:
            raise ValueError(
                f"Cannot apply sparse filter: column '{rank_col}' not in specsin "
                f"(available: {list(combined.columns)})")
        rank_counts = combined[rank_col].value_counts()
        # Taxa that have images but fewer than the threshold get dropped here:
        # the model never sees enough of them to learn them, so it can't predict
        # them and will force their specimens into some other class. Record
        # name → image count so the identify step can tell the end user which
        # taxa the model omits. Sorted by count (rarest first) for a readable list.
        dropped = rank_counts[rank_counts < sparse_threshold].sort_values()
        self.excluded_rank = rank_col
        self.excluded_species = {str(n): int(c) for n, c in dropped.items()}
        combined = combined[combined[rank_col].isin(
            rank_counts[rank_counts >= sparse_threshold].index
        )].copy()
        print(f"  Sparse filter @ {rank_col} (≥{sparse_threshold}): "
              f"{len(combined):,} rows, {combined[rank_col].nunique():,} classes "
              f"({len(self.excluded_species)} taxa dropped as too sparse)")

        # Classes that clear the threshold but are still far too sparse to learn.
        # They cost a class slot and — if class weighting is on — become attractors
        # that soak up predictions from the commonest taxa.
        kept_counts = rank_counts[rank_counts >= sparse_threshold]
        tiny = kept_counts[kept_counts < 20]
        if len(tiny):
            print(f"  [warn] {len(tiny)} {rank_col} classes kept with <20 images "
                  f"(smallest: {int(kept_counts.min())}). Too sparse to actually learn, "
                  f"but they still occupy a class slot. Raise --sparse-threshold to drop them.")

        # Choose indexing column (same rank the sparse filter used).
        # Note: max_per_class is applied to df_train AFTER the split below so
        # held-out validation/test sets are never thinned and --split-from stays
        # intact.
        index_col = rank_col
        if index_col not in combined.columns:
            raise ValueError(f"Column '{index_col}' not found. Available: {list(combined.columns)}")

        self.nameslist = sorted(combined[index_col].unique())
        self.namesdict = {n: i for i, n in enumerate(self.nameslist)}
        self.num_classes = len(self.nameslist)

        self.imagepath = ""  # DALI uses absolute paths; file_root must be ""
        self.hierarchical = hierarchical
        self.label_level = label_level

        # Hierarchical: build genus/family mapping tensors (species_idx → genus/family idx)
        self.species_to_genus: torch.Tensor | None = None
        self.species_to_family: torch.Tensor | None = None
        self.genus_nameslist: list[str] = []
        self.family_nameslist: list[str] = []
        self.num_genus = 0
        self.num_family = 0
        if hierarchical:
            genus_names = sorted(combined["genus"].unique())
            genus_dict = {g: i for i, g in enumerate(genus_names)}
            self.genus_nameslist = genus_names
            self.num_genus = len(genus_names)
            self.species_to_genus = torch.tensor(
                [genus_dict[s.split()[0]] for s in self.nameslist], dtype=torch.long
            )
            if "family" in combined.columns:
                family_names = sorted(combined["family"].unique())
                family_dict = {f: i for i, f in enumerate(family_names)}
                self.family_nameslist = family_names
                self.num_family = len(family_names)
                # .first() silently picks a winner when sources disagree about a
                # species' family — a real data problem (a merge of two specsin
                # files with different taxonomies) that would otherwise train a
                # family head against labels that are wrong for some specimens.
                fam_per_species = combined.groupby("species")["family"].nunique()
                conflicted = fam_per_species[fam_per_species > 1]
                if len(conflicted):
                    print(f"  [warn] {len(conflicted)} species map to MORE THAN ONE family "
                          f"across the sources; taking the first seen. Fix the taxonomy in "
                          f"specsin — the family head is being taught both.")
                    for sp_name in list(conflicted.index)[:5]:
                        fams = sorted(combined.loc[combined["species"] == sp_name,
                                                   "family"].unique())
                        print(f"           {sp_name}: {', '.join(map(str, fams))}")
                species_family = combined.groupby("species")["family"].first()
                self.species_to_family = torch.tensor(
                    [family_dict[species_family[s]] for s in self.nameslist], dtype=torch.long
                )

        # Optional held-out TEST set, carved off before anything else sees the data.
        #
        # Checkpoint selection, early stopping and the calibration temperature all
        # read the validation split, so val_Accuracy is chosen-on-and-reported-from
        # the same specimens and is an optimistically biased estimate of what the
        # model does on unseen material. That is the number that ends up in write-
        # ups. A test set touched by nothing gives an honest one.
        #
        # Split off with `split_seed`, so it is stable across runs that vary only
        # --seed: two checkpoints with the same split_seed are scored on identical
        # held-out specimens and are directly comparable.
        df_test = None
        n_all = len(combined)          # before the test set is carved off

        # Sheets with too little plant to identify (low_material, from
        # score_material.py) are trained on but never held out. Retraining Diospyros
        # without them gained nothing on normal sheets and dropped top-5 on sticks
        # from 0.95 to 0.80, so the model keeps learning from them; but in the held-
        # out set they would only drag down the accuracy that checkpoint selection,
        # early stopping and the calibration temperature all read, and identify flags
        # them rather than trusting the guess. --exclude-low-material drops them.
        low = (combined["low_material"].astype("boolean").fillna(False).astype(bool)
               if "low_material" in combined.columns else pd.Series(False, index=combined.index))
        train_only = combined[low]
        combined = combined[~low]
        # A class left with fewer than 2 usable sheets cannot be stratified; it trains.
        thin = combined[index_col].map(combined[index_col].value_counts()) < 2
        if len(train_only) and thin.any():
            train_only = pd.concat([train_only, combined[thin]])
            combined = combined[~thin]
        if len(train_only):
            print(f"  low_material: {int(low.sum()):,} sheets go to training only, never held out"
                  + (f" (+{int(thin.sum())} sole usable sheets of their class)" if thin.any() else ""))
        if test_split and test_split > 0:
            try:
                combined, df_test = train_test_split(
                    combined, test_size=test_split,
                    stratify=combined[index_col], random_state=split_seed)
            except ValueError as exc:
                # Raised when a class has too few members to appear in both parts.
                print(f"  [warn] stratified test split failed ({exc}); "
                      f"falling back to an unstratified split")
                combined, df_test = train_test_split(
                    combined, test_size=test_split, random_state=split_seed)
            combined = combined.reset_index(drop=True)
            df_test = df_test.reset_index(drop=True)

        if split_from:
            # Reuse another run's train/held-out assignment (--split-from), so two runs
            # that differ in which rows survive filtering are still scored on the same
            # specimens. A fresh stratified split over a different set of rows moves
            # most specimens to the other side, and the older model then gets scored
            # on sheets it trained on.
            if df_test is not None:
                raise ValueError("--split-from cannot be combined with --test-split")
            names = combined["abs_path"].map(lambda p_: Path(p_).name)
            tr, va = set(split_from.get("train", [])), set(split_from.get("valid", []))
            df_train, df_valid = combined[names.isin(tr)], combined[names.isin(va)]
            unseen = int((~names.isin(tr | va)).sum())
            # sticks from either side of the old split train; new ones stay out with the rest
            only_names = train_only["abs_path"].map(lambda p_: Path(p_).name)
            unseen += int((~only_names.isin(tr | va)).sum())
            train_only = train_only[only_names.isin(tr | va)]
            print(f"  Split reused from checkpoint: {len(df_train):,} train / {len(df_valid):,} "
                  f"held-out ({len(tr) - len(df_train):,} / {len(va) - len(df_valid):,} of its "
                  f"specimens are filtered out or now train-only as low_material)")
            if unseen:
                print(f"  [warn] {unseen:,} specimens are in neither side of that split "
                      f"(new since it was made) — left out of this run")
        else:
            df_train, df_valid = train_test_split(
                combined, test_size=train_val_split,
                stratify=combined[index_col], random_state=split_seed
            )
        df_train = pd.concat([df_train, train_only], ignore_index=True)

        # Cap training images per CLASS after the split so held-out validation/test
        # sets are untouched and --split-from stays comparable. Within an over-full
        # class, sample round-robin across the next rank down (genus/species), or
        # across herbaria (institutionCode) at species rank to keep diversity.
        if max_per_class and max_per_class > 0:
            sub_col = {"family": "genus", "genus": "species", "species": "institutionCode"}.get(rank_col)
            shuffled = df_train.sample(frac=1.0, random_state=split_seed)
            if sub_col and sub_col in shuffled.columns:
                sub_key = shuffled[sub_col].fillna("").astype(str)
                order = shuffled.assign(_sub=sub_key).groupby([rank_col, "_sub"]).cumcount()
                shuffled = shuffled.assign(_rr=order).sort_values("_rr", kind="stable")
            kept = shuffled.groupby(rank_col).head(max_per_class)
            df_train = kept.drop(columns="_rr", errors="ignore").reset_index(drop=True)
            per = df_train[rank_col].value_counts()
            print(f"  Per-{rank_col} train cap ({max_per_class}): {len(df_train):,} training specimens remain, "
                  f"imbalance now {per.max() / per.min():.1f}x"
                  + (f" (round-robin across {sub_col})" if (sub_col and sub_col in df_train.columns) else ""))

        # Always shuffle df_train (seeded by split_seed) before DALI's [:keep]
        # tail truncation in setup(): --split-from preserves CSV order and
        # train_only (low_material) was concatenated at the tail, so without
        # shuffling, [:keep] would systematically drop the last classes or sticks.
        df_train = df_train.sample(frac=1.0, random_state=split_seed).reset_index(drop=True)

        self.train_files  = list(df_train["abs_path"])
        self.valid_files  = list(df_valid["abs_path"])
        self.train_labels = [self.namesdict[n] for n in df_train[index_col]]
        self.valid_labels = [self.namesdict[n] for n in df_valid[index_col]]
        # Shard sample ids, aligned with *_files (shard packs only).
        self.train_ids: list[int] = []
        self.valid_ids: list[int] = []
        self.test_ids: list[int] = []
        if self.pack_dir is not None:
            self.train_ids = [int(i) for i in df_train["id"]]
            self.valid_ids = [int(i) for i in df_valid["id"]]

        # Per-class image counts aligned with nameslist. Embedded in every
        # checkpoint so identify can undo the training-time class weighting
        # post-hoc (--logit-adjust) without re-deriving counts from specsin.
        _idx_counts = df_train[index_col].value_counts()
        self.class_counts = [int(_idx_counts.get(n, 0)) for n in self.nameslist]

        # Compute class weights from the actual training split aligned to nameslist.
        if class_weight_beta <= 0:
            self.weights = torch.ones(self.num_classes, dtype=torch.float32)
        else:
            cnt_t = torch.tensor([max(c, 1) for c in self.class_counts], dtype=torch.float32)
            w = cnt_t.pow(-float(class_weight_beta))
            self.weights = w / w.mean()
        w_max, w_min = float(self.weights.max()), float(self.weights.min())
        ratio = w_max / max(w_min, 1e-12)
        print(f"  Class weights: beta={class_weight_beta} "
              f"(ratio rarest:commonest = {ratio:,.0f}x)")
        if ratio > 20:
            print(f"  [warn] A {ratio:,.0f}x weight ratio is a {math.log(ratio):.1f}-logit "
                  f"bias toward the rarest class at prediction time. On long-tailed data "
                  f"this makes the tail swamp the head. Consider --class-weight-beta 0.")

        self.train_coords = _encode_coords(df_train)
        self.valid_coords = _encode_coords(df_valid.reset_index(drop=True))

        self.test_files:  list[str] = []
        self.test_labels: list[int] = []
        self.test_coords = torch.zeros(0, 4)
        if df_test is not None and len(df_test):
            self.test_files  = list(df_test["abs_path"])
            self.test_labels = [self.namesdict[n] for n in df_test[index_col]]
            self.test_coords = _encode_coords(df_test)
            if self.pack_dir is not None:
                self.test_ids = [int(i) for i in df_test["id"]]

        # Store per-category counts over all active splits (incl. low_material & test)
        all_used = pd.concat(
            [df_train, df_valid] + ([df_test] if df_test is not None and len(df_test) else []),
            ignore_index=True,
        )
        self.species_counts = dict(all_used["species"].value_counts().sort_index())
        self.genus_counts   = dict(all_used["genus"].value_counts().sort_index())
        self.family_counts  = (dict(all_used["family"].value_counts().sort_index())
                               if "family" in all_used.columns else {})

        n_used = len(all_used)
        print(f"\n  Combined: {n_used:,} specimens, {self.num_classes} {index_col} classes"
              + (f" (from {n_all:,} before cap/split filter)" if n_used != n_all else ""))
        if hierarchical:
            print(f"  Hierarchical heads: {self.num_genus} genera"
                  + (f", {self.num_family} families" if self.num_family else ""))
        print(f"  Train: {len(self.train_files):,}  |  Valid: {len(self.valid_files):,}"
              + (f"  |  Test (held out, untouched): {len(self.test_files):,}"
                 if self.test_files else ""))


# ---------------------------------------------------------------------------
# DALI pipeline  (identical to notebook)
# ---------------------------------------------------------------------------

@pipeline_def(enable_conditionals=True)
def create_dali_pipeline(files, labels, crop, size, shard_id, num_shards,
                         file_root="", dali_cpu=False, is_training=True,
                         use_mmap=False, scale_jitter=1.0, random_crop=False,
                         wds=None, cpu_decode=True):
    if wds is not None:
        # Shard pack: wds = (tar paths, index paths). The index files list only
        # this split's samples (see LitHerbarium._wds_index), so the reader reads
        # exactly those. The second output is each sample's manifest id, which
        # _step() maps to a label or row index.
        images, labels = fn.readers.webdataset(
            paths=wds[0], index_paths=wds[1], ext=["jpg", "id"],
            dtypes=[types.UINT8, types.INT64],
            shard_id=shard_id, num_shards=num_shards,
            pad_last_batch=True, name="Reader",
            dont_use_mmap=not use_mmap,
            random_shuffle=is_training,
        )
    else:
        images, labels = fn.readers.file(
            files=files, labels=labels, file_root=file_root,
            shard_id=shard_id, num_shards=num_shards,
            pad_last_batch=True, name="Reader",
            # mmap is faster on local NVMe / tmpfs but fails on some network FS
            # (MooseFS, NFS without locking). Default off; set use_mmap=True after
            # staging images to local storage.
            dont_use_mmap=not use_mmap,
            random_shuffle=is_training, # stagger I/O between ranks; also improves generalisation
        )
    # Decoding and resizing on CPU (default) avoids multi-GB GPU VRAM spikes on
    # oversized full-resolution herbarium scans (which otherwise OOM nvJPEG /
    # GPU resize), while 8 CPU threads decode 400-700 sheets/s — far ahead of
    # GPU training throughput (~18 sheets/s). Augmentation and normalisation
    # still run on GPU after the image is downsized.
    decode_on_cpu  = dali_cpu or cpu_decode
    dali_device    = "cpu" if decode_on_cpu else "gpu"
    decoder_device = "cpu" if decode_on_cpu else "mixed"
    pw = size if decoder_device == "mixed" else 0
    ph = size if decoder_device == "mixed" else 0

    if is_training:
        images = fn.decoders.image(
            images, device=decoder_device, output_type=types.RGB,
            preallocate_width_hint=pw, preallocate_height_hint=ph,
        )
        # Scale jitter. `resize_shorter` accepts a random DataNode, so the short
        # side lands somewhere in [size, size*scale_jitter] and the fixed-size
        # crop below therefore covers a randomly varying FRACTION of the sheet.
        # scale_jitter=1.0 reproduces the old `size=size, mode="not_smaller"`
        # exactly, which is why it is the disable value.
        if scale_jitter > 1.0:
            images = fn.resize(
                images, device=dali_device,
                resize_shorter=fn.random.uniform(range=[float(size),
                                                        float(size) * scale_jitter]),
                interp_type=types.INTERP_TRIANGULAR)
        else:
            images = fn.resize(images, device=dali_device, size=size,
                               mode="not_smaller", interp_type=types.INTERP_TRIANGULAR)
        images = images.gpu()
        images = trivial_augment.trivial_augment_wide(images)
        mirror  = fn.random.coin_flip(probability=0.5)
    else:
        images = fn.decoders.image(
            images, device=decoder_device, output_type=types.RGB,
            preallocate_width_hint=pw, preallocate_height_hint=ph,
        )
        images = fn.resize(images, device=dali_device, size=size,
                           mode="not_smaller", interp_type=types.INTERP_TRIANGULAR)
        images = images.gpu()
        mirror  = False

    # crop_mirror_normalize centres the crop by default (crop_pos = 0.5), so
    # before this the training and validation branches produced the SAME
    # deterministic centre crop — the only geometric augmentation in the whole
    # pipeline was the mirror. On herbarium sheets, where the specimen sits at a
    # variable position and scale within a fixed sheet, that leaves the model
    # free to key on absolute position within the frame. Randomising the crop
    # window (translation) alongside the scale jitter above is the missing
    # augmentation. Validation stays centred and deterministic.
    if is_training and random_crop:
        crop_pos_x = fn.random.uniform(range=[0.0, 1.0])
        crop_pos_y = fn.random.uniform(range=[0.0, 1.0])
    else:
        crop_pos_x = crop_pos_y = 0.5

    images = fn.crop_mirror_normalize(
        images.gpu(),
        dtype=types.FLOAT, output_layout="CHW",
        crop=(crop, crop),
        crop_pos_x=crop_pos_x, crop_pos_y=crop_pos_y,
        mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
        std =[0.229 * 255, 0.224 * 255, 0.225 * 255],
        mirror=mirror,
    )
    labels = labels.gpu()
    return images, labels


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _create_timm(model_name: str, img_size: int = 0, **kwargs):
    """timm.create_model, forwarding img_size only to backbones that accept it.

    A ViT with a learned position-embedding grid bakes that grid in at
    construction, so a backbone whose pretrained cfg is smaller than our
    --image-sz must be told the real input size or it rejects the input.
    RoPE ViTs need no such help (both vit_large_patch16_dinov3 and
    vit_large_patch16_lingbot report pos_embed=None, dynamic_img_size=True,
    strict_img_size=False and run at any size), so for them img_size is a
    verified no-op and the 640 px baseline is unchanged. CNNs (efficientnet
    et al.) take no img_size argument at all and raise TypeError, so fall
    back to plain creation.
    """
    if img_size:
        try:
            return timm.create_model(model_name, img_size=img_size, **kwargs)
        except TypeError:
            pass
    return timm.create_model(model_name, **kwargs)


class TimmModel(nn.Module):
    def __init__(self, model_name: str, num_classes: int, pretrained: bool = True,
                 geo_dim: int = 0, img_size: int = 0):
        super().__init__()
        self.geo_dim = geo_dim
        if geo_dim:
            self.backbone = _create_timm(model_name, img_size, pretrained=pretrained, num_classes=0)
            feat_dim = self.backbone.num_features
            self.geo_mlp = nn.Sequential(
                nn.Linear(4, geo_dim), nn.GELU(), nn.Linear(geo_dim, geo_dim)
            )
            self.head = nn.Linear(feat_dim + geo_dim, num_classes)
        else:
            self.model = _create_timm(model_name, img_size, pretrained=pretrained,
                                      num_classes=num_classes)

    def forward(self, x, geo=None):
        if self.geo_dim:
            feats = self.backbone(x)
            if geo is not None:
                geo_feats = self.geo_mlp(geo)
            else:
                geo_feats = torch.zeros(feats.shape[0], self.geo_dim, device=feats.device)
            return self.head(torch.cat([feats, geo_feats], dim=1))
        return self.model(x)

    def freeze_backbone(self):
        if self.geo_dim:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone frozen; geo_mlp + head remain trainable")
        else:
            for param in self.model.parameters():
                param.requires_grad = False
            for name, param in self.model.named_parameters():
                if "head" in name:
                    param.requires_grad = True
            trainable = [n for n, p in self.model.named_parameters() if p.requires_grad]
            print(f"Trainable params: {trainable}")

    def set_grad_checkpointing(self, enable=True):
        if self.geo_dim:
            self.backbone.set_grad_checkpointing(enable)
        else:
            self.model.set_grad_checkpointing(enable)

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True
        print("All parameters unfrozen")


class TimmModelHierarchical(nn.Module):
    """
    Shared backbone with separate linear classification heads per taxonomic level.
    forward() returns a dict: {"species": logits, "genus": logits, "family": logits}
    Keys are omitted when the corresponding head is None.
    """

    def __init__(self, model_name: str,
                 num_species: int,
                 num_genus: int = 0,
                 num_family: int = 0,
                 pretrained: bool = True,
                 geo_dim: int = 0,
                 img_size: int = 0):
        super().__init__()
        self.backbone = _create_timm(model_name, img_size, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features
        self.geo_dim = geo_dim
        if geo_dim:
            self.geo_mlp = nn.Sequential(
                nn.Linear(4, geo_dim), nn.GELU(), nn.Linear(geo_dim, geo_dim)
            )
        in_dim = feat_dim + geo_dim
        self.head_species = nn.Linear(in_dim, num_species)
        self.head_genus  = nn.Linear(in_dim, num_genus)  if num_genus  else None
        self.head_family = nn.Linear(in_dim, num_family) if num_family else None

    def forward(self, x, geo=None):
        feats = self.backbone(x)
        if self.geo_dim:
            if geo is not None:
                geo_feats = self.geo_mlp(geo)
            else:
                geo_feats = torch.zeros(feats.shape[0], self.geo_dim, device=feats.device)
            feats = torch.cat([feats, geo_feats], dim=1)
        out = {"species": self.head_species(feats)}
        if self.head_genus  is not None: out["genus"]  = self.head_genus(feats)
        if self.head_family is not None: out["family"] = self.head_family(feats)
        return out

    def set_grad_checkpointing(self, enable=True):
        self.backbone.set_grad_checkpointing(enable)

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen; heads remain trainable")

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True
        print("All parameters unfrozen")


# ---------------------------------------------------------------------------
# Optimizer & initialization helpers
# ---------------------------------------------------------------------------

class _MuonSyncLR(timm.optim.muon.Muon):
    """timm Muon subclass that syncs group['adamw_lr'] = group['lr'] before each step.

    timm's Muon.step() reads group['adamw_lr'] for 1D/fallback AdamW parameters,
    while PyTorch LR schedulers only decay group['lr']. Without this sync, biases
    and norms stay stuck at the initial LR for the entire stage — causing severe
    rare-class bias drift at large step counts.
    """

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            group["adamw_lr"] = group["lr"]
        return super().step(closure)


def _init_prior_bias(model: nn.Module, data: HerbariumData) -> None:
    """Initialise classifier biases to clamped log-prior probabilities.

    Starts every class at equilibrium (zero mean bias gradient at step 0) instead
    of 0.0, preventing large negative bias drift on rare species during Stage 1.
    """
    def _set_bias(head: nn.Module | None, counts: list[int] | np.ndarray) -> None:
        if head is None or getattr(head, "bias", None) is None or not len(counts):
            return
        c = torch.tensor(counts, dtype=torch.float32)
        if c.numel() != head.bias.numel():
            return
        # Center log-counts around 0 (softmax is shift-invariant) so the prior
        # relative offsets stay intact regardless of class count C (clamping raw
        # log(p) at -6 clipped every class to -6 when C >= 400).
        log_c = c.clamp(min=1.0).log()
        prior = (log_c - log_c.mean()).clamp(min=-3.0, max=3.0)
        with torch.no_grad():
            head.bias.copy_(prior.to(head.bias.device, dtype=head.bias.dtype))

    if isinstance(model, TimmModelHierarchical):
        _set_bias(model.head_species, data.class_counts)
        if model.head_genus is not None and data.species_to_genus is not None and len(data.species_to_genus) == len(data.class_counts):
            g_cnt = np.zeros(data.num_genus, dtype=np.int64)
            for s_idx, cnt in enumerate(data.class_counts):
                g_cnt[int(data.species_to_genus[s_idx])] += cnt
            _set_bias(model.head_genus, g_cnt)
        if model.head_family is not None and data.species_to_family is not None and len(data.species_to_family) == len(data.class_counts):
            f_cnt = np.zeros(data.num_family, dtype=np.int64)
            for s_idx, cnt in enumerate(data.class_counts):
                f_cnt[int(data.species_to_family[s_idx])] += cnt
            _set_bias(model.head_family, f_cnt)
    elif isinstance(model, TimmModel):
        head = model.head if model.geo_dim else getattr(model.model, "head", None)
        _set_bias(head, data.class_counts)


# ---------------------------------------------------------------------------
# Lightning module
# ---------------------------------------------------------------------------
# On-GPU Newsprint / Drying-Paper Background Augmentation
# ---------------------------------------------------------------------------

class NewsprintAugmentor(nn.Module):
    """On-GPU background swap simulating unmounted field specimens pressed on newspaper.

    Pre-renders a small bank of realistic multi-column newspaper & plain drying-paper
    textures once at init (~0.4s CPU, ~39 MB FP16 VRAM at 640px, persistent=False so
    zero bytes are added to checkpoints). During stage-2+ training, swaps the cream
    herbarium paper background on `prob` of each batch using pure PyTorch tensor ops
    (<0.4 ms/batch, <0.1% training wall-clock overhead).
    """

    _SNIPPETS = (
        "REGIONAL AGRICULTURE AND FORESTRY BULLETIN REPORTS CONTINUED SEASONAL RAINFALL ACROSS BASIN PROVINCES.",
        "Municipal councils convened Tuesday to review transport schedules, market pricing, and port customs updates.",
        "According to meteorological observers along the coastal highway, morning cloud cover persisted into afternoon.",
        "Trade representatives confirmed timber and cocoa shipping allocations departing Douala and Libreville this week.",
        "University researchers published hydrological surveys detailing tributary water levels following heavy storms.",
        "Parliamentary committees debated infrastructure funding targeting rural feeder roads, clinics, and schools.",
        "Commercial banks announced revised lending guidelines for smallholder cooperatives ahead of the harvest.",
        "Cultural societies organized an exhibition of archival photographs, regional textiles, and cartography.",
        "Aviation authorities updated domestic timetable connections linking provincial airfields with coastal hubs.",
        "Economic analysts noted steady commodity exports alongside modest increases in regional grain production.",
    )
    _HEADLINES = (
        "REGIONAL TRADE SUMMIT OPENS IN CAPITAL",
        "HEAVY SEASONAL RAINS SWELL BASIN RIVERS",
        "PORT SHIPPING VOLUME RISES IN QUARTER",
        "NEW AGRICULTURAL CO-OPS EXPAND ROUTES",
        "ASSEMBLY REVIEWS INFRASTRUCTURE BILL",
        "METEOROLOGICAL OFFICE WEEKLY FORECAST",
        "PROVINCIAL MARKET & COMMODITY REPORT",
        "ARCHIVES OPEN BOTANICAL EXHIBITION",
    )

    def __init__(self, prob: float = 0.10, base_size: int = 640, n_templates: int = 16, seed: int = 42):
        super().__init__()
        self.prob = float(prob)
        bank = self._build_bank(base_size=base_size, n_templates=n_templates, seed=seed)
        # ImageNet normalization constants matching DALI crop_mirror_normalize exactly.
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        bank_norm = ((bank - mean) / std).to(torch.float16)
        self.register_buffer("_bank", bank_norm, persistent=False)
        self.register_buffer("_mean", mean, persistent=False)
        self.register_buffer("_std",  std,  persistent=False)

    @staticmethod
    def _load_font(candidates: tuple[str, ...], size: int):
        from PIL import ImageFont
        for p in candidates:
            if os.path.isfile(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:
                    pass
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    @classmethod
    def _build_bank(cls, base_size: int, n_templates: int, seed: int) -> torch.Tensor:
        import random
        from PIL import Image, ImageDraw

        rng = random.Random(seed + 7919)
        np_rng = np.random.default_rng(seed + 7919)

        serif_paths = (
            "/usr/share/fonts/opentype/urw-base35/NimbusRoman-Regular.otf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        )
        bold_paths = (
            "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
            "/usr/share/fonts/opentype/urw-base35/NimbusRoman-Bold.otf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
        W = H = 768
        f_body  = cls._load_font(serif_paths, 12)
        f_sub   = cls._load_font(bold_paths, 17)
        f_head  = cls._load_font(bold_paths, 30)
        f_small = cls._load_font(serif_paths, 10)

        tensors = []
        # Mix: ~62% realistic broadsheet, ~25% heavy dark tabloid, ~13% plain kraft/drying paper
        n_plain = max(1, n_templates // 8)
        n_heavy = max(2, n_templates // 4)
        for t in range(n_templates):
            is_plain = (t >= n_templates - n_plain)
            is_heavy = (not is_plain) and (t >= n_templates - n_plain - n_heavy)

            base_r = rng.randint(204, 228)
            base_g = base_r - rng.randint(2, 7)
            base_b = base_r - rng.randint(10, 20)
            im = Image.new("RGB", (W, H), (base_r, base_g, base_b))

            if not is_plain:
                draw = ImageDraw.Draw(im)
                ink_v = rng.randint(18, 38) if is_heavy else rng.randint(56, 92)
                ink = (ink_v, ink_v, max(0, ink_v - 2))
                rule_v = min(210, ink_v + 48)
                rule_col = (rule_v, rule_v, max(0, rule_v - 3))

                draw.line([(22, 34), (W - 22, 34)], fill=ink, width=2)
                draw.text((24, 18), f"THE DAILY CHRONICLE   |   PAGE {rng.randint(2, 24)}", fill=ink, font=f_small)
                draw.text((24, 44), rng.choice(cls._HEADLINES), fill=ink, font=f_head)
                draw.line([(22, 86), (W - 22, 86)], fill=rule_col, width=1)

                n_cols = rng.choice([3, 4])
                margin, gutter = 22, 12
                col_w = (W - 2 * margin - (n_cols - 1) * gutter) // n_cols
                cpl = max(16, int(col_w / 6.2))
                box_col = rng.randint(0, n_cols - 2) if rng.random() < 0.65 else -1
                box_y0 = rng.randint(220, 440)
                box_y1 = box_y0 + rng.randint(120, 190)

                for c in range(n_cols):
                    x0 = margin + c * (col_w + gutter)
                    if c > 0:
                        draw.line([(x0 - gutter // 2, 92), (x0 - gutter // 2, H - 22)], fill=rule_col, width=1)
                    y = 96
                    if rng.random() < 0.7:
                        draw.text((x0, y), rng.choice(cls._HEADLINES)[:22], fill=ink, font=f_sub)
                        y += 24
                    while y < H - 30:
                        if box_col >= 0 and c in (box_col, box_col + 1) and (box_y0 - 12 <= y <= box_y1 + 16):
                            y = box_y1 + 18
                            continue
                        if rng.random() < 0.09 and y < H - 100:
                            draw.line([(x0, y + 4), (x0 + col_w, y + 4)], fill=rule_col, width=1)
                            draw.text((x0, y + 10), rng.choice(cls._HEADLINES)[:20], fill=ink, font=f_sub)
                            y += 34
                            continue
                        line = ""
                        for w in rng.choice(cls._SNIPPETS).split():
                            if len(line) + len(w) + 1 <= cpl:
                                line = (line + " " + w).strip()
                            else:
                                draw.text((x0, y), line, fill=ink, font=f_body)
                                y += 14
                                line = w
                                if y >= H - 30:
                                    break
                        if line and y < H - 30:
                            draw.text((x0, y), line, fill=ink, font=f_body)
                            y += 17

                if box_col >= 0:
                    bx0 = margin + box_col * (col_w + gutter)
                    bx1 = bx0 + 2 * col_w + gutter
                    arr_tmp = np.asarray(im, dtype=np.uint8).copy()
                    yy, xx = np.mgrid[0:(box_y1 - box_y0), 0:(bx1 - bx0)]
                    grad = 128 + 32 * np.sin(xx / 32.0 + t) * np.cos(yy / 28.0) + 16 * ((xx % 4 == 0) & (yy % 4 == 0))
                    grad = np.clip(grad, 65, 200).astype(np.uint8)
                    arr_tmp[box_y0:box_y1, bx0:bx1] = np.stack([grad, grad - 2, grad - 6], axis=2)
                    im = Image.fromarray(arr_tmp)

            arr = np.asarray(im.resize((base_size, base_size), Image.Resampling.BILINEAR), dtype=np.float32)
            arr += np_rng.normal(0.0, 4.5, size=(base_size, base_size, 1)).astype(np.float32)
            # Subtle center fold crease shadow
            fold_y = base_size // 2 + rng.randint(-base_size // 8, base_size // 8)
            yy = np.arange(base_size, dtype=np.float32)[:, None, None]
            arr -= 12.0 * np.exp(-0.5 * ((yy - fold_y) / 10.0) ** 2)
            arr = np.clip(arr, 0.0, 255.0) / 255.0
            tensors.append(torch.from_numpy(arr.transpose(2, 0, 1)))  # [3, H, W]

        return torch.stack(tensors, dim=0)  # [N, 3, H, W]

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.prob <= 0.0:
            return image
        B, _C, H, W = image.shape
        device = image.device
        pick = torch.rand(B, device=device) < self.prob
        if not bool(pick.any()):
            return image
        sel = torch.nonzero(pick, as_tuple=False).squeeze(-1)
        x = image.index_select(0, sel).float()  # [K, 3, H, W]
        K = x.shape[0]

        mean = self._mean.to(device=device, dtype=torch.float32)
        std  = self._std.to(device=device, dtype=torch.float32)
        rgb  = (x * std + mean).clamp(0.0, 1.0)

        # Luminance and chroma (pure GPU, zero CPU sync)
        lum = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        chroma = rgb.amax(dim=1, keepdim=True) - rgb.amin(dim=1, keepdim=True)

        # Estimate each sheet's cream/white paper RGB from bright low-chroma pixels
        paper_seed = (lum > 0.60) & (chroma < 0.16)
        seed_frac = paper_seed.float().mean(dim=(1, 2, 3))  # [K]
        valid = seed_frac >= 0.12  # skip heavily inverted/solarized trivial-aug sheets
        if not bool(valid.any()):
            return image

        # Restrict to valid sheets so dark/inverted sheets stay untouched
        if not bool(valid.all()):
            sel = sel[valid]
            x = x[valid]
            rgb = rgb[valid]
            lum = lum[valid]
            chroma = chroma[valid]
            paper_seed = paper_seed[valid]
            K = x.shape[0]

        w_seed = paper_seed.float()
        denom = w_seed.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        paper_rgb = (rgb * w_seed).sum(dim=(2, 3), keepdim=True) / denom  # [K, 3, 1, 1]
        paper_lum = 0.299 * paper_rgb[:, 0:1] + 0.587 * paper_rgb[:, 1:2] + 0.114 * paper_rgb[:, 2:3]

        d_paper = torch.sqrt(((rgb - paper_rgb) ** 2).sum(dim=1, keepdim=True).clamp(min=1e-8))
        paper_bin = ((d_paper < 0.15) & (lum > (paper_lum - 0.16)) & (chroma < 0.18)).float()

        # Morphological opening (erode -> dilate via max_pool2d) removes small bright petal/leaf highlights
        # while preserving the connected sheet background.
        eroded = -torch.nn.functional.max_pool2d(-paper_bin, kernel_size=5, stride=1, padding=2)
        opened = torch.nn.functional.max_pool2d(eroded, kernel_size=5, stride=1, padding=2)

        # Smooth halo-free foreground alpha (1 = plant specimen, 0 = background paper)
        soft_fg = ((d_paper - 0.06) / 0.10).clamp(0.0, 1.0)
        alpha = torch.where(opened > 0.5, soft_fg * 0.25, torch.ones_like(soft_fg))
        alpha = torch.nn.functional.avg_pool2d(alpha, kernel_size=3, stride=1, padding=1).clamp(0.0, 1.0)

        # Sample random newsprint templates + random flip/90-deg rotation
        idx = torch.randint(0, self._bank.shape[0], (K,), device=device)
        bg = self._bank.index_select(0, idx).to(device=device, dtype=torch.float32)
        if bg.shape[2] != H or bg.shape[3] != W:
            bg = torch.nn.functional.interpolate(bg, size=(H, W), mode="bilinear", align_corners=False)
        if torch.rand((), device=device).item() < 0.5:
            bg = torch.flip(bg, dims=[3])
        if torch.rand((), device=device).item() < 0.5:
            bg = torch.flip(bg, dims=[2])
        if H == W and torch.rand((), device=device).item() < 0.5:
            bg = bg.transpose(2, 3)

        comp = (alpha * x + (1.0 - alpha) * bg).to(dtype=image.dtype)
        out = image.clone()
        out.index_copy_(0, sel, comp)
        return out


# ---------------------------------------------------------------------------

class LitHerbarium(pl.LightningModule):
    def __init__(self, model, data: HerbariumData, config: dict):
        super().__init__()
        # Embed config (model_name etc.) into the checkpoint so identify_herbarium.py
        # can autodetect the architecture without --model.
        # ignore non-serializable members; "model" and "data" are not hyperparams.
        self.save_hyperparameters(config, ignore=[])
        self.model  = model
        self.data   = data
        self.config = config
        self.stage  = 1
        self.lr     = config["stage1_lr"]
        self.t_max  = config["stage1_epochs"]
        self.hierarchical = config.get("hierarchical", False)
        self.use_location = config.get("use_location", False)
        self.aum = bool(config.get("aum", True))
        np_prob = float(config.get("aug_newsprint_prob", 0.0))
        self._newsprint_aug = (
            NewsprintAugmentor(prob=np_prob, base_size=int(config.get("image_sz", 640)),
                               seed=int(config.get("seed", 42)))
            if np_prob > 0.0 else None
        )

        # DALI hands us the sample INDEX rather than the class whenever anything
        # needs to be attributed back to an individual specimen — the geo lookup,
        # or AUM. _step() then reads the real label out of train_labels_t.
        self._index_batches = self.use_location or self.aum

        if self._index_batches:
            # persistent=False: these are per-example lookups sized to THIS run's
            # split, not learned weights. Saving them bloated every checkpoint and
            # was the only reason a cross-run resume hit shape mismatches — the
            # freshly built ones are always the correct ones to use.
            self.register_buffer("train_labels_t",
                                 torch.tensor(data.train_labels, dtype=torch.long),
                                 persistent=False)
            self.register_buffer("valid_labels_t",
                                 torch.tensor(data.valid_labels, dtype=torch.long),
                                 persistent=False)
            self.register_buffer("test_labels_t",
                                 torch.tensor(data.test_labels or [0], dtype=torch.long),
                                 persistent=False)
        if self.use_location:
            self.register_buffer("train_coords_t", data.train_coords, persistent=False)
            self.register_buffer("valid_coords_t", data.valid_coords, persistent=False)
            self.register_buffer("test_coords_t", data.test_coords, persistent=False)

        if self.aum:
            # Running total of each training specimen's margin, and how many
            # epochs it has been seen. persistent=False: the per-epoch running
            # state does not belong in state_dict; the finished AUM is embedded
            # by on_save_checkpoint instead.
            #
            # _aum_active gates accumulation by stage — see reset_aum().
            self._aum_active = True
            n_train = len(data.train_files)
            self.register_buffer("_aum_sum", torch.zeros(n_train), persistent=False)
            self.register_buffer("_aum_n",
                                 torch.zeros(n_train, dtype=torch.long),
                                 persistent=False)

        # Store nameslist so it can be embedded in every checkpoint
        if data.hierarchical:
            self._nameslist_payload = {"species": data.nameslist,
                                       "genus":   data.genus_nameslist,
                                       "family":  data.family_nameslist}
        else:
            self._nameslist_payload = data.nameslist

        # Taxa dropped by the sparse filter — embedded in every checkpoint so the
        # "not in this model" list travels with the weights (e.g. to the HF Space).
        self._excluded_payload = {
            "rank": getattr(data, "excluded_rank", "species"),
            "taxa": getattr(data, "excluded_species", {}),
        }

        # Training image count per class, aligned with nameslist. Lets identify
        # cancel the training-time class weighting at inference (--logit-adjust)
        # and lets any consumer see how thin a predicted class actually is.
        self._class_counts_payload = list(getattr(data, "class_counts", []))
        self._class_weight_beta = float(config.get("class_weight_beta", 0.0))

        # WHICH SPECIMENS THE MODEL ACTUALLY SAW. Without this, every downstream
        # metric silently mixes in training images — and the model memorises them
        # (100% accuracy, mean confidence 0.9985, vs 88.7% / 0.887 held out), so
        # any accuracy or novelty score computed over "all specimens" is inflated.
        #
        # It lives HERE and not in specsin.csv on purpose: the split is a function
        # of the training config (seed, sparse_threshold, max_per_class,
        # hierarchical, and the exact set of files present on disk), not a property
        # of the specimen. A column in the shared specsin would be silently stale
        # after any retrain with different settings — worse than absent, because
        # the numbers derived from it still look plausible.
        self._split_payload = {
            "train": sorted(Path(p).name for p in getattr(data, "train_files", [])),
            "valid": sorted(Path(p).name for p in getattr(data, "valid_files", [])),
            "seed": int(config.get("seed", 42)),
            # Recorded separately so a later comparison can tell whether two
            # checkpoints share an evaluation set (same split_seed) even when
            # their initialisation differed (different seed).
            "split_seed": int(config.get("split_seed") or config.get("seed", 42)),
            # Empty unless --test-split was used. Recorded so a later analysis can
            # prove a number came from specimens nothing in training ever saw.
            "test": sorted(Path(p).name for p in getattr(data, "test_files", [])),
        }

        num_classes = data.num_classes

        def _metrics(n, prefix):
            k = min(5, n)
            m = {"Accuracy": Accuracy(task="multiclass", num_classes=n),
                 "Precision": Precision(task="multiclass", average="weighted", num_classes=n),
                 "Recall":    Recall(task="multiclass", average="weighted", num_classes=n),
                 "F1":        F1Score(task="multiclass", num_classes=n, average="weighted")}
            if k > 1:
                m["Top5"] = Accuracy(task="multiclass", num_classes=n, top_k=k)
            # compute_groups=False is load-bearing, not a micro-optimisation to
            # undo. torchmetrics' default groups metrics whose states match after
            # the first batch and then computes ONE of them, copying the result to
            # the rest. Accuracy, Top5, Precision, Recall and F1 all carry the same
            # (tp, fp, tn, fn) state, so whenever the first validation batch makes
            # two of them agree they are merged for the whole epoch and report the
            # same number thereafter.
            #
            # Observed: a run logged val_Top5 bit-identical to val_Accuracy
            # (0.714286) for every epoch while an otherwise identical run on a
            # different backbone reported a healthy 0.9158. It depends on the first
            # batch, so it strikes one run and not another and looks like a model
            # property rather than an instrumentation fault.
            return MetricCollection(m, compute_groups=False).clone(prefix=prefix)

        self.train_metrics = _metrics(num_classes, "train_")
        self.valid_metrics = _metrics(num_classes, "val_")
        # Label smoothing caps the target probability below 1.0 so the network
        # never learns to drive the correct logit to +inf — the main cause of
        # over-confident (near-100%) softmax outputs. 0.0 = classic behaviour.
        self.label_smoothing = float(config.get("label_smoothing", 0.0))
        self.criterion = nn.CrossEntropyLoss(weight=data.weights,
                                             label_smoothing=self.label_smoothing)

        # Post-hoc temperature scaling (Guo et al. 2017): filled in after
        # training by fit_temperature() and embedded in every checkpoint.
        # _cal_* accumulate the most recent validation epoch's logits/targets.
        self.temperature = 1.0
        self._cal_logits: list = []
        self._cal_targets: list = []

        if self.hierarchical:
            # Register lookup tensors as buffers so they move to GPU automatically.
            # Only create auxiliary criteria/metrics when the corresponding head
            # actually exists on the model (heads with weight <= 0 are omitted so
            # DDP never has unused parameters).
            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            has_genus_head  = getattr(raw_model, "head_genus",  None) is not None
            has_family_head = getattr(raw_model, "head_family", None) is not None
            if has_genus_head and data.species_to_genus is not None and data.num_genus >= 2:
                self.register_buffer("species_to_genus", data.species_to_genus)
                self.criterion_genus = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
                self.train_metrics_genus = _metrics(data.num_genus, "train_genus_")
                self.valid_metrics_genus = _metrics(data.num_genus, "val_genus_")
            else:
                self.species_to_genus = None
            if has_family_head and data.species_to_family is not None and data.num_family >= 2:
                self.register_buffer("species_to_family", data.species_to_family)
                self.criterion_family = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
                self.train_metrics_family = _metrics(data.num_family, "train_family_")
                self.valid_metrics_family = _metrics(data.num_family, "val_family_")
            else:
                self.species_to_family = None

    def reset_aum(self, active: bool = True) -> None:
        """Restart AUM accumulation, and choose whether it runs at all.

        AUM separates mislabels from clean labels by how EARLY a specimen's
        margin goes positive, so it is only meaningful over the stage that
        actually learns the classes. Pooling stage 1 into the average dilutes
        exactly that signal: with the backbone frozen, margins are near-noise for
        every specimen alike, and 4 such epochs averaged against ~10 stage-2 ones
        pull every score toward the same middle — mislabels included. The
        cool-down is the mirror problem at the other end: by then the network has
        memorised the training set, so every specimen (right or wrong) carries a
        large positive margin and the extra epochs compress the ranking.

        So: reset at the start of stage 2, and switch off for the cool-down.
        """
        if not self.aum:
            return
        self._aum_active = bool(active)
        self._aum_sum.zero_()
        self._aum_n.zero_()

    def _aum_payload(self) -> dict:
        """Mean margin per training specimen, for mislabel triage.

        Under DDP each rank only ever sees its own shard, so the running totals
        must be summed across ranks before they mean anything.
        """
        if not self.aum:
            return {}
        s = self._aum_sum.clone()
        n = self._aum_n.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(s)
            torch.distributed.all_reduce(n)
        seen = n.clamp(min=1)
        aum = (s / seen).cpu()
        return {
            "fname": [Path(p).name for p in self.data.train_files],
            "aum": [round(float(v), 4) for v in aum],
            "epochs_seen": n.cpu().tolist(),
            "note": "mean margin over stage-2 epochs (stage 1 and the cool-down are "
                    "excluded); LOW/NEGATIVE = candidate mislabel. Ranks training "
                    "specimens only.",
        }

    def on_save_checkpoint(self, checkpoint):
        # Strip torch.compile's _orig_mod. segment so every saved checkpoint uses
        # canonical uncompiled keys (compatible with identify_herbarium.py,
        # score_ood.py, and both compiled/uncompiled resumes).
        if "state_dict" in checkpoint and any("._orig_mod." in k for k in checkpoint["state_dict"]):
            checkpoint["state_dict"] = {
                k.replace("._orig_mod.", "."): v for k, v in checkpoint["state_dict"].items()
            }
        checkpoint["nameslist"] = self._nameslist_payload
        checkpoint["excluded_species"] = self._excluded_payload
        checkpoint["class_counts"] = self._class_counts_payload
        checkpoint["class_weight_beta"] = self._class_weight_beta
        checkpoint["split"] = self._split_payload
        checkpoint["aum"] = self._aum_payload()
        checkpoint["use_location"] = self.use_location
        checkpoint["geo_dim"] = self.config.get("geo_dim", 0)
        # 1.0 while training; patched to the fitted value after the run so
        # checkpoints written mid-training also get the temperature (see the
        # post-training embed loop in train()).
        checkpoint["temperature"] = getattr(self, "temperature", 1.0)

    def on_load_checkpoint(self, checkpoint):
        # Same _orig_mod. reconciliation as the manual weight loads take, so a
        # ckpt_path= resume and a --reset-optimizer load behave identically.
        # (The old inline version only rewrote "model.model.", which is the
        # non-hierarchical layout; a hierarchical checkpoint is "model.backbone."
        # and went unfixed.)
        checkpoint["state_dict"] = _align_compile_prefix(self.state_dict(),
                                                         checkpoint["state_dict"])

    def _hierarchical_loss(self, outputs: dict, species_target: torch.Tensor):
        """Compute weighted multi-head loss; return total_loss and species logits."""
        w_sp = self.config.get("species_weight", 1.0)
        w_ge = self.config.get("genus_weight", 0.5)
        w_fa = self.config.get("family_weight", 0.0)

        loss = w_sp * self.criterion(outputs["species"], species_target)
        if "genus" in outputs and self.species_to_genus is not None and w_ge > 0:
            genus_target = self.species_to_genus[species_target]
            loss = loss + w_ge * self.criterion_genus(outputs["genus"], genus_target)
        if "family" in outputs and self.species_to_family is not None and w_fa > 0:
            family_target = self.species_to_family[species_target]
            loss = loss + w_fa * self.criterion_family(outputs["family"], family_target)
        return loss

    def _update_hierarchical_metrics(self, outputs: dict, species_target: torch.Tensor,
                                     metrics_sp, metrics_ge, metrics_fa):
        metrics_sp.update(outputs["species"], species_target)
        if metrics_ge is not None and "genus" in outputs and self.species_to_genus is not None:
            metrics_ge.update(outputs["genus"], self.species_to_genus[species_target])
        if metrics_fa is not None and "family" in outputs and self.species_to_family is not None:
            metrics_fa.update(outputs["family"], self.species_to_family[species_target])

    def _log(self, msg: str) -> None:
        """Print with rank prefix and immediate flush so it appears in the webui log."""
        print(f"[rank {self.global_rank}] {msg}", flush=True)

    def _pack_lines(self) -> dict:
        """manifest id → (shard name, its line in the shard's .idx), read once per run.

        pack_shards.py writes samples in id order, so a shard's index lines pair
        with its manifest rows sorted by id. The sample key in each line is checked
        against the manifest, so a manifest that does not belong to these shards
        fails here instead of training on mismatched labels.
        """
        if getattr(self, "_pack_lines_cache", None) is not None:
            return self._pack_lines_cache
        pack = self.data.pack_dir
        man = pd.read_csv(pack / "manifest.csv", usecols=["id", "key", "shard"],
                          dtype={"id": "int64", "key": str, "shard": str})
        lines = {}
        for shard, rows in man.sort_values("id").groupby("shard", sort=True):
            idx = (pack / shard).with_suffix(".idx").read_text().splitlines()[1:]
            if len(idx) != len(rows):
                raise ValueError(f"{pack / shard}: index has {len(idx)} samples, manifest "
                                 f"{len(rows)} — re-run pack_shards.py")
            for sid, key, ln in zip(rows["id"], rows["key"], idx):
                if f" {key}.jpg" not in ln:
                    raise ValueError(f"{pack / shard}: sample {key} is not where manifest.csv "
                                     f"puts it — the manifest does not match these shards")
                lines[int(sid)] = (shard, ln)
        self._pack_lines_cache = lines
        return lines

    def _wds_index(self, split: str, ids: list, values: list, shuffle_seed: int | None = None):
        """Write .idx files listing only this split's samples; return (tars, indexes).

        DALI's webdataset reader reads exactly the samples its index files list, so
        one pack serves every split, cap and filter without copying a shard. Also
        stores the manifest id → value lookup _step() applies (value is the class
        label, or the row index when batches are indexed by sample).
        """
        lines = self._pack_lines()
        missing = [i for i in ids if i not in lines]
        if missing:
            raise ValueError(f"{len(missing)} {split} rows have ids not in the pack "
                             f"(e.g. {missing[:3]})")
        by_shard: dict[str, list] = {}
        for i in sorted(ids):
            shard, ln = lines[i]
            by_shard.setdefault(shard, []).append(ln)
        out = Path(self.config["output_dir"]) / "wds_index" / f"rank{self.global_rank}" / split
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("*.idx"):
            f.unlink()
        shards = sorted(by_shard)
        if shuffle_seed is not None:
            # The reader only shuffles within a buffer, so also vary which shards
            # sit next to each other. Same seed on every rank: DDP ranks must see
            # the same list to split it between them.
            shards = [shards[j] for j in np.random.default_rng(shuffle_seed).permutation(len(shards))]
        tars, idxs = [], []
        for shard in shards:
            p = out / Path(shard).with_suffix(".idx").name
            p.write_text(f"v1.2 {len(by_shard[shard])}\n" + "\n".join(by_shard[shard]) + "\n")
            tars.append(str(self.data.pack_dir / shard))
            idxs.append(str(p))
        lut = torch.full((max(lines) + 1,), -1, dtype=torch.long)
        lut[torch.tensor(ids, dtype=torch.long)] = torch.tensor(values, dtype=torch.long)
        self._wds_map[split] = lut
        return tars, idxs

    def setup(self, stage=None):
        # Always rebuild DALI pipelines — stale pipelines from a previous Trainer
        # (or process) will deadlock in DDP.
        for attr in ("train_loader", "val_loader", "test_loader"):
            if hasattr(self, attr):
                try:
                    getattr(self, attr).reset()
                except Exception:
                    pass
                delattr(self, attr)

        self.criterion = nn.CrossEntropyLoss(weight=self.data.weights.to(self.device),
                                             label_smoothing=self.label_smoothing)
        cfg   = self.config
        sz    = cfg["image_sz"]
        batch = cfg["batch_size"]
        world = self.trainer.world_size

        # Release any prior-stage DALI iterators/pipelines before creating new ones,
        # otherwise multi-hundred-shard WebDataset packs keep both stages' .tar file
        # descriptors open simultaneously and can trip the 1024 soft FD limit.
        if getattr(self, "train_loader", None) is not None or getattr(self, "val_loader", None) is not None:
            self.train_loader = None
            self.val_loader = None
            self.test_loader = None
            gc.collect()

        # Truncate training data so total is divisible by batch_size × world_size.
        # This guarantees every DDP rank's DALI shard has exactly the same number
        # of complete batches — unequal batch counts cause one rank to exit the
        # epoch early while the other is still in a gradient all-reduce, hanging.
        #
        # It costs up to batch×world−1 specimens for the whole run. That is not a
        # biased loss: train_files comes out of train_test_split, which shuffles,
        # so the discarded tail is already a random subset (seeded by split_seed)
        # rather than whatever sat at the end of the CSV. The one imperfection is
        # that it is the SAME random subset every epoch instead of being resampled
        # — not worth trading the DDP hang guarantee for.
        total = len(self.data.train_files)
        keep  = (total // (batch * world)) * (batch * world)
        train_files  = self.data.train_files[:keep]
        # Whenever _step() indexes by sample (geo lookup OR AUM), DALI must hand it
        # the sample's ROW INDEX as the "label"; _step() then reads the real class
        # out of *_labels_t. This must match _step()'s own condition exactly —
        # gating on use_location alone silently fed class indices while _step()
        # treated them as row indices (AUM-on/location-off), scrambling the
        # class↔image mapping and collapsing validation accuracy to chance.
        if self._index_batches:
            train_dali_labels = list(range(keep))
            valid_dali_labels = list(range(len(self.data.valid_files)))
        else:
            train_dali_labels = self.data.train_labels[:keep]
            valid_dali_labels = self.data.valid_labels

        # Shard pack: per-split index files, and the id → label/row map _step() uses.
        wds_train = wds_valid = wds_test = None
        self._wds_map = {}
        if getattr(self.data, "pack_dir", None) is not None:
            wds_train = self._wds_index("train", self.data.train_ids[:keep],
                                        train_dali_labels, shuffle_seed=int(cfg.get("seed", 42)))
            wds_valid = self._wds_index("valid", self.data.valid_ids, valid_dali_labels)
            if self.data.test_files:
                wds_test = self._wds_index(
                    "test", self.data.test_ids,
                    list(range(len(self.data.test_files))) if self._index_batches
                    else self.data.test_labels)

        prefetch = max(1, int(cfg.get("prefetch_queue", 2)))
        use_mmap = bool(cfg.get("use_mmap", False))
        cpu_decode = bool(cfg.get("dali_cpu_decode", True))
        # DALI defaults to seed=-1, i.e. a fresh random seed per process: without
        # this, shuffle order and every TrivialAugment draw differ between runs no
        # matter what seed_everything() was given. That silently breaks the one
        # thing --split-seed exists for — holding the evaluation set fixed and
        # varying ONLY initialisation, to measure run-to-run variance. Each rank
        # gets its own offset so the shards don't augment in lockstep.
        dali_seed = int(cfg.get("seed", 42)) + 1000 * self.global_rank
        try:
            pipe = create_dali_pipeline(
                batch_size=batch, num_threads=cfg["num_workers"],
                device_id=self.local_rank, shard_id=self.global_rank,
                num_shards=world, file_root=self.data.imagepath,
                files=train_files, labels=train_dali_labels, wds=wds_train,
                crop=sz, size=sz, dali_cpu=False, cpu_decode=cpu_decode,
                is_training=True, use_mmap=use_mmap, seed=dali_seed,
                scale_jitter=float(cfg.get("aug_scale_jitter", 1.0)),
                random_crop=bool(cfg.get("aug_random_crop", False)),
                prefetch_queue_depth=prefetch,
            )
            self.train_loader = DALIClassificationIterator(pipe, reader_name="Reader",
                                                           last_batch_policy=LastBatchPolicy.DROP,
                                                           auto_reset=True)
        except Exception as exc:
            self._log(f"ERROR building train DALI pipeline: {exc}")
            raise

        try:
            pipe = create_dali_pipeline(
                batch_size=batch, num_threads=cfg["num_workers"],
                device_id=self.local_rank, shard_id=self.global_rank,
                num_shards=world, file_root=self.data.imagepath,
                files=self.data.valid_files, labels=valid_dali_labels, wds=wds_valid,
                crop=sz, size=sz, dali_cpu=False, cpu_decode=cpu_decode,
                is_training=False, use_mmap=use_mmap, seed=dali_seed,
                prefetch_queue_depth=prefetch,
            )
            # PARTIAL, not FILL. The reader pads the final batch (pad_last_batch=True
            # equalises shard sizes so DDP ranks stay in step), and FILL hands those
            # padded duplicates to the iterator, which counts them in the metrics —
            # so val_Accuracy was computed over a handful of samples scored twice,
            # once per rank. PARTIAL trims them and yields a short final batch.
            self.val_loader = DALIClassificationIterator(pipe, reader_name="Reader",
                                                         last_batch_policy=LastBatchPolicy.PARTIAL,
                                                         auto_reset=True)
        except Exception as exc:
            self._log(f"ERROR building val DALI pipeline: {exc}")
            raise

        # Held-out test pipeline (--test-split). Built on rank 0 ONLY with
        # num_shards=1 so post-training evaluation scores 100% of the held-out
        # test set (not 1/world under DDP) and never enters the Trainer.
        self.test_loader = None
        if getattr(self.data, "test_files", None) and self.global_rank == 0:
            test_dali_labels = (list(range(len(self.data.test_files)))
                                if self._index_batches else self.data.test_labels)
            try:
                pipe = create_dali_pipeline(
                    batch_size=batch, num_threads=cfg["num_workers"],
                    device_id=self.local_rank, shard_id=0,
                    num_shards=1, file_root=self.data.imagepath,
                    files=self.data.test_files, labels=test_dali_labels, wds=wds_test,
                    crop=sz, size=sz, dali_cpu=False, cpu_decode=cpu_decode,
                    is_training=False, use_mmap=use_mmap, seed=dali_seed,
                    prefetch_queue_depth=prefetch,
                )
                self.test_loader = DALIClassificationIterator(
                    pipe, reader_name="Reader",
                    last_batch_policy=LastBatchPolicy.PARTIAL, auto_reset=True)
            except Exception as exc:
                self._log(f"ERROR building test DALI pipeline: {exc}")
                raise

        n_train = keep // (batch * world)
        n_val   = len(self.data.valid_files)
        self._log(f"ready — {n_train} train batches/rank, {n_val} val files, "
                  f"device {self.local_rank}")

    def on_validation_model_eval(self):
        # Gradient checkpointing holds all block inputs live during no_grad forward
        # passes, preventing layer-by-layer freeing and causing a large memory spike.
        # Disable it for validation; no_grad already prevents grad computation.
        super().on_validation_model_eval()
        if self.config.get("grad_checkpoint", True):
            self.model.set_grad_checkpointing(False)

    def on_validation_model_train(self):
        # Called by Lightning to restore train mode after validation.
        # Must set model back to train() ourselves since we overrode this hook.
        self.train()
        if self.config.get("grad_checkpoint", True):
            self.model.set_grad_checkpointing(True)

    def on_validation_epoch_start(self):
        # Free gradient buffers before validation (set_to_none releases the memory
        # rather than just zeroing it; they'll be re-created at the next backward).
        # Do NOT call empty_cache() here — returning the allocator cache to CUDA
        # then re-requesting it next epoch causes fragmentation-driven growth.
        opt = self.optimizers()
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        # Start fresh so _cal_* holds only this (most recent) epoch's logits,
        # used to fit the calibration temperature after training.
        self._cal_logits = []
        self._cal_targets = []

    def on_train_epoch_end(self):
        tr_res = self.train_metrics.compute()
        self.log_dict(tr_res, prog_bar=True, logger=True, sync_dist=True)
        self.train_metrics.reset()
        if self.hierarchical:
            if hasattr(self, "train_metrics_genus"):
                self.log_dict(self.train_metrics_genus.compute(), logger=True, sync_dist=True)
                self.train_metrics_genus.reset()
            if hasattr(self, "train_metrics_family"):
                self.log_dict(self.train_metrics_family.compute(), logger=True, sync_dist=True)
                self.train_metrics_family.reset()
        # Print plain-text epoch summary HERE (after compute/log_dict) rather than
        # in Callback.on_train_epoch_end, which Lightning runs *before* the module
        # hook — causing callback_metrics to hold the previous epoch's accuracy.
        if not sys.stdout.isatty() and self.trainer.is_global_zero:
            m = self.trainer.callback_metrics
            parts = [f"epoch {self.current_epoch} train complete"]
            if "train_loss_epoch" in m:
                parts.append(f"loss={float(m['train_loss_epoch']):.4f}")
            if "train_Accuracy" in tr_res:
                parts.append(f"acc={float(tr_res['train_Accuracy']):.3f}")
            print("  " + "  ".join(parts), flush=True)

    def on_validation_epoch_end(self):
        val_res = self.valid_metrics.compute()
        self.log_dict(val_res, prog_bar=True, logger=True, sync_dist=True)
        self.valid_metrics.reset()
        if self.hierarchical:
            if hasattr(self, "valid_metrics_genus"):
                self.log_dict(self.valid_metrics_genus.compute(), prog_bar=True, logger=True, sync_dist=True)
                self.valid_metrics_genus.reset()
            if hasattr(self, "valid_metrics_family"):
                self.log_dict(self.valid_metrics_family.compute(), logger=True, sync_dist=True)
                self.valid_metrics_family.reset()
        if not sys.stdout.isatty() and self.trainer.is_global_zero:
            m = self.trainer.callback_metrics
            parts = [f"epoch {self.current_epoch} val complete"]
            if "valid_loss" in m:
                parts.append(f"val_loss={float(m['valid_loss']):.4f}")
            if "val_Accuracy" in val_res:
                parts.append(f"val_acc={float(val_res['val_Accuracy']):.4f}")
            if "val_Top5" in val_res:
                parts.append(f"val_top5={float(val_res['val_Top5']):.4f}")
            print("  " + "  ".join(parts), flush=True)

    def train_dataloader(self): return self.train_loader
    def val_dataloader(self):   return self.val_loader

    def forward(self, x): return self.model(x)

    def configure_optimizers(self):
        wd = float(self.config.get("weight_decay", 0.01))
        min_lr = float(self.config.get("min_lr", 1e-6))
        head_mult = float(self.config.get("head_lr_mult", 3.0))

        def _is_head(name: str) -> bool:
            parts = name.split(".")
            return any(p == "head" or p.startswith(("head_", "geo_mlp")) for p in parts)

        def _is_embed(name: str) -> bool:
            return any(k in name for k in ("patch_embed", "pos_embed", "cls_token", "reg_token", "mask_token"))

        if self.stage == 1:
            # Linear-probe warm-up: plain AdamW with standard beta2=0.999 and weight decay
            # on 2D weights so rare species aren't forgotten between sightings.
            decay, no_decay = [], []
            for _n, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                (decay if p.ndim >= 2 else no_decay).append(p)
            groups = []
            if decay:
                groups.append({"params": decay, "lr": self.lr, "weight_decay": wd})
            if no_decay:
                groups.append({"params": no_decay, "lr": self.lr, "weight_decay": 0.0})
            self.optimizer = torch.optim.AdamW(groups, lr=self.lr, betas=(0.9, 0.999))
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, self.t_max), eta_min=min_lr)
            return {"optimizer": self.optimizer, "lr_scheduler": self.scheduler}

        # Stage 2+: Muon (AdaMuon + Nesterov) on 2D backbone blocks, AdamW fallback
        # (betas=(0.9, 0.999), synced LR decay) on embeddings, norms, biases, and
        # classification heads (with higher LR multiplier on heads).
        # Optional ViT layer-wise LR decay (--layer-decay < 1.0) keeps early
        # low-level blocks gentler while top blocks adapt faster.
        layer_decay = float(self.config.get("layer_decay", 1.0))
        num_blocks = 0
        if 0.0 < layer_decay < 1.0:
            for n, p in self.model.named_parameters():
                if not p.requires_grad or _is_head(n):
                    continue
                m_blk = re.search(r"(?:^|\.)blocks\.(\d+)\.", n)
                if m_blk:
                    num_blocks = max(num_blocks, int(m_blk.group(1)) + 1)

        def _bb_layer_scale(name: str) -> float:
            if not (0.0 < layer_decay < 1.0) or num_blocks == 0:
                return 1.0
            if _is_embed(name):
                lid = 0
            else:
                m_blk = re.search(r"(?:^|\.)blocks\.(\d+)\.", name)
                lid = (int(m_blk.group(1)) + 1) if m_blk else (num_blocks + 1)
            return layer_decay ** (num_blocks + 1 - lid)

        # Bucket parameters by (kind, lr_scale) so layer_decay=1.0 produces the
        # exact minimal 5 groups while layer_decay<1.0 assigns per-block scales.
        buckets: dict[tuple[str, float], list[torch.nn.Parameter]] = {}
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if _is_head(n):
                key = ("hd_decay" if p.ndim >= 2 else "hd_nod", head_mult)
            elif p.ndim >= 2 and not _is_embed(n):
                key = ("bb_muon", _bb_layer_scale(n))
            elif p.ndim >= 2:
                key = ("bb_adamw_decay", _bb_layer_scale(n))
            else:
                key = ("bb_adamw_nod", _bb_layer_scale(n))
            buckets.setdefault(key, []).append(p)

        groups = []
        for (kind, scale), params in buckets.items():
            glr = self.lr * scale
            if kind == "bb_muon":
                groups.append({"params": params, "lr": glr, "weight_decay": wd, "use_fallback": False})
            elif kind in ("bb_adamw_decay", "hd_decay"):
                groups.append({"params": params, "lr": glr, "adamw_lr": glr,
                               "weight_decay": wd, "use_fallback": True, "betas": (0.9, 0.999)})
            else:
                groups.append({"params": params, "lr": glr, "adamw_lr": glr,
                               "weight_decay": 0.0, "use_fallback": True, "betas": (0.9, 0.999)})

        self.optimizer = _MuonSyncLR(
            groups,
            lr=self.lr,
            weight_decay=wd,
            momentum=0.9,
            nesterov=True,
            algo="adamuon",
            betas=(0.9, 0.95),
        )

        # Step-wise linear warmup + step-wise cosine decay (interval="step").
        # Avoids the abrupt 3.3x epoch-1 LR jump of epoch-level LinearLR warmup
        # that caused a reproducible Stage-2 Epoch 1 validation dip.
        accum = max(1, int(getattr(self.trainer, "accumulate_grad_batches", 1)))
        if getattr(self, "train_loader", None) is not None and len(self.train_loader) > 0:
            steps_per_epoch = max(1, math.ceil(len(self.train_loader) / accum))
        else:
            est = int(getattr(self.trainer, "estimated_stepping_batches", 0) or 0)
            steps_per_epoch = max(1, est // max(1, self.t_max))
        total_steps = max(1, steps_per_epoch * max(1, self.t_max))
        warmup_ep = float(self.config.get("warmup_epochs", 1.0))
        warmup_steps = (
            int(round(warmup_ep * steps_per_epoch))
            if (warmup_ep > 0.0 and self.t_max >= 5 and warmup_ep < self.t_max)
            else 0
        )
        start_factor = 0.05
        min_factor = min(1.0, min_lr / max(self.lr, 1e-12))

        def _lr_mult(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                frac = step / max(1, warmup_steps)
                return start_factor + (1.0 - start_factor) * frac
            decay_steps = max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
            cos_val = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_factor + (1.0 - min_factor) * cos_val

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=_lr_mult)
        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {"scheduler": self.scheduler, "interval": "step", "frequency": 1},
        }

    def set_stage2(self, lr, t_max):
        self.stage = 2
        self.lr    = lr
        self.t_max = t_max

    def _step(self, batch, split: str = "train"):
        image = batch[0]["data"]
        if split == "train" and self.stage >= 2 and self._newsprint_aug is not None:
            image = self._newsprint_aug(image)
        raw   = batch[0]["label"].squeeze(-1).long()
        idx   = None
        lut = getattr(self, "_wds_map", {}).get(split)
        if lut is not None:
            # Shard pack: DALI returns each sample's manifest id; translate it to
            # what the file reader would have returned (class label or row index).
            if lut.device != raw.device:
                lut = self._wds_map[split] = lut.to(raw.device)
            raw = lut[raw]
        if self._index_batches:
            # Buffers are named <split>_labels_t / <split>_coords_t. The coords
            # lookup stays behind use_location: those buffers are only registered
            # when geo fusion is on.
            target = getattr(self, f"{split}_labels_t")[raw]
            idx    = raw                       # the specimen's row in train_files
            geo    = (getattr(self, f"{split}_coords_t")[raw]
                      if self.use_location else None)
        else:
            target = raw
            geo    = None
        outputs = self.model(image, geo) if geo is not None else self.model(image)
        if self.hierarchical:
            loss = self._hierarchical_loss(outputs, target)
        else:
            loss = self.criterion(outputs, target)
        return loss, outputs, target, idx

    @torch.no_grad()
    def _accumulate_aum(self, outputs, target, idx):
        """Area Under the Margin (Pleiss et al. 2020) — a MISLABEL detector.

            margin = logit[assigned label] - max(logit over every other class)

        Purely observational. Detached, no gradient, no term in the loss: the run
        is bit-for-bit what it would have been without this.

        The idea: a correctly-labelled specimen is *supported* by every other
        specimen of its class, so its margin goes positive early and stays there.
        A MISLABELLED specimen is fought by all of them — the only way the network
        can fit it is to memorise it individually, which happens late. Its margin
        therefore sits low or negative for many epochs first. Averaging the margin
        over training separates the two; the final epoch does not, because by then
        memorisation has won and train accuracy is 100% (every specimen, right or
        wrong, is confidently "correct"). That is exactly why the mismatch flag in
        predictions.csv finds no mis-IDs among training specimens, and why this is
        measured across epochs rather than at the end.
        """
        logits = outputs["species"] if isinstance(outputs, dict) else outputs
        logits = logits.detach().float()
        tgt = target.view(-1, 1)
        assigned = logits.gather(1, tgt).squeeze(1)
        # Largest logit among the OTHER classes (mask the assigned one out).
        other = logits.scatter(1, tgt, float("-inf")).max(dim=1).values
        self._aum_sum.index_add_(0, idx, assigned - other)
        self._aum_n.index_add_(0, idx, torch.ones_like(idx))

    def training_step(self, batch, batch_idx):
        try:
            loss, outputs, target, idx = self._step(batch, split="train")
        except Exception as exc:
            self._log(f"ERROR in training_step epoch {self.current_epoch} "
                      f"batch {batch_idx}: {exc}")
            raise
        if self.aum and getattr(self, "_aum_active", True) and idx is not None:
            self._accumulate_aum(outputs, target, idx)
        if self.hierarchical:
            self._update_hierarchical_metrics(outputs, target,
                self.train_metrics,
                getattr(self, "train_metrics_genus", None),
                getattr(self, "train_metrics_family", None))
        else:
            self.train_metrics.update(outputs, target)
        self.log("train_loss_step", loss, on_step=True, on_epoch=False, prog_bar=True,
                 logger=True, sync_dist=False)
        self.log("train_loss_epoch", loss, on_step=False, on_epoch=True, prog_bar=False,
                 logger=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        try:
            loss, outputs, target, _idx = self._step(batch, split="valid")
        except Exception as exc:
            self._log(f"ERROR in validation_step epoch {self.current_epoch} "
                      f"batch {batch_idx}: {exc}")
            raise
        if self.hierarchical:
            self._update_hierarchical_metrics(outputs, target,
                self.valid_metrics,
                getattr(self, "valid_metrics_genus", None),
                getattr(self, "valid_metrics_family", None))
        else:
            self.valid_metrics.update(outputs, target)
        self.log("valid_loss", loss, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

    @torch.no_grad()
    def collect_val_logits(self, split: str = "valid") -> int:
        """Re-run a split with the CURRENT weights, refilling _cal_*.

        Needed because the logits stashed during training belong to whichever
        epoch happened to run last, and early stopping guarantees that is not the
        epoch whose weights got selected — patience 2 means it is typically two
        epochs past the peak. Fitting a temperature on one model and stamping it
        into another is exactly the mismatch this avoids: T is refitted against
        each checkpoint's own weights before it is embedded.

        Runs the DALI val pipeline directly rather than trainer.validate() so it
        stays out of Lightning's logging (no phantom metric points after the run)
        and involves no collectives, which is what makes it safe to call on rank 0
        alone. Returns the number of samples seen.

        split="test" runs the held-out set instead (--test-split). Nothing during
        training ever touches that loader, which is the entire point of it.
        """
        loader = {"valid": lambda: self.val_loader,
                  "test":  lambda: getattr(self, "test_loader", None)}[split]()
        if loader is None:
            return 0
        self._cal_logits = []
        self._cal_targets = []
        was_training = self.training
        self.eval()
        if self.config.get("grad_checkpoint", True):
            try:
                self.model.set_grad_checkpointing(False)
            except Exception:
                pass
        n = 0
        use_bf16 = (self.device.type == "cuda"
                    and "bf16" in str(self.config.get("precision", "bf16-mixed")))
        try:
            for batch in loader:
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _loss, outputs, target, _idx = self._step(batch, split=split)
                else:
                    _loss, outputs, target, _idx = self._step(batch, split=split)
                logits = outputs["species"] if isinstance(outputs, dict) else outputs
                self._cal_logits.append(logits.detach().float().cpu())
                self._cal_targets.append(target.detach().cpu())
                n += int(target.numel())
        finally:
            if self.config.get("grad_checkpoint", True):
                try:
                    self.model.set_grad_checkpointing(True)
                except Exception:
                    pass
            if was_training:
                self.train()
        return n

    def fit_temperature(self, max_iter: int = 100) -> float:
        """Fit a single softmax temperature on the logits currently in _cal_*
        (temperature scaling, Guo et al. 2017).

        Those logits come from collect_val_logits(), which re-runs validation
        under a specific checkpoint's weights — so the T returned belongs to that
        checkpoint, not to whichever epoch happened to finish the run.

        Minimises validation NLL over a scalar T, applied as softmax(logits / T).
        T > 1 means the raw model was over-confident and probabilities get
        softened; the argmax (and therefore accuracy) is unchanged. Returns 1.0
        if no validation logits were collected. Runs on whatever logits this
        rank saw — a subset under DDP, which is plenty for a single scalar.
        """
        if not self._cal_logits:
            return 1.0
        logits  = torch.cat(self._cal_logits).double()
        targets = torch.cat(self._cal_targets).long()
        if logits.numel() == 0:
            return 1.0

        log_T = torch.zeros(1, dtype=torch.double, requires_grad=True)  # T = exp(log_T) > 0
        nll   = nn.CrossEntropyLoss()
        opt   = torch.optim.LBFGS([log_T], lr=0.05, max_iter=max_iter)

        def closure():
            opt.zero_grad()
            loss = nll(logits / log_T.exp(), targets)
            loss.backward()
            return loss

        try:
            opt.step(closure)
            T = float(log_T.detach().exp().item())
        except Exception as exc:
            print(f"  Temperature fit failed ({exc}); falling back to T=1.0")
            return 1.0
        # Guard against degenerate fits; keep within a sane range.
        if not (0.05 < T < 100.0):
            print(f"  Temperature fit out of range (T={T:.3f}); falling back to T=1.0")
            return 1.0
        return T


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _score_logits(logits: torch.Tensor, targets: torch.Tensor,
                  temperature: float = 1.0) -> dict:
    """Top-1 / top-5 / mean confidence for a finished set of logits."""
    if logits.numel() == 0:
        return {}
    k = min(5, logits.shape[1])
    top1 = (logits.argmax(1) == targets).float().mean().item()
    out = {"n": int(targets.numel()), "top1": top1}
    if k > 1:
        topk = logits.topk(k, dim=1).indices
        out[f"top{k}"] = (topk == targets.view(-1, 1)).any(1).float().mean().item()
    probs = torch.softmax(logits / max(temperature, 1e-6), dim=1)
    out["mean_confidence"] = probs.max(1).values.mean().item()
    return out


class _TextProgressCallback(pl.Callback):
    """Plain newline-terminated batch progress for pipe / webui output (no tqdm).

    Epoch-complete summaries are printed in LitHerbarium.on_train_epoch_end /
    on_validation_epoch_end after metrics are computed (Lightning invokes
    Callback epoch-end hooks before module hooks, so reading callback_metrics
    here would print the previous epoch's accuracy).
    """

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        n = trainer.num_training_batches
        interval = max(1, n // 10)          # ~10% progress updates
        if (batch_idx + 1) % interval == 0 or batch_idx + 1 == n:
            pct = 100 * (batch_idx + 1) // n
            try:
                loss = float(outputs["loss"] if isinstance(outputs, dict) else outputs)
                print(f"  train  epoch {trainer.current_epoch}  "
                      f"{pct:3d}%  loss={loss:.4f}", flush=True)
            except Exception:
                print(f"  train  epoch {trainer.current_epoch}  {pct:3d}%", flush=True)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx,
                                dataloader_idx=0):
        if not trainer.is_global_zero:
            return
        n = trainer.num_val_batches[0] if trainer.num_val_batches else 0
        interval = max(1, n // 5) if n else 1   # fewer val updates
        if (batch_idx + 1) % interval == 0 or batch_idx + 1 == n:
            pct = 100 * (batch_idx + 1) // n if n else 0
            print(f"  val    epoch {trainer.current_epoch}  {pct:3d}%", flush=True)


class _StopFileCallback(pl.Callback):
    """Graceful early stop via a sentinel file (<output_dir>/STOP).

    Touching <output_dir>/STOP ends the current stage cleanly after the next
    validation epoch instead of killing the process mid-run, so post-training
    temperature calibration, held-out test scoring and wandb.finish() still run.
    Broadcasts across DDP ranks so every rank stops on the same epoch.
    """

    def __init__(self, stop_file: Path):
        self.stop_file = Path(stop_file)

    def on_validation_epoch_end(self, trainer, pl_module):
        found = self.stop_file.exists() if trainer.is_global_zero else False
        if trainer.world_size > 1:
            found = bool(trainer.strategy.broadcast(found, src=0))
        if found:
            trainer.should_stop = True
            if trainer.is_global_zero:
                print(f"  STOP sentinel detected ({self.stop_file}); "
                      f"finishing cleanly after epoch {trainer.current_epoch}.",
                      flush=True)

    def on_fit_end(self, trainer, pl_module):
        if trainer.is_global_zero and self.stop_file.exists():
            try:
                self.stop_file.unlink()
            except OSError:
                pass


def build_trainer(config: dict, output_dir: Path, logger, callbacks: list,
                  epochs: int, num_gpus: int) -> Trainer:
    # When launched via torchrun each rank is an independent process that
    # initialises its own CUDA context cleanly — no fork-inherited state,
    # no shared DALI CUDA handles, no stdout pipe contention.
    # torch.compile is disabled for multi-GPU (no AccumulateGrad stream mismatch).
    # Hierarchical heads with weight <= 0 are omitted at model construction, so
    # every active parameter receives gradients and find_unused_parameters=False
    # avoids an extra autograd-graph traversal on every iteration.
    if num_gpus > 1:
        strategy = DDPStrategy(find_unused_parameters=False)
    else:
        strategy = "auto"
    callbacks = list(callbacks) + [_StopFileCallback(output_dir / "STOP")]
    # Disable tqdm when stdout is not a TTY (e.g. webui subprocess pipe).
    # tqdm writes \r-terminated lines; pipe readers split on \n so updates
    # never arrive.  Use our _TextProgressCallback for plain-text progress.
    enable_pb = sys.stdout.isatty()
    if not enable_pb:
        callbacks.append(_TextProgressCallback())
    return Trainer(
        max_epochs=epochs,
        accelerator="gpu",
        devices=num_gpus,
        strategy=strategy,
        accumulate_grad_batches=max(1, config.get("accum", 2)),
        precision=config.get("precision", "bf16-mixed"),
        gradient_clip_val=config.get("gradient_clip_val", 1.0),
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=5,
        num_sanity_val_steps=0,
        enable_progress_bar=enable_pb,
        default_root_dir=str(output_dir),
    )


def _align_compile_prefix(live: dict, state_dict: dict) -> dict:
    """Reconcile the `_orig_mod.` prefix torch.compile inserts into key names.

    Handles both whole-model compilation (`model._orig_mod.*`) and submodule
    backbone compilation (`model.backbone._orig_mod.*` / `model.model._orig_mod.*`)
    by matching every checkpoint key to its canonical (uncompiled) name in `live`.
    """
    if not any("._orig_mod." in k for k in state_dict) and not any("._orig_mod." in k for k in live):
        return state_dict
    live_canon = {k.replace("._orig_mod.", "."): k for k in live}
    out = {}
    renamed = 0
    for k, v in state_dict.items():
        canon = k.replace("._orig_mod.", ".")
        target = live_canon.get(canon, canon)
        if target != k:
            renamed += 1
        out[target] = v
    if renamed:
        print(f"  aligned {renamed} state_dict keys for torch.compile (_orig_mod.)")
    return out


def _align_backbone_prefix(live: dict, state_dict: dict) -> dict:
    """Rename a checkpoint's backbone keys to the container the live model uses.

    The backbone lives under `model.model.` in a flat model without location
    and under `model.backbone.` in a hierarchical or location model (either may
    carry torch.compile's `_orig_mod.`). Starting one kind of run from the other
    kind's checkpoint (--init-from: a flat all-families model into a
    hierarchical order model) otherwise matches no backbone key at all. Only
    for --init-from, after the heads are dropped: a flat model's classifier is
    `model.model.head`, which must not land in the backbone.
    """
    pat = re.compile(r"^model\.(?:_orig_mod\.)?(model|backbone)\.(?:_orig_mod\.)?")
    want = next((m.group(1) for m in map(pat.match, live) if m), None)
    have = next((m.group(1) for m in map(pat.match, state_dict) if m), None)
    if want is None or have is None or want == have:
        return state_dict
    print(f"  checkpoint backbone is under model.{have}., this model's under model.{want}.: renaming")
    return {pat.sub(f"model.{want}.", k): v for k, v in state_dict.items()}


def _load_compatible_state_dict(module, state_dict: dict) -> None:
    """load_state_dict(..., strict=False), but also drop any key whose shape
    doesn't match the live module.

    strict=False only forgives keys that are missing/unexpected by NAME — a
    key present in both dicts with a mismatched shape still raises. That bites
    every cross-run resume (--resume --reset-optimizer) once the dataset size
    or class count differs from the checkpoint's run: train_labels_t/
    valid_labels_t are per-example label lookups sized to THIS run's
    train/valid split, train_coords_t/valid_coords_t (when use_location) are
    the matching per-example coordinates, and criterion.weight is the
    per-class loss weighting vector — none of them are transferable learned
    weights, they're just data-shaped buffers that happen to live in
    state_dict. Filtering by shape here is also the semantically right call:
    the freshly-constructed buffers from the current data are exactly what
    should be used, not stale ones from a different dataset.
    """
    live = module.state_dict()
    state_dict = _align_compile_prefix(live, state_dict)
    compatible = {}
    shape_skipped = set()
    for k, v in state_dict.items():
        if k in live and live[k].shape != v.shape:
            print(f"  skipping {k}: checkpoint shape {tuple(v.shape)} != "
                  f"current shape {tuple(live[k].shape)}")
            shape_skipped.add(k)
            continue
        compatible[k] = v
    result = module.load_state_dict(compatible, strict=False)

    # strict=False is silent by design, and that silence is dangerous here: if the
    # names don't line up (the classic case is a checkpoint written by an
    # uncompiled run being loaded into a compiled one, or vice versa — every
    # backbone key gains or loses an `_orig_mod.`), NOTHING loads and the run
    # continues from pretrained init while the log still says "loading weights
    # from <ckpt>". _align_compile_prefix above fixes the known case; this counts
    # what actually landed so an unknown one can't pass unnoticed.
    # Shape-skipped keys are excluded from the denominator: dropping the head
    # because the class count changed is intended, and must not count against
    # the guard. What is left measures purely whether the NAMES line up.
    weight_keys  = [k for k in live if k.startswith("model.") and k not in shape_skipped]
    loaded_keys  = [k for k in weight_keys if k in compatible]
    missing      = [k for k in getattr(result, "missing_keys", [])
                    if k.startswith("model.") and k not in shape_skipped]
    unexpected   = list(getattr(result, "unexpected_keys", []))
    frac = len(loaded_keys) / max(len(weight_keys), 1)
    print(f"  loaded {len(loaded_keys)}/{len(weight_keys)} model tensors "
          f"({frac:.0%}) from checkpoint"
          + (f", {len(shape_skipped)} skipped on shape" if shape_skipped else ""))
    if missing:
        head = ", ".join(missing[:5])
        print(f"  [warn] {len(missing)} model tensors NOT in the checkpoint: {head}"
              + (" ..." if len(missing) > 5 else ""))
    if unexpected:
        print(f"  [warn] {len(unexpected)} checkpoint tensors had no home in this model "
              f"(first: {unexpected[0]})")
    if weight_keys and frac < 0.5:
        raise RuntimeError(
            f"Refusing to continue: only {len(loaded_keys)} of {len(weight_keys)} model "
            f"tensors matched the checkpoint ({frac:.0%}). The weights did not load — "
            f"training would silently restart from the pretrained initialisation. "
            f"Check that the checkpoint matches --model / --hierarchical / --use-location.")


def _fit(trainer: Trainer, lit, **kwargs) -> None:
    """trainer.fit with a decode failure translated into something actionable.

    The pre-flight scan catches failed downloads, but it is a header check, so
    corruption in the middle of a well-formed file still reaches the decoder —
    and DALI's abort message names the pipeline, never the file. Point at the
    one tool that can find it.
    """
    try:
        trainer.fit(lit, **kwargs)
    except RuntimeError as exc:
        text = str(exc)
        if "nvImageCodec" not in text and "decoders.image" not in text:
            raise
        raise RuntimeError(
            "DALI aborted: an image could not be decoded. The pre-flight header "
            "check passed for every file, so this is corruption inside an "
            "otherwise well-formed image rather than a failed download (or the "
            "check was disabled with --no-image-check).\n"
            "Find it with a full decode pass — this stops at the first bad file "
            "and names it in the traceback:\n"
            "  python -c \"import sys, glob; from PIL import Image; "
            "Image.MAX_IMAGE_PIXELS = None; "
            "[Image.open(f).load() for f in sorted(glob.glob(sys.argv[1] + '/*'))]\" "
            "<image_dir>\n"
            "Then set hasfile=False for it in specsin.csv, or re-download it."
        ) from exc


def train(config: dict):
    import os as _os
    local_rank = int(_os.environ.get("LOCAL_RANK", 0))
    print(f"[rank LOCAL={local_rank}] train() starting — "
          f"GPUs={config.get('num_gpus')}, "
          f"batch={config.get('batch_size')}, "
          f"model={config.get('model_name')}", flush=True)

    seed_everything(config["seed"])
    torch.set_float32_matmul_precision("medium")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse sources
    sources = []
    for src in config["sources"]:
        specsin, img_dir = src.split(":", 1)
        sources.append((Path(specsin), Path(img_dir)))

    print("Loading data...")
    data = HerbariumData(
        sources=sources,
        label_level=config.get("label_level", "species"),
        hierarchical=config.get("hierarchical", False),
        sparse_threshold=config.get("sparse_threshold", 5),
        train_val_split=config.get("train_val_split", 0.2),
        seed=config["seed"],
        split_seed=config.get("split_seed"),
        max_per_class=config.get("max_per_class", 0),
        class_weight_beta=config.get("class_weight_beta", 0.0),
        check_images=config.get("check_images", True),
        test_split=config.get("test_split", 0.0),
        split_from=_load_split(config.get("split_from")),
        exclude_low_material=config.get("exclude_low_material", False),
    )
    config["num_classes"] = data.num_classes
    if data.pack_dir is not None:
        need = int(config.get("image_sz", 0) or 0)
        packed = int(data.pack_info.get("max_side", 0) or 0)
        if packed and need > packed:
            print(f"  [warn] the pack stores sheets at {packed} px but training asks for {need} px: "
                  f"they will be upscaled. Re-pack with pack_shards.py --max-side {need} or more.")

    # Sidecars — rank 0 only so DDP worker processes never race on disk writes.
    nameslist_path = output_dir / "nameslist.json"
    excluded_path = output_dir / "excluded_species.json"
    if local_rank == 0:
        # Sidecar listing every file dropped as unusable, so a bad download can be
        # re-fetched (or marked hasfile=False) instead of being rediscovered by the
        # next run. Written only when there is something to report.
        if getattr(data, "bad_images", None):
            bad_path = output_dir / "unreadable_images.json"
            bad_path.write_text(json.dumps(
                {Path(k).name: v for k, v in sorted(data.bad_images.items())}, indent=2))
            print(f"Saved unreadable-image list ({len(data.bad_images)}) → {bad_path}")

        # Save nameslist for the identify step
        if data.hierarchical:
            nameslist_data = {"species": data.nameslist,
                              "genus": data.genus_nameslist,
                              "family": data.family_nameslist}
        else:
            nameslist_data = data.nameslist
        nameslist_path.write_text(json.dumps(nameslist_data, indent=2))
        print(f"Saved nameslist ({data.num_classes} classes) → {nameslist_path}")

        # Sidecar: taxa present in the data but dropped by the sparse filter. Lets
        # the identify step / UI tell the end user which species the model can't
        # predict (same info is embedded in each checkpoint too).
        excluded_path.write_text(json.dumps({
            "rank": getattr(data, "excluded_rank", "species"),
            "threshold": config.get("sparse_threshold", 5),
            "taxa": getattr(data, "excluded_species", {}),
        }, indent=2))
        print(f"Saved excluded list ({len(getattr(data, 'excluded_species', {}))} "
              f"taxa below threshold) → {excluded_path}")

    # Raise soft open-file limit so large WebDataset shard packs (hundreds of .tar
    # files per DALI pipeline) never hit EMFILE ("Too many open files").
    try:
        import resource
        soft_fd, hard_fd = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_fd = min(65536, hard_fd) if hard_fd > 0 else 65536
        if soft_fd < target_fd:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target_fd, hard_fd))
    except Exception:
        pass

    # Build model (skip redundant HF download when explicit --init-from or --resume overwrites backbone)
    _want_pretrained = config.get("pretrained", True) and not (
        config.get("resume") or (config.get("init_from") and not config.get("init_from_auto"))
    )
    print(f"Building model: {config['model_name']} (pretrained={_want_pretrained})")
    geo_dim = config.get("geo_dim", 0) if config.get("use_location", False) else 0
    if data.hierarchical:
        # Omit auxiliary heads whose loss weight is 0 (or <2 classes) so DDP has
        # no unused parameters and needs no find_unused_parameters traversal.
        use_genus_head  = data.num_genus  if (data.num_genus  >= 2 and config.get("genus_weight", 0.5) > 0) else 0
        use_family_head = data.num_family if (data.num_family >= 2 and config.get("family_weight", 0.0) > 0) else 0
        model = TimmModelHierarchical(
            config["model_name"],
            num_species=data.num_classes,
            num_genus=use_genus_head,
            num_family=use_family_head,
            pretrained=_want_pretrained,
            geo_dim=geo_dim,
            img_size=config.get("image_sz", 0),
        )
    else:
        model = TimmModel(config["model_name"], num_classes=data.num_classes,
                          pretrained=_want_pretrained,
                          geo_dim=geo_dim,
                          img_size=config.get("image_sz", 0))
    # Gradient checkpointing trades ~30% compute for activation memory.
    # Required on 24 GB cards (3090) at ViT-L 640px batch=4. On A100s with
    # plenty of VRAM headroom, disabling it gives back the compute and lifts
    # GPU utilisation. Default on for safety; webui passes NO_GRAD_CKPT=1
    # / --no-grad-checkpoint to opt out.
    if config.get("grad_checkpoint", True) and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
        print("Gradient checkpointing: enabled")
    else:
        print("Gradient checkpointing: disabled")
    num_gpus = config.get("num_gpus", 1)
    if config.get("compile_model", True):
        if num_gpus == 1:
            model = torch.compile(model)
            if local_rank == 0:
                print("torch.compile: enabled (single-GPU)")
        elif hasattr(model, "backbone"):
            model.backbone = torch.compile(model.backbone)
            if local_rank == 0:
                print("torch.compile: enabled on backbone (multi-GPU DDP)")
        elif hasattr(model, "model"):
            model.model = torch.compile(model.model)
            if local_rank == 0:
                print("torch.compile: enabled on backbone (multi-GPU DDP)")

    # Logger — rank 0 only so DDP workers never spawn duplicate WandB runs or
    # race on wandb_run_id.txt / wandb_step_offset.txt.
    use_wandb = bool(config.get("wandb_project") and not config.get("no_wandb", False))
    wandb_id_file     = output_dir / "wandb_run_id.txt"
    wandb_offset_file = output_dir / "wandb_step_offset.txt"
    _step_offset: list[int] = [0]   # accumulated global_step across stages for WandB x-axis
    if local_rank != 0:
        logger = False
    elif use_wandb:
        try:
            import wandb
            wandb.login()
            # Resume the previous WandB run only when also resuming from a checkpoint
            is_resume = bool(config.get("resume"))
            saved_id = (wandb_id_file.read_text().strip()
                        if is_resume and wandb_id_file.exists() else None)
            if is_resume and wandb_offset_file.exists():
                # Restore the step offset so resumed steps continue the WandB x-axis
                # forward rather than going backward (which WandB silently discards).
                try:
                    _step_offset[0] = int(wandb_offset_file.read_text().strip())
                except ValueError:
                    pass
            if not is_resume:
                # Fresh run — delete any stale run ID/offset so next resume picks up the new one
                wandb_id_file.unlink(missing_ok=True)
                wandb_offset_file.unlink(missing_ok=True)
            logger = WandbLogger(project=config["wandb_project"],
                                 name=config.get("wandb_run_name", "herbarium_run"),
                                 id=saved_id,
                                 resume="allow" if saved_id else None,
                                 config=config)
            # Persist run ID for future resumes
            wandb_id_file.write_text(logger.experiment.id)
            # Log per-category counts as tables (only on fresh runs)
            if not saved_id:
                for level, counts in [
                    ("species", data.species_counts),
                    ("genus",   data.genus_counts),
                    ("family",  data.family_counts),
                ]:
                    if counts:
                        table = wandb.Table(
                            columns=["name", "count"],
                            data=[[k, v] for k, v in counts.items()],
                        )
                        logger.experiment.log({f"{level}_counts": table}, commit=False)
            # Each new Trainer resets global_step to 0, but WandB uses
            # trainer/global_step as the x-axis (via define_metric).  Patch
            # log_metrics to add a cumulative offset so stages appear as one
            # continuous run in the WandB chart instead of restarting at 0.
            _orig_log = logger.log_metrics
            def _offset_log(metrics, step=None, _orig=_orig_log, _off=_step_offset):
                _orig(metrics, step=(step + _off[0]) if step is not None else None)
            logger.log_metrics = _offset_log
        except Exception as e:
            print(f"WandB unavailable ({e}), falling back to CSV logger.")
            use_wandb = False
            logger = CSVLogger(str(output_dir), name="logs")
    else:
        logger = CSVLogger(str(output_dir), name="logs")

    resume          = config.get("resume")
    stage1_epochs   = config.get("stage1_epochs", 4)
    stage2_epochs   = config.get("stage2_epochs", 15)
    cooldown_epochs = config.get("cooldown_epochs", 0)

    model_module = model._orig_mod if hasattr(model, "_orig_mod") else model
    do_stage1    = stage1_epochs > 0 and not resume

    lit = LitHerbarium(model, data, config)
    if config.get("init_from") and not resume:
        # Start from another run's BACKBONE (by default the broad all-families
        # model) in place of the generic pretrained weights. Heads are dropped by
        # name, not left to the shape filter: two runs with the same class count
        # would otherwise inherit a head for the wrong classes. Stage 1 still runs
        # and fits the new head on the frozen, already herbarium-adapted backbone.
        init_ckpt = torch.load(config["init_from"], map_location="cpu", weights_only=False)
        init_model = (init_ckpt.get("hyper_parameters") or {}).get("model_name")
        if init_model and init_model != config["model_name"]:
            if not config.get("init_from_auto"):
                raise SystemExit(f"--init-from {config['init_from']} is a {init_model} checkpoint, "
                                 f"but --model is {config['model_name']}.")
            print(f"Default start checkpoint is {init_model}, not {config['model_name']}: "
                  f"using the standard pretrained weights.")
            config["init_from"] = None
        else:
            print(f"Initialising backbone from {config['init_from']}")
            init_sd = {k: v for k, v in init_ckpt["state_dict"].items()
                       if not any(part == "head" or part.startswith(("head_", "geo_mlp"))
                                  for part in k.split("."))}
            init_sd = _align_backbone_prefix(lit.state_dict(), init_sd)
            _load_compatible_state_dict(lit, init_sd)
        del init_ckpt

    if config.get("prior_bias_init", True) and not resume:
        _init_prior_bias(model_module, data)
        if local_rank == 0:
            print("Initialised classifier head bias to clamped log-prior probabilities.")

    # ── Stage 1: frozen backbone ──────────────────────────────────────────────
    # Run as a separate trainer.fit() so that stage 2 gets its own fresh DDP
    # context.  DDP registers gradient-reduction hooks only for parameters that
    # have requires_grad=True at initialisation; unfreezing mid-run means the
    # backbone gradients are never all-reduced across GPUs and training goes flat.
    checkpoint_cb = None
    acc_ckpt_cb   = None
    # Track whichever trainer ran last so the final summary can pull the
    # last-epoch metrics from its callback_metrics dict.
    last_trainer = None
    if do_stage1:
        if hasattr(model_module, "freeze_backbone"):
            model_module.freeze_backbone()

        # enable_version_counter=False on every save_last=True callback below.
        # Each stage builds its OWN ModelCheckpoint into the same directory, and
        # Lightning's version counter refuses to reuse a name that already exists
        # — so the three of them produced last.ckpt (stage 1), last-v1.ckpt
        # (stage 2) and last-v2.ckpt (cool-down). "last.ckpt" therefore held the
        # FROZEN-BACKBONE warm-up model, which is the one thing it must never be:
        # identify falls back to it, push_model.py can publish it, and it is
        # documented as "most recent". Overwriting is the intended behaviour.
        s1_ckpt_cb = ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="s1-{epoch:02d}-{valid_loss:.4f}",
            monitor="valid_loss", save_top_k=1, save_last=True, mode="min",
            enable_version_counter=False,
        )
        # Parallel best-by-accuracy tracker. Lightning keeps both top files
        # independently in the same dir; loss-best and acc-best can diverge
        # late in training (model becomes more confident → fewer-but-bigger
        # losses on hard examples) and we want both available for identify.
        s1_acc_cb = ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="s1-acc-{epoch:02d}-{val_Accuracy:.4f}",
            monitor="val_Accuracy", save_top_k=1, save_last=False, mode="max",
        )
        print(f"\n{'='*50}\n"
              f"STAGE 1: frozen backbone, {stage1_epochs} epochs, lr={config['stage1_lr']}\n"
              f"{'='*50}")
        # Stage 1 is a short frozen-backbone warm-up; patience 5 means this
        # effectively never fires, which is what we want — the big jump comes at
        # the first stage-2 epoch, right after this.
        s1_trainer = build_trainer(config, output_dir, logger,
                                   [s1_ckpt_cb, s1_acc_cb,
                                    make_early_stop(config, patience=5)],
                                   stage1_epochs, num_gpus)
        _fit(s1_trainer, lit)
        last_trainer = s1_trainer
        if use_wandb and local_rank == 0:
            _step_offset[0] += s1_trainer.global_step
            wandb_offset_file.write_text(str(_step_offset[0]))

        # Load best stage-1 weights only — fresh optimizer/DDP in stage 2
        best_s1 = s1_ckpt_cb.best_model_path or str(output_dir / "checkpoints" / "last.ckpt")
        print(f"Stage 1 complete. Loading weights from {best_s1} for stage 2.")
        ckpt_data = torch.load(best_s1, map_location="cpu", weights_only=False)
        _load_compatible_state_dict(lit, ckpt_data["state_dict"])

        if hasattr(model_module, "unfreeze_all"):
            model_module.unfreeze_all()

    # ── Stage 2: full fine-tune ───────────────────────────────────────────────
    if stage2_epochs > 0:
        s2_batch = config.get("stage2_batch_size") or 0
        if s2_batch > 0 and s2_batch != config["batch_size"]:
            print(f"  Stage 2 batch size overridden: {config['batch_size']} → {s2_batch}")
            config["batch_size"] = s2_batch
            # save_hyperparameters() copied config at construction, so mutating the
            # dict alone leaves every checkpoint from here on claiming the stage-1
            # batch size. Keep the recorded value honest.
            lit.hparams["batch_size"] = s2_batch
        lit.set_stage2(lr=config["stage2_lr"], t_max=stage2_epochs)
        print(f"\n{'='*50}\n"
              f"STAGE 2: full fine-tune, {stage2_epochs} epochs, lr={config['stage2_lr']}, "
              f"batch={config['batch_size']}\n"
              f"{'='*50}")

        checkpoint_cb = ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="{epoch:02d}-{valid_loss:.4f}",
            monitor="valid_loss", save_top_k=1, save_last=True, mode="min",
            enable_version_counter=False,
        )
        acc_ckpt_cb = ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="acc-{epoch:02d}-{val_Accuracy:.4f}",
            monitor="val_Accuracy", save_top_k=1, save_last=False, mode="max",
        )

        # When resuming, optionally discard saved optimizer state (e.g. resuming
        # from a stage-1 checkpoint whose LR has decayed to min_lr).
        fit_ckpt = resume if not do_stage1 else None
        if fit_ckpt and config.get("reset_optimizer"):
            print(f"Loading weights only from {fit_ckpt} (optimizer state discarded)")
            ckpt_data = torch.load(fit_ckpt, map_location="cpu", weights_only=False)
            _load_compatible_state_dict(lit, ckpt_data["state_dict"])
            fit_ckpt = None

        if hasattr(model_module, "unfreeze_all"):
            model_module.unfreeze_all()

        # torch.compile traced stage 1 with the backbone frozen, so its backward
        # graph treats those parameters as constants. Flipping requires_grad does
        # NOT invalidate that graph on torch 2.11: stage 2 then silently trains
        # the head alone — same loss curve shape, ~3x too fast, and the backbone
        # comes out bit-identical to the stage-1 checkpoint.
        #
        # Re-wrapping in torch.compile() does not help; the cache is keyed on the
        # underlying code, so a fresh wrapper hits the same stale graph. Only
        # clearing dynamo's cache forces the retrace that picks up the unfrozen
        # parameters. Verified both ways on 2.11.0+cu130.
        # torch.compiler.reset(), not `import torch._dynamo` — a function-local
        # import of a torch submodule rebinds the name `torch` for this whole
        # scope, shadowing the module-level import.
        if config.get("compile_model", True):
            torch.compiler.reset()
            if local_rank == 0:
                print("compile cache reset — stage 2 retraces with the backbone unfrozen")

        # Discard any margins accumulated during the frozen-backbone warm-up:
        # they are noise for every specimen equally and only blur the ranking.
        lit.reset_aum(active=True)

        # Patience 2 on val_Accuracy. Replayed against the real curves of the last
        # three runs (Rubiaceae, Opiliaceae, Icacinales) this stops 2-3 epochs
        # early and still captures each run's exact peak — the tail buys nothing.
        s2_trainer = build_trainer(config, output_dir, logger,
                                   [checkpoint_cb, acc_ckpt_cb,
                                    make_early_stop(config, patience=2)],
                                   stage2_epochs, num_gpus)
        _fit(s2_trainer, lit, ckpt_path=fit_ckpt)
        last_trainer = s2_trainer
        if use_wandb and local_rank == 0:
            _step_offset[0] += s2_trainer.global_step
            wandb_offset_file.write_text(str(_step_offset[0]))

    # ── Stage 3: cool-down (smaller batch + lower LR) ────────────────────────
    if cooldown_epochs > 0:
        cooldown_batch = config.get("cooldown_batch_size", config["batch_size"])
        cooldown_lr    = config.get("cooldown_lr",         config["stage2_lr"])
        cooldown_accum = config.get("cooldown_accum",      config["accum"])
        # Resume the cool-down from the ACCURACY-best, not the loss-best. Every
        # other selection in this run keys on val_Accuracy — early stopping, and
        # identify's checkpoint auto-select — for the reason in make_early_stop:
        # late on, the model grows more confident and valid_loss drifts up on hard
        # examples while accuracy holds or improves. This was the last place still
        # steering by the old metric, so the cool-down could start from a strictly
        # worse model than the one the run would go on to publish.
        best_so_far = ((acc_ckpt_cb.best_model_path if acc_ckpt_cb else None)
                       or (checkpoint_cb.best_model_path if checkpoint_cb else None)
                       or str(output_dir / "checkpoints" / "last.ckpt"))

        print(f"\n{'='*50}\n"
              f"COOL-DOWN: {cooldown_epochs} epochs, "
              f"batch={cooldown_batch}, accum={cooldown_accum}, lr={cooldown_lr}\n"
              f"resuming from {best_so_far}\n"
              f"{'='*50}")

        config["batch_size"] = cooldown_batch
        config["accum"]      = cooldown_accum
        lit.hparams["batch_size"] = cooldown_batch
        lit.hparams["accum"]      = cooldown_accum
        lit.set_stage2(lr=cooldown_lr, t_max=cooldown_epochs)

        # Load model weights only — do NOT use ckpt_path on the new trainer, because
        # that would restore the epoch counter from the checkpoint and the trainer
        # would see current_epoch >= max_epochs and exit immediately without training.
        ckpt_data = torch.load(best_so_far, map_location="cpu", weights_only=False)
        _load_compatible_state_dict(lit, ckpt_data["state_dict"])
        print(f"Loaded weights from {best_so_far}")

        cooldown_ckpt_cb = ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="cd-{epoch:02d}-{valid_loss:.4f}",
            monitor="valid_loss", save_top_k=1, save_last=True, mode="min",
            enable_version_counter=False,
        )
        cooldown_acc_cb = ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="cd-acc-{epoch:02d}-{val_Accuracy:.4f}",
            monitor="val_Accuracy", save_top_k=1, save_last=False, mode="max",
        )
        cooldown_trainer = build_trainer(
            config, output_dir, logger,
            [cooldown_ckpt_cb, cooldown_acc_cb,
             make_early_stop(config, patience=2)],
            cooldown_epochs, num_gpus,
        )
        # Keep the stage-2 AUM as the reported score; post-memorisation margins
        # would only compress the ranking (see LitHerbarium.reset_aum).
        if lit.aum:
            lit._aum_active = False
        _fit(cooldown_trainer, lit)
        if lit.aum:
            lit._aum_active = True
        last_trainer = cooldown_trainer
        if use_wandb and local_rank == 0:
            _step_offset[0] += cooldown_trainer.global_step
            wandb_offset_file.write_text(str(_step_offset[0]))
        checkpoint_cb = cooldown_ckpt_cb
        acc_ckpt_cb   = cooldown_acc_cb

    best_ckpt = (checkpoint_cb.best_model_path if checkpoint_cb
                 else str(output_dir / "checkpoints" / "last.ckpt"))

    # ── Calibration: fit softmax temperature and embed it in the checkpoints ──
    # Raw cross-entropy makes the network over-confident (top-1 ≈ 100%);
    # temperature scaling divides logits by a single T fitted on validation so
    # the reported probabilities are honest. Argmax/accuracy are unchanged.
    #
    # EACH checkpoint gets its OWN T, fitted against its OWN weights. The logits
    # stashed during training belong to whichever epoch ran last, and early
    # stopping (patience 2 on val_Accuracy) guarantees that is not the epoch the
    # acc-best checkpoint came from — so the previous single-fit version stamped
    # one model's calibration into a different model's file. T is sensitive to
    # exactly the thing that differs between those epochs (how confident the
    # network has become), so it was wrong in the direction that matters.
    #
    # Only rank 0 fits and rewrites files (avoids DDP write races). It therefore
    # fits on its own validation shard — plenty for a single scalar.
    temperature = 1.0
    if last_trainer is None or last_trainer.is_global_zero:
        ckpt_paths: list[str] = []
        for cb in (checkpoint_cb, acc_ckpt_cb):
            if cb is not None and getattr(cb, "best_model_path", ""):
                if cb.best_model_path not in ckpt_paths:
                    ckpt_paths.append(cb.best_model_path)
        last_ck = output_dir / "checkpoints" / "last.ckpt"
        if last_ck.exists() and str(last_ck) not in ckpt_paths:
            ckpt_paths.append(str(last_ck))

        # Lightning's strategy teardown moves the module to CPU when fit() ends,
        # but the DALI val pipeline still emits on cuda:local_rank.
        cal_device = (torch.device(f"cuda:{local_rank}") if torch.cuda.is_available()
                      else torch.device("cpu"))
        can_revalidate = hasattr(lit, "val_loader")
        if can_revalidate:
            lit.to(cal_device)

        temps: dict[str, float] = {}
        print(f"\n  Calibrating {len(ckpt_paths)} checkpoint(s) — "
              f"refitting T on each one's own weights")
        for ck_path in ckpt_paths:
            try:
                cd = torch.load(ck_path, map_location="cpu", weights_only=False)
            except Exception as exc:
                print(f"  WARNING: could not read {ck_path}: {exc}")
                continue
            T = 1.0
            try:
                if can_revalidate:
                    _load_compatible_state_dict(lit, cd["state_dict"])
                    n_seen = lit.collect_val_logits()
                    if n_seen == 0:
                        print(f"  WARNING: no validation samples for {Path(ck_path).name}; T=1.0")
                # If the val pipeline is unavailable, fall back to whatever the
                # last validation epoch stashed — the old behaviour, and clearly
                # labelled as approximate.
                T = lit.fit_temperature()
            except Exception as exc:
                print(f"  WARNING: calibration failed for {Path(ck_path).name} "
                      f"({exc}); T=1.0")
                T = 1.0
            temps[ck_path] = T
            print(f"    {Path(ck_path).name:<40s} T={T:.3f}")
            try:
                cd["temperature"] = T
                torch.save(cd, ck_path)
            except Exception as exc:
                print(f"  WARNING: could not embed temperature into {ck_path}: {exc}")

        # Headline T is the one belonging to the checkpoint identify will pick.
        head_path = (acc_ckpt_cb.best_model_path
                     if acc_ckpt_cb is not None and acc_ckpt_cb.best_model_path
                     else best_ckpt)
        temperature = temps.get(head_path, temps.get(best_ckpt, 1.0))
        lit.temperature = temperature
        print(f"  Calibration temp   : {temperature:.3f}  (identify uses softmax(logits / T))")

        # Sidecar for quick reference. "temperature" stays the scalar older
        # consumers (push_model.py, calibrate_temperature.py) expect; the
        # per-checkpoint map is additive.
        try:
            (output_dir / "temperature.json").write_text(json.dumps({
                "temperature": temperature,
                "checkpoint": head_path,
                "per_checkpoint": {Path(k).name: v for k, v in temps.items()},
            }, indent=2))
        except Exception as exc:
            print(f"  WARNING: could not write temperature.json: {exc}")

    # ── Held-out test evaluation (--test-split) ──────────────────────────────
    # Scored on the checkpoint identify will actually pick, with that checkpoint's
    # own fitted temperature, on specimens no callback ever saw. This is the number
    # to quote: val_Accuracy above is what checkpoint selection and early stopping
    # optimised against, so it is biased upward by construction.
    test_report: dict = {}
    if (last_trainer is None or last_trainer.is_global_zero) and getattr(lit, "test_loader", None):
        head_path = (acc_ckpt_cb.best_model_path
                     if acc_ckpt_cb is not None and acc_ckpt_cb.best_model_path
                     else best_ckpt)
        try:
            cd = torch.load(head_path, map_location="cpu", weights_only=False)
            _load_compatible_state_dict(lit, cd["state_dict"])
            n_seen = lit.collect_val_logits(split="test")
            if n_seen:
                test_report = _score_logits(torch.cat(lit._cal_logits),
                                            torch.cat(lit._cal_targets),
                                            temperature=temperature)
                test_report["checkpoint"] = Path(head_path).name
                (output_dir / "test_metrics.json").write_text(
                    json.dumps(test_report, indent=2))
        except Exception as exc:
            print(f"  WARNING: held-out test evaluation failed: {exc}")

    # Log post-training calibration temperature and held-out test metrics to
    # WandB before closing, while still calling wandb.finish() BEFORE our
    # compact summary box below so NiceGUI's log viewer doesn't fold the box.
    if use_wandb and local_rank == 0:
        import wandb
        if wandb.run is not None:
            wandb.run.summary["calibration_temperature"] = temperature
            for k, v in test_report.items():
                if isinstance(v, (int, float)):
                    wandb.run.summary[f"test_{k}"] = v
        wandb.finish()

    # Pull the last-epoch metrics off the trainer that actually ran most
    # recently. callback_metrics is populated as logs flow through the
    # Lightning logger, so it has whatever the last validation epoch saw.
    final_metrics: dict = (last_trainer.callback_metrics
                           if last_trainer is not None else {})

    def _fmt(name: str, fmt: str = ".4f") -> str:
        v = final_metrics.get(name)
        if v is None:
            return "n/a"
        try:
            return f"{float(v):{fmt}}"
        except (TypeError, ValueError):
            return str(v)

    # Best valid_loss across the whole run: the active checkpoint callback
    # tracks `monitor='valid_loss', mode='min'`, so its best_model_score is
    # exactly that. (For hierarchical models we still monitor valid_loss,
    # so this stays meaningful.)
    best_val_loss_str = "n/a"
    if checkpoint_cb is not None and checkpoint_cb.best_model_score is not None:
        best_val_loss_str = f"{float(checkpoint_cb.best_model_score):.4f}"

    print(f"\n{'='*50}\nTRAINING COMPLETE")
    print(f"  Final val_Accuracy : {_fmt('val_Accuracy', '.4f')}")
    print(f"  Final valid_loss   : {_fmt('valid_loss', '.4f')}")
    print(f"  Best valid_loss    : {best_val_loss_str}")
    # Hierarchical heads, when enabled, also report their own per-rank
    # accuracies. Print them only when present so single-head runs stay
    # uncluttered.
    if "val_genus_Accuracy" in final_metrics:
        print(f"  Final val_genus_Accuracy  : {_fmt('val_genus_Accuracy', '.4f')}")
    if "val_family_Accuracy" in final_metrics:
        print(f"  Final val_family_Accuracy : {_fmt('val_family_Accuracy', '.4f')}")
    print(f"  Best checkpoint    : {best_ckpt}")
    if acc_ckpt_cb is not None and acc_ckpt_cb.best_model_path:
        score = acc_ckpt_cb.best_model_score
        score_str = f"{float(score):.4f}" if score is not None else "n/a"
        print(f"  Best by val_Accuracy ({score_str}): {acc_ckpt_cb.best_model_path}")
    if test_report:
        k5 = next((k for k in test_report if k.startswith("top") and k != "top1"), None)
        print(f"  --- Held-out test set ({test_report['n']:,} specimens, seen by nothing) ---")
        print(f"  Test accuracy      : {test_report['top1']:.4f}"
              + (f"   (top-{k5[3:]}: {test_report[k5]:.4f})" if k5 else ""))
        print(f"  Mean confidence    : {test_report['mean_confidence']:.4f}  (at T={temperature:.3f})")
        print(f"  Scored checkpoint  : {test_report['checkpoint']}")
    print(f"  Nameslist          : {nameslist_path}")
    print(f"{'='*50}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

# Where `--init-from auto` looks for the all-families model (override with
# $HERBARIUM_INIT_CKPT). Starting species runs from it beat the standard DINOv3
# weights on Diospyros (+1.6 pt) and Lentibulariaceae (+8 pt), paired.
DEFAULT_INIT_CKPT = Path.home() / ".cache" / "herbarium-pipeline" / "all-families.ckpt"


def resolve_init_from(arg, resume=None):
    """(checkpoint path or None, True when it came from the 'auto' default)."""
    if resume or not arg or arg.lower() == "none":
        return None, False
    if arg.lower() != "auto":
        if not Path(arg).is_file():
            raise SystemExit(f"--init-from: no such checkpoint: {arg}")
        return arg, False
    cand = Path(os.environ.get("HERBARIUM_INIT_CKPT") or DEFAULT_INIT_CKPT).expanduser()
    if cand.is_file():
        return str(cand), True
    print(f"No all-families start checkpoint at {cand}: using the standard pretrained weights "
          f"(set $HERBARIUM_INIT_CKPT or --init-from to change).")
    return None, True


DEFAULT_CONFIG = dict(
    seed=42,
    split_seed=None,      # None → follow --seed (previous behaviour)
    split_from=None,      # checkpoint whose embedded train/held-out split to reuse
    exclude_low_material=False,  # True drops low_material sheets; default trains on them, never holds them out
    train_val_split=0.2,
    sparse_threshold=5,
    model_name="vit_large_patch16_dinov3.lvd1689m",
    pretrained=True,
    compile_model=True,
    dali_cpu_decode=True,        # decode+resize on CPU (400+ sh/s, prevents GPU OOM on huge scans)
    image_sz=640,
    stage1_lr=0.003,
    stage1_epochs=4,
    stage2_lr=0.00015,
    stage2_epochs=20,
    min_lr=1e-6,
    weight_decay=0.01,
    head_lr_mult=3.0,
    warmup_epochs=1.0,
    layer_decay=1.0,
    prior_bias_init=True,
    label_smoothing=0.1,
    batch_size=12,
    accum=1,
    cooldown_epochs=0,
    cooldown_batch_size=5,
    cooldown_lr=0.0001,
    cooldown_accum=2,
    precision="bf16-mixed",
    num_workers=8,
    num_gpus=2,
    wandb_project=None,
    wandb_run_name="herbarium_run",
    no_wandb=False,
    resume=None,
    init_from=None,       # checkpoint whose backbone replaces the pretrained weights
    init_from_auto=False, # True when init_from came from the 'auto' default
    max_per_class=0,
    class_weight_beta=0.0,
    check_images=True,           # pre-flight header scan; one bad file kills a run
    # Geometric augmentation. Both were absent: train and val saw the identical
    # deterministic centre crop, so the mirror was the only geometric transform.
    test_split=0.0,              # >0 holds out a set no callback ever sees
    aug_scale_jitter=1.15,       # 1.0 = the old fixed resize
    aug_random_crop=True,        # False = centre crop, as validation uses
    aug_newsprint_prob=0.10,     # 0.0 = off; on-GPU newsprint/drying-paper background swap (stage 2+)
    aum=True,                    # free, and it is the only way to find mis-IDs in train
    early_stop_metric="val_Accuracy",
    early_stop_patience=0,       # 0 = per-stage default (s1 5, s2 2, cool-down 2)
    early_stop_min_delta=0.005,  # swept on real curves: saves ~2.3 epochs, costs 0.0
)


def parse_args():
    p = argparse.ArgumentParser(description="Train herbarium image classifier.")
    p.add_argument("--sources", nargs="+", required=True, metavar="CSV:DIR",
                   help="Source pairs: specsin.csv:images_dir/  (repeat for multiple). A shard pack "
                        "from pack_shards.py is given as pack/manifest.csv:pack/ and must be the "
                        "only source")
    p.add_argument("--output-dir", required=True, metavar="DIR")
    p.add_argument("--model", default=DEFAULT_CONFIG["model_name"], metavar="TIMM_MODEL")
    p.add_argument("--image-sz", type=int, default=DEFAULT_CONFIG["image_sz"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    p.add_argument("--accum", type=int, default=DEFAULT_CONFIG["accum"],
                   help="Gradient accumulation steps (0 or 1 = no accumulation)")
    p.add_argument("--stage1-epochs", type=int, default=DEFAULT_CONFIG["stage1_epochs"])
    p.add_argument("--stage1-lr", type=float, default=DEFAULT_CONFIG["stage1_lr"])
    p.add_argument("--stage2-epochs", type=int, default=DEFAULT_CONFIG["stage2_epochs"])
    p.add_argument("--stage2-lr", type=float, default=DEFAULT_CONFIG["stage2_lr"])
    p.add_argument("--cooldown-epochs", type=int, default=DEFAULT_CONFIG["cooldown_epochs"],
                   help="Extra cool-down epochs after stage 2 (0 = disabled)")
    p.add_argument("--stage2-batch-size", type=int, default=0,
                   help="Batch size for stage 2 (0 = same as --batch-size). "
                        "Use a smaller value than stage 1 to save VRAM when the full backbone is unfrozen.")
    p.add_argument("--cooldown-batch-size", type=int, default=DEFAULT_CONFIG["cooldown_batch_size"])
    p.add_argument("--cooldown-lr", type=float, default=DEFAULT_CONFIG["cooldown_lr"])
    p.add_argument("--cooldown-accum", type=int, default=DEFAULT_CONFIG["cooldown_accum"])
    p.add_argument("--min-lr", type=float, default=DEFAULT_CONFIG["min_lr"])
    p.add_argument("--weight-decay", type=float, default=DEFAULT_CONFIG["weight_decay"],
                   help="Weight decay for 2D weights (default: 0.01; biases/norms always 0)")
    p.add_argument("--head-lr-mult", type=float, default=DEFAULT_CONFIG["head_lr_mult"],
                   help="Stage-2 LR multiplier for classification heads vs backbone (default: 3.0)")
    p.add_argument("--warmup-epochs", type=float, default=DEFAULT_CONFIG["warmup_epochs"],
                   help="Step-wise linear LR warmup epochs at Stage-2 start when stage2_epochs >= 5 (default: 1.0; 0 disables)")
    p.add_argument("--layer-decay", type=float, default=DEFAULT_CONFIG["layer_decay"],
                   help="Optional ViT layer-wise LR decay in Stage 2 (default: 1.0 = off; e.g. 0.90 decays earlier blocks)")
    p.add_argument("--no-prior-bias-init", dest="prior_bias_init", action="store_false",
                   help="Disable log-prior initialization of classifier biases on fresh runs")
    p.add_argument("--label-smoothing", type=float, default=DEFAULT_CONFIG["label_smoothing"],
                   help="Cross-entropy label smoothing (default 0.1). Caps the target below 1.0 "
                        "so the model doesn't become over-confident; 0.0 = classic behaviour. "
                        "Also improves calibration and robustness to noisy labels.")
    p.add_argument("--num-gpus", type=int, default=DEFAULT_CONFIG["num_gpus"])
    p.add_argument("--num-workers", type=int, default=DEFAULT_CONFIG["num_workers"])
    p.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"],
                   help="Seeds initialisation, data order and augmentation.")
    p.add_argument("--split-seed", type=int, default=DEFAULT_CONFIG["split_seed"],
                   metavar="N",
                   help="Seed for the train/held-out split (and the --max-per-class "
                        "subsample). Defaults to --seed. Pin it across runs to vary "
                        "only the starting weights while every run is scored on the "
                        "same held-out specimens.")
    p.add_argument("--split-from", default=None, metavar="CKPT",
                   help="Reuse the train/held-out split embedded in this checkpoint instead of "
                        "drawing a new one. For comparing runs whose filters differ (e.g. after "
                        "score_material.py): both are then scored on the same specimens, minus "
                        "any the new filters drop.")
    p.add_argument("--exclude-low-material", action="store_true",
                   help="Drop sheets flagged low_material by score_material.py from training. "
                        "By default they are trained on but never held out, so validation "
                        "accuracy, checkpoint selection and calibration ignore them. On "
                        "Diospyros dropping them gained nothing and cost top-5 on sticks.")
    p.add_argument("--sparse-threshold", type=int, default=DEFAULT_CONFIG["sparse_threshold"])
    p.add_argument("--class-weight-beta", type=float,
                   default=DEFAULT_CONFIG["class_weight_beta"], metavar="BETA",
                   help="Class-weight exponent: w_c ∝ (1/count_c)**BETA, normalised to mean 1. "
                        "0 = no weighting (plain CE; best overall accuracy — the default). "
                        "0.5 = sqrt inverse-frequency, a mild nudge toward rare taxa. "
                        "1.0 = full inverse-frequency (the old hardcoded behaviour): on "
                        "long-tailed data this lets 5-image classes swamp the commonest ones.")
    p.add_argument("--early-stop-metric", default=DEFAULT_CONFIG["early_stop_metric"],
                   choices=["val_Accuracy", "valid_loss"],
                   help="Metric early stopping watches. Default val_Accuracy — the same metric "
                        "identify selects the best checkpoint by. valid_loss (the old default) "
                        "barely ever fires: late on, the model gets more confident and the loss "
                        "drifts up on hard examples while accuracy holds, so patience keeps "
                        "resetting and the run goes to max_epochs.")
    p.add_argument("--early-stop-patience", type=int,
                   default=DEFAULT_CONFIG["early_stop_patience"], metavar="N",
                   help="Epochs without improvement before stopping. 0 = per-stage default "
                        "(stage1 5, stage2 2, cool-down 2). Raise it if you'd rather pay for a "
                        "few extra epochs than risk stopping on a plateau that would have broken.")
    p.add_argument("--early-stop-min-delta", type=float,
                   default=DEFAULT_CONFIG["early_stop_min_delta"], metavar="D",
                   help="Improvement smaller than this doesn't count (default 0.005). Stops "
                        "noise-level wobble from resetting patience forever. Swept against past "
                        "runs: 0.005 saves ~2.3 epochs at zero accuracy cost; 0.010 starts costing "
                        "real accuracy.")
    p.add_argument("--max-per-class", type=int, default=0, metavar="N",
                   help="Cap TRAINING images per CLASS after the train/held-out split (0 = no cap). "
                        "Held-out validation/test sets are never thinned, so --split-from stays "
                        "comparable. Over-full classes are sampled round-robin across the next "
                        "rank down (genus/species), or across herbaria (institutionCode) at "
                        "species rank.")
    p.add_argument("--max-per-species", type=int, default=0, metavar="N",
                   help="Deprecated alias for --max-per-class. NOTE: it used to group by species "
                        "even on a genus/family model, where it barely reduced anything; it now "
                        "caps at the training rank.")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run-name", default=DEFAULT_CONFIG["wandb_run_name"])
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--init-from", default="auto", metavar="CKPT",
                   help="Initialise the backbone from another run's checkpoint (same --model) "
                        "instead of the generic pretrained weights. The head is not reused; both "
                        "stages run as usual. Default 'auto': the all-families model at "
                        "$HERBARIUM_INIT_CKPT, else " + str(DEFAULT_INIT_CKPT) + ", when that file "
                        "exists and matches --model; otherwise the standard pretrained weights. "
                        "'none' always uses the standard weights (use it when retraining the "
                        "all-families model itself).")
    p.add_argument("--resume", default=None, metavar="CKPT",
                   help="Resume from checkpoint (stage 2)")
    p.add_argument("--reset-optimizer", action="store_true",
                   help="Load only model weights from the resume checkpoint; discard "
                        "optimizer/scheduler state. Use when starting a fresh stage 2 "
                        "from a stage-1 checkpoint.")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    p.add_argument("--no-grad-checkpoint", action="store_true",
                   help="Disable activation gradient checkpointing. Saves ~30%% compute "
                        "but increases VRAM. Recommended on A100/H100; do not use on 24 GB cards.")
    p.add_argument("--prefetch-queue", type=int, default=2, metavar="N",
                   help="DALI prefetch queue depth (default 2). Higher hides I/O latency at "
                        "the cost of VRAM; 4 helps on slow / network filesystems.")
    p.add_argument("--test-split", type=float, default=DEFAULT_CONFIG["test_split"],
                   metavar="F",
                   help="Hold out this fraction as a TEST set that nothing in training "
                        "touches — no checkpoint selection, no early stopping, no "
                        "temperature fit (0 = off, the default). Everything else is scored "
                        "on the validation split, which those three all read, so "
                        "val_Accuracy is optimistically biased; this reports an honest "
                        "number for the selected checkpoint. Split by --split-seed, so runs "
                        "sharing it are scored on identical specimens. Try 0.1.")
    p.add_argument("--aug-scale-jitter", type=float, default=DEFAULT_CONFIG["aug_scale_jitter"],
                   metavar="F",
                   help="Random scale augmentation: the short side is resized into "
                        "[image-sz, image-sz*F] before the fixed-size crop, so each epoch "
                        "sees the sheet at a slightly different zoom. 1.0 disables it and "
                        "restores the previous fixed resize. Keep it mild (~1.15): a large "
                        "value crops the specimen out of the frame.")
    p.add_argument("--no-crop-aug", dest="aug_random_crop", action="store_false",
                   help="Take the training crop from the centre, as validation does. "
                        "By default the crop WINDOW is placed at random, which together "
                        "with --aug-scale-jitter is the only geometric augmentation "
                        "besides the mirror. Before this existed, train and val saw the "
                        "identical deterministic centre crop, leaving the model free to "
                        "key on absolute position within the sheet.")
    p.add_argument("--aug-newsprint-prob", type=float, default=DEFAULT_CONFIG["aug_newsprint_prob"],
                   metavar="F",
                   help="Probability of replacing the cream herbarium paper background with "
                        "realistic multi-column newsprint or drying paper on GPU during stage 2+ "
                        "(default: 0.10; set 0 to disable). Adds <0.1%% compute and 0 bytes to checkpoints.")
    p.add_argument("--no-image-check", dest="check_images", action="store_false",
                   help="Skip the pre-flight image header check. The check exists because "
                        "DALI's GPU decoder has no per-sample error tolerance: a single "
                        "undecodable file (an HTML error page saved as .jpg by a failed GBIF "
                        "download, or a truncated image) aborts the pipeline mid-epoch and "
                        "kills the run after the GPU time has been spent. It reads 16 bytes "
                        "from the front and 2 KB from the back of each file, in place of the "
                        "stat() it replaces. Skip it only on a data set you have already "
                        "trained on cleanly.")
    p.add_argument("--use-mmap", action="store_true",
                   help="Enable mmap in DALI file reader. Faster on local NVMe / tmpfs; "
                        "do not use on MooseFS / NFS.")
    p.add_argument("--gpu-dali-decode", action="store_true",
                   help="Run DALI JPEG decode and resize on GPU (nvJPEG) instead of CPU. "
                        "Default is CPU decode+resize (400-700 sheets/s on 8 threads), which "
                        "saves GPU VRAM and avoids OOMs on huge unresized herbarium scans.")

    # Hierarchical / label-level options
    p.add_argument("--label-level", default="species",
                   choices=["species", "genus", "family"],
                   help="Classification target for single-head training (default: species)")
    p.add_argument("--hierarchical", action="store_true",
                   help="Multi-head: shared backbone with species+genus[+family] heads and joint loss")
    p.add_argument("--species-weight", type=float, default=1.0,
                   help="Loss weight for species head (hierarchical mode, default: 1.0)")
    p.add_argument("--genus-weight", type=float, default=0.5,
                   help="Loss weight for genus head (hierarchical mode, default: 0.5)")
    p.add_argument("--family-weight", type=float, default=0.0,
                   help="Loss weight for family head (hierarchical mode, default: 0.0)")
    p.add_argument("--no-aum", dest="aum", action="store_false",
                   help="Disable AUM (Area Under the Margin) mislabel scoring. AUM is on by "
                        "default: it is purely observational — detached, no gradient, no loss "
                        "term, so the run is unchanged — and it is the ONLY thing that can find "
                        "mis-identified TRAINING specimens. The model memorises its training set "
                        "(100%% accuracy), so it agrees with a wrong label rather than flagging "
                        "it; predictions.csv therefore reports zero mis-IDs among training rows. "
                        "AUM works because a mislabelled sheet is fought by every correctly "
                        "labelled sheet of its class, so its margin stays low for many epochs "
                        "before memorisation wins. Cost: one 4-byte float per training image.")
    p.add_argument("--use-location", action="store_true",
                   help="Fuse lat/lon (sphere-encoded) with image features during training")
    p.add_argument("--geo-dim", type=int, default=64, metavar="N",
                   help="Hidden size of the geo MLP (default: 64, only used with --use-location)")
    return p.parse_args()


if __name__ == "__main__":
    # When launched via torchrun from the webui, all ranks share the same stdout
    # pipe (64 KB kernel buffer).  If rank > 0 writes freely, the buffer fills
    # before the async reader drains it; the blocked write() stalls that rank
    # while the other hits an NCCL barrier → deadlock.  Suppress rank > 0 stdout
    # HERE, before any imports or prints produce output.
    import os as _os
    if int(_os.environ.get("LOCAL_RANK", "0")) != 0:
        sys.stdout = open(_os.devnull, "w")
        # stderr stays open so errors from non-zero ranks remain visible
    else:
        print("Starting train_herbarium.py (imports may take ~30s for torch/timm/lightning)...",
              flush=True)

    args = parse_args()
    init_from, init_auto = resolve_init_from(args.init_from, args.resume)
    config = dict(
        sources=args.sources,
        output_dir=args.output_dir,
        model_name=args.model,
        image_sz=args.image_sz,
        batch_size=args.batch_size,
        accum=args.accum,
        stage1_epochs=args.stage1_epochs,
        stage1_lr=args.stage1_lr,
        stage2_epochs=args.stage2_epochs,
        stage2_lr=args.stage2_lr,
        cooldown_epochs=args.cooldown_epochs,
        stage2_batch_size=args.stage2_batch_size,
        cooldown_batch_size=args.cooldown_batch_size,
        cooldown_lr=args.cooldown_lr,
        cooldown_accum=args.cooldown_accum,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        head_lr_mult=args.head_lr_mult,
        warmup_epochs=args.warmup_epochs,
        layer_decay=args.layer_decay,
        prior_bias_init=args.prior_bias_init,
        label_smoothing=args.label_smoothing,
        num_gpus=args.num_gpus,
        num_workers=args.num_workers,
        seed=args.seed,
        split_seed=args.split_seed,
        split_from=args.split_from,
        exclude_low_material=args.exclude_low_material,
        sparse_threshold=args.sparse_threshold,
        class_weight_beta=args.class_weight_beta,
        aum=args.aum,
        early_stop_metric=args.early_stop_metric,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        max_per_class=args.max_per_class or args.max_per_species,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        no_wandb=args.no_wandb,
        resume=args.resume,
        init_from=init_from,
        init_from_auto=init_auto,
        reset_optimizer=args.reset_optimizer,
        compile_model=not args.no_compile,
        grad_checkpoint=not args.no_grad_checkpoint,
        dali_cpu_decode=not args.gpu_dali_decode,
        prefetch_queue=args.prefetch_queue,
        use_mmap=args.use_mmap,
        check_images=args.check_images,
        test_split=args.test_split,
        aug_scale_jitter=args.aug_scale_jitter,
        aug_random_crop=args.aug_random_crop,
        aug_newsprint_prob=args.aug_newsprint_prob,
        pretrained=True,
        precision="bf16-mixed",
        label_level=args.label_level,
        hierarchical=args.hierarchical,
        species_weight=args.species_weight,
        genus_weight=args.genus_weight,
        family_weight=args.family_weight,
        use_location=args.use_location,
        geo_dim=args.geo_dim,
    )
    train(config)
