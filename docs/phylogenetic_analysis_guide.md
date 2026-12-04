# Comparing Herbarium AI Embeddings with Phylogeny, Taxonomy & EDGE Distinctiveness

*A First-Year Graduate Guide to the Methods, Metrics, Controls, and Botanical Findings*  
*Companion figure:* [phylo_taxo_comparison.png](phylo_taxo_comparison.png) · *Master project summary:* [project_summary_2026-11.md](project_summary_2026-11.md)

---

## Table of Contents

1. [The Core Question: Does Visual Similarity Match Evolutionary History?](#1-the-core-question-does-visual-similarity-match-evolutionary-history)
2. [What Is Being Compared? (Embeddings & Reference Phylogenies)](#2-what-is-being-compared-embeddings--reference-phylogenies)
   - [Visual Embedding Space & Cosine Distance](#visual-embedding-space--cosine-distance)
   - [The Two Reference Phylogenies](#the-two-reference-phylogenies)
   - [The Anti-Circularity Problem (Why Controls Matter)](#the-anti-circularity-problem-why-controls-matter)
3. [Measure 1: Linnaean Taxonomic Distance](#3-measure-1-linnaean-taxonomic-distance)
4. [Measure 2: Patristic Phylogenetic Distance, Mantel Tests & Cophenetic Correlation](#4-measure-2-patristic-phylogenetic-distance-mantel-tests--cophenetic-correlation)
   - [Patristic Distance (Ma)](#patristic-distance-ma)
   - [Why Ordinary p-Values Fail — and How the Mantel Test Works](#why-ordinary-p-values-fail--and-how-the-mantel-test-works)
   - [Hierarchical Clustering (UPGMA vs. Ward) & Cophenetic Correlation](#hierarchical-clustering-upgma-vs-ward--cophenetic-correlation)
   - [Results Across Taxonomic Scales & Zero-Shot Unseen Clades](#results-across-taxonomic-scales--zero-shot-unseen-clades)
5. [Measure 3: EDGE Evolutionary Distinctiveness (ED) vs. Visual Distinctiveness (MD)](#5-measure-3-edge-evolutionary-distinctiveness-ed-vs-visual-distinctiveness-md)
   - [Fair-Proportion ED & Equal-Splits ED](#fair-proportion-ed--equal-splits-ed)
   - [Measuring Visual / Morphological Distinctiveness (MD)](#measuring-visual--morphological-distinctiveness-md)
   - [Controlling for Sample-Size Confounding (Partial Spearman Correlation)](#controlling-for-sample-size-confounding-partial-spearman-correlation)
   - [Results & The Three Botanical Quadrants of ED vs. MD](#results--the-three-botanical-quadrants-of-ed-vs-md)
6. [Measure 4: Little / de Lutio (2022) Phylogenetic Severity of Errors](#6-measure-4-little--de-lutio-2022-phylogenetic-severity-of-errors)
7. [Synthesis & Key Caveats](#7-synthesis--key-caveats)
8. [Quick Glossary & Key References](#8-quick-glossary--key-references)

---

## 1. The Core Question: Does Visual Similarity Match Evolutionary History?

When a Vision Transformer (ViT-L/16 DINOv3) is trained to identify thousands of African plant species from herbarium sheets, it learns a **1,024-dimensional coordinate system** ("embedding space") in which every sheet becomes a point. Sheets that look morphologically similar sit close together; sheets that look different sit far apart.

A classic question in evolutionary biology and systematics immediately follows: **how closely does this learned visual geometry mirror the actual evolutionary tree of life?** Specifically:

1. **Taxonomic structure:** Do pairwise embedding distances step up cleanly from species $\to$ genus $\to$ family $\to$ order?
2. **Phylogenetic fidelity:** Does pairwise visual distance correlate with **evolutionary divergence time** (millions of years since a common ancestor), even *inside* a family or genus where the model was never given phylogenetic or tribal labels — or on a family the model has **never seen at all**?
3. **Evolutionary isolation (EDGE):** Do evolutionarily isolated "relict" lineages (species or genera sitting on long, lonely branches of the tree of life, prioritized by the **EDGE** conservation framework) also sit in isolated corners of visual embedding space? Where do evolutionary age and visual distinctiveness *disagree* (morphological convergence vs. rapid morphological evolution)?
4. **Biological severity of mistakes (Little / de Lutio 2022):** When the model misidentifies a specimen, does it confuse closely related sister species (a minor biological error) or jump across distant families and orders?

---

## 2. What Is Being Compared? (Embeddings & Reference Phylogenies)

### Visual Embedding Space & Cosine Distance
For every held-out herbarium sheet (never used during training), the neural network outputs a 1,024-number feature vector $\mathbf{x} \in \mathbb{R}^{1024}$. We normalize each vector to unit length ($\hat{\mathbf{x}} = \mathbf{x} / \|\mathbf{x}\|_2$) so that every sheet lies on the surface of a 1,024-dimensional unit hypersphere. To represent a **species** or **genus**, we average the unit vectors of its held-out sheets and re-normalize to unit length (the taxon's **centroid** $\hat{\mathbf{c}}$).

The distance between any two sheets or taxon centroids $\hat{\mathbf{u}}$ and $\hat{\mathbf{v}}$ is their **cosine distance**:

$$d_{\cos}(\hat{\mathbf{u}}, \hat{\mathbf{v}}) = 1 - \hat{\mathbf{u}} \cdot \hat{\mathbf{v}} \in [0, 2]$$

- $d_{\cos} = 0$: identical visual representation (angle $0^\circ$).
- $d_{\cos} = 1$: orthogonal / unrelated representations (angle $90^\circ$).

### The Two Reference Phylogenies
No single molecular tree is perfect, so we compared our embeddings against **two independent reference phylogenies**:

1. **`GBOTB.extended.WCVP.tre`** *(Smith & Brown 2018; extended & aligned to Kew's WCVP by Jin & Qian 2022, `V.PhyloMaker2`)*:
   - Contains **73,013 vascular plant species** across **10,346 genera**.
   - **Time-calibrated (ultrametric):** every branch length is measured in **millions of years (Ma)**, and every living species sits at the exact same distance from the root (`400.8 Ma`, the vascular plant root).
   - **Strength:** Enables exact divergence-time patristic distances (Ma) and exact **EDGE Evolutionary Distinctiveness (Ma)** at both species and genus level.
   - **Limitation:** Built largely from public GenBank markers (plastid + ITS); fine-scale backbone relationships in some tropical families can be less resolved than phylogenomic trees.

2. **Kew Tree of Life Release 4.0** *(Zuntini et al. 2024, Nature; April 2026 Release 4.0, Royal Botanic Gardens, Kew)*:
   - Built from **353 universal nuclear genes** (Angiosperms353) across **20,485 species** and **12,249 genera** — matching **93.5%** of our MiniFlora genera, **94.7%** of our African Orchidaceae genera, and **90.0%** of our Annonaceae genera.
   - **Strength:** Gold-standard phylogenomic topology; independent cross-check on `GBOTB` using node-step cladistic distance (number of internal branches separating two genera).

### The Anti-Circularity Problem (Why Controls Matter)
Our primary model (`miniflora_3orders`, trained on 26 families / 566 genera / 4,934 species across Ericales, Sapindales, and Gentianales) was trained with **hierarchical auxiliary heads** predicting species, genus, and family.

> **Critical methodological warning:** If you only measure correlation between embeddings and phylogeny *across* all 26 trained families, part of that correlation is trivially expected — the model was *told* which species share a genus and which genera share a family!

To prove whether the network genuinely captures **unsupervised evolutionary signal** (morphological homology rather than memorized taxonomy), we enforce **three strict anti-circularity controls**:
1. **Within-family genus pairs:** Restrict comparisons to genera *inside the same family* (e.g., 149 Rubiaceae genera). The model was never given subfamily or tribe labels, so any correlation with phylogeny must come from morphology alone.
2. **Within-genus species pairs:** Restrict comparisons to species *inside the same genus* (e.g., 25 *Diospyros* species). The model was never given subgenus or section labels.
3. **Zero-shot unseen clades:** Pass **completely unseen families/orders** through the frozen `miniflora_3orders` backbone — specifically **Annonaceae** (Order Magnoliales, a basal magnoliid clade never seen in training) and **Orchidaceae** (monocots, evaluated *before* orchid fine-tuning) — and benchmark directly against **BioCLIP 2** (which *was* trained on TreeOfLife-200M taxonomic text).

---

## 3. Measure 1: Linnaean Taxonomic Distance

The simplest evolutionary proxy assigns an integer step distance $d_{\text{tax}}$ based on the lowest shared Linnaean rank:

| Step | Taxonomic Relationship | Median Cosine Dist. | Interquartile Range (IQR) | Sampled Pairs (`miniflora_3orders`) |
|---:|---|---:|---:|---:|
| **0** | Same species | **0.249** | `0.185 – 0.322` | 9,167 |
| **1** | Same genus, different species | **0.423** | `0.339 – 0.502` | 196,427 |
| **2** | Same family, different genus | **0.606** | `0.553 – 0.655` | 2,934,358 |
| **3** | Same order, different family | **0.682** | `0.634 – 0.730` | 4,471,205 |
| **4** | Different order | **0.701** | `0.654 – 0.752` | 10,385,843 |

*(See Panel A of [phylo_taxo_comparison.png](phylo_taxo_comparison.png).)*

**Interpretation:** Embedding distance rises steeply and monotonically across every rank from species $\to$ genus (`+0.174`) $\to$ family (`+0.183`) $\to$ order (`+0.076`), then plateaus near `~0.70` across orders. Why the plateau? In high-dimensional geometry, unrelated classes become nearly orthogonal; once two plants belong to different angiosperm orders, they share almost no specialized diagnostic morphology, so cosine distance saturates. Notably, the jump from **same family $\to$ same order (`+0.076`)** occurs even though the model had **no order-level loss head** during training!

---

## 4. Measure 2: Patristic Phylogenetic Distance, Mantel Tests & Cophenetic Correlation

### Patristic Distance (Ma)
Given two tips $i$ and $j$ on a dated phylogenetic tree with Lowest Common Ancestor $\text{LCA}(i, j)$, the **patristic distance** is the total branch length along the unique path connecting them:

$$d_{\text{pat}}(i, j) = \text{dist}(\text{root}, i) + \text{dist}(\text{root}, j) - 2 \cdot \text{dist}\bigl(\text{root}, \text{LCA}(i, j)\bigr)$$

Because `GBOTB.extended.WCVP` is ultrametric, $d_{\text{pat}}(i, j) = 2 \times \text{divergence age (Ma)}$. For example:
- *Diospyros* vs. *Euclea* (same family Ebenaceae): **$41.8\text{ Ma}$** (common ancestor $\approx 20.9\text{ Ma}$ ago).
- *Psychotria* vs. *Pavetta* (different subfamilies of Rubiaceae): **$99.5\text{ Ma}$** ($\approx 49.7\text{ Ma}$ ago).
- *Diospyros* vs. *Psychotria* (Ericales vs. Gentianales): **$224.7\text{ Ma}$** ($\approx 112.3\text{ Ma}$ ago).

We compute both the **$n \times n$ visual distance matrix** $\mathbf{D}_{\text{emb}}$ and the **$n \times n$ phylogenetic distance matrix** $\mathbf{D}_{\text{phy}}$, and compare their upper triangles (all $\binom{n}{2}$ unique taxon pairs).

### Why Ordinary p-Values Fail — and How the Mantel Test Works
If you have $n = 376$ genera, there are $\binom{376}{2} = 70,500$ pairs — **but those pairs are NOT statistically independent!** Every pair involving *Diospyros* shares the same *Diospyros* embedding and phylogenetic branches. Plugging $N = 70,500$ into a standard Pearson $p$-value formula massively overstates significance.

The **Mantel test** (Mantel 1967) solves this via permutation:
1. Compute the observed correlation $r_{\text{obs}}$ (Pearson $r$ and Spearman rank $\rho$) between the upper triangles of $\mathbf{D}_{\text{emb}}$ and $\mathbf{D}_{\text{phy}}$.
2. Repeatedly permute the taxon labels randomly (simultaneously shuffling both rows and columns of $\mathbf{D}_{\text{phy}}$, preserving its tree structure while breaking the link to $\mathbf{D}_{\text{emb}}$) and recompute $r_{\text{perm}}$.
3. The permutation $p$-value is the fraction of random shuffles with $r_{\text{perm}} \ge r_{\text{obs}}$ (with 499 permutations, the minimum possible $p = 1/500 = 0.0020$).

### Hierarchical Clustering (UPGMA vs. Ward) & Cophenetic Correlation
A flat distance matrix isn't a tree. To compare our **cluster dendrograms** directly against a phylogeny, we convert $\mathbf{D}_{\text{emb}}$ into a rooted hierarchical tree using:
- **UPGMA (average linkage):** merges clusters by mean pairwise distance — produces an **ultrametric tree** directly analogous to a molecular-clock phylogeny.
- **Ward's method:** merges clusters minimizing within-cluster variance — often sharper at recovering compact taxonomic clades (like Rubiaceae tribes).

From the resulting visual dendrogram, we read off the **cophenetic distance** $c(i, j)$ — the merge height at which taxa $i$ and $j$ first join in the cluster tree — and correlate the cophenetic matrix $\mathbf{C}_{\text{emb}}$ with the true phylogenetic patristic matrix $\mathbf{D}_{\text{phy}}$ (**cophenetic correlation**).

We also report a very intuitive local metric: **Visual 1NN Phylogenetic Distance** — take each taxon's #1 closest neighbor in visual embedding space, look up how far apart they are in millions of years on the true phylogeny, and compare against the median distance to a random taxon.

### Results Across Taxonomic Scales & Zero-Shot Unseen Clades
*(See Panel B of [phylo_taxo_comparison.png](phylo_taxo_comparison.png).)*

| Scale / Clade | Control Status | GBOTB Mantel $r$ ($\rho$) | Cluster Coph. $r$ | Kew ToL 4.0 $r$ | Visual 1NN Phylo Dist (vs. Random) |
|---|---|---:|---:|---:|---:|
| **MiniFlora 3-Orders** (`376` gen) | Trained fam/gen | **0.575** (0.520) | **0.786** (UPGMA) | **0.387** (`464` gen) | **32.0 Ma** vs 224.7 Ma (`80.6%` in top 10%) |
| **Rubiaceae** (`149` gen) | **Within-family** (0 tribe labels) | **0.264** (0.259) | **0.575** (Ward) | — | **16.4 Ma** vs 70.4 Ma (`59.1%` in top 10%) |
| **Apocynaceae** (`77` gen) | **Within-family** (0 tribe labels) | **0.317** (0.283) | **0.341** (Ward) | — | **21.6 Ma** vs 43.8 Ma (`44.2%` in top 10%) |
| **Rutaceae / Anacard. / Sapind.** | **Within-family** (0 tribe labels) | 0.20–0.27 | 0.18–0.25 | **0.386 / 0.342 / 0.305** | *Kew 353-gene tree > GBOTB!* |
| **Within single genera** | **Within-genus** (0 subgenus labels) | *Pentanisia* **+0.534**, *Manilkara* **+0.451**, *Tabernaem.* **+0.379**, *Diospyros* **+0.291** ($p=0.004$) | — | — | *Erica* (`193` spp, **$r=+0.011$**, n.s.) |
| **UNSEEN Annonaceae** (`35` gen) | **100% Zero-Shot** (`miniflora`) | **0.385 (0.442)** | **0.370** (UPGMA) | 0.196 ($p=0.03$) | Within-gen spp $\rho$ = **0.438** (`13.8 Ma` 1NN) |
| **UNSEEN Annonaceae** (`35` gen) | **BioCLIP 2** (TreeOfLife text) | 0.360 (0.374) | 0.313 (UPGMA) | 0.222 ($p=0.006$) | Within-gen spp $\rho$ = 0.362 (`12.9 Ma` 1NN) |
| **Orchidaceae** (`294` spp) | **Zero-Shot** (`miniflora`) | 0.310 (0.282) | 0.584 (Ward) | 0.216 (`78` gen) | `12.3 Ma` (`64.3%` in top 10%) |
| **Orchidaceae** (`294` spp) | **Fine-Tuned** (`orchid_ft640`) | **0.447** (0.406) | **0.656** (UPGMA) | 0.264 (`78` gen) | **`9.9 Ma`** (**`77.6%`** in top 10%) |
| **Orchidaceae** (`294` spp) | **BioCLIP 2** (TreeOfLife text) | **0.567** (0.539) | **0.835** (Ward) | **0.450** (`78` gen) | `10.5 Ma` (`68.7%` in top 10%) |

**Four key takeaways from these numbers:**
1. **Phylogenetic signal is genuinely morphological, not circular:** Every major family tested shows significant positive correlation *inside* the family (with zero tribe/subfamily labels trained), and many individual genera (*Diospyros*, *Pentanisia*, *Manilkara*, *Tabernaemontana*, *Ixora*, *Galium*, *Pauridiantha*) show significant positive correlation *among congeneric species* (zero subgenus labels trained).
2. **Better phylogenies give stronger correlations:** Inside Sapindales families (Rutaceae, Anacardiaceae, Sapindaceae), switching from legacy-marker `GBOTB` to the 353-nuclear-gene **Kew Tree of Life 4.0** increases Mantel correlation substantially (`0.20 → 0.39` in Rutaceae; `0.19 → 0.34` in Anacardiaceae) — a classic sign that some "disagreement" with `GBOTB` is actually phylogenetic error in the legacy tree, not visual error in the model!
3. **Why *Erica* ($r = +0.011$) is the exception that proves the rule:** In our 193-species Cape Floristic Region *Erica* clade (median divergence only `9.2 Ma`), embedding distance does *not* track phylogeny at all. That reflects real evolutionary biology: *Erica* underwent an explosive radiation with pervasive homoplasy (convergence in needle-like ericoid leaves and pollinator-driven floral tubes across independent subclades).
4. **Image-only fine-tuning vs. text-supervised BioCLIP 2:** On **completely unseen dicot Annonaceae**, our image-only `miniflora_3orders` backbone **outperforms BioCLIP 2** in phylogenetic fidelity ($\rho = 0.442$ vs. $0.374$; within-genus species $\rho = 0.438$ vs. $0.362$), showing that high-resolution (`640 px`) vegetative/venation features generalize phylogenetically across woody dicot orders better than low-res (`224 px`) text-image pretraining. Conversely, on **monocot Orchidaceae**, BioCLIP 2's explicit TreeOfLife taxonomic text supervision gives stronger deep-clade correlation ($r = 0.567$), while fine-tuning our high-res backbone on orchids (`orchid_ft640`) outperforms BioCLIP 2 at fine-scale phylogenetic nearest neighbors (`9.9 Ma`, `77.6%` in top-10% vs. `68.7%`).

---

## 5. Measure 3: EDGE Evolutionary Distinctiveness (ED) vs. Visual Distinctiveness (MD)

### Fair-Proportion ED & Equal-Splits ED
In conservation biology, the **EDGE of Existence** programme (*Evolutionarily Distinct and Globally Endangered*; Isaac et al. 2007; Forest et al. 2018; EDGE2 Gumbs et al. 2023) asks: *how much unique evolutionary history does a single species or genus represent?*

Given a dated phylogeny, the total sum of all branch lengths is its **Phylogenetic Diversity (PD)** (for `GBOTB.extended.WCVP`, $\text{PD} = 497,816.49\text{ Ma}$). **Fair-Proportion Evolutionary Distinctiveness ($\text{ED}_{\text{FP}}$)** partitions that total evolutionary history fairly among all living tips: every branch $e$ of length $L_e$ (in Ma) is divided equally among the $n_e$ living species that descend from it, and a species' ED is the sum of its shares along the path from root to tip:

$$\text{ED}_{\text{FP}}(i) = \sum_{e \in \text{path}(\text{root} \to i)} \frac{L_e}{n_e}$$

A closely related alternative, **Equal-Splits ED ($\text{ED}_{\text{ES}}$)** (Redding & Mooers 2006), divides each ancestral branch equally at every bifurcation rather than by total descendant count ($\prod \text{deg}(w)$). Both satisfy the exact conservation accounting identity:

$$\sum_{i=1}^{N} \text{ED}_{\text{FP}}(i) = \sum_{i=1}^{N} \text{ED}_{\text{ES}}(i) = \text{PD}$$

*(We verified this identity to machine precision on all 73,013 tips of `GBOTB.extended.WCVP` before running any analyses.)*

- **High ED** (e.g., *Roridula* = `84.9 Ma`, *Meiocarpidium* = `52.5 Ma`): a deep, ancient, species-poor or monotypic lineage with no close living relatives.
- **Low ED** (e.g., *Uvaria* = `5.0 Ma`, *Hyperacanthus* = `1.1 Ma`): sits inside a young, speciose radiation sharing almost all of its ancestral branches with dozens of close relatives.

We computed **both** *global* ED (on the full 73,013-tip global tree, reflecting true worldwide evolutionary isolation) and *clade-local* ED (on the pruned African subtree of the taxa being analyzed).

### Measuring Visual / Morphological Distinctiveness (MD)
To ask whether evolutionarily isolated taxa are also **visually isolated**, we constructed three direct visual analogues of ED from our held-out genus centroids:

1. **Visual Tree Fair-Proportion Distinctiveness ($\text{MD}_{\text{FP}}$):** Build an ultrametric UPGMA dendrogram from the pairwise visual cosine-distance matrix $\mathbf{D}_{\text{emb}}$, then apply the **exact same Isaac et al. (2007) Fair-Proportion formula** $\sum L_e / n_e$ to the visual cluster tree! This puts evolutionary isolation and visual isolation into the exact same mathematical framework.
2. **Nearest-Neighbor Visual Isolation ($d_{\text{1NN}}$ & $d_{\text{5NN}}$):** Cosine distance to the single closest (or 5 closest) other genera in embedding space.
3. **Mean Visual Isolation ($d_{\text{mean}}$):** Average cosine distance to all other genera in the set.

### Controlling for Sample-Size Confounding (Partial Spearman Correlation)
> **An essential statistical sanity check:** When you average only $n = 3$ noisy herbarium sheet vectors to form a genus centroid, random sampling variance pushes that centroid slightly farther away from other centroids than a genus averaged over $n = 300$ sheets!

Sure enough, checking this explicitly revealed that held-out sheet count `n_sheets` correlates negatively with raw visual distance ($\rho = -0.37$ to $-0.48$) and slightly negatively with global ED ($\rho = -0.18$, because rare/monotypic relicts also tend to have fewer herbarium specimens!). Without controlling for sample size, a naive correlation between ED and MD would be partly inflated by specimen count.

We therefore computed **partial Spearman rank correlations**: rank-transform ED, MD, and `n_sheets`, regress out the linear effect of rank(`n_sheets`) from both rank(ED) and rank(MD), and correlate the residuals. We also repeated the test strictly on **well-sampled genera ($n \ge 15$ held-out sheets)** AND after **simultaneously removing both family identity (26 family dummy variables) and `n_sheets`**.

### Results & The Three Botanical Quadrants of ED vs. MD
*(See Panels C & D of [phylo_taxo_comparison.png](phylo_taxo_comparison.png).)*

The relationship between evolutionary distinctiveness and visual distinctiveness **survives every confounder control**:

| Dataset | Comparison | Raw Spearman $\rho$ | Partial $\rho$ (controlling `n_sheets`) | Strictest Control |
|---|---|---:|---:|---|
| **MiniFlora (`376` gen)** | Global `ED_FP` vs. Visual Mean Isolation | **+0.513** ($p=1.2\times 10^{-26}$) | **+0.490** ($p=4.8\times 10^{-24}$) | Well-sampled ($n\ge 15$): **+0.586**; Within-fam + `n`: **+0.198** ($p=1.1\times 10^{-4}$) |
| **MiniFlora (`376` gen)** | Local `ED_FP` vs. Visual Tree `MD_FP` | **+0.315** ($p=4.3\times 10^{-10}$) | **+0.317** ($p=3.2\times 10^{-10}$) | Within-fam + `n`: **+0.146** ($p=0.0045$); `1NN`: **+0.200** ($p=9.4\times 10^{-5}$) |
| **Rubiaceae only (`149` gen)** | Local `ED_FP` vs. Visual `1NN` | **+0.286** ($p=4.2\times 10^{-4}$) | — | Single family (zero family confound) |
| **ZERO-SHOT Annonaceae (`35` gen)** | Global `ED_FP` vs. Visual Tree `MD_FP` | **+0.631** ($p=4.8\times 10^{-5}$) | **+0.389** ($p=0.021$) | `1NN` partial(-`n`): **+0.410** ($p=0.015$) |

**Why the zero-shot Annonaceae result (Panel D) is remarkable:** Without ever seeing a single Annonaceae sheet during training, our model ranks the monotypic basal relict ***Meiocarpidium*** (its own basal subfamily, Global ED `52.5 Ma`, `56` sheets) as **#1 most visually isolated** of all 35 African Annonaceae genera (`MD_FP = 0.158`, `1NN = 0.228`), followed closely by narrow monotypic relicts ***Mwasumbia*** (`28.8 Ma`) and ***Pseudartabotrys*** (`22.7 Ma`). At the opposite extreme, it pairs the recently split sister genera ***Polyalthia* & *Greenwayodendron*** as each other's closest visual neighbor (`1NN = 0.047`) and packs speciose low-ED crown radiations (*Uvaria*, *Friesodielsia*, *Isolona*, *Monodora*, *Artabotrys*, ED `3.9–5.0 Ma`) tightly together.

**Where ED and MD diverge tells real evolutionary stories (Panel C quadrants):**
1. **High ED + High MD (*Ancient & Visually Unique Relicts*):** Lineages that are both evolutionarily ancient and morphologically unmistakable — *Roridula* (`84.9 Ma`, Cape endemic sticky-leaved flypaper shrub), *Styrax*, *Impatiens*, *Cobaea*, *Ternstroemia*, *Diospyros*, *Euclea*, and *Meiocarpidium*.
2. **High ED + Low MD (*Ancient Convergent Lineages*):** Almost exclusively **pinnate-leaved rainforest canopy timber trees in Meliaceae & Sapindaceae** (*Trichilia*, *Lovoa*, *Leplaea*, *Entandrophragma*, *Khaya*, *Zanha*). Despite deep Paleogene/Cretaceous divergence (`20–40 Ma` ED), ecological convergence onto compound-leaved rainforest canopy architecture makes them sit tightly packed in visual space (`1NN = 0.08–0.13`).
3. **Low ED + High MD (*Young Lineages with Radical Morphology*):** Rapidly diverging, morphologically quirky **Rubiaceae** genera (*Cladoceras*, *Lamprothamnus*, *Massularia*, *Plectroniella*, *Paragenipa*, *Hyperacanthus* — young `1–4.5 Ma` ED yet high visual isolation `1NN = 0.21–0.30`).

*Conservation implication:* Just as EDGE argues that species richness misses deep evolutionary history (PD/ED), comparing ED vs. MD shows that **visual/morphological distinctiveness captures a real, complementary dimension of biodiversity** — and can flag evolutionarily isolated relicts even in clades lacking a dense molecular phylogeny!

---

## 6. Measure 4: Little / de Lutio (2022) Phylogenetic Severity of Errors

Standard machine-learning evaluation (Top-1 accuracy) is **binary and taxonomically blind**: mistaking *Diospyros physocalycina* for its close congener *Diospyros canaliculata* receives the exact same penalty (`0`) as mistaking it for an orchid or a mahogany tree.

In the *Herbarium 2021 Half-Earth Challenge* (*Frontiers in Plant Science*, 2022), **de Lutio, Damon P. Little, and colleagues** introduced **patristic phylogenetic error distance** to measure *how evolutionarily wrong* a model is when it makes a mistake:
- Correct prediction $\implies 0\text{ Ma}$.
- Wrong prediction $\implies d_{\text{pat}}(\text{true taxon}, \text{predicted taxon})$ in **millions of years (Ma)** on a dated phylogeny.
  - **Little genus-level protocol:** assigns $0\text{ Ma}$ to congeneric errors (same genus) and exact genus-pair patristic Ma to cross-genus errors.
  - **Hybrid species + genus protocol:** uses exact species-pair patristic Ma when both species are in `GBOTB`, the genus's median congeneric distance (`~7.9 Ma`) for unsequenced congeneric errors, and genus-pair Ma for cross-genus errors.

| Model & Evaluation Set | Top-1 Acc (`τ=-0.5`) | Errors in Same Genus | Errors in Same Family | Mean Error Dist. (Little / Hybrid) | Random-Class Null (Reduction) | Mean Dist. Across ALL Sheets |
|---|---:|---:|---:|---:|---:|---:|
| **`miniflora_3orders`** (`42,374` sheets, `4,934` spp) | **88.47%** | **79.8%** | **94.2%** | **13.6 Ma** / 20.5 Ma *(exact sp med 7.4 Ma)* | 183.7 Ma (**13.5× ↓**) | **1.57 Ma** / 2.37 Ma |
| **Orchidaceae Zero-Shot** (`miniflora` probe, `7,170` spp) | 76.01% | 72.8% | 100%* | 14.7 Ma / 22.3 Ma | 78.5 Ma (5.3× ↓) | 3.54 Ma / 5.36 Ma |
| **Orchidaceae Fine-Tuned** (`orchid_wds 640px`, `7,170`) | **82.69%** | **80.7%** | 100%* | **10.2 Ma** / 18.6 Ma *(exact sp med 7.7 Ma)* | 78.5 Ma (**7.7× ↓**) | **1.77 Ma** / 3.22 Ma |

*\*Orchidaceae models classify within Orchidaceae.*

**What this means in practice:** Across 4,934 species spanning three angiosperm orders, **nearly 80% of all errors stay inside the correct genus** and **94.2% stay inside the correct family**, reducing expected evolutionary error by **13.5-fold** compared to chance — down to an average of just **`1.57 Ma` per specimen** across all 42,374 held-out sheets. Even better, our specialist audit of *Diospyros* ([diospyros_misid_verdicts.csv](file:///home/ggosline/.gemini/antigravity-cli/brain/9f988d49-8fdc-4809-bb34-02b42d1fea1d/scratch/diospyros_misid_verdicts.csv)) showed that **43.2% of apparent held-out errors are actually GBIF herbarium misidentifications**, meaning the true biological error rate is even lower!

---

## 7. Synthesis & Key Caveats

**What these four analyses establish together:**
1. High-resolution (`640 px`) herbarium ViT embeddings naturally organize plant diversity into a **hierarchically faithful, phylogenetically informative geometry** — not only across trained families, but *within* families, *within* genera, and *zero-shot* on completely unseen clades like Annonaceae.
2. **Visual distinctiveness tracks EDGE Evolutionary Distinctiveness** across hundreds of genera (and zero-shot in Annonaceae), while deviations cleanly diagnose **convergent evolution** (Meliaceae/Sapindaceae canopy trees; Cape *Erica*) versus **rapid morphological divergence** (Rubiaceae).
3. **Mistakes are overwhelmingly shallow** (~80% same-genus, `1.57 Ma` average patristic error across 42k sheets), making the system safe and useful for real-world taxonomic triage.

**Four caveats a careful reader should always keep in mind:**
1. **Morphology is not DNA:** Convergent evolution (shared ecological syndromes like pinnate canopy leaves, ericoid heath leaves, or succulent stems) will always pull distant lineages closer in visual space than on a molecular tree.
2. **Herbarium sheets under-sample reproductive micro-characters:** Traditional plant systematics often splits clades using tiny floral dissections, pollen, or wood anatomy not always visible on a pressed sterile sheet — though high-res `640 px` local venation/indumentum carries surprisingly strong phylogenetic signal (see [project_summary_2026-11.md](project_summary_2026-11.md) §8).
3. **Tree incompleteness & taxonomic backbone mismatch:** `GBOTB.extended.WCVP` covers ~27–41% of African tropical species directly (and 72–88% of genera); unsequenced species fall back to genus-level age estimates, which can slightly underestimate within-genus variation. Cross-checking against Kew Tree of Life 4.0 (90–95% genus coverage) mitigates backbone error.
4. **Centroid sample-size bias:** Always control for specimen count (`n_sheets`) when correlating embedding isolation with ED or other taxon-level traits, because small-sample centroids carry higher variance.

---

## 8. Quick Glossary & Key References

| Term | Plain-English Meaning |
|---|---|
| **Cosine distance ($d_{\cos}$)** | $1 - \cos(\theta)$ between two unit-normalized embedding vectors ($0$ = identical, $1$ = orthogonal). |
| **Patristic distance (Ma)** | Total branch length (sum of evolutionary time in millions of years) along the tree path connecting two taxa. |
| **Ultrametric tree** | A dated tree where all living tips lie at the exact same distance from the root (molecular clock). |
| **Mantel test** | Permutation test for correlation between two distance matrices that properly accounts for pairwise non-independence. |
| **Cophenetic correlation** | Correlation between pairwise merge heights in a cluster dendrogram (UPGMA/Ward) and a reference distance matrix. |
| **Phylogenetic Diversity (PD)** | Total sum of branch lengths across a phylogeny (Faith 1992). |
| **Fair-Proportion ED ($\text{ED}_{\text{FP}}$)** | Each taxon's share of total PD, dividing every ancestral branch equally among all its living descendants (Isaac et al. 2007). |
| **Equal-Splits ED ($\text{ED}_{\text{ES}}$)** | Variant of ED that divides each ancestral branch equally at every branching split rather than by tip count (Redding & Mooers 2006). |
| **Partial Spearman $\rho$** | Rank correlation between $X$ and $Y$ after statistically removing the effect of a confounder $Z$ (e.g., specimen count). |

### Key References
- **de Lutio, R., Park, J. Y., Watson, K. A., D'Aronco, S., Wegner, J. D., Wieringa, J. J., Tulig, M., Pyle, R. L., Gallaher, T. J., Brown, G., Guymer, G., Franks, A., Ranatunga, D., Baba, Y., Belongie, S. J., Michelangeli, F. A., Ambrose, B. A., & Little, D. P. (2022).** *The Herbarium 2021 Half-Earth Challenge Dataset and Machine Learning Competition.* Frontiers in Plant Science, 12, 787127.
- **Faith, D. P. (1992).** *Conservation evaluation and phylogenetic diversity.* Biological Conservation, 61(1), 1–10.
- **Forest, F., Moat, J., Baloch, E., Brummitt, N. A., Bachman, S. P., Ickert-Bond, S., Hollingsworth, P. M., Liston, A., Little, D. P., Mathews, S., Rai, H., Rydin, C., Stevenson, D. W., Thomas, P., & Buerki, S. (2018).** *Gymnosperms on the EDGE.* Scientific Reports, 8, 6053.
- **Gumbs, R., Gray, C. L., Böhm, M., Burfield, I. J., Couchman, O. R., Faith, D. P., Forest, F., Hoffmann, M., Isaac, N. J. B., Jetz, W., Mace, G. M., Mooers, A. O., Safi, K., Scott, O., Steel, M., Tucker, C. M., Pearse, W. D., Owen, N. R., & Rosindell, J. (2023).** *The EDGE2 protocol: Advancing the prioritisation of Evolutionarily Distinct and Globally Endangered species for practical conservation action.* PLOS Biology, 21(2), e3001991.
- **Isaac, N. J. B., Turvey, S. T., Collen, B., Waterman, C., & Baillie, J. E. M. (2007).** *Mammals on the EDGE: Conservation priorities based on threat and phylogeny.* PLOS ONE, 2(3), e296.
- **Jin, Y., & Qian, H. (2022).** *V.PhyloMaker2: An updated and enlarged R package that can generate very large phylogenies for vascular plants.* Plant Diversity, 44(4), 335–339. *(Built on Smith & Brown 2018, American Journal of Botany.)*
- **Mantel, N. (1967).** *The detection of disease clustering and a generalized regression approach.* Cancer Research, 27(2), 209–220.
- **Zuntini, A. R., Carruthers, T., Maurin, O., Bailey, P. C., Leempoel, K., Brewer, G. E., Epitawalage, N., Françoso, E., Gallego-Paramo, B., McGinnie, C., Negrão, R., Roy, S. R., Simpson, L., Toledo Romero, E., Barber, V. M. A., Botigué, L., Clarkson, J. J., Cowan, R. S., Dodsworth, S., ... & Baker, W. J. (2024).** *Phylogenomics and the rise of the angiosperms.* Nature, 629, 843–850. *(Kew Tree of Life Release 4.0, April 2026.)*
