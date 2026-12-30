# Fixed fictional gallery: dataset attribution and scope

The optional gallery uses **synthetic-identity-faces** by **willalexm**, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Original [dataset card](https://huggingface.co/datasets/willalexm/synthetic-identity-faces) · [pinned revision](https://huggingface.co/datasets/willalexm/synthetic-identity-faces/tree/871946d0dfd1fb9a1ff82df644d3729386fb68a8) · [upstream model/component licensing notices](https://huggingface.co/datasets/willalexm/synthetic-identity-faces/blob/871946d0dfd1fb9a1ff82df644d3729386fb68a8/LICENSES.md).

The creator describes generated fictional adult faces, synthetic variants and automatically assigned identity labels. Machine labels can be mistaken; chance resemblance to real people cannot be ruled out. Upstream discourages identifying, tracking or profiling real people with this dataset. Synthetic images or variants may contain incidental third-party elements; CC BY 4.0 does not grant trademark or other third-party rights. The gallery is a local educational demonstration, not a real-person search, authentication, security, attendance or consequential decision system.

The project selects exact upstream 112×112 crop bytes (no local alteration of stored crops) and computes normalized SFace embeddings locally. We do not redistribute the source dataset, full-resolution images, model weights or synthetic gallery assets in the repository. To use the optional mode, explicitly download the small verified sample on your own computer. The only gallery assets persisted are those fixed fictional crops and the derived index; no uploaded photo, query embedding, name, identity history or custom gallery is stored.

## Reproducible subset

- Hugging Face dataset: `willalexm/synthetic-identity-faces`
- Source revision: `871946d0dfd1fb9a1ff82df644d3729386fb68a8`
- Shard: `data/train-00000-of-00007.parquet`
- Pinned shard size: 1,839,802,394 bytes. Upstream LFS SHA-256: `62e0fb10942583ef6f027eeffef6b81a382070496c4ba5cf874c5b9b8a219206` (recorded from upstream metadata; the complete shard is intentionally not downloaded or rehashed).
- Row group: 0 (135 rows); columns read: crop, identity, var, is_base, split, label_source. Full image/prompt columns are not read.
- Selection: four base references + six sample queries. All ten crop SHA-256 digests and row/label metadata are pinned in `backend/gallery.py`.

| Role | Row (0-based in row group) | Dataset fictional ID | Variant |
|---|---:|---|---|
| Reference A | 0 | id0000 | base |
| Reference B | 22 | id0001 | base |
| Reference C | 46 | id0005 | base |
| Reference D | 75 | id0008 | base |
| Query variant A | 1 | id0000 | v00 |
| Query variant B | 36 | id0001 | v16 |
| Query variant C | 48 | id0005 | v01 |
| Query variant D | 80 | id0008 | v04 |
| Challenging example | 24 | id0001 | v01 |
| Held-out example (identity not enrolled) | 106 | id0009 | base |

Setup requests exact HTTPS byte ranges (requires 206 with matching Content-Range, correct pinned size and allowed source host), capped at 8 MiB per range, 16 MiB per run and 24 requests. Actual tested installation requested 3,585,904 bytes across 9 requests. No full-shard fallback, arbitrary datasets, URLs or new enrollment. Intermediate row group contents are in memory; only the ten selected synthetic crops are saved. Each asset is checksum-verified prior to indexing and again on runtime startup. The index is bounded JSON with unique exact IDs and metadata, model digests, finite normalized 128-dimensional vectors, and no pickled code. Reference vectors are re-derived from the pinned crop bytes at startup, so substituting an arbitrary local index cannot change the gallery.

## Example results (not an accuracy benchmark)

An explicit known fictional sample token is the only gallery query. A separate machine-labeled variant of each enrolled fictional ID is compared against all four reference embeddings. In the tested environment:

| Sample | Closest cosine | Decision |
|---|---:|---|
| A | 0.85396 | Fictional candidate id0000 |
| B | 0.90491 | Fictional candidate id0001 |
| C | 0.75229 | Fictional candidate id0005 |
| D | 0.88745 | Fictional candidate id0008 |
| Challenging | 0.43970 | Uncertain; no ID returned |
| Held-out | 0.24857 | Unknown; no ID returned |

Thresholds are illustrative and uncalibrated: rounded top score ≤0.35 means unknown; top score ≥0.60 **and** margin over runner-up ≥0.12 means match-like; otherwise uncertain. Top/runner-up/margin are displayed at five decimal places. The chosen small sample demonstrates distinct output cases and was chosen after inspection; it is **not an independent accuracy evaluation**, and it provides no evidence about real people or larger galleries.

## Local installation

After installing the Python base packages and verified OpenCV weights:

```bash
python -m pip install -r requirements-gallery.txt
python scripts/setup_gallery.py --download-public
python scripts/setup_gallery.py --verify-local
python scripts/run_local.py
```

The first gallery command opts into bounded network reads. Verification and runtime then work offline; the app does not download any data during startup or search. The fixed `gallery-data/` directory is ignored by Git and excluded from source archives. Removing it disables gallery mode; 1:1 still works. Keep this demonstration loopback-only. No data or code has been publicly deployed by this project.
