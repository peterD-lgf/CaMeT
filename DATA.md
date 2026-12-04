# Data provenance, download instructions and reproduction setup

This document records **where every dataset used by CaMeT comes from, how large
it is, how to obtain it, its license, and the exact command that turns it into
the processed split consumed by the training scripts.**

Large datasets are **not** redistributed in this repository. The released
`results/*.json` allow every table statistic to be recomputed without any data;
the instructions below are only needed to **re-train** models from scratch.

All processed splits are expected at paths of the form
`results/good/<DATASET>/<shift>/processed/*.pt` (relative to the repository
root), which is what `scripts/run_good_gate.py::DS` maps. A processed split is
a pair of `torch.save` objects `(data, slices)` in the PyG `InMemoryDataset`
format, with attributes `x` (9-dim atomic features), `edge_index`, `y`.

---

## 0. Environment for data construction

```bash
pip install -r requirements.txt
```

`torch_geometric` is needed **only** at construction time (the OGB / MoleculeNet
builders use `torch_geometric.data.Data` as a container). Training and
evaluation are pure PyTorch and do not import PyG.

---

## 1. GOOD benchmark — GOOD-HIV and GOOD-ZINC

- **Used for**: HIV-concept (`HIV-c`), HIV-covariate (`HIV-v`), and the ZINC
  regression analyses in the supplement.
- **Source**: GOOD benchmark (Gui et al., NeurIPS 2022, "GOOD: A Graph
  Out-of-Distribution Benchmark"). Official repository:
  `https://github.com/divelab/GOOD`. We used the HuggingFace mirror
  `https://huggingface.co/citrinegui/GOOD` (the official download links can be
  slow/unstable from some networks).
- **Files / size**: `GOODHIV.zip` ≈ 989 MB; `GOODZINC.zip` ≈ 5.4 GB.
- **Split used**: official `scaffold` split (HIV also `concept`/`covariate`
  domain definitions inside that archive). CRC of both zips verified on
  download (`unzip -t`).
- **License**: GOOD is released under the MIT license (check the archive's
  `LICENSE` file; the datasets inherit OGB/MoleculeNet terms).
- **Construction**: GOOD ships pre-processed splits; unpack into
  `data/GOOD/` and convert with the loader in `scripts/run_good_gate.py`
  (`load_split`, dataset keys `HIV`/`ZINC`). No separate `build_*.py` is needed
  beyond the format conversion already implemented in `load_split`.

---

## 2. MoleculeNet — BBBP and BACE

- **Used for**: `BBBP` and `BACE` scaffold-shift cells.
- **Source**:
  - BBBP SMILES+labels: MoleculeNet, HuggingFace mirror
    `https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_BBBP`
    (2 039 molecules).
  - BACE: MoleculeNet `bace.csv`, deepchem S3
    `https://deepchemdata.s3-us-west-2.amazonaws.com/datasets/bace.csv`
    (3.9 MB, 1 513 molecules).
- **License**: MoleculeNet data are distributed under their original sources
  (BBBP: US EPA / PubChem; BACE: PubChem). Cite MoleculeNet (Wu et al.,
  Chemical Science 2018, DOI 10.1039/C7SC02664A).
- **Why a custom split**: MoleculeNet's random/scaffold split is unsuitable
  here — for BBBP a naive group-size 80/20 scaffold split yields a test set
  that is ~100% positive. `scripts/build_bbbp.py` uses a **class-quota greedy
  scaffold assignment** giving train/test positive rates 0.764/0.768;
  `scripts/build_molnet.py` applies the same protocol to BACE (0.444/0.507).
  This is documented in the paper so "custom split" is not read as cherry
  picking.
- **Construction**:
  ```bash
  python scripts/build_bbbp.py
  python scripts/build_molnet.py --dataset BACE
  ```
  Requires RDKit (Murcko scaffold, atom features). Output:
  `results/good/BBBP/scaffold/processed/`, `results/good/BACE/scaffold/processed/`.

---

## 3. ChEMBL 29 — CHEMBL-IC50, CHEMBL-MULTI and the DrugOOD source

- **Used for**: `CHEMBL`, `CHEMBLM` (two scaffold-shift cells under a second
  chemistry) and as the **sole source** for the DrugOOD curator below.
- **Source**: ChEMBL 29 full database, EBI FTP:
  `ftp://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_29/chembl_29_sqlite.tar.gz`
  (also available over HTTPS at
  `https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_29/`).
- **Size**: archive **4 218 778 217 bytes** (~4.2 GB); unpacked sqlite 21.7 GB.
  Disk space of ~26 GB is needed for the raw + unpacked copy.
- **Integrity**: the pipeline verifies byte count vs `Content-Length`, runs
  `gzip -t`, and issues a sqlite integrity query (see `scripts/assemble_chembl.sh`).
- **License**: ChEMBL data are released under CC BY-SA 3.0 (see
  `https://www.ebi.ac.uk/chembl/`). Cite the ChEMBL 29 release.
- **Extraction**: `scripts/curate_chembl.py` selects IC50 records with
  `target_dictionary.target_type = 'SINGLE PROTEIN'` (without this filter the
  largest "targets" are Unchecked / NON-PROTEIN TARGET / cell lines MCF7,
  A549, HeLa), standard_type=`IC50`, min_pos=min_neg=60 per target → 887 655 IC50
  records, 413 targets. CHEMBL-IC50 = Nav1.7 α (CHEMBL4296), IC50 ≤ 1 μM →
  5 379 molecules. CHEMBL-MULTI = union of top-8 single-protein targets
  (33 320 molecules).
- **Download helpers** (resumable, throttled, 24-way chunked — the EBI server
  is fragile for a single 4 GB stream):
  ```bash
  # From scripts/ ; see each script header for arguments
  bash scripts/fetch_chembl.sh            # chunked download
  bash scripts/fetch_chembl_resume.sh     # resume incomplete chunks
  bash scripts/assemble_chembl.sh         # assemble + 4-way verify
  # or: bash scripts/chembl_pipeline.sh   # full orchestration
  ```
  Then `python scripts/curate_chembl.py`. Outputs feed
  `results/good/CHEMBL_IC50/scaffold/processed/` and
  `results/good/CHEMBL_MULTI/scaffold/processed/`.

---

## 4. DrugOOD — `lbap_core_ic50_scaffold`

- **Used for**: `DRUGOOD` scaffold-shift cell (official-protocol evidence).
- **Source / protocol**: DrugOOD (Ji et al., arXiv:2201.09637) official curator
  config `lbap_core_ic50_scaffold`, seed 12345. The official code's config is
  included at `external/DrugOOD/configs/curators/lbap_core_ic50_scaffold.py`
  and the curator at `external/DrugOOD/`. The underlying data are the **same**
  ChEMBL 29 sqlite from §3 — we did **not** use DrugOOD's pre-built package.
- **Size**: 141 814 rows / 98 719 unique molecules → train 22 304,
  ood_test 19 709 (plus iid/ood val). Official `split` + `statistics` JSON are
  preserved verbatim as `results/drugood/lbap_core_ic50_scaffold.json`.
- **License**: DrugOOD code is MIT; the derived data inherit ChEMBL CC BY-SA 3.0.
- **Three equivalence caveats** (must be stated when describing this as
  "rebuilt by the official curator", not "official released dataset"):
  1. The official curator's `sample` filter always executes `smile_legal`
     even with an empty config (`Filter.__init__` binds it unconditionally).
     We provide a DGL stand-in at `scripts/mmcv_shim/dgl.py` that answers the
     "is the graph non-empty" check; without it every molecule is rejected.
  2. The official query loads the whole ACTIVITIES table (~16 M rows) into
     memory. We push `standard_type='IC50'` down into SQL, equivalent to
     `noises/core.py::measurement_type=['IC50']`; `--no-prefilter` reproduces
     the original query verbatim.
  3. The official curator saves separate `split` and `statistics` JSON files;
     we keep the original files unchanged as protocol artifacts.
- **Construction**:
  ```bash
  python scripts/curate_drugood.py     # ChEMBL 29 sqlite -> official split JSON
  python scripts/build_drugood.py      # split JSON -> results/good/DRUGOOD_IC50/scaffold/processed/
  ```

---

## 5. Open Graph Benchmark — ogbg-molhiv / bace / bbbp / clintox / molpcba

- **Used for**: four OGB cells (`OGBHIV`, `OGBBACE`, `OGBBBBP`, `OGBCLINTOX`)
  in Table 1; `ogbg-molpcba` in the W4 analysis.
- **Source**: OGB official datasets, `https://ogb.stanford.edu/docs/graphprop/`
  (download via `ogb` pip package / `PygGraphPropPredDataset`, or the direct
  dataset URLs listed there).
- **Size**: tens of MB (clintox, bace, bbbp) to ~1.5 GB (molpcba); molhiv ~250 MB.
- **License**: OGB datasets are MIT-licensed; each underlying dataset keeps its
  own terms (molhiv from MoleculeNet/PubChem, molpcba from PubChem).
- **Construction**: `scripts/build_ogbg.py` downloads the official scaffold
  splits and writes `results/good/OGB*/scaffold/processed/`. PyG is required
  **only here**. Source training is capped at 4 000 graphs and target
  evaluation at 2 500 to make cells differ in shift, not size.

---

## 6. Non-molecular domains (N1 cells, supplement §7.4)

| Dataset | Cells | Source | Size / license |
|---|---|---|---|
| TUDataset IMDB-BINARY | `IMDBB` (size), `IMDBBD` (density) | `https://www.chrsmrrs.com/graphkerneldatasets/IMDBBINARY.zip` | ~1 MB; TUDataset license (see archive) |
| TUDataset PROTEINS | `PROTB`, `PROTBD` | `https://www.chrsmrrs.com/graphkerneldatasets/PROTEINS.zip` | ~1 MB |
| Planetoid Cora | `CORAE` (degree, ego graphs) | `torch_geometric.datasets.Planetoid` (auto-download from `https://github.com/kimiyoung/planetoid/raw/master/data`) | ~100 MB; mixed terms |
| ogbn-arxiv | `ARXIVE` (time, ego graphs) | OGB `https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv` | ~700 MB (full graph); OGB MIT |

- **Construction**:
  ```bash
  python scripts/build_tud.py && python scripts/build_tud_prot.py
  python scripts/build_cora_ego.py && python scripts/build_arxiv_ego.py
  ```
  Ego-graph vocabularies use the structure-free `f_ego`/`f_node` features in
  `analyze_brics.py`. These cells are the real non-molecular check on the
  criterion; the paper reports them as descriptive (small n, see limitations).

---

## 7. GSC-Motif (synthetic, no download)

- **Used for**: FWER / decision-layer verification (`run_fwer.py`), the
  theory-to-practice link and `results/fwer_v12.json`.
- **Source**: generated by `ctgnn/data/gsc.py` with fixed seeds; zero external
  licensing. Regenerate with:
  ```bash
  python scripts/run_fwer.py --seeds 0,1,2,3 --supports 8,32,64,128 \
      --out results/fwer_v12.json
  ```

---

## 8. What is NOT redistributed and why

| Artifact | Size | Reason |
|---|---|---|
| `results/good/*/processed/` | ~10.8 GB | Derived from public data by the included builders; large |
| `results/drugood/chembl_29_sqlite.tar.gz` + unpacked db | ~28 GB | Third-party ChEMBL 29 release; re-download from EBI (§3) |
| `results/good_dl/` (GOOD zips) | ~233 MB (cached) | Third-party GOOD release; re-download (§1) |
| `results/cache/` (synthetic caches) | ~406 MB | Regenerated by the build scripts from fixed seeds |
| `.venv/`, `external/SuGAr`, `external/GRM` | — | Environment and exploratory baselines, not part of CaMeT |

The statistics layer (`verify_theory.py`, `make_table2.py`,
`add_cluster_robustness.py`, `add_variance.py`, `make_stats.py`) needs **only**
the released `results/*.json` and runs offline on a fresh clone.
