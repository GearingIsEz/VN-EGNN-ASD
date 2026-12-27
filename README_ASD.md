# VN-EGNN: allosteric site evaluation

Run a fixed VN-EGNN checkpoint on structures with annotated allosteric sites. The scripts measure pocket localization without training or a Weights & Biases (W&B) login.

**Already set up?** [Quick start](#quick-start) · [Results and output paths](#results) · [Nine project files](#file-guide) · [Optional checks](#optional-checks)

## Setup

Run the commands in **PowerShell from the VN-EGNN repository root**, the folder containing `scripts/`, `src/` and `configs/`. Merge the companion ZIP into the [VN-EGNN repository](https://github.com/ml-jku/vnegnn). It includes this guide and the nine additions only.

Supply these two files:

| Repository path | What to put there |
| --- | --- |
| `data/vnegnn/asd/asd_data.csv` | Original ASD annotations. The script reads `pdb_id`, `ligand_id`, `num_pockets`, `pocket_centers` and `allosteric`. |
| `checkpoints/best_zero_shot.ckpt` | Trusted Lightning checkpoint with the VN-EGNN weights and configuration. |

Preparation downloads missing PDB structures and ESM-2 weights and creates the protein folders and NPZ files. `--depth unused-zero` skips MSMS because this backbone ignores residue depth. COACH420 is optional.

<details>
<summary><strong>New Python installation?</strong> Expand for a Windows setup example.</summary>

Use a 64-bit Python interpreter, for example Python 3.12. Skip these installs if your VN-EGNN setup already works. The commands below target PyTorch 2.13.0. Choose **one** build: `cu126` for a compatible NVIDIA GPU or `cpu` for CPU only.

```powershell
$build = "cu126"
python -m pip install torch==2.13.0 --index-url "https://download.pytorch.org/whl/$build"
python -m pip install torch-geometric==2.8.0.post1 numpy scipy biopython fair-esm scikit-learn lightning hydra-core omegaconf einops joblib tqdm rich wandb
python -m pip install --only-binary=:all: "pyg_lib>=0.6.0" -f "https://data.pyg.org/whl/torch-2.13.0+${build}.html"
```

The graph builder uses `radius_graph`. Its extension must match **the installed PyTorch build**. For a different version, use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) and [PyG wheel table](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). The `fair-esm` package supplies the `esm` import. The repository imports `wandb` even though the local evaluator reads the checkpoint directly.

</details>

**Repository import fix:** If you get `No module named 'src.models.utils'`, check `src/models/vnegnn/vnegnn.py`. In the [project revision](https://github.com/ml-jku/vnegnn/tree/1d1f922cb9f015d4793e7804cbc9b8b248c68498), `CoorsNorm` lives in the adjacent `utils.py`. Change the import in `vnegnn.py` to `from .utils import CoorsNorm`.

## Quick start

Use the same PowerShell session throughout. Set `$device` to `cpu` if the check prints `False`.

```powershell
python -c "import torch, torch_geometric, esm; print('CUDA available:', torch.cuda.is_available())"
$device = "cuda"
$asdCsv = "data/vnegnn/asd/asd_data.csv"
$asdRoot = "data/vnegnn/asd_full"
```

**1. Prepare once, in a fresh folder.** Skip this step if `$asdRoot/splits/test_ids_asd` already lists your structures. Repeating preparation clears that list. Use the existing data root if yours differs.

```powershell
python scripts/prepare_asd.py --stage all --csv $asdCsv --root $asdRoot --depth unused-zero --match-tolerance 2.0 --device $device
```

**2. Evaluate and read the scores.** Continue once `Evaluation-ready` shows a nonzero count. This runs the full validated split and displays Top M.

```powershell
$asdOut = "logs/asd_full_$(Get-Date -Format yyyyMMdd_HHmmss)"
python scripts/evaluate_asd_local.py --root $asdRoot --split-file splits/test_ids_asd --checkpoint checkpoints/best_zero_shot.ckpt --device $device --seed 42 --threshold 4.0 --output $asdOut
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed. Check the console and run.json." }
Get-Content "$asdOut/run.json" -Raw | ConvertFrom-Json | Select-Object status, split_size, subset
(Get-Content "$asdOut/metrics_summary.json" -Raw | ConvertFrom-Json).topM
```

`--split-file` is relative to `--root`. For a quick inference check on prepared data, append `--limit 1` to the evaluator and use a new output directory. Without `--output`, it creates `logs/asd_local_<timestamp>/`. An explicit output directory must **not already exist**.

<details>
<summary><strong>Optional first run:</strong> check one known structure (4BXC) in a separate folder.</summary>

```powershell
python scripts/prepare_asd.py --stage all --csv $asdCsv --root data/vnegnn/asd_demo --ids 4BXC --depth unused-zero --match-tolerance 2.0 --device $device
python scripts/check_asd_loader.py --root data/vnegnn/asd_demo
python scripts/evaluate_asd_local.py --root data/vnegnn/asd_demo --device $device
```

The original 4BXC run had two sites, six ranked pockets and zero hits. A completed run with zero hits is valid. The first CSV structure failed matching, so use `--ids 4BXC` rather than `--limit 1` during preparation.

</details>

<details>
<summary><strong>Run in stages or resume</strong> instead of using <code>--stage all</code></summary>

Run both steps for new inputs. If geometry is ready, start at `embeddings`. It recomputes features for all selected structures. `--overwrite` during preparation replaces generated folders, including old embeddings.

```powershell
python scripts/prepare_asd.py --stage prepare --csv $asdCsv --root $asdRoot --depth unused-zero --match-tolerance 2.0
python scripts/prepare_asd.py --stage embeddings --csv $asdCsv --root $asdRoot --device $device
(Get-Content "$asdRoot/splits/test_ids_asd").Count
```

- **Prepare** groups rows with `allosteric=1` by PDB ID and preserves the CSV centers. Each site must match a unique ligand copy within **2 Å** using the ligand or contact-atom centroid. Unresolved structures are recorded in `preparation_report.json`. This is a geometric check, not proof that each ligand copy is allosteric.
- **Embeddings** computes ESM-2 features per chain, validates them and writes the final test IDs.

To rebuild the test list from existing files **without recomputing embeddings**, run:

```powershell
python scripts/prepare_asd.py --stage validate --csv $asdCsv --root $asdRoot
```

</details>

<details>
<summary><strong>Check the loader and checkpoint</strong> before a large evaluation</summary>

Check every input and the first graph batch, then load the checkpoint without predicting.

```powershell
python scripts/check_asd_loader.py --root $asdRoot
python scripts/evaluate_asd_local.py --root $asdRoot --device $device --check-only
```

If `radius_graph` fails, check that `pyg_lib` matches PyTorch and its CPU/CUDA build. For a graph cache mismatch, rerun the first command with `--force-reload`.

</details>

## Results

Open **`$asdOut/metrics_summary.json`** for the scores. Check `run.json` first: `status` must be `complete`. A failed run can leave partial CSVs, and `--check-only` produces metadata only.

The terminal prints **Top M**: take the M highest-ranked pockets for a structure with M reference sites, or all pockets if fewer are available. The JSON also includes `top1`, `top3`, `top5`, `topM_plus2` and `all`. Rates are fractions: multiply by 100 for percentages.

**Reference run:** 1,765 PDB entries had positive annotations. Preprocessing excluded 536; the checkpoint evaluated **1,229 structures with 2,785 sites**. Exclusions are not model misses. These are comparison values for the supplied data and weights, not required outputs for a subset.

| Top M at ≤ 4 Å | Site-weighted | Protein-weighted |
| --- | ---: | ---: |
| DCC: nearest prediction to the annotated center | 11.02% (307/2,785) | 18.07% |
| DCA: nearest prediction to any matched ligand atom | 17.20% (479/2,785) | 26.32% |

Each reference site is scored independently. Site weighting gives every site equal weight. Protein weighting averages the fraction of sites found in each structure. The **4 Å** scoring threshold is separate from the **2 Å** preprocessing tolerance.

### Where files are written

With the commands above, `$asdRoot` is `data/vnegnn/asd_full/` and `$asdOut` is `logs/asd_full_<timestamp>/`.

| Location | Contents |
| --- | --- |
| `$asdRoot/sources/` | Original downloaded PDB files. |
| `$asdRoot/raw/<PDB_ID>/` | `protein.pdb`, `binding.npz`, `embeddings.npz` and `metadata.json` for each ready structure. |
| `$asdRoot/preparation_report.json` | Preparation status and reasons for exclusions. |
| `$asdRoot/splits/` | `prepared_ids_asd` lists prepared structures. `test_ids_asd` lists validated structures. Both are text files, not folders. |
| `$asdRoot/processed/` | Cached graphs created by the loader. |
| `$asdOut/run.json`, `checkpoint_backbone.json`, `evaluated_ids.txt` | Run status, model settings and selected structures. |
| `$asdOut/predictions_raw.csv`, `predictions_ranked.csv` | Virtual-node coordinates and confidence scores before and after clustering and ranking. |
| `$asdOut/metrics_per_site.csv`, `metrics_per_protein.csv` | Distances and hits per site, plus success rates per structure and budget. |
| `$asdOut/metrics_summary.json` | Aggregate DCC and DCA success rates for all six budgets. |

## File guide

Use these exact filenames, without download suffixes such as `(1)`.

| File | Role |
| --- | --- |
| [scripts/prepare_asd.py](scripts/prepare_asd.py) | Fetches structures, matches annotated sites, computes ESM-2 embeddings and writes the test split. |
| [scripts/check_asd_loader.py](scripts/check_asd_loader.py) | Checks prepared inputs and the first graph batch. Use `--inputs-only` to skip graph construction. |
| [scripts/evaluate_asd_local.py](scripts/evaluate_asd_local.py) | Loads the local checkpoint, runs inference and saves predictions and metrics. |
| [scripts/asd_eval_metrics.py](scripts/asd_eval_metrics.py) | Clusters and ranks pockets, scores sites and calculates both weighted averages. |
| [scripts/audit_asd_matching.py](scripts/audit_asd_matching.py) | Diagnoses missing or ambiguous ligand matches at 1–4 Å without changing the annotations. |
| [scripts/coach420_control.py](scripts/coach420_control.py) | Prepares a fixed COACH420 sample for a separate control run. |
| [src/datasets/asd_dataset.py](src/datasets/asd_dataset.py) | Builds or reuses VN-EGNN graphs and supplies ordered test and prediction batches. |
| [src/datasets/asd_validation.py](src/datasets/asd_validation.py) | Checks split IDs and NPZ arrays, then fingerprints the inputs for the graph cache. |
| [configs/data/asd.yaml](configs/data/asd.yaml) | Hydra configuration for the ASD data module. The local commands above configure it directly and do not read this YAML. |

## Optional checks

<details>
<summary><strong>Audit ligand matching</strong> on the first 20 annotated structures</summary>

```powershell
python scripts/audit_asd_matching.py --csv $asdCsv --sources "$asdRoot/sources" --limit 20 --output logs/asd_matching_audit20
```

Use a new output directory. Read `matching_audit.json` for structure-level decisions and `matching_per_site.csv` for candidate distances when sites were audited. The audit starts from the CSV, so it includes attempts that did not enter the test split.

</details>

<details>
<summary><strong>COACH420 control</strong> with the same checkpoint and evaluator</summary>

This requires the repository's `scripts/extract_binding_info.py`, its dependencies (`click`, `rootutils`, `rdkit`), and the COACH420 data under `data/vnegnn/coach420/`: `splits/test_ids_coach420` and `raw/<ID>/` folders containing `protein.pdb` and ligand files.

```powershell
python scripts/coach420_control.py --stage select --count 20 --seed 42
python scripts/coach420_control.py --stage prepare
python scripts/coach420_control.py --stage embeddings --device $device
python scripts/evaluate_asd_local.py --root data/vnegnn/coach420_control20 --split-file splits/test_ids_control --device $device --output logs/coach420_control20
```

Start with a new `data/vnegnn/coach420_control20/` path. It contains `validation_report.json` for the fixed sample; failed selections are not replaced. The scores are in `logs/coach420_control20/metrics_summary.json`. This checks the pipeline on a subset.

</details>
