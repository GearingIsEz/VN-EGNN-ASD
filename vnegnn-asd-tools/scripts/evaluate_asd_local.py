#!/usr/bin/env python3
"""Evaluate a trusted local VN-EGNN Lightning checkpoint; no W&B run required."""

# This script connects the prepared ASD dataset to a pretrained VN-EGNN.
# It predicts binding site locations with fixed weights, then compares them
# with the annotated allosteric sites. It does not train the model or decide
# whether a predicted pocket has an allosteric function.
#
# Start at main() to follow the evaluation:
#   1. Check the test split and record the settings for this run.
#   2. Restore the network and its coordinate scale from the checkpoint.
#   3. Build one protein graph at a time and predict candidate pocket centers.
#   4. Rank the pockets, score the sites and save the results.
#
# Run from the repository root after prepare_asd.py has validated the inputs:
#   python scripts/evaluate_asd_local.py --check-only
#   python scripts/evaluate_asd_local.py --limit 1
#   python scripts/evaluate_asd_local.py
# The last command evaluates every ID in the selected split, which may be
# smaller than the original CSV if some structures failed preprocessing.

import argparse
import csv
import hashlib
import importlib.metadata
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

# When Python runs a file in scripts/, it can find its sibling asd_eval_metrics.py.
# Add the repository root as well so imports from src/ resolve to this checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from asd_eval_metrics import ranked_pockets, site_metrics, aggregate


def sha(path):
    """Identify the exact checkpoint used, even if another file has the same name."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        # Read 1 MiB at a time rather than holding a second full copy in memory.
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Write readable run details or results, rejecting NaN and infinite values."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    """Use the first record's keys as column names and write all records so far."""
    if not rows:
        raise ValueError(f'No rows to write: {path}')
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_model(path, device):
    """Rebuild the prediction network and return it, its scale and loading details.

    The Lightning checkpoint contains both the network configuration and its
    learned weights. Reading them together lets us restore the trained network
    locally without retrieving the authors' Weights & Biases (W&B) run.
    """
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    # Load on the CPU first, regardless of the device used during training.
    # Lightning saved OmegaConf objects alongside the tensors. Reading them
    # requires Python deserialization, so use only a trusted checkpoint here.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if 'state_dict' not in checkpoint or 'hyper_parameters' not in checkpoint:
        raise ValueError('Expected Lightning checkpoint with state_dict and hyper_parameters')

    # The backbone is the part of the Lightning module that makes predictions.
    # Resolve configuration references before extracting it, as some values
    # may depend on settings elsewhere in the saved hyperparameters.
    hp = checkpoint['hyper_parameters']
    hp = OmegaConf.to_container(hp, resolve=True) if OmegaConf.is_config(hp) else dict(hp)
    backbone_cfg = hp.get('backbone')
    if backbone_cfg is None:
        raise ValueError('Checkpoint is missing backbone configuration')
    cfg = OmegaConf.create(backbone_cfg)
    if cfg.get('_target_') != 'src.models.vnegnn.VNEGNN':
        raise ValueError(f'Unexpected checkpoint backbone: {cfg.get("_target_")}')

    # An exponential moving average (EMA) can provide a second set of weights.
    # This loader only restores the ordinary backbone weights. Stop if EMA is
    # configured rather than silently evaluating a different set of parameters.
    if hp.get('ema') is not None:
        raise ValueError(
            'Checkpoint requests EMA weights; this entry point needs an explicit '
            'EMA adaptation'
        )

    # The model expects scaled coordinates. We need the same positive factor
    # to convert inputs into model units and predictions back into angstroms.
    scale = float(hp['scaling_factor'])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid checkpoint scaling factor')
    model = instantiate(cfg)

    # The saved parameter names include the Lightning wrapper ("backbone.")
    # and may include a compilation wrapper ("_orig_mod."). The standalone
    # model has neither. Remove those prefixes without changing any tensors.
    weights = {}
    ignored = []
    for key, value in checkpoint['state_dict'].items():
        if key.startswith('backbone.'):
            clean = key[len('backbone.'):].replace('_orig_mod.', '')
            # Two keys mapping to the same name would overwrite one another.
            if clean in weights:
                raise ValueError(f'Duplicate normalized parameter {clean}')
            weights[clean] = value
        else:
            ignored.append(key)

    # Strict loading also covers the confidence and segmentation heads.
    # Missing, unexpected or incompatible parameters must stop the evaluation.
    model.load_state_dict(weights, strict=True)

    # Evaluation mode disables training behavior such as dropout. Freezing the
    # parameters makes explicit that the ASD data will not update the weights.
    model = model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Save the resolved configuration and a record of what was left out so
    # another reader can check exactly which network produced the predictions.
    return model, scale, dict(
        backbone=OmegaConf.to_container(cfg, resolve=True),
        scaling_factor=scale,
        checkpoint_epoch=checkpoint.get('epoch'),
        checkpoint_global_step=checkpoint.get('global_step'),
        non_backbone_state_keys=ignored,
        weight_source='state_dict.backbone; strict load',
        compile=False,
    )


def main():
    """Run the requested checks or evaluate the selected structures and save the results."""
    # 1. Select the inputs and record the evaluation settings.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('checkpoints/best_zero_shot.ckpt'))
    p.add_argument('--root', type=Path, default=Path('data/vnegnn/asd'))
    p.add_argument('--split-file', default='splits/test_ids_asd')
    p.add_argument('--output', type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threshold', type=float, default=4.0)
    p.add_argument(
        '--limit', type=int, help='Evaluate first N split structures; marked as subset'
    )
    p.add_argument(
        '--check-only',
        action='store_true',
        help='Strict checkpoint load and input check; no predictions',
    )
    p.add_argument('--no-cluster', action='store_true')
    p.add_argument('--random-rotations', action='store_true')
    args = p.parse_args()
    if (
        args.threshold <= 0
        or not np.isfinite(args.threshold)
        or (args.limit is not None and args.limit < 1)
    ):
        p.error('Threshold and limit must be positive')

    import torch

    # Check the requested device before building any graphs. A silent CPU
    # fallback would make the recorded device and actual execution disagree.
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error(
            'CUDA unavailable in this interpreter. Use --device cpu or install a '
            'compatible CUDA build.'
        )

    # Seed each source of randomness before constructing the model and graphs.
    # This matters in particular if the initial virtual-node sphere is rotated.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    from src.datasets.asd_validation import inspect_asd

    # Inspect the entire split first. --limit takes the first N IDs in split
    # order for prediction; it does not draw a random sample or limit validation.
    names, fingerprint = inspect_asd(args.root, args.split_file)
    selected = names[:args.limit] if args.limit else names

    # Keep each run in a new directory so a quick check cannot overwrite the
    # results of a previous full evaluation.
    output = args.output or Path('logs') / (
        'asd_local_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    output.mkdir(parents=True, exist_ok=False)

    # Record both the full split's fingerprint and the IDs actually selected.
    # A reader can then distinguish a subset run from a full run on the same data.
    manifest = dict(
        status='started',
        started_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=sha(args.checkpoint),
        data_root=str(args.root.resolve()),
        split_file=args.split_file,
        input_fingerprint=fingerprint,
        split_size=len(names),
        selected_ids=selected,
        subset=len(selected) < len(names),
        device=args.device,
        seed=args.seed,
        threshold_angstrom=args.threshold,
        clustering=(
            'none' if args.no_cluster
            else 'sklearn MeanShift defaults; member-mean coordinates and confidence'
        ),
        graph=dict(neigh_dist_cutoff=10, max_neighbours=10, number_of_global_nodes=8),
        random_rotations=args.random_rotations,
        prediction_cycles=1,
        metric_policy=(
            'each reference independently covered by any selected prediction; '
            'no one-to-one matching'
        ),
        units='Angstrom; success rates are fractions in [0,1]',
        versions={
            name: importlib.metadata.version(name)
            for name in ['torch', 'torch-geometric', 'lightning', 'scikit-learn', 'numpy']
        },
    )
    write_json(output / 'run.json', manifest)

    try:
        # 2. Restore the checkpoint before spending time on graph construction.
        model, scale, details = load_model(args.checkpoint, args.device)
        manifest.update(details)
        print('Checkpoint loaded strictly; compilation disabled.', flush=True)
        write_json(output / 'checkpoint_backbone.json', details)

        # A check-only run verifies the prepared inputs and the weight shapes.
        # It stops before the data loader or the model's forward pass is tested.
        if args.check_only:
            manifest['status'] = 'checkpoint_and_inputs_checked'
            write_json(output / 'run.json', manifest)
            print(
                f'Checkpoint and {len(names)} prepared inputs checked. '
                f'No predictions. Details: {output}'
            )
            return

        # 3. Build the test graphs and run one forward pass per structure.
        from src.datasets.asd_dataset import ASDTestDataModule
        from src.datasets.binding_dataset import GraphInfo

        # Pass the exact selection to the loader without modifying the original
        # test split. Keep this list alongside the predictions for comparison.
        selected_split = output / 'evaluated_ids.txt'
        selected_split.write_text(''.join(n + '\n' for n in selected))

        # These graph settings are explicit choices, not inferred from weights.
        # Each residue has up to ten local neighbors within 10 Å. Eight virtual
        # nodes provide eight candidate centers before any clustering.
        # A batch of one lets us score each protein against its own references.
        # --random-rotations changes the sphere's starting orientation; it does
        # not repeat the prediction or average across several orientations.
        dm = ASDTestDataModule(
            root=args.root,
            split_file=str(selected_split.resolve()),
            graph_info=GraphInfo(
                max_neighbours=10, number_of_global_nodes=8, neigh_dist_cutoff=10
            ),
            batch_size=1,
            num_workers=0,
            n_jobs=1,
            random_rotations=args.random_rotations,
        )

        raw = []
        pocket_rows = []
        sites = []
        for index, batch in enumerate(dm.predict_dataloader()):
            name = batch.protein_name[0]
            if name != selected[index]:
                raise ValueError('Unexpected prediction ordering')
            batch = batch.to(args.device)

            # The graph calls residue nodes "atom" and virtual nodes "global_node".
            # Supply their features, scaled positions and three edge sets:
            # residue to residue, residue to virtual and virtual to residue.
            # The reference centers and ligand atoms are not model inputs.
            # Skip gradient tracking: we only need the predicted positions and
            # confidence scores, not the information required for backpropagation.
            with torch.inference_mode():
                _, pos, _, confidence = model(
                    batch['atom'].x,
                    batch['atom'].pos / scale,
                    batch['global_node'].x,
                    batch['global_node'].pos / scale,
                    batch['atom', 'to', 'atom'].edge_index,
                    batch['atom', 'to', 'global_node'].edge_index,
                    batch['global_node', 'to', 'atom'].edge_index,
                )

            # 4. Rank and score this protein's predictions in physical units.
            # Undo the input scaling before comparing distances with the 4 Å
            # default threshold. NumPy and the clustering code use CPU arrays.
            coords = (pos * scale).cpu().numpy()
            scores = confidence.cpu().numpy().reshape(-1)
            pockets, confs = ranked_pockets(coords, scores, clustering=not args.no_cluster)

            # Keep the original node positions as well as the ranked pockets.
            # Comparing the two shows whether clustering merged candidates or
            # shifted a predicted center. Node IDs start at 0; ranks start at 1.
            for i, (xyz, score) in enumerate(zip(coords, scores)):
                raw.append(
                    dict(
                        protein_name=name,
                        virtual_node=i,
                        x=float(xyz[0]),
                        y=float(xyz[1]),
                        z=float(xyz[2]),
                        confidence_0=float(score),
                    )
                )
            for i, (xyz, score) in enumerate(zip(pockets, confs), 1):
                pocket_rows.append(
                    dict(
                        protein_name=name,
                        rank=i,
                        x=float(xyz[0]),
                        y=float(xyz[1]),
                        z=float(xyz[2]),
                        confidence=float(score),
                    )
                )

            # Score the ranked predictions against the references saved by
            # prepare_asd.py. DCC uses the annotated center; DCA uses the atoms
            # belonging to that site. site_metrics handles all six rank budgets.
            with np.load(args.root / 'raw' / name / 'binding.npz') as b:
                sites.extend(
                    site_metrics(
                        name,
                        pockets,
                        b['binding_site_centers'],
                        b['ligand_coords'],
                        b['ligand_ids'],
                        args.threshold,
                    )
                )

            # Rewrite the accumulated rows after each protein. If a later one
            # fails, the completed predictions remain available for inspection.
            write_csv(output / 'predictions_raw.csv', raw)
            write_csv(output / 'predictions_ranked.csv', pocket_rows)
            write_csv(output / 'metrics_per_site.csv', sites)
            print(
                f'{index + 1}/{len(selected)} {name}: {len(pockets)} ranked pockets',
                flush=True,
            )

        # A loader that stopped early would leave out part of the selected
        # split. Check coverage before reporting any dataset-wide success rate.
        if len({r['protein_name'] for r in raw}) != len(selected):
            raise RuntimeError('Incomplete predictions')

        # Aggregate across all sites for the summary, then separately for each
        # protein. The latter tells us what fraction of that protein's sites
        # were found, which is more informative than a single yes/no flag.
        metrics = aggregate(sites)
        per_protein = []
        for name in selected:
            for budget, m in aggregate(
                [r for r in sites if r['protein_name'] == name]
            ).items():
                per_protein.append(
                    dict(
                        protein_name=name,
                        budget=budget,
                        num_sites=m['sites'],
                        dcc_success_rate=m['dcc_site_weighted'],
                        dca_success_rate=m['dca_site_weighted'],
                    )
                )

        # Save every budget. The console shows only Top M, where M is the
        # number of annotated sites in each protein. Rates are fractions.
        write_csv(output / 'metrics_per_protein.csv', per_protein)
        write_json(output / 'metrics_summary.json', metrics)
        manifest['status'] = 'complete'
        manifest['completed_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'run.json', manifest)
        print(json.dumps(metrics['topM'], indent=2))
        print(f'Saved results: {output}')
    except Exception as exc:
        # Mark partial output as failed and preserve the original traceback
        # so the caller can identify which step went wrong.
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        write_json(output / 'run.json', manifest)
        raise


if __name__ == '__main__':
    main()
