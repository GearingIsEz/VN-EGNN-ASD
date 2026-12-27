# Check that the ASD files produced by prepare_asd.py can be loaded as
# VN-EGNN graphs before running evaluate_asd_local.py. This isolates data
# and graph construction problems without loading a checkpoint or training.
#
# Run from the repository root:
#   python scripts/check_asd_loader.py --inputs-only   # Check every NPZ pair.
#   python scripts/check_asd_loader.py                 # Also inspect one batch.
#   python scripts/check_asd_loader.py --force-reload  # Rebuild cached graphs.

import argparse
from pathlib import Path
import sys

# Running a script from scripts/ puts that folder on Python's import path.
# Add the repository root so Python can also find the project's src/ package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    """Validate the entire test split and optionally check its first graph batch."""
    # 1. Select the prepared dataset and the checks to run.
    # A relative split path is resolved from --root. Only IDs listed in that
    # file are checked, even if raw/ contains folders from earlier experiments.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data/vnegnn/asd')
    parser.add_argument('--split-file', default='splits/test_ids_asd')
    parser.add_argument('--force-reload', action='store_true')
    parser.add_argument(
        '--inputs-only',
        action='store_true',
        help='Validate NPZ files without ML dependencies',
    )
    args = parser.parse_args()

    # 2. Validate every structure before building any graphs.
    # inspect_asd checks binding.npz and embeddings.npz together. For example,
    # each residue needs one embedding, and ligand IDs must cover every site.
    # The fingerprint depends on the ordered IDs and both files for each ID.
    # The loader uses it to avoid reusing graphs after the inputs change.
    from src.datasets.asd_validation import inspect_asd

    names, fingerprint = inspect_asd(args.root, args.split_file)
    print(f'Validated input files: {len(names)} structures; fingerprint {fingerprint}')

    # Stop before importing PyTorch or the graph loader. This lets us check
    # the prepared data even if the graph dependencies are not installed.
    if args.inputs_only:
        return

    # 3. Build or load the test graphs with the same settings as the evaluator.
    import torch
    from src.datasets.asd_dataset import ASDTestDataModule
    from src.datasets.binding_dataset import GraphInfo

    # Fix PyTorch's random seed so repeated checks start from the same state.
    torch.manual_seed(42)

    # Each residue connects to at most ten neighbors within 10 Å. The eight
    # virtual nodes are candidate pocket locations. Their number is fixed,
    # regardless of how many reference sites the protein has.
    dm = ASDTestDataModule(
        root=args.root,
        split_file=args.split_file,
        graph_info=GraphInfo(
            max_neighbours=10,
            number_of_global_nodes=8,
            neigh_dist_cutoff=10,
        ),
        force_reload=args.force_reload,
    )
    dm.setup('test')

    # 4. Inspect the first batch as the evaluation code would receive it.
    # test_dataloader() returns a list of loaders. [0] selects the ASD loader;
    # next() reads its first batch, which contains one structure by default.
    batch = next(iter(dm.test_dataloader()[0]))

    # The repository calls residue nodes "atom" and virtual nodes "global_node".
    # For N residues and M annotated sites, expect N coordinate triples and
    # M reference centers. Printing both counts helps diagnose shape mismatches.
    print(f'Graph dataset: {len(dm.dataset)} structures')
    print('First batch protein IDs:', batch.protein_name)
    print('Residue feature shape:', tuple(batch['atom'].x.shape))
    print('Residue coordinate shape:', tuple(batch['atom'].pos.shape))
    print('Virtual node shape:', tuple(batch['global_node'].pos.shape))
    print('Reference center shape:', tuple(batch['atom'].bindingsite_center.shape))

    # These assertions apply to the first batch only. Run without Python's -O
    # option, which skips assertions.
    # Each residue has 1,280 ESM-2 features plus 21 one-hot entries for its
    # identity (20 standard amino acids and one slot for an unknown residue).
    assert batch['atom'].x.shape[1] == 1301
    assert batch['global_node'].pos.shape == (8, 3)

    # Catch NaN or infinite features before they propagate through the network.
    assert torch.isfinite(batch['atom'].x).all()

    # Proteins can have different numbers of sites. PyTorch Geometric creates
    # this index to say which protein in the batch owns each reference center.
    # Here we check that the loader created the index, not its individual values.
    assert hasattr(batch['atom'], 'bindingsite_center_batch')
    print('ASD loader check passed. No checkpoint loaded and no training performed.')


if __name__ == '__main__':
    main()
