# here we check that the ASD files produced by prepare_asd.py can properly be loaded as VN-EGNN graphs before running evaluate_asd_local.py

# commands:
# python scripts/check_asd_loader.py --inputs-only: check every NPZ pair
# python scripts/check_asd_loader.py: inspect one batch
# python scripts/check_asd_loader.py --force-reload: rebuild cached graphs

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(): # here we validate the entire test split and check its first graph batch

    # we select the prepared dataset and the checks to run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default = 'data/vnegnn/asd')
    parser.add_argument('--split-file', default = 'splits/test_ids_asd')
    parser.add_argument('--force-reload', action = 'store_true')
    parser.add_argument('--inputs-only', action = 'store_true', help='Validate NPZ files without ML dependencies')
    args = parser.parse_args()

    # then we validate every structure before building any graphs
    from src.datasets.asd_validation import inspect_asd
    names, fingerprint = inspect_asd(args.root, args.split_file)
    print(f'Validated input files: {len(names)} structures; fingerprint {fingerprint}')

    if args.inputs_only:
        return

    import torch
    from src.datasets.asd_dataset import ASDTestDataModule
    from src.datasets.binding_dataset import GraphInfo

    torch.manual_seed(42)

    # each residue connects to at most ten neighbors within 10A 
    # the eight virtual nodes are candidate pocket locations and their number is fixed regardless of how many reference sites the protein has
    dm = ASDTestDataModule(
        root = args.root,
        split_file = args.split_file,
        graph_info = GraphInfo(max_neighbours = 10, number_of_global_nodes = 8, neigh_dist_cutoff = 10),
        force_reload = args.force_reload)
    dm.setup('test')

    # we inspect the first batch as the evaluation code would receive it
    batch = next(iter(dm.test_dataloader()[0]))

    print(f'graph dataset: {len(dm.dataset)} structures')
    print('first batch protein IDs:', batch.protein_name)
    print('residue feature shape:', tuple(batch['atom'].x.shape))
    print('residue coordinate shape:', tuple(batch['atom'].pos.shape))
    print('virtual node shape:', tuple(batch['global_node'].pos.shape))
    print('reference center shape:', tuple(batch['atom'].bindingsite_center.shape))

    # these assertions apply to the first batch only
    # run without the -O option which skips assertions
    assert batch['atom'].x.shape[1] == 1301
    assert batch['global_node'].pos.shape == (8, 3)
    assert torch.isfinite(batch['atom'].x).all()
    assert hasattr(batch['atom'], 'bindingsite_center_batch')

    print('ASD loader check passed')

if __name__ == '__main__':
    main()
