"""Test/prediction-only ASD integration; uses the original VN-EGNN graphs."""

# This module connects the files produced by prepare_asd.py to the VN-EGNN
# evaluator. It loads protein graphs and their references without fitting a model.
#
# Two classes divide the work:
#   1. ASDTestDataset reuses the repository's graph builder and checks that
#      conversion preserved every structure in the requested order.
#   2. ASDTestDataModule validates the prepared inputs, creates the dataset
#      when needed and supplies batches for testing or prediction.
#
# check_asd_loader.py inspects the first test batch. evaluate_asd_local.py
# iterates over the prediction loader to evaluate the selected structures.

from pathlib import Path

import lightning as pl
from torch_geometric.loader import DataLoader

from .binding_dataset import BindingDataset
from .utils import GraphInfo
from .asd_validation import inspect_asd


# 1. Keep the graph dataset consistent with the requested test split.


class ASDTestDataset(BindingDataset):
    """Build the usual VN-EGNN graphs for exactly the IDs in the ASD split."""

    @property
    def raw_file_names(self):
        """Return the raw folder names in the order specified by the split."""
        # The parent class scans raw/ and can match folders by a four-character
        # prefix. Here each ID already names one folder. Using it directly also
        # keeps unrelated folders from earlier runs out of the evaluation.
        return list(self.protein_names)

    def process(self):
        """Check the newly saved graphs before the loader can reuse them."""
        # BindingDataset reads binding.npz and embeddings.npz for each protein,
        # builds the graphs and saves them together in a processed .pt file.
        # It can log a conversion error and continue with the remaining proteins.
        super().process()

        # Inspect the graph cache just written by the parent. It contains the
        # combined graph data and the slices used to recover individual graphs.
        # We only need the protein names here, not any model weights.
        import torch

        data, slices = torch.load(self.processed_paths[0], weights_only=False)

        # A single graph may store its ID as a string. Wrap it in a list so
        # "4BXC" stays one ID instead of becoming four separate characters.
        actual = (
            [data.protein_name]
            if isinstance(data.protein_name, str)
            else list(data.protein_name)
        )

        # A count alone would miss swapped or substituted structures. Compare
        # the full ordered list so a failed conversion cannot silently change
        # which proteins contribute to the reported success rates.
        if actual != self.protein_names:
            # Remove only the mismatched graph cache. The original NPZ files
            # remain available for diagnosis and a fresh conversion.
            Path(self.processed_paths[0]).unlink(missing_ok=True)
            raise RuntimeError(
                f'ASD graph conversion incomplete: expected {len(self.protein_names)}, '
                f'got {len(actual)}. See not_parsable_{self.label}.txt; '
                'fix inputs before evaluation.'
            )


# 2. Prepare one dataset and expose it through Lightning's loader interface.


class ASDTestDataModule(pl.LightningDataModule):
    """Provide the same ordered ASD graphs for testing and prediction."""

    def __init__(
        self,
        root,
        graph_info: GraphInfo,
        split_file='splits/test_ids_asd',
        batch_size=1,
        num_workers=0,
        n_jobs=1,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=2,
        force_reload=False,
        random_rotations=False,
    ):
        """Store the input paths and loader settings; defer graph loading to setup()."""
        super().__init__()
        self.root = Path(root)
        self.graph_info = graph_info
        self.split_file = split_file

        # The local evaluator expects one protein per batch. n_jobs controls
        # graph construction, while num_workers controls how batches are loaded.
        # The defaults perform both tasks in the main process.
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.n_jobs = n_jobs
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        self.force_reload = force_reload
        self.random_rotations = random_rotations
        self.dataset = None

        if batch_size < 1 or num_workers < 0 or n_jobs < 1:
            raise ValueError('Invalid batch size, worker count or graph job count')

    @property
    def test_dataloader_indices(self):
        """Map ASD to the first and only entry in the list of test loaders."""
        return {'asd': 0}

    def setup(self, stage=None):
        """Validate the split and build or reuse its graphs on the first call."""
        # Checking file integrity is required. A separate validation split for
        # model selection is not part of this evaluation-only experiment.
        if stage not in (None, 'test', 'predict'):
            raise ValueError(
                'ASDTestDataModule supports test/predict only; no fitting or validation'
            )

        # Both Lightning and the loader methods can call setup(). Reuse the
        # in-memory dataset rather than reading and hashing all files again.
        # Create a new module if the split or input files change after setup.
        if self.dataset is not None:
            return

        # inspect_asd checks the split and each pair of NPZ files. Its fingerprint
        # captures the ordered IDs and file contents. BindingDataset also includes
        # the graph settings in the cache name, so changing the inputs or graph
        # configuration leads to a different cache even under the same root.
        names, fingerprint = inspect_asd(self.root, self.split_file)
        dataset = ASDTestDataset(
            root=self.root,
            protein_names=names,
            graph_info=self.graph_info,
            label=f'asd_{fingerprint}',
            n_jobs=self.n_jobs,
            # Keep all edges between residues and virtual nodes. The Fibonacci
            # grid spreads the virtual nodes over the protein's enclosing sphere.
            # Its radius stays fixed for each protein; optional rotations change
            # the grid's orientation, not the protein or the reference sites.
            random_rotations=self.random_rotations,
            global_node_subsample_size=1.0,
            sampling_strategy='fibonacci',
            sample_radius=False,
            force_reload=self.force_reload,
        )

        # Loading an existing cache skips process() and its ordered ID check.
        # Still verify that the graph count matches the requested split.
        if len(dataset) != len(names):
            raise RuntimeError(
                'ASD cached graph count differs from split; rerun with force_reload=True'
            )
        self.dataset = dataset

    def _loader(self):
        """Build batches in split order and keep track of each reference's protein."""
        # A script can request a loader directly without calling setup() first.
        self.setup('test')
        options = dict(
            batch_size=self.batch_size,
            # The evaluator compares each incoming protein ID with its split entry.
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            # PyTorch Geometric concatenates fields across graphs. follow_batch
            # adds indices that link those rows back to their source proteins.
            # For example, two proteins with two sites and one site respectively
            # give bindingsite_center_batch = [0, 0, 1].
            follow_batch=['ligand', 'ligand_coords', 'bindingsite_center', 'ligand_ids'],
        )

        # These options control how worker processes prepare upcoming batches.
        # With zero workers, the main process loads each batch itself.
        if self.num_workers > 0:
            options.update(
                prefetch_factor=self.prefetch_factor,
                persistent_workers=self.persistent_workers,
            )
        return DataLoader(self.dataset, **options)

    def test_dataloader(self):
        """Return a list so the repository's test code can select ASD at index 0."""
        return [self._loader()]

    def predict_dataloader(self):
        """Return the loader directly so the local evaluator can iterate over batches."""
        return self._loader()

    # Fail explicitly if a caller tries to reuse the held-out ASD structures
    # for weight updates or model selection instead of evaluating the checkpoint.
    def train_dataloader(self):
        raise RuntimeError('ASD is evaluation-only: no training loader')

    def val_dataloader(self):
        raise RuntimeError('ASD is evaluation-only: no validation loader')
