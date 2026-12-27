# here we connects the files produced by prepare_asd.py to the VN-EGNN evaluator
# it loads protein graphs and their references without fitting a model

# the two classes are:
# ASDTestDataset: reuses the repository's graph builder and checks that conversion preserved every structure in the requested order
# ASDTestDataModule: validates the prepared inputs, creates the dataset when needed and supplies batches for testing or prediction

# check_asd_loader.py inspects the first test batch
# evaluate_asd_local.py iterates over the prediction loader to evaluate the selected structures

from pathlib import Path
import lightning as pl
from torch_geometric.loader import DataLoader

from .binding_dataset import BindingDataset
from .utils import GraphInfo
from .asd_validation import inspect_asd


# we must keep the graph dataset consistent with the requested test split


class ASDTestDataset(BindingDataset):
    @property
    
    def raw_file_names(self): # here we return the raw folder names in the order specified by the split

        # the parent class scans raw/ and can match folders by a 4-char prefix
        # but here each ID already names one folder, so using it directly also keeps unrelated folders from earlier runs out of the evaluation
        return list(self.protein_names)

    def process(self): # here we check the newly saved graphs before the loader can reuse them

        # BindingDataset reads binding.npz and embeddings.npz for each protein, builds the graphs and saves them together in a processed .pt file
        # it can log a conversion error and continue with the remaining proteins
        super().process()

        # then we inspect the graph cache just written by the parent
        # it contains the combined graph data and the slices used to recover individual graphs
        # We only need the protein names here, not any model weights
        import torch
        data, slices = torch.load(self.processed_paths[0], weights_only = False)

        # a single graph may store its ID as a string, so we wrap it in a list so that something like "4BXC" stays one ID instead of becoming 4 separate characters
        actual = (
            [data.protein_name]
            if isinstance(data.protein_name, str)
            else list(data.protein_name))

        # a count alone would miss swapped or substituted structures
        # so we compare the full ordered list so a failed conversion cannot silently change which proteins contribute to the reported success rates
        if actual != self.protein_names:
            # we then remove only the mismatched graph cache
            # the original NPZ files remain available for diagnosis and a fresh conversion
            Path(self.processed_paths[0]).unlink(missing_ok=True)
            raise RuntimeError(
                f'ASD graph conversion incomplete: expected {len(self.protein_names)}, '
                f'got {len(actual)}, see not_parsable_{self.label}.txt; '
                'fix inputs before evaluation')


class ASDTestDataModule(pl.LightningDataModule): # we provide the same ordered ASD graphs for testing and prediction

    def __init__(
        self,
        root,
        graph_info: GraphInfo,
        split_file = 'splits/test_ids_asd',
        batch_size = 1,
        num_workers = 0,
        n_jobs = 1,
        pin_memory = False,
        persistent_workers = False,
        prefetch_factor = 2,
        force_reload = False,
        random_rotations = False,
    ):
        # after that we store the input paths and loader settings, defer graph loading to setup()
        super().__init__()
        self.root = Path(root)
        self.graph_info = graph_info
        self.split_file = split_file

        # the local evaluator expects one protein per batch
        # n_jobs controls graph construction, while num_workers controls how batches are loaded
        # the defaults perform both tasks in the main process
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
            raise ValueError('invalid batch size, worker count or graph job count')

    @property
    def test_dataloader_indices(self): # we map ASD to the first and only entry in the list of test loaders
        return {'asd': 0}

    def setup(self, stage=None): # then validate the split and build or reuse its graphs on the first call
        # we must check file integrity just in case
        if stage not in (None, 'test', 'predict'):
            raise ValueError('ASDTestDataModule supports test/predict only, no fitting or validation')

        # both Lightning and the loader methods can call setup()
        # so we reuse the in-memory dataset rather than reading and hashing all files again
        # then we create a new module if the split or input files change after setup
        if self.dataset is not None:
            return

        # inspect_asd checks the split and each pair of NPZ files
        # its fingerprint captures the ordered IDs and file contents
        # BindingDataset also includes the graph settings in the cache name, so changing the inputs or graph config leads to a different cache even under the same root

        names, fingerprint = inspect_asd(self.root, self.split_file)
        dataset = ASDTestDataset(
            root = self.root,
            protein_names = names,
            graph_info = self.graph_info,
            label = f'asd_{fingerprint}',
            n_jobs = self.n_jobs,

            # we keep all edges between residues and virtual nodes
            # the fibonacci grid spreads the virtual nodes over the protein's enclosing sphere
            # its radius stays fixed for each protein, and optional rotations change the grid's orientatio (not the protein or the reference sites)

            random_rotations = self.random_rotations,
            global_node_subsample_size = 1.0,
            sampling_strategy = 'fibonacci',
            sample_radius = False,
            force_reload = self.force_reload)

        if len(dataset) != len(names):
            raise RuntimeError('ASD cached graph count differs from split, rerun with force_reload = True')
        self.dataset = dataset

    def _loader(self): # build batches in split order and keep track of each reference's protein
        self.setup('test')
        options = dict(
            batch_size = self.batch_size,
            shuffle = False,
            num_workers = self.num_workers,
            pin_memory = self.pin_memory,

            # PyTorch Geometric concatenates fields across graphs
            # follow_batch adds indices that link those rows back to their source proteins
            follow_batch = ['ligand', 'ligand_coords', 'bindingsite_center', 'ligand_ids'])

        # these options control how worker processes prepare upcoming batches
        # with no workers, the main process loads each batch itself
        if self.num_workers > 0:
            options.update(
                prefetch_factor = self.prefetch_factor,
                persistent_workers = self.persistent_workers)
        return DataLoader(self.dataset, **options)

    def test_dataloader(self): # return a list so the repository's test code can select ASD at index 0
        return [self._loader()]

    def predict_dataloader(self): # return the loader directly so the local evaluator can iterate over batches
        return self._loader()

    def train_dataloader(self):
        raise RuntimeError('ASD is evaluation-only, no training loader')

    def val_dataloader(self):
        raise RuntimeError('ASD is evaluation-only, no validation loader')
