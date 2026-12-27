# here we check every structure in the requested split using only Python and NumPy

# commands: run the input checks from the repository root without building graphs:
# python scripts/check_asd_loader.py --inputs-only

# the loader uses the returned fingerprint to identify cached graphs
# the local evaluator records it in run.json to identify the inputs it checked

import hashlib
import re
from pathlib import Path

import numpy as np


def inspect_asd(root, split_file='splits/test_ids_asd'): # we return the ordered structure IDs and a fingerprint of their prepared files

    # NOTE each ID names a folder under root/raw/ containing binding.npz and embeddings.npz
    # we stop at the first invalid input rather than silently dropping a structure from the evaluation

    # read the exact set of structures requested for evaluation
    # a relative path belongs to the dataset root
    # a absolute path lets the evaluator supply a separate list for a subset without changing the split
    root = Path(root)
    split = Path(split_file)
    if not split.is_absolute():
        split = root / split

    # we then ignore blank lines but keep the ID order
    # a duplicate would give one structure extra weight, and an empty split leaves nothing to evaluate
    names = [s.strip() for s in split.read_text().splitlines() if s.strip()]

    if not names:
        raise ValueError(f'empty ASD split: {split}, you must generate and validate embeddings first')
    
    if len(set(names)) != len(names):
        raise ValueError(f'duplicate structure IDs in {split}')

    # each entry must name a single folder inside raw/, not a path to another location
    # we must allow letters, digits, underscores and hyphens in the ID
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', s) for s in names):
        raise ValueError('split IDs must be folder names, not paths')

    # we then build one fingerprint for the split in the order the loader reads it
    # IDs alone cannot detect regenerated coordinates or embeddings saved under the same filenames
    # so we include both files' contents and a format version
    fingerprint = hashlib.sha256(b'asd-loader-v1')

    for name in names:
        fingerprint.update(name.encode())
        folder = root / 'raw' / name

        for filename in ['binding.npz', 'embeddings.npz']:
            path = folder / filename
            # just for optimization
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    fingerprint.update(block)

        # after that we check that the arrays describing this structure fit together
        # both archives should contain ordinary NumPy arrays, so we dont have to to deserialize arbitrary python objects when reading them
        try:
            with (
                np.load(folder / 'binding.npz', allow_pickle=False) as b,
                np.load(folder / 'embeddings.npz', allow_pickle=False) as e,
            ):
                # n counts residues, m counts sites, and a counts ligand atoms across those sites
                n = len(b['res_coords'])
                m = len(b['binding_site_centers'])
                a = len(b['ligand_coords'])
                expected = {
                    'res_coords': (n, 3),
                    'res_names': (n,),
                    'res_depths': (n,),
                    'binding_residues': (n,),
                    'binding_site_centers': (m, 3),
                    'ligand_coords': (a, 3),
                    'ligand_ids': (a,)}

                if min(n, m, a) < 1:
                    raise ValueError('empty protein, reference sites or ligands')

                for key, shape in expected.items():
                    if b[key].shape != shape:
                        raise ValueError(f'{key}: expected {shape}, got {b[key].shape}')
                    
                    if key != 'res_names' and not np.isfinite(b[key]).all():
                        raise ValueError(f'{key}: non-finite values')

                # each residue is marked as a binding residue (1) or not (0)
                # this is different from the CSV file's allosteric flag for a ligand
                if not np.isin(b['binding_residues'], [0, 1]).all():
                    raise ValueError('Binding labels must be binary')

                # each ligand atom points to a site by its zero-based index
                # for two sites, [0, 0, 1] covers both
                # [0, 0, 2] leaves site 1 without atoms and refers to a center that doesnt exist
                if not np.array_equal(np.unique(b['ligand_ids']), np.arange(m)):
                    raise ValueError('ligand IDs must enumerate reference sites from zero')

                # we then require one finite ESM-2 vector per residue
                # this file stores 1280 features per row
                # the graph builder adds the 21 residue identity features later, giving VN-EGNN 1301 inputs
                if (
                    e['residue_embeddings'].shape != (n, 1280)
                    or not np.isfinite(e['residue_embeddings']).all()):
            
                    raise ValueError('expected finite ESM-2 embeddings of shape (residues,1280)')
                
        except Exception as exc:
            raise ValueError(f'invalid ASD input {name}: {exc}') from exc

    return names, fingerprint.hexdigest()[:20]
