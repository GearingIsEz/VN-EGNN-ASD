"""Validate ASD inputs without importing PyTorch or changing data."""

# Before VN-EGNN builds a graph, the residue coordinates, site annotations
# and ESM-2 features must agree on how many entries they describe. This module
# checks every structure in the requested split using only Python and NumPy.
#
# Run the input checks from the repository root without building graphs:
#   python scripts/check_asd_loader.py --inputs-only
#
# The loader uses the returned fingerprint to identify cached graphs.
# The local evaluator records it in run.json to identify the inputs it checked.

import hashlib
import re
from pathlib import Path

import numpy as np


def inspect_asd(root, split_file='splits/test_ids_asd'):
    """Return the ordered structure IDs and a fingerprint of their prepared files.

    Each ID names a folder under root/raw/ containing binding.npz and
    embeddings.npz. Stop at the first invalid input rather than silently
    dropping a structure from the evaluation.
    """
    # 1. Read the exact set of structures requested for evaluation.
    # A relative path belongs to the dataset root. An absolute path lets the
    # evaluator supply a separate list for a subset without changing the split.
    root = Path(root)
    split = Path(split_file)
    if not split.is_absolute():
        split = root / split

    # Ignore blank lines but keep the ID order. A duplicate would give one
    # structure extra weight, and an empty split leaves nothing to evaluate.
    names = [s.strip() for s in split.read_text().splitlines() if s.strip()]
    if not names:
        raise ValueError(f'Empty ASD split: {split}. Generate and validate embeddings first.')
    if len(set(names)) != len(names):
        raise ValueError(f'Duplicate structure IDs in {split}')

    # Each entry must name a single folder inside raw/, not a path to another
    # location. Allow letters, digits, underscores and hyphens in the ID.
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', s) for s in names):
        raise ValueError('Split IDs must be folder names, not paths')

    # 2. Build one fingerprint for the split in the order the loader reads it.
    # IDs alone cannot detect regenerated coordinates or embeddings saved under
    # the same filenames. Include both files' contents and a format version.
    fingerprint = hashlib.sha256(b'asd-loader-v1')
    for name in names:
        fingerprint.update(name.encode())
        folder = root / 'raw' / name
        for filename in ['binding.npz', 'embeddings.npz']:
            path = folder / filename
            # Read 1 MiB at a time so hashing a large embedding file does not
            # require keeping the whole archive in memory.
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    fingerprint.update(block)

        # 3. Check that the arrays describing this structure fit together.
        # Both archives should contain ordinary NumPy arrays, so there is no
        # need to deserialize arbitrary Python objects when reading them.
        try:
            with (
                np.load(folder / 'binding.npz', allow_pickle=False) as b,
                np.load(folder / 'embeddings.npz', allow_pickle=False) as e,
            ):
                # n counts residues, m counts sites, and a counts ligand atoms
                # across those sites. For example, 4BXC had 1,858 residue rows
                # but only two reference centers. Each center is one (x, y, z).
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
                    'ligand_ids': (a,),
                }

                # A graph needs residues. Scoring needs reference centers for
                # DCC and the corresponding ligand atoms for DCA.
                if min(n, m, a) < 1:
                    raise ValueError('Empty protein, reference sites or ligands')

                # Check shapes before using the arrays together. Reject NaN
                # and infinity in numeric fields; residue names are text.
                for key, shape in expected.items():
                    if b[key].shape != shape:
                        raise ValueError(f'{key}: expected {shape}, got {b[key].shape}')
                    if key != 'res_names' and not np.isfinite(b[key]).all():
                        raise ValueError(f'{key}: non-finite values')

                # Each residue is marked as a binding residue (1) or not (0).
                # This is distinct from the CSV's allosteric flag for a ligand.
                if not np.isin(b['binding_residues'], [0, 1]).all():
                    raise ValueError('Binding labels must be binary')

                # Each ligand atom points to a site by its zero-based index.
                # For two sites, [0, 0, 1] covers both. [0, 0, 2] leaves site 1
                # without atoms and refers to a center that does not exist.
                if not np.array_equal(np.unique(b['ligand_ids']), np.arange(m)):
                    raise ValueError('Ligand IDs must enumerate reference sites from zero')

                # 4. Require one finite ESM-2 vector per residue. This file
                # stores 1,280 features per row. The graph builder adds the 21
                # residue identity features later, giving VN-EGNN 1,301 inputs.
                if (
                    e['residue_embeddings'].shape != (n, 1280)
                    or not np.isfinite(e['residue_embeddings']).all()
                ):
                    raise ValueError('Expected finite ESM-2 embeddings of shape (residues,1280)')
        except Exception as exc:
            # Include the structure ID so a failed check can be traced to its
            # raw folder, while preserving the original exception for debugging.
            raise ValueError(f'Invalid ASD input {name}: {exc}') from exc

    # The loader uses this short identifier as part of the graph cache filename.
    return names, fingerprint.hexdigest()[:20]
