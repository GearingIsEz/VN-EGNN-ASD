"""Fixed, outcome-independent COACH420 pilot. Run from repository root."""

# COACH420 provides a control for the ASD experiment. Its ligand files already
# identify the reference molecules, so we can exercise the same embedding and
# evaluation code without matching ASD annotations to individual ligand copies.
# This script only prepares the control. It does not load a VN-EGNN checkpoint.
#
# Run these stages in order from the repository root. By default, select
# draws 20 structures with seed 42. If you change --root, use it at every stage.
#   python scripts/coach420_control.py --stage select
#   python scripts/coach420_control.py --stage prepare
#   python scripts/coach420_control.py --stage embeddings
# The embeddings stage also validates the files. To repeat just those checks:
#   python scripts/coach420_control.py --stage validate
#
# With the defaults, pass these two arguments to evaluate_asd_local.py:
#   --root data/vnegnn/coach420_control20 --split-file splits/test_ids_control
# The sample checks the local pipeline; it is not the full COACH420 benchmark.

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from Bio.SeqUtils import seq1

# Locate the repository from this script so we use its own extraction code.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def sha(path):
    """Fingerprint a file so we can distinguish different inputs with the same name."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_binding(folder, fix_depth=False):
    """Check one structure's reference arrays, optionally filling missing depths.

    Preparation can repair the depth field in the control copy. Validation
    calls this function without that option so it checks the saved data as-is.
    """
    path = folder / 'binding.npz'
    with np.load(path, allow_pickle=False) as f:
        b = {k: f[k].copy() for k in f.files}

    # VN-EGNN represents each residue by one Cα position, so we need one
    # (x, y, z) coordinate triple per residue and at least one residue.
    n = len(b['res_coords'])
    if n == 0 or b['res_coords'].shape != (n, 3):
        raise ValueError('Empty or malformed residue coordinates')

    # The extractor can return NaN when MSMS cannot calculate residue depths.
    # This backbone ignores depth, but the shared loader expects finite values.
    # Zero is a placeholder for missing depth, not a physical measurement.
    if fix_depth:
        missing = ~np.isfinite(b['res_depths'])
        if missing.any():
            # Keep the first unmodified archive and preserve any valid depths.
            backup = folder / 'binding_before_depth_fix.npz'
            if not backup.exists():
                shutil.copy2(path, backup)
            b['res_depths'][missing] = 0
            np.savez_compressed(path, **b)

        (folder / 'depth_policy.json').write_text(
            json.dumps(
                {
                    'policy': 'Missing depths replaced by zero; unused by VN-EGNN backbone',
                    'replaced_values': int(missing.sum()),
                },
                indent=2,
            )
        )

    # Missing coordinates would invalidate distance measurements. Unlike the
    # unused depth field, a missing position cannot be replaced by a zero.
    for k in ['res_coords', 'res_depths', 'binding_site_centers', 'ligand_coords']:
        if not b[k].size or not np.isfinite(b[k]).all():
            raise ValueError(f'{k}: empty or non-finite')

    # The evaluator compares predictions with site centers (DCC) and ligand
    # atoms (DCA). For M centers, the atom labels must cover sites 0 to M-1
    # so each reference center has a corresponding group of ligand atoms.
    m = len(b['binding_site_centers'])
    if not np.array_equal(np.unique(b['ligand_ids']), np.arange(m)):
        raise ValueError('Invalid ligand ID mapping')
    return b


def main():
    """Run one stage of the control and record which structures passed or failed."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--stage', choices=['select', 'prepare', 'embeddings', 'validate'], required=True
    )
    p.add_argument('--source', type=Path, default=Path('data/vnegnn/coach420'))
    p.add_argument('--split', default='splits/test_ids_coach420')
    p.add_argument('--root', type=Path, default=Path('data/vnegnn/coach420_control20'))
    p.add_argument('--count', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    manifest_path = a.root / 'selection.json'

    # 1. Select the sample before inspecting structures or seeing predictions.
    if a.stage == 'select':
        # --source holds the original dataset. Use a fresh --root for each
        # sample so later stages cannot mix files from different selections.
        if a.root.exists():
            raise SystemExit(
                'Output root already exists; resume with another stage or choose a new root.'
            )
        split = a.source / a.split
        ids = [
            s.strip() for s in split.read_text(encoding='utf-8-sig').splitlines() if s.strip()
        ]
        if len(ids) != len(set(ids)) or any(
            not re.fullmatch(r'[A-Za-z0-9_-]+', s) for s in ids
        ):
            raise ValueError('Split must contain unique, plain folder names, one per line.')
        if not 0 < a.count <= len(ids):
            raise ValueError('Invalid count for this split')

        # Sorting removes dependence on the order of lines in the split file.
        # The seed makes the draw repeatable; sample() selects each ID at most once.
        names = random.Random(a.seed).sample(sorted(ids), a.count)

        # Save the draw before copying anything. If a complex later fails,
        # record the failure rather than substituting an easier case.
        (a.root / 'splits').mkdir(parents=True)
        manifest = dict(
            seed=a.seed,
            count=a.count,
            source=str(a.source.resolve()),
            split=str(split.resolve()),
            split_sha256=sha(split),
            selected_ids=names,
            policy=(
                'Uniform sample without replacement from sorted supplied split; '
                'no outcome filtering'
            ),
        )
        manifest_path.write_text(json.dumps(manifest, indent=2))
        (a.root / 'splits' / 'selected_ids').write_text('\n'.join(names) + '\n')

        # Work on copies so the extractor can write binding.npz beside each
        # protein and its ligands without modifying the original COACH420 files.
        report = []
        for name in names:
            try:
                src = a.source / 'raw' / name
                ligands = sorted(
                    f for f in src.glob('ligand*')
                    if f.suffix.lower() in ['.pdb', '.sdf', '.mol2']
                )
                if not (src / 'protein.pdb').is_file() or not ligands:
                    raise ValueError('Missing protein or ligand source files')
                dst = a.root / 'raw' / name
                dst.mkdir(parents=True)
                for f in [src / 'protein.pdb', *ligands]:
                    shutil.copy2(f, dst / f.name)
                report.append(
                    dict(
                        id=name,
                        status='copied',
                        hashes={f.name: sha(f) for f in [src / 'protein.pdb', *ligands]},
                    )
                )
            except Exception as e:
                report.append(dict(id=name, status='failed', reason=str(e)))

        (a.root / 'selection_report.json').write_text(json.dumps(report, indent=2))
        print(
            f"Selected {len(names)}; copied {sum(x['status'] == 'copied' for x in report)}. "
            "See selection_report.json."
        )
        return

    # Later stages reuse the saved draw, even if --count or --seed changes.
    # This keeps the original sample size visible in every stage report.
    names = json.loads(manifest_path.read_text())['selected_ids']

    # 2. Use the repository's original COACH420 extraction procedure.
    if a.stage == 'prepare':
        # The previous test list is no longer reliable once we regenerate
        # the reference data. Only validation can put IDs back into this file.
        (a.root / 'splits' / 'test_ids_control').write_text('')

        # Use the same Python interpreter and one worker. For each ligand the
        # extractor averages the positions of protein atoms within 4 Å of any
        # ligand atom. This defines the reference center, whereas ASD supplies
        # centers in its CSV. The evaluator's success threshold is set separately.
        subprocess.run(
            [
                sys.executable,
                str(REPO / 'scripts/extract_binding_info.py'),
                '-p', str(a.root / 'raw'),
                '-j', '1',
                '-t', '4.0',
            ],
            check=True,
        )

        # The extractor can finish even if an individual complex or ligand
        # failed. Check every selected ID before accepting its reference data.
        ready, report = [], []
        for name in names:
            try:
                folder = a.root / 'raw' / name
                b = read_binding(folder, fix_depth=True)

                # Expect one center per ligand file. If the extractor skipped
                # a ligand, evaluating only the remaining sites would change
                # the number of reference sites and the Top M prediction budget.
                nfiles = sum(
                    f.suffix.lower() in ['.pdb', '.sdf', '.mol2']
                    for f in folder.glob('ligand*')
                )
                if len(b['binding_site_centers']) != nfiles:
                    raise ValueError(
                        'Reference site count differs from source ligand-file count'
                    )
                ready.append(name)
                report.append(
                    dict(
                        id=name,
                        status='prepared',
                        residues=len(b['res_coords']),
                        sites=len(b['binding_site_centers']),
                    )
                )
            except Exception as e:
                report.append(dict(id=name, status='failed', reason=str(e)))

        # "Prepared" means the geometry passed. The model still needs one
        # ESM-2 feature vector for every residue before evaluation can begin.
        (a.root / 'preparation_report.json').write_text(json.dumps(report, indent=2))
        (a.root / 'splits' / 'prepared_ids').write_text(
            '\n'.join(ready) + ('\n' if ready else '')
        )
        print(
            f'Prepared {len(ready)}/{len(names)}. Missing depths explicitly replaced with zero.'
        )
        return

    # 3. Generate missing ESM-2 embeddings using the same routine as ASD.
    prepared = (a.root / 'splits' / 'prepared_ids').read_text().split()
    if a.stage == 'embeddings':
        # Import only here so the other stages do not depend on the embedding
        # routine. Reuse existing files to avoid repeating costly model passes.
        from prepare_asd import embeddings

        pending = [
            n for n in prepared if not (a.root / 'raw' / n / 'embeddings.npz').exists()
        ]
        if pending:
            embeddings(a.root, pending, a.device)

    # 4. Both 'embeddings' and 'validate' reach this point. Check every ID in
    # the original draw, including preparation failures and reused embeddings.
    ready, report = [], []
    for name in names:
        try:
            if name not in prepared:
                raise ValueError('Not successfully prepared')
            folder = a.root / 'raw' / name
            b = read_binding(folder)
            with np.load(folder / 'embeddings.npz', allow_pickle=False) as e:
                # The graph pairs row i with the coordinates of residue i.
                # ESM-2 must supply exactly 1,280 finite values per residue.
                x = e['residue_embeddings']
                if x.shape != (len(b['res_coords']), 1280) or not np.isfinite(x).all():
                    raise ValueError('Embedding shape or values invalid')

                # Equal lengths do not guarantee equal sequences. Compare the
                # residue order and check the protein file hash to catch stale
                # embeddings from a different structure with the same sequence.
                if str(e['sequence']) != ''.join(seq1(str(n)) for n in b['res_names']):
                    raise ValueError('Embedding sequence mismatch')
                if str(e['protein_sha256']) != sha(folder / 'protein.pdb'):
                    raise ValueError('Embedding protein hash mismatch')
            ready.append(name)
            report.append(dict(id=name, status='ready'))
        except Exception as e:
            report.append(dict(id=name, status='failed', reason=str(e)))

    # The report accounts for every selected structure. The evaluator reads
    # only the IDs that passed, in their original selection order. For example,
    # one failure in a draw of 20 leaves 19 eligible structures, not a new draw.
    (a.root / 'validation_report.json').write_text(json.dumps(report, indent=2))
    (a.root / 'splits' / 'test_ids_control').write_text(
        '\n'.join(ready) + ('\n' if ready else '')
    )
    print(f'Evaluation-ready: {len(ready)}/{len(names)}; see validation_report.json')
    if not ready:
        raise SystemExit('No ready structures; do not run evaluation.')


if __name__ == '__main__':
    main()
