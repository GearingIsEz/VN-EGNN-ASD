# this is the COACH420 control test mentioned in the report 
# its ligand files already identify the reference molecules
# so we can exercise the same embedding and evaluation code without matching ASD annotations to individual ligand copies

# commands: run these stages in order from the repository root
# by default, 'select' draws 20 structures with seed 42, and if you change --root, use it at every stage
# python scripts/coach420_control.py --stage select
# python scripts/coach420_control.py --stage prepare
# python scripts/coach420_control.py --stage embeddings

# NOTE the embeddings stage also validates the files, so to repeat just those checks use:
# python scripts/coach420_control.py --stage validate

# with the defaults, pass these two arguments to evaluate_asd_local.py:
# --root data/vnegnn/coach420_control20 --split-file splits/test_ids_control

# NOTE! the sample checks the local pipeline and it isnt the full COACH420 benchmark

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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def sha(path): #file fingerprinting 
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_binding(folder, fix_depth=False): # here we check one structure's reference arrays, and filling missing depths if needed

    path = folder / 'binding.npz'
    with np.load(path, allow_pickle = False) as f:
        b = {k: f[k].copy() for k in f.files}

    n = len(b['res_coords'])
    if n == 0 or b['res_coords'].shape != (n, 3):
        raise ValueError('empty or malformed residue coordinates')

    # the extractor can return NaN when MSMS cannot calculate residue depths
    # this backbone ignores depth, but the shared loader expects finite values
    # NOTE: 0 is a placeholder for missing depth, not a physical measurement!

    if fix_depth:
        missing = ~np.isfinite(b['res_depths'])
        if missing.any():
            # we keep the first unmodified archive and preserve any valid depths
            backup = folder / 'binding_before_depth_fix.npz'
            if not backup.exists():
                shutil.copy2(path, backup)

            b['res_depths'][missing] = 0
            np.savez_compressed(path, **b)

        (folder / 'depth_policy.json').write_text(
            json.dumps(
                {
                    'policy': 'missing depths replaced by 0, unused by VN-EGNN backbone',
                    'replaced_values': int(missing.sum())
                },
                indent = 2))

    # missing coordinates can invalidate distance measurements. 
    # so unlike the unused depth field, a missing position cannot be replaced by a 0
    for k in ['res_coords', 'res_depths', 'binding_site_centers', 'ligand_coords']:
        if not b[k].size or not np.isfinite(b[k]).all():
            raise ValueError(f'{k}: empty or non-finite')

    # the evaluator compares predictions with site centers (DCC) and ligand atoms (DCA)
    # for M centers, the atom labels must cover sites 0 to M-1, so each reference center has a corresponding group of ligand atoms
    m = len(b['binding_site_centers'])
    if not np.array_equal(np.unique(b['ligand_ids']), np.arange(m)):
        raise ValueError('invalid ligand ID mapping')
    return b


def main(): # here we run one stage of the control and record which structures passed or failed
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['select', 'prepare', 'embeddings', 'validate'], required=True)
    p.add_argument('--source', type=Path, default=Path('data/vnegnn/coach420'))
    p.add_argument('--split', default='splits/test_ids_coach420')
    p.add_argument('--root', type=Path, default=Path('data/vnegnn/coach420_control20'))
    p.add_argument('--count', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices = ['cpu', 'cuda'], default = 'cpu')
    a = p.parse_args()
    manifest_path = a.root / 'selection.json'

    # we select the sample before inspecting structures or seeing predictions
    if a.stage == 'select':
        # --source holds the original dataset 
        # you can use a fresh --root for each sample so later stages cant mix files from different selections
        if a.root.exists():
            raise SystemExit('output root already exists, resume with another stage or choose a new root')
        
        split = a.source / a.split
        ids = [s.strip() for s in split.read_text(encoding='utf-8-sig').splitlines() if s.strip()]

        if len(ids) != len(set(ids)) or any(
            not re.fullmatch(r'[A-Za-z0-9_-]+', s) for s in ids):

            raise ValueError('split must contain unique, plain folder names, one per line')
        
        if not 0 < a.count <= len(ids):
            raise ValueError('invalid count for this split')

        # sorting removes dependence on the order of lines in the split file
        # the seed makes the draw repeatable, sample() selects each ID at most once
        names = random.Random(a.seed).sample(sorted(ids), a.count)

        # we then save the draw before copying anything 
        # and if a complex later fails, record the failure rather than substituting an easier case
        (a.root / 'splits').mkdir(parents = True)
        manifest = dict(
            seed = a.seed,
            count = a.count,
            source = str(a.source.resolve()),
            split = str(split.resolve()),
            split_sha256 = sha(split),
            selected_ids = names,
            policy=(
                'uniform sample without replacement from sorted supplied split '
                'no outcome filtering'))
        
        manifest_path.write_text(json.dumps(manifest, indent=2))
        (a.root / 'splits' / 'selected_ids').write_text('\n'.join(names) + '\n')

        # work on copies so the extractor can write binding.npz beside each protein and its ligands without modifying the original COACH420 files
        report = []
        for name in names:
            try:
                src = a.source / 'raw' / name
                ligands = sorted(
                    f for f in src.glob('ligand*')
                    if f.suffix.lower() in ['.pdb', '.sdf', '.mol2'])
                
                if not (src / 'protein.pdb').is_file() or not ligands:
                    raise ValueError('missing protein or ligand source files')
                
                dst = a.root / 'raw' / name
                dst.mkdir(parents=True)

                for f in [src / 'protein.pdb', *ligands]:
                    shutil.copy2(f, dst / f.name)

                report.append(
                    dict(
                        id = name,
                        status = 'copied',
                        hashes = {f.name: sha(f) for f in [src / 'protein.pdb', *ligands]}))
                
            except Exception as e:
                report.append(dict(id=name, status = 'failed', reason = str(e)))

        (a.root / 'selection_report.json').write_text(json.dumps(report, indent=2))
        print(
            f"selected {len(names)}, copied {sum(x['status'] == 'copied' for x in report)}"
            "see selection_report.json for more info")
        return

    # later stages reuse the saved draw, even if --count or --seed changes
    # so this keeps the original sample size visible in every stage report
    names = json.loads(manifest_path.read_text())['selected_ids']

    # we then use the repository's original COACH420 extraction procedure
    if a.stage == 'prepare':
        # the previous test list is no longer reliable once we regenerate the reference data
        # only validation can put IDs back into this file
        (a.root / 'splits' / 'test_ids_control').write_text('')

        # we use the same python interpreter and 1 worker 
        # for each ligand the extractor averages the positions of protein atoms within 4A of any ligand atom
        # this defines the reference center, meanwhile ASD supplies centers in its CSV
        # the evaluator's success threshold is set separately

        subprocess.run(
            [
                sys.executable,
                str(REPO / 'scripts/extract_binding_info.py'),
                '-p', str(a.root / 'raw'),
                '-j', '1',
                '-t', '4.0',
            ],
            check = True)

        # the extractor can finish even if an individual complex or ligand failed
        # so we check every selected ID before accepting its reference data
        ready, report = [], []
        for name in names:
            try:
                folder = a.root / 'raw' / name
                b = read_binding(folder, fix_depth=True)

                # we expect one center per ligand file 
                # and if the extractor skipped a ligand, evaluating only the remaining sites would change the number of reference sites and the Top M prediction budget
                nfiles = sum(
                    f.suffix.lower() in ['.pdb', '.sdf', '.mol2']
                    for f in folder.glob('ligand*'))
                
                if len(b['binding_site_centers']) != nfiles:
                    raise ValueError('reference site count is different from the source ligand file count')
                
                ready.append(name)
                report.append(
                    dict(
                        id = name,
                        status = 'prepared',
                        residues = len(b['res_coords']),
                        sites = len(b['binding_site_centers'])))
                
            except Exception as e:
                report.append(dict(id=name, status='failed', reason=str(e)))

        # here "prepared" means the geometry has passed
        # but the model still needs one ESM-2 feature vector for every residue before eval can begin
        (a.root / 'preparation_report.json').write_text(json.dumps(report, indent=2))
        (a.root / 'splits' / 'prepared_ids').write_text('\n'.join(ready) + ('\n' if ready else ''))

        print(f'prepared {len(ready)}/{len(names)}, missing depths explicitly were replaced with 0')
        return

    # then we generate any missing ESM-2 embeddings using the same routine as in ASD
    prepared = (a.root / 'splits' / 'prepared_ids').read_text().split()
    if a.stage == 'embeddings':
        from prepare_asd import embeddings

        pending = [n for n in prepared if not (a.root / 'raw' / n / 'embeddings.npz').exists()]
        if pending:
            embeddings(a.root, pending, a.device)

    ready, report = [], []
    for name in names:
        try:
            if name not in prepared:
                raise ValueError('not successfully prepared')
            folder = a.root / 'raw' / name
            b = read_binding(folder)

            with np.load(folder / 'embeddings.npz', allow_pickle=False) as e:
                # the graph pairs row i with the coordinates of residue i, ESM-2 must supply exactly 1280 finite values per residue
                x = e['residue_embeddings']
                if x.shape != (len(b['res_coords']), 1280) or not np.isfinite(x).all():
                    raise ValueError('Embedding shape or values invalid')

                # equal lengths do not guarantee equal sequences
                # so we compare the residue order and check the protein file hash to catch stale embeddings from a different structure with the same sequence

                if str(e['sequence']) != ''.join(seq1(str(n)) for n in b['res_names']):
                    raise ValueError('embedding sequence mismatch')
                
                if str(e['protein_sha256']) != sha(folder / 'protein.pdb'):
                    raise ValueError('embedding protein hash mismatch')
                
            ready.append(name)
            report.append(dict(id=name, status='ready'))

        except Exception as e:
            report.append(dict(id=name, status='failed', reason=str(e)))

    (a.root / 'validation_report.json').write_text(json.dumps(report, indent=2))
    (a.root / 'splits' / 'test_ids_control').write_text(
        '\n'.join(ready) + ('\n' if ready else '')
    )
    print(f'evaluation ready: {len(ready)}/{len(names)}, see validation_report.json for more info')
    if not ready:
        raise SystemExit('no ready structures, dont run the eval!')


if __name__ == '__main__':
    main()
