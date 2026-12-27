#!/usr/bin/env python3
"""ASD preparation for VN-EGNN; no training and no checkpoint needed here."""

# The AlloSteric Database (ASD) CSV gives us the reference site centers.
# VN-EGNN also needs a 3D protein structure and one feature vector per residue.
# This script connects those inputs, keeping the answers separate from the
# protein features so that a later evaluation can score the predictions.
#
# Start at main() to follow the three stages:
#   1. prepare     Match CSV sites to ligands in the PDB file and save the geometry.
#   2. embeddings  Encode each protein chain with ESM-2, then run validation.
#   3. validate    Check the saved files and list usable IDs in splits/test_ids_asd.
# Use --stage all to run them together. The default, prepare, stops after step 1.
#
# Two ordering rules connect the files in raw/<PDB ID>/:
#   - Residue i in binding.npz must describe row i of embeddings.npz.
#   - Site j in binding_site_centers owns the atoms where ligand_ids == j.
# All distances below are in angstroms (Å).

import argparse
import ast
import csv
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser, PDBIO, Select
from Bio.PDB.ResidueDepth import ResidueDepth
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

# Restrict the sequence and the coordinate array to the same 20 amino acids.
AA = set(
    'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split()
)
# The downstream model expects 1,280 features per residue from this ESM-2 model.
MODEL = 'esm2_t33_650M_UR50D'


def digest(path):
    """Fingerprint a file so a later run can identify the exact input used."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, obj):
    """Finish writing the temporary file before replacing the previous JSON."""
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


# 1. Prepare the reference sites and protein structure for each PDB entry.


def annotations(path):
    """Group positive CSV annotations by PDB ID, keeping one record per site."""
    groups = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        # Count from 2 because the header occupies the first row.
        for line, r in enumerate(csv.DictReader(f), 2):
            # A structure may also contain other ligands. The allosteric flag
            # applies to this row, not to every ligand in the structure.
            if int(r['allosteric']) != 1:
                continue
            pdb = r['pdb_id'].strip().upper()
            if not re.fullmatch(r'[0-9A-Z]{4}', pdb):
                raise ValueError(f'CSV line {line}: invalid PDB ID {pdb}')

            # One row may describe several pockets. Read the list as data and
            # require exactly one finite (x, y, z) triple per declared pocket.
            centers = np.asarray(ast.literal_eval(r['pocket_centers']), dtype=float)
            if centers.shape != (int(r['num_pockets']), 3) or not np.isfinite(centers).all():
                raise ValueError(f'CSV line {line}: invalid pocket centers')
            ligand = r['ligand_id'].strip().upper()
            for center in centers:
                site = dict(ligand=ligand, center=center.tolist(), csv_line=line)
                bucket = groups.setdefault(pdb, [])
                # Avoid counting a repeated annotation twice. Different ligand
                # names or distinct centers for the same ligand remain separate.
                if not any(
                    s['ligand'] == ligand
                    and np.allclose(s['center'], center, atol=1e-5, rtol=0)
                    for s in bucket
                ):
                    bucket.append(site)
    return groups


def get_source(pdb, cache, offline):
    """Reuse the deposited PDB file, downloading it only on a cache miss."""
    path = cache / f'{pdb}.pdb'
    if not path.exists():
        if offline:
            raise ValueError(f'Missing cached structure: {path}')
        url = f'https://files.rcsb.org/download/{pdb}.pdb'
        request = urllib.request.Request(
            url, headers={'User-Agent': 'ASD-VNEGNN-preprocessing/1.0'}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()
        # A server error page is not a structure. Only publish the cache entry
        # after this basic check and a complete write to the temporary path.
        if b'ATOM  ' not in data:
            raise ValueError('Download is not a usable PDB structure')
        tmp = path.with_suffix('.part')
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def key(residue):
    """Include chain, hetero flag, number and insertion code to distinguish copies."""
    return f'{residue.parent.id}:{residue.id[0]}:{residue.id[1]}:{residue.id[2]}'


def match_sites(sites, candidates, protein_atoms, tolerance):
    """Return one ligand heavy-atom array and one audit record per CSV site.

    A ligand name identifies a compound, but several copies can occur in one
    structure. DCA (distance to the closest ligand atom) needs the atoms of the
    correct copy. DCC (distance to the reference center) uses the CSV center
    directly. Matching never changes that center or verifies allosteric function.
    """
    # Grouping by ligand name changes processing order. Store each result at its
    # original site index so later distance calculations use the right atoms.
    matched = [None] * len(sites)
    audit = []
    for name in sorted({s['ligand'] for s in sites}):
        # This mapping assumes one PDB residue per ligand. A composite name
        # would require a separate rule for combining several residues.
        if not re.fullmatch(r'[A-Z0-9]{1,3}', name):
            raise ValueError(
                f'Composite/unsupported ligand identifier {name!r}; needs manual mapping'
            )
        indices = [i for i, s in enumerate(sites) if s['ligand'] == name]
        ligands = [r for r in candidates if r.resname.strip() == name]
        if len(ligands) < len(indices):
            raise ValueError(
                f'{name}: {len(indices)} sites but only {len(ligands)} '
                'ligand copies in model 1'
            )

        # Rows are annotations for this name; columns are physical copies.
        # A copy with no heavy atoms cannot be matched and keeps infinite cost.
        xyz = [
            np.array([a.coord for a in r if a.element not in ('H', 'D')])
            for r in ligands
        ]
        cost = np.full((len(indices), len(ligands)), np.inf)
        modes = {}
        for j, coords in enumerate(xyz):
            if len(coords) == 0:
                continue

            # A pocket center can lie closer to the surrounding protein than to
            # the ligand's own center. Try both geometric estimates. The tree
            # finds each protein atom's nearest ligand atom without building a
            # full matrix of distances. Atoms within 4 Å define the contacts.
            contact = protein_atoms[cKDTree(coords).query(protein_atoms)[0] <= 4.0]
            references = [('ligand_centroid', coords.mean(0))]
            if len(contact):
                references.append(('contact_atom_centroid', contact.mean(0)))

            # ii is the row in this ligand's cost matrix; i is the site index
            # in the whole structure. Record which estimate gave the smaller gap.
            for ii, i in enumerate(indices):
                dist, mode = min(
                    (float(np.linalg.norm(np.array(sites[i]['center']) - c)), m)
                    for m, c in references
                )
                cost[ii, j] = dist
                modes[ii, j] = mode

        # The default 2 Å tolerance is a preprocessing heuristic, not the
        # 4 Å prediction success threshold used by the separate evaluator.
        # If any site has zero or multiple plausible copies, skip the structure.
        if not np.all((cost <= tolerance).sum(axis=1) == 1):
            raise ValueError(
                f'{name}: missing or ambiguous center-to-ligand mapping within {tolerance} A; '
                f'best distances {cost.min(axis=1).tolist()}'
            )

        # Two sites can still point to the same single copy. Find the assignment
        # with the smallest total distance, then check every assigned pair.
        rows, cols = linear_sum_assignment(cost)
        if any(cost[i, j] > tolerance for i, j in zip(rows, cols)):
            raise ValueError(f'{name}: ligand copies cannot be assigned one-to-one')
        for ii, j in zip(rows, cols):
            i = indices[ii]
            matched[i] = xyz[j]
            audit.append(
                dict(
                    site_index=i,
                    ligand_instance=key(ligands[j]),
                    distance=float(cost[ii, j]),
                    match_definition=modes[ii, j],
                    **sites[i],
                )
            )
    return matched, sorted(audit, key=lambda a: a['site_index'])


def prepare(pdb, sites, args, source):
    """Write the protein, reference arrays and matching decisions for one structure."""
    structure = PDBParser(QUIET=True).get_structure(pdb, source)
    # Use all eligible chains in the first deposited model. Do not generate
    # symmetry copies: the CSV centers refer to a fixed coordinate frame.
    model = next(structure.get_models())
    # Each graph node needs both an amino acid identity and a Cα position.
    # Derive all residue arrays from this same ordered list to keep them aligned.
    residues = [
        r for r in model.get_residues()
        if r.id[0] == ' ' and r.resname in AA and 'CA' in r
    ]
    if not residues:
        raise ValueError('No standard protein residues with alpha carbons')

    # Match before removing ligands. Use all protein heavy atoms for contacts,
    # including side chains, and only hetero residues as possible ligands.
    atoms = np.array([
        a.coord for r in residues for a in r if a.element not in ('H', 'D')
    ])
    candidates = [r for r in model.get_residues() if r.id[0].startswith('H_')]
    ligands, audit = match_sites(sites, candidates, atoms, args.match_tolerance)

    # Unlike the contact centroid above, the repository's residue label uses
    # only the Cα atom. A residue is positive if any matched ligand heavy atom
    # lies within 4 Å. The labels are reference data; no weights are updated.
    coords = np.array([r['CA'].coord for r in residues])
    ligand_coords = np.concatenate(ligands)
    labels = cKDTree(ligand_coords).query(coords)[0] <= 4.0

    # Build the files together in a temporary directory. If preparation fails
    # midway, the loader should not see a mixture of old and new files.
    target = args.root / 'raw' / pdb
    if target.exists() and not args.overwrite:
        raise ValueError(f'{target} exists; use --overwrite to replace generated data')
    stage = Path(tempfile.mkdtemp(prefix=f'{pdb}-', dir=args.root / 'staging'))
    try:
        selected = {r.full_id for r in residues}

        class ProteinOnly(Select):
            """Keep the input protein separate from the ligands used for scoring."""

            def accept_model(self, m):
                return m.id == model.id

            def accept_residue(self, r):
                return r.full_id in selected

            def accept_atom(self, a):
                # If an atom has alternative positions, export only the one
                # selected by the parser, consistent with the coordinates above.
                return a.element not in ('H', 'D') and (
                    not a.is_disordered() or a.get_parent()[a.name].selected_child is a
                )

        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(stage / 'protein.pdb'), ProteinOnly())

        # Compute residue depths on the exported protein so excluded molecules
        # do not contribute to the surface used by MSMS.
        clean = PDBParser(QUIET=True).get_structure(pdb, stage / 'protein.pdb')[0]
        if args.depth == 'msms':
            depth = ResidueDepth(clean)
            depths = np.array([depth[r.parent.id, r.id][0] for r in residues])
        else:
            # --depth unused-zero keeps the expected field for this VN-EGNN
            # backbone, which ignores depth. These zeros are not measurements.
            depths = np.zeros(len(residues))
        if not np.isfinite(depths).all():
            raise ValueError('Non-finite residue depths')

        # Keep the original site centers and store the matched atoms separately.
        # For example, two ligands with 2 and 3 atoms give IDs [0, 0, 1, 1, 1],
        # so the evaluator can recover each site's atoms after concatenation.
        np.savez_compressed(
            stage / 'binding.npz',
            res_coords=coords.astype(np.float32),
            res_names=np.array([r.resname for r in residues]),
            res_ids=np.array([r.id[1] for r in residues]),
            chains=np.array([r.parent.id for r in residues]),
            insertion_codes=np.array([r.id[2] for r in residues]),
            res_depths=depths.astype(np.float32),
            binding_residues=labels,
            binding_site_centers=np.array([s['center'] for s in sites], dtype=np.float32),
            ligand_coords=ligand_coords.astype(np.float32),
            ligand_ids=np.repeat(np.arange(len(ligands)), [len(c) for c in ligands]),
        )

        # Link each match back to its CSV row and PDB residue. The input hashes
        # and settings let a reader trace why two preparations may differ.
        atomic_json(
            stage / 'metadata.json',
            dict(
                pdb_id=pdb,
                source_sha256=digest(source),
                source_url=f'https://files.rcsb.org/download/{pdb}.pdb',
                csv_sha256=digest(args.csv),
                structure_policy=(
                    'first model; deposited coordinates; all standard protein chains; '
                    'no assembly expansion'
                ),
                center_policy='CSV centers preserved',
                depth_mode=args.depth,
                match_tolerance=args.match_tolerance,
                sequence=''.join(seq1(r.resname) for r in residues),
                residue_keys=[key(r) for r in residues],
                sites=audit,
            ),
        )

        # Replacing the complete folder also removes any old embeddings, which
        # may no longer correspond to the newly selected residues.
        if target.exists():
            shutil.rmtree(target)
        stage.replace(target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


# 2. Generate the sequence features required by the VN-EGNN checkpoint.


def embeddings(root, ids, device):
    """Save one ESM-2 feature vector for every retained residue in each protein."""
    # Geometry preparation and validation can run without loading ESM-2.
    import torch
    import esm

    # Load the pretrained model once for all structures. Evaluation mode turns
    # off training behavior such as dropout; inference_mode below skips gradients.
    model, alphabet = esm.pretrained.load_model_and_alphabet(MODEL)
    model = model.eval().to(device)
    convert = alphabet.get_batch_converter()
    for pdb in ids:
        folder = root / 'raw' / pdb
        try:
            # Use only residues that have coordinates. A full reference sequence
            # may contain unresolved residues and shift all subsequent features.
            with np.load(folder / 'binding.npz') as b:
                chains = b['chains']
                names = b['res_names']
                coords = b['res_coords']
            sequence = ''.join(seq1(str(n)) for n in names)
            reps = []

            # Encode chains separately so the end of one chain is not treated
            # as a sequence neighbor of the next. Keep the PDB's chain order.
            for chain in dict.fromkeys(chains):
                seq = ''.join(seq1(str(n)) for n in names[chains == chain])
                _, _, tokens = convert([(str(chain), seq)])
                with torch.inference_mode():
                    # Take the last ESM-2 layer and the first (only) sequence.
                    # Discard the start and end tokens: neither has a Cα atom.
                    rep = model(
                        tokens.to(device), repr_layers=[33], return_contacts=False
                    )['representations'][33][0, 1:len(seq) + 1]
                reps.append(rep.cpu().numpy())

            # Stack the chain blocks back into residue order. A wrong width or
            # missing row would pair the graph coordinates with invalid features.
            array = np.concatenate(reps).astype(np.float32)
            if array.shape != (len(coords), 1280) or not np.isfinite(array).all():
                raise ValueError('Invalid ESM embedding shape/values')
            np.savez_compressed(
                folder / 'embeddings.npz',
                residue_embeddings=array,
                sequence=sequence,
                model_name=MODEL,
                protein_sha256=digest(folder / 'protein.pdb'),
            )
            print(f'{pdb}: embeddings ready', flush=True)
        except Exception as exc:
            # An old or partially written result must not pass as this run's output.
            (folder / 'embeddings.npz').unlink(missing_ok=True)
            print(f'{pdb}: embedding failure: {exc}', flush=True)


# 3. Decide which prepared structures can be used for evaluation.


def validate(root, ids):
    """Write the test split using only IDs whose saved files pass the checks."""
    # These checks use assert, so run with normal Python settings (without -O).
    ready = []
    for pdb in ids:
        folder = root / 'raw' / pdb
        try:
            meta = json.loads((folder / 'metadata.json').read_text())
            with np.load(folder / 'binding.npz') as b, np.load(folder / 'embeddings.npz') as e:
                # Two proteins can have the same number of residues. Also compare
                # the sequence and protein file hash to catch stale embeddings.
                n = len(b['res_coords'])
                assert e['residue_embeddings'].shape == (n, 1280)
                assert str(e['sequence']) == meta['sequence']
                assert str(e['protein_sha256']) == digest(folder / 'protein.pdb')

                # Invalid numbers can propagate through graph construction or
                # turn a distance comparison into a misleading prediction miss.
                assert np.isfinite(e['residue_embeddings']).all()
                for k in ('res_coords', 'res_depths', 'ligand_coords', 'binding_site_centers'):
                    assert np.isfinite(b[k]).all(), k

                # Each residue needs one label, name, depth and coordinate triple.
                assert (
                    len(b['binding_residues']) == len(b['res_names'])
                    == len(b['res_depths']) == n
                )
                assert b['res_coords'].shape == (n, 3)

                # Each ligand atom needs one site ID. For three centers, for
                # example, IDs may repeat but must include 0, 1, 2 and no others.
                assert len(b['ligand_coords']) == len(b['ligand_ids'])
                assert np.array_equal(
                    np.unique(b['ligand_ids']), np.arange(len(b['binding_site_centers']))
                )
            ready.append(pdb)
        except Exception as exc:
            print(f'{pdb}: not evaluation-ready ({type(exc).__name__}: {exc})')

    # Replace the split rather than appending. A limited run therefore lists
    # only the structures that passed validation in that run.
    (root / 'splits' / 'test_ids_asd').write_text(''.join(p + '\n' for p in ready))
    print(f'Evaluation-ready: {len(ready)}/{len(ids)}; split updated')
    return ready


def main():
    """Select the structures once and pass successful IDs to each requested stage."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, default=Path('data/vnegnn/asd/asd_data.csv'))
    p.add_argument('--root', type=Path, default=Path('data/vnegnn/asd'))
    p.add_argument(
        '--stage', choices=['prepare', 'embeddings', 'validate', 'all'], default='prepare'
    )
    p.add_argument('--limit', type=int)
    p.add_argument('--ids', nargs='+', help='Explicit PDB IDs')
    p.add_argument('--depth', choices=['msms', 'unused-zero'], default='msms')
    p.add_argument('--match-tolerance', type=float, default=2.0)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if args.match_tolerance <= 0 or (args.limit is not None and args.limit <= 0):
        p.error('Tolerance and limit must be positive')

    # Use the first occurrence of each PDB ID in the positive rows unless the
    # caller gives an explicit order. The limit counts attempts, not successes:
    # if two of the first ten fail, we keep eight rather than selecting substitutes.
    groups = annotations(args.csv)
    ids = [x.upper() for x in args.ids] if args.ids else list(groups)
    if any(x not in groups for x in ids):
        p.error('Requested ID has no allosteric annotation')
    ids = ids[:args.limit] if args.limit else ids

    # Keep downloaded originals (sources) separate from the loader's inputs
    # (raw), temporary work (staging) and lists of eligible structures (splits).
    for sub in ['raw', 'sources', 'staging', 'splits']:
        (args.root / sub).mkdir(parents=True, exist_ok=True)

    if args.stage in ('prepare', 'all'):
        if args.depth == 'msms' and not shutil.which('msms'):
            p.error(
                'MSMS missing. Install MSMS, or explicitly use --depth unused-zero '
                'for VN-EGNN inference only (see README).'
            )

        # A previous test list may refer to files about to be replaced. Only
        # validation can declare the newly prepared structures ready again.
        (args.root / 'splits' / 'test_ids_asd').write_text('')
        report = []
        success = []
        for pdb in ids:
            try:
                source = get_source(pdb, args.root / 'sources', args.offline)
                prepare(pdb, groups[pdb], args, source)
                success.append(pdb)
                report.append(dict(pdb_id=pdb, status='prepared'))
                print(f'{pdb}: prepared', flush=True)
            except Exception as exc:
                # A failed match excludes the whole structure, not just one site.
                # Record the reason so exclusions are distinguishable from model
                # errors when reporting how much of the dataset was evaluated.
                report.append(dict(pdb_id=pdb, status='failed', reason=str(exc)))
                print(f'{pdb}: FAILED: {exc}', flush=True)

        atomic_json(args.root / 'preparation_report.json', report)
        (args.root / 'splits' / 'prepared_ids_asd').write_text(
            ''.join(x + '\n' for x in success)
        )
        ids = success
    else:
        # When resuming, use the last preparation list rather than scanning raw/.
        # That directory may also contain structures left over from older runs.
        prepared = set((args.root / 'splits' / 'prepared_ids_asd').read_text().split())
        ids = [x for x in ids if x in prepared]

    # "Prepared" means the geometry exists. "Ready" also requires matching
    # sequence features, so embedding runs finish by rebuilding the test split.
    if args.stage in ('embeddings', 'all') and ids:
        embeddings(args.root, ids, args.device)
    if args.stage in ('embeddings', 'validate', 'all'):
        validate(args.root, ids)
    elif args.stage == 'prepare':
        print(
            f'Prepared {len(ids)} structures. Run --stage embeddings next; '
            'no test split is ready yet.'
        )


if __name__ == '__main__':
    main()
