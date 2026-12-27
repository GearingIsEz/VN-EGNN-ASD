
# an ASD row names a ligand, but a PDB structure may contain several copies
# so before using one copy's atoms as a reference, we want to know if the annotated pocket center identifies that copy unambiguously

# the idea is whether:
# the whole structure pass preprocessing at 1, 2, 3 or 4A
# the ligand copies are close enough to explain each individual site

# we do this because geometry alone cannot establish that a particular copy is allosteric
# this code checks the reference data, not predictions from VN-EGNN

# to use, run from the repository root with prepare_asd.py in the same scripts/ folder:
# python scripts/audit_asd_matching.py -> checks the first 20 eligible PDB IDs in CSV order
# python scripts/audit_asd_matching.py --offline --limit 5 --output logs/audit_5

# NOTE: use a new output directory for each run to not mix earlier reports

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree
from prepare_asd import AA, annotations, digest, get_source, key, match_sites


def audit_one(pdb, sites, source): # here we return one diagnostic row per annotated site and a report for the structure

    # we use the same coordinates and residue selection as in prepare_asd.py
    # we also keep the first deposited model and all chains with eligible residues
    model = next(PDBParser(QUIET = True).get_structure(pdb, source).get_models())
    residues = [
        r for r in model.get_residues()
        if r.id[0] == ' ' and r.resname in AA and 'CA' in r]

    # a residue needs a C_alpha position for the graph, but its side chain may be what touches the ligand 
    # so we use all protein heavy atoms for the contact test
    atoms = np.array([a.coord for r in residues for a in r if a.element not in ('H', 'D')])
    candidates = [r for r in model.get_residues() if r.id[0].startswith('H_')]

    if not len(atoms):
        raise ValueError('no usable protein atoms')

    # after that we rerun the actual preprocessing rule at 4 matching tolerances
    statuses = {}
    for t in [1.0, 2.0, 3.0, 4.0]:
        try:
            # every site must have exactly one plausible copy, and two sites cannot claim the same copy.
            # we only need the outcome here for now
            match_sites(sites, candidates, atoms, t)
            statuses[str(t)] = dict(passed = True)

        except Exception as e:
            # we make sure to keep the reason and continue.
            # failed structure at one tolerance can still tell us useful info for the other three
            statuses[str(t)] = dict(passed = False, reason = str(e))

    # then we explain the outcome site by site, even when the structure failed
    # this second pass describes individual copies without assigning them
    rows = []
    for i, site in enumerate(sites):
        center = np.array(site['center'])
        matches = []

        for r in candidates:
            # a different compound may be physically closer to the center
            # so only compare copies of the ligand named in this CSV annotation
            if r.resname.strip() != site['ligand']:
                continue

            coords = np.array([a.coord for a in r if a.element not in ('H', 'D')])
            if not len(coords):
                continue

            # for each protein atom, we find its nearest ligand atom keep protein atoms within 4A to describe the part of the pocket in contact with this copy
            # this contact radius stays fixed in all four checks
            contact = atoms[cKDTree(coords).query(atoms)[0] <= 4.0]

            # because the CSV center may be nearer to the ligand's geometric center or to the center of the contacting protein atoms
            # we must measure both gaps
            # and if its with no contacts, infinity lets the ligand distance win the minimum
            ligand_d = float(np.linalg.norm(center - coords.mean(0)))
            contact_d = (
                float(np.linalg.norm(center - contact.mean(0)))
                if len(contact) else float('inf'))

            # the smaller centroid distance is the matching score (lower is better) 
            # the nearest atom distance is a different diagnostic, as it starts at the CSV center (not a prediction) and doesnt rank copies
            matches.append(
                dict(
                    instance = key(r),
                    score = min(ligand_d, contact_d),
                    ligand_centroid_distance = ligand_d,
                    contact_centroid_distance = contact_d,
                    center_nearest_ligand_atom = float(cKDTree(coords).query(center)[0])))

        matches.sort(key=lambda x: x['score'])

        # we then keep a row even if no usable copy exist
        # a blank field means that the measurement is unavailable, and a 0 would mean an exact coincidence
        # NOTE: matching_copies counts all usable copies before applying a tolerance
        row = dict(
            pdb_id = pdb,
            site_index = i,
            csv_line = site['csv_line'],
            ligand = site['ligand'],
            matching_copies = len(matches),
            best_instance = '',
            best_distance = '',
            second_best_distance = '',
            best_ligand_centroid_distance = '',
            best_contact_centroid_distance = '',
            center_nearest_ligand_atom = '')

        if matches:
            # here "best" means closest for this site alone 
            # but it can still be outside the tolerance or be the same copy preferred by another site
            best = matches[0]
            row.update(
                best_instance = best['instance'],
                best_distance = best['score'],
                second_best_distance = matches[1]['score'] if len(matches) > 1 else '',
                best_ligand_centroid_distance = best['ligand_centroid_distance'],
                best_contact_centroid_distance = (
                    best['contact_centroid_distance']
                    if np.isfinite(best['contact_centroid_distance']) else ''
                ),
                center_nearest_ligand_atom = best['center_nearest_ligand_atom'])

        for t in [1, 2, 3, 4]:
            row[f'candidates_within_{t}A'] = sum(x['score'] <= t for x in matches)
        rows.append(row)

    # here "audited" means that we completed the analysis
    # the pass/fail decision at each tolerance is recorded separately in policy_checks
    return rows, dict(
        pdb_id = pdb,
        status = 'audited',
        source_sha256 = digest(source),
        residues = len(residues),
        chains = sorted(set(r.parent.id for r in residues)),
        sites = len(sites),
        policy_checks = statuses)


def main(): # here we select structures from the CSV, audit each one and save the two reports
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type = Path, default = Path('data/vnegnn/asd/asd_data.csv'))
    p.add_argument('--sources', type = Path, default = Path('data/vnegnn/asd20/sources'))
    p.add_argument('--output', type = Path, default = Path('logs/asd_matching_audit20'))
    p.add_argument('--limit', type = int, default = 20)
    p.add_argument('--offline', action='store_true')
    a = p.parse_args()

    if a.output.exists():
        raise SystemExit('output already exists, choose another --output directory')
    if a.limit <= 0:
        raise ValueError('limit must be positive')
    
    a.output.mkdir(parents = True)
    a.sources.mkdir(parents = True, exist_ok = True)

    # we read allosteric = 1 rows and group their sites by PDB ID 
    # we start from the CSV rather than the final test split so that we can check the structures that preprocessing excluded
    # the limit counts attempts, not successes

    groups = annotations(a.csv)
    names = list(groups)[:a.limit]
    rows, reports = [], []

    for pdb in names:
        try:
            # here we use the original PDB file because the prepared protein.pdb has no ligands
            # missing sources are downloaded unless --offline is set in the command
            source = get_source(pdb, a.sources, a.offline)
            per_site, report = audit_one(pdb, groups[pdb], source)
            rows.extend(per_site)
            reports.append(report)

            print(pdb, 'strict 2A:', report['policy_checks']['2.0']['passed'], flush = True)

        except Exception as e:
            reports.append(dict(pdb_id = pdb, status = 'failed', reason = str(e)))
            print(pdb, str(e), flush = True)

    # then we save the evidence at two levels 
    # the CSV lets us trace any suspicious match back to its source row (its only written if we have site records)
    if rows:
        with (a.output / 'matching_per_site.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # the json file includes every attempted structure, even those with no site rows
    # and the CSV and PDB hashes identify the input versions used for this audit
    result = dict(
        csv_sha256 = digest(a.csv),
        selected_ids = names,
        interpretation = (
            'geometry only, row-level allosteric labels dont verify each ligand instance'
            'tolerances 1/2/3/4A are diagnostic and no evaluation labels are changed'),
        structures = reports)
    
    (a.output / 'matching_audit.json').write_text(json.dumps(result, indent=2))
    print('Audit saved to', a.output)


if __name__ == '__main__':
    main()
