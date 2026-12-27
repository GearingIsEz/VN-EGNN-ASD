"""Read-only ASD geometric audit; never changes annotations or prepared data."""

# An ASD row names a ligand, but a PDB structure may contain several copies.
# Before using one copy's atoms as a reference, we want to know whether the
# annotated pocket center identifies that copy unambiguously.
#
# The audit answers two questions:
#   1. Would the whole structure pass preprocessing at 1, 2, 3 or 4 Å?
#   2. Which ligand copies are close enough to explain each individual site?
#
# Geometry alone cannot establish that a particular copy is allosteric.
# This script checks the reference data, not predictions from VN-EGNN.
#
# Run from the repository root with prepare_asd.py in the same scripts/ folder:
#   python scripts/audit_asd_matching.py
#   python scripts/audit_asd_matching.py --offline --limit 5 --output logs/audit_5
# The default run checks the first 20 eligible PDB IDs in CSV order.
# Use a new output directory for each run to keep earlier reports intact.

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree
from prepare_asd import AA, annotations, digest, get_source, key, match_sites


def audit_one(pdb, sites, source):
    """Return one diagnostic row per annotated site and a report for the structure."""

    # 1. Use the same coordinates and residue selection as prepare_asd.py.
    # Keep the first deposited model and all chains with eligible residues.
    # Changing the coordinate frame here would make the comparison misleading.
    model = next(PDBParser(QUIET=True).get_structure(pdb, source).get_models())
    residues = [
        r for r in model.get_residues()
        if r.id[0] == ' ' and r.resname in AA and 'CA' in r
    ]

    # A residue needs a Cα position for the graph, but its side chain may be
    # what touches the ligand. Use all protein heavy atoms for the contact test.
    atoms = np.array([
        a.coord for r in residues for a in r if a.element not in ('H', 'D')
    ])
    candidates = [r for r in model.get_residues() if r.id[0].startswith('H_')]
    if not len(atoms):
        raise ValueError('No usable protein atoms')

    # 2. Rerun the actual preprocessing rule at four matching tolerances.
    # The default is 2 Å. These distances decide which ligand copy could belong
    # to an annotation; they do not change the evaluator's 4 Å success threshold.
    statuses = {}
    for t in [1.0, 2.0, 3.0, 4.0]:
        try:
            # Every site must have exactly one plausible copy, and two sites
            # cannot claim the same copy. We only need the outcome here.
            match_sites(sites, candidates, atoms, t)
            statuses[str(t)] = dict(passed=True)
        except Exception as e:
            # Keep the reason and continue. A structure that fails at one
            # tolerance can still tell us something at the other three.
            statuses[str(t)] = dict(passed=False, reason=str(e))

    # 3. Explain the outcome site by site, even when the structure failed.
    # This second pass describes individual copies without assigning them.
    rows = []
    for i, site in enumerate(sites):
        center = np.array(site['center'])
        matches = []

        for r in candidates:
            # A different compound may be physically closer to the center.
            # Only compare copies of the ligand named in this CSV annotation.
            if r.resname.strip() != site['ligand']:
                continue

            coords = np.array([a.coord for a in r if a.element not in ('H', 'D')])
            if not len(coords):
                continue

            # For each protein atom, find its nearest ligand atom. Keep protein
            # atoms within 4 Å to describe the part of the pocket in contact
            # with this copy. This contact radius stays fixed in all four checks.
            contact = atoms[cKDTree(coords).query(atoms)[0] <= 4.0]

            # The CSV center may be nearer to the ligand's geometric center or
            # to the center of the contacting protein atoms. Measure both gaps.
            # With no contacts, infinity lets the ligand distance win the minimum.
            ligand_d = float(np.linalg.norm(center - coords.mean(0)))
            contact_d = (
                float(np.linalg.norm(center - contact.mean(0)))
                if len(contact) else float('inf')
            )

            # The smaller centroid distance is the matching score (lower is
            # better). The nearest-atom distance is a separate diagnostic: it
            # starts at the CSV center, not a prediction, and does not rank copies.
            matches.append(
                dict(
                    instance=key(r),
                    score=min(ligand_d, contact_d),
                    ligand_centroid_distance=ligand_d,
                    contact_centroid_distance=contact_d,
                    center_nearest_ligand_atom=float(cKDTree(coords).query(center)[0]),
                )
            )

        matches.sort(key=lambda x: x['score'])

        # Keep a row even if no usable copy exists. A blank field means the
        # measurement is unavailable; a zero would mean an exact coincidence.
        # matching_copies counts all usable copies before applying a tolerance.
        row = dict(
            pdb_id=pdb,
            site_index=i,
            csv_line=site['csv_line'],
            ligand=site['ligand'],
            matching_copies=len(matches),
            best_instance='',
            best_distance='',
            second_best_distance='',
            best_ligand_centroid_distance='',
            best_contact_centroid_distance='',
            center_nearest_ligand_atom='',
        )

        if matches:
            # "Best" means closest for this site alone. It can still be outside
            # the tolerance or be the same copy preferred by another site.
            best = matches[0]
            row.update(
                best_instance=best['instance'],
                best_distance=best['score'],
                second_best_distance=matches[1]['score'] if len(matches) > 1 else '',
                best_ligand_centroid_distance=best['ligand_centroid_distance'],
                best_contact_centroid_distance=(
                    best['contact_centroid_distance']
                    if np.isfinite(best['contact_centroid_distance']) else ''
                ),
                center_nearest_ligand_atom=best['center_nearest_ligand_atom'],
            )

        # Example: copies at 1.6 Å and 2.7 Å give one candidate at 2 Å but two
        # at 3 Å. A wider tolerance can resolve a missing match or introduce
        # ambiguity. These counts explain why the pass rate need not increase.
        for t in [1, 2, 3, 4]:
            row[f'candidates_within_{t}A'] = sum(x['score'] <= t for x in matches)
        rows.append(row)

    # "audited" means we completed the analysis. The pass/fail decision at
    # each tolerance is recorded separately in policy_checks.
    return rows, dict(
        pdb_id=pdb,
        status='audited',
        source_sha256=digest(source),
        residues=len(residues),
        chains=sorted(set(r.parent.id for r in residues)),
        sites=len(sites),
        policy_checks=statuses,
    )


def main():
    """Select structures from the CSV, audit each one and save the two reports."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, default=Path('data/vnegnn/asd/asd_data.csv'))
    p.add_argument('--sources', type=Path, default=Path('data/vnegnn/asd20/sources'))
    p.add_argument('--output', type=Path, default=Path('logs/asd_matching_audit20'))
    p.add_argument('--limit', type=int, default=20)
    p.add_argument('--offline', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit('Output exists; choose another --output directory.')
    if a.limit <= 0:
        raise ValueError('Limit must be positive')
    a.output.mkdir(parents=True)
    a.sources.mkdir(parents=True, exist_ok=True)

    # Read allosteric=1 rows and group their sites by PDB ID. Starting from
    # the CSV rather than the final test split lets us examine the structures
    # that preprocessing excluded. The limit counts attempts, not successes.
    groups = annotations(a.csv)
    names = list(groups)[:a.limit]
    rows, reports = [], []
    for pdb in names:
        try:
            # Use the original PDB file because the prepared protein.pdb has
            # no ligands. Missing sources are downloaded unless --offline is set.
            source = get_source(pdb, a.sources, a.offline)
            per_site, report = audit_one(pdb, groups[pdb], source)
            rows.extend(per_site)
            reports.append(report)

            # Show the preprocessing default in the console. The JSON report
            # contains the results for all four tolerances.
            print(pdb, 'strict 2A:', report['policy_checks']['2.0']['passed'], flush=True)
        except Exception as e:
            # A missing file or unreadable structure prevents the audit itself.
            # Keep that separate from a completed audit with no unique match.
            reports.append(dict(pdb_id=pdb, status='failed', reason=str(e)))
            print(pdb, str(e), flush=True)

    # 4. Save the evidence at two levels. The CSV lets us trace a suspicious
    # match back to its source row. It is only written if we have site records.
    if rows:
        with (a.output / 'matching_per_site.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # The JSON includes every attempted structure, even those with no site rows.
    # The CSV and PDB hashes identify the input versions used for this audit.
    result = dict(
        csv_sha256=digest(a.csv),
        selected_ids=names,
        interpretation=(
            'Geometry only. Row-level allosteric labels do not verify each ligand instance. '
            'Tolerances 1/2/3/4A are diagnostic; no evaluation labels changed.'
        ),
        structures=reports,
    )
    (a.output / 'matching_audit.json').write_text(json.dumps(result, indent=2))
    print('Audit saved to', a.output)


if __name__ == '__main__':
    main()
