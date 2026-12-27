"""ASD localization metrics in Angstroms; independent of model loading."""

# This module measures how closely VN-EGNN's predicted pockets match the
# annotated allosteric sites. It takes predictions and reference data as input,
# so we can score saved predictions without running the network again.
#
# The evaluator uses these functions in order:
#   1. ranked_pockets  Merge nearby predictions and rank pockets by confidence.
#   2. site_metrics    Score each reference site using six prediction budgets.
#   3. aggregate       Summarize success rates across sites and proteins.
#
# All coordinates must be in the same reference frame and in angstroms (Å).
# The caller must undo any coordinate scaling used by the model before scoring.

import numpy as np
from sklearn.cluster import MeanShift


# 1. Turn virtual-node predictions into a ranked list of candidate pockets.


def ranked_pockets(coords, scores, clustering=True):
    """Return pocket centers and their scores, ordered from highest confidence to lowest."""
    # Each virtual node predicts one (x, y, z) position and one confidence
    # score. Flatten the scores so that both (K,) and (K, 1) inputs work.
    coords = np.asarray(coords, dtype=float)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    # A missing score would break the pairing between positions and ranks.
    # An empty set would also leave us with no distances to minimize later.
    if coords.shape != (len(scores), 3) or not len(scores):
        raise ValueError('Expected nonempty (K,3) predictions and K confidence scores')
    if not np.isfinite(coords).all() or not np.isfinite(scores).all():
        raise ValueError('Non-finite model predictions')

    # Several virtual nodes can converge on the same pocket. Group them by
    # position so duplicate predictions need not occupy several top ranks.
    if clustering and len(coords) > 1:
        labels = MeanShift().fit_predict(coords)
        groups = [labels == i for i in np.unique(labels)]

        # Each group contributes one mean position and one mean confidence.
        # Averaging the scores avoids rewarding a pocket just for having more nodes.
        coords = np.stack([coords[g].mean(axis=0) for g in groups])
        scores = np.array([scores[g].mean() for g in groups])

    # Negating scores puts the highest first. A stable sort preserves the
    # current order of ties, which matters when a budget cuts through a tie.
    order = np.argsort(-scores, kind='stable')
    return coords[order], scores[order]


# 2. Measure how close the ranked pockets come to each annotated site.


def site_metrics(name, pockets, centers, ligand_coords, ligand_ids, threshold=4.0):
    """Return one record per reference site and prediction budget for one protein.

    Pass the ranked coordinates from ranked_pockets() as pockets. The remaining
    coordinates and IDs come from binding.npz. The default 4 Å threshold scores
    predictions; the 2 Å default in prepare_asd.py is for matching annotations
    to ligand copies before evaluation.
    """
    centers = np.asarray(centers)
    m = len(centers)

    # prepare_asd.py stores all ligand atoms together. An atom's ligand ID
    # points to its reference center, so the IDs must cover sites 0 through M-1.
    if not np.array_equal(np.unique(ligand_ids), np.arange(m)):
        raise ValueError('Reference center indices and ligand IDs do not correspond')

    # A budget is the maximum number of ranked pockets we consider. Fixed
    # budgets ask how useful the first few guesses are. Top M allows as many
    # guesses as there are annotated sites; Top M + 2 allows two more.
    # "all" shows what the returned pockets cover regardless of ranking.
    budgets = {
        'top1': 1,
        'top3': 3,
        'top5': 5,
        'topM': m,
        'topM_plus2': m + 2,
        'all': len(pockets),
    }
    records = []

    # Score each site independently. A prediction can count for more than one
    # nearby site; we do not remove a pocket once it has matched a site.
    for site, center in enumerate(centers):
        # Restrict the atom comparison to this site's matched ligand copy.
        # Otherwise a nearby copy of the same compound could give a false hit.
        atoms = ligand_coords[ligand_ids == site]
        for label, budget in budgets.items():
            # Slicing also handles short lists: Top 5 uses just three predictions
            # if clustering produced three pockets. Save the actual count below.
            selected = pockets[:budget]

            # DCC: distance from the closest selected pocket to the annotated
            # center. Each row gives one 3D displacement from that center.
            dcc = float(np.linalg.norm(selected - center, axis=1).min())

            # DCA: distance from a selected pocket center to the closest ligand
            # atom. A prediction may be near one end of a long ligand even if
            # it is far from the annotated center.
            # For P pockets and A atoms, broadcasting gives (P, A, 3) offsets.
            # The norm gives P × A distances; the minimum picks the closest pair.
            dca = float(
                np.linalg.norm(selected[:, None, :] - atoms[None, :, :], axis=2).min()
            )

            # The two minima may come from different pockets. Keep both raw
            # distances and score each separately, including the boundary at 4 Å
            # when using the default threshold.
            records.append(
                dict(
                    protein_name=name,
                    site_index=site,
                    budget=label,
                    predictions_used=len(selected),
                    dcc_angstrom=dcc,
                    dca_angstrom=dca,
                    dcc_success=int(dcc <= threshold),
                    dca_success=int(dca <= threshold),
                )
            )
    return records


# 3. Summarize the site records across all evaluated proteins.


def aggregate(records):
    """Return DCC and DCA success rates as fractions from 0 to 1 for each budget.

    Example: protein A has 1 hit out of 1 site, and protein B has 1 out of 3.
    With equal weight per site, the rate is 2/4 = 50%. With equal weight per
    protein, it is (1/1 + 1/3) / 2 ≈ 66.7%. Both proteins have at least one
    hit, but the second calculation still accounts for B's two missed sites.
    """
    output = {}
    # Each site appears once per budget. Separate the budgets before counting
    # sites so that, for example, Top 1 and Top 5 remain distinct experiments.
    for budget in dict.fromkeys(r['budget'] for r in records):
        rows = [r for r in records if r['budget'] == budget]
        proteins = list(dict.fromkeys(r['protein_name'] for r in rows))
        result = dict(proteins=len(proteins), sites=len(rows))

        for metric in ['dcc', 'dca']:
            key = metric + '_success'

            # Site-weighted: the mean of the 0/1 flags is the fraction of all
            # annotated sites found. Proteins with many sites contribute more.
            result[metric + '_site_weighted'] = float(np.mean([r[key] for r in rows]))

            # Protein-weighted: first find the fraction of sites recovered in
            # each protein, then give every protein equal weight in the mean.
            result[metric + '_protein_weighted'] = float(
                np.mean([
                    np.mean([r[key] for r in rows if r['protein_name'] == name])
                    for name in proteins
                ])
            )
        output[budget] = result
    return output
