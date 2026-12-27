import numpy as np
from sklearn.cluster import MeanShift

# in here we measure how closely VN-EGNN's predicted pockets match the annotated allosteric sites 
# it takes predictions and reference data as input, so we can score saved predictions without running the network again

# we have three stages:
# merge nearby predictions and rank pockets by confidence (ranked_pockets)
# score each reference site using six prediction budgets (site_metric, budgets are explained there)
# summarize success rates across sites and proteins (aggregate)

# all coordinates must be in the same reference frame and in angstroms, and the caller must undo any coordinate scaling used by the model before scoring

def ranked_pockets(coords, scores, clustering=True): # here we return pocket centers and their scores, ordered from highest confidence to lowest

    # each virtual node predicts one (x y z) position and one confidence score
    # we then flatten the scores so that both (K,) and (K, 1) inputs work
    coords = np.asarray(coords, dtype=float)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    # a missing score would break the pairing between positions and ranks
    # and an empty set would also leave us with no distances to minimize later

    if coords.shape != (len(scores), 3) or not len(scores):
        raise ValueError('expected nonempty (K,3) predictions and K confidence scores')
    if not np.isfinite(coords).all() or not np.isfinite(scores).all():
        raise ValueError('non-finite model predictions')
    
    # several virtual nodes can converge on the same pocket, so we group them by position so duplicate predictions shoudnt occupy several top ranks
    if clustering and len(coords) > 1:
        labels = MeanShift().fit_predict(coords)
        groups = [labels == i for i in np.unique(labels)]

        # each group contributes one mean position and one mean confidence, and averaging the scores avoids rewarding a pocket just for having more nodes
        coords = np.stack([coords[g].mean(axis=0) for g in groups])
        scores = np.array([scores[g].mean() for g in groups])

    # negating scores puts the highest first
    # a stable sort preserves the current order of ties, which matters when a budget goes through a tie
    order = np.argsort(-scores, kind='stable')
    return coords[order], scores[order]


def site_metrics(name, pockets, centers, ligand_coords, ligand_ids, threshold=4.0):
    # here we return one record per reference site and prediction budget for one protein

    # we pass the ranked coordinates from ranked_pockets() as pockets
    # the remaining coordinates and IDs come from binding.npz
    # the default 4A threshold scores predictions, and the 2A default in prepare_asd.py is for matching annotations to ligand copies before evaluation

    centers = np.asarray(centers)
    m = len(centers)

    # prepare_asd.py stores all ligand atoms together
    # an atom's ligand ID points to its reference center, so the IDs must cover sites 0 through M - 1
    if not np.array_equal(np.unique(ligand_ids), np.arange(m)):
        raise ValueError('reference center indices and ligand IDs dont correspond')
    
    # a budget is the maximum number of ranked pockets we consider, and fixed budgets ask how useful the first few guesses are
    # top M allows as many guesses as there are annotated sites 
    # top M + 2 allows two more, and "all" shows what the returned pockets cover regardless of ranking
    budgets = {'top1':1, 'top3':3, 'top5':5, 'topM':m, 'topM_plus2':m+2, 'all':len(pockets)}
    records = []

    # we score each site independently 
    # a prediction can count for more than one nearby site, so we dont remove a pocket once it has matched a site
    for site, center in enumerate(centers):

        # we then restrict the atom comparison to this site's matched ligand copy, otherwise a nearby copy of the same compound could give a false hit
        atoms = ligand_coords[ligand_ids == site]

        for label, budget in budgets.items():
            # slicing also handles short lists, top 5 uses just three predictions if clustering produced three pockets
            # then save the actual count below
            selected = pockets[:budget]

            # distance from the closest selected pocket to the annotated center
            # each row gives one 3D displacement from that center
            dcc = float(np.linalg.norm(selected-center, axis=1).min())

            # distance from a selected pocket center to the closest ligand atom
            # a prediction may be near one end of a long ligand even if it is far from the annotated center
            # for P pockets and A atoms, broadcasting gives (P,A,3) offsets, the norm gives P × A distances, and the minimum picks the closest pair
            dca = float(np.linalg.norm(selected[:,None,:]-atoms[None,:,:], axis=2).min())

            # the two minimums can come from different pockets, so we keep both raw distances and score each separately
            # including the boundary at 4A when using the default threshold.
            records.append(dict(protein_name=name, site_index=site, budget=label,
                                predictions_used=len(selected), dcc_angstrom=dcc, dca_angstrom=dca,
                                dcc_success=int(dcc<=threshold), dca_success=int(dca<=threshold)))
            
    return records


def aggregate(records): # in here we return DCC and DCA success rates as fractions from 0 to 1 for each budget
    output = {}

    # each site appears once per budget, so we separate the budgets before counting sites (e.g. this makes sure Top 1 and Top 5 remain as distinct experiments)
    for budget in dict.fromkeys(r['budget'] for r in records):
        rows = [r for r in records if r['budget']==budget]
        proteins = list(dict.fromkeys(r['protein_name'] for r in rows))
        result = dict(proteins=len(proteins), sites=len(rows))

        for metric in ['dcc','dca']:
            key = metric + '_success'
            # this is site weighted: the mean of the 0/1 flags is the fraction of all annotated sites found (proteins with many sites contribute more)
            result[metric + '_site_weighted'] = float(np.mean([r[key] for r in rows]))

            # this is protein weighted: we first find the fraction of sites recovered in each protein, then give every protein equal weight in the mean
            result[metric + '_protein_weighted'] = float(np.mean([
                np.mean([r[key] for r in rows if r['protein_name']==name]) for name in proteins]))
            
        output[budget] = result

    return output
