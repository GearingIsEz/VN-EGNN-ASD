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

# the ASD CSV file gives us the reference site centers
# but VN-EGNN also needs a 3D protein structure and one feature vector per residue
# so this script connects those inputs, keeping the answers separate from the
# protein features so that a later evaluation can score the predictions

# we have three stages:
# match CSV sites to ligands in the PDB file and save the geometry (prepare)
# encode each protein chain with ESM-2, then run validation (embeddings)
# check the saved files and list usable IDs in splits/test_ids_asd (validate)

# we then use --stage all to run them together (the default prepare stops after the first step)

# we also have two ordering rules to connect the files in raw/<PDB ID>/:
# Residue i in binding.npz must describe row i of embeddings.npz
# site j in binding_site_centers owns the atoms where ligand_ids == j

# NOTE: all distances below are in angstroms


# we restrict the sequence and the coordinate array to the same 20 amino acids
AA = set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
MODEL = 'esm2_t33_650M_UR50D' #1280 features per residue


def digest(path): # here we fingerprint a file so a later run can identify the exact input used
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def atomic_json(path, obj): # we finish writing the temporary file before replacing the previous json file, so that in case of a crash it doesnt leave a half written file
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)



def annotations(path): # here we group positive CSV annotations by the PDB id, keeping one record per site
    groups = {}

    with open(path, newline='', encoding='utf-8-sig') as f:

        for line, r in enumerate(csv.DictReader(f), 2):
            # a structure can also contain other ligands, so the allosteric flag applies to this row, not to every ligand in the structure
            if int(r['allosteric']) != 1:
                continue

            pdb = r['pdb_id'].strip().upper()

            if not re.fullmatch(r'[0-9A-Z]{4}', pdb):
                raise ValueError(f'CSV line {line}: invalid PDB ID {pdb}')
            
            # 1 row can describe several pockets, so we must read the list as data and require exactly one finite (xyz) triple per declared pocket
            centers = np.asarray(ast.literal_eval(r['pocket_centers']), dtype=float)

            if centers.shape != (int(r['num_pockets']), 3) or not np.isfinite(centers).all():
                raise ValueError(f'CSV line {line}: invalid pocket centers')
            
            ligand = r['ligand_id'].strip().upper()

            for center in centers:
                site = dict(ligand=ligand, center=center.tolist(), csv_line=line)
                bucket = groups.setdefault(pdb, [])

                # we should avoid counting a repeated annotation twice, so we make sure different ligand names or distinct centers for the same ligand remain separate
                if not any(s['ligand'] == ligand and np.allclose(s['center'], center, atol=1e-5, rtol=0) for s in bucket):
                    bucket.append(site)

    return groups



def get_source(pdb, cache, offline): # here we reuse the deposited PDB file, and only downloading it on a cache miss
    path = cache / f'{pdb}.pdb'

    if not path.exists():
        if offline:
            raise ValueError(f'Missing cached structure: {path}')
        
        url = f'https://files.rcsb.org/download/{pdb}.pdb'
        request = urllib.request.Request(url, headers={'User-Agent': 'ASD-VNEGNN-preprocessing/1.0'})

        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()

        # a server error page isnt a structure, so we only publish the cache entry after this basic check and a complete write to the temporary path
        if b'ATOM  ' not in data:
            raise ValueError('download isnt a usable PDB structure')
        
        tmp = path.with_suffix('.part')
        tmp.write_bytes(data)
        tmp.replace(path)

    return path




def key(residue): # here we include the chain, hetero flag, number and insertion code to distinguish copies
    return f'{residue.parent.id}:{residue.id[0]}:{residue.id[1]}:{residue.id[2]}'



def match_sites(sites, candidates, protein_atoms, tolerance):
    # here we return one ligand heavy-atom array and one audit record per CSV site

    # we group by ligand name changes processing order, and then store each result at its original site index so later distance calculations use the right atoms
    matched = [None] * len(sites)
    audit = []

    for name in sorted({s['ligand'] for s in sites}):

        # this mapping assumes that we have one PDB residue per ligand, but a composite name needs a separate rule for combining several residues
        if not re.fullmatch(r'[A-Z0-9]{1,3}', name):
            raise ValueError(f'ligand identifier {name!r} isnt supported, you need manual mapping')
        
        indices = [i for i,s in enumerate(sites) if s['ligand'] == name]
        ligands = [r for r in candidates if r.resname.strip() == name]

        if len(ligands) < len(indices):
            raise ValueError(f'{name}: {len(indices)} sites but only {len(ligands)} ligand copies in model 1')
        
        # rows are annotations for this name and columns are physical copies
        # a copy with no heavy atoms cannot be matched and keep infinite cost
        xyz = [np.array([a.coord for a in r if a.element not in ('H','D')]) for r in ligands]
        cost = np.full((len(indices),len(ligands)), np.inf)
        modes = {}

        for j,coords in enumerate(xyz):
            if len(coords) == 0:
                continue

            # a pocket center can lie closer to the surrounding protein than to the ligand's own center, so we must try both geometric estimates
            # the tree finds each protein's nearest ligand atom without building a full matrix of distances, and atoms within 4A define the contacts
            contact = protein_atoms[cKDTree(coords).query(protein_atoms)[0] <= 4.0]
            references = [('ligand_centroid',coords.mean(0))]

            if len(contact):
                references.append(('contact_atom_centroid',contact.mean(0)))

            # ii is the row in this ligand's cost matrix, while i is the site index in the whole structure
            # we record which estimate gave the smaller gap
            for ii,i in enumerate(indices):
                dist, mode = min((float(np.linalg.norm(np.array(sites[i]['center'])-c)),m) for m,c in references)
                cost[ii,j] = dist
                modes[ii,j] = mode

        # the default 2A tolerance is a preprocessing heuristic, not the 4A prediction success threshold used by the separate evaluator
        # if any site has zero or multiple plausible copies, we skip the structure
        if not np.all((cost <= tolerance).sum(axis=1) == 1):
            raise ValueError(f'{name}: missing or ambiguous center to ligand mapping within {tolerance} A, best distances {cost.min(axis=1).tolist()}')
        

        # 2 sites can still point to the same single copy we must find the assignment with the smallest total distance, then check every assigned pair
        rows, cols = linear_sum_assignment(cost)

        if any(cost[i,j] > tolerance for i,j in zip(rows,cols)):
            raise ValueError(f'{name}: ligand copies cant be assigned 1-to-1')
        
        for ii,j in zip(rows,cols):
            i = indices[ii]
            matched[i] = xyz[j]
            audit.append(dict(site_index=i, ligand_instance=key(ligands[j]), distance=float(cost[ii,j]), match_definition=modes[ii,j], **sites[i]))

    return matched, sorted(audit, key=lambda a:a['site_index'])




def prepare(pdb, sites, args, source): # here we write the protein, reference arrays and matching decisions for one structure

    structure = PDBParser(QUIET=True).get_structure(pdb, source)

    # we use all eligible chains in the first deposited model, and dont generate symmetry copies because the CSV centers refer to a fixed coordinate frame
    model = next(structure.get_models())

    # each graph node needs both an amino acid identity and a C_alpha position. We need to derive all residue arrays from this same ordered list to keep them aligned
    residues = [r for r in model.get_residues() if r.id[0] == ' ' and r.resname in AA and 'CA' in r]

    if not residues:
        raise ValueError('No standard protein residues with alpha carbons')
    
    # we must match before removing ligands, then use all protein heavy atoms for contacts including side chains, and only hetero residues as possible ligands
    atoms = np.array([a.coord for r in residues for a in r if a.element not in ('H','D')])
    candidates = [r for r in model.get_residues() if r.id[0].startswith('H_')]
    ligands,audit = match_sites(sites,candidates,atoms,args.match_tolerance)

    # unlike the contact centroid above, the repository's residue label uses only the C_alpha atom
    # so a residue is positive if any matched ligand heavy atom lies within 4A 
    # the labels are reference data and no weights are updated
    coords = np.array([r['CA'].coord for r in residues])
    ligand_coords = np.concatenate(ligands)
    labels = cKDTree(ligand_coords).query(coords)[0] <= 4.0

    # we build the files together in a temporary directory, so that if preparation fails midway, the loader shouldnt see a mixture of old and new files
    target = args.root / 'raw' / pdb
    if target.exists() and not args.overwrite:
        raise ValueError(f'{target} exists, use --overwrite to replace the generated data')
    
    stage = Path(tempfile.mkdtemp(prefix=f'{pdb}-',dir=args.root / 'staging'))

    try:
        selected = {r.full_id for r in residues}

        class ProteinOnly(Select): # here we keep the input protein separate from the ligands used for scoring

            def accept_model(self, m): return m.id == model.id

            def accept_residue(self,r): return r.full_id in selected

            def accept_atom(self,a): # if a atom has alternative positions, we export only the one selected by the parser, consistent with the coordinates above
                return a.element not in ('H','D') and (not a.is_disordered() or a.get_parent()[a.name].selected_child is a)
            
        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(stage/'protein.pdb'), ProteinOnly())

        # here we compute residue depths on the exported protein so excluded molecules dont contribute to the surface used by MSMS
        clean = PDBParser(QUIET=True).get_structure(pdb,stage/'protein.pdb')[0]
        if args.depth == 'msms':
            depth = ResidueDepth(clean)
            depths = np.array([depth[r.parent.id,r.id][0] for r in residues])

        else:
            # --depth unused zero keeps the expected field for this backbone which ignores depth, these zeros arent measurements
            depths = np.zeros(len(residues))

        if not np.isfinite(depths).all():
            raise ValueError('non-finite residue depths')
        

        # here we keep the original site centers and store the matched atoms separately
        # e.g. two ligands with 2 and 3 atoms give IDs [0, 0, 1, 1, 1], so the evaluator can recover each site's atoms after concatenation
        np.savez_compressed(stage/'binding.npz', res_coords=coords.astype(np.float32),
                            
            res_names = np.array([r.resname for r in residues]),
            res_ids = np.array([r.id[1] for r in residues]), chains=np.array([r.parent.id for r in residues]),

            insertion_codes = np.array([r.id[2] for r in residues]),
            res_depths = depths.astype(np.float32), binding_residues=labels,
            binding_site_centers = np.array([s['center'] for s in sites],dtype=np.float32),

            ligand_coords = ligand_coords.astype(np.float32),
            ligand_ids = np.repeat(np.arange(len(ligands)),[len(c) for c in ligands]))
        
        # we then link each match back to its CSV row and PDB residue 
        # the input hashes and settings let a reader trace why 2 preparations may differ
        atomic_json(stage/'metadata.json',dict(pdb_id=pdb,source_sha256=digest(source),
                                               
            source_url = f'https://files.rcsb.org/download/{pdb}.pdb',csv_sha256=digest(args.csv),
            structure_policy = 'first model; deposited coordinates; all standard protein chains; no assembly expansion',
            center_policy = 'CSV centers preserved',depth_mode=args.depth,match_tolerance=args.match_tolerance,
            sequence = ''.join(seq1(r.resname) for r in residues), residue_keys=[key(r) for r in residues], sites=audit))
        

        # when replacing the complete folder it also removes any old embeddings, which can no longer correspond to the newly selected residues
        if target.exists(): shutil.rmtree(target)
        stage.replace(target)

    finally:
        if stage.exists(): shutil.rmtree(stage)


def embeddings(root, ids, device): # here we save one ESM-2 feature vector for every retained residue in each protein

    import torch
    import esm

    # we load the pretrained model once for all structures. 
    # eval mode turns off training behavior such as dropout, and inference_mode below skips gradients
    model, alphabet = esm.pretrained.load_model_and_alphabet(MODEL)
    model = model.eval().to(device)
    convert = alphabet.get_batch_converter()

    for pdb in ids:
        folder = root/'raw'/pdb

        try:
            # here we use only residues that have coordinates.
            # a full reference sequence can contain unresolved residues and shift all subsequent features
            with np.load(folder/'binding.npz') as b:
                chains = b['chains']; names = b['res_names']; coords = b['res_coords']
            sequence = ''.join(seq1(str(n)) for n in names)
            reps = []

            # we encode chains separately so the end of one chain is not treated as a sequence neighbor of the next and keep the PDB's chain order
            for chain in dict.fromkeys(chains):
                seq = ''.join(seq1(str(n)) for n in names[chains == chain])
                _,_,tokens = convert([(str(chain),seq)])

                # we take the last ESM-2 layer and the first (only) sequence, then discard the start and end tokens (neither has a C_alpha atom)
                with torch.inference_mode():
                    rep = model(tokens.to(device),repr_layers=[33],return_contacts=False)['representations'][33][0,1:len(seq)+1]
                reps.append(rep.cpu().numpy())

            # then we stack the chain blocks back into residue order. 
            # a wrong width or missing row would pair the graph coordinates with invalid features
            array = np.concatenate(reps).astype(np.float32)
            if array.shape != (len(coords),1280) or not np.isfinite(array).all():
                raise ValueError('invalid ESM embedding shape/values')
            
            np.savez_compressed(folder/'embeddings.npz',residue_embeddings=array, sequence=sequence, model_name=MODEL, protein_sha256=digest(folder/'protein.pdb'))
            
            print(f'{pdb}: embeddings ready',flush=True)

        except Exception as exc:
            (folder/'embeddings.npz').unlink(missing_ok=True)
            print(f'{pdb}: embedding failure: {exc}',flush=True)


def validate(root, ids): # here we write the test split using only IDs whose saved files pass the checks
    ready = []

    # NOTE: these checks use assert, so run with normal Python settings (without -O)!
    for pdb in ids:
        folder = root/'raw'/pdb

        try:
            meta = json.loads((folder/'metadata.json').read_text())

            with np.load(folder/'binding.npz') as b, np.load(folder/'embeddings.npz') as e:

                # 2 proteins can have the same number of residues, we must also compare the sequence and protein file hash to catch stale embeddings
                n = len(b['res_coords'])
                assert e['residue_embeddings'].shape == (n,1280)
                assert str(e['sequence']) == meta['sequence']
                assert str(e['protein_sha256']) == digest(folder/'protein.pdb')

                # invalid numbers can propagate through graph construction or turn a distance comparison into a misleading prediction miss
                assert np.isfinite(e['residue_embeddings']).all()
                for k in ('res_coords','res_depths','ligand_coords','binding_site_centers'):
                    assert np.isfinite(b[k]).all(),k

                # each residue needs one label, name, depth and coordinate triple
                assert len(b['binding_residues']) == len(b['res_names']) == len(b['res_depths']) == n
                assert b['res_coords'].shape == (n,3)

                # each ligand atom needs one site ID
                # e.g. for three centers IDs may repeat but must include 0, 1, 2 and no others
                assert len(b['ligand_coords']) == len(b['ligand_ids'])
                assert np.array_equal(np.unique(b['ligand_ids']),np.arange(len(b['binding_site_centers'])))

            ready.append(pdb)

        except Exception as exc:
            print(f'{pdb}: not evaluation-ready ({type(exc).__name__}: {exc})')

    # we then replace the split rather than appending, so a limited run lists only the structures that passed validation in that run
    (root/'splits'/'test_ids_asd').write_text(''.join(p+'\n' for p in ready))
    print(f'evaluation ready: {len(ready)}/{len(ids)}, split updated')

    return ready


def main(): # here we select the structures once and pass successful IDs to each requested stage

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,default=Path('data/vnegnn/asd/asd_data.csv'))
    p.add_argument('--root',type=Path,default=Path('data/vnegnn/asd'))
    p.add_argument('--stage',choices=['prepare','embeddings','validate','all'],default='prepare')
    p.add_argument('--limit',type=int)
    p.add_argument('--ids',nargs='+',help='Explicit PDB IDs')
    p.add_argument('--depth',choices=['msms','unused-zero'],default='msms')
    p.add_argument('--match-tolerance',type=float,default=2.0)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--overwrite',action='store_true')

    args = p.parse_args()
    if args.match_tolerance <= 0 or (args.limit is not None and args.limit <= 0):
        p.error('Tolerance and limit must be positive')

    # here we use the first occurrence of each PDB ID in the positive rows unless the caller gives an explicit order
    # the limit counts attempts (not successes), so if two of the first ten fail, we keep 8 rather than selecting substitutes
    groups = annotations(args.csv)
    ids = [x.upper() for x in args.ids] if args.ids else list(groups)
    if any(x not in groups for x in ids): p.error('requested ID doesnt have allosteric annotation')
    ids = ids[:args.limit] if args.limit else ids


    # we keep downloaded originals (sources) separate from the loader's inputs (raw), temporary work (staging) and lists of eligible structures (splits)
    for sub in ['raw','sources','staging','splits']: (args.root/sub).mkdir(parents=True,exist_ok=True)

    if args.stage in ('prepare','all'):
        if args.depth == 'msms' and not shutil.which('msms'):
            p.error('MSMS missing, you need to install MSMS or use --depth unused-zero for VN-EGNN inference only (see the README)')

        # a previous test list may refer to files about to be replaced
        # only validation can declare the newly prepared structures ready again
        (args.root/'splits'/'test_ids_asd').write_text('')
        report = []
        success = []

        for pdb in ids:
            try:
                source=get_source(pdb,args.root/'sources',args.offline)
                prepare(pdb,groups[pdb],args,source)
                success.append(pdb);report.append(dict(pdb_id=pdb,status='prepared'))
                print(f'{pdb}: prepared',flush=True)

            except Exception as exc:
                # a failed match excludes the whole structure, not just one site
                # so we record the reason so exclusions are distinguishable from model errors when reporting how much of the dataset was evaluated
                report.append(dict(pdb_id=pdb,status='failed',reason=str(exc)))
                print(f'{pdb}: failed: {exc}',flush=True)

        atomic_json(args.root/'preparation_report.json',report)
        (args.root/'splits'/'prepared_ids_asd').write_text(''.join(x+'\n' for x in success))
        ids=success

    else:
        # when resuming we must use the last preparation list rather than scanning raw/
        # the directory may also contain structures left over from older runs
        prepared=set((args.root/'splits'/'prepared_ids_asd').read_text().split())
        ids=[x for x in ids if x in prepared]

    if args.stage in ('embeddings','all') and ids: embeddings(args.root,ids,args.device)
    if args.stage in ('embeddings','validate','all'): validate(args.root,ids)
    elif args.stage == 'prepare': print(f'prepared {len(ids)} structures, you now must run --stage embeddings next (test split isnt ready yet)')

if __name__ == '__main__': main()
