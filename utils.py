import gzip
import json
import os
import re

import hdf5plugin
import numpy as np
import pandas as pd
import sklearn.metrics
from Bio.PDB import PDBParser
from scipy.sparse import csr_matrix
from scipy.stats import chi2 as chi2_dist, hypergeom

from logger_config import get_logger

logger = get_logger(__name__)

# 1-df chi2 screen (p~0.1): exact tests run only above it, lenient so no p<0.05 is missed.
DEFAULT_SCREEN_CHI2 = 2.706
# same one-sided p (0.10) margin as 2.706 two-sided
SCREEN_CHI2_GREATER = 1.642

# Allele floor for the case/control scan, applied inclusively: the default of 5
# keeps a gene with 5 case and 5 control alleles.
#
# Shared because two filters enforce it at different moments and must not drift.
# The gene-level filter chooses which genes to scan at all; the per-protein guard
# re-checks what is LEFT after --remove-nbhd conditioning has deleted variants,
# which is the only reason that second check exists. They previously disagreed --
# the filter kept `> 5` while the guard skipped on `< 5` -- so a conditioned gene
# was held to a looser floor than an unconditioned one.
DEFAULT_MIN_ALLELES = 5

# Fallback neighborhood radius when conditioning cannot recover the radius a hit was
# actually called at. Only reached under --neighborhood-radius multiple-* with no
# results file to read; it is the tool's default radius, not a meaningful choice for
# a hit called at 30 or 40 A, so the caller warns when it is used.
DEFAULT_CONDITIONING_RADIUS = 15.0

def get_pairwise_distances(pdb_file, *args):
    # optional arguments i and j:
    # i: start from aminoacid i (inclusive)
    # j: end with aminoacid j (inclusive)
    # if only one argument i is provided, it computes starting from i till the end of the chain
    parser = PDBParser(QUIET=True)
    if pdb_file.endswith('.gz'):
        with gzip.open(pdb_file, 'rt') as handle:
            structure = parser.get_structure("protein", handle)
    else:
        with open(pdb_file, 'r') as handle:
            structure = parser.get_structure("protein", handle)

    ca_atoms = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if 'CA' in residue:
                    ca_atoms.append(residue['CA'].get_coord())
   
    if len(args) > 1:
        i = args[0]
        j = args[1]
        ca_atoms = np.array(ca_atoms[i-1:j])
    elif len(args) > 0:
        i = args[0]
        ca_atoms = np.array(ca_atoms[i-1:])
    else:
        ca_atoms = np.array(ca_atoms)
    pairwise_distances = sklearn.metrics.pairwise_distances(ca_atoms)
    return pairwise_distances


def get_distance_matrix_structure(pdb_file_pos_guide, pdb_dir, uniprot_id):
    logger.debug(f"Computing distance matrix for {uniprot_id}")
    info = pd.read_csv(pdb_file_pos_guide, sep="\t")
    pdb_files = info.loc[info.pdb_filename.str.contains(uniprot_id),'pdb_filename']
    ## Version 2: central on top of all
    if len(pdb_files)==0:
        logger.warning(f"Protein {uniprot_id} not found.")
        return None
    elif len(pdb_files)==1:
        # One pdb file in structure
        pathfile = os.path.join(pdb_dir, pdb_files.iloc[0])
        distance_matrix = get_pairwise_distances(pathfile)
    else:
        # Multiple pdb files in structure
        info = info.iloc[pdb_files.index].copy().reset_index()
        info['startAA'] = info.apply(lambda x: int(re.findall(r"\d+", x.pos_covered)[0]), axis=1)
        info['endAA'] = info.apply(lambda x: int(re.findall(r"\d+", x.pos_covered)[1]), axis=1)
        nAA = info.endAA.max()
        info['startAA_next'] = info.startAA.shift(periods=-1, fill_value=nAA)
        info['j'] = np.floor((info.endAA+info.startAA_next)/2).astype(int)
        info['i'] = info.j.shift(periods=1, fill_value=0)+1
    
        distance_matrix = np.full(shape=(nAA,nAA), fill_value=np.inf)
        cum_nAA=0
        # Calculate distance matrix for the entire pdb range
        for pdb in range(0,info.shape[0]):
            pathfile = os.path.join(pdb_dir, info.pdb_filename.values[pdb])
            i = info.startAA[pdb]
            j = info.endAA[pdb]
            distance_matrix[i-1:j,i-1:j] = get_pairwise_distances(pathfile)
        # Substitute overlapping part using "most central" rule
        for pdb in range(0,info.shape[0]):
            pathfile = os.path.join(pdb_dir, info.pdb_filename.values[pdb])
            i = info.i[pdb]
            j = info.j[pdb]
            i_in_pdb = i-(info.startAA[pdb]-1)
            j_in_pdb = j-(info.startAA[pdb]-1)
            nAA_in_pdb = j_in_pdb - i_in_pdb + 1
            distance_matrix[cum_nAA:cum_nAA+nAA_in_pdb, cum_nAA:cum_nAA+nAA_in_pdb] = get_pairwise_distances(pathfile, i_in_pdb, j_in_pdb)
            cum_nAA = cum_nAA + nAA_in_pdb 

    return distance_matrix

def get_paes(pae_file, *args):
    # optional arguments i and j:
    # i: start from aminoacid i (inclusive)
    # j: end with aminoacid j (inclusive)
    # if only one argument i is provided, it computes starting from i till the end of the chain
    if pae_file.endswith('.gz'):
        with gzip.open(pae_file, 'rt') as f: 
            data = json.load(f)
    else:
        with open(pae_file, 'r') as f:
            data = json.load(f)
    pae_matrix = np.array(data[0]['predicted_aligned_error'])
    #(pae_matrix < 15) * 1
   
    if len(args) > 1:
        i = args[0]
        j = args[1]
        pae_matrix = pae_matrix[i-1:j, i-1:j]
    elif len(args) > 0:
        i = args[0]
        pae_matrix = pae_matrix[i-1:, i-1:]

    return pae_matrix
    
def get_pae_matrix_structure(pae_file_pos_guide, pae_dir, uniprot_id):
    logger.debug(f"Computing pae matrix for {uniprot_id}")
    info = pd.read_csv(pae_file_pos_guide, sep="\t")
    #pae_files = info.loc[info.pae_filename.str.contains(uniprot_id),'pae_filename']
    # need to deal with null entries 
    pae_files = info.loc[info.pae_filename.notnull() & info.pae_filename.str.contains(uniprot_id), 'pae_filename']
    ## Version 2: central on top of all
    if len(pae_files)==0:
        pdb_files = info.loc[info.pdb_filename.str.contains(uniprot_id), 'pdb_filename']
        if len(pdb_files)==0:
            logger.warning(f"Protein {uniprot_id} not found.")
            return None
        else:
            known_no_pae = info.loc[info.uniprot_id == uniprot_id, 'pae_filename'].isna().any()
            if known_no_pae:
                logger.debug(f"PAE file not available for {uniprot_id} (known). Using distance-only adjacency.")
            else:
                logger.warning(f"PAE file not found for Protein {uniprot_id}. No PAE filtering will be used.")
            return None
    elif len(pae_files)==1:
        # One pae file for structure
        pathfile = os.path.join(pae_dir, pae_files.iloc[0])
        if not os.path.exists(pathfile):
            logger.warning(f"File {pathfile} does not exist. No PAE filtering will be used.")
            return None
        pae_matrix = get_paes(pathfile)
    else:
        # Multiple pae files for structure
        info = info.iloc[pae_files.index].copy().reset_index()
        info['startAA'] = info.apply(lambda x: int(re.findall(r"\d+", x.pos_covered)[0]), axis=1)
        info['endAA'] = info.apply(lambda x: int(re.findall(r"\d+", x.pos_covered)[1]), axis=1)
        nAA = info.endAA.max()
        info['startAA_next'] = info.startAA.shift(periods=-1, fill_value=nAA)
        info['j'] = np.floor((info.endAA+info.startAA_next)/2).astype(int)
        info['i'] = info.j.shift(periods=1, fill_value=0)+1
    
        pae_matrix = np.full(shape=(nAA,nAA), fill_value=np.inf)
        cum_nAA=0
        # Calculate pae matrix for the entire pae range
        for pae in range(0,info.shape[0]):
            pathfile = os.path.join(pae_dir, info.pae_filename.values[pae])
            i = info.startAA[pae]
            j = info.endAA[pae]
            pae_matrix[i-1:j,i-1:j] = get_paes(pathfile)
        # Substitute overlapping part using "most central" rule
        for pae in range(0,info.shape[0]):
            pathfile = os.path.join(pae_dir, info.pae_filename.values[pae])
            i = info.i[pae]
            j = info.j[pae]
            i_in_pae = i-(info.startAA[pae]-1)
            j_in_pae = j-(info.startAA[pae]-1)
            nAA_in_pae = j_in_pae - i_in_pae + 1
            pae_matrix[cum_nAA:cum_nAA+nAA_in_pae, cum_nAA:cum_nAA+nAA_in_pae] = get_paes(pathfile, i_in_pae, j_in_pae)
            cum_nAA = cum_nAA + nAA_in_pae

    # force PAE matrix to be symmetrical
    ## take the minimum where it is not symmetrical
    if pae_matrix is not None:
        pae_matrix = np.minimum(pae_matrix, pae_matrix.T)
    return pae_matrix

def get_distance_and_pae_matrices(
    pdb_pae_file_pos_guide, pdb_dir, pae_dir, uniprot_id, pae_cutoff
):
    """Raw (n_residues, n_residues) distance matrix and, if pae_cutoff != 0, PAE matrix.

    Split out from get_adjacency_matrix so callers that need adjacency matrices at several
    radii for the same protein (e.g. per-annotation expansion radii) can parse the pdb/pae
    files once and reuse these via threshold_adjacency_matrix, instead of rebuilding these
    two O(n_residues^2) matrices from scratch for every radius - the dominant cost for very
    large proteins (e.g. titin).

    Returns (None, None) if no structure is found for uniprot_id.
    """
    distance_matrix = get_distance_matrix_structure(
        pdb_pae_file_pos_guide, pdb_dir, uniprot_id
    )
    if distance_matrix is None:
        logger.warning(f"No distance matrix found for {uniprot_id}, returning None")
        return None, None

    pae_matrix = None
    if pae_cutoff != 0:
        pae_matrix = get_pae_matrix_structure(
            pdb_pae_file_pos_guide, pae_dir, uniprot_id
        )
    return distance_matrix, pae_matrix

def threshold_adjacency_matrix(distance_matrix, pae_matrix, radius, pae_cutoff):
    """Adjacency matrix at one radius/pae_cutoff, from matrices built by get_distance_and_pae_matrices.

    bool (not the previous int64-via-`* 1`) - an 8x memory cut on these (n_residues,
    n_residues) arrays, material for very large proteins. Callers that need 0/1 ints (e.g.
    matrix-multiplying against allele counts) get the same values: numpy treats True/False
    as 1/0 in arithmetic.
    """
    dist_thresh = distance_matrix < radius
    if pae_cutoff == 0 or pae_matrix is None:
        pae_thresh = np.ones_like(dist_thresh)
    else:
        pae_thresh = pae_matrix < pae_cutoff
    adj_mat = dist_thresh & pae_thresh
    logger.debug(
        f"Adjacency matrix computed: {np.sum(adj_mat)} edges from {adj_mat.shape[0]} positions"
    )
    return adj_mat

def get_adjacency_matrix(
    pdb_pae_file_pos_guide, pdb_dir, pae_dir, uniprot_id, radius, pae_cutoff
):
    logger.debug(
        f"Computing adjacency matrix for {uniprot_id} with radius={radius}, pae_cutoff={pae_cutoff}"
    )
    distance_matrix, pae_matrix = get_distance_and_pae_matrices(
        pdb_pae_file_pos_guide, pdb_dir, pae_dir, uniprot_id, pae_cutoff
    )
    if distance_matrix is None:
        return None
    return threshold_adjacency_matrix(distance_matrix, pae_matrix, radius, pae_cutoff)

def get_chi2_pvals_case_control(n_case_nbhd_mat, n_control_nbhd_mat, n_case, n_ctrl, alternative="greater"):
    """Chi-square p-value lookup table over every (case_ac, ctrl_ac) pair in a neighborhood.

    Vectorized 1-df chi-square approximation to the Fisher's exact p-value for every
    possible 2x2 table with margins (n_case, n_ctrl); callers should only run the exact
    Fisher test afterwards for the (a, b) pairs this flags as borderline - avoids calling
    scipy.stats.fisher_exact per cell/permutation, which dominates runtime at scale.
    Used by annotation_test_permutation.
    alternative="greater" gives the one-sided (case enrichment, a > expected) p-value and
    only flags cells with a > expected for the exact test.

    Returns:
        pvals: (max_a+1, max_b+1) chi-square p-values.
        potential_significant: same-shape mask, True where the exact test should be used.
    """
    max_n_case_nbhd = int(np.max(n_case_nbhd_mat))
    max_n_control_nbhd = int(np.max(n_control_nbhd_mat))

    case_nbhd_range = np.arange(max_n_case_nbhd + 1)
    ctrl_nbhd_range = np.arange(max_n_control_nbhd + 1)
    n_case_grid, n_ctrl_grid = np.meshgrid(
        case_nbhd_range, ctrl_nbhd_range, indexing="ij"
    )

    a, b = n_case_grid, n_ctrl_grid
    c, d = n_case - a, n_ctrl - b

    col1_sum, col2_sum = a + c, b + d
    row1_sum, row2_sum = a + b, c + d
    valid_mask = (
        (col1_sum > 0)
        & (col2_sum > 0)
        & (row1_sum > 0)
        & (row2_sum > 0)
        & (a >= 0)
        & (b >= 0)
        & (c >= 0)
        & (d >= 0)
    )

    n_total = n_case + n_ctrl
    expected_a = row1_sum * col1_sum / n_total
    expected_b = row1_sum * col2_sum / n_total
    expected_c = row2_sum * col1_sum / n_total
    expected_d = row2_sum * col2_sum / n_total

    valid_array = valid_mask.astype(float)
    chi2_stat = valid_array * (
        ((a - expected_a) ** 2 / np.maximum(1e-10, expected_a))
        + ((b - expected_b) ** 2 / np.maximum(1e-10, expected_b))
        + ((c - expected_c) ** 2 / np.maximum(1e-10, expected_c))
        + ((d - expected_d) ** 2 / np.maximum(1e-10, expected_d))
    )

    pvals = chi2_dist.sf(chi2_stat, df=1)
    if alternative == "greater":
        enriched = a * n_ctrl > b * n_case
        pvals = np.where(enriched, pvals / 2, 1 - pvals / 2)
        potential_significant = (chi2_stat > SCREEN_CHI2_GREATER) & enriched & valid_mask
    else:
        potential_significant = (chi2_stat > DEFAULT_SCREEN_CHI2) & valid_mask
    pvals = np.where(valid_mask, pvals, 1.0)
    return pvals, potential_significant


def fisher_greater_pvals(a, b, n_case, n_ctrl):
    """One-sided Fisher p (case enrichment inside) for tables [[a, n_case-a], [b, n_ctrl-b]]; vectorised."""
    return hypergeom.sf(a - 1, n_case + n_ctrl, n_case, a + b)


def valid_for_fisher(contingency_table):
    valid_columns = np.all(np.sum(contingency_table, axis=0) > 0)
    valid_rows = np.all(np.sum(contingency_table, axis=1) > 0)
    all_non_neg = np.all(contingency_table >= 0)
    return bool(valid_columns and valid_rows and all_non_neg)


def write_dataset(fid, name, data, clevel=5):
    if name in fid:
        del fid[name]
    fid.create_dataset(
        name,
        data = data,
        compression = hdf5plugin.Zstd(clevel=clevel)
    )


def read_p_values(fid, uniprot_id, mu_mode=False, with_totals=False):
    """
    Reads the p values for one uniprot_id from an HDF5 results file,
    with the exception of the null values.

    When mu_mode is True the second column of the _nbhd dataset holds the expected
    de novo count under that test's null rather than a control allele count, and the
    reported effect size is a regularized observed/expected ratio.

    with_totals adds the gene's allele totals n_case_total (and n_control_total, case/control
    only), summed from `_original`: the margins the p-value used, unlike the sums of `_nbhd`,
    which count an allele once per neighborhood containing it. NaN if `_original` is absent.
    """
    pvalue_data = fid[uniprot_id][:]
    case_control = fid[f'{uniprot_id}_nbhd'][:]

    nbhd_case = case_control[:, 0]
    second = case_control[:, 1]

    radius_key = f'{uniprot_id}_radius'
    radius_vals = fid[radius_key][:, 0].astype(float) if radius_key in fid else np.full(len(nbhd_case), np.nan)

    base = {'uniprot_id': uniprot_id,
            'aa_pos': np.arange(1, pvalue_data.shape[0]+1),
            'p_value': pvalue_data[:, 0]}

    if with_totals:
        original = fid[f'{uniprot_id}_original'][:] if f'{uniprot_id}_original' in fid else None
        base['n_case_total'] = np.nan if original is None else float(original[:, 0].sum())
        if not mu_mode:
            base['n_control_total'] = np.nan if original is None else float(original[:, 1].sum())

    if mu_mode:
        base.update({'obs_exp': (nbhd_case + 1) / (second + 1),
                     'nbhd_case': nbhd_case,
                     'nbhd_expected': second,
                     'radius': radius_vals})
        return pd.DataFrame(base)

    # Calculate ratio on-the-fly
    nbhd_control = second
    n_case_total = nbhd_case.sum()
    n_control_total = nbhd_control.sum()
    ratio = (nbhd_case + 2) / (nbhd_control + 2 * n_control_total / n_case_total)

    base.update({'ratio': ratio,
                 'nbhd_case': nbhd_case,
                 'nbhd_control': nbhd_control,
                 'radius': radius_vals})
    return pd.DataFrame(base)



# ---------------------------------------------------------------------------
# Conditioning: masking called regions out of a gene before it is re-scanned.
#
# Every per-residue array in the scan is POSITIONAL -- entry i is residue i + 1 --
# so conditioning masks in place and never drops rows. Dropping would shift every
# downstream index silently; a length mismatch instead surfaces as a
# check_keep_mask ValueError that costs one gene rather than misaligning it.
# ---------------------------------------------------------------------------

_STRUCT_LEN_CACHE = {}


def residues_in_nbhd_idx(adjacency_matrix, center_aa_pos):
    """
    Zero-based row indices of the residues in the neighborhood centered on the
    one-based residue `center_aa_pos`. Add 1 to get aa_pos values back.
    """
    n_res = adjacency_matrix.shape[0]
    i = int(center_aa_pos) - 1
    if not 0 <= i < n_res:
        raise ValueError(
            f'neighborhood center aa_pos {center_aa_pos} is outside the structure '
            f'(1..{n_res})'
        )
    return np.flatnonzero(adjacency_matrix[i] == 1)


def check_keep_mask(keep, n_res, uniprot_id=''):
    """Validate a residue keep-mask against n_res. Returns a bool array, or None."""
    if keep is None:
        return None
    keep = np.asarray(keep).ravel().astype(bool)
    if keep.shape[0] != n_res:
        raise ValueError(
            f'{uniprot_id}: residue keep-mask has length {keep.shape[0]} but the '
            f'structure has {n_res} residues. The mask is positional -- entry i is '
            f'residue i+1 -- so a length mismatch would silently shift every residue.'
        )
    return keep


def structure_length(pdb_file_pos_guide, uniprot_id):
    """
    Number of residues in a protein's structure, read from the position guide.

    For a multi-fragment structure this is exactly the n_res the adjacency matrix has,
    since get_distance_matrix_structure sizes that branch by the maximum end of
    pos_covered. The single-file branch instead sizes by CA-atom count; the two agree
    for AlphaFold models, and a mismatch surfaces as a check_keep_mask ValueError that
    drops the gene from the round rather than misaligning it. Reading the guide is
    cached because conditioning calls this once per gene per round.
    """
    guide = _STRUCT_LEN_CACHE.get(pdb_file_pos_guide)
    if guide is None:
        df = pd.read_csv(pdb_file_pos_guide, sep='\t')
        ends = df.pos_covered.str.extract(r'(\d+)\s*\]')[0].astype(float)
        guide = df.assign(end=ends).groupby('uniprot_id')['end'].max().to_dict()
        _STRUCT_LEN_CACHE[pdb_file_pos_guide] = guide
    n_res = guide.get(uniprot_id)
    if n_res is None or not np.isfinite(n_res):
        raise ValueError(f'{uniprot_id}: no structure length in {pdb_file_pos_guide}')
    return int(n_res)


def conditioning_keep_mask(pdb_file_pos_guide, pdb_dir, pae_dir, uniprot_id,
                           centers, pae_cutoff, residues=None, n_res=None):
    """
    Build the keep-mask that conditions out one or more called regions.

    Two forms, because the two callers have different things in hand:

      `centers`  an iterable of (aa_pos, radius) pairs. Every residue within `radius` of
                 any center is dropped. This is what --remove-nbhd passes, and what the
                 old single-neighborhood conditioning used. Adjacency matrices are built
                 once per distinct radius.

      `residues` an explicit iterable of 1-based residue positions to drop. Conditional
                 analysis passes this: a component is the union of many overlapping
                 neighborhoods, so its residue set is already known and re-deriving it
                 from centers and radii would just rebuild the same union. Needs `n_res`
                 unless `centers` is also given.

    Both may be supplied, in which case the masks are unioned.

    Returns (keep, n_res, removed_by_center). removed_by_center maps each center's aa_pos
    to the number of residues it took out, with the key 'residues' used for the explicit
    set; counts are of residues not already masked by an earlier entry, so they sum to
    the total removed.
    """
    centers = list(centers or [])
    if not centers and residues is None:
        raise ValueError('conditioning_keep_mask needs centers or residues')
    if not centers and n_res is None:
        raise ValueError('conditioning_keep_mask needs n_res when only residues are given')

    adj_cache = {}
    keep = None
    removed_by_center = {}
    for aa_pos, radius in centers:
        if radius not in adj_cache:
            adj = get_adjacency_matrix(pdb_file_pos_guide, pdb_dir, pae_dir,
                                       uniprot_id, radius, pae_cutoff)
            if adj is None:
                raise FileNotFoundError(f'No structure available for {uniprot_id}')
            adj_cache[radius] = adj
        adj = adj_cache[radius]
        if keep is None:
            keep = np.ones(adj.shape[0], dtype=bool)
        elif adj.shape[0] != keep.shape[0]:
            raise ValueError(
                f'{uniprot_id}: adjacency matrices disagree on residue count '
                f'({adj.shape[0]} vs {keep.shape[0]})'
            )
        idx = residues_in_nbhd_idx(adj, aa_pos)
        # Accumulated, not assigned: a repeated position (--remove-nbhd 100,100) would
        # otherwise record k on the first pass and overwrite it with 0 on the second,
        # so the caller logs "removes 0 residues" while k were in fact masked.
        removed_by_center[int(aa_pos)] = (removed_by_center.get(int(aa_pos), 0)
                                          + int(keep[idx].sum()))
        keep[idx] = False

    if residues is not None:
        if keep is None:
            keep = np.ones(int(n_res), dtype=bool)
        idx = np.asarray(sorted(set(int(r) for r in residues)), dtype=int) - 1
        if len(idx) and (idx.min() < 0 or idx.max() >= keep.shape[0]):
            raise ValueError(
                f'{uniprot_id}: conditioning residues fall outside the structure '
                f'(1..{keep.shape[0]})'
            )
        removed_by_center['residues'] = int(keep[idx].sum())
        keep[idx] = False

    return keep, keep.shape[0], removed_by_center


def build_conditioning_mask(pdb_file_pos_guide, pdb_dir, pae_dir, uniprot_id, entry,
                            pae_cutoff):
    """
    Keep-mask for one gene's conditioning entry, whichever form it takes.

    `entry` is either a list of (aa_pos, radius) pairs -- what --remove-nbhd supplies --
    or an iterable of 1-based residue positions, which is what conditional analysis
    supplies now that it masks whole components. Dispatching here keeps the two scan
    backends from each having to know the difference.
    """
    entry = list(entry)
    if not entry:
        return None, None, {}
    is_centers = isinstance(entry[0], (tuple, list))
    if is_centers:
        return conditioning_keep_mask(pdb_file_pos_guide, pdb_dir, pae_dir, uniprot_id,
                                      entry, pae_cutoff)
    n_res = structure_length(pdb_file_pos_guide, uniprot_id)
    return conditioning_keep_mask(pdb_file_pos_guide, pdb_dir, pae_dir, uniprot_id,
                                  None, pae_cutoff, residues=entry, n_res=n_res)


def neighborhood_retention(adjacency_matrix, keep):
    """
    Fraction of each neighborhood's residues that survive `keep`, as an (n_res,) float
    array aligned to the same positional convention. Neighborhoods of size zero -- a
    residue with no adjacency at all, which the PAE filter can produce -- get 0.0.
    """
    sizes = adjacency_matrix.sum(axis=1).astype(float).ravel()
    retained = (adjacency_matrix @ keep.astype(float)).ravel()
    out = np.zeros_like(sizes)
    np.divide(retained, sizes, out=out, where=sizes > 0)
    return out


def best_radius_for_hit(df_fdr, uniprot_id, aa_pos, default=15.0,
                        radius_cols=('radius',)):
    """
    Look up the radius a scan actually chose for one (protein, position).

    Under --neighborhood-radius multiple-small/multiple-big each position picks its own
    best radius, which the results record; a single-radius run records that radius. The
    first column in `radius_cols` that is present and non-null wins, else `default`.
    """
    if df_fdr is None:
        return float(default)
    rows = df_fdr[(df_fdr['uniprot_id'] == uniprot_id) & (df_fdr['aa_pos'] == aa_pos)]
    if len(rows) == 0:
        # Silent here would be worse than useless for conditioning: a hit called at
        # 40 A masked with a 15 A ball leaves most of its neighborhood in place, and
        # the re-scan re-calls the region as a new independent signal.
        logger.warning(
            f'{uniprot_id} aa_pos {aa_pos} has no row in the results table; '
            f'falling back to radius {default}'
        )
        return float(default)
    row = rows.iloc[0]
    for col in radius_cols:
        if col in df_fdr.columns and not pd.isna(row[col]):
            return float(row[col])
    logger.warning(
        f'{uniprot_id} aa_pos {aa_pos} records no radius in {list(radius_cols)}; '
        f'falling back to radius {default}'
    )
    return float(default)

def read_original_mutation_data(fid, uniprot_id, mu_mode=False):
    """
    Reads the original per-residue mutation counts for one uniprot_id from an HDF5 results file.

    In mutation-rate mode the second column of `_original` is the residue's mutational
    opportunity, not a control allele count, and the second column of `_nbhd` is the
    expected de novo count under that test's null. The returned frame then carries `mu`
    and `obs_exp` instead of `ac_control` and `ratio`.

    The columns are deliberately NOT aliased onto the case/control names. Mutation rates
    are not allele counts and their scale depends on the rate model: per-residue gnomAD mu
    sits around 2e-08, while a Roulette-derived table has a median near 0.3. So a caller
    testing `ac_control == 0` silently finds no case-only residues under either model, and
    one testing `ac_control >= 1` silently finds no controls under gnomAD but a scattering
    of them under Roulette. Both produce a plausible-looking answer from a column that
    means something else entirely, and the answer changes with the rate file.
    """
    pvalue_data = fid[uniprot_id][:]
    original_data = fid[f'{uniprot_id}_original'][:]
    case_control = fid[f'{uniprot_id}_nbhd'][:]

    nbhd_case = case_control[:, 0]
    second = case_control[:, 1]

    base = {'uniprot_id': uniprot_id,
            'aa_pos': np.arange(1, pvalue_data.shape[0]+1),
            'p_value': pvalue_data[:, 0]}

    if mu_mode:
        # The same regularized effect size read_p_values reports, so a component table
        # and the results table agree about direction.
        base.update({'obs_exp': (nbhd_case + 1) / (second + 1),
                     'ac_case': original_data[:, 0],
                     'mu': original_data[:, 1]})
        return pd.DataFrame(base)

    # Calculate ratio on-the-fly using neighborhood data
    nbhd_control = second
    n_case_total = nbhd_case.sum()
    n_control_total = nbhd_control.sum()
    ratio = (nbhd_case + 2) / (nbhd_control + 2 * n_control_total / n_case_total)

    base.update({'ratio': ratio,
                 'ac_case': original_data[:, 0],
                 'ac_control': original_data[:, 1]})
    return pd.DataFrame(base)


MU_TEST_GROUPS = ('poisson', 'binomial')


def resolve_pval_node(fid, test='binomial'):
    """
    Resolve where one file keeps its per-protein datasets, and say which kind it is.

    The standard 3DNT writes `{uniprot_id}`, `_nbhd`, `_radius` and `_original` at the
    root. The mutation-rate 3DNT runs two tests against the same observed data and writes
    one such set per test, under the 'poisson' and 'binomial' groups. Readers that index
    the root therefore raise KeyError on a mutation-rate file, so every consumer should
    come through here rather than reaching into `fid` directly.

    Returns (node, mu_mode). `test` selects the group and is ignored for standard files.
    """
    # Standard files are either marked 'case_control' or, if written before that
    # attribute existed, marked with nothing at all. empirical_fdr makes the same test.
    if fid.attrs.get('test_type') != 'mutation_rate':
        return fid, False
    if test not in MU_TEST_GROUPS:
        raise ValueError(f"test must be one of {MU_TEST_GROUPS}, got {test!r}")
    if test not in fid:
        raise KeyError(
            f"'{test}' group missing from a mutation-rate p-value file "
            f"(groups present: {sorted(k for k in fid.keys())})"
        )
    return fid[test], True


def positions_to_pymol_notation(positions):
    """
    Encode a collection of 1-based integer positions as a compact PyMOL selection
    string using run-length range syntax, e.g. [1,2,3,5,6] -> "1-3+5-6".
    """
    if positions is None:
        return ""
    positions = sorted(set(int(p) for p in positions))
    if not positions:
        return ""
    ranges = []
    start = end = positions[0]
    for pos in positions[1:]:
        if pos == end + 1:
            end = pos
        else:
            ranges.append(str(start) if start == end else f"{start}-{end}")
            start = end = pos
    ranges.append(str(start) if start == end else f"{start}-{end}")
    return "+".join(ranges)


def parse_pymol_positions(pymol_str):
    """Parse PyMOL residue notation like '10+20-25+30' back to a set of integers."""
    if not pymol_str:
        return set()
    positions = set()
    for part in str(pymol_str).split('+'):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            start, end = part.split('-', 1)
            positions.update(range(int(start), int(end) + 1))
        else:
            positions.add(int(part))
    return positions


def get_nbhd_info(df_rvas, uniprot_id, aa_pos, reference_dir, radius, pae_cutoff):
    """
    For a given UniProt ID (str) and neighborhood center (int), returns the following: 
    1. a list of residue positions in the neighborhood (list of integers)
    2. a dataframe case variant residue positions in the neighborhood
        - variant genetic coordinates; amino acid position, reference, and alternate; and allele count
    3. a dataframe control variant residue positions in the neighborhood
        - variant genetic coordinates; amino acid position, reference, and alternate; and allele count
    """
    pdb_pae_file_pos_guide = f'{reference_dir}/pdb_pae_file_pos_guide.tsv'
    pdb_dir = f'{reference_dir}/pdb_files/'
    pae_dir = f'{reference_dir}/pae_files/'

    # get all neighborhood residues
    adj_mat = get_adjacency_matrix(pdb_pae_file_pos_guide, pdb_dir, pae_dir, uniprot_id, radius, pae_cutoff)
    nbhd = np.where(adj_mat[int(aa_pos)-1,:]==1)[0]+1

    # restrict to our uniprot id
    df_rvas_u = df_rvas[df_rvas.uniprot_id==uniprot_id]
    # get all variants on neighborhood residues
    df_rvas_nbhd = df_rvas_u[df_rvas_u.aa_pos.isin(nbhd)]
    # all case variants on neighborhood residues
    df_rvas_case = df_rvas_nbhd[df_rvas_nbhd.ac_case>0]
    # all control variants on neighborhood residues
    df_rvas_cntrl = df_rvas_nbhd[df_rvas_nbhd.ac_control>0]

    cases = df_rvas_case[['Variant ID', 'aa_pos','ac_case', 'aa_ref', 'aa_alt']].reset_index(drop=True)
    cntrls = df_rvas_cntrl[['Variant ID', 'aa_pos', 'ac_control', 'aa_ref', 'aa_alt']].reset_index(drop=True)

    # alternative option - function takes in list of aa_pos (aa_list) and calcs nbhd for each of them
    # could also take in no list of pos and just return neighborhoods of whole protein
    # aa_array = np.array(aa_list) - 1  # convert to 0-based indices
    # # Get a boolean mask for rows in adjacency_matrix
    # submatrix = adjacency_matrix[aa_array, :]  # shape: (len(aa_list), n_res)
    # # Convert each row's "1"s to residue numbers
    # residues = [list(np.where(row == 1)[0] + 1) for row in submatrix]
    # return pd.DataFrame({
    #     'uniprot_id': uniprot_id,
    #     'aa_pos': aa_list,
    #     'residues': residues
    
    return nbhd, cases, cntrls


def get_ac_per_residue(df, colname, n_res):
    case_ac_per_residue = np.zeros((n_res, 1))
    ac_by_pos = df.groupby('aa_pos')[colname].sum().reset_index()
    case_ac_per_residue[ac_by_pos.aa_pos - 1, 0] = ac_by_pos[colname]
    return case_ac_per_residue


def restrict_to_structure(df, n_res, uniprot_id=''):
    """
    Drop variants whose aa_pos falls outside the structure's 1..n_res.

    Variants are mapped against a protein's UniProt isoform, which can be longer
    than the structure solved for it -- and the guide's structure can be a
    fragment. Out-of-range positions reach get_ac_per_residue, which indexes
    `[aa_pos - 1]` with no check: aa_pos > n_res raises IndexError and costs the
    whole protein to the batch handler, while aa_pos < 1 indexes from the end and
    silently credits the wrong residue, which is the worse of the two.

    Returns (df_kept, dropped_positions). dropped_positions is sorted and unique,
    so the caller can name them; it is empty when nothing was out of range.
    """
    in_range = df['aa_pos'].between(1, n_res)
    if bool(in_range.all()):
        return df, []
    out = df.loc[~in_range, 'aa_pos']
    # A missing aa_pos is not in range and is not an integer either. Counted and
    # dropped, but kept out of the position list, which int() cannot represent --
    # and which would otherwise raise ValueError, caught by the batch handler and
    # costing the whole protein over one blank cell.
    n_missing = int(out.isna().sum())
    dropped = sorted(int(p) for p in out.dropna().unique())
    shown = ', '.join(str(d) for d in dropped[:10]) or 'none'
    logger.warning(
        f'{uniprot_id}: dropping {int((~in_range).sum())} variant(s) outside the '
        f'structure (1..{n_res}); positions {shown}'
        + (' ...' if len(dropped) > 10 else '')
        + (f'; {n_missing} with no aa_pos' if n_missing else '')
    )
    return df.loc[in_range], dropped


def get_random_ac_per_residue(case_ac_per_residue, total_ac_per_residue, n_sim, seed=None):
    # seed is passed straight to default_rng: a previous version called np.random.seed(),
    # which seeds the legacy global RNG and has no effect on default_rng(), so the seed
    # was silently ignored and runs were not reproducible.
    n_alleles = int(  case_ac_per_residue.sum()  )
    gen = np.random.default_rng(seed)
    null_ac_per_residue = gen.multivariate_hypergeometric(total_ac_per_residue.astype(int), n_alleles, n_sim).T
    return null_ac_per_residue


def get_case_control_ac_matrix(df, n_res, n_sim, seed=None, keep=None):
    case_ac_per_residue = get_ac_per_residue(df, 'ac_case', n_res)
    control_ac_per_residue = get_ac_per_residue(df, 'ac_control', n_res)
    if keep is not None:
        # Zero before the totals and before the null draw, so n_case / n_control and
        # the multivariate hypergeometric both see only the residues still in play.
        # Zeroing afterwards would leave the null redistributing alleles into masked
        # residues -- the case/control analogue of masking counts but not opportunity.
        case_ac_per_residue = case_ac_per_residue * keep[:, np.newaxis]
        control_ac_per_residue = control_ac_per_residue * keep[:, np.newaxis]
    total_ac_per_residue = (case_ac_per_residue + control_ac_per_residue).flatten()
    null_case_ac_per_residue = get_random_ac_per_residue(case_ac_per_residue, total_ac_per_residue, n_sim, seed)
    null_control_ac_per_residue = total_ac_per_residue[:, np.newaxis] - null_case_ac_per_residue
    case_ac_matrix = np.hstack([case_ac_per_residue, null_case_ac_per_residue])
    control_ac_matrix = np.hstack([control_ac_per_residue, null_control_ac_per_residue])
    return case_ac_matrix, control_ac_matrix


def exclusive_case_control(df, n_res, n_sim, seed=None, keep=None, stratum_col=None):
    """
    Variant-level label redraw with the exclusive-variants filter applied inside every column.

    Labels are redrawn per (aa_pos, aa_alt[, stratum]) unit, then in each column
    (observed = column 0, then n_sim nulls) every variant with >=1 case and >=1
    control allele (pooled over strata) is zeroed, then units are summed to residues.
    The filter is part of the statistic, so permutation p-values stay valid;
    pre-filtering the observed data would not.

    Returns case, ctrl of shape (k, n_res, 1 + n_sim), int32; k = number of strata
    (1 without stratum_col), sorted as in get_stratified_case_ac_matrix.
    """
    if stratum_col is not None:
        if stratum_col not in df.columns:
            raise KeyError(f"Missing stratum column '{stratum_col}'")
        if df[stratum_col].isna().any():
            raise ValueError(f"Missing values found in stratum column '{stratum_col}'")
    pos = df["aa_pos"].to_numpy(dtype=np.int64) - 1
    bad = (pos < 0) | (pos >= n_res)
    if bad.any():
        raise ValueError(f"Amino-acid positions outside structure bounds: {(pos[bad] + 1)[:10].tolist()}")

    work = pd.DataFrame({
        "pos": pos,
        "alt": df["aa_alt"].astype(str).to_numpy(),
        "stratum": df[stratum_col].astype(str).to_numpy() if stratum_col else "",
        "case": df["ac_case"].to_numpy(dtype=np.int64),
        "total": (df["ac_case"] + df["ac_control"]).to_numpy(dtype=np.int64),
    })
    if keep is not None:
        # Before the draw, as in get_case_control_ac_matrix: masked residues take no alleles.
        work = work[np.asarray(keep).ravel()[work["pos"].to_numpy()].astype(bool)]
    units = work.groupby(["pos", "alt", "stratum"], as_index=False)[["case", "total"]].sum()
    units = units[units["total"] > 0].reset_index(drop=True)
    strata = np.sort(units["stratum"].unique()) if len(units) else np.array([""])
    k, n_units, n_cols = len(strata), len(units), 1 + n_sim

    scode = np.searchsorted(strata, units["stratum"].to_numpy())
    total = units["total"].to_numpy()
    case_u = np.zeros((n_units, n_cols), dtype=np.int32)
    case_u[:, 0] = units["case"]
    rng = np.random.default_rng(seed)
    for s in range(k):
        idx = np.flatnonzero(scode == s)
        if len(idx):
            case_u[idx, 1:] = draw_stratified_null_cases(total[idx], units["case"].to_numpy()[idx].sum(), n_sim, rng)
    ctrl_u = total[:, None].astype(np.int32) - case_u

    # Shared = case and control alleles both present, summed over strata.
    vcode = units.groupby(["pos", "alt"], sort=False).ngroup().to_numpy()
    variant_sum = csr_matrix((np.ones(n_units, dtype=np.int32), (vcode, np.arange(n_units))),
                             shape=(vcode.max() + 1 if n_units else 0, n_units))
    shared = ((variant_sum @ case_u) > 0) & ((variant_sum @ ctrl_u) > 0)
    drop = shared[vcode] if n_units else np.zeros((0, n_cols), dtype=bool)
    case_u[drop] = 0
    ctrl_u[drop] = 0

    to_residue = csr_matrix((np.ones(n_units, dtype=np.int32), (scode * n_res + units["pos"].to_numpy(), np.arange(n_units))),
                            shape=(k * n_res, n_units))
    case = np.asarray((to_residue @ case_u).reshape(k, n_res, n_cols), dtype=np.int32)
    ctrl = np.asarray((to_residue @ ctrl_u).reshape(k, n_res, n_cols), dtype=np.int32)
    return case, ctrl


def fisher_greater_pvals_by_column(a, b, n_case, n_ctrl):
    """
    fisher_greater_pvals with per-column margins: a, b are (rows, cols) inside counts,
    n_case, n_ctrl are (cols,) totals. 1.0 unless a > 0 and case-enriched.
    """
    a, b = np.asarray(a), np.asarray(b)
    n_case, n_ctrl = np.asarray(n_case)[None, :], np.asarray(n_ctrl)[None, :]
    pvals = np.ones(a.shape)
    sel = (a > 0) & (a * n_ctrl > b * n_case)
    if not sel.any():
        return pvals
    # Dedupe on one int64 code (margin id, a, b): np.unique(axis=0) sorts void rows, ~10x slower.
    margins, margin_id = np.unique(np.stack([n_case[0], n_ctrl[0]], axis=1), axis=0, return_inverse=True)
    a_sel, b_sel = a[sel].astype(np.int64), b[sel].astype(np.int64)
    na, nb = int(a_sel.max()) + 1, int(b_sel.max()) + 1
    assert len(margins) * na * nb < 2**62, "key overflow"
    m_sel = np.broadcast_to(margin_id.ravel(), a.shape)[sel]
    uniq, inverse = np.unique((m_sel * na + a_sel) * nb + b_sel, return_inverse=True)
    ua, ub, um = uniq // nb % na, uniq % nb, margins[uniq // (na * nb)]
    pvals[sel] = fisher_greater_pvals(ua, ub, um[:, 0], um[:, 1])[inverse]
    return pvals


def get_stratified_case_ac_matrix(
    df: pd.DataFrame,
    stratum_col: str,
    n_res: int,
    n_sim: int,
    seed: int | list[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified permutation null (case labels redrawn within stratum), drawn only on residues with alleles."""
    if stratum_col not in df.columns:
        raise KeyError(f"Missing stratum column '{stratum_col}'")
    if df[stratum_col].isna().any():
        raise ValueError(f"Missing values found in stratum column '{stratum_col}'")
    pos = df["aa_pos"].to_numpy(dtype=np.int64) - 1
    bad = (pos < 0) | (pos >= n_res)
    if bad.any():
        raise ValueError(f"Amino-acid positions outside structure bounds: {(pos[bad] + 1)[:10].tolist()}")

    labels = df[stratum_col].astype(str).to_numpy()
    strata = np.sort(np.unique(labels))
    if len(strata) == 0:
        raise ValueError("No strata found")
    codes = np.searchsorted(strata, labels)
    case_by_stratum = np.zeros((n_res, len(strata)), dtype=np.int64)
    total_by_stratum = np.zeros((n_res, len(strata)), dtype=np.int64)
    ac_case = df["ac_case"].to_numpy(dtype=np.int64)
    np.add.at(case_by_stratum, (pos, codes), ac_case)
    np.add.at(total_by_stratum, (pos, codes), ac_case + df["ac_control"].to_numpy(dtype=np.int64))

    rng = np.random.default_rng(seed)
    null_case = np.zeros((n_res, n_sim), dtype=np.int64)
    for j in range(len(strata)):
        idx = np.flatnonzero(total_by_stratum[:, j])
        if len(idx):
            null_case[idx] += draw_stratified_null_cases(
                total_by_stratum[idx, j], case_by_stratum[:, j].sum(), n_sim, rng
            )
    case_ac_matrix = np.hstack([case_by_stratum.sum(1)[:, None], null_case])
    return case_ac_matrix, case_by_stratum, total_by_stratum


def draw_stratified_null_cases(total_per_residue, n_case, n_sims, rng):
    total_per_residue = np.asarray(total_per_residue, dtype=np.int64)
    n_total = int(total_per_residue.sum())
    n_case = int(n_case)

    if n_case < 0 or n_case > n_total:
        raise ValueError("Invalid case total for multivariate hypergeometric draw")
    if n_sims <= 0:
        return np.empty((len(total_per_residue), 0), dtype=np.int32)
    if n_case == 0:
        return np.zeros((len(total_per_residue), n_sims), dtype=np.int32)
    if n_case == n_total:
        return np.repeat(
            total_per_residue[:, None].astype(np.int32),
            n_sims,
            axis=1,
        )

    draws = rng.multivariate_hypergeometric(
        total_per_residue,
        n_case,
        size=n_sims,
    )
    return draws.T.astype(np.int32, copy=False)
