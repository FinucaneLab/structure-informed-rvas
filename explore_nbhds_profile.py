"""
Per-residue betahat/case-control profile across an entire protein, for the
single best (lowest-FDR) trait per protein, compared against a ClinVar +
common-variants case-control profile.

Workflow:
1. Read an FDR results file (e.g. produced by --run-hmp), with columns
   uniprot_id, cluster, aa_pos, fdr, ... Pick, per protein, the row with the
   lowest fdr; map its cluster back to a trait id via --trait-cluster-file.
2. For that trait, map its raw variant data (--rvas-data-to-map, as a
   template with a {trait} placeholder) to the protein, and compute
   mean_betahat / se_betahat / n_betahat for every residue's neighborhood, at
   every radius in --radii.
3. Do the analogous computation for a ClinVar + common-variants file (chr,
   pos, ref, alt, ac_case, ac_control), using a case/control ratio in place
   of mean_betahat (no standard error equivalent; an approximate delta-method
   SE of the ratio is included as an extra column, but the primary
   se_betahat column is NA for this file, as requested). The trait profile
   also includes mean_betahat_shrunk, a shrinkage-toward-0 estimate
   analogous to the ClinVar ratio's pseudocount regularization. The ClinVar
   profile also includes odds_ratio/or_ci_low/or_ci_high: a Haldane-Anscombe
   corrected odds ratio (and 95% CI) for enrichment of case variants in each
   neighborhood vs. the rest of the protein, from the 2x2 table
   [[nbhd_case, total_case - nbhd_case], [nbhd_control, total_control -
   nbhd_control]] -- a proper CI-bearing statistic, unlike the ratio column.
4. Both tsvs also carry significance marker columns (is_significant_discovery,
   is_significant_other_trait on the trait tsv; is_significant_clinvar on the
   ClinVar tsv), computed from --fdr-results-file (all traits, not just the
   discovery one) and --clinvar-fdr-file at --fdr-cutoff, so the plotting
   step can mark significant neighborhoods without needing the fdr files
   again.
5. Write two tsvs (trait profile and ClinVar profile). Plotting is a
   separate, manual step: run this file directly (see _main / plot_profiles_from_files)
   to generate the comparison PDF from the two tsvs, optionally restricting
   to a subset of neighborhoods and choosing which column to plot. Each plot
   marks significant neighborhoods: a dot on the blue (trait) line for the
   discovery neighborhood or any neighborhood significant for the discovery
   trait; a diamond on the blue line for neighborhoods significant in some
   other trait; a dot on the red (ClinVar) line for ClinVar-significant
   neighborhoods.
"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import h5py

from utils import get_distance_matrix_structure, get_pae_matrix_structure
from q_scan_test import get_betahats_per_residue, get_nbhd_stats, MULTI_RADII_SMALL, MULTI_RADII_BIG
from read_data import map_to_protein_q, map_to_protein
from logger_config import get_logger

logger = get_logger(__name__)


def parse_radii(radii_arg):
    """Parse --radii: 'multiple-small', 'multiple-big', or a comma-separated list of numbers."""
    if radii_arg == 'multiple-small':
        return list(MULTI_RADII_SMALL)
    if radii_arg == 'multiple-big':
        return list(MULTI_RADII_BIG)
    try:
        return [float(x) for x in radii_arg.split(',')]
    except ValueError:
        raise ValueError(
            f"--radii must be 'multiple-small', 'multiple-big', or a comma-separated "
            f"list of numbers; got '{radii_arg}'"
        )


def select_best_trait_per_protein(fdr_results_file, trait_cluster_file, fdr_cutoff=None):
    """
    Group the FDR results by uniprot_id, take the row with the lowest fdr per
    protein, and map its cluster to a trait id via trait_cluster_file.

    If fdr_cutoff is not None, proteins whose best fdr exceeds it are dropped.
    Default (None) is no cutoff: every protein's best row is kept regardless
    of significance.

    Returns a DataFrame with columns: uniprot_id, trait, cluster, fdr,
    aa_pos (the discovery position, kept for reference only), and gene_name
    if present in the input file.
    """
    df_fdr = pd.read_csv(fdr_results_file, sep='\t', dtype={'cluster': str})
    if 'cluster' not in df_fdr.columns:
        raise ValueError(
            f"{fdr_results_file} has no 'cluster' column; expected --run-hmp output "
            f"(uniprot_id, cluster, aa_pos, fdr, ...)."
        )

    # A protein can be attributed to multiple gene names, which duplicates
    # otherwise-identical (uniprot_id, cluster, aa_pos, fdr) rows; collapse
    # those before picking the best row per protein.
    n_raw = len(df_fdr)
    df_fdr = df_fdr.drop_duplicates(subset=['uniprot_id', 'cluster', 'aa_pos', 'fdr'])
    if len(df_fdr) < n_raw:
        logger.info(f"Dropped {n_raw - len(df_fdr)} duplicate row(s) "
                    f"(same uniprot_id/cluster/aa_pos/fdr, different gene_name)")

    best_idx = df_fdr.groupby('uniprot_id')['fdr'].idxmin()
    df_best = df_fdr.loc[best_idx].copy()

    if fdr_cutoff is not None:
        n_before = len(df_best)
        df_best = df_best[df_best['fdr'] <= fdr_cutoff]
        logger.info(
            f"Applied fdr_cutoff={fdr_cutoff}: kept {len(df_best)} of {n_before} proteins"
        )

    df_map = pd.read_csv(trait_cluster_file, sep='\t', dtype={'trait': str, 'cluster': str})
    dupes = df_map['cluster'].value_counts()
    dupes = dupes[dupes > 1]
    if len(dupes) > 0:
        logger.warning(
            f"{len(dupes)} clusters in {trait_cluster_file} map to multiple traits; "
            f"using the first trait listed for each."
        )
    df_map = df_map.drop_duplicates(subset='cluster', keep='first')

    df_best = df_best.merge(df_map, on='cluster', how='left')
    missing = df_best['trait'].isna()
    if missing.any():
        logger.warning(
            f"{missing.sum()} protein(s) have a best cluster not found in "
            f"{trait_cluster_file}; they will be skipped: "
            f"{df_best.loc[missing, 'uniprot_id'].tolist()}"
        )
        df_best = df_best[~missing]

    keep_cols = ['uniprot_id', 'trait', 'cluster', 'fdr', 'aa_pos']
    if 'gene_name' in df_best.columns:
        keep_cols.append('gene_name')
    return df_best[keep_cols].rename(columns={'aa_pos': 'discovery_aa_pos', 'fdr': 'discovery_fdr'})


def load_significant_neighborhoods(fdr_results_file, fdr_cutoff, df_best):
    """
    For plot-marker purposes: find every (protein, aa_pos) significant
    (fdr <= fdr_cutoff) in fdr_results_file, for ANY cluster/trait -- not
    just the single best trait per protein kept by
    select_best_trait_per_protein. Split into two sets per protein:
      - discovery-significant: cluster matches the protein's discovery
        cluster (df_best, from select_best_trait_per_protein)
      - other-significant: cluster differs from the discovery cluster
        (and not already counted as discovery-significant)

    Returns {uniprot_id: (set_of_discovery_sig_aa_pos, set_of_other_sig_aa_pos)}.
    """
    df_fdr = pd.read_csv(fdr_results_file, sep='\t', dtype={'cluster': str})
    df_fdr = df_fdr.drop_duplicates(subset=['uniprot_id', 'cluster', 'aa_pos', 'fdr'])
    df_sig = df_fdr[df_fdr['fdr'] <= fdr_cutoff]

    disc_cluster_map = df_best.set_index('uniprot_id')['cluster'].to_dict()

    out = {}
    for uid, grp in df_sig.groupby('uniprot_id'):
        disc_cluster = disc_cluster_map.get(uid)
        disc_aa = set(grp.loc[grp['cluster'] == disc_cluster, 'aa_pos'].astype(int)) if disc_cluster is not None else set()
        other_aa = set(grp.loc[grp['cluster'] != disc_cluster, 'aa_pos'].astype(int)) - disc_aa
        out[uid] = (disc_aa, other_aa)
    return out


def load_significant_clinvar_neighborhoods(clinvar_fdr_file, fdr_cutoff):
    """
    For plot-marker purposes: find every (protein, aa_pos) significant
    (fdr <= fdr_cutoff) in a ClinVar-significance fdr file (columns
    uniprot_id, aa_pos, fdr, ..., e.g. produced by a q3dnt/scan-test FDR run
    on the ClinVar + common-variants data). Returns {uniprot_id: set(aa_pos)}.
    """
    df = pd.read_csv(clinvar_fdr_file, sep='\t')
    df_sig = df[df['fdr'] <= fdr_cutoff]
    return {uid: set(grp['aa_pos'].astype(int)) for uid, grp in df_sig.groupby('uniprot_id')}


def write_required_phenocodes(fdr_results_file, trait_cluster_file, output_file, fdr_cutoff=None):
    """
    Dry-run helper for --explore-nhbds-traits-dry: resolve the best trait per
    protein (same selection logic as the real run) and write the distinct
    list of required trait/phenocode ids to output_file, one per line, so the
    corresponding --rvas-data-to-map files can be prepared on demand before
    running --explore-nhbds-traits for real.
    """
    df_best = select_best_trait_per_protein(fdr_results_file, trait_cluster_file, fdr_cutoff)
    traits = sorted(df_best['trait'].unique(), key=str)
    with open(output_file, 'w') as fh:
        fh.write('\n'.join(traits) + '\n')
    logger.info(f"Wrote {len(traits)} required phenocode(s) to {output_file}")
    return traits


def _compute_adjacency_by_radius(pdb_file_pos_guide, pdb_dir, pae_dir, protein, radii, pae_cutoff):
    """Compute distance/PAE matrices once per protein and threshold at each radius."""
    distance_matrix = get_distance_matrix_structure(pdb_file_pos_guide, pdb_dir, protein)
    if distance_matrix is None:
        return None

    pae_thresh = None
    if pae_cutoff != 0:
        pae_matrix = get_pae_matrix_structure(pdb_file_pos_guide, pae_dir, protein)
        if pae_matrix is not None:
            pae_thresh = (pae_matrix < pae_cutoff) * 1

    adj_by_radius = {}
    for radius in radii:
        dist_thresh = (distance_matrix < radius) * 1
        adj_by_radius[radius] = dist_thresh if pae_thresh is None else (dist_thresh & pae_thresh)
    return adj_by_radius


def compute_betahat_profile(df_mapped_trait, protein, adj_by_radius, shrink_k=5.0):
    """
    Per-residue n_betahat/mean_betahat/se_betahat for every radius, for one
    protein. Also includes mean_betahat_shrunk, a shrinkage estimate that
    pulls mean_betahat toward 0 in proportion to how few variants (n_betahat)
    support it: mean_betahat_shrunk = n_betahat * mean_betahat / (n_betahat + shrink_k).
    This is the betahat analogue of the pseudocount regularization already
    applied to the ClinVar case/control ratio (see compute_clinvar_profile):
    shrink_k plays the same role as that pseudocount, and its effect vanishes
    as n_betahat grows. Also includes mean_betahat_outside/mean_betahat_diff/
    se_betahat_diff: the mean betahat of variants OUTSIDE the neighborhood
    (rest of the protein), the difference mean_betahat - mean_betahat_outside
    (--q-diff-mean), and its SE from pooling the in- and outside-neighborhood
    variances as if independent (the two groups are a disjoint partition of
    the protein's variants, so this is the usual two-sample-difference SE,
    not an approximation across overlapping sets). Also includes
    mean_betahat_ratio (--q-ratio-mean): mean_betahat / mean_betahat_outside,
    unshrunk (regularization doesn't make sense for a ratio the way it does
    for a mean close to 0 -- it would just distort the ratio unpredictably
    depending on the denominator's sign/magnitude). This ratio is only
    meaningful when mean_betahat_outside is a nonzero, reasonably-estimated
    baseline; it is NaN when there are 0 or 1 variants outside the
    neighborhood, and can be arbitrarily large/unstable when the baseline is
    near 0 or the numerator/denominator have different signs.
    """
    df_p = df_mapped_trait[df_mapped_trait.uniprot_id == protein]
    if df_p.empty or len(df_p) == 0:
        return []

    n_res = next(iter(adj_by_radius.values())).shape[0]
    base, base_sq, nulls, nulls_sq, n_per_residue = get_betahats_per_residue(df_p, n_res, n_sims=0)
    sum_mat = np.column_stack([base, nulls])
    sumsq_mat = np.column_stack([base_sq, nulls_sq])
    total_n = float(len(df_p))
    total_sum = float(base.sum())
    total_sumsq = float(base_sq.sum())

    rows = []
    for radius, adj in adj_by_radius.items():
        n_nbhd, sum_nbhd, sumsq_nbhd = get_nbhd_stats(adj, n_per_residue, sum_mat, sumsq_mat)
        n_in = np.asarray(n_nbhd).flatten()
        s = sum_nbhd[:, 0]
        ssq = sumsq_nbhd[:, 0]
        n_out = total_n - n_in
        s_out = total_sum - s
        ssq_out = total_sumsq - ssq

        with np.errstate(divide='ignore', invalid='ignore'):
            mean = np.where(n_in > 0, s / np.maximum(n_in, 1), np.nan)
            var = np.where(n_in > 1, (ssq - n_in * mean ** 2) / np.maximum(n_in - 1, 1), np.nan)
            se = np.where(n_in > 1, np.sqrt(np.maximum(var, 0) / n_in), np.nan)
            mean_shrunk = n_in * np.nan_to_num(mean, nan=0.0) / (n_in + shrink_k)

            mean_out = np.where(n_out > 0, s_out / np.maximum(n_out, 1), np.nan)
            var_out = np.where(n_out > 1, (ssq_out - n_out * mean_out ** 2) / np.maximum(n_out - 1, 1), np.nan)
            se_out = np.where(n_out > 1, np.sqrt(np.maximum(var_out, 0) / n_out), np.nan)
            mean_diff = mean - mean_out
            se_diff = np.sqrt(se ** 2 + se_out ** 2)
            mean_ratio = np.where(n_out > 1, mean / mean_out, np.nan)

        for i in range(n_res):
            rows.append({
                'aa_pos': i + 1,
                'n_betahat': float(n_in[i]),
                'mean_betahat': float(mean[i]),
                'mean_betahat_shrunk': float(mean_shrunk[i]),
                'se_betahat': float(se[i]),
                'mean_betahat_outside': float(mean_out[i]),
                'mean_betahat_diff': float(mean_diff[i]),
                'se_betahat_diff': float(se_diff[i]),
                'mean_betahat_ratio': float(mean_ratio[i]),
                'radius': radius,
            })
    return rows


def compute_clinvar_profile(df_mapped_clinvar, protein, adj_by_radius):
    """Per-residue n_variants/case-control ratio for every radius, for one protein."""
    df_p = df_mapped_clinvar[df_mapped_clinvar.uniprot_id == protein]
    if df_p.empty:
        return []

    n_res = next(iter(adj_by_radius.values())).shape[0]
    _, _, _, _, n_per_residue = get_betahats_per_residue(df_p, n_res, n_sims=0, colname='ac_case')
    case_per_residue, _, _, _, _ = get_betahats_per_residue(df_p, n_res, n_sims=0, colname='ac_case')
    control_per_residue, _, _, _, _ = get_betahats_per_residue(df_p, n_res, n_sims=0, colname='ac_control')

    n_case_total = df_p['ac_case'].sum()
    n_control_total = df_p['ac_control'].sum()
    if n_case_total == 0 or n_control_total == 0:
        logger.warning(f"{protein}: zero total case or control alleles; skipping ClinVar profile.")
        return []

    rows = []
    for radius, adj in adj_by_radius.items():
        n_nbhd = np.asarray(adj @ n_per_residue).flatten()
        case_nbhd = np.asarray(adj @ case_per_residue.flatten()).flatten()
        control_nbhd = np.asarray(adj @ control_per_residue.flatten()).flatten()

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = (case_nbhd + 2) / (control_nbhd + 2 * n_control_total / n_case_total)
            se_ratio_approx = ratio * np.sqrt(
                1 / np.maximum(case_nbhd, 1e-9) + 1 / np.maximum(control_nbhd, 1e-9)
            )

        # Odds ratio (+ 95% CI) for enrichment of case variants in this
        # neighborhood vs. the rest of the protein, from the 2x2 table
        # [[case_nbhd, case_outside], [control_nbhd, control_outside]], with
        # the standard Haldane-Anscombe 0.5 pseudocount (well-defined even
        # when a cell is 0).
        a = case_nbhd + 0.5
        b = (n_case_total - case_nbhd) + 0.5
        c = control_nbhd + 0.5
        d = (n_control_total - control_nbhd) + 0.5
        odds_ratio = (a * d) / (b * c)
        se_log_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        log_or = np.log(odds_ratio)
        or_ci_low = np.exp(log_or - 1.96 * se_log_or)
        or_ci_high = np.exp(log_or + 1.96 * se_log_or)

        for i in range(n_res):
            rows.append({
                'aa_pos': i + 1,
                'n_betahat': float(n_nbhd[i]),
                'mean_betahat': float(ratio[i]),
                'se_betahat': np.nan,
                'se_ratio_approx': float(se_ratio_approx[i]),
                'nbhd_case': float(case_nbhd[i]),
                'nbhd_control': float(control_nbhd[i]),
                'odds_ratio': float(odds_ratio[i]),
                'or_ci_low': float(or_ci_low[i]),
                'or_ci_high': float(or_ci_high[i]),
                'radius': radius,
            })
    return rows


def _zscore(x):
    x = np.asarray(x, dtype=float)
    mu, sd = np.nanmean(x), np.nanstd(x)
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(x)
    return (x - mu) / sd


def _minmax(x):
    """Scale to [-1, 1] via (x - min) / (max - min), rescaled."""
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(hi - lo) or hi == lo:
        return np.zeros_like(x)
    return 2 * (x - lo) / (hi - lo) - 1


def _robust_scale(x):
    """Median/MAD scaling: (x - median) / (1.4826 * MAD), robust to outliers."""
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if not np.isfinite(mad) or mad == 0:
        return np.zeros_like(x)
    return (x - med) / (1.4826 * mad)


NORM_METHODS = {'zscore': _zscore, 'minmax': _minmax, 'robust': _robust_scale}


def _normalize(x, method='zscore'):
    if method not in NORM_METHODS:
        raise ValueError(f"Unknown --norm method '{method}'; choices: {list(NORM_METHODS)}")
    return NORM_METHODS[method](x)


def _fit_norm_params(x, method):
    """
    Fit the (center, scale) of the affine transform (x - center) / scale for
    method ('zscore', 'minmax', or 'robust') from array x, so the same
    transform can be applied consistently to a related array (e.g. CI
    bounds) via _apply_affine -- keeping CI band widths correctly scaled
    instead of being independently re-normalized.
    """
    x = np.asarray(x, dtype=float)
    if method == 'zscore':
        center, scale = np.nanmean(x), np.nanstd(x)
    elif method == 'minmax':
        lo, hi = np.nanmin(x), np.nanmax(x)
        center, scale = (hi + lo) / 2, (hi - lo) / 2
    elif method == 'robust':
        center = np.nanmedian(x)
        scale = 1.4826 * np.nanmedian(np.abs(x - center))
    else:
        raise ValueError(f"Unknown --norm method '{method}'; choices: {list(NORM_METHODS)}")
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    return center, scale


def _apply_affine(x, center, scale):
    """Apply the affine transform (x - center) / scale elementwise."""
    return (np.asarray(x, dtype=float) - center) / scale


def _import_matplotlib():
    """Import matplotlib lazily, installing it on the fly if missing."""
    try:
        import matplotlib
    except ImportError:
        logger.warning("matplotlib not found; installing it now with pip...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'matplotlib'])
        import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    return plt, PdfPages


def _import_requests():
    """Import requests lazily, installing it on the fly if missing."""
    try:
        import requests
    except ImportError:
        logger.warning("requests not found; installing it now with pip...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'requests'])
        import requests
    return requests


# UniProt feature types that are structural/boilerplate rather than
# functionally informative, skipped from the annotation track (see
# plot_add_annotations.py, which this is adapted from).
ANNOTATION_SKIP_TYPES = {"Chain", "Helix", "Beta strand", "Turn", "Initiator methionine"}


def fetch_uniprot_features(acc, skip_types=ANNOTATION_SKIP_TYPES):
    """
    Fetch UniProt feature annotations (domains, sites, motifs, etc.) for one
    accession via the UniProt REST API. Returns (feats, seq_len), where feats
    is a list of (feature_type, description, start, end), 1-based inclusive.
    Returns (None, None) on any network/parsing failure, so callers can skip
    annotation for that protein without failing the whole plot.
    """
    requests = _import_requests()
    try:
        resp = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=30)
        resp.raise_for_status()
        j = resp.json()
        feats = [
            (f["type"], f.get("description", ""), f["location"]["start"]["value"], f["location"]["end"]["value"])
            for f in j["features"]
            if f["type"] not in skip_types
            and None not in (f["location"]["start"]["value"], f["location"]["end"]["value"])
        ]
        return feats, j["sequence"]["length"]
    except Exception as e:
        logger.warning(f"{acc}: failed to fetch UniProt annotations ({e}); skipping annotation track.")
        return None, None


def _draw_annotation_track(axt, feats, seq_len):
    """Draw one horizontal bar row per feature type, as in plot_add_annotations.py."""
    import matplotlib.pyplot as plt
    types = list(dict.fromkeys(f[0] for f in feats))
    cmap = plt.get_cmap("tab20")
    for t, d, s, e in feats:
        r = types.index(t)
        axt.barh(r, e - s + 1, left=s - 0.5, height=0.7, color=cmap(r % 20), alpha=0.85)
        if seq_len and (e - s + 1) / seq_len > 0.03 and d:
            axt.text((s + e) / 2, r, d[:20], ha="center", va="center", fontsize=6)
    axt.set_yticks(range(len(types)))
    axt.set_yticklabels(types, fontsize=8)
    axt.invert_yaxis()
    if seq_len:
        axt.set_xlim(0.5, seq_len + 0.5)
    axt.set_xlabel('aa_pos')
    axt.spines[['top', 'right']].set_visible(False)


def _apply_nbhd_subset(df, nbhd_subset, value_col, extra_cols=()):
    """
    If nbhd_subset is given (a set of (uniprot_id, aa_pos, radius) tuples),
    blank out (set to NaN) value_col/se_betahat (plus any extra_cols, e.g.
    CI bounds) for rows not in the subset, while keeping every row (and the
    full aa_pos range) in the frame, so the plotted x-axis still spans the
    whole protein with gaps where data was excluded.
    """
    if not nbhd_subset:
        return df
    df = df.copy()
    keys = list(zip(df['uniprot_id'], df['aa_pos'].astype(int), df['radius'].astype(float)))
    mask = np.array([k not in nbhd_subset for k in keys])
    for col in (value_col, 'se_betahat') + tuple(extra_cols):
        if col in df.columns:
            df.loc[mask, col] = np.nan
    return df


def _spearman_with_circular_perm(x, y, n_perm=1000, min_n=5, seed=0):
    """
    Spearman rank correlation between x and y (same length, aligned by
    position), using pairwise-complete observations (positions where either
    is NaN -- e.g. outside a --nbhd-subset, or naturally low-coverage -- are
    dropped from both before computing rho).

    Because adjacent neighborhoods overlap heavily, positions aren't
    independent, so the standard parametric p-value is too optimistic. If
    n_perm > 0, also returns a permutation p-value from circularly shifting
    the full y series (preserving its own autocorrelation) against x many
    times and comparing the real |rho| to the null distribution.

    Returns (rho, n_pairs, perm_pvalue). rho and perm_pvalue are NaN if
    fewer than min_n complete pairs are available.
    """
    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = ~(np.isnan(x) | np.isnan(y))
    n_pairs = int(valid.sum())
    if n_pairs < min_n:
        return np.nan, n_pairs, np.nan

    rho, _ = spearmanr(x[valid], y[valid])

    perm_pvalue = np.nan
    if n_perm > 0 and len(x) > 1:
        rng = np.random.default_rng(seed)
        n = len(x)
        count = 0
        for shift in rng.integers(1, n, size=n_perm):
            y_shift = np.roll(y, shift)
            valid_shift = ~(np.isnan(x) | np.isnan(y_shift))
            if valid_shift.sum() < min_n:
                continue
            rho_shift, _ = spearmanr(x[valid_shift], y_shift[valid_shift])
            if np.isfinite(rho_shift) and abs(rho_shift) >= abs(rho):
                count += 1
        perm_pvalue = (count + 1) / (n_perm + 1)

    return rho, n_pairs, perm_pvalue


def load_radius_specific_fdr(fdr_template, radius):
    """
    Read a radius-specific FDR file -- same schema as --fdr-results-file
    (uniprot_id, cluster, aa_pos, fdr, ...) or --clinvar-fdr-file (uniprot_id,
    aa_pos, fdr, ...), but produced by running the scan at ONE fixed radius
    (not 'multiple-big'/'multiple-small'), so fdr reflects nominal
    significance at that radius alone, before any cross-radius Cauchy/HMP
    combination. fdr_template must contain a {radius} placeholder, e.g.
    'results/radius_{radius}/fdr.tsv'. Returns the raw DataFrame, or None
    (with a logged warning) if the file for this radius doesn't exist.
    """
    path = fdr_template.format(radius=radius)
    if not os.path.exists(path):
        logger.warning(f"Radius-specific FDR file not found, skipping markers for this radius: {path}")
        return None
    df = pd.read_csv(path, sep='\t')
    if 'cluster' in df.columns:
        df['cluster'] = df['cluster'].astype(str)
    return df


def _radius_pvals_for_protein(df_fdr, uid, disc_cluster):
    """
    From one radius's already-loaded radius-specific trait FDR dataframe (see
    load_radius_specific_fdr), return a per-aa_pos DataFrame with columns
    'p_value' and 'n_betahat' for uid's discovery cluster only, or None if
    there's no usable data for this protein/radius. The p-value column is
    'p_value' if present, else 'n_a_tstat' (the raw stat column, which IS a
    p-value when the scan was run with method='pval' -- see
    report_pvalue_correlation/load_pvalues_h5 for the analogous h5 case).
    """
    if df_fdr is None or 'cluster' not in df_fdr.columns:
        return None
    sub = df_fdr[(df_fdr['uniprot_id'] == uid) & (df_fdr['cluster'] == str(disc_cluster))]
    if len(sub) == 0:
        return None
    pval_col = next((c for c in ('p_value', 'n_a_tstat') if c in sub.columns), None)
    if pval_col is None or 'n_betahat' not in sub.columns:
        raise ValueError(
            f"--trait-best-radius requires a p-value column ('p_value' or "
            f"'n_a_tstat') and an 'n_betahat' column in the radius-specific "
            f"trait FDR file; found columns {list(sub.columns)}."
        )
    # aa_pos can repeat within (uid, disc_cluster) -- e.g. multiple rows from
    # upstream duplication -- so keep only the lowest-p-value row per aa_pos,
    # consistent with "assign to the radius with the lowest p-value".
    sub = sub.sort_values(pval_col).drop_duplicates(subset='aa_pos', keep='first')
    return sub.set_index('aa_pos')[[pval_col, 'n_betahat']].rename(columns={pval_col: 'p_value'})


def assign_best_radius_for_protein(trait_radius_fdr_template, uid, radii, disc_cluster, fdr_cache):
    """
    For one protein's discovery trait, assign each neighborhood (aa_pos) to
    whichever radius in `radii` gives the lowest p-value there (regardless of
    FDR significance), using the per-radius trait FDR files (see
    load_radius_specific_fdr), reading/caching any radius not already in
    fdr_cache. Returns the radius with the largest total n_betahat summed
    over the neighborhoods assigned to it -- i.e. the radius that "explains"
    (has the most variants behind) the protein's discovery signal -- or None
    if no usable radius-specific data is found for this protein at all.
    """
    per_radius = {}
    for radius in radii:
        if radius not in fdr_cache:
            fdr_cache[radius] = load_radius_specific_fdr(trait_radius_fdr_template, radius)
        sub = _radius_pvals_for_protein(fdr_cache[radius], uid, disc_cluster)
        if sub is not None:
            per_radius[radius] = sub

    if not per_radius:
        return None

    all_positions = sorted(set().union(*(df.index for df in per_radius.values())))
    votes = {radius: 0.0 for radius in per_radius}
    for pos in all_positions:
        best_radius, best_p, best_n = None, np.inf, 0.0
        for radius, df in per_radius.items():
            if pos in df.index:
                p = df.loc[pos, 'p_value']
                if p < best_p:
                    best_p, best_radius, best_n = p, radius, df.loc[pos, 'n_betahat']
        if best_radius is not None:
            votes[best_radius] += best_n

    return max(votes, key=votes.get)


def _restrict_combos_to_best_radius(combos, df_trait, trait_radius_fdr_template, fdr_cache):
    """
    Restrict combos (columns uniprot_id, radius, trait) to a single row per
    protein: the radius assign_best_radius_for_protein selects for that
    protein's discovery trait. Proteins with no usable radius-specific data
    are dropped (logged warning) rather than falling back to plotting every
    radius for them.
    """
    keep_rows = []
    for protein, grp in combos.groupby('uniprot_id'):
        disc_cluster = (df_trait.loc[df_trait.uniprot_id == protein, 'cluster'].iloc[0]
                         if 'cluster' in df_trait.columns else None)
        best_radius = assign_best_radius_for_protein(
            trait_radius_fdr_template, protein, grp['radius'].tolist(), disc_cluster, fdr_cache)
        if best_radius is None:
            logger.warning(f"{protein}: no usable radius-specific trait data for "
                            f"--trait-best-radius; skipping.")
            continue
        keep_rows.append(grp[grp['radius'] == best_radius])
    if not keep_rows:
        return combos.iloc[0:0]
    return pd.concat(keep_rows, ignore_index=True)


def _trait_radius_tier_masks(df_fdr, uid, aa_pos_array, disc_cluster, fdr_strong=0.05, fdr_weak=0.1):
    """
    From a radius-specific trait FDR dataframe (see load_radius_specific_fdr),
    return four boolean masks aligned to aa_pos_array: (disc_strong,
    disc_weak, other_strong, other_weak). 'discovery' = cluster ==
    disc_cluster; 'other' = any other cluster, with positions already
    counted under discovery excluded (same precedence as the baked-in
    is_significant_discovery/is_significant_other_trait columns). strong:
    fdr<=fdr_strong (filled marker); weak: fdr_strong<fdr<=fdr_weak (white
    marker, colored edge).
    """
    n = len(aa_pos_array)
    empty = np.zeros(n, dtype=bool)
    if df_fdr is None or 'cluster' not in df_fdr.columns:
        return empty, empty, empty, empty
    sub = df_fdr[df_fdr['uniprot_id'] == uid]
    if len(sub) == 0:
        return empty, empty, empty, empty

    disc_sub = sub[sub['cluster'] == str(disc_cluster)]
    disc_fdr = disc_sub.groupby('aa_pos')['fdr'].min()
    disc_vals = np.array([disc_fdr.get(p, np.nan) for p in aa_pos_array])
    disc_strong = disc_vals <= fdr_strong
    disc_weak = (disc_vals > fdr_strong) & (disc_vals <= fdr_weak)

    other_sub = sub[sub['cluster'] != str(disc_cluster)]
    other_fdr = other_sub.groupby('aa_pos')['fdr'].min()
    other_vals = np.array([other_fdr.get(p, np.nan) for p in aa_pos_array])
    other_strong = (other_vals <= fdr_strong) & ~disc_strong & ~disc_weak
    other_weak = (other_vals > fdr_strong) & (other_vals <= fdr_weak) & ~disc_strong & ~disc_weak

    return disc_strong, disc_weak, other_strong, other_weak


def _clinvar_radius_tier_masks(df_fdr, uid, aa_pos_array, fdr_strong=0.05, fdr_weak=0.1):
    """Same as _trait_radius_tier_masks but for ClinVar (no cluster split)."""
    n = len(aa_pos_array)
    empty = np.zeros(n, dtype=bool)
    if df_fdr is None:
        return empty, empty
    sub = df_fdr[df_fdr['uniprot_id'] == uid]
    if len(sub) == 0:
        return empty, empty
    fdr_by_pos = sub.groupby('aa_pos')['fdr'].min()
    vals = np.array([fdr_by_pos.get(p, np.nan) for p in aa_pos_array])
    strong = vals <= fdr_strong
    weak = (vals > fdr_strong) & (vals <= fdr_weak)
    return strong, weak


def _scatter_tiered(ax, x, y, strong_mask, weak_mask, marker, color, label_prefix, zorder=10,
                     fdr_strong=0.05, fdr_weak=0.1):
    """
    Plot significance markers at two tiers: strong (filled, facecolor=color)
    for fdr<=fdr_strong, and weak (white face, colored edge) for
    fdr_strong<fdr<=fdr_weak. Skips a tier with no points (no empty legend
    entry).
    """
    size = 50 if marker == 'o' else 45
    if strong_mask.any():
        ax.scatter(x[strong_mask], y[strong_mask], color=color, marker=marker,
                   s=size, zorder=zorder, edgecolor='black', linewidth=0.6,
                   label=f'{label_prefix} (FDR<={fdr_strong:g}, n={int(strong_mask.sum())})')
    if weak_mask.any():
        ax.scatter(x[weak_mask], y[weak_mask], facecolor='white', marker=marker,
                   s=size, zorder=zorder, edgecolor=color, linewidth=1.2,
                   label=f'{label_prefix} ({fdr_strong:g}<FDR<={fdr_weak:g}, n={int(weak_mask.sum())})')


def _plot_profiles(df_trait, df_clinvar, pdf_path, nbhd_subset=None, value_col='mean_betahat',
                    n_perm=1000, annotate=True, norm='zscore', abs_corr=False,
                    trait_radius_specific=False, clinvar_radius_specific=False,
                    trait_best_radius=False, discovery_only=False,
                    trait_radius_fdr_template=None, clinvar_radius_fdr_template=None,
                    fdr_strong=0.05, fdr_weak=0.1):
    """
    One page per (protein, radius): normalized trait profile vs. normalized
    ClinVar ratio (normalization method set by norm: 'zscore', 'minmax', or
    'robust'). If annotate is True, a UniProt feature annotation track
    (domains, sites, motifs, etc.) is drawn below each line plot, sharing
    the aa_pos x-axis, so functionally known regions of the protein are
    visible alongside the signal. Annotations are fetched once per protein
    (not per radius) and skipped silently (with a logged warning) if the
    UniProt API call fails, e.g. no network access.

    If abs_corr is True, the trait series is sign-flipped (multiplied by -1)
    whenever its raw Spearman correlation with the ClinVar series is
    negative, since the sign of that correlation is just a convention of how
    the trait/ratio happen to be coded; the title then reports the
    (now-positive) correlation and notes that the trait was flipped.

    trait_radius_specific and clinvar_radius_specific are independent: each
    panel's significance markers ignore the baked-in is_significant_* columns
    (computed from a cross-radius-combined FDR) and instead use the matching
    *_radius_fdr_template -- a per-radius FDR file (see
    load_radius_specific_fdr) read fresh for whichever radius is being
    plotted -- with two tiers: a filled marker for fdr<=fdr_strong, and a
    white-faced marker for fdr_strong<fdr<=fdr_weak -- only when that panel's
    flag is True; the other panel keeps using its baked-in columns if its
    flag is False. This lets e.g. the trait panel use combined-radius
    significance while the ClinVar panel uses per-radius significance, or
    vice versa.

    If trait_best_radius is True, each protein is restricted to a single
    page: for its discovery trait, every neighborhood (aa_pos) is assigned to
    whichever radius has the lowest p-value there (regardless of FDR
    significance, using trait_radius_fdr_template), and the radius with the
    most variants (summed n_betahat) assigned to it is the only one plotted.
    This only affects which radius page(s) are produced for the trait -- not
    ClinVar; the ClinVar panel is plotted at that same selected radius, with
    its own significance markers controlled independently by
    clinvar_radius_specific as usual. See assign_best_radius_for_protein.

    If discovery_only is True, the trait panel only draws discovery-trait dot
    markers; the "other trait" diamond markers (from either the
    trait_radius_specific tiers or the baked-in is_significant_other_trait
    column, whichever is active) are suppressed entirely. Independent of
    trait_best_radius -- either can be used alone or together.
    """
    plt, PdfPages = _import_matplotlib()
    df_trait = _apply_nbhd_subset(df_trait, nbhd_subset, value_col)
    clinvar_value_col = value_col if value_col in df_clinvar.columns else 'mean_betahat'
    df_clinvar = _apply_nbhd_subset(df_clinvar, nbhd_subset, clinvar_value_col)
    annotation_cache = {}
    trait_fdr_cache = {}
    clinvar_fdr_cache = {}
    with PdfPages(pdf_path) as pdf:
        combos = df_trait[['uniprot_id', 'radius', 'trait']].drop_duplicates()
        if trait_best_radius:
            combos = _restrict_combos_to_best_radius(
                combos, df_trait, trait_radius_fdr_template, trait_fdr_cache)
        for _, combo in combos.iterrows():
            protein, radius, trait = combo['uniprot_id'], combo['radius'], combo['trait']

            t = df_trait[(df_trait.uniprot_id == protein) & (df_trait.radius == radius)].sort_values('aa_pos')
            c = df_clinvar[(df_clinvar.uniprot_id == protein) & (df_clinvar.radius == radius)].sort_values('aa_pos')
            if len(t) == 0:
                continue

            feats, seq_len = (None, None)
            if annotate:
                if protein not in annotation_cache:
                    annotation_cache[protein] = fetch_uniprot_features(protein)
                feats, seq_len = annotation_cache[protein]

            if feats:
                types = list(dict.fromkeys(f[0] for f in feats))
                fig, (ax, axt) = plt.subplots(
                    2, 1, sharex=True, figsize=(10, 4 + 0.35 * len(types)),
                    height_ratios=[4, max(1, 0.35 * len(types))],
                )
            else:
                fig, ax = plt.subplots(figsize=(10, 4))
                axt = None

            title = f'{protein} | radius={radius}'
            rho = n_pairs = perm_p = np.nan
            flip_sign = 1.0
            if len(c) > 0:
                # align on aa_pos so both series share the same positions in order
                t_vals = t[['aa_pos', value_col]].rename(columns={value_col: '_trait_val'})
                c_vals = c[['aa_pos', clinvar_value_col]].rename(columns={clinvar_value_col: '_clinvar_val'})
                merged = t_vals.merge(c_vals, on='aa_pos', how='outer').sort_values('aa_pos')
                rho, n_pairs, perm_p = _spearman_with_circular_perm(
                    merged['_trait_val'], merged['_clinvar_val'], n_perm=n_perm
                )
                if abs_corr and np.isfinite(rho) and rho < 0:
                    flip_sign = -1.0

            z_t = _normalize(flip_sign * t[value_col].to_numpy(dtype=float), norm)
            trait_label = f'trait {trait} ({value_col})'
            if flip_sign < 0:
                trait_label += ', flipped'
            x_t = t['aa_pos'].to_numpy()
            ax.plot(x_t, z_t, label=trait_label, color='tab:blue')

            if trait_radius_specific:
                disc_cluster = t['cluster'].iloc[0] if 'cluster' in t.columns else None
                if radius not in trait_fdr_cache:
                    trait_fdr_cache[radius] = load_radius_specific_fdr(trait_radius_fdr_template, radius)
                disc_strong, disc_weak, other_strong, other_weak = _trait_radius_tier_masks(
                    trait_fdr_cache[radius], protein, x_t, disc_cluster, fdr_strong, fdr_weak)
                _scatter_tiered(ax, x_t, z_t, disc_strong, disc_weak, 'o', 'tab:blue',
                                 'significant (discovery trait)', zorder=10,
                                 fdr_strong=fdr_strong, fdr_weak=fdr_weak)
                if not discovery_only:
                    _scatter_tiered(ax, x_t, z_t, other_strong, other_weak, 'D', 'tab:blue',
                                     'significant (other trait)', zorder=10,
                                     fdr_strong=fdr_strong, fdr_weak=fdr_weak)
            elif 'is_significant_discovery' in t.columns:
                disc_mask = t['is_significant_discovery'].fillna(False).to_numpy()
                other_mask = (t['is_significant_other_trait'].fillna(False).to_numpy()
                              if 'is_significant_other_trait' in t.columns
                              else np.zeros_like(disc_mask)) & ~disc_mask
                if disc_mask.any():
                    ax.scatter(x_t[disc_mask], z_t[disc_mask], color='tab:blue', marker='o',
                               s=50, zorder=10, edgecolor='black', linewidth=0.6,
                               label=f'significant (discovery trait, n={int(disc_mask.sum())})')
                if other_mask.any() and not discovery_only:
                    ax.scatter(x_t[other_mask], z_t[other_mask], color='tab:blue', marker='D',
                               s=45, zorder=10, edgecolor='black', linewidth=0.6,
                               label=f'significant (other trait, n={int(other_mask.sum())})')

            if len(c) > 0:
                z_c = _normalize(c[clinvar_value_col].to_numpy(dtype=float), norm)
                x_c = c['aa_pos'].to_numpy()
                ax.plot(x_c, z_c, label=f'ClinVar ({clinvar_value_col})', color='tab:red')
                if clinvar_radius_specific:
                    if radius not in clinvar_fdr_cache:
                        clinvar_fdr_cache[radius] = load_radius_specific_fdr(clinvar_radius_fdr_template, radius)
                    cv_strong, cv_weak = _clinvar_radius_tier_masks(
                        clinvar_fdr_cache[radius], protein, x_c, fdr_strong, fdr_weak)
                    _scatter_tiered(ax, x_c, z_c, cv_strong, cv_weak, 'o', 'tab:red',
                                     'significant (ClinVar)', zorder=5,
                                     fdr_strong=fdr_strong, fdr_weak=fdr_weak)
                elif 'is_significant_clinvar' in c.columns:
                    cv_mask = c['is_significant_clinvar'].fillna(False).to_numpy()
                    if cv_mask.any():
                        ax.scatter(x_c[cv_mask], z_c[cv_mask], color='tab:red', marker='o',
                                   s=50, zorder=5, edgecolor='black', linewidth=0.6,
                                   label=f'significant (ClinVar, n={int(cv_mask.sum())})')
                display_rho = abs(rho) if (abs_corr and np.isfinite(rho)) else rho
                if np.isnan(rho):
                    title += ' | Spearman rho: NA (too few shared positions)'
                elif n_perm > 0:
                    title += f' | Spearman rho={display_rho:.3f} (n={n_pairs}, perm p={perm_p:.3g})'
                else:
                    title += f' | Spearman rho={display_rho:.3f} (n={n_pairs})'
                if flip_sign < 0:
                    title += ' | trait sign flipped (--abs-corr)'
            ax.set_ylabel(f'{norm}-normalized effect')
            if nbhd_subset:
                title += ' | neighborhood subset applied'
            ax.set_title(title, fontsize=10)
            ax.legend()

            if axt is not None:
                _draw_annotation_track(axt, feats, seq_len)
            else:
                ax.set_xlabel('aa_pos')

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def _set_signal_ylim(ax, y, log_scale=False, margin_frac=0.05):
    """
    Set the y-axis limits from the min/max of y (the plotted solid-line
    signal) plus a margin, ignoring the CI band entirely -- so the CI can be
    visually truncated at the axis edges rather than dictating the scale.
    No-op if y has no finite values.
    """
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return
    y_min, y_max = y.min(), y.max()
    if log_scale:
        if y_min <= 0:
            return
        factor = (y_max / y_min) ** margin_frac if y_max > y_min else 1.1
        ax.set_ylim(y_min / factor, y_max * factor)
    else:
        span = y_max - y_min
        pad = span * margin_frac if span > 0 else max(abs(y_max), 1.0) * margin_frac
        ax.set_ylim(y_min - pad, y_max + pad)


SE_COL_FOR_VALUE = {
    'mean_betahat': 'se_betahat',
    'mean_betahat_shrunk': 'se_betahat',
    'mean_betahat_diff': 'se_betahat_diff',
    # No closed-form SE for a ratio of means -- se_betahat (the numerator's
    # own unshrunk SE) would not propagate through the division and could
    # mislead, so mean_betahat_ratio gets no CI band (falls through to NaN).
    'mean_betahat_ratio': None,
}


def _plot_dual_profiles(df_trait, df_clinvar, pdf_path, nbhd_subset=None,
                         value_col='mean_betahat', ci_z=1.96, annotate=True, norm='none',
                         n_perm=1000, q_diff_mean=False, q_ratio_mean=False,
                         trait_radius_specific=False, clinvar_radius_specific=False,
                         trait_best_radius=False, discovery_only=False,
                         trait_radius_fdr_template=None, clinvar_radius_fdr_template=None,
                         fdr_strong=0.05, fdr_weak=0.1):
    """
    One page per (protein, radius): trait and ClinVar signals on two stacked
    panels, with 95% CIs. Top panel: value_col +/- ci_z*se_betahat
    (se_betahat is always the unshrunk standard error, even when value_col is
    mean_betahat_shrunk -- there is no shrunk-estimator SE, so the band
    should be read as the CI of the unshrunk mean, not of the shrinkage
    estimate itself). Bottom panel: odds_ratio (enrichment of case variants
    in the neighborhood vs. the rest of the protein), with its
    Haldane-Anscombe 95% CI (or_ci_low/or_ci_high) and a reference line at
    OR=1. If annotate is True, a UniProt feature annotation track is drawn
    below both, sharing the aa_pos x-axis. The trait panel's title also
    reports the Spearman rank correlation between value_col and odds_ratio
    (pairwise-complete, computed on the raw, pre-normalization values --
    rho is invariant to the monotonic normalization anyway), with a
    circular-shift permutation p-value (set n_perm=0 to skip it).

    norm controls each panel's scale. 'none' (default): each panel keeps its
    own native units (trait in value_col's units; ClinVar odds ratio on a
    log-scaled y-axis). 'zscore'/'minmax'/'robust': each panel is rescaled
    with that method, fit on its own series (value_col for the trait panel,
    odds_ratio for the ClinVar panel) via _fit_norm_params, with the SAME
    affine transform then applied to that panel's CI bounds (and, for
    ClinVar, to the OR=1 reference value) so CI widths stay consistent
    rather than being independently re-normalized; the ClinVar y-axis
    switches to linear in this case.

    Each panel's y-axis is scaled to the min/max of its own solid-line
    signal (plus a 5% margin), not the CI -- so a wide CI band is visually
    truncated at the axis edges rather than stretching the scale.

    If q_diff_mean is True, the trait panel plots mean_betahat_diff (=
    mean_betahat in the neighborhood minus the mean betahat of variants
    outside it) in place of value_col, with its own se_betahat_diff for the
    CI; this overrides value_col entirely for the trait panel.

    If q_ratio_mean is True, the trait panel plots mean_betahat_ratio (=
    mean_betahat in the neighborhood divided by the mean betahat of variants
    outside it, i.e. enrichment over the protein baseline) in place of
    value_col; this overrides value_col entirely for the trait panel, and
    has no CI band (no closed-form SE for a ratio of means; see
    compute_betahat_profile). q_diff_mean and q_ratio_mean are mutually
    exclusive.

    trait_radius_specific and clinvar_radius_specific are independent: each
    panel's significance markers ignore the baked-in is_significant_*
    columns and instead use that panel's *_radius_fdr_template -- a
    per-radius FDR file read fresh for whichever radius is being plotted --
    with two tiers: a filled marker for fdr<=fdr_strong, and a white-faced
    marker for fdr_strong<fdr<=fdr_weak -- only when that panel's flag is
    True; the other panel keeps using its baked-in column if its flag is
    False. See _plot_profiles/load_radius_specific_fdr for details.

    If trait_best_radius is True, each protein is restricted to a single
    page: for its discovery trait, every neighborhood (aa_pos) is assigned to
    whichever radius has the lowest p-value there (regardless of FDR
    significance, using trait_radius_fdr_template), and the radius with the
    most variants (summed n_betahat) assigned to it is the only one plotted.
    This only affects which radius page is produced for the trait, not
    ClinVar -- the ClinVar panel is plotted at that same selected radius,
    with its own significance markers controlled independently by
    clinvar_radius_specific as usual. See assign_best_radius_for_protein.

    If discovery_only is True, the trait panel only draws discovery-trait dot
    markers; the "other trait" diamond markers are suppressed entirely.
    Independent of trait_best_radius -- either can be used alone or together.
    """
    if norm not in ('none',) and norm not in NORM_METHODS:
        raise ValueError(f"Unknown --norm '{norm}'; choices: 'none', {list(NORM_METHODS)}")
    if q_diff_mean and q_ratio_mean:
        raise ValueError("q_diff_mean and q_ratio_mean are mutually exclusive.")
    if q_diff_mean:
        value_col = 'mean_betahat_diff'
    elif q_ratio_mean:
        value_col = 'mean_betahat_ratio'
    se_col = SE_COL_FOR_VALUE.get(value_col, 'se_betahat')
    plt, PdfPages = _import_matplotlib()
    df_trait = _apply_nbhd_subset(df_trait, nbhd_subset, value_col, extra_cols=(se_col,))
    df_clinvar = _apply_nbhd_subset(df_clinvar, nbhd_subset, 'odds_ratio',
                                     extra_cols=('or_ci_low', 'or_ci_high'))
    annotation_cache = {}
    trait_fdr_cache = {}
    clinvar_fdr_cache = {}
    with PdfPages(pdf_path) as pdf:
        combos = df_trait[['uniprot_id', 'radius', 'trait']].drop_duplicates()
        if trait_best_radius:
            combos = _restrict_combos_to_best_radius(
                combos, df_trait, trait_radius_fdr_template, trait_fdr_cache)
        for _, combo in combos.iterrows():
            protein, radius, trait = combo['uniprot_id'], combo['radius'], combo['trait']

            t = df_trait[(df_trait.uniprot_id == protein) & (df_trait.radius == radius)].sort_values('aa_pos')
            c = df_clinvar[(df_clinvar.uniprot_id == protein) & (df_clinvar.radius == radius)].sort_values('aa_pos')
            if len(t) == 0:
                continue

            feats, seq_len = (None, None)
            if annotate:
                if protein not in annotation_cache:
                    annotation_cache[protein] = fetch_uniprot_features(protein)
                feats, seq_len = annotation_cache[protein]

            n_rows = 3 if feats else 2
            height_ratios = [3, 3] + ([max(1, 0.35 * len(dict.fromkeys(f[0] for f in feats)))] if feats else [])
            fig, axes = plt.subplots(n_rows, 1, sharex=True, figsize=(10, sum(height_ratios) + 1),
                                      height_ratios=height_ratios)
            ax_trait, ax_clinvar = axes[0], axes[1]
            axt = axes[2] if feats else None

            x_t = t['aa_pos'].to_numpy()
            y_t = t[value_col].to_numpy(dtype=float)
            se_t = t[se_col].to_numpy(dtype=float) if se_col in t.columns else np.full_like(y_t, np.nan)
            lo_t, hi_t = y_t - ci_z * se_t, y_t + ci_z * se_t

            rho = n_pairs = perm_p = np.nan
            if len(c) > 0:
                merged = (t[['aa_pos', value_col]].rename(columns={value_col: '_trait_val'})
                          .merge(c[['aa_pos', 'odds_ratio']].rename(columns={'odds_ratio': '_clinvar_val'}),
                                 on='aa_pos', how='outer').sort_values('aa_pos'))
                rho, n_pairs, perm_p = _spearman_with_circular_perm(
                    merged['_trait_val'], merged['_clinvar_val'], n_perm=n_perm
                )

            if norm != 'none':
                c_t, s_t = _fit_norm_params(y_t, norm)
                y_t, lo_t, hi_t = (_apply_affine(a, c_t, s_t) for a in (y_t, lo_t, hi_t))
            trait_label = f'trait {trait} ({value_col})' + (f', {norm}-normalized' if norm != 'none' else '')
            ax_trait.plot(x_t, y_t, color='tab:blue', label=trait_label)
            ax_trait.fill_between(x_t, lo_t, hi_t, color='tab:blue', alpha=0.2, edgecolor='none',
                                   label=f'{ci_z}-sigma CI')

            if trait_radius_specific:
                disc_cluster = t['cluster'].iloc[0] if 'cluster' in t.columns else None
                if radius not in trait_fdr_cache:
                    trait_fdr_cache[radius] = load_radius_specific_fdr(trait_radius_fdr_template, radius)
                disc_strong, disc_weak, other_strong, other_weak = _trait_radius_tier_masks(
                    trait_fdr_cache[radius], protein, x_t, disc_cluster, fdr_strong, fdr_weak)
                _scatter_tiered(ax_trait, x_t, y_t, disc_strong, disc_weak, 'o', 'tab:blue',
                                 'significant (discovery trait)', zorder=10,
                                 fdr_strong=fdr_strong, fdr_weak=fdr_weak)
                if not discovery_only:
                    _scatter_tiered(ax_trait, x_t, y_t, other_strong, other_weak, 'D', 'tab:blue',
                                     'significant (other trait)', zorder=10,
                                     fdr_strong=fdr_strong, fdr_weak=fdr_weak)
            elif 'is_significant_discovery' in t.columns:
                disc_mask = t['is_significant_discovery'].fillna(False).to_numpy()
                other_mask = (t['is_significant_other_trait'].fillna(False).to_numpy()
                              if 'is_significant_other_trait' in t.columns
                              else np.zeros_like(disc_mask)) & ~disc_mask
                if disc_mask.any():
                    ax_trait.scatter(x_t[disc_mask], y_t[disc_mask], color='tab:blue', marker='o',
                                      s=50, zorder=10, edgecolor='black', linewidth=0.6,
                                      label=f'significant (discovery trait, n={int(disc_mask.sum())})')
                if other_mask.any() and not discovery_only:
                    ax_trait.scatter(x_t[other_mask], y_t[other_mask], color='tab:blue', marker='D',
                                      s=45, zorder=10, edgecolor='black', linewidth=0.6,
                                      label=f'significant (other trait, n={int(other_mask.sum())})')
            _set_signal_ylim(ax_trait, y_t)
            ax_trait.set_ylabel(f'{norm}-normalized {value_col}' if norm != 'none' else value_col)
            title = f'{protein} | radius={radius} | trait {trait}'
            if len(c) > 0:
                if np.isnan(rho):
                    title += ' | Spearman rho: NA (too few shared positions)'
                elif n_perm > 0:
                    title += f' | Spearman rho={rho:.3f} (n={n_pairs}, perm p={perm_p:.3g})'
                else:
                    title += f' | Spearman rho={rho:.3f} (n={n_pairs})'
            ax_trait.set_title(title, fontsize=10)
            ax_trait.legend(fontsize=8)

            if len(c) > 0:
                x_c = c['aa_pos'].to_numpy()
                or_c = c['odds_ratio'].to_numpy(dtype=float)
                lo_c = c['or_ci_low'].to_numpy(dtype=float) if 'or_ci_low' in c.columns else np.full_like(or_c, np.nan)
                hi_c = c['or_ci_high'].to_numpy(dtype=float) if 'or_ci_high' in c.columns else np.full_like(or_c, np.nan)
                ref_line = 1.0
                if norm != 'none':
                    c_c, s_c = _fit_norm_params(or_c, norm)
                    or_c, lo_c, hi_c = (_apply_affine(a, c_c, s_c) for a in (or_c, lo_c, hi_c))
                    ref_line = _apply_affine(1.0, c_c, s_c)
                or_label = 'ClinVar odds ratio' + (f', {norm}-normalized' if norm != 'none' else '')
                ax_clinvar.plot(x_c, or_c, color='tab:red', label=or_label)
                ax_clinvar.fill_between(x_c, lo_c, hi_c, color='tab:red', alpha=0.2, edgecolor='none',
                                         label='95% CI')
                ax_clinvar.axhline(ref_line, color='black', lw=0.8, linestyle='--')
                if norm == 'none':
                    ax_clinvar.set_yscale('log')
                if clinvar_radius_specific:
                    if radius not in clinvar_fdr_cache:
                        clinvar_fdr_cache[radius] = load_radius_specific_fdr(clinvar_radius_fdr_template, radius)
                    cv_strong, cv_weak = _clinvar_radius_tier_masks(
                        clinvar_fdr_cache[radius], protein, x_c, fdr_strong, fdr_weak)
                    _scatter_tiered(ax_clinvar, x_c, or_c, cv_strong, cv_weak, 'o', 'tab:red',
                                     'significant (ClinVar)', zorder=10,
                                     fdr_strong=fdr_strong, fdr_weak=fdr_weak)
                elif 'is_significant_clinvar' in c.columns:
                    cv_mask = c['is_significant_clinvar'].fillna(False).to_numpy()
                    if cv_mask.any():
                        ax_clinvar.scatter(x_c[cv_mask], or_c[cv_mask], color='tab:red', marker='o',
                                           s=50, zorder=10, edgecolor='black', linewidth=0.6,
                                           label=f'significant (ClinVar, n={int(cv_mask.sum())})')
                _set_signal_ylim(ax_clinvar, or_c, log_scale=(norm == 'none'))
            ax_clinvar.set_ylabel(f'{norm}-normalized odds ratio' if norm != 'none' else 'odds ratio (log scale)')
            if nbhd_subset:
                ax_clinvar.set_title('neighborhood subset applied', fontsize=8, loc='right')
            ax_clinvar.legend(fontsize=8)

            if axt is not None:
                _draw_annotation_track(axt, feats, seq_len)
            else:
                ax_clinvar.set_xlabel('aa_pos')

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def plot_dual_profiles_from_files(trait_tsv, clinvar_tsv, plot_file, nbhd_subset=None,
                                   value_col='mean_betahat', ci_z=1.96, annotate=True,
                                   norm='none', n_perm=1000, q_diff_mean=False, q_ratio_mean=False,
                                   trait_radius_specific=False, clinvar_radius_specific=False,
                                   trait_best_radius=False, discovery_only=False,
                                   trait_radius_fdr_template=None,
                                   clinvar_radius_fdr_template=None, fdr_strong=0.05, fdr_weak=0.1):
    """
    Standalone replotting entry point for the dual-axis (trait/ClinVar) view:
    read the two tsvs already produced by --explore-nhbds-traits and
    generate the comparison PDF. See _plot_dual_profiles for details,
    including what norm='none'/'zscore'/'minmax'/'robust' does to each
    panel's scale, what q_diff_mean/q_ratio_mean (mutually exclusive) do to
    the trait panel, what trait_radius_specific/clinvar_radius_specific do to
    significance markers (independently, one per panel), and what
    trait_best_radius does to which radius page(s) get plotted for the trait
    (ClinVar is unaffected).
    """
    df_trait = pd.read_csv(trait_tsv, sep='\t')
    df_clinvar = pd.read_csv(clinvar_tsv, sep='\t')
    if q_diff_mean and q_ratio_mean:
        raise ValueError("--q-diff-mean and --q-ratio-mean are mutually exclusive.")
    effective_value_col = (
        'mean_betahat_diff' if q_diff_mean else
        'mean_betahat_ratio' if q_ratio_mean else
        value_col
    )
    if effective_value_col not in df_trait.columns:
        raise ValueError(f"'{effective_value_col}' not found in {trait_tsv}; re-run "
                          f"--explore-nhbds-traits with the updated script to get it "
                          f"(available columns: {list(df_trait.columns)}).")
    if 'odds_ratio' not in df_clinvar.columns:
        raise ValueError(f"'odds_ratio' not found in {clinvar_tsv}; re-run "
                          f"--explore-nhbds-traits with the updated script to get it.")
    if trait_radius_specific and trait_radius_fdr_template is None:
        raise ValueError("--trait-radius-specific requires --trait-radius-fdr-template.")
    if clinvar_radius_specific and clinvar_radius_fdr_template is None:
        raise ValueError("--clinvar-radius-specific requires --clinvar-radius-fdr-template.")
    if trait_best_radius and trait_radius_fdr_template is None:
        raise ValueError("--trait-best-radius requires --trait-radius-fdr-template.")
    _plot_dual_profiles(df_trait, df_clinvar, plot_file, nbhd_subset=nbhd_subset,
                         value_col=value_col, ci_z=ci_z, annotate=annotate, norm=norm,
                         n_perm=n_perm, q_diff_mean=q_diff_mean, q_ratio_mean=q_ratio_mean,
                         trait_radius_specific=trait_radius_specific,
                         clinvar_radius_specific=clinvar_radius_specific,
                         trait_best_radius=trait_best_radius, discovery_only=discovery_only,
                         trait_radius_fdr_template=trait_radius_fdr_template,
                         clinvar_radius_fdr_template=clinvar_radius_fdr_template,
                         fdr_strong=fdr_strong, fdr_weak=fdr_weak)
    logger.info(f"Wrote dual-axis profile comparison plot to {plot_file}")


def parse_nbhd_subset(subset_arg):
    """
    Parse --nbhd-subset, or None. subset_arg must be a path to a tab-delimited
    file with columns uniprot_id, aa_pos, radius (one neighborhood/radius per
    line, since the plot shows one page per radius). Returns a set of
    (uniprot_id, aa_pos, radius) tuples.
    """
    if not subset_arg:
        return None
    df = pd.read_csv(subset_arg, sep='\t', dtype={'uniprot_id': str})
    for col in ('uniprot_id', 'aa_pos', 'radius'):
        if col not in df.columns:
            raise ValueError(f"--nbhd-subset file {subset_arg} must have columns "
                              f"'uniprot_id', 'aa_pos', and 'radius'; missing '{col}'.")
    return set(zip(df['uniprot_id'], df['aa_pos'].astype(int), df['radius'].astype(float)))


def load_pvalues_h5(h5_path, protein):
    """
    Read one protein's per-neighborhood p-value and matching radius from a
    per-trait p_values.h5 file (produced by q_scan_test.py with method='pval').
    With --neighborhood-radius='multiple-big'/'multiple-small', the radius
    recorded per position is whichever radius had the smallest p-value there
    (the single best radius, not one p-value per radius); with a fixed
    radius, radius is constant across positions. Returns a DataFrame with
    columns aa_pos, radius, p_value, or None if the protein isn't in the file.
    """
    with h5py.File(h5_path, 'r') as fid:
        if protein not in fid:
            return None
        p_value = fid[protein][:, 0]
        aa_pos = fid[f'{protein}_aa_pos'][:].flatten()
        radius = fid[f'{protein}_radius'][:].flatten()
    return pd.DataFrame({'aa_pos': aa_pos.astype(int), 'radius': radius, 'p_value': p_value})


def report_pvalue_correlation(df_profile, pvalues_h5, value_col, series_label):
    """
    For every protein in df_profile, align its (aa_pos, radius) rows to the
    matching p-value in pvalues_h5 -- i.e. each position's value_col is taken
    at the SAME radius its p-value was computed at, since method='pval' with
    multiple radii only keeps one (best) radius per position -- and print the
    Spearman correlation between |value_col| and -log10(p_value) to stdout,
    one line per protein. Meant to be run by hand across different
    --shrink-k/--value-col/--norm choices to see which tracks significance
    best; no looping is done internally.
    """
    from scipy.stats import spearmanr
    for protein, df_p in df_profile.groupby('uniprot_id'):
        df_pvals = load_pvalues_h5(pvalues_h5, protein)
        if df_pvals is None:
            print(f"{protein} ({series_label}): not found in {pvalues_h5}")
            continue
        merged = df_p[['aa_pos', 'radius', value_col]].merge(df_pvals, on=['aa_pos', 'radius'], how='inner')
        merged = merged.dropna(subset=[value_col, 'p_value'])
        merged = merged[merged['p_value'] > 0]
        if len(merged) < 3:
            print(f"{protein} ({series_label}): too few matched positions (n={len(merged)}) for correlation")
            continue
        mag = merged[value_col].abs().to_numpy()
        neglogp = -np.log10(merged['p_value'].to_numpy())
        rho, pval = spearmanr(mag, neglogp)
        print(f"{protein} ({series_label}): Spearman(|{value_col}|, -log10(p)) = "
              f"{rho:.3f} (p={pval:.3g}, n={len(merged)})")


def plot_profiles_from_files(trait_tsv, clinvar_tsv, plot_file, nbhd_subset=None,
                              value_col='mean_betahat', n_perm=1000, annotate=True,
                              norm='zscore', abs_corr=False, trait_pvalues_h5=None,
                              clinvar_pvalues_h5=None,
                              trait_radius_specific=False, clinvar_radius_specific=False,
                              trait_best_radius=False, discovery_only=False,
                              trait_radius_fdr_template=None, clinvar_radius_fdr_template=None,
                              fdr_strong=0.05, fdr_weak=0.1):
    """
    Standalone replotting entry point: read the two tsvs already produced by
    --explore-nhbds-traits and generate the comparison PDF, optionally
    restricting to a subset of neighborhoods (uniprot_id, aa_pos, radius) and
    choosing which column to plot (e.g. 'mean_betahat' or
    'mean_betahat_shrunk'). Positions outside the subset are treated as NA,
    but the full protein sequence is still plotted. If value_col isn't
    present in the ClinVar tsv (e.g. a shrunk column that only exists for
    the trait), the ClinVar series falls back to 'mean_betahat'. Each plot
    title reports the Spearman rank correlation between the two series
    (pairwise-complete, NAs dropped from both), plus a circular-shift
    permutation p-value (set n_perm=0 to skip it). If annotate is True
    (default), a UniProt feature annotation track is drawn below each plot
    (requires network access; set annotate=False to skip). norm selects the
    normalization used for plotting ('zscore', 'minmax', or 'robust'). If
    abs_corr is True, the trait series is sign-flipped when its raw
    correlation with ClinVar is negative, since that sign is just a
    convention (see _plot_profiles docstring). If trait_pvalues_h5 and/or
    clinvar_pvalues_h5 are given (per-trait p_values.h5 files from
    q_scan_test.py with method='pval'), prints to stdout, per protein, the
    Spearman correlation between |value_col| and -log10(p_value) -- a way to
    check how well a given --shrink-k/--value-col/--norm choice tracks
    significance (see report_pvalue_correlation). trait_best_radius restricts
    each protein to a single, data-selected radius page for the trait (see
    _plot_profiles/assign_best_radius_for_protein); ClinVar is unaffected.
    """
    df_trait = pd.read_csv(trait_tsv, sep='\t')
    df_clinvar = pd.read_csv(clinvar_tsv, sep='\t')
    if value_col not in df_trait.columns:
        raise ValueError(f"--value-col '{value_col}' not found in {trait_tsv}; "
                          f"available columns: {list(df_trait.columns)}")
    if trait_pvalues_h5 is not None:
        report_pvalue_correlation(df_trait, trait_pvalues_h5, value_col, 'trait')
    if clinvar_pvalues_h5 is not None:
        clinvar_value_col = value_col if value_col in df_clinvar.columns else 'mean_betahat'
        report_pvalue_correlation(df_clinvar, clinvar_pvalues_h5, clinvar_value_col, 'ClinVar')
    if trait_radius_specific and trait_radius_fdr_template is None:
        raise ValueError("--trait-radius-specific requires --trait-radius-fdr-template.")
    if clinvar_radius_specific and clinvar_radius_fdr_template is None:
        raise ValueError("--clinvar-radius-specific requires --clinvar-radius-fdr-template.")
    if trait_best_radius and trait_radius_fdr_template is None:
        raise ValueError("--trait-best-radius requires --trait-radius-fdr-template.")
    _plot_profiles(df_trait, df_clinvar, plot_file, nbhd_subset=nbhd_subset,
                    value_col=value_col, n_perm=n_perm, annotate=annotate,
                    norm=norm, abs_corr=abs_corr,
                    trait_radius_specific=trait_radius_specific,
                    clinvar_radius_specific=clinvar_radius_specific,
                    trait_best_radius=trait_best_radius, discovery_only=discovery_only,
                    trait_radius_fdr_template=trait_radius_fdr_template,
                    clinvar_radius_fdr_template=clinvar_radius_fdr_template,
                    fdr_strong=fdr_strong, fdr_weak=fdr_weak)
    logger.info(f"Wrote profile comparison plot to {plot_file}")


def run_explore_nbhds_profile(
        fdr_results_file,
        trait_cluster_file,
        radii_arg,
        clinvar_file,
        rvas_data_to_map_template,
        beta_col,
        reference_dir,
        genome_build,
        pae_cutoff,
        output_file,
        clinvar_output_file,
        fdr_cutoff=None,
        shrink_k=5.0,
        clinvar_fdr_file=None,
):
    radii = parse_radii(radii_arg)
    df_best = select_best_trait_per_protein(fdr_results_file, trait_cluster_file, fdr_cutoff)
    logger.info(f"Selected best trait for {len(df_best)} proteins; radii={radii}")

    pdb_file_pos_guide = f'{reference_dir}/pdb_pae_file_pos_guide.tsv'
    pdb_dir = f'{reference_dir}/pdb_files/'
    pae_dir = f'{reference_dir}/pae_files/'

    logger.info(f"Mapping ClinVar/common variants from {clinvar_file}")
    df_clinvar_mapped = map_to_protein(
        clinvar_file, 'Variant ID', 'ac_case', 'ac_control', reference_dir,
        which_proteins='all', genome_build=genome_build,
    )
    df_clinvar_mapped = df_clinvar_mapped[df_clinvar_mapped.uniprot_id.isin(df_best['uniprot_id'])]

    trait_rows = []
    clinvar_rows = []

    for trait, group in df_best.groupby('trait'):
        raw_path = rvas_data_to_map_template.format(trait=trait)
        if not os.path.exists(raw_path):
            logger.error(f"{trait}: raw rvas-to-map file not found at {raw_path}; skipping "
                         f"{group['uniprot_id'].nunique()} protein(s).")
            continue

        logger.info(f"{trait}: mapping raw variants from {raw_path} for "
                    f"{group['uniprot_id'].nunique()} protein(s)")
        df_mapped_trait = map_to_protein_q(raw_path, beta_col, reference_dir, genome_build=genome_build)
        df_mapped_trait = df_mapped_trait[df_mapped_trait.uniprot_id.isin(group['uniprot_id'])]

        for _, r in group.iterrows():
            protein = r['uniprot_id']
            adj_by_radius = _compute_adjacency_by_radius(
                pdb_file_pos_guide, pdb_dir, pae_dir, protein, radii, pae_cutoff
            )
            if adj_by_radius is None:
                logger.warning(f"{protein}: no structure found; skipping.")
                continue

            for row in compute_betahat_profile(df_mapped_trait, protein, adj_by_radius, shrink_k=shrink_k):
                row.update({'trait': trait, 'uniprot_id': protein,
                            'cluster': r['cluster'], 'discovery_fdr': r['discovery_fdr'],
                            'discovery_aa_pos': r['discovery_aa_pos']})
                if 'gene_name' in r:
                    row['gene_name'] = r['gene_name']
                trait_rows.append(row)

            for row in compute_clinvar_profile(df_clinvar_mapped, protein, adj_by_radius):
                row.update({'trait': trait, 'uniprot_id': protein,
                            'cluster': r['cluster'], 'discovery_fdr': r['discovery_fdr'],
                            'discovery_aa_pos': r['discovery_aa_pos']})
                if 'gene_name' in r:
                    row['gene_name'] = r['gene_name']
                clinvar_rows.append(row)

    df_out = pd.DataFrame(trait_rows)
    df_clinvar_out = pd.DataFrame(clinvar_rows)

    # Significance markers for plotting: is_significant_discovery/
    # is_significant_other_trait on the trait tsv, is_significant_clinvar on
    # the ClinVar tsv. Computed here (not at plot time) so the tsvs are
    # self-contained and the plotting script needs no fdr-file access.
    if fdr_cutoff is not None:
        sig_by_protein = load_significant_neighborhoods(fdr_results_file, fdr_cutoff, df_best)
        disc_rows = [(uid, pos) for uid, (dset, _) in sig_by_protein.items() for pos in dset]
        other_rows = [(uid, pos) for uid, (_, oset) in sig_by_protein.items() for pos in oset]
        df_disc_sig = pd.DataFrame(disc_rows, columns=['uniprot_id', 'aa_pos'])
        df_disc_sig['is_significant_discovery'] = True
        df_other_sig = pd.DataFrame(other_rows, columns=['uniprot_id', 'aa_pos'])
        df_other_sig['is_significant_other_trait'] = True
        df_out = df_out.merge(df_disc_sig, on=['uniprot_id', 'aa_pos'], how='left')
        df_out = df_out.merge(df_other_sig, on=['uniprot_id', 'aa_pos'], how='left')
        df_out['is_significant_discovery'] = df_out['is_significant_discovery'].fillna(False)
        df_out['is_significant_other_trait'] = df_out['is_significant_other_trait'].fillna(False)
    else:
        logger.warning("fdr_cutoff is None; 'significant' is undefined without a cutoff, "
                        "skipping is_significant_discovery/is_significant_other_trait markers.")
        df_out['is_significant_discovery'] = False
        df_out['is_significant_other_trait'] = False

    if clinvar_fdr_file is not None and fdr_cutoff is not None:
        sig_clinvar_by_protein = load_significant_clinvar_neighborhoods(clinvar_fdr_file, fdr_cutoff)
        cv_rows = [(uid, pos) for uid, posset in sig_clinvar_by_protein.items() for pos in posset]
        df_cv_sig = pd.DataFrame(cv_rows, columns=['uniprot_id', 'aa_pos'])
        df_cv_sig['is_significant_clinvar'] = True
        df_clinvar_out = df_clinvar_out.merge(df_cv_sig, on=['uniprot_id', 'aa_pos'], how='left')
        df_clinvar_out['is_significant_clinvar'] = df_clinvar_out['is_significant_clinvar'].fillna(False)
    else:
        if clinvar_fdr_file is None:
            logger.info("--clinvar-fdr-file not given; skipping is_significant_clinvar marker.")
        df_clinvar_out['is_significant_clinvar'] = False

    col_order = ['trait', 'uniprot_id', 'aa_pos', 'n_betahat', 'mean_betahat', 'mean_betahat_shrunk',
                 'se_betahat', 'mean_betahat_outside', 'mean_betahat_diff', 'se_betahat_diff',
                 'mean_betahat_ratio', 'radius', 'cluster', 'discovery_fdr', 'discovery_aa_pos', 'gene_name']

    trait_col_order = col_order + ['is_significant_discovery', 'is_significant_other_trait']
    df_out = df_out[[c for c in trait_col_order if c in df_out.columns]]
    df_out.to_csv(output_file, sep='\t', index=False)
    logger.info(f"Wrote {len(df_out)} rows to {output_file}")

    clinvar_col_order = col_order + ['se_ratio_approx', 'nbhd_case', 'nbhd_control',
                                      'odds_ratio', 'or_ci_low', 'or_ci_high', 'is_significant_clinvar']
    df_clinvar_out = df_clinvar_out[[c for c in clinvar_col_order if c in df_clinvar_out.columns]]
    df_clinvar_out.to_csv(clinvar_output_file, sep='\t', index=False)
    logger.info(f"Wrote {len(df_clinvar_out)} rows to {clinvar_output_file}")

    return df_out, df_clinvar_out


def _main():
    import argparse
    parser = argparse.ArgumentParser(
        description='Standalone replot of --explore-nhbds-traits output, optionally '
                     'restricted to a subset of neighborhoods (aa_pos).'
    )
    parser.add_argument('--trait-tsv', required=True, help='trait profile tsv (--profile-output-file)')
    parser.add_argument('--clinvar-tsv', required=True, help='clinvar profile tsv (the _clinvar.tsv output)')
    parser.add_argument('--plot-file', required=True, help='output PDF path')
    parser.add_argument('--nbhd-subset', type=str, default=None,
                         help='path to a tab-delimited file with columns uniprot_id, '
                              'aa_pos, radius listing the neighborhoods to keep (one '
                              'row per radius page); all other neighborhoods are set '
                              'to NA, but the full sequence is still plotted. '
                              'Default: no filter.')
    parser.add_argument('--value-col', type=str, default='mean_betahat',
                         choices=['mean_betahat', 'mean_betahat_shrunk'],
                         help='which trait column to plot (and ClinVar, if present); '
                              'mean_betahat_shrunk is a shrinkage-toward-0 estimate '
                              'that down-weights low-n_betahat neighborhoods. '
                              'Default: mean_betahat.')
    parser.add_argument('--n-perm', type=int, default=1000,
                         help='number of circular-shift permutations for the Spearman '
                              'correlation p-value shown in each plot title (accounts '
                              'for spatial autocorrelation from overlapping '
                              'neighborhoods); set to 0 to skip and show only rho. '
                              'Default: 1000.')
    parser.add_argument('--no-annotate', action='store_true', default=False,
                         help='skip the UniProt feature annotation track (domains, '
                              'sites, motifs, etc.) drawn below each plot by default; '
                              'use this if you have no network access or want faster '
                              'plotting.')
    parser.add_argument('--norm', type=str, default=None,
                         choices=['zscore', 'minmax', 'robust', 'none'],
                         help='''
                         Normalization applied to the plotted series. 'zscore':
                         (x-mean)/sd. 'minmax': rescale to [-1, 1]. 'robust':
                         (x-median)/(1.4826*MAD), less sensitive to outlier
                         residues than zscore/minmax. 'none': no normalization
                         (only meaningful with --dual, where each panel already
                         has its own scale). Default: 'zscore' for the single
                         overlay plot (required to make the two series visually
                         comparable); 'none' for --dual (each panel stays in its
                         native units unless you pass --norm explicitly).
                         ''')
    parser.add_argument('--abs-corr', action='store_true', default=False,
                         help='''
                         If the raw Spearman correlation between the trait and
                         ClinVar series is negative, sign-flip the trait series
                         before plotting/normalizing (the sign is only a
                         convention of how the trait/ratio are coded). The title
                         then reports the resulting (positive) correlation and
                         notes the flip.
                         ''')
    parser.add_argument('--trait-pvalues-h5', type=str, default=None,
                         help='path to the discovery trait\'s per-trait p_values.h5 '
                              '(q_scan_test.py output, method=\'pval\'); if given, prints '
                              'to stdout, per protein, the Spearman correlation between '
                              '|--value-col| and -log10(p_value), matched on (aa_pos, '
                              'radius). Default: no report.')
    parser.add_argument('--clinvar-pvalues-h5', type=str, default=None,
                         help='same as --trait-pvalues-h5 but for the ClinVar scan; '
                              'reports the correlation for the ClinVar series. '
                              'Default: no report.')
    parser.add_argument('--dual', action='store_true', default=False,
                         help='plot the trait and ClinVar signals on two stacked '
                              'panels, with 95%% CIs (trait: value_col +/- '
                              '1.96*se_betahat; ClinVar: odds_ratio +/- its '
                              'Haldane-Anscombe 95%% CI), instead of the single '
                              'overlay plot. By default each panel keeps its own '
                              'native scale (ClinVar on a log y-axis); pass '
                              '--norm zscore/minmax/robust to rescale both panels '
                              'with that method instead (CI bounds and the OR=1 '
                              'reference line are transformed consistently). The '
                              'trait panel title still reports the Spearman rho '
                              'between value_col and odds_ratio (--n-perm still '
                              'applies to its permutation p-value). Ignores '
                              '--abs-corr/--*-pvalues-h5 (not applicable: no '
                              'sign-flipping or p-value report in this mode).')
    parser.add_argument('--q-diff-mean', action='store_true', default=False,
                         help='only with --dual: plot mean_betahat_diff (mean '
                              'betahat inside the neighborhood minus the mean '
                              'betahat of variants outside it) for the trait '
                              'panel, instead of --value-col, with its own '
                              'se_betahat_diff for the CI. Mutually exclusive with '
                              '--q-ratio-mean.')
    parser.add_argument('--q-ratio-mean', action='store_true', default=False,
                         help='only with --dual: plot mean_betahat_ratio (mean '
                              'betahat inside the neighborhood divided by the mean '
                              'betahat of variants outside it -- enrichment over the '
                              'protein baseline) for the trait panel, instead of '
                              '--value-col. Unlike mean_betahat/mean_betahat_shrunk, '
                              'this uses the UNshrunk mean (regularization does not '
                              'make sense for a ratio) and has no CI band (no '
                              'closed-form SE for a ratio of means). Mutually '
                              'exclusive with --q-diff-mean.')
    parser.add_argument('--trait-radius-specific', action='store_true', default=False,
                         help='mark significant trait neighborhoods using a '
                              'radius-specific FDR file (one per plotted radius, from '
                              'running the scan at that single fixed radius -- not '
                              '\'multiple-big\'/\'multiple-small\') instead of the '
                              'baked-in is_significant_discovery/'
                              'is_significant_other_trait columns (which reflect a '
                              'cross-radius combined FDR applied the same way to '
                              'every radius page). A filled marker means FDR<='
                              '--fdr-strong at that exact radius; a white-faced '
                              'marker means --fdr-strong<FDR<=--fdr-weak. Requires '
                              '--trait-radius-fdr-template. Independent of '
                              '--clinvar-radius-specific, so e.g. the trait panel can '
                              'use combined-radius significance while the ClinVar '
                              'panel uses per-radius significance, or vice versa.')
    parser.add_argument('--clinvar-radius-specific', action='store_true', default=False,
                         help='same as --trait-radius-specific but for the ClinVar '
                              'panel\'s is_significant_clinvar column; requires '
                              '--clinvar-radius-fdr-template. Independent of '
                              '--trait-radius-specific.')
    parser.add_argument('--trait-radius-fdr-template', type=str, default=None,
                         help='path template (with a {radius} placeholder, e.g. '
                              '\'results/radius_{radius}/fdr.tsv\') for the '
                              'single-radius trait FDR file used by '
                              '--trait-radius-specific (same schema as '
                              '--fdr-results-file: uniprot_id, cluster, aa_pos, '
                              'fdr, ...).')
    parser.add_argument('--clinvar-radius-fdr-template', type=str, default=None,
                         help='same as --trait-radius-fdr-template but for the '
                              'single-radius ClinVar FDR file used by '
                              '--clinvar-radius-specific (same schema as '
                              '--clinvar-fdr-file: uniprot_id, aa_pos, fdr, ...).')
    parser.add_argument('--trait-best-radius', action='store_true', default=False,
                         help='restrict each protein to a single radius page for the '
                              'trait: for its discovery trait, assign every '
                              'neighborhood (aa_pos) to whichever radius has the '
                              'lowest p-value there (regardless of FDR significance), '
                              'then plot only the radius with the most variants '
                              '(summed n_betahat) assigned to it. Uses the same '
                              '--trait-radius-fdr-template files as '
                              '--trait-radius-specific (which must have \'p_value\' '
                              'or \'n_a_tstat\' and \'n_betahat\' columns), and '
                              'requires it even if --trait-radius-specific is off. '
                              'Does not affect which radius is used for ClinVar '
                              'significance markers (--clinvar-radius-specific/'
                              'combined is independent); the ClinVar panel is simply '
                              'plotted at the same selected radius. Combine with '
                              '--discovery-only to also drop the "other trait" '
                              'diamond markers.')
    parser.add_argument('--discovery-only', action='store_true', default=False,
                         help='in the trait panel, only draw discovery-trait dot '
                              'markers -- suppress the "other trait" diamond markers '
                              'entirely (from either the radius-specific tiers or the '
                              'baked-in is_significant_other_trait column, whichever '
                              'is active). Independent of --trait-best-radius: can be '
                              'used with or without it.')
    parser.add_argument('--fdr-strong', type=float, default=0.05,
                         help='only with --trait-radius-specific/'
                              '--clinvar-radius-specific: FDR cutoff for a filled '
                              'significance marker. Default: 0.05.')
    parser.add_argument('--fdr-weak', type=float, default=0.1,
                         help='only with --trait-radius-specific/'
                              '--clinvar-radius-specific: FDR cutoff for a '
                              'white-faced ("weak") significance marker (must be '
                              '> --fdr-strong). Default: 0.1.')
    args = parser.parse_args()
    nbhd_subset = parse_nbhd_subset(args.nbhd_subset)
    if (args.q_diff_mean or args.q_ratio_mean) and not args.dual:
        raise ValueError("--q-diff-mean/--q-ratio-mean are only valid with --dual.")
    if args.q_diff_mean and args.q_ratio_mean:
        raise ValueError("--q-diff-mean and --q-ratio-mean are mutually exclusive.")
    if args.trait_radius_specific and args.trait_radius_fdr_template is None:
        raise ValueError("--trait-radius-specific requires --trait-radius-fdr-template.")
    if args.clinvar_radius_specific and args.clinvar_radius_fdr_template is None:
        raise ValueError("--clinvar-radius-specific requires --clinvar-radius-fdr-template.")
    if args.trait_best_radius and args.trait_radius_fdr_template is None:
        raise ValueError("--trait-best-radius requires --trait-radius-fdr-template.")
    if args.dual:
        norm = args.norm if args.norm is not None else 'none'
        plot_dual_profiles_from_files(args.trait_tsv, args.clinvar_tsv, args.plot_file,
                                       nbhd_subset=nbhd_subset, value_col=args.value_col,
                                       annotate=not args.no_annotate, norm=norm, n_perm=args.n_perm,
                                       q_diff_mean=args.q_diff_mean, q_ratio_mean=args.q_ratio_mean,
                                       trait_radius_specific=args.trait_radius_specific,
                                       clinvar_radius_specific=args.clinvar_radius_specific,
                                       trait_best_radius=args.trait_best_radius, discovery_only=args.discovery_only,
                                       trait_radius_fdr_template=args.trait_radius_fdr_template,
                                       clinvar_radius_fdr_template=args.clinvar_radius_fdr_template,
                                       fdr_strong=args.fdr_strong, fdr_weak=args.fdr_weak)
    else:
        norm = args.norm if args.norm is not None else 'zscore'
        if norm == 'none':
            raise ValueError("--norm none is only valid with --dual.")
        plot_profiles_from_files(args.trait_tsv, args.clinvar_tsv, args.plot_file,
                                  nbhd_subset=nbhd_subset, value_col=args.value_col, n_perm=args.n_perm,
                                  annotate=not args.no_annotate, norm=norm, abs_corr=args.abs_corr,
                                  trait_pvalues_h5=args.trait_pvalues_h5,
                                  clinvar_pvalues_h5=args.clinvar_pvalues_h5,
                                  trait_radius_specific=args.trait_radius_specific,
                                  clinvar_radius_specific=args.clinvar_radius_specific,
                                  trait_best_radius=args.trait_best_radius, discovery_only=args.discovery_only,
                                  trait_radius_fdr_template=args.trait_radius_fdr_template,
                                  clinvar_radius_fdr_template=args.clinvar_radius_fdr_template,
                                  fdr_strong=args.fdr_strong, fdr_weak=args.fdr_weak)


if __name__ == '__main__':
    _main()
