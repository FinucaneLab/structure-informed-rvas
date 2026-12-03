"""
Effect-size confidence intervals for highlighted results (--or-ci-level).

Only rows below the FDR cutoff get an interval; every other row is NaN rather than a
placeholder. All intervals are exact, so they stay defined with the small and zero counts
typical of rare variants:

  * case/control: conditional MLE of the odds ratio with its exact conditional CI
    (scipy.stats.contingency.odds_ratio), the model the Fisher p-value is built on;
  * CMH: the same for one common odds ratio across strata (stratified_exact_or_ci). A
    Mantel-Haenszel interval is undefined for a hit with no control alleles inside;
  * mutation-rate: exact Poisson / binomial CIs on observed/expected.

The intervals are conditional on the result having been selected as extreme among many
overlapping candidates and are not adjusted for that scan: estimates are biased upward and
intervals anti-conservative, and a CI excluding 1 need not agree with the FDR.
"""

import os

import h5py
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import beta, chi2
from scipy.stats.contingency import odds_ratio

from logger_config import get_logger

logger = get_logger(__name__)

OR_COLUMNS = ['odds_ratio', 'or_ci_low', 'or_ci_high']
CMH_STRATA_DATASETS = ('cmh_inside_case', 'cmh_inside_total', 'cmh_case_totals', 'cmh_stratum_totals')
_LOG_PSI_LIMIT = 60.0   # odds ratios from e**-60 to e**60; beyond that the answer is 0 or inf


def validate_ci_level(level):
    """0 switches the intervals off; otherwise the level must lie in (0, 1)."""
    if not (0 <= level < 1):
        raise ValueError(f'--or-ci-level must be in [0, 1) (0 disables it), got {level}')


def obs_exp_columns(test):
    """Output columns of the mutation-rate scan's observed/expected CI for one test."""
    return [f'obs_exp_raw_{test}', f'obs_exp_{test}_ci_low', f'obs_exp_{test}_ci_high']


def _fill_rows(df, fdr_col, fdr_cutoff, columns, row_values, what):
    """
    Create `columns` as NaN, then for every row with df[fdr_col] < fdr_cutoff set them to
    row_values(i) (a tuple, or None to leave that row NaN).
    """
    for col in columns:
        df[col] = np.nan
    selected = np.flatnonzero((df[fdr_col] < fdr_cutoff).to_numpy())
    cols = [df.columns.get_loc(c) for c in columns]
    done = 0
    for i in selected:
        values = row_values(i)
        if values is not None:
            df.iloc[i, cols] = values
            done += 1
    if len(selected):
        logger.info(f'{what}: CIs computed for {done} of {len(selected)} rows below FDR {fdr_cutoff}')
    return df


def exact_or_ci(a, b, n_case, n_control, level=0.95):
    """
    (odds ratio, ci_low, ci_high) for the table inside: a case, b control; outside:
    n_case - a, n_control - b. NaN when the table is not testable (an empty margin or a
    negative cell).
    """
    c, d = n_case - a, n_control - b
    if min(a, b, c, d) < 0 or (a + b) == 0 or (c + d) == 0 or n_case == 0 or n_control == 0:
        return np.nan, np.nan, np.nan
    res = odds_ratio([[a, b], [c, d]], kind='conditional')
    ci = res.confidence_interval(confidence_level=level)
    return float(res.statistic), float(ci.low), float(ci.high)


def add_odds_ratio_ci(df, fdr_cutoff, level=0.95, *, fdr_col='fdr', case_col='nbhd_case',
                      control_col='nbhd_control', estimate_col='odds_ratio'):
    """
    Fill estimate_col (the conditional MLE), or_ci_low and or_ci_high for rows below the
    cutoff. The inside counts come from case_col/control_col and the margins from the
    per-gene n_case_total/n_control_total, which are what the p-value used. The annotation
    test passes estimate_col='or_cond_mle' because its `odds_ratio` is the sample odds
    ratio, reported for every row. A row whose totals are NaN (a p-value file without the
    `_original` dataset, or annotation shards from before the totals were recorded) stays
    NaN, with a warning.
    """
    a, b = df[case_col].to_numpy(), df[control_col].to_numpy()
    n_case, n_ctrl = df['n_case_total'].to_numpy(), df['n_control_total'].to_numpy()
    uid = df['uniprot_id'].to_numpy() if 'uniprot_id' in df.columns else None
    missing = set()

    def row(i):
        if not np.isfinite([n_case[i], n_ctrl[i]]).all():   # no totals recorded for this gene
            missing.add(uid[i] if uid is not None else i)
            return None
        return exact_or_ci(int(a[i]), int(b[i]), int(n_case[i]), int(n_ctrl[i]), level)

    df = _fill_rows(df, fdr_col, fdr_cutoff, [estimate_col, 'or_ci_low', 'or_ci_high'], row,
                    f'Odds ratio ({level:.0%})')
    if missing:
        logger.warning(f'No allele totals recorded for {len(missing)} proteins (their results '
                       'predate odds ratio CIs); their CIs are NaN. Re-run them to get them.')
    return df


def poisson_obs_exp_ci(x, expected, level=0.95):
    """
    Exact (Garwood) CI for observed/expected, x ~ Poisson(expected). Returns
    (x / expected, low, high); NaN where expected <= 0. `expected` is treated as known, so
    under the mutation-rate null the uncertainty in lambda_hat is not propagated.
    """
    x = np.asarray(x, dtype=float)
    e = np.where(np.asarray(expected, dtype=float) > 0, expected, np.nan)
    alpha = 1 - level
    with np.errstate(invalid='ignore'):
        low = np.where(x > 0, chi2.ppf(alpha / 2, 2 * x) / 2, 0.0) / e
        high = chi2.ppf(1 - alpha / 2, 2 * x + 2) / 2 / e
    return x / e, low, high


def binomial_obs_exp_ci(x, n, expected, level=0.95):
    """
    Exact (Clopper-Pearson) CI for observed/expected, x ~ Binomial(n, p0) with
    expected = n * p0 (the within-gene test; n is the gene's de novo total). Returns
    (x / expected, low, high); NaN where n or expected <= 0.
    """
    x = np.asarray(x, dtype=float)
    n = np.asarray(n, dtype=float)
    ok = (n > 0) & (np.asarray(expected, dtype=float) > 0)
    n_, e = np.where(ok, n, np.nan), np.where(ok, expected, np.nan)
    alpha = 1 - level
    with np.errstate(invalid='ignore'):
        p_low = np.where(x > 0, beta.ppf(alpha / 2, x, n_ - x + 1), 0.0)
        p_high = np.where(x < n_, beta.ppf(1 - alpha / 2, x + 1, n_ - x), 1.0)
        scale = n_ / e   # p / p0
    return x / e, p_low * scale, p_high * scale


def _obs_exp_ci(test, x, expected, n, level):
    if test == 'poisson':
        return poisson_obs_exp_ci(x, expected, level)
    if test == 'binomial':
        return binomial_obs_exp_ci(x, n, expected, level)
    raise ValueError(f"test must be 'poisson' or 'binomial', got {test!r}")


def add_obs_exp_ci(df, fdr_cutoff, level, test):
    """
    Mutation-rate scan, one test's frame: fill obs_exp_columns(test) -- x / expected
    without the +1 regularization of `obs_exp`, and its exact CI -- for rows with
    fdr < cutoff. The binomial test also needs the gene total n_case_total.
    """
    for col in obs_exp_columns(test):
        df[col] = np.nan
    sel = (df['fdr'] < fdr_cutoff).to_numpy()
    if sel.any():
        n = df.loc[sel, 'n_case_total'].to_numpy() if test == 'binomial' else None
        values = _obs_exp_ci(test, df.loc[sel, 'nbhd_case'].to_numpy(),
                             df.loc[sel, 'nbhd_expected'].to_numpy(), n, level)
        for col, v in zip(obs_exp_columns(test), values):
            df.loc[sel, col] = v
    return df


def add_annotation_obs_exp_ci(df, fdr_cutoff, level=0.95):
    """
    Mutation-rate annotation test, with both tests merged onto one row: fill
    obs_exp_{test}_ci_low/high for rows with global_fdr < cutoff.
    """
    sel = (df['global_fdr'] < fdr_cutoff).to_numpy()
    for test in ('poisson', 'binomial'):
        low, high = f'obs_exp_{test}_ci_low', f'obs_exp_{test}_ci_high'
        df[low] = df[high] = np.nan
        if sel.any():
            _, df.loc[sel, low], df.loc[sel, high] = _obs_exp_ci(
                test, df.loc[sel, 'n_case_in'].to_numpy(),
                df.loc[sel, f'expected_{test}'].to_numpy(),
                df.loc[sel, 'n_denovo_gene'].to_numpy(), level)
    return df


def stratified_exact_or_ci(inside_case, inside_total, case_total, stratum_total, level=0.95):
    """
    (odds ratio, ci_low, ci_high) for one odds ratio common to all strata.

    Per stratum the inputs are the inside alleles that are cases, all inside alleles, all
    case alleles and all alleles. Given those margins each stratum's inside-case count is
    Fisher noncentral hypergeometric in the shared odds ratio psi, so their sum S is a
    convolution. The estimate solves E[S] = s_obs; the limits solve P(S >= s_obs) = alpha/2
    and P(S <= s_obs) = alpha/2. With one stratum this equals exact_or_ci. When s_obs sits
    on an edge of its support the estimate is 0 or inf and the interval one-sided. Strata
    whose inside count cannot vary are ignored; NaN if none can.
    """
    strata, s_obs = [], 0   # per informative stratum: (offsets 0..hi-lo, log weights)
    for ak, mk, Ak, nk in zip(*(np.asarray(v, dtype=np.int64).tolist()
                                for v in (inside_case, inside_total, case_total, stratum_total))):
        # an empty stratum (nk == 0) passes and is skipped below as uninformative, e.g. a
        # stratum zeroed out by --exclusive-variants; inconsistent counts still give NaN
        if nk < 0 or mk < 0 or Ak < 0 or mk > nk or Ak > nk or not (0 <= ak <= min(mk, Ak)):
            return np.nan, np.nan, np.nan
        lo, hi = max(0, mk + Ak - nk), min(mk, Ak)
        if lo == hi:
            continue
        x = np.arange(lo, hi + 1)
        # P(x) is proportional to C(A, x) C(n - A, m - x) psi**x
        logw = (gammaln(Ak + 1) - gammaln(x + 1) - gammaln(Ak - x + 1)
                + gammaln(nk - Ak + 1) - gammaln(mk - x + 1) - gammaln(nk - Ak - mk + x + 1))
        strata.append((x - lo, logw))
        s_obs += ak - lo
    if not strata:
        return np.nan, np.nan, np.nan
    s_max = sum(len(offsets) - 1 for offsets, _ in strata)

    def stratum_pmfs(log_psi):
        for offsets, logw in strata:
            z = logw + offsets * log_psi
            w = np.exp(z - z.max())
            yield offsets, w / w.sum()

    def pmf(log_psi):
        out = np.ones(1)
        for _, w in stratum_pmfs(log_psi):
            out = np.convolve(out, w)
        return out

    def solve(f):
        # f is monotone in log psi (rising for the estimate and lower limit, falling for
        # the upper). A root beyond the search range means the answer is effectively 0 or
        # inf (extreme counts): report that rather than crash the run, which would happen
        # only after all of its permutations.
        lo_val, hi_val = f(-_LOG_PSI_LIMIT), f(_LOG_PSI_LIMIT)
        if not (np.isfinite(lo_val) and np.isfinite(hi_val)) or lo_val == hi_val:
            return np.nan
        if lo_val * hi_val > 0:
            root_below = (lo_val > 0) == (hi_val > lo_val)
            return 0.0 if root_below else np.inf
        return float(np.exp(brentq(f, -_LOG_PSI_LIMIT, _LOG_PSI_LIMIT, xtol=1e-10)))

    alpha = 1 - level
    if s_obs == 0:
        est, low = 0.0, 0.0
    else:
        est = (solve(lambda t: sum((o * w).sum() for o, w in stratum_pmfs(t)) - s_obs)
               if s_obs < s_max else np.inf)
        low = solve(lambda t: pmf(t)[s_obs:].sum() - alpha / 2)
    high = np.inf if s_obs == s_max else solve(lambda t: pmf(t)[:s_obs + 1].sum() - alpha / 2)
    return est, low, high


def add_stratified_or_ci_from_strings(df, fdr_cutoff, level=0.95, *, fdr_col='global_fdr',
                                      estimate_col='or_cond_mle'):
    """
    CMH annotation test: fill estimate_col, or_ci_low and or_ci_high for rows below the
    cutoff. Each row carries its per-stratum counts as comma-joined strings:
    strata_inside_case and strata_inside_total (this annotation), strata_case_total and
    strata_total (the protein's margins). A row without them (NaN, from a resumed run whose
    older shards predate the strata columns) stays NaN, with a warning.
    """
    cols = ('strata_inside_case', 'strata_inside_total', 'strata_case_total', 'strata_total')
    missing = set()

    def row(i):
        r = df.iloc[i]
        if not all(isinstance(r[c], str) for c in cols):
            missing.add(r['uniprot_id'] if 'uniprot_id' in df.columns else i)
            return None
        return stratified_exact_or_ci(*([int(v) for v in r[c].split(',')] for c in cols), level)

    df = _fill_rows(df, fdr_col, fdr_cutoff, [estimate_col, 'or_ci_low', 'or_ci_high'], row,
                    f'Stratified odds ratio ({level:.0%})')
    if missing:
        logger.warning(f'No per-stratum counts for {len(missing)} proteins (their shards predate '
                       'odds ratio CIs); their CIs are NaN. Re-run them in a fresh results dir '
                       'to get them.')
    return df


def add_cmh_or_ci(df, results_dir, pval_file, fdr_cutoff, level=0.95):
    """
    CMH scan: fill odds_ratio, or_ci_low and or_ci_high for FDR-table rows below the
    cutoff, reading the per-stratum counts back from the p-value file for the selected
    proteins only. A protein whose file predates those datasets stays NaN, with a warning.
    """
    pos = df['aa_pos'].to_numpy()
    uid = df['uniprot_id'].to_numpy()
    cache, missing = {}, set()
    with h5py.File(os.path.join(results_dir, pval_file), 'r') as fid:
        def row(i):
            u = uid[i]
            if u not in cache:
                keys = [f'{u}_{name}' for name in CMH_STRATA_DATASETS]
                cache[u] = tuple(fid[k][:] for k in keys) if all(k in fid for k in keys) else None
            if cache[u] is None:
                missing.add(u)
                return None
            inside_case, inside_total, case_totals, stratum_totals = cache[u]
            r = int(pos[i]) - 1
            return stratified_exact_or_ci(inside_case[r], inside_total[r], case_totals, stratum_totals, level)

        df = _fill_rows(df, 'fdr', fdr_cutoff, OR_COLUMNS, row, f'CMH odds ratio ({level:.0%})')
    if missing:
        logger.warning(f'No per-stratum counts stored for {len(missing)} proteins (p-value file '
                       'predates odds ratio CIs); their CIs are NaN. Re-run the scan to get them.')
    return df
