"""
Effect-size CIs on highlighted results (--or-ci-level): scan, annotation test, CMH,
mutation-rate.
"""
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, fisher_exact, nchypergeom_fisher, poisson

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from annotation_test_permutation import (   # noqa: E402
    summarize_annotation_test,
    test_protein_annotations as run_protein_annotations,
    test_protein_annotations_cmh as run_protein_annotations_cmh,
    test_protein_annotations_mu as run_protein_annotations_mu,
)
from empirical_fdr import compute_fdr       # noqa: E402
from odds_ratio import (                    # noqa: E402
    add_obs_exp_ci, add_odds_ratio_ci, binomial_obs_exp_ci, exact_or_ci, obs_exp_columns,
    poisson_obs_exp_ci, stratified_exact_or_ci, validate_ci_level,
)
from utils import write_dataset             # noqa: E402


def test_matches_fisher_and_brackets_estimate():
    a, b, n_case, n_ctrl = 12, 3, 40, 60
    odds, lo, hi = exact_or_ci(a, b, n_case, n_ctrl)
    sample_or, _ = fisher_exact([[a, b], [n_case - a, n_ctrl - b]])
    assert lo < odds < hi
    # conditional MLE is close to, not equal to, the sample OR
    assert odds == pytest.approx(sample_or, rel=0.15)


def test_zero_cell_is_defined():
    odds, lo, hi = exact_or_ci(5, 0, 30, 30)
    assert np.isinf(odds) and 0.5 < lo < 2 and np.isinf(hi)


def test_higher_level_widens():
    _, lo95, hi95 = exact_or_ci(12, 3, 40, 60, 0.95)
    _, lo99, hi99 = exact_or_ci(12, 3, 40, 60, 0.99)
    assert lo99 < lo95 and hi99 > hi95


def test_untestable_table_is_nan():
    assert all(np.isnan(exact_or_ci(0, 0, 10, 10)))
    assert all(np.isnan(exact_or_ci(11, 1, 10, 10)))   # negative cell


def test_only_selected_rows_filled():
    df = pd.DataFrame({'fdr': [0.01, 0.5], 'nbhd_case': [12, 12], 'nbhd_control': [3, 3],
                       'n_case_total': [40.0, 40.0], 'n_control_total': [60.0, 60.0]})
    out = add_odds_ratio_ci(df, 0.05)
    assert out.loc[0, ['odds_ratio', 'or_ci_low', 'or_ci_high']].notna().all()
    assert out.loc[1, ['odds_ratio', 'or_ci_low', 'or_ci_high']].isna().all()


def test_missing_totals_leave_nan(caplog):
    df = pd.DataFrame({'uniprot_id': ['P1', 'P2'], 'fdr': [0.01, 0.01], 'nbhd_case': [12, 12],
                       'nbhd_control': [3, 3], 'n_case_total': [np.nan, 100.0],
                       'n_control_total': [np.nan, 200.0]})
    out = add_odds_ratio_ci(df, 0.05)
    assert np.isnan(out.loc[0, 'odds_ratio']) and np.isfinite(out.loc[1, 'odds_ratio'])
    assert 'No allele totals recorded for 1 proteins' in caplog.text


@pytest.mark.parametrize('bad', [-0.1, 1.0, 1.5])
def test_level_validation(bad):
    with pytest.raises(ValueError):
        validate_ci_level(bad)


def _write_pval_file(path, with_original=True):
    """One 6-residue protein: residues 1-2 enriched in cases."""
    rng = np.random.default_rng(0)
    n_sims = 20
    case = np.array([10, 8, 1, 0, 1, 0])
    ctrl = np.array([1, 1, 5, 6, 4, 5])
    nbhd = np.column_stack([case, ctrl])
    pvals = np.array([[1e-6], [1e-5], [0.6], [0.9], [0.7], [0.95]])
    with h5py.File(path, 'w') as fid:
        write_dataset(fid, 'P1', pvals)
        write_dataset(fid, 'P1_null_pval', rng.uniform(0.01, 1, (6, n_sims)))
        write_dataset(fid, 'P1_nbhd', nbhd)
        write_dataset(fid, 'P1_radius', np.full((6, 1), 15.0))
        if with_original:
            write_dataset(fid, 'P1_original', np.column_stack([case, ctrl]))


@pytest.fixture
def ref_dir(tmp_path):
    d = tmp_path / 'ref'
    d.mkdir()
    pd.DataFrame({'uniprot_id': ['P1'], 'gene_name': ['G1']}).to_csv(
        d / 'protein_sequence_guide.tsv', sep='\t', index=False)
    return str(d)


def test_compute_fdr_adds_columns_with_gene_totals(tmp_path, ref_dir):
    _write_pval_file(tmp_path / 'p.h5')
    res = compute_fdr(str(tmp_path), 0.5, None, ref_dir, 'p.h5', or_ci_level=0.9)
    hit = res[res.fdr < 0.5]
    assert len(hit) and hit[['odds_ratio', 'or_ci_low', 'or_ci_high']].notna().all().all()
    assert res[res.fdr >= 0.5][['odds_ratio']].isna().all().all()
    # margins are the gene allele totals (case 20, control 22), not sums of _nbhd
    row = hit.iloc[0]
    exp_or, exp_lo, exp_hi = exact_or_ci(int(row.nbhd_case), int(row.nbhd_control), 20, 22, 0.9)
    assert (row.odds_ratio, row.or_ci_low, row.or_ci_high) == pytest.approx((exp_or, exp_lo, exp_hi))


def test_off_by_default_in_compute_fdr(tmp_path, ref_dir):
    _write_pval_file(tmp_path / 'p.h5')
    res = compute_fdr(str(tmp_path), 0.5, None, ref_dir, 'p.h5')
    assert 'odds_ratio' not in res.columns


def test_file_without_original_gives_nan(tmp_path, ref_dir):
    _write_pval_file(tmp_path / 'p.h5', with_original=False)
    res = compute_fdr(str(tmp_path), 0.5, None, ref_dir, 'p.h5', or_ci_level=0.95)
    assert res['odds_ratio'].isna().all()


# ---------------------------------------------------------------------------
# Mutation-rate intervals
# ---------------------------------------------------------------------------


def test_poisson_ci_is_the_exact_interval():
    est, lo, hi = poisson_obs_exp_ci([7], [3.0], 0.95)
    assert est[0] == pytest.approx(7 / 3)
    # at the limits the tail probabilities are alpha/2
    assert poisson.sf(6, lo[0] * 3.0) == pytest.approx(0.025, abs=1e-6)
    assert poisson.cdf(7, hi[0] * 3.0) == pytest.approx(0.025, abs=1e-6)


def test_poisson_zero_count_and_zero_expected():
    est, lo, hi = poisson_obs_exp_ci([0, 2], [2.0, 0.0])
    assert est[0] == 0 and lo[0] == 0 and hi[0] > 0
    assert np.isnan([est[1], lo[1], hi[1]]).all()


def test_binomial_ci_is_the_exact_interval():
    x, n, p0 = 6, 20, 0.1
    est, lo, hi = binomial_obs_exp_ci([x], [n], [n * p0], 0.95)
    assert est[0] == pytest.approx(3.0)
    assert binom.sf(x - 1, n, lo[0] * p0) == pytest.approx(0.025, abs=1e-6)
    assert binom.cdf(x, n, hi[0] * p0) == pytest.approx(0.025, abs=1e-6)


def test_binomial_edges():
    _, lo, hi = binomial_obs_exp_ci([0], [10], [1.0])
    assert lo[0] == 0 and hi[0] > 0
    _, lo, hi = binomial_obs_exp_ci([10], [10], [1.0])        # x == n: upper bound is p = 1
    assert hi[0] == pytest.approx(10.0) and lo[0] > 0
    assert np.isnan(binomial_obs_exp_ci([0], [0], [0.0])[1]).all()


def test_poisson_and_binomial_coverage():
    rng = np.random.default_rng(1)
    mean, n, p0 = 4.0, 40, 0.1
    x = rng.poisson(mean, 4000)
    _, lo, hi = poisson_obs_exp_ci(x, np.full(4000, mean))
    assert 0.94 < np.mean((lo <= 1) & (1 <= hi)) < 0.99         # exact => conservative
    x = rng.binomial(n, p0, 4000)
    _, lo, hi = binomial_obs_exp_ci(x, np.full(4000, n), np.full(4000, n * p0))
    assert 0.94 < np.mean((lo <= 1) & (1 <= hi)) < 0.99


def test_add_obs_exp_ci_only_selected_rows():
    df = pd.DataFrame({'fdr': [0.01, 0.5], 'nbhd_case': [9, 9], 'nbhd_expected': [3.0, 3.0],
                       'n_case_total': [30.0, 30.0]})
    for test in ('poisson', 'binomial'):
        out = add_obs_exp_ci(df.copy(), 0.05, 0.95, test)
        cols = obs_exp_columns(test)
        assert out.loc[0, cols].notna().all() and out.loc[1, cols].isna().all()


def _write_mu_file(path):
    rng = np.random.default_rng(0)
    n_sims = 20
    x = np.array([9, 6, 0, 1, 0, 0])
    exp = np.array([3.0, 3.0, 2.0, 2.0, 2.0, 2.0])
    with h5py.File(path, 'w') as fid:
        for group in ('poisson', 'binomial'):
            node = fid.require_group(group)
            write_dataset(node, 'P1', np.array([[1e-4], [1e-3], [0.8], [0.7], [0.9], [0.95]]))
            write_dataset(node, 'P1_null_pval', rng.uniform(0.01, 1, (6, n_sims)))
            write_dataset(node, 'P1_nbhd', np.column_stack([x, exp]))
            write_dataset(node, 'P1_radius', np.full((6, 1), 15.0))
            write_dataset(node, 'P1_original', np.column_stack([x, np.full(6, 0.01)]))


def test_mutation_rate_scan_columns(tmp_path, ref_dir):
    from mutation_rate_test import _compute_both_fdrs
    _write_mu_file(tmp_path / 'mu.h5')
    res = _compute_both_fdrs(str(tmp_path), 0.5, None, ref_dir, 'mu.h5', or_ci_level=0.95)
    for t in ('poisson', 'binomial'):
        sel = res[f'fdr_{t}'] < 0.5
        assert sel.any()
        cols = [f'obs_exp_raw_{t}', f'obs_exp_{t}_ci_low', f'obs_exp_{t}_ci_high']
        assert res.loc[sel, cols].notna().all().all()
        assert res.loc[~sel, cols].isna().all().all()
    top = res.sort_values('p_poisson').iloc[0]                 # x = 9, expected 3
    assert top.obs_exp_raw_poisson == pytest.approx(3.0)
    assert top.obs_exp_poisson_ci_low < 3.0 < top.obs_exp_poisson_ci_high
    off = _compute_both_fdrs(str(tmp_path), 0.5, None, ref_dir, 'mu.h5')
    assert not any('ci_low' in c for c in off.columns)


# ---------------------------------------------------------------------------
# Annotation test
# ---------------------------------------------------------------------------


def _annotation_frames(alternative='greater'):
    oa = pd.DataFrame({'aa_pos': [1, 2, 3, 4, 5, 6, 7, 8], 'ac_case': [8, 6, 1, 1, 0, 1, 1, 0],
                       'ac_control': [0, 1, 4, 4, 5, 1, 1, 4]})
    lab = np.zeros((3, 8), dtype=bool)
    lab[0, :2] = True       # case-enriched
    lab[1, 2:5] = True      # control-enriched
    lab[2, 5:7] = True      # null-ish
    meta = {0: ('case',), 1: ('ctrl',), 2: ('mid',)}
    return run_protein_annotations('P1', oa, lab, meta, 8, 30, alternative=alternative), oa


@pytest.mark.parametrize('alternative', ['greater', 'two-sided'])
def test_annotation_odds_ratio_is_never_a_placeholder(alternative):
    res, oa = _annotation_frames(alternative)
    inside = {0: [1, 2], 1: [3, 4, 5], 2: [6, 7]}
    n_case, n_ctrl = oa.ac_case.sum(), oa.ac_control.sum()
    for i, pos in inside.items():
        sel = oa.aa_pos.isin(pos)
        a, b = oa.ac_case[sel].sum(), oa.ac_control[sel].sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            expected = a * (n_ctrl - b) / ((n_case - a) * b)
        got = res.odds_ratio[i]
        assert got == pytest.approx(expected) or (np.isnan(got) and np.isnan(expected))
    assert (res.n_case_total == n_case).all() and (res.n_control_total == n_ctrl).all()


def test_annotation_summary_adds_ci_for_highlighted_only():
    res, oa = _annotation_frames()
    with tempfile.TemporaryDirectory() as d:
        out = summarize_annotation_test([res], 30, Path(d), or_ci_level=0.95, fdr_cutoff=0.5)
        off = summarize_annotation_test([res], 30, Path(d))
    assert 'or_ci_low' not in off.columns and 'or_cond_mle' not in off.columns
    sel = out.global_fdr < 0.5
    assert sel.any() and (~sel).any()
    new = ['or_cond_mle', 'or_ci_low', 'or_ci_high']
    assert out.loc[sel, new].notna().all().all()
    assert out.loc[~sel, new].isna().all().all()
    # the interval is built around the conditional MLE, so it always brackets it
    assert ((out.or_ci_low[sel] <= out.or_cond_mle[sel]) & (out.or_cond_mle[sel] <= out.or_ci_high[sel])).all()
    # the sample odds ratio is untouched and still reported on every row
    assert out.odds_ratio.notna().sum() > sel.sum()
    ref, _ = _annotation_frames()
    pd.testing.assert_series_equal(out.sort_values('annotation_id').odds_ratio.reset_index(drop=True),
                                   ref.sort_values('annotation_id').odds_ratio.reset_index(drop=True))


def test_annotation_mu_summary_adds_both_intervals():
    rng = np.random.default_rng(0)
    n_res = 60
    m = rng.uniform(0.01, 0.1, n_res)
    lookup = {'P': (np.arange(1, n_res + 1), m, np.ones(n_res), np.ones(n_res))}
    labels = np.zeros((3, n_res), dtype=int)
    for i, s in enumerate((0, 20, 40)):
        labels[i, s:s + 10] = 1
    x = rng.poisson(5 * m)
    x[:10] += 6                                         # first annotation enriched
    rv = pd.DataFrame({'uniprot_id': 'P', 'aa_pos': np.flatnonzero(x) + 1, 'ac_case': x[x > 0]})
    res = run_protein_annotations_mu('P', rv, labels, {i: ('A', str(i)) for i in range(3)},
                                     n_res, 30, 5.0, lookup, seed=1)
    with tempfile.TemporaryDirectory() as d:
        out = summarize_annotation_test([res], 30, Path(d), or_ci_level=0.9, fdr_cutoff=1.01)
    for t in ('poisson', 'binomial'):
        lo, hi, est = out[f'obs_exp_{t}_ci_low'], out[f'obs_exp_{t}_ci_high'], out[f'obs_exp_{t}']
        assert lo.notna().all() and ((lo <= est) & (est <= hi)).all()


# ---------------------------------------------------------------------------
# CMH (stratified)
# ---------------------------------------------------------------------------


def test_one_stratum_equals_the_plain_exact_ci():
    a, b, n_case, n_ctrl = 12, 3, 40, 60
    plain = exact_or_ci(a, b, n_case, n_ctrl, 0.95)
    strat = stratified_exact_or_ci([a], [a + b], [n_case], [n_case + n_ctrl], 0.95)
    assert strat == pytest.approx(plain, rel=1e-6)


def _brute_tail(psi, tables, s_obs, upper):
    """P(S >= s_obs) or P(S <= s_obs) by convolving scipy's noncentral pmfs."""
    dist = np.ones(1)
    lo_total = 0
    for a, m, A, n in tables:
        lo, hi = max(0, m + A - n), min(m, A)
        pmf = nchypergeom_fisher.pmf(np.arange(lo, hi + 1), n, A, m, psi)
        dist = np.convolve(dist, pmf)
        lo_total += lo
    idx = s_obs - lo_total
    return dist[idx:].sum() if upper else dist[:idx + 1].sum()


def test_two_strata_limits_hit_the_tail_probabilities():
    # (inside case, inside total, case total, stratum total)
    tables = [(6, 9, 20, 60), (4, 7, 15, 40)]
    est, lo, hi = stratified_exact_or_ci(*map(list, zip(*tables)), level=0.9)
    s_obs = sum(t[0] for t in tables)
    assert lo < est < hi
    assert _brute_tail(lo, tables, s_obs, upper=True) == pytest.approx(0.05, abs=1e-6)
    assert _brute_tail(hi, tables, s_obs, upper=False) == pytest.approx(0.05, abs=1e-6)
    mean = sum(nchypergeom_fisher.mean(n, A, m, est) for _, m, A, n in tables)
    assert mean == pytest.approx(s_obs, abs=1e-6)


def test_stratified_zero_control_hit_has_finite_lower_bound():
    # every inside allele is a case, in both strata: the Mantel-Haenszel interval is undefined here
    est, lo, hi = stratified_exact_or_ci([5, 4], [5, 4], [20, 15], [60, 40], 0.95)
    assert np.isinf(est) and np.isinf(hi) and 1 < lo < 100


def test_stratified_ignores_uninformative_strata_and_handles_none():
    base = stratified_exact_or_ci([6], [9], [20], [60])
    with_empty = stratified_exact_or_ci([6, 0], [9, 0], [20, 5], [60, 5])   # second stratum: nothing inside
    assert with_empty == pytest.approx(base, rel=1e-6)
    assert np.isnan(stratified_exact_or_ci([0], [0], [5], [10])).all()


def test_stratified_skips_a_stratum_with_no_alleles():
    # e.g. a stratum zeroed out by --exclusive-variants: it must not NaN the whole CI
    base = stratified_exact_or_ci([7], [10], [100], [300])
    assert np.isfinite(base).all()
    assert stratified_exact_or_ci([7, 0], [10, 0], [100, 0], [300, 0]) == pytest.approx(base, rel=1e-6)
    assert stratified_exact_or_ci([0, 7], [0, 10], [0, 100], [0, 300]) == pytest.approx(base, rel=1e-6)
    # an empty stratum that still claims inside or case alleles is inconsistent: NaN
    assert np.isnan(stratified_exact_or_ci([7, 0], [10, 1], [100, 0], [300, 0])).all()
    assert np.isnan(stratified_exact_or_ci([7, 0], [10, 0], [100, 1], [300, 0])).all()


def _line_adjacency(n=8):
    return (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= 1).astype(int)


def _cmh_rvas():
    rows = []
    rng = np.random.default_rng(3)
    for stratum, p_case in (('A', 0.3), ('B', 0.6)):
        for pos in range(1, 9):
            enriched = pos <= 3
            case = rng.binomial(10, 0.8 if enriched else p_case * 0.4)
            ctrl = rng.binomial(10, 0.1 if enriched else (1 - p_case) * 0.4)
            rows.append(dict(uniprot_id='P1', stratum=stratum, aa_pos=pos, ac_case=case, ac_control=ctrl))
    return pd.DataFrame(rows)


def test_cmh_scan_end_to_end(tmp_path, ref_dir, monkeypatch):
    import scan_test_cmh
    monkeypatch.setattr(scan_test_cmh, 'get_adjacency_matrix', lambda *a, **k: _line_adjacency())
    df = _cmh_rvas()
    out, _ = scan_test_cmh.compute_all_cmh_pvals(df, None, None, None, 'P1', 30, 'stratum', seed=1)
    scan_test_cmh.write_cmh_pvals(str(tmp_path), 'P1', out, 'p.h5')
    res = compute_fdr(str(tmp_path), 0.5, None, ref_dir, 'p.h5', or_ci_level=0.95)
    sel = res.fdr < 0.5
    assert sel.any() and (~sel).any()
    cols = ['odds_ratio', 'or_ci_low', 'or_ci_high']
    assert res.loc[sel, cols].notna().all().all() and res.loc[~sel, cols].isna().all().all()
    # recompute one row by hand from the data
    row = res[sel].iloc[0]
    inside = df[(df.aa_pos - row.aa_pos).abs() <= 1]
    a, m, A, n = [], [], [], []
    for s, g in df.groupby('stratum'):
        gi = inside[inside.stratum == s]
        a.append(gi.ac_case.sum()); m.append(gi.ac_case.sum() + gi.ac_control.sum())
        A.append(g.ac_case.sum()); n.append(g.ac_case.sum() + g.ac_control.sum())
    assert (row.odds_ratio, row.or_ci_low, row.or_ci_high) == pytest.approx(
        stratified_exact_or_ci(a, m, A, n, 0.95), rel=1e-6)
    off = compute_fdr(str(tmp_path), 0.5, None, ref_dir, 'p.h5')
    assert 'odds_ratio' not in off.columns


def test_cmh_scan_file_without_strata_counts_gives_nan(tmp_path, ref_dir, monkeypatch):
    import scan_test_cmh
    monkeypatch.setattr(scan_test_cmh, 'get_adjacency_matrix', lambda *a, **k: _line_adjacency())
    out, _ = scan_test_cmh.compute_all_cmh_pvals(_cmh_rvas(), None, None, None, 'P1', 30, 'stratum', seed=1)
    out.attrs.clear()                         # what an older run would have written
    scan_test_cmh.write_cmh_pvals(str(tmp_path), 'P1', out, 'p.h5')
    res = compute_fdr(str(tmp_path), 0.5, None, ref_dir, 'p.h5', or_ci_level=0.95)
    assert res['odds_ratio'].isna().all()


def test_cmh_scan_exclusive_stores_strata_counts(tmp_path, monkeypatch):
    import scan_test_cmh
    monkeypatch.setattr(scan_test_cmh, 'get_adjacency_matrix', lambda *a, **k: _line_adjacency())
    df = _cmh_rvas().assign(aa_alt='A')
    odd = df.aa_pos % 2 == 1
    df.loc[odd, 'ac_control'] = 0                      # case-only variants at odd positions,
    df.loc[~odd, 'ac_case'] = 0                        # control-only at even ones
    out, _ = scan_test_cmh.compute_all_cmh_pvals(df, None, None, None, 'P1', 20, 'stratum',
                                                 seed=1, exclusive=True)
    sc = out.attrs['strata_counts']
    assert sc['cmh_inside_case'].shape == (8, 2) and sc['cmh_case_totals'].shape == (2,)
    assert (sc['cmh_inside_case'] <= sc['cmh_inside_total']).all()


def test_cmh_annotation_summary(tmp_path):
    df = _cmh_rvas()
    labels = np.zeros((2, 8), dtype=bool)
    labels[0, :3] = True
    labels[1, 5:] = True
    res = run_protein_annotations_cmh('P1', df, labels, {0: ('a',), 1: ('b',)}, 30, 'stratum')
    out = summarize_annotation_test([res], 30, tmp_path, or_ci_level=0.9, fdr_cutoff=1.01)
    assert not any(c.startswith('strata_') for c in out.columns)        # bookkeeping is dropped
    assert out[['or_cond_mle', 'or_ci_low', 'or_ci_high']].notna().all().all()
    assert ((out.or_ci_low <= out.or_cond_mle) & (out.or_cond_mle <= out.or_ci_high)).all()
    # recompute the first row by hand
    row = out[out.annotation_id == 'a'].iloc[0]
    inside = df[df.aa_pos <= 3]
    a = [inside[inside.stratum == s].ac_case.sum() for s in 'AB']
    m = [inside[inside.stratum == s][['ac_case', 'ac_control']].to_numpy().sum() for s in 'AB']
    A = [df[df.stratum == s].ac_case.sum() for s in 'AB']
    n = [df[df.stratum == s][['ac_case', 'ac_control']].to_numpy().sum() for s in 'AB']
    assert (row.or_cond_mle, row.or_ci_low, row.or_ci_high) == pytest.approx(
        stratified_exact_or_ci(a, m, A, n, 0.9), rel=1e-6)
    off = summarize_annotation_test([res], 30, tmp_path)
    assert 'or_cond_mle' not in off.columns and not any(c.startswith('strata_') for c in off.columns)


def test_cmh_annotation_summary_with_shards_predating_strata(tmp_path, caplog):
    # A resumed run mixes old shards (no strata_* columns) with new ones: the old
    # proteins' CIs are NaN with a warning, instead of crashing after all the permutations.
    df = _cmh_rvas()
    labels = np.zeros((2, 8), dtype=bool)
    labels[0, :3] = True
    labels[1, 5:] = True
    new = run_protein_annotations_cmh('P1', df, labels, {0: ('a',), 1: ('b',)}, 30, 'stratum')
    old = new.assign(uniprot_id='P2').drop(columns=[c for c in new.columns if c.startswith('strata_')])
    out = summarize_annotation_test([new, old], 30, tmp_path, or_ci_level=0.9, fdr_cutoff=1.01)
    ci = ['or_cond_mle', 'or_ci_low', 'or_ci_high']
    assert out.loc[out.uniprot_id == 'P1', ci].notna().all().all()
    assert out.loc[out.uniprot_id == 'P2', ci].isna().all().all()
    assert not any(c.startswith('strata_') for c in out.columns)
    assert 'predate' in caplog.text


def test_stratified_root_outside_search_range_is_0_or_inf(monkeypatch):
    # With the search narrowed to psi in [e**-1, e], an odds ratio of ~4.9 (CI 1.09 to 30)
    # has its estimate and upper limit beyond the range: inf, not a brentq crash.
    import odds_ratio
    monkeypatch.setattr(odds_ratio, '_LOG_PSI_LIMIT', 1.0)
    est, lo, hi = stratified_exact_or_ci([7], [10], [100], [300])
    assert est == np.inf and hi == np.inf and lo == pytest.approx(1.0918, rel=1e-3)
    # the protective mirror image: estimate and lower limit fall below the range
    est, lo, hi = stratified_exact_or_ci([3], [10], [200], [300])
    assert est == 0.0 and lo == 0.0 and hi == pytest.approx(1 / 1.0918, rel=1e-3)
