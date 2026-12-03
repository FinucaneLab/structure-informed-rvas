from __future__ import annotations

import hashlib
import os

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cmh import cmh_expected_variance, cmh_pvals_by_column, screen_and_exact_pvalues
from empirical_fdr import compute_fdr
from value_tracking import GeneSkipped, log_counts, record_skip, skip_reason, stats_fields
from scan_test import _without_out_of_structure
from logger_config import get_logger
from utils import (DEFAULT_MIN_ALLELES, DEFAULT_SCREEN_CHI2, draw_stratified_null_cases,
                   get_adjacency_matrix, exclusive_case_control, write_dataset)


logger = get_logger(__name__)


def _protein_seed(base_seed, uniprot_id):
    payload = f"{int(base_seed)}:{uniprot_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def _per_residue_counts(df_s, n_res):
    case = np.zeros(n_res, dtype=np.int64)
    control = np.zeros(n_res, dtype=np.int64)

    if len(df_s) == 0:
        return case, control

    agg = (
        df_s.groupby("aa_pos", as_index=False)[["ac_case", "ac_control"]]
        .sum()
    )
    pos = agg["aa_pos"].to_numpy(dtype=np.int64) - 1
    if np.any(pos < 0) or np.any(pos >= n_res):
        bad = agg.loc[(pos < 0) | (pos >= n_res), "aa_pos"].tolist()
        raise ValueError(f"Amino-acid positions outside structure bounds: {bad[:10]}")

    case[pos] = agg["ac_case"].to_numpy(dtype=np.int64)
    control[pos] = agg["ac_control"].to_numpy(dtype=np.int64)
    return case, control


def _build_cmh_inputs(df, adjacency_matrix, n_sims, stratum_col, seed):
    if stratum_col not in df.columns:
        raise KeyError(f"Missing stratum column '{stratum_col}'")
    if df[stratum_col].isna().any():
        raise ValueError(f"Missing values found in stratum column '{stratum_col}'")

    n_res = adjacency_matrix.shape[0]
    adj = csr_matrix(adjacency_matrix.astype(np.int8, copy=False))

    work = (
        df.groupby([stratum_col, "aa_pos"], as_index=False)[["ac_case", "ac_control"]]
        .sum()
    )
    work[stratum_col] = work[stratum_col].astype(str)
    strata = sorted(work[stratum_col].unique().tolist())
    if not strata:
        raise ValueError("No strata found")
    grouped = {s: g for s, g in work.groupby(stratum_col, sort=False)}

    k = len(strata)
    s_case_inside = np.zeros((n_res, n_sims + 1), dtype=np.int32)

    inside_totals_by_stratum = np.zeros((n_res, k), dtype=np.int32)
    inside_case_by_stratum = np.zeros((n_res, k), dtype=np.int32)
    case_totals = np.zeros(k, dtype=np.int64)
    stratum_totals = np.zeros(k, dtype=np.int64)

    total_inside_all = np.zeros(n_res, dtype=np.int64)
    original_case_all = np.zeros(n_res, dtype=np.int64)
    original_control_all = np.zeros(n_res, dtype=np.int64)

    rng = np.random.default_rng(seed)

    for j, stratum in enumerate(strata):
        case, control = _per_residue_counts(grouped[stratum], n_res)
        total = case + control
        n_total = int(total.sum())
        n_case = int(case.sum())

        if n_total == 0:
            continue

        case_totals[j] = n_case
        stratum_totals[j] = n_total
        original_case_all += case
        original_control_all += control

        inside_total = np.asarray(adj @ total).reshape(-1).astype(np.int64)
        inside_case_obs = np.asarray(adj @ case).reshape(-1).astype(np.int64)

        inside_totals_by_stratum[:, j] = inside_total.astype(np.int32)
        inside_case_by_stratum[:, j] = inside_case_obs.astype(np.int32)
        total_inside_all += inside_total
        s_case_inside[:, 0] += inside_case_obs.astype(np.int32)

        null_case_per_residue = draw_stratified_null_cases(
            total,
            n_case,
            n_sims,
            rng,
        )
        if n_sims > 0:
            inside_case_null = adj @ null_case_per_residue
            s_case_inside[:, 1:] += np.asarray(
                inside_case_null,
                dtype=np.int32,
            )

    observed_nbhd_case = s_case_inside[:, 0].astype(np.int64)
    observed_nbhd_control = total_inside_all - observed_nbhd_case

    expected_sum, variance_sum = cmh_expected_variance(
        inside_totals_by_stratum,
        case_totals,
        stratum_totals,
    )

    return {
        "strata": strata,
        "s_case_inside": s_case_inside,
        "expected_sum": expected_sum,
        "variance_sum": variance_sum,
        "inside_totals_by_stratum": inside_totals_by_stratum,
        "inside_case_by_stratum": inside_case_by_stratum,
        "case_totals": case_totals,
        "stratum_totals": stratum_totals,
        "observed_nbhd_case": observed_nbhd_case,
        "observed_nbhd_control": observed_nbhd_control,
        "original_case": original_case_all,
        "original_control": original_control_all,
    }


def compute_all_cmh_pvals(
    df,
    pdb_file_pos_guide,
    pdb_dir,
    pae_dir,
    uniprot_id,
    n_sims,
    stratum_col,
    radius=15.0,
    pae_cutoff=15.0,
    screen_chi2=DEFAULT_SCREEN_CHI2,
    seed=1,
    alternative="greater",
    exclusive=False,
):
    if isinstance(radius, str):
        raise NotImplementedError(
            "CMH currently supports one numeric neighborhood radius. "
            "Use --neighborhood-radius 15 for the default analysis."
        )

    adjacency_matrix = get_adjacency_matrix(
        pdb_file_pos_guide,
        pdb_dir,
        pae_dir,
        uniprot_id,
        radius,
        pae_cutoff,
    )
    if adjacency_matrix is None:
        raise FileNotFoundError(f"No usable adjacency matrix for {uniprot_id}")

    if exclusive:
        if alternative != "greater":
            raise ValueError("--exclusive-variants supports only --alternative greater")
        case, ctrl = exclusive_case_control(
            df, adjacency_matrix.shape[0], n_sims, _protein_seed(seed, uniprot_id),
            stratum_col=stratum_col)
        case_all, ctrl_all = case.sum(0), ctrl.sum(0)
        if case_all[:, 0].sum() == 0 or ctrl_all[:, 0].sum() == 0:
            raise GeneSkipped(
                f"{uniprot_id}: no case or no control alleles left after dropping variants seen in both",
                "no_alleles_after_exclusive_filter",
            )
        pval_matrix, cmh_stat_matrix, _, variance_obs = cmh_pvals_by_column(
            adjacency_matrix, case, ctrl)
        adj = csr_matrix(adjacency_matrix.astype(np.int8, copy=False))
        total_obs = (case + ctrl)[:, :, 0]
        cmh = {
            "observed_nbhd_case": np.asarray(adj @ case_all[:, 0]).ravel(),
            "observed_nbhd_control": np.asarray(adj @ ctrl_all[:, 0]).ravel(),
            "original_case": case_all[:, 0],
            "original_control": ctrl_all[:, 0],
            "variance_sum": variance_obs,
            # observed column only, per stratum
            "inside_case_by_stratum": np.asarray(adj @ case[:, :, 0].T),
            "inside_totals_by_stratum": np.asarray(adj @ total_obs.T),
            "case_totals": case[:, :, 0].sum(axis=1),
            "stratum_totals": total_obs.sum(axis=1),
        }
    else:
        cmh = _build_cmh_inputs(
            df=df,
            adjacency_matrix=adjacency_matrix,
            n_sims=n_sims,
            stratum_col=stratum_col,
            seed=_protein_seed(seed, uniprot_id),
        )
        pval_matrix, cmh_stat_matrix = screen_and_exact_pvalues(
            cmh,
            screen_chi2=screen_chi2,
            alternative=alternative,
        )

    pval_columns = ["p_value"] + [f"null_pval_{i}" for i in range(n_sims)]
    df_pvals = pd.DataFrame(pval_matrix, columns=pval_columns)
    df_pvals["nbhd_case"] = cmh["observed_nbhd_case"]
    df_pvals["nbhd_control"] = cmh["observed_nbhd_control"]
    df_pvals["radius"] = float(radius)
    df_pvals["original_case"] = cmh["original_case"]
    df_pvals["original_control"] = cmh["original_control"]
    df_pvals["cmh_chisq"] = cmh_stat_matrix[:, 0]
    df_pvals["cmh_variance"] = cmh["variance_sum"]

    columns = [
        "nbhd_case",
        "nbhd_control",
        "radius",
        "original_case",
        "original_control",
        "cmh_chisq",
        "cmh_variance",
    ] + pval_columns
    out = df_pvals[columns]
    # Written by write_cmh_pvals, so a CI can be computed after the FDR step.
    out.attrs["strata_counts"] = {
        "cmh_inside_case": np.asarray(cmh["inside_case_by_stratum"], dtype=np.int64),
        "cmh_inside_total": np.asarray(cmh["inside_totals_by_stratum"], dtype=np.int64),
        "cmh_case_totals": np.asarray(cmh["case_totals"], dtype=np.int64),
        "cmh_stratum_totals": np.asarray(cmh["stratum_totals"], dtype=np.int64),
    }
    return out, adjacency_matrix


def write_cmh_pvals(results_dir, uniprot_id, df_pvals, pval_file):
    path = os.path.join(results_dir, pval_file)
    with h5py.File(path, "a") as fid:
        null_cols = [c for c in df_pvals.columns if c.startswith("null_pval_")]
        write_dataset(fid, uniprot_id, df_pvals[["p_value"]])
        write_dataset(fid, f"{uniprot_id}_null_pval", df_pvals[null_cols])
        write_dataset(
            fid,
            f"{uniprot_id}_nbhd",
            df_pvals[["nbhd_case", "nbhd_control"]],
        )
        write_dataset(fid, f"{uniprot_id}_radius", df_pvals[["radius"]])
        write_dataset(
            fid,
            f"{uniprot_id}_original",
            df_pvals[["original_case", "original_control"]],
        )
        write_dataset(fid, f"{uniprot_id}_cmh_chisq", df_pvals[["cmh_chisq"]])
        write_dataset(fid, f"{uniprot_id}_cmh_variance", df_pvals[["cmh_variance"]])
        for name, values in df_pvals.attrs.get("strata_counts", {}).items():
            write_dataset(fid, f"{uniprot_id}_{name}", values)


def _filter_proteins(df_rvas, df_fdr_filter=None, min_alleles=DEFAULT_MIN_ALLELES):
    """Applied inclusively, matching scan_test._filter_proteins_by_allele_count."""
    grouped = df_rvas.groupby("uniprot_id")[["ac_case", "ac_control"]].sum()
    keep = grouped[
        (grouped["ac_case"] >= min_alleles)
        & (grouped["ac_control"] >= min_alleles)
    ].index.to_numpy()
    log_counts(
        f"Proteins with >= {min_alleles} case and control alleles",
        df_rvas[df_rvas["uniprot_id"].isin(keep)],
    )

    if df_fdr_filter is not None:
        keep = np.intersect1d(
            keep,
            df_fdr_filter["uniprot_id"].unique(),
        )
        log_counts(
            "Restrict to --df-filter proteins",
            df_rvas[df_rvas["uniprot_id"].isin(keep)],
        )
    return keep.tolist()


def _remove_neighborhood(df, adjacency_matrix, positions, uniprot_id):
    out = df.copy()
    for center in map(int, positions.split(",")):
        if center < 1 or center > adjacency_matrix.shape[0]:
            raise ValueError(
                f"Neighborhood center {center} is outside {uniprot_id} structure bounds"
            )
        logger.info(f"Removing neighborhood of position {center} for {uniprot_id}")
        nbhd = set(np.where(adjacency_matrix[center - 1] == 1)[0] + 1)
        out = out[~out["aa_pos"].isin(nbhd)].copy()
    return out.reset_index(drop=True)


def scan_test_cmh(
    df_rvas,
    reference_dir,
    radius,
    pae_cutoff,
    results_dir,
    n_sims,
    no_fdr,
    fdr_only,
    fdr_cutoff,
    df_fdr_filter,
    ignore_ac,
    fdr_file,
    pval_file,
    conditioning,
    stratum_col,
    screen_chi2=DEFAULT_SCREEN_CHI2,
    seed=1,
    alternative="greater",
    min_alleles=DEFAULT_MIN_ALLELES,
    stats=None,
    exclusive=False,
    gene_file=None,
    or_ci_level=None,
):
    # `or_ci_level`: if set, the FDR file gains odds_ratio, or_ci_low and or_ci_high
    # (stratified) for neighborhoods below fdr_cutoff. See odds_ratio.
    # `stats`: optional dict filled with why genes were skipped (see value_tracking).
    # `gene_file`: optional name for the gene-level p-value table (the within-gene
    # FWER), written alongside fdr_file. See gene_pvalues.
    stats = {} if stats is None else stats
    if fdr_only:
        df_results = compute_fdr(
            results_dir,
            fdr_cutoff,
            df_fdr_filter,
            reference_dir,
            pval_file,
            gene_file=gene_file,
            or_ci_level=or_ci_level,
        )
        df_results.to_csv(
            os.path.join(results_dir, fdr_file),
            sep="\t",
            index=False,
        )
        return

    if ignore_ac:
        raise ValueError(
            "--ignore-ac is not supported with --test-method cmh because a variant "
            "can occur in multiple strata and therefore has no unique stratum after "
            "collapsing to one presence/absence observation."
        )
    if isinstance(radius, str):
        raise ValueError(
            "--test-method cmh currently requires one numeric --neighborhood-radius"
        )
    if df_rvas is None:
        raise ValueError("CMH scan requires mapped RVAS data")

    required = {"uniprot_id", "aa_pos", "ac_case", "ac_control", stratum_col}
    missing = required.difference(df_rvas.columns)
    if missing:
        raise KeyError(f"Missing required CMH columns: {sorted(missing)}")

    os.makedirs(results_dir, exist_ok=True)
    pdb_file_pos_guide = os.path.join(reference_dir, "pdb_pae_file_pos_guide.tsv")
    pdb_dir = os.path.join(reference_dir, "pdb_files")
    pae_dir = os.path.join(reference_dir, "pae_files")

    uniprot_ids = _filter_proteins(df_rvas, df_fdr_filter, min_alleles)
    logger.info(
        f"Selected {len(uniprot_ids)} proteins for stratified CMH analysis"
    )

    scanned = []
    # Residues --remove-nbhd dropped, per gene, as (uniprot_id, None, positions) so the
    # scan's out-of-structure helper can subtract them from the counts.
    conditioned_out = []
    for i, uniprot_id in enumerate(uniprot_ids, start=1):
        logger.info(
            f"CMH processing {uniprot_id} (protein {i} out of {len(uniprot_ids)})"
        )
        try:
            df = df_rvas[df_rvas["uniprot_id"] == uniprot_id].copy()

            # Keyed by gene. This used to take the raw --remove-nbhd string and apply
            # it inside the loop over EVERY protein it scanned: with --pre-mapped-rvas,
            # --uniprot-id does not restrict df_rvas, so conditioning one gene on one
            # position silently removed those residues from all of them.
            entry = conditioning.get(uniprot_id) if conditioning else None
            if entry:
                adjacency_matrix = get_adjacency_matrix(
                    pdb_file_pos_guide,
                    pdb_dir,
                    pae_dir,
                    uniprot_id,
                    radius,
                    pae_cutoff,
                )
                if adjacency_matrix is None:
                    raise FileNotFoundError(
                        f"No usable adjacency matrix for {uniprot_id}"
                    )
                # Variants are DROPPED here rather than masked. The CMH statistic has
                # no mutational-opportunity term, so nothing has to stay aligned with
                # the counts, and this path builds its own per-residue matrices from df
                # afterwards. The default scan masks instead, because its per-residue
                # arrays are positional.
                positions_before = set(df["aa_pos"])
                df = _remove_neighborhood(
                    df,
                    adjacency_matrix,
                    ','.join(str(int(c[0]) if isinstance(c, (tuple, list)) else int(c))
                             for c in entry),
                    uniprot_id,
                )
                removed = positions_before - set(df["aa_pos"])
                if removed:
                    conditioned_out.append((uniprot_id, None, sorted(removed)))

            # NOTE: unlike the default scan, this path does not drop variants whose
            # aa_pos falls outside the structure. get_stratified_case_ac_matrix
            # raises ValueError on them, the handler below catches it, and the whole
            # protein is skipped -- where the default scan truncates it and names it
            # in the end-of-run summary. Same input, two behaviours, chosen by
            # --test-method. Worth unifying; not done here because the stratified
            # null builds its own per-residue matrices.
            if (df["ac_case"].sum() < min_alleles) or (df["ac_control"].sum() < min_alleles):
                logger.warning(
                    f"{uniprot_id}: There must be at least {min_alleles} case and "
                    f"{min_alleles} control alleles. Skipping."
                )
                record_skip(stats, "too_few_alleles_after_conditioning", uniprot_id)
                continue

            df_pvals, _ = compute_all_cmh_pvals(
                df=df,
                pdb_file_pos_guide=pdb_file_pos_guide,
                pdb_dir=pdb_dir,
                pae_dir=pae_dir,
                uniprot_id=uniprot_id,
                n_sims=n_sims,
                stratum_col=stratum_col,
                radius=radius,
                pae_cutoff=pae_cutoff,
                screen_chi2=screen_chi2,
                seed=seed,
                alternative=alternative,
                exclusive=exclusive,
            )
            write_cmh_pvals(
                results_dir,
                uniprot_id,
                df_pvals,
                pval_file,
            )
            scanned.append(uniprot_id)

        except FileNotFoundError as exc:
            logger.error(f"{uniprot_id}: Required file not found - {exc}")
            record_skip(stats, skip_reason(exc), uniprot_id)
        except (KeyError, ValueError, FloatingPointError) as exc:
            logger.error(f"{uniprot_id}: Invalid CMH input - {exc}")
            record_skip(stats, skip_reason(exc), uniprot_id)
        except MemoryError as exc:
            logger.error(f"{uniprot_id}: Insufficient memory - {exc}")
            record_skip(stats, skip_reason(exc), uniprot_id)
        except Exception as exc:
            logger.exception(f"{uniprot_id}: Unexpected CMH error - {exc}")
            record_skip(stats, skip_reason(exc), uniprot_id)

    # Whole residues are dropped by conditioning, so removing those positions from
    # the full table reproduces exactly what was scanned.
    df_full = df_rvas[df_rvas["uniprot_id"].isin(scanned)]
    df_scanned = _without_out_of_structure(
        df_full, [c for c in conditioned_out if c[0] in set(scanned)])
    extra = stats_fields(stats, scanned)
    if len(df_scanned) < len(df_full):
        extra["variants_conditioned_out"] = len(df_full) - len(df_scanned)
    log_counts("Scanned (skipped genes and --remove-nbhd variants removed)", df_scanned,
               **extra)

    if not no_fdr:
        fdr_filter = df_fdr_filter
        if fdr_filter is None:
            fdr_filter = pd.DataFrame({"uniprot_id": uniprot_ids})
        df_results = compute_fdr(
            results_dir,
            fdr_cutoff,
            fdr_filter,
            reference_dir,
            pval_file,
            gene_file=gene_file,
            or_ci_level=or_ci_level,
        )
        df_results.to_csv(
            os.path.join(results_dir, fdr_file),
            sep="\t",
            index=False,
        )
        log_counts(
            "Neighborhoods tested (FDR/FWER pool)",
            df_scanned[df_scanned["uniprot_id"].isin(df_results["uniprot_id"])],
            n_nbhds=len(df_results),
        )
