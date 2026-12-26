"""Clustered display-error counts under DISPLAY_PROTOCOL.md."""

import statistics

import numpy as np
from display_values import FORMATS
from measure import checksum, require


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["row"], []).append(row)
    n = len(groups)
    picks = np.random.default_rng(93002).integers(0, n, (2500, n))

    def total(pred):
        return np.array([sum(int(pred(r)) for r in items) for items in groups.values()])

    def ratio(pred, denom):
        counts = total(pred)
        require(np.all(counts <= denom))
        num = int(counts.sum())
        den = int(denom.sum())
        draws = denom[picks].sum(1)
        take = draws > 0
        ranges = None
        if np.any(take):
            rates = counts[picks].sum(1)[take] / draws[take]
            ranges = np.quantile(rates, [0.025, 0.975]).tolist()
        return {
            "n": num,
            "denominator": den,
            "rate": num / den if den else None,
            "row_bootstrap_95": ranges,
            "included_draws": int(take.sum()),
        }

    continuous = total(lambda r: r["continuous"])
    cents = total(lambda r: r["cent"])
    require(np.all(cents <= continuous))
    good = [r for r in rows if r["continuous"]]
    result = {
        "base_rows": n,
        "queries": len(rows),
        "outside_bounds": sum(r["outside"] for r in rows),
        "rows_with_answer": int((continuous > 0).sum()),
        "continuous": len(good),
        "empty": len(rows) - len(good),
        "two_place": int(cents.sum()),
        "continuous_only": len(good) - int(cents.sum()),
        "native_grid_scores": sum(r["cent_checks"] for r in rows),
        "native_boundary_scores": sum(r["oracle_points"] for r in rows),
        "answer_digest": checksum([r["answers"] for r in rows]),
    }
    formats = {}
    for fmt in FORMATS:
        records = [r["formats"][fmt] for r in good]
        formats[fmt] = {
            "invalid": ratio(
                lambda r: r["continuous"] and not r["formats"][fmt]["valid"], continuous
            ),
            "changed": sum(not m["coordinate_equal"] for m in records),
            "outside": sum(not m["in_bounds"] for m in records),
            "missed_target": sum(not m["threshold_met"] for m in records),
            "valid_but_changed": sum(
                m["valid"] and not m["coordinate_equal"] for m in records
            ),
            "double_round_changed": sum(m["double_round_changed"] for m in records),
            "mean_chars": statistics.fmean(m["chars"] for m in records)
            if records
            else None,
        }
    result["formats"] = formats
    result["fixed_two_restored"] = ratio(
        lambda r: r["cent"] and not r["formats"]["fixed2"]["valid"], continuous
    )
    result["two_probe_missed"] = ratio(lambda r: r["cent"] and not r["adjacent"], cents)
    result["two_probe_wrong_nearest"] = ratio(
        lambda r: r["cent"] and not r["adjacent_exact"], cents
    )
    result["two_probe_abstentions_with_no_cent_answer"] = sum(
        r["continuous"] and not r["cent"] and not r["adjacent"] for r in rows
    )
    return result


def decision(results):
    all_scores = [r["scores"] for r in results.values()]
    qualifying = [s for s in all_scores if s["rows_with_answer"] >= 40]
    sig = sum(s["formats"]["sig6"]["invalid"]["rate"] >= 0.1 for s in qualifying)
    fixed = sum(s["fixed_two_restored"]["rate"] >= 0.1 for s in qualifying)
    adj = sum((s["two_probe_wrong_nearest"]["rate"] or 0) >= 0.05 for s in qualifying)
    return {
        "qualifying_domains": len(qualifying),
        "sig6_domains": sig,
        "sig6_risk": sig >= 2,
        "fixed2_domains": fixed,
        "fixed2_restoration": fixed >= 2,
        "two_probe_domains": adj,
        "material_beyond_two_probes": adj >= 2,
        "roundtrip_all": {
            fmt: all(
                s["formats"][fmt]["changed"] == s["formats"][fmt]["invalid"]["n"] == 0
                for s in all_scores
            )
            for fmt in FORMATS
        },
    }
