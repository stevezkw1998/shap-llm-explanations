"""Reconstruct class-1 attributions and compare them with frozen FIFA text and scores.

Full-match grammars cover only three fixed output formats. A separate
optional scorer accepts an analyst's span judgments for the free-form pilot.
"""

import collections
import csv
import hashlib
import itertools
import json
import math
import random
import re

import numpy as np
import pandas as pd
import yaml
from measure import require, save
from oracle import native_points
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn_native import Prepared


def reconstruct(p):
    f = (
        pd.read_csv(p / "data/datasets/fifa.csv")
        .drop(columns=["Date"])
        .rename(columns={"Man of the Match": "y"})
    )
    # Reimplement documented data transform, no execution of original code.
    for c in list(f):
        if f[c].isna().mean() >= 0.5:
            f.drop(columns=[c], inplace=True)
        elif f[c].dtype in (np.float64, np.int64):
            f[c] = f[c].fillna(f[c].median())
        else:
            f[c] = f[c].fillna(f[c].mode().iloc[0] if len(f[c].mode()) else "Unknown")
    copy = f.copy()
    enc = {}
    for col in ["Team", "Opponent", "Round", "PSO", "y"]:
        le = LabelEncoder().fit(f[col].astype(str))
        enc[col] = le.classes_.tolist()
        f[col] = le.transform(f[col].astype(str))
    X = f.drop(columns="y")
    Y = f.y
    tv, te, ytv, yte = train_test_split(X, Y, test_size=30 / len(X), random_state=42)
    xt, xv, yt, yv = train_test_split(tv, ytv, test_size=0.25, random_state=42)
    hp = yaml.safe_load((p / "config.yaml").read_text())["FIXED_HP"]["fifa"]
    rf = RandomForestClassifier(random_state=42, class_weight="balanced", **hp).fit(
        np.vstack([xt, xv]), np.concatenate([yt, yv])
    )
    gold = pd.read_csv(p / "data/SHAP_results/fifa_shap_values.csv", index_col=0)
    sample = pd.read_csv(p / "data/SHAP_results/fifa_test_sample.csv")
    assert (
        gold.columns.tolist() == X.columns.tolist()
        and gold.index.is_unique
        and len(gold) == 30
    )
    x = X.loc[gold.index]
    pred = rf.predict(x.to_numpy())
    probs = rf.predict_proba(x.to_numpy())[:, 1]

    def expect(tree, node, row, known):
        feat = tree.feature[node]
        if feat < 0:
            val = tree.value[node, 0]
            return float(val[1] / val.sum())
        left, right = tree.children_left[node], tree.children_right[node]
        if feat in known:
            return expect(
                tree, left if row[feat] <= tree.threshold[node] else right, row, known
            )
        a, b = tree.weighted_n_node_samples[[left, right]]
        return (
            a * expect(tree, left, row, known) + b * expect(tree, right, row, known)
        ) / (a + b)

    def exact(row):
        accum = np.zeros(len(row))
        bases = []
        end = []
        for estimator in rf.estimators_:
            t = estimator.tree_
            a = sorted(set(t.feature) - {-2})
            n = len(a)
            require(n <= 6, "Exact coalition check is limited to small trees")
            vals = {
                frozenset(c): expect(t, 0, row, frozenset(c))
                for k in range(n + 1)
                for c in itertools.combinations(a, k)
            }
            bases.append(vals[frozenset()])
            end.append(vals[frozenset(a)])
            for i in a:
                for s, v in vals.items():
                    if i in s:
                        continue
                    coef = (
                        math.factorial(len(s))
                        * math.factorial(n - len(s) - 1)
                        / math.factorial(n)
                    )
                    accum[i] += coef * (vals[s | {i}] - v)
        return np.mean(bases), np.mean(end), accum / len(rf.estimators_)

    exacts = [exact(z) for z in x.to_numpy(dtype=np.float32)]
    s = np.array([z[2] for z in exacts])
    bases = np.array([z[0] for z in exacts])
    ends = np.array([z[1] for z in exacts])
    raw_s = copy.loc[gold.index].drop(columns=["y"]).reset_index(drop=True)
    equal = (raw_s.astype(str) == sample.drop(columns=["predicted_y"]).astype(str)).all(
        axis=1
    )
    matches = [
        sample.iloc[i].predicted_y
        == (
            "Predicted to get a Man of the Match award"
            if a == 1
            else "Predicted not to get a Man of the Match award"
        )
        for i, a in enumerate(pred)
    ]

    require(enc["y"] == ["No", "Yes"])
    require(set(x.index) == set(te.index) and equal.all() and all(matches))
    require(np.all(s.round(4) == gold.values))
    full = float(np.max(abs(ends - probs)))
    residual = float(np.max(abs(bases + s.sum(1) - probs)))
    require(max(full, residual) < 1e-12)
    report = dict(
        n=len(X),
        train=len(xt),
        validation=len(xv),
        test=len(te),
        heldout_row_matches=len(set(x.index) & set(te.index)),
        native_class_match=int(sum(matches)),
        raw_test_sample_exact_matches=int(equal.sum()),
        source_shap_exact_rounded_rows=int(
            np.all(s.round(4) == gold.values, axis=1).sum()
        ),
        shap_max_abs_diff=float(np.max(np.abs(s - gold.values))),
        native_full_coalition_max_residual=full,
        native_base_plus_shap_max_residual=residual,
    )
    return rf, tv, x, gold, report


def profile(rf, tv, x, gold):
    """Use every numerical column, including correlated integer counts.

    Only the mathematical model is edited. A slice is marked flat if every
    native probability exactly equals the score at the original coordinate.
    """
    support = [np.unique(tv[c].to_numpy(dtype=np.float32)) for c in tv.columns]
    bounds = tv.agg(["min", "max"]).to_numpy(dtype=np.float32)
    rows = x.to_numpy(dtype=np.float32)
    base = rf.predict_proba(rows)[:, 1]
    pm = Prepared(rf)
    stats = collections.Counter()
    max_error = 0.0
    for i, row in enumerate(rows):
        for j, name in enumerate(x.columns):
            if name in {"Team", "Opponent", "Round", "PSO"}:
                continue
            lo, hi = bounds[:, j]
            values, p = native_points(rf, row, j, lo, hi)
            cuts, levels = pm.compile(row, j)
            fast = levels[np.searchsorted(cuts, values, side="right")]
            max_error = max(max_error, float(np.max(abs(fast - p))))
            flat = bool(np.all(p == base[i]))
            nonzero = bool(gold.iloc[i, j] != 0)
            inside = bool(lo <= row[j] <= hi)
            seen = support[j]
            mod = np.tile(row, (len(seen), 1))
            mod[:, j] = seen
            direct = rf.predict_proba(mod)[:, 1]
            fitted = levels[np.searchsorted(cuts, seen, side="right")]
            max_error = max(max_error, float(np.max(abs(direct - fitted))))
            same = bool(np.all(direct == base[i]))
            require(not flat or same)
            stats["support_points"] += len(seen)
            stats["in_range_nonzero_flat_on_observed_inputs"] += int(
                inside and nonzero and same
            )
            stats["queries"] += 1
            stats["boundary_points"] += len(p)
            stats["outside_training_bounds"] += int(not inside)
            stats["flat_to_base"] += int(flat)
            stats["reported_nonzero"] += int(nonzero)
            stats["flat_and_nonzero"] += int(flat and nonzero)
            stats["in_range_and_nonzero"] += int(inside and nonzero)
            stats["in_range_flat_and_nonzero"] += int(inside and flat and nonzero)
            # Both are linked to one sentence. The reading as a positive
            # influence is an analyst judgment, never an automatic text pass.
            if x.index[i] == 64 and name in {"Passes", "Ball Possession %"}:
                require(i == 18 and inside and gold.iloc[i, j] < 0 and flat)
                stats["linked_negative_and_flat"] += 1
    require(stats["linked_negative_and_flat"] == 2 and max_error < 1e-12)
    return {**stats, "max_abs_error": max_error}


def pred(s):
    t = s.lower()
    if t not in (
        "predicted to get a man of the match award",
        "not predicted to get a man of the match award",
        "predicted not to get a man of the match award",
    ):
        raise ValueError("Unrecognized class description")
    return 0 if "not" in t.split() else 1


def feature_key(x, features):
    return next((f for f in features if f.lower() == x.lower().strip()), None)


def parse_compact(s, features):
    # Full match, delimit groups only where an explicit direction phrase occurs.
    s = s.strip()
    pat = r"(?:The features? |the features? )?(.+?)\s+(?:greatly\s+)?(increases?|decreases?) the predicted value(?:, while |\.\s*|$)"
    found = []
    pos = 0
    while pos < len(s):
        m = re.match(pat, s[pos:])
        if not m:
            return None
        feats = re.split(r",\s*(?:and\s+)?|\s+and\s+", m[1])
        for term in feats:
            mm = re.fullmatch(r"(.+?) \([^()]+\)", term.strip())
            if not mm:
                return None
            f = feature_key(mm[1], features)
            if f is None or any(q["feature"] == f for q in found):
                return None
            found.append(
                {
                    "feature": f,
                    "sign": "+" if m[2].startswith("increase") else "-",
                    "rank": None,
                }
            )
        pos += m.end()
    return found or None


def parse_template(s, mode, features):
    # All clauses must match documented format; no partial prose approval.
    if mode not in {"talktomodel", "templated_narrative"}:
        raise ValueError("Unknown grammar")
    if mode == "talktomodel":
        m = re.fullmatch(r"For the instance (\d+), the model (.*?): (.+)\.", s.strip())
        if not m:
            return None
        idx, pr, body = m.groups()
        parts = body.split(", ")
    else:
        m = re.fullmatch(r"For this instance, the model (.*?)\. (.+)\.", s.strip())
        if not m:
            return None
        pr, body = m.groups()
        idx = None
        parts = body.split(". ")
    result = []
    for term in parts:
        m = re.fullmatch(
            r"(.+?) \([^()]+\) is the (?:(most important)|(second most important)|(third most important)|(\d+(?:st|nd|rd|th) most important)) feature and has a (positive|negative) influence on the prediction",
            term,
        )
        if not m:
            return None
        key = feature_key(m[1], features)
        if key is None or any(a["feature"] == key for a in result):
            return None
        rank = (
            1 if m[2] else 2 if m[3] else 3 if m[4] else int(re.match(r"\d+", m[5])[0])
        )
        result.append(
            {"feature": key, "sign": "+" if m[6] == "positive" else "-", "rank": rank}
        )
    try:
        pr = pred(pr)
    except ValueError:
        return None
    return {
        "claims": result,
        "pred": pr,
        "source_index": int(idx) if idx is not None else None,
    }


def score_annotations(path, blind, link, features, gold, observed):
    """Score unique explicit judgments. A string match alone cannot establish meaning."""
    text = {d["id"]: d["text"] for d in blind}
    found = set()
    scored = {k: [] for k in ("sign", "rank", "value")}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            uid = r["id"]
            feature = r["feature"]
            metric = r["metric"]
            span = r["span"]
            key = (uid, feature, metric)
            require(
                uid in text and span.strip() and span in text[uid],
                "Missing evidence span",
            )
            require(
                key not in found and feature in features and metric in scored,
                "Invalid or duplicate field",
            )
            found.add(key)
            i = link[uid]
            v = r["claim"]
            if metric == "sign":
                require(v in {"+", "-", "0"})
                expected = direction(float(gold[i][feature]))
            elif metric == "rank":
                v = int(v)
                require(1 <= v <= len(features))
                expected = (
                    sorted(features, key=lambda f: -abs(float(gold[i][f]))).index(
                        feature
                    )
                    + 1
                )
            else:
                v = float(v)
                require(math.isfinite(v))
                expected = float(observed[i][feature])
            scored[metric].append((uid, v == expected))
    return {
        k: {
            "matched": sum(ok for _, ok in group),
            "claims": len(group),
            "docs_scorable": len({uid for uid, _ in group}),
        }
        for k, group in scored.items()
    }


def direction(v):
    return "+" if v > 0 else "-" if v < 0 else "0"


def audit(source, annotations, view_sample):
    p = source / "data"

    def read_csv(path):
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    SH = read_csv(p / "SHAP_results/fifa_shap_values.csv")
    TS = read_csv(p / "SHAP_results/fifa_test_sample.csv")
    features = list(k for k in SH[0] if k)

    def tops(i, k=5):
        return sorted(features, key=lambda f: -abs(float(SH[i][f])))[:k]

    def inputs(name):
        return json.loads(
            (p / "llm_inputs" / name / "fifa_llm_inputs.json").read_text()
        )

    XA = inputs("xaistories")
    EX = inputs("explingo")
    structured = ("explingo", "talktomodel", "templated_narrative")
    free = (
        "explingo_narratives",
        "explingo_zero_shot",
        "xainarratives",
        "xaistories",
        "xaistories_narratives",
    )
    OUT = {
        name: json.loads(
            (
                p
                / ("template_outputs" if name in structured[1:] else "llm_outputs")
                / name
                / "fifa.json"
            ).read_text()
        )
        for name in (*structured, *free)
    }
    require(len(SH) == len(TS) == len(XA) == len(EX) == 30)
    require(all(set(v) == set(map(str, range(30))) for v in OUT.values()))
    alignment = {}
    for i in range(30):
        tops5 = tops(i)
        xa = XA[i]
        exp = EX[i]
        parsed = re.findall(
            r"\((.*?) \([^()]+\), ([^,]+), ([+-]?[\d.]+)\)", exp["explanation"]
        )
        ok = (
            len(parsed) == 5
            and [r[0] for r in parsed] == tops5
            and all(
                float(v) == float(TS[i][f]) and float(a) == float(SH[i][f])
                for f, v, a in parsed
            )
        )
        align = (
            all(
                f["feature_name"] == name
                and float(f["feature_importance"]) == float(SH[i][name])
                and float(f["feature_value"]) == float(TS[i][name])
                for f, name in zip(xa["feature_desc"], tops5)
            )
            and len(xa["feature_desc"]) == 5
        )
        alignment[i] = {
            "explingo_complete_top5": ok,
            "xaistories_complete_top5": align,
            "class_semantic_match": pred(xa["predicted_class"])
            == pred(TS[i]["predicted_y"]),
            "class_exact_match": xa["predicted_class"] == TS[i]["predicted_y"],
        }
    require(
        all(
            a["explingo_complete_top5"]
            and a["xaistories_complete_top5"]
            and a["class_semantic_match"]
            for a in alignment.values()
        )
    )

    summary = {
        "alignment": {k: sum(r[k] for r in alignment.values()) for k in alignment[0]},
        "distinct_matches": len(
            {tuple(sorted((r["Team"], r["Opponent"]))) for r in TS}
        ),
        "unique_shap_vectors": len({tuple(r[f] for f in features) for r in SH}),
        "class_distribution": dict(
            collections.Counter(str(pred(r["predicted_y"])) for r in TS)
        ),
        "methods": {},
    }
    for method in structured:
        stats = collections.Counter()
        for i, r in enumerate(SH):
            stats["rows"] += 1
            s = OUT[method][str(i)]
            y = pred(TS[i]["predicted_y"])
            ambiguous = method != "explingo" and y == 0
            stats["class0_ambiguous_rows"] += int(ambiguous)
            if method == "explingo":
                claims = parse_compact(s, features)
            else:
                q = parse_template(s, method, features)
                claims = q["claims"] if q else None
                if q:
                    stats["native_pred_match"] += int(q["pred"] == y)
                    if q["source_index"] is not None:
                        stats["id_match"] += int(q["source_index"] == int(r[""]))
            if not claims:
                continue
            stats["parsed_all"] += 1
            expected = tops(i, 4 if method == "templated_narrative" else 5)
            stats["topk_complete"] += int(
                set(c["feature"] for c in claims) == set(expected)
                and len(claims) == len(expected)
            )
            for c in claims:
                feature = c["feature"]
                match = int(c["sign"] == direction(float(r[feature])))
                stats["sign_literal_match"] += match
                stats["sign_literal_n"] += 1
                if not ambiguous:
                    stats["orientation_sign_match"] += match
                    stats["orientation_sign_n"] += 1
                if c["rank"] is not None:
                    stats["rank_match"] += int(
                        c["rank"] == tops(i, len(features)).index(feature) + 1
                    )
                    stats["rank_n"] += 1
        summary["methods"][method] = dict(stats)
    rng = random.Random(260126)
    eligible = [i for i in range(30) if i not in {0, 1, 4, 10}]
    chosen = rng.sample(
        [i for i in eligible if pred(TS[i]["predicted_y"]) == 1], 2
    ) + rng.sample([i for i in eligible if pred(TS[i]["predicted_y"]) == 0], 1)
    keys = [(m, i) for m in sorted(free) for i in chosen]
    random.Random(260127).shuffle(keys)
    blind = [
        {"id": f"B{j + 1:02}", "text": OUT[m][str(i)]} for j, (m, i) in enumerate(keys)
    ]
    link = {f"B{j + 1:02}": i for j, (_, i) in enumerate(keys)}
    digest = hashlib.sha256(json.dumps(blind, indent=2).encode()).hexdigest()
    require(
        digest == "9964106a180223a5c5a0ada916d490b0ca0a7ec8e922ce70da9e7b1b8feb04d5",
        "Changed blind sample",
    )
    summary["free_form_sample"] = {
        "documents": len(blind),
        "cases": len(chosen),
        "distinct_vectors": len({tuple(SH[i][f] for f in features) for i in chosen}),
        "digest": digest,
    }
    if view_sample:
        print(json.dumps(blind, indent=2))
    if annotations:
        save(
            "fifa_annotation_counts",
            score_annotations(annotations, blind, link, features, SH, TS),
        )
    return summary


def run(source, annotations=None, view_sample=False):
    rf, tv, x, gold, report = reconstruct(source)
    return {
        "pyyaml": yaml.__version__,
        "reconstruction": report,
        "score_profiles": profile(rf, tv, x, gold),
        "formats": audit(source, annotations, view_sample),
    }
