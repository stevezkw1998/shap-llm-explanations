"""Held-out domain transfer of ordered operation signatures on TalkToModel.

Only the fixed public schema names are required. No original database,
classifier, serialized parser, model output or user record is loaded.
"""

import collections as C
import hashlib
import math
import random
import re

import numpy as np
from measure import require
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

SCHEMAS = {
    "compas": "id,age,recidivated,number_of_prior_crimes,months_in_jail,felony,misdemeanor,woman,man,black,y",
    "diabetes": ",Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,y",
    "german": ",Gender,ForeignWorker,Single,Age,LoanDuration,LoanAmount,LoanRateAsPercentOfIncome,YearsAtCurrentHome,NumberOfOtherLoansAtBank,NumberOfLiableIndividuals,HasTelephone,CheckingAccountBalanceGreaterOrEqualTo0,CheckingAccountBalanceGreaterOrEqualThan200,SavingsAccountBalanceGreaterOrEqualThan200,SavingsAccountBalanceGreaterOrEqualThan500,MissedPayments,NoCurrentLoan,CriticalAccountOrLoansElsewhere,OtherLoansAtBank,OtherLoansAtStore,HasCoapplicant,HasGuarantor,OwnsHouse,RentsHouse,Unemployed,YearsAtCurrentJobLessThan1,YearsAtCurrentJobGreaterOrEqualThan4,JobClassIsSkilled,loanpurposeBusiness,loanpurposeEducation,loanpurposeElectronics,loanpurposeFurniture,loanpurposeHomeAppliances,loanpurposeNewCar,loanpurposeOther,loanpurposeRepairs,loanpurposeRetraining,loanpurposeUsedCar,y",
}
DOMS = sorted(SCHEMAS)
FEATURES = {
    d: {f.lower().replace("_", "") for f in h.split(",") if f and f.lower() != "y"}
    | {"id"}
    for d, h in SCHEMAS.items()
}


def normalized(t):
    return " ".join(t.casefold().split())


def number(t):
    return bool(re.fullmatch(r"[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", t)) or t in {
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "twenty",
        "thirty",
    }


def split_program(p):
    return re.split(r"\s+(and|or)\s+", p.removesuffix(" [e]"))


def route(domain, gold):
    p = normalized(gold)
    issues = []
    context = False
    out = []
    if not p.endswith(" [e]"):
        issues.append("missing terminator")
    for part in split_program(p):
        t = part.split()
        if not t:
            issues.append("empty operation")
            continue
        a = t[0]
        v = t[1:]
        kind = a
        if a in ("and", "or"):
            out.append(a)
            continue
        if a == "filter":
            f = v[0] if v else ""
            if f == "id":
                kind = "filter:id"
                if len(v) != 2 or not number(v[-1]):
                    issues.append("malformed id filter")
            elif f in ("labelfilter", "predictionfilter"):
                kind = "filter:label"
                issues.append("nested label/prediction filter not in upstream grammar")
            elif len(v) > 2:
                kind = "filter:num"
                if " ".join(v[1:-1]) not in {
                    "greater than",
                    "less than",
                    "greater equal than",
                    "less equal than",
                    "equal to",
                    "not equal to",
                } or not number(v[-1]):
                    issues.append("malformed numeric filter")
            else:
                kind = "filter:cat"
                if len(v) != 2:
                    issues.append("missing category value")
            if f not in FEATURES[domain] and f not in {
                "labelfilter",
                "predictionfilter",
            }:
                issues.append("unknown feature:" + f)
        elif a == "change":
            f = v[0] if v else ""
            if f not in FEATURES[domain]:
                issues.append("unknown feature:" + f)
            if len(v) >= 3:
                kind = "change:num"
                if (
                    len(v) != 3
                    or v[1] not in {"increase", "decrease", "set"}
                    or not number(v[-1])
                ):
                    issues.append("malformed numerical change")
            else:
                kind = "change:cat"
                if len(v) != 2:
                    issues.append("missing category value")
        elif a == "important":
            if v and v[0] == "topk":
                kind = "important:topk"
                if len(v) != 2 or not number(v[-1]):
                    issues.append("invalid topk")
            elif v == ["all"]:
                kind = "important:all"
            else:
                kind = "important:feature"
                if len(v) != 1 or v[0] not in FEATURES[domain]:
                    issues.append("unknown important feature")
        elif a == "explain":
            kind = "explain:" + ("_".join(v))
            if v not in (["features"], ["lime"], ["cfe"]):
                issues.append("unknown explanation type")
        elif a in {"previousfilter", "previousoperation", "followup"}:
            context = True
            if v:
                issues.append("unexpected context arguments")
        elif a in {
            "predict",
            "label",
            "likelihood",
            "data",
            "show",
            "self",
            "interact",
            "model",
            "function",
            "countdata",
        }:
            if v:
                issues.append("unexpected arguments:" + a)
        elif a in {"labelfilter", "predictionfilter"}:
            if len(v) != 1:
                issues.append("malformed class filter")
        elif a == "score":
            kind = "score:" + ("_".join(v))
            if len(v) != 1 or v[0] not in {
                "default",
                "accuracy",
                "f1",
                "roc",
                "precision",
                "recall",
                "sensitivity",
                "specificity",
                "ppv",
                "npv",
            }:
                issues.append("invalid score")
        elif a == "mistake":
            kind = "mistake:" + ("_".join(v))
            if len(v) != 1 or v[0] not in {"typical", "count", "sample"}:
                issues.append("invalid mistake")
        elif a in {"statistic", "define"}:
            if len(v) != 1 or v[0] not in FEATURES[domain] | {"target"}:
                issues.append("unknown " + a + " feature")
        else:
            issues.append("unknown operator:" + a)
        out.append(kind)
    return " ".join(out), issues, context


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source):
    rows = []
    counts = {}
    raw = 0
    duplicates = []
    for d in DOMS:
        p = source / "experiments" / "parsing_accuracy" / f"{d}_test_suite.txt"
        lines = [x.strip() for x in p.read_text().splitlines() if x.strip()]
        assert len(lines) % 2 == 0 and all(x.endswith("[E]") for x in lines[1::2])
        groups = C.defaultdict(list)
        for i, (q, g) in enumerate(zip(lines[::2], lines[1::2])):
            s, issues, ct = route(d, g)
            groups[normalized(q)].append(
                dict(
                    id=f"{d}:{i}",
                    domain=d,
                    question=q,
                    gold=g,
                    canon_gold=normalized(g),
                    signature=s,
                    lint=issues,
                    context=ct,
                    xai=bool(
                        re.search(r"\b(important|explain|change)\b", normalized(g))
                    ),
                )
            )
        local = []
        conflicts = 0
        for key, rs in groups.items():
            if len(rs) > 1:
                duplicates.append(
                    {
                        "domain": d,
                        "question": rs[0]["question"],
                        "n": len(rs),
                        "gold": sorted(set(x["canon_gold"] for x in rs)),
                    }
                )
            if len(set(x["canon_gold"] for x in rs)) > 1:
                conflicts += 1
                continue
            local.append(rs[0])
        raw += len(lines) // 2
        rows.extend(local)
        counts[d] = {
            "raw_pairs": len(lines) // 2,
            "unique_questions": len(groups),
            "conflicted_question_groups": conflicts,
            "score_pairs": len(local),
            "gold_programs": len(set(r["canon_gold"] for r in local)),
            "sha256": sha(p),
            "xai_pairs": sum(r["xai"] for r in local),
            "lint_issue_rows": sum(bool(r["lint"]) for r in local),
            "context_rows": sum(r["context"] for r in local),
        }
    return rows, counts, duplicates


# Only public schema metadata; delex numbers and feature mentions (no target parse).
ALIAS = {}
for d, h in SCHEMAS.items():
    aliases = set()
    for c in h.split(","):
        if not c or c.lower() == "y" or c.lower() == "id":
            continue
        words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", c).replace("_", " ").lower()
        words = words.replace("loanpurpose", "loan purpose")
        aliases.update([words, c.lower().replace("_", " ")])
    ALIAS[d] = re.compile(
        r"(?<!\w)(?:"
        + "|".join(re.escape(x) for x in sorted(aliases, key=lambda s: (-len(s), s)))
        + r")(?!\w)",
        re.I,
    )


def delex(x, d):
    x = normalized(x).replace("’", "'")
    x = ALIAS[d].sub(" feat ", x)
    x = re.sub(
        r"\b(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b",
        " num ",
        x,
    )
    return normalized(x)


def nn(train, test, tkey):
    v = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
    )
    tr = v.fit_transform([tkey(r) for r in train])
    te = v.transform([tkey(r) for r in test])
    sim = (te @ tr.T).toarray()
    sig = [r["signature"] for r in train]
    pred = []
    gold = []
    margin = []
    for line in sim:
        i = int(np.argmax(line))
        p = sig[i]
        other = max((line[j] for j, s in enumerate(sig) if s != p), default=0.0)
        pred.append(p)
        gold.append(train[i]["canon_gold"])
        margin.append(float(line[i] - other))
    return pred, gold, margin


def svc(train, test):
    f = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
                ),
            ),
        ]
    )
    tr = f.fit_transform([delex(r["question"], r["domain"]) for r in train])
    te = f.transform([delex(r["question"], r["domain"]) for r in test])
    model = LinearSVC(C=3, random_state=42, max_iter=10000)
    model.fit(tr, [r["signature"] for r in train])
    return model.predict(te).tolist()


def evaluate(source):
    rows, counts, dups = build(source)
    out = []
    perdom = {}
    for d in DOMS:
        test = [x for x in rows if x["domain"] == d]
        qset = {normalized(x["question"]) for x in test}
        rawtr = [x for x in rows if x["domain"] != d]
        train = [x for x in rawtr if normalized(x["question"]) not in qset]
        raw, rawprog, _ = nn(train, test, lambda x: normalized(x["question"]))
        cheap, cheap_prog, con = nn(
            train, test, lambda x: delex(x["question"], x["domain"])
        )
        strong = svc(train, test)
        expected = {x["signature"] for x in train}
        goldset = {x["canon_gold"] for x in train}
        k = math.ceil(0.4 * len(test))
        idx = set(sorted(range(len(test)), key=lambda i: (con[i], test[i]["id"]))[:k])
        perdom[d] = {
            "n_train": len(train),
            "train_exact_utterance_overlap_removed": len(rawtr) - len(train),
            "n_test": len(test),
            "fallback_calls": k,
            "signature_unseen": sum(x["signature"] not in expected for x in test),
            "gold_program_unseen": sum(x["canon_gold"] not in goldset for x in test),
        }
        for i, r in enumerate(test):
            x = dict(r)
            x.update(
                raw_route=raw[i],
                raw_exact_program_copy=rawprog[i],
                cheap_route=cheap[i],
                cheap_exact_program_copy=cheap_prog[i],
                strong_route=strong[i],
                confidence=con[i],
                escalate=i in idx,
                selective_route=strong[i] if i in idx else cheap[i],
                signature_seen=r["signature"] in expected,
                program_seen=r["canon_gold"] in goldset,
            )
            out.append(x)
    methods = ["raw_route", "cheap_route", "strong_route", "selective_route"]

    def metric(sub):
        n = len(sub)
        if not n:
            return {}
        clusters = C.defaultdict(list)
        for r in sub:
            clusters[(r["domain"], r["canon_gold"])].append(r)
        acc = {m: sum(r[m] == r["signature"] for r in sub) / n for m in methods}
        macro = {
            m: sum(
                sum(r[m] == r["signature"] for r in rs) / len(rs)
                for rs in clusters.values()
            )
            / len(clusters)
            for m in methods
        }
        return dict(
            n=n,
            cluster_count=len(clusters),
            accuracy=acc,
            cluster_macro_accuracy=macro,
            copy_full_program_exact={
                m: sum(r[m] == r["canon_gold"] for r in sub) / n
                for m in ["raw_exact_program_copy", "cheap_exact_program_copy"]
            },
            fallback=sum(r["escalate"] for r in sub),
            unseen_signature=sum(not r["signature_seen"] for r in sub),
        )

    subsets = {
        "all": out,
        "xai": [r for r in out if r["xai"]],
        "xai_lintclean_standalone": [
            r for r in out if r["xai"] and not r["lint"] and not r["context"]
        ],
    }
    stats = {s: metric(rs) for s, rs in subsets.items()}
    # same budget per *domain*, no dependence on target subset or gold.
    rng = random.Random(176)
    rand = {s: [] for s in subsets}
    for j in range(1000):
        picked = set()
        for d in DOMS:
            rr = [r for r in out if r["domain"] == d]
            picked.update(r["id"] for r in rng.sample(rr, perdom[d]["fallback_calls"]))
        for s, rs in subsets.items():
            rand[s].append(
                sum(
                    (r["strong_route"] if r["id"] in picked else r["cheap_route"])
                    == r["signature"]
                    for r in rs
                )
                / len(rs)
            )
    for s, v in rand.items():
        stats[s]["random_equal_call"] = {
            "mean": float(np.mean(v)),
            "p2.5": float(np.quantile(v, 0.025)),
            "p97.5": float(np.quantile(v, 0.975)),
            "fraction_ge_selective": sum(
                a + 1e-12 >= stats[s]["accuracy"]["selective_route"] for a in v
            )
            / len(v),
        }
    # clustered bootstrap with same-domain gold-program sampling for paired differences.
    rng = random.Random(177)
    for s, rs in subsets.items():
        group = C.defaultdict(list)
        for r in rs:
            group[(r["domain"], r["canon_gold"])].append(r)
        gdom = {d: [a for k, a in group.items() if k[0] == d] for d in DOMS}
        for base in ("cheap_route", "strong_route"):
            diffs = []
            for j in range(3000):
                ss = [
                    r
                    for d in DOMS
                    for gg in rng.choices(gdom[d], k=len(gdom[d]))
                    for r in gg
                ]
                diffs.append(
                    sum(
                        int(r["selective_route"] == r["signature"])
                        - int(r[base] == r["signature"])
                        for r in ss
                    )
                    / len(ss)
                )
            stats[s]["paired_ci_vs_" + base] = [
                float(x) for x in np.quantile(diffs, [0.025, 0.975])
            ]
    result = {
        "decision": "exploratory_no_go_for_claiming_verified_XAI_algorithm",
        "sklearn": sklearn_version,
        "raw_and_dedupe": counts,
        "repeated_groups": len(dups),
        "heldout": perdom,
        "subsets": stats,
        "per_domain": {d: metric([r for r in out if r["domain"] == d]) for d in DOMS},
        "lint_issue_rows": sum(bool(r["lint"]) for r in out),
        "context_rows": sum(r["context"] for r in out),
        "xai_invalid_or_context": sum(
            r["xai"] and bool(r["lint"] or r["context"]) for r in out
        ),
    }
    return result, out


def verify(rows, summary):
    """Independent counts, order sensitivity and expected random budgets."""
    require(
        len(rows)
        == len({(r["domain"], normalized(r["question"])) for r in rows})
        == 535
    )
    stable = set()
    for domain in DOMS:
        held = [r for r in rows if r["domain"] == domain]
        n = summary["heldout"][domain]["fallback_calls"]
        stable.update(r["id"] for r in sorted(held, key=lambda r: r["confidence"])[:n])
        require(n == sum(r["escalate"] for r in held) == math.ceil(0.4 * len(held)))
    changed = sum(r["escalate"] != (r["id"] in stable) for r in rows)
    summary["source_order_changed_assignments"] = changed
    require(
        all(
            r["selective_route"]
            == r["strong_route" if r["escalate"] else "cheap_route"]
            for r in rows
        )
    )
    for name, group in (
        ("all", rows),
        ("xai", [r for r in rows if r["xai"]]),
        (
            "xai_lintclean_standalone",
            [r for r in rows if r["xai"] and not r["lint"] and not r["context"]],
        ),
    ):
        report = summary["subsets"][name]
        require(len(group) == report["n"])
        report["correct"] = {
            k: sum(r[k] == r["signature"] for r in group) for k in report["accuracy"]
        }
        for k, count in report["correct"].items():
            require(count / len(group) == report["accuracy"][k])
        report["source_order_correct"] = sum(
            r["strong_route" if r["id"] in stable else "cheap_route"] == r["signature"]
            for r in group
        )
        expected = []
        for r in group:
            domain = summary["heldout"][r["domain"]]
            p = domain["fallback_calls"] / domain["n_test"]
            expected.append(
                p * (r["strong_route"] == r["signature"])
                + (1 - p) * (r["cheap_route"] == r["signature"])
            )
        report["random_equal_call"]["analytic_mean"] = math.fsum(expected) / len(group)
        require(
            abs(
                report["random_equal_call"]["analytic_mean"]
                - report["random_equal_call"]["mean"]
            )
            < 0.003
        )
    require(sum(r["xai"] for r in rows) == 182)
    require(sum(c["raw_pairs"] for c in summary["raw_and_dedupe"].values()) == 561)


def run(source):
    summary, rows = evaluate(source)
    verify(rows, summary)
    return summary
