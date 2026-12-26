"""Selective verification pilot on frozen FAX policy inputs.

Reimplement the published architecture as tensor operations. Never load
environment, MACE or pickled sklearn state or execute upstream code.
"""

import collections
import hashlib
import math
import pathlib
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from measure import require
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

policy_names = ("diamond", "pacifist", "hoarder")
features = ("health", "food", "drink", "energy")
indices = [75, 76, 77, 78]
# Digest of (base argmax, edited argmax) pairs computed earlier with
# the reviewed published policy class and the same inputs and order.
ORIGINAL_ACTIONS = "01f6e3f91d255db8f62372549c05981ea6018b898c62075e0e426192ba047c85"


def expected_shapes():
    shapes = {}
    widths = [1367, 512, 512, 512, 512, 17]
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        shapes[f"dense_{i}.weight"] = (b, a)
        shapes[f"dense_{i}.bias"] = (b,)
    for i in range(4):
        for part in ("weight", "bias"):
            shapes[f"layer_norm_{i}.{part}"] = (512,)
    return shapes


@torch.inference_mode()
def pred(w, m, v, arr):
    """Frozen CPU Q-values, using a lookup for the 21 possible tile codes."""
    x = torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32))
    lookup = torch.eye(21, dtype=torch.float32)
    lookup[17:, 7] = 1
    tiles = lookup[x[:, :63].long()].flatten(1)
    direction = F.one_hot(x[:, 79].long(), 4).float()
    flat = torch.cat((tiles, x[:, 63:79] / 10, direction, x[:, 80:]), dim=1)
    require(flat.shape == (len(arr), 1367))
    z = (flat - m) / torch.sqrt(v + 1e-8)

    def apply(op, name, arg, *args):
        return op(arg, *args, w[name + ".weight"], w[name + ".bias"])

    h = apply(F.linear, "dense_0", z)
    for i in range(3):
        projected = apply(F.linear, f"dense_{i + 1}", h)
        h = h + F.relu(apply(F.layer_norm, f"layer_norm_{i}", projected, (512,)))
    q = apply(
        F.linear, "dense_4", apply(F.layer_norm, "layer_norm_3", h, (512,))
    ).numpy()
    require(np.isfinite(q).all() and q.shape == (len(arr), 17))
    return q


def check_zip(p, maxbytes):
    assert p.stat().st_size <= maxbytes, p
    with zipfile.ZipFile(p) as z:
        names = z.namelist()
        assert len(names) == len(set(names)) and len(names) < 200
        for n in names:
            pp = pathlib.PurePosixPath(n)
            assert not pp.is_absolute() and ".." not in pp.parts
        assert sum(i.file_size for i in z.infolist()) <= maxbytes
    return names


def load_policy(p):
    require(__debug__, "Run without -O")
    check_zip(p, 20_000_000)
    unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(p)
    assert unsafe == [], unsafe
    ck = torch.load(p, map_location="cpu", weights_only=True)
    assert isinstance(ck, dict) and {
        "model_state_dict",
        "running_mean",
        "running_var",
    } <= set(ck)
    expected = expected_shapes()
    actual = ck["model_state_dict"]
    assert set(actual) == set(expected)
    for k, w in actual.items():
        assert (
            isinstance(w, torch.Tensor)
            and tuple(w.shape) == expected[k]
            and w.dtype == torch.float32
            and bool(torch.isfinite(w).all())
        ), k
    mn, vr = ck["running_mean"], ck["running_var"]
    assert all(
        isinstance(x, torch.Tensor)
        and x.dtype == torch.float32
        and x.numel() == 1367
        and bool(torch.isfinite(x).all())
        for x in (mn, vr)
    )
    assert bool((vr >= 0).all())
    return actual, mn.reshape(1367), vr.reshape(1367)


def load_episode(p):
    require(__debug__, "Run without -O")
    check_zip(p, 10_000_000)
    with np.load(p, allow_pickle=False) as z:
        assert "obs" in z
        a = z["obs"]
    assert (
        a.ndim == 2
        and a.shape[1] == 104
        and 0 < len(a) < 20000
        and a.dtype.kind in "ifub"
        and np.all(np.isfinite(a))
    )
    a = a.astype("float32")
    assert np.all(a[:, :63] == np.round(a[:, :63])) and np.all(
        (a[:, :63] >= 0) & (a[:, :63] <= 20)
    )
    assert np.all(a[:, 79] == np.round(a[:, 79])) and np.all(
        (a[:, 79] >= 0) & (a[:, 79] <= 3)
    )
    return a


def np_forward(model, m, v, arr):
    # Independently implement documented feature flattening, residual dense blocks and layer norms using NumPy.
    w = {k: t.detach().numpy() for k, t in model.items()}
    a = arr.astype("float32")
    mp = a[:, :63].astype(int)
    mob = mp >= 17
    b = np.eye(17, dtype=np.float32)[np.where(mob, 7, mp)]
    c = np.eye(4, dtype=np.float32)[np.clip(mp - 17, 0, 3)] * mob[..., None]
    flat = np.concatenate(
        [
            np.concatenate([b, c], axis=-1).reshape(len(a), -1),
            a[:, 63:79] / 10,
            np.eye(4, dtype=np.float32)[a[:, 79].astype(int)],
            a[:, 80:],
        ],
        axis=1,
    )
    assert flat.shape == (len(a), 1367)
    x = (flat - m.numpy()) / np.sqrt(v.numpy() + 1e-8)

    def dense(i, x):
        return x @ w[f"dense_{i}.weight"].T + w[f"dense_{i}.bias"]

    def ln(i, x):
        u = x.mean(axis=1, keepdims=True)
        var = np.mean((x - u) ** 2, axis=1, keepdims=True)
        return (x - u) / np.sqrt(var + 1e-5) * w[f"layer_norm_{i}.weight"] + w[
            f"layer_norm_{i}.bias"
        ]

    x = dense(0, x)
    for k in (1, 2, 3):
        x = x + np.maximum(0, ln(k - 1, dense(k, x)))
    return dense(4, ln(3, x))


def desc(pi, fi, base_q, old, new):
    sorted_q = np.sort(base_q)
    margin = float((sorted_q[-1] - sorted_q[-2]) / max(1e-6, np.max(np.abs(base_q))))
    move = abs(new - old) / 10
    return (
        [margin, move, float(old) / 10, float(new) / 10]
        + [int(fi == n) for n in range(4)]
        + [int(pi == n) for n in range(3)]
    )


def metric(rows, chosen):
    ch = set(chosen)
    changed = [i for i, r in enumerate(rows) if r["changed"]]
    miss = [i for i in changed if i not in ch]
    unq = len(rows) - len(ch)
    base_ids = {(r["policy"], r["episode"], r["t"]) for r in rows}
    error_ids = {(rows[i]["policy"], rows[i]["episode"], rows[i]["t"]) for i in miss}
    return {
        "queries": len(ch),
        "unqueried": unq,
        "wrong_actions": len(miss),
        "error_all": len(miss) / len(rows),
        "error_unqueried": len(miss) / unq if unq else None,
        "change_recall": (len(changed) - len(miss)) / max(1, len(changed)),
        "wrong_state_groups": len(error_ids),
        "state_groups": len(base_ids),
    }


def select(rows, score, budget):
    ix = []
    for name in policy_names:
        ids = [i for i, r in enumerate(rows) if r["policy"] == name]
        k = math.ceil(len(ids) * budget)
        ix += sorted(ids, key=lambda i: (-score[i], i))[:k]
    return ix


def verify(r, rows):
    """Re-score selected edits using independent stable array sorting and masks."""
    assert len(rows) == 864 and len(
        {(x["policy"], x["episode"], x["t"], x["feature"]) for x in rows}
    ) == len(rows)
    for row in rows:
        assert (
            row["changed"] == (row["base_action"] != row["target_action"])
            and row["old"] != row["new"]
        )
        assert 0 <= row["target_action"] <= 16 and 0 <= row["base_action"] <= 16
        assert row["x"][1] == abs(row["new"] - row["old"]) / 10
    assert (
        sorted(collections.Counter((x["policy"], x["episode"]) for x in rows).values())
        == [96] * 9
    )
    train = [x for x in rows if x["episode"] == 0]
    test = [x for x in rows if x["episode"] > 0]
    assert len(train) == r["dev_n"] == 288 and len(test) == r["test_n"] == 576
    assert len({(x["policy"], x["episode"], x["t"]) for x in test}) == 144
    assert sum(x["changed"] for x in train) == r["dev_changes"] == 104
    assert sum(x["changed"] for x in test) == r["test_changes"] == 163
    assert (
        r["always_query"]["wrong_actions"] == 0
        and r["never_query"]["wrong_actions"] == 163
    )
    assert (
        sum(x["n"] for x in r["checks"])
        == sum(x["numpy_argmax_agree"] for x in r["checks"])
        == 1080
    )
    assert sum(x["per_row_n"] for x in r["checks"]) == 36
    X = np.array([x["x"] for x in train])
    y = np.array([x["changed"] for x in train])
    Xt = np.array([x["x"] for x in test])
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(random_state=42, max_iter=1000, C=1).fit(
        sc.transform(X), y
    )
    risk = clf.predict_proba(sc.transform(Xt))[:, 1]
    # Different scoring implementation: compute retained errors via binary vector masks.
    changed = np.array([x["changed"] for x in test])
    pol = np.array([x["policy"] for x in test])
    groups = list(dict.fromkeys(pol))

    def calc(s, b):
        queried = np.zeros(len(test), dtype=bool)
        for g in groups:
            ix = np.flatnonzero(pol == g)
            order = np.argsort(-s[ix], kind="stable")
            queried[ix[order[: math.ceil(len(ix) * b)]]] = True
        missed = changed & ~queried
        return int(queried.sum()), int(missed.sum())

    for b in (0.25, 0.5):
        z = r["budget"][str(b)]
        scores = {
            "learned_risk": risk,
            "low_margin": -Xt[:, 0],
            "margin_per_distance": -Xt[:, 0] / np.maximum(Xt[:, 1], 1e-9),
        }
        for k, v in scores.items():
            assert calc(v, b) == (z[k]["queries"], z[k]["wrong_actions"]), (
                b,
                k,
                calc(v, b),
                z[k],
            )
        rand = np.array(
            [calc(np.random.default_rng(s).random(len(test)), b)[1] for s in range(500)]
        )
        ref = z["random_matched"]
        assert (
            abs(rand.mean() - ref["mean_wrong_actions"]) < 1e-10
            and np.quantile(rand, 0.025) == ref["p025"]
            and np.quantile(rand, 0.975) == ref["p975"]
        )


def run(source, files):
    require(__debug__, "Run without -O")
    require(str(torch.__version__) == "2.9.1+cpu", "Install the pinned CPU PyTorch")
    torch.set_num_threads(1)
    rows = []
    checks = []
    for pi, pname in enumerate(policy_names):
        p = source / f"assets/crafter/policies/{pname}.pth"
        require(str(p.relative_to(source)) in files)
        model, m, v = load_policy(p)
        episodes = [
            load_episode(source / path)
            for path in files
            if path.startswith(f"assets/crafter/test_episodes/{pname}/")
        ]
        require(len(episodes) == 3)
        lo = np.rint(np.quantile(episodes[0][:, indices], 0.1, axis=0))
        hi = np.rint(np.quantile(episodes[0][:, indices], 0.9, axis=0))
        for ei, ep in enumerate(episodes):
            sample_idx = np.unique(
                np.rint(np.linspace(0, len(ep) - 1, min(24, len(ep)))).astype(int)
            )
            base = ep[sample_idx]
            base_q = pred(model, m, v, base)
            editarr = []
            meta = []
            for i, obs in enumerate(base):
                for fi, col in enumerate(indices):
                    old = float(obs[col])
                    new = float(
                        lo[fi] if abs(old - lo[fi]) >= abs(old - hi[fi]) else hi[fi]
                    )
                    if new == old:
                        continue
                    e = obs.copy()
                    e[col] = new
                    editarr.append(e)
                    meta.append((i, fi, old, new))
            if not editarr:
                continue
            ed = np.stack(editarr)
            eq = pred(model, m, v, ed)
            # Full independent NumPy forward on base and edit batch; require same argmax, record absolute residual.
            iq = np_forward(model, m, v, np.concatenate([base, ed]))
            tq = np.concatenate([base_q, eq])
            err = float(np.max(np.abs(iq - tq)))
            agree = int(np.sum(iq.argmax(1) == tq.argmax(1)))
            assert err < 1e-3 and agree == len(tq), (pname, ei, err, agree, len(tq))
            # Cross-check first four independent per-row calls against batched native.
            s = np.concatenate(
                [pred(model, m, v, ed[i : i + 1]) for i in range(min(4, len(ed)))],
                axis=0,
            )
            assert (
                np.all(s.argmax(1) == eq[: len(s)].argmax(1))
                and np.max(np.abs(s - eq[: len(s)])) < 1e-3
            )
            checks.append(
                {
                    "policy": pname,
                    "episode": ei,
                    "numpy_argmax_agree": agree,
                    "n": len(tq),
                    "numpy_max_abs_q_diff": err,
                    "per_row_n": len(s),
                    "single_max_abs_q_diff": float(np.max(np.abs(s - eq[: len(s)]))),
                }
            )
            for j, (i, fi, old, new) in enumerate(meta):
                ba = int(base_q[i].argmax())
                ta = int(eq[j].argmax())
                x = desc(pi, fi, base_q[i], old, new)
                rows.append(
                    {
                        "policy": pname,
                        "episode": ei,
                        "t": int(sample_idx[i]),
                        "feature": features[fi],
                        "old": old,
                        "new": new,
                        "base_action": ba,
                        "target_action": ta,
                        "changed": ba != ta,
                        "x": x,
                    }
                )
        assert len(episodes) == 3
    D = [r for r in rows if r["episode"] == 0]
    T = [r for r in rows if r["episode"] > 0]
    y = np.array([int(r["changed"]) for r in D])
    X = np.array([r["x"] for r in D])
    XT = np.array([r["x"] for r in T])
    assert 0 < sum(y) < len(y)
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(random_state=42, max_iter=1000, C=1)
    ).fit(X, y)
    risks = clf.predict_proba(XT)[:, 1]
    score = {
        "learned_risk": risks,
        "low_margin": -XT[:, 0],
        "margin_per_distance": -XT[:, 0] / np.maximum(XT[:, 1], 1e-9),
    }
    out = {
        "torch_version": str(torch.__version__),
        "dev_n": len(D),
        "dev_changes": sum(int(r["changed"]) for r in D),
        "test_n": len(T),
        "test_changes": sum(int(r["changed"]) for r in T),
        "checks": checks,
        "always_query": metric(T, range(len(T))),
        "never_query": metric(T, []),
        "budget": {},
    }
    for b in (0.25, 0.50):
        d = {k: metric(T, select(T, s, b)) for k, s in score.items()}
        for k, vv in d.items():
            vv["predictions_are_not_verifications"] = True
        rr = []
        for seed in range(500):
            rng = np.random.default_rng(seed)
            rr.append(metric(T, select(T, rng.random(len(T)), b)))
        vals = np.array([r["wrong_actions"] for r in rr])
        d["random_matched"] = {
            "n_seeds": len(rr),
            "queries": rr[0]["queries"],
            "mean_wrong_actions": float(vals.mean()),
            "p025": float(np.quantile(vals, 0.025)),
            "p975": float(np.quantile(vals, 0.975)),
            "min": int(vals.min()),
            "max": int(vals.max()),
        }
        out["budget"][str(b)] = d
    out["action_digest"] = hashlib.sha256(
        bytes(v for row in rows for v in (row["base_action"], row["target_action"]))
    ).hexdigest()
    require(
        out["action_digest"] == ORIGINAL_ACTIONS,
        "Mismatch against the original policy action pairs",
    )
    verify(out, rows)
    out["checks"] = {
        "numpy_argmax_agree": sum(x["numpy_argmax_agree"] for x in checks),
        "n": sum(x["n"] for x in checks),
        "per_row_n": sum(x["per_row_n"] for x in checks),
        "numpy_max_abs_q_diff": max(x["numpy_max_abs_q_diff"] for x in checks),
        "single_max_abs_q_diff": max(x["single_max_abs_q_diff"] for x in checks),
    }
    return out
