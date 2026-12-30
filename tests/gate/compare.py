"""compare.py - judges a change of a number format: compares what qwen4_gate_run wrote for it with a reference.

usage: python tests/gate/compare.py --ref <folder> --cand <folder> [--forced] [--all-changes] [--null <folder>]...
                                    [--docs <regex>] [--resamples n] [--block n]

--ref          the reference's files, normally tests/gate/ref: the weights in the checkpoint's formats
--cand         the change's files, written by qwen4_gate_run --ref <the same reference folder>
--forced       the change was run with the reference's experts (qwen4_gate_run --force): the precise comparison
--all-changes  the bounds for all changes together instead of those for one
--null         files of a run with one weight changed by one ulp (qwen4_gate_run --null): how much is only chaos
--docs         only the documents whose name matches, to see where a loss comes from

Exits 0 when all bounds hold, else 1. A change passes when it does so twice, with --forced and without.

Why two runs. The router takes the 8 best experts, and near a tie the smallest change takes another one, which moves
every later position of the text. One weight changed by one ulp gives a mean KLD of 0.13 and another first choice at
11 % of the positions; with the reference's experts replayed it gives 0.0007. So the closeness to the reference is
judged with the experts replayed. Without, only what chaos leaves alone has a bound: the loss on the replies' own
tokens, and the steps at which the recorded reply was sure.

Per position, over the reference's 256 most likely ids and the rest as one: the KL divergence of the change from the
reference, whether the first choice is the same, and the loss on the text's true next token (the change's minus the
reference's). Positions with the same text before them count once: several documents share their beginning. The bounds
hold for the end of a 95 % interval from a bootstrap, over blocks of 32 positions with --forced and over whole
documents without, because there one document is one trajectory.
"""
import json
import os
import re
import struct
import sys

import numpy as np

K_EXPECTED = 256
SETS = ["chat", "score", "copy", "agent"]
GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "golden", "engine")
BLOCK_FREE, BLOCK_FORCED = 0, 32   # what the bootstrap draws: 0 = whole documents, else positions in a row
SEED = 1
QSA_FULL = 2048   # up to here QSA reads every earlier position; beyond, what it selects is free also with --forced


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"NBGATE01":
        raise SystemExit(f"{path}: not a gate file")
    k, nd, flags, ml = struct.unpack_from("<4I", data, 8)
    if k != K_EXPECTED:
        raise SystemExit(f"{path}: K = {k}")
    pos = 24
    meta = json.loads(data[pos:pos + ml].decode("utf-8"))
    pos += ml
    docs = []
    for _ in range(nd):
        (nl,) = struct.unpack_from("<I", data, pos)
        pos += 4
        name = data[pos:pos + nl].decode("utf-8")
        pos += nl
        (n,) = struct.unpack_from("<I", data, pos)
        pos += 4
        toks = np.frombuffer(data, np.int32, n, pos)
        pos += 4 * n
        docs.append({"name": name, "tokens": toks})

    def arr(dtype, count):
        nonlocal pos
        a = np.frombuffer(data, dtype, count, pos)
        pos += a.nbytes
        return a

    for d in docs:
        n = len(d["tokens"])
        d["top_id"] = arr(np.int32, n * k).reshape(n, k)
        d["top_lp"] = arr(np.float32, n * k).reshape(n, k).astype(np.float64)
        d["rest"] = arr(np.float32, n).astype(np.float64)
        d["next_lp"] = arr(np.float32, n).astype(np.float64)
        if flags & 1:
            d["g_lp"] = arr(np.float32, n * k).reshape(n, k).astype(np.float64)
            d["g_rest"] = arr(np.float32, n).astype(np.float64)
    if pos != len(data):
        raise SystemExit(f"{path}: {len(data) - pos} bytes left over")
    return meta, docs


def consistency(path, docs):
    worst_sum, unsorted = 0.0, 0
    for d in docs:
        s = np.exp(d["top_lp"]).sum(axis=1) + d["rest"]
        worst_sum = max(worst_sum, float(np.abs(s - 1).max()))
        unsorted += int((np.diff(d["top_lp"], axis=1) > 0).sum())
    ok = worst_sum < 1e-3 and unsorted == 0
    print(f"  {path}: probability mass sums to 1 within {worst_sum:.1e}, {unsorted} unsorted entries: {'ok' if ok else 'FAIL'}")
    return ok


def gathered_ids_check(F, C, tol=1e-4):
    """The candidate must have been run with this reference: with another one's ids the divergence is over other tokens
    and looks too low. The files do not name the ids. But where one of the reference's ids is also among the
    candidate's own 256, both log-probabilities must be the same. Returns (compared, share that differs)."""
    n_cmp, n_bad = 0, 0
    for f, c in zip(F, C):
        if "g_lp" not in c:
            continue
        order = np.argsort(c["top_id"], axis=1, kind="stable")
        ids = np.take_along_axis(c["top_id"], order, axis=1)
        lps = np.take_along_axis(c["top_lp"], order, axis=1)
        j = np.clip(np.array([np.searchsorted(ids[r], f["top_id"][r]) for r in range(len(ids))]), 0, ids.shape[1] - 1)
        hit = np.take_along_axis(ids, j, axis=1) == f["top_id"]
        own = np.take_along_axis(lps, j, axis=1)
        g = c["g_lp"]
        ok = np.isfinite(g) & np.isfinite(own)
        m = hit & ok
        n_cmp += int(m.sum())
        n_bad += int((m & (np.abs(g - own) > tol)).sum())
    return n_cmp, (n_bad / n_cmp if n_cmp else 0.0)


def per_doc(F, C):
    """Per document: arrays of per-position values (KLD, agree, decided, agree where decided, dNLL valid, dNLL)."""
    out = []
    for f, c in zip(F, C):
        if f["name"] != c["name"] or not np.array_equal(f["tokens"], c["tokens"]):
            raise SystemExit(f"documents differ: {f['name']} / {c['name']}")
        if "g_lp" not in c:
            raise SystemExit(f"{c['name']}: the candidate was not run with qwen4_gate_run --ref")
        pf = np.exp(f["top_lp"])
        lpc = np.maximum(c["g_lp"], -1e30)
        kld = (pf * (f["top_lp"] - lpc)).sum(axis=1)
        rf, rc = f["rest"], c["g_rest"]
        with np.errstate(divide="ignore", invalid="ignore"):
            tail = np.where(rf > 0, rf * (np.log(np.maximum(rf, 1e-300)) - np.log(np.maximum(rc, 1e-300))), 0.0)
        kld = kld + tail
        agree = (c["top_id"][:, 0] == f["top_id"][:, 0]).astype(np.float64)
        margin = f["top_lp"][:, 0] - f["top_lp"][:, 1]
        decided = margin >= 1.0
        sure = decided & (f["top_lp"][:, 0] >= np.log(0.5))   # and its first choice has p >= 0.5
        valid = np.isfinite(f["next_lp"]) & np.isfinite(c["next_lp"])
        dnll = np.where(valid, -(c["next_lp"]) + f["next_lp"], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):   # entropy over the same partition, C minus F
            ent = lambda lp, r: -(np.exp(lp) * lp).sum(axis=1) - np.where(r > 0, r * np.log(np.maximum(r, 1e-300)), 0.0)  # noqa: E731
            dh = ent(lpc, rc) - ent(f["top_lp"].astype(np.float64), rf)
        out.append({"kld": kld, "agree": agree, "decided": decided, "sure": sure, "valid": valid, "dnll": dnll, "dh": dh})
    return out


def prompt_length(name):
    path = os.path.join(GOLDEN, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return len(json.load(f)["prompt"]["token_ids"])


def load_dir(d, files):
    docs, metas = [], []
    for fn in files:
        m, x = read(os.path.join(d, fn))
        docs += x
        metas.append(m)
    return metas, docs


def first_seen(F):
    """Per document: True where the text up to the next token appears for the first time. Documents that share their
    beginning give the same bits there, which would otherwise count several times and look independent."""
    seen, out = set(), []
    for f in F:
        t = [int(x) for x in f["tokens"]] + [-1]
        h, m = 0, np.zeros(len(f["tokens"]), bool)
        for i in range(len(f["tokens"])):
            h = (h * 1000003 + t[i] + 2) % ((1 << 61) - 1)
            key = (h, t[i + 1])
            m[i] = key not in seen
            seen.add(key)
        out.append(m)
    return out


def units(F, C, D, block):
    """The sums of every block of positions, for the bootstrap to draw from."""
    rows = []
    for f, c, d, u in zip(F, C, D, first_seen(F)):
        n = len(f["tokens"])
        P = prompt_length(f["name"])
        out_mask = np.zeros(n, bool)
        if P is not None:
            out_mask[max(P - 1, 0):] = True
        for b in range(0, n, block or max(n, 1)):
            s = slice(b, min(n, b + (block or max(n, 1))))
            k = u[s]
            if not k.any():
                continue
            v, o = d["valid"][s] & k, out_mask[s] & k
            e = (np.arange(s.start, s.stop) < QSA_FULL) & k
            rows.append({
                "n": k.sum(), "kld": d["kld"][s][k].sum(), "agree": d["agree"][s][k].sum(),
                "dec": d["decided"][s][k].sum(), "dec_agree": (d["agree"][s] * d["decided"][s])[k].sum(),
                "sure": d["sure"][s][k].sum(), "sure_agree": (d["agree"][s] * d["sure"][s])[k].sum(),
                "nv": v.sum(), "dnll": d["dnll"][s][v].sum(),
                "no": o.sum(), "kld_o": d["kld"][s][o].sum(), "nvo": (v & o).sum(), "dnll_o": d["dnll"][s][v & o].sum(),
                "ne": e.sum(), "kld_e": d["kld"][s][e].sum(),
            })
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows], np.float64) for k in keys}


def stats(U, idx=None):
    g = (lambda k: U[k]) if idx is None else (lambda k: U[k][idx])
    return {
        "mean KLD": g("kld").sum() / g("n").sum(),
        "mean KLD, output positions": g("kld_o").sum() / max(g("no").sum(), 1),
        f"mean KLD, positions < {QSA_FULL}": g("kld_e").sum() / max(g("ne").sum(), 1),
        "top-1 agreement": g("agree").sum() / g("n").sum(),
        "top-1 agreement, margin >= 1": g("dec_agree").sum() / max(g("dec").sum(), 1),
        "top-1 agreement, decided": g("sure_agree").sum() / max(g("sure").sum(), 1),
        "delta NLL": g("dnll").sum() / max(g("nv").sum(), 1),
        "delta NLL, output positions": g("dnll_o").sum() / max(g("nvo").sum(), 1),
    }


def bootstrap(U, resamples, floors=()):
    """Draws blocks; with --null also the ratio of the mean KLD to that of the null runs over the same blocks."""
    rng = np.random.default_rng(SEED)
    nb = len(U["n"])
    boot = []
    for _ in range(resamples):
        idx = rng.integers(0, nb, nb)
        b = stats(U, idx)
        if floors:
            fs = [stats(N, idx) for N in floors]
            for k in ("mean KLD", "mean KLD, output positions"):
                b[k + " / null runs"] = b[k] / max(np.mean([f[k] for f in fs]), 1e-30)
        boot.append(b)
    return {k: np.array([b[k] for b in boot]) for k in boot[0]}


def safe_steps(F, C):
    """The steps at which the recorded reply was sure (a margin of at least 1): (reference right, lost, gained)."""
    right = lost = gained = 0
    for f, c in zip(F, C):
        path = os.path.join(GOLDEN, f["name"] + ".json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            g = json.load(fh)
        safe = (g.get("output") or {}).get("safe") or {}
        P = len(g["prompt"]["token_ids"])
        for s, e in zip(safe.get("positions", []), safe.get("expected_ids", [])):
            p = P - 1 + s
            if p >= len(f["tokens"]):
                continue
            fr, cr = f["top_id"][p, 0] == e, c["top_id"][p, 0] == e
            right += fr
            lost += fr and not cr
            gained += cr and not fr
    return right, lost, gained


POSITION_RANGES = [(0, 64), (64, 512), (512, 2048), (2048, 4096), (4096, 1 << 30)]


def by_position(D, F):
    """The loss per range of positions, which shows a loss that grows with the context, and in brackets the change of
    the entropy (negative: the candidate is surer than the reference)."""
    parts = []
    for lo, hi in POSITION_RANGES:
        s = h = n = 0.0
        for d, u in zip(D, first_seen(F)):
            p = np.arange(len(u))
            m = u & d["valid"] & (p >= lo) & (p < hi)
            s += d["dnll"][m].sum()
            h += d["dh"][m].sum()
            n += m.sum()
        parts.append(f"{lo}-{hi if hi < (1 << 30) else ''}: {s / max(n, 1):+.4f} [{h / max(n, 1):+.4f}] ({int(n)})")
    return ", ".join(parts)


def gate(argv):
    def opt(name, many=False):
        vals = [argv[i + 1] for i, a in enumerate(argv) if a == name and i + 1 < len(argv)]
        return vals if many else (vals[0] if vals else None)

    forced, all_changes = "--forced" in argv, "--all-changes" in argv
    ref, cand, nulls = opt("--ref"), opt("--cand"), opt("--null", True)
    resamples = int(opt("--resamples") or 2000)
    if not ref or not cand:
        print(__doc__)
        return 2
    files = [f"{s}.bin" for s in SETS if os.path.exists(os.path.join(cand, f"{s}.bin"))] or ["trace.bin"]
    mf, F = load_dir(ref, files)
    mc, C = load_dir(cand, files)
    if opt("--docs"):
        keep = [i for i, f in enumerate(F) if re.search(opt("--docs"), f["name"])]
        F, C = [F[i] for i in keep], [C[i] for i in keep]
    ok = consistency(ref, F) & consistency(cand, C)
    ncmp, bad = gathered_ids_check(F, C)
    if bad > 0.01:
        raise SystemExit(f"{cand}: was run with another reference than {ref} ({bad:.1%} of {ncmp} values differ)")
    print(f"  {cand}: run with this reference ({ncmp} values checked, {bad:.2%} differ): ok")
    print(f"reference: {mf[0]['form']}; candidate: {mc[0]['form']}; {', '.join(files)}")
    D = per_doc(F, C)
    block = int(opt("--block") or (BLOCK_FORCED if forced else BLOCK_FREE))
    U = units(F, C, D, block)
    floors = []
    for nd in ([] if forced else nulls):
        _, N = load_dir(nd, files)
        floors.append(units(F, N, per_doc(F, N), block))
    point = stats(U)
    boot = bootstrap(U, resamples, floors)
    upper = lambda k: float(np.percentile(boot[k], 95))   # noqa: E731
    lower = lambda k: float(np.percentile(boot[k], 5))    # noqa: E731
    npos, nblk = int(U["n"].sum()), len(U["n"])
    print(f"{len(D)} documents, {npos} positions ({int(U['no'].sum())} after the prompt, {int(U['dec'].sum())} with a "
          f"margin >= 1.0, {int(U['sure'].sum())} decided: margin >= 1.0 and p >= 0.5), {nblk} {'blocks of <= ' + str(block) if block else 'documents'} as bootstrap units, {resamples} bootstrap resamples; "
          f"{'the experts of the reference' if forced else 'its own experts'}{', bounds for all changes' if all_changes else ''}")
    checks = []
    if forced:
        ke = f"mean KLD, positions < {QSA_FULL}"
        kl = np.concatenate([d["kld"][u & (np.arange(len(u)) < QSA_FULL)] for d, u in zip(D, first_seen(F))])
        p99 = float(np.percentile(kl, 99))
        checks += [
            (ke, point[ke], upper(ke), "<=", 0.02 if all_changes else 0.005),
            (f"p99 KLD, positions < {QSA_FULL}", p99, p99, "<=", 0.2 if all_changes else 0.05),
            ("top-1 agreement, decided (point)", point["top-1 agreement, decided"],
             point["top-1 agreement, decided"], ">=", 0.995 if all_changes else 0.999),
            ("delta NLL", point["delta NLL"], upper("delta NLL"), "<=", 0.01 if all_changes else 0.003),
        ]
    else:
        checks.append(("delta NLL, output positions", point["delta NLL, output positions"],
                       upper("delta NLL, output positions"), "<=", 0.02 if all_changes else 0.01))
        for k in ("mean KLD", "mean KLD, output positions"):
            if floors:
                fl = [stats(N)[k] for N in floors]
                point[k + " / null runs"] = point[k] / np.mean(fl)
                print(f"  null runs {k}: {np.mean(fl):.5f} ({len(fl)} null runs: {', '.join(f'{x:.4f}' for x in fl)})")
        right, lost, gained = safe_steps(F, C)
        if right:
            share = lost / right
            checks.append((f"sure steps the reference gets right ({right}) that are lost", share, share, "<=", 0.01 if all_changes else 0.005))
            print(f"  sure steps: right in the reference {right}, lost {lost}, gained {gained}")
    for k in ("mean KLD", "mean KLD / null runs", f"mean KLD, positions < {QSA_FULL}", "mean KLD, output positions",
              "mean KLD, output positions / null runs",
              "top-1 agreement", "top-1 agreement, margin >= 1", "top-1 agreement, decided", "delta NLL",
              "delta NLL, output positions"):
        if k in point and not any(c[0] == k for c in checks):
            print(f"  {k:44s} {point[k]:+10.5f}   90% interval [{lower(k):+.5f}, {upper(k):+.5f}]   (no bound)")
    print("  delta NLL by position (no bound): " + by_position(D, F))
    for name, v, bound, op, lim in checks:
        good = bound <= lim if op == "<=" else bound >= lim
        ok &= good
        print(f"  {name:44s} {v:+10.5f}   95% bound {bound:+10.5f}   {op} {lim:<7}  {'ok' if good else 'FAIL'}")
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(gate(sys.argv[1:]))
