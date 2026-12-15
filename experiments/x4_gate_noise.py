"""X4: gate-level amplitude estimation on a drifting oracle, with gate noise.

Question.  Does Lemma 2's guarantee hold for the compiled circuit, gate by
gate, when the oracle drifts during the request, and how much depolarizing
noise does the median-of-R request absorb?  X3 answered the first part with
the exact compressed law; here every vote is simulated gate by gate
(qnsb/circuit.py: basis {rz, sx, x, cx}, banditbench 2.1.0
decompositions and noise conventions).

Design fixed before testing on 2026-12-06 (see docs/EXPERIMENTS.md, X4)

* Two-point rewards, sigma = 1/2; requests planned by the reference planner at
  alpha = 0.01 (M, R): eps = 1/4 -> (32, 15), 1/8 -> (64, 15), 1/16 -> (128, 15),
  1/32 -> (256, 15).  Total oracle calls R (2M - 1).
* Paths over the whole request (every vote), total variation D, centre c:
  ramp, and one jump after 3/8 or 5/8 of the rounds; c in {0.30, 0.35, 0.40,
  0.45, 0.55, 0.60, 0.65, 0.70} (c = 1/2 puts the phase on the QPE grid and
  makes every estimate exact; X3's deviation note).
* Study A, drift x noise: eps in {1/8, 1/16, 1/32}; D/eps in {0, 1/4, 1, 2, 4};
  per-gate depolarization p2 in {0, 3e-5, 1e-4, 3e-4, 1e-3} (p1 = p2/10).
* Study B, noise threshold, stationary requests (D = 0): eps in {1/4, ..., 1/32};
  per-gate p2 in {1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2}
  and, as a separate model, per-oracle p in {1e-4, 3e-4, 1e-3, 3e-3, 1e-2,
  3e-2, 1e-1} on the reward qubit after every call.
* Every law is exact for its circuit (density-matrix evolution, ideal
  measurement); the median-of-R law follows from the per-vote laws (votes on
  consecutive rounds, independent measurements).  Reported per request:
      fail_lemma2  P(mu_hat outside [min_t mu_t - eps, max_t mu_t + eps]);
      fail_avg     P(|mu_hat - average mean| > eps);
      mae_avg      E|mu_hat - average mean|;
      tv_ideal     total variation to the noiseless law of the same request;
  and the same for the request's first vote alone (vote1_*).
* Resources per vote (qubits, compiled gates, CX, depth) for M = 8 .. 4096.

Cost: about 15 core-hours, mostly the 9-qubit density matrices of eps = 1/32.

    python experiments/x4_gate_noise.py --smoke          # seconds, local check
    python experiments/x4_gate_noise.py --workers 64     # full design
    python experiments/x4_gate_noise.py --analyze        # summary and figure

Rows are appended to results/x4/x4_requests.partial.csv as jobs finish;
rerunning skips finished jobs.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qnsb import circuit as C  # noqa: E402
from qnsb import qae_drift as Q  # noqa: E402
from qnsb import rowlog as RL  # noqa: E402

# QNSB_RESULTS redirects outputs (e.g. to /scratch/alpine/$USER on a cluster)
OUT = os.path.join(os.environ.get("QNSB_RESULTS", os.path.join(ROOT, "results")), "x4")
FIG = os.path.join(ROOT, "figures", "x4_gate_noise.pdf")
SIGMA = 0.5
ALPHA = 0.01
PLANS = {0.25: (5, 15), 0.125: (6, 15), 0.0625: (7, 15), 0.03125: (8, 15)}  # eps: (m, R)
CENTERS = (0.30, 0.35, 0.40, 0.45, 0.55, 0.60, 0.65, 0.70)
PATHS = ("ramp", "jump@0.375", "jump@0.625")
A_EPS = (0.125, 0.0625, 0.03125)
A_RATIOS = (0.0, 0.25, 1.0, 2.0, 4.0)
A_P2 = (0.0, 3e-5, 1e-4, 3e-4, 1e-3)
B_EPS = (0.25, 0.125, 0.0625, 0.03125)
B_P2 = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2)
B_PORACLE = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
RESOURCE_M = tuple(range(3, 13))

FIELDS = ("study", "eps", "M", "R", "path", "center", "D_over_eps", "D", "noise", "p",
          "fail_lemma2", "fail_avg", "mae_avg", "tv_ideal",
          "vote1_fail_lemma2", "vote1_fail_avg", "vote1_tv_ideal", "seconds")


def path(kind, N, D, center):
    if kind == "ramp":
        return Q.ramp_path(N, center, D)
    return Q.jump_path(N, center, D, float(kind.split("@")[1]))


def jobs(smoke=False):
    """(study, eps, path, center, D/eps, noise model, rate) of every request."""
    out = []
    a_eps, ratios, p2s, centers, paths = A_EPS, A_RATIOS, A_P2, CENTERS, PATHS
    b_eps, b_p2, b_po = B_EPS, B_P2, B_PORACLE
    if smoke:
        a_eps, ratios, p2s, centers, paths = (0.25,), (0.0, 1.0), (0.0, 1e-3), (0.35, 0.6), ("ramp",)
        b_eps, b_p2, b_po = (0.25,), (1e-4, 1e-2), (1e-2,)
    for eps in a_eps:
        for c in centers:
            for ratio in ratios:
                for kind in (paths if ratio > 0 else ("const",)):
                    for p2 in p2s:
                        out.append(("A", eps, kind, c, ratio, "per-gate", p2))
    for eps in b_eps:
        for c in centers:
            for p2 in b_p2:
                out.append(("B", eps, "const", c, 0.0, "per-gate", p2))
            for po in b_po:
                out.append(("B", eps, "const", c, 0.0, "per-oracle", po))
    return out


def _measures(law, f, M, mus, eps):
    mu_hat = Q.decode(f, M, SIGMA)
    lo, hi = mus.min() - eps, mus.max() + eps
    avg = mus.mean()
    return (float(law[(mu_hat < lo - 1e-12) | (mu_hat > hi + 1e-12)].sum()),
            float(law[np.abs(mu_hat - avg) > eps + 1e-12].sum()),
            float((law * np.abs(mu_hat - avg)).sum()))


def _job(args):
    study, eps, kind, center, ratio, noise, rate = args
    t0 = time.time()
    m, R = PLANS[eps]
    M = 2 ** m
    n = 2 * M - 1
    D = ratio * eps
    mus = np.full(R * n, center) if kind == "const" else path(kind, R * n, D, center)
    ps = Q.p_of_mu(mus, SIGMA)
    kw = {"p2": rate} if noise == "per-gate" else {"p_oracle": rate}
    votes, ideal = [], []
    cache = {}
    for r in range(R):
        seg = ps[r * n:(r + 1) * n]
        key = seg.tobytes() if kind == "const" else r       # identical circuits share a law
        if key not in cache:
            cache[key] = (Q.fold(C.vote_law_gates(seg, m, **kw)),
                          Q.fold(Q.ry_vote_law_closed(seg, m)))
        votes.append(cache[key][0])
        ideal.append(cache[key][1])
    f = np.arange(M // 2 + 1)
    law = Q.median_law(votes)
    law_ideal = Q.median_law(ideal)
    fl, fa, mae = _measures(law, f, M, mus, eps)
    v1l, v1a, _ = _measures(votes[0], f, M, mus[:n], eps)
    return {"study": study, "eps": eps, "M": M, "R": R, "path": kind, "center": center,
            "D_over_eps": ratio, "D": D, "noise": noise, "p": rate,
            "fail_lemma2": fl, "fail_avg": fa, "mae_avg": mae,
            "tv_ideal": 0.5 * float(np.abs(law - law_ideal).sum()),
            "vote1_fail_lemma2": v1l, "vote1_fail_avg": v1a,
            "vote1_tv_ideal": 0.5 * float(np.abs(votes[0] - ideal[0]).sum()),
            "seconds": round(time.time() - t0, 3)}


def _key(r):
    return (r["study"], float(r["eps"]), r["path"], float(r["center"]), float(r["D_over_eps"]),
            r["noise"], float(r["p"]))


ID_FIELDS = ("study", "eps", "path", "center", "D_over_eps", "noise", "p")


def read(path_):
    """Parsed rows; rows cut off by a killed run are skipped and rows written
    twice are kept once (qnsb.rowlog)."""
    raw, skipped, repeated = RL.read_rows(path_, ID_FIELDS)
    rows = []
    for r in raw:
        try:
            for k in FIELDS:
                if k not in ("study", "path", "noise") and r.get(k, "") != "":
                    r[k] = float(r[k])
        except ValueError:
            skipped += 1
            continue
        rows.append(r)
    if skipped or repeated:
        print(f"[x4] {os.path.basename(path_)}: ignored {skipped} unreadable and "
              f"{repeated} repeated rows", flush=True)
    return rows


def run(workers=None, smoke=False):
    out = OUT + ("_smoke" if smoke else "")
    os.makedirs(out, exist_ok=True)
    partial = os.path.join(out, "x4_requests.partial.csv")
    todo_all = jobs(smoke)
    cut = RL.repair_tail(partial)
    if cut:
        print(f"[x4] removed a partial last line ({cut} bytes)", flush=True)
    done = {_key(r) for r in read(partial)}
    todo = [j for j in todo_all if (j[0], float(j[1]), j[2], float(j[3]), float(j[4]), j[5],
                                    float(j[6])) not in done]
    # heaviest first: large circuits, drifting (R distinct votes), noisy
    todo.sort(key=lambda j: (-PLANS[j[1]][0], j[2] == "const", j[6] == 0.0))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"[x4] {len(todo_all)} requests, {len(todo_all) - len(todo)} done, {len(todo)} to run "
          f"on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, j) for j in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            RL.append_rows(partial, FIELDS, [fut.result()])
            if i % 50 == 0 or i == len(todo):
                print(f"[x4] {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    res = [C.resources(m) for m in RESOURCE_M]
    with open(os.path.join(out, "x4_resources.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res[0]))
        wr.writeheader()
        wr.writerows(res)
    print("[x4] done", flush=True)


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def _worst(rows, **sel):
    sub = [r for r in rows if all(r[k] == v for k, v in sel.items())]
    return sub


def summary(rows, res, out):
    L = ["# X4: gate-level amplitude estimation under drift and gate noise", "",
         "Every vote is simulated gate by gate (basis rz, sx, x, cx); sigma = 1/2; "
         "alpha = 0.01; R = 15 votes.  Failure probabilities are exact for each circuit "
         "and reported as the worst case over the drift paths and the path centres.", ""]
    L += ["## Resources per vote", "",
          "| M | qubits | oracle calls | gates | CX | depth |", "|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {int(r['M'])} | {int(r['qubits'])} | {int(r['oracle_calls'])} | "
                 f"{int(r['gates'])} | {int(r['cx'])} | {int(r['depth'])} |")
    L += ["", "## Study A: drift and per-gate noise", "",
          "Request failure of Lemma 2's event (worst case); in brackets the same for one vote.", ""]
    for eps in sorted({r["eps"] for r in rows if r["study"] == "A"}, reverse=True):
        M = int(2 ** PLANS[eps][0])
        p2s = sorted({r["p"] for r in rows if r["study"] == "A" and r["eps"] == eps})
        L += [f"### eps = 1/{int(round(1 / eps))} (M = {M})", "",
              "| D/eps | " + " | ".join(f"p2 = {p:g}" for p in p2s) + " |",
              "|---|" + "---|" * len(p2s)]
        for ratio in sorted({r["D_over_eps"] for r in rows if r["study"] == "A"}):
            cells = []
            for p in p2s:
                sub = _worst(rows, study="A", eps=eps, D_over_eps=ratio, p=p)
                if not sub:
                    cells.append("")
                    continue
                cells.append(f"{max(r['fail_lemma2'] for r in sub):.1e} "
                             f"[{max(r['vote1_fail_lemma2'] for r in sub):.2f}]")
            L.append(f"| {ratio:g} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Study B: noise threshold (stationary requests)", ""]
    for noise in ("per-gate", "per-oracle"):
        sub_n = [r for r in rows if r["study"] == "B" and r["noise"] == noise]
        if not sub_n:
            continue
        ps = sorted({r["p"] for r in sub_n})
        L += [f"### {noise} depolarization", "",
              "Request failure (worst case over centres); in brackets one vote.", "",
              "| M | " + " | ".join(f"p = {p:g}" for p in ps) + " |", "|---|" + "---|" * len(ps)]
        for eps in sorted({r["eps"] for r in sub_n}, reverse=True):
            cells = []
            for p in ps:
                sub = [r for r in sub_n if r["eps"] == eps and r["p"] == p]
                cells.append(f"{max(r['fail_lemma2'] for r in sub):.1e} "
                             f"[{max(r['vote1_fail_lemma2'] for r in sub):.2f}]" if sub else "")
            L.append(f"| {int(2 ** PLANS[eps][0])} | " + " | ".join(cells) + " |")
        L.append("")
        # largest tested rate at which the request still meets alpha
        L.append("Largest tested rate with request failure <= alpha at every centre:")
        L.append("")
        for eps in sorted({r["eps"] for r in sub_n}, reverse=True):
            ok = [p for p in ps if all(r["fail_lemma2"] <= ALPHA for r in sub_n
                                       if r["eps"] == eps and r["p"] == p)]
            best = max(ok) if ok else None
            L.append(f"- M = {int(2 ** PLANS[eps][0])}: {best:g}" if best else
                     f"- M = {int(2 ** PLANS[eps][0])}: none of the tested rates")
        L.append("")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "x4_summary.md"), "w") as f:
        f.write(text)
    return text


def _pow10(p):
    """3e-05 -> $3\\times10^{-5}$, 1e-04 -> $10^{-4}$ (legend labels)"""
    m, e = f"{p:.0e}".split("e")
    m, e = int(float(m)), int(e)
    return rf"$10^{{{e}}}$" if m == 1 else rf"${m}\times10^{{{e}}}$"


def figure(rows, path_=FIG):
    from qnsb import plotting as P
    P.style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(P.FULL_WIDTH, 2.35), gridspec_kw={"wspace": 0.28})
    floor = 1e-12
    # (a) drift x noise at eps = 1/16
    ax = axes[0]
    eps_a = 0.0625 if any(r["eps"] == 0.0625 for r in rows if r["study"] == "A") else \
        max(r["eps"] for r in rows if r["study"] == "A")
    ratios = sorted({r["D_over_eps"] for r in rows if r["study"] == "A"})
    xr = [x for x in ratios if x > 0]
    x0 = xr[0] / 4 if xr else 0.0625
    p2s = sorted({r["p"] for r in rows if r["study"] == "A" and r["eps"] == eps_a})
    ramp = ["#9c9c9c"] + list(P.BLUE_RAMP)
    for i, p in enumerate(p2s):
        ys = [max(r["fail_lemma2"] for r in _worst(rows, study="A", eps=eps_a, D_over_eps=x, p=p))
              for x in ratios]
        xs = [x0] + xr
        lab = "0" if p == 0 else _pow10(p)
        ax.plot(xs, np.maximum(ys, floor), color=ramp[min(i, len(ramp) - 1)], marker="o",
                ms=3.5, label=lab)
    ax.axhline(ALPHA, color=P.GRAY, lw=0.8, ls="--")
    ax.text(0.02, ALPHA * 1.8, r"$\alpha$", color=P.GRAY, transform=ax.get_yaxis_transform())
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([x0] + xr)
    ax.set_xticklabels(["0"] + [f"{x:g}" for x in xr])
    ax.set_xlabel(r"drift during the request, $D/\varepsilon$")
    ax.set_ylabel("request failure (worst case)")
    ax.set_title(rf"(a) drift and gate noise, $M={int(2 ** PLANS[eps_a][0])}$", loc="left")
    # below the curves, in three columns: the lower-left corner is empty at every drift
    ax.legend(title=r"$p_2$", loc="lower left", ncol=3, fontsize=7, title_fontsize=7,
              handlelength=1.2, columnspacing=0.8, labelspacing=0.25, handletextpad=0.4,
              borderaxespad=0.2)
    # (b) threshold: stationary, per-gate, failure vs p2 for each M
    ax = axes[1]
    sub_b = [r for r in rows if r["study"] == "B" and r["noise"] == "per-gate"]
    epss = sorted({r["eps"] for r in sub_b}, reverse=True)
    cols = list(P.BLUE_RAMP)
    for i, eps in enumerate(epss):
        ps = sorted({r["p"] for r in sub_b if r["eps"] == eps})
        ys = [max(r["fail_lemma2"] for r in sub_b if r["eps"] == eps and r["p"] == p) for p in ps]
        ax.plot(ps, np.maximum(ys, floor), color=cols[min(i, len(cols) - 1)], marker="o", ms=3.5,
                label=rf"$M={int(2 ** PLANS[eps][0])}$")
    ax.axhline(ALPHA, color=P.GRAY, lw=0.8, ls="--")
    ax.text(0.02, ALPHA * 1.8, r"$\alpha$", color=P.GRAY, transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"per-gate depolarizing rate $p_2$ ($p_1=p_2/10$)")
    ax.set_title("(b) noise threshold, stationary oracle", loc="left")
    ax.legend(loc="lower right", fontsize=7, handlelength=1.4)
    for a in axes:
        a.set_ylim(floor / 3, 3)
    P.save(fig, path_)
    plt.close(fig)


def analyze(smoke=False):
    out = OUT + ("_smoke" if smoke else "")
    rows = read(os.path.join(out, "x4_requests.partial.csv"))
    with open(os.path.join(out, "x4_resources.csv"), newline="") as f:
        res = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    print(summary(rows, res, out))
    figure(rows, FIG if not smoke else os.path.join(out, "x4_gate_noise.pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny grid into results/x4_smoke")
    ap.add_argument("--analyze", action="store_true", help="summary and figure from saved rows")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.smoke)
    else:
        run(a.workers, a.smoke)
