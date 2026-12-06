import math
import os
import time
from collections import Counter


def count_naive(a, b, c):
    ans = 0
    for y in range(b):
        val = 1 % b
        for _ in range(y):
            val = (val * a) % b
        if val == c:
            ans += 1
    return ans


def count_fastpow(a, b, c):
    ans = 0
    for y in range(b):
        if pow(a, y, b) == c:
            ans += 1
    return ans


def count_iter(a, b, c):
    ans = 0
    cur = 1 % b
    for _ in range(b):
        if cur == c:
            ans += 1
        cur = (cur * a) % b
    return ans


def make_sparse_y(b, k=500):
    ys = set()
    for i in range(k):
        ys.add((i * (b - 1)) // (k - 1))
    return sorted(ys)


def count_sp_naive(a, b, c, k=500):
    ys = make_sparse_y(b, k)
    ans = 0
    for y in ys:
        val = 1 % b
        for _ in range(y):
            val = (val * a) % b
        if val == c:
            ans += 1
    return ans


def count_sp_fastpow(a, b, c, k=500):
    ys = make_sparse_y(b, k)
    ans = 0
    for y in ys:
        if pow(a, y, b) == c:
            ans += 1
    return ans


def count_sp_iter(a, b, c, k=500):
    ys = set(make_sparse_y(b, k))
    ans = 0
    cur = 1 % b
    for y in range(b):
        if y in ys and cur == c:
            ans += 1
        cur = (cur * a) % b
    return ans


def get_neighbors(a, b, c):
    res = [
        ("a+1", ((a + 1) % b, b, c)),
        ("a-1", ((a - 1) % b, b, c)),
        ("c+1", (a, b, (c + 1) % b)),
        ("c-1", (a, b, (c - 1) % b)),
        ("b+1", (a % (b + 1), b + 1, c % (b + 1))),
    ]
    if b - 1 >= 2:
        res.append(("b-1", (a % (b - 1), b - 1, c % (b - 1))))
    return res


def calc_s(p, p2, n1, n2):
    a, b, c = p
    a2, b2, c2 = p2
    den = max(
        abs(a2 - a) / max(abs(a), 1),
        abs(b2 - b) / max(abs(b), 1),
        abs(c2 - c) / max(abs(c), 1),
    )
    if den == 0.0:
        return None
    return (abs(n2 - n1) / max(abs(n1), 1)) / den


def calc_kappa(p, n_func):
    a, b, c = p
    n1 = n_func(a, b, c)
    best_s = 0.0
    worst = None
    for label, p2 in get_neighbors(a, b, c):
        n2 = n_func(*p2)
        s = calc_s(p, p2, n1, n2)
        if s is not None and s > best_s:
            best_s = s
            worst = (label, p2, n1, n2)
    return best_s, worst


def bench(fn, a, b, c, repeats=1):
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(a, b, c)
    return (time.perf_counter() - t0) / repeats


# наклон прямой по МНК в log-log, чтобы не тащить numpy в лабу 1
def log_slope(xs, ys):
    lx = [math.log10(x) for x in xs]
    ly = [math.log10(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    den = sum((x - mx) ** 2 for x in lx)
    return num / den


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out = {}

    check_list = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1)]
    check_table = []
    for a, b, c in check_list:
        r1 = count_naive(a, b, c)
        r2 = count_fastpow(a, b, c)
        r3 = count_iter(a, b, c)
        assert r1 == r2 == r3
        check_table.append({"a": a, "b": b, "c": c, "naive": r1, "fastpow": r2, "iter": r3})
    out["check_table"] = check_table
    print("6.1 ok:", check_table)

    bs = [100, 300, 1000, 3000, 10000]
    timings = []
    for b in bs:
        rep_f = 10 if b <= 3000 else 3
        rep_n = 5 if b <= 1000 else 1
        t_n = bench(count_naive, 2, b, 1, rep_n)
        t_f = bench(count_fastpow, 2, b, 1, rep_f)
        t_i = bench(count_iter, 2, b, 1, rep_f)
        timings.append({"b": b, "naive": t_n, "fastpow": t_f, "iter": t_i})
        print(f"b={b}: naive={t_n:.6f}, fastpow={t_f:.6f}, iter={t_i:.6f}")
    out["timings_full"] = timings

    slopes = {}
    for k in ["naive", "fastpow", "iter"]:
        slopes[k] = log_slope([r["b"] for r in timings], [r[k] for r in timings])
    out["slopes_full"] = slopes
    ratio_10k = timings[-1]["naive"] / timings[-1]["iter"]
    out["ratio_10k_naive_iter"] = ratio_10k
    out["extrap_1e5_naive_s"] = timings[-1]["naive"] * 100
    print("slopes:", slopes, "ratio:", round(ratio_10k, 1))

    jumps_c = []
    for b in [7, 11, 13, 17]:
        for a in [2, 3, 5]:
            for c in range(b):
                n1 = count_iter(a, b, c)
                n2 = count_iter(a, b, (c + 1) % b)
                if abs(n2 - n1) >= 2 or (n1 == 0) != (n2 == 0):
                    jumps_c.append({"a": a, "b": b, "c": c, "N_c": n1, "N_c1": n2, "diff": n2 - n1})
    out["jumps_c_max"] = sorted(jumps_c, key=lambda r: abs(r["diff"]), reverse=True)[:8]

    jumps_a, jumps_b = [], []
    for b in [7, 11, 13, 17]:
        for a in [2, 3, 5]:
            for c in range(b):
                n1 = count_iter(a, b, c)
                for da in (-1, 1):
                    a2 = (a + da) % b
                    n2 = count_iter(a2, b, c)
                    if abs(n2 - n1) >= 2 or (n1 == 0) != (n2 == 0):
                        jumps_a.append({"a": a, "b": b, "c": c, "a2": a2, "N1": n1, "N2": n2, "diff": n2 - n1})
                for db in (-1, 1):
                    b2 = b + db
                    a2, c2 = a % b2, c % b2
                    n2 = count_iter(a2, b2, c2)
                    if abs(n2 - n1) >= 2 or (n1 == 0) != (n2 == 0):
                        jumps_b.append({"a": a, "b": b, "c": c, "b2": b2, "a2": a2, "c2": c2, "N1": n1, "N2": n2, "diff": n2 - n1})
    out["jumps_a_max"] = sorted(jumps_a, key=lambda r: abs(r["diff"]), reverse=True)[:8]
    out["jumps_b_max"] = sorted(jumps_b, key=lambda r: abs(r["diff"]), reverse=True)[:8]

    pts10 = [
        (2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1),
        (1, 13, 1), (1, 13, 2), (2, 17, 1), (5, 13, 0), (4, 15, 4),
    ]
    res10 = []
    for p in pts10:
        n1 = count_iter(*p)
        kv, info = calc_kappa(p, count_iter)
        res10.append({"p": p, "N": n1, "kappa": kv, "worst": info})
    out["pts_10"] = res10

    zero_pos = []
    for a in range(7):
        for c in range(7):
            if count_iter(a, 7, c) == 0:
                for label, p2 in get_neighbors(a, 7, c):
                    if max(abs(p2[0] - a), abs(p2[1] - 7), abs(p2[2] - c)) > 1:
                        continue
                    n2 = count_iter(*p2)
                    if n2 > 0:
                        s = calc_s((a, 7, c), p2, 0, n2)
                        zero_pos.append({"p": (a, 7, c), "p2": p2, "label": label, "N1": 0, "N2": n2, "S_reg": s})
                        break
            if len(zero_pos) >= 5:
                break
        if len(zero_pos) >= 5:
            break
    out["zero_to_pos"] = zero_pos

    # кэшируем N для b<=51, чтобы не гонять лишний раз
    cache = {}
    for b in range(2, 52):
        for a in range(b):
            cnts = [0] * b
            cur = 1 % b
            for _ in range(b):
                cnts[cur] += 1
                cur = (cur * a) % b
            for c in range(b):
                cache[(a, b, c)] = cnts[c]

    def n_cached(a, b, c):
        return cache[(a, b, c)]

    total_pts = 0
    cnt0, cnt2 = 0, 0
    hist = Counter()
    max_k = -1.0
    max_info = None
    stable_pt = None
    fracs = []

    for b in range(2, 51):
        changed = 0
        for a in range(b):
            for c in range(b):
                total_pts += 1
                n1 = cache[(a, b, c)]
                hist[n1] += 1
                if n1 == 0:
                    cnt0 += 1
                if n1 >= 2:
                    cnt2 += 1
                kv, info = calc_kappa((a, b, c), n_cached)
                if kv > max_k:
                    max_k = kv
                    max_info = {"p": (a, b, c), "N": n1, "kappa": kv, "worst": info}
                if kv == 0.0 and stable_pt is None and b >= 5:
                    stable_pt = {"p": (a, b, c), "N": n1}
                if any(cache[p2] != n1 for _, p2 in get_neighbors(a, b, c)):
                    changed += 1
        fracs.append({"b": b, "frac": changed / (b * b)})

    out["mini_study"] = {
        "total_pts": total_pts,
        "cnt_n0": cnt0,
        "cnt_nge2": cnt2,
        "max_kappa": max_info,
        "stable_example": stable_pt,
        "hist_n": dict(sorted(hist.items())),
        "frac_changed_by_b": fracs,
    }
    print(f"b<=50: pts={total_pts}, N=0:{cnt0}, N>=2:{cnt2}, max_kappa={max_k:.2f}")

    sp_checks = []
    for b in [500, 2000, 10000, 100000]:
        for a, c in [(2, 1), (3, 5), (0, 0), (1, 1)]:
            r1 = count_sp_naive(a, b, c)
            r2 = count_sp_fastpow(a, b, c)
            r3 = count_sp_iter(a, b, c)
            assert r1 == r2 == r3
            sp_checks.append({"a": a, "b": b, "c": c, "naive": r1, "fastpow": r2, "iter": r3})
    out["sp_checks"] = sp_checks

    # не запускаем больше минуты (naive при b>=1e7, iter при b>=1e9)
    sp_timings = []
    for b in [10**3, 10**5, 10**7, 10**9, 10**12, 10**15]:
        tn = bench(count_sp_naive, 2, b, 1) if b <= 10**5 else None
        tf = bench(count_sp_fastpow, 2, b, 1, 10 if b <= 10**7 else 5)
        ti = bench(count_sp_iter, 2, b, 1) if b <= 10**7 else None
        sp_timings.append({"b": b, "naive": tn, "fastpow": tf, "iter": ti})
        print(f"sparse b={b}: naive={tn}, fastpow={tf:.6f}, iter={ti}")
    out["timings_sp"] = sp_timings

    sp_kappa = []
    for b in [10**6, 10**9, 10**12]:
        for a, c in [(2, 1), (1, 1), (0, 1)]:
            kv, info = calc_kappa((a, b, c), count_sp_fastpow)
            sp_kappa.append({"p": (a, b, c), "N_sp": count_sp_fastpow(a, b, c), "kappa": kv, "worst": info})
    out["sp_kappa"] = sp_kappa

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    b_x = [r["b"] for r in timings]
    ax.loglog(b_x, [r["naive"] for r in timings], "o-", label=f"count_naive (наклон ~ {slopes['naive']:.2f})")
    ax.loglog(b_x, [r["fastpow"] for r in timings], "s-", label=f"count_fastpow (наклон ~ {slopes['fastpow']:.2f})")
    ax.loglog(b_x, [r["iter"] for r in timings], "^-", label=f"count_iter (наклон ~ {slopes['iter']:.2f})")
    ax.set_xlabel("b")
    ax.set_ylabel("Время, с")
    ax.set_title("Время работы на полном диапазоне (a=2, c=1)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "lab1_full_timings.png"))
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ns = sorted(hist.keys())
    ax1.bar(ns, [hist[n] for n in ns])
    ax1.set_yscale("log")
    ax1.set_xlabel("N(a, b, c)")
    ax1.set_ylabel("Число точек (log)")
    ax1.set_title("Распределение N при b <= 50")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax2.plot([r["b"] for r in fracs], [r["frac"] for r in fracs], "o-", markersize=3)
    ax2.set_xlabel("b")
    ax2.set_ylabel("Доля точек с dN != 0")
    ax2.set_title("Доля неустойчивых точек при b <= 50")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "lab1_mini_study.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    for k, lbl, mk in [("naive", "count_sp_naive", "o-"), ("fastpow", "count_sp_fastpow", "s-"), ("iter", "count_sp_iter", "^-")]:
        px = [r["b"] for r in sp_timings if r[k] is not None]
        py = [r[k] for r in sp_timings if r[k] is not None]
        ax.loglog(px, py, mk, label=lbl)
    ax.set_xlabel("b")
    ax.set_ylabel("Время, с")
    ax.set_title("Разреженная модель (k=500, a=2, c=1)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "lab1_sparse_timings.png"))
    plt.close(fig)

    print("lab1 done")


if __name__ == "__main__":
    main()
