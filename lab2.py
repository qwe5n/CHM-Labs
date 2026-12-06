import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

plt.rcParams["font.family"] = "DejaVu Sans"


class FuncWrap:
    def __init__(self, f, budget=None):
        self.f = f
        self.budget = budget
        self.cache = {}
        self.nf = 0

    def __call__(self, x):
        if x in self.cache:
            return self.cache[x]
        if self.budget is not None and self.nf >= self.budget:
            raise RuntimeError("budget exceeded")
        val = float(self.f(x))
        self.cache[x] = val
        self.nf += 1
        return val


def make_res(name, wrap, a, b, iters, reason, hist, probes, steps=None, x_best=None):
    x_hat = 0.5 * (a + b) if x_best is None else x_best
    if (x_hat in wrap.cache) or (wrap.budget is None) or (wrap.nf < wrap.budget):
        f_hat = wrap(x_hat)
    else:
        f_hat = wrap.cache[min(wrap.cache, key=lambda k: abs(k - x_hat))]
    return {
        "method": name, "x_hat": x_hat, "f_hat": f_hat,
        "interval": (a, b), "len": b - a, "iters": iters,
        "nf": wrap.nf, "reason": reason,
        "hist": hist, "probes": probes, "steps": steps or [],
    }


def grid_search(f, a, b, eps_x=None, budget=None, max_evals=100000):
    fw = FuncWrap(f, budget)
    if eps_x is not None and budget is None:
        n = math.ceil((b - a) / eps_x) + 1
        if n > max_evals:
            return {
                "method": "grid", "x_hat": 0.5 * (a + b), "f_hat": float("nan"),
                "interval": (a, b), "len": b - a, "iters": 0, "nf": n,
                "reason": f"превышен лимит ({n} > {max_evals})",
                "hist": [(a, b)], "probes": [], "steps": [],
            }
    else:
        # 1 вызов в запасе под x_hat
        n = max(2, budget - 1)

    fa = fw(a)
    fb = fw(b)
    xs = np.linspace(a, b, n)
    vals = [fa] + [0.0] * (n - 2) + [fb]
    for i in range(1, n - 1):
        vals[i] = fw(float(xs[i]))

    idx = int(np.argmin(vals))
    a_new = float(xs[max(0, idx - 1)])
    b_new = float(xs[min(n - 1, idx + 1)])
    reason = "точность достигнута" if budget is None else "бюджет исчерпан"
    return make_res("grid", fw, a_new, b_new, 1, reason, [(a, b), (a_new, b_new)], [tuple(float(x) for x in xs[:5])])


def dichotomy(f, a, b, eps_x=None, budget=None, delta=None):
    fw = FuncWrap(f, budget)
    fw(a); fw(b)
    if delta is None:
        delta = (eps_x / 4.0) if eps_x is not None else 1e-7 * (b - a)

    hist = [(a, b)]
    probes = []
    it = 0
    reason = ""

    while True:
        if eps_x is not None and (b - a) <= 2.0 * eps_x:
            reason = "точность достигнута"
            break
        m = 0.5 * (a + b)
        c, d = m - delta, m + delta
        if not (a < c < d < b):
            reason = "ошибка округления"
            break
        need = (0 if c in fw.cache else 1) + (0 if d in fw.cache else 1)
        if budget is not None and fw.nf + need + 1 > budget:
            reason = "бюджет исчерпан"
            break

        fc, fd = fw(c), fw(d)
        probes.append((c, d))
        if fc <= fd:
            b = d
        else:
            a = c
        it += 1
        hist.append((a, b))

    return make_res("dichotomy", fw, a, b, it, reason, hist, probes)


def golden_section(f, a, b, eps_x=None, budget=None):
    tau = (math.sqrt(5.0) - 1.0) / 2.0
    fw = FuncWrap(f, budget)
    fw(a); fw(b)

    hist = [(a, b)]
    probes = []
    it = 0
    reason = ""

    c = b - tau * (b - a)
    d = a + tau * (b - a)
    fc, fd = None, None

    while True:
        if eps_x is not None and (b - a) <= 2.0 * eps_x:
            reason = "точность достигнута"
            break
        if not (a < c < d < b):
            reason = "ошибка округления"
            break
        need = (0 if (fc is not None or c in fw.cache) else 1) + (0 if (fd is not None or d in fw.cache) else 1)
        if budget is not None and fw.nf + need + 1 > budget:
            reason = "бюджет исчерпан"
            break

        if fc is None: fc = fw(c)
        if fd is None: fd = fw(d)
        probes.append((c, d))

        if fc <= fd:
            b = d
            d, fd = c, fc
            c = b - tau * (b - a)
            fc = None
        else:
            a = c
            c, fc = d, fd
            d = a + tau * (b - a)
            fd = None
        it += 1
        hist.append((a, b))

    return make_res("golden", fw, a, b, it, reason, hist, probes)


def fibonacci_search(f, a, b, eps_x=None, budget=None):
    fw = FuncWrap(f, budget)
    fw(a); fw(b)

    fibs = [1, 1]
    if eps_x is not None and budget is None:
        target = (b - a) / (2.0 * eps_x)
        while fibs[-1] < target:
            fibs.append(fibs[-1] + fibs[-2])
        m = len(fibs) - 1
    else:
        # 2 на концах, 1 на x_hat -> максимум budget-3 внутри
        m = max(2, budget - 3)
        while len(fibs) - 1 < m:
            fibs.append(fibs[-1] + fibs[-2])

    hist = [(a, b)]
    probes = []
    it = 0
    if m <= 2:
        return make_res("fibonacci", fw, a, b, 0, "бюджет исчерпан", hist, probes)

    c = a + (fibs[m - 2] / fibs[m]) * (b - a)
    d = a + (fibs[m - 1] / fibs[m]) * (b - a)
    fc, fd = fw(c), fw(d)
    probes.append((c, d))

    reason = "точность достигнута" if budget is None else "бюджет исчерпан"
    for k in range(1, m - 1):
        if eps_x is not None and (b - a) <= 2.0 * eps_x:
            reason = "точность достигнута"
            break
        go_left = fc <= fd
        if go_left:
            b = d
            x_mid, f_mid = c, fc
        else:
            a = c
            x_mid, f_mid = d, fd
        it += 1
        hist.append((a, b))
        if k == m - 2:
            # дошли до длины 2*L0/F_m: известна ровно середина x_mid, делаем сдвиг delta
            if eps_x is not None and (b - a) <= 2.0 * eps_x:
                reason = "точность достигнута"
                break
            delta = 1e-6 * (b - a)
            d_last = min(b - 1e-15, x_mid + delta)
            if x_mid < d_last < b and (budget is None or fw.nf + 2 <= budget):
                fd_last = fw(d_last)
                probes.append((x_mid, d_last))
                if f_mid <= fd_last:
                    b = d_last
                else:
                    a = x_mid
                it += 1
                hist.append((a, b))
            break
        if go_left:
            d, fd = x_mid, f_mid
            c = a + (fibs[m - k - 2] / fibs[m - k]) * (b - a)
            if budget is not None and c not in fw.cache and fw.nf + 2 > budget:
                reason = "бюджет исчерпан"; break
            fc = fw(c)
        else:
            c, fc = x_mid, f_mid
            d = a + (fibs[m - k - 1] / fibs[m - k]) * (b - a)
            if budget is not None and d not in fw.cache and fw.nf + 2 > budget:
                reason = "бюджет исчерпан"; break
            fd = fw(d)
        probes.append((c, d))

    return make_res("fibonacci", fw, a, b, it, reason, hist, probes)


def brent_method(f, a, b, eps_x=1e-4, max_iter=500):
    gold = (3.0 - math.sqrt(5.0)) / 2.0
    wrap = FuncWrap(f)
    wrap(a); wrap(b)

    x = w = v = a + gold * (b - a)
    fx = fw = fv = wrap(x)
    d = e = 0.0

    hist = [(a, b)]
    probes = [(x,)]
    steps = []
    it = 0
    reason = "лимит итераций"

    for _ in range(max_iter):
        m = 0.5 * (a + b)
        tol1 = eps_x
        tol2 = 2.0 * tol1
        if abs(x - m) <= tol2 - 0.5 * (b - a):
            reason = "критерий Брента выполнен"
            break

        took_parab = False
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            e_old = e
            e = d
            # проверяем, что парабола не вылетает и шаг убывает
            if abs(p) < abs(0.5 * q * e_old) and p > q * (a - x) and p < q * (b - x):
                d = p / q
                u = x + d
                if (u - a) < tol2 or (b - u) < tol2:
                    d = tol1 if x < m else -tol1
                steps.append("parabolic")
                took_parab = True

        if not took_parab:
            e = (b - x) if x < m else (a - x)
            d = gold * e
            steps.append("golden")

        u = x + (d if abs(d) >= tol1 else (tol1 if d > 0 else -tol1))
        fu = wrap(u)
        probes.append((u,))
        if fu <= fx:
            if u < x: b = x
            else: a = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x: a = u
            else: b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        it += 1
        hist.append((a, b))

    return make_res("brent", wrap, a, b, it, reason, hist, probes, steps, x_best=x)


def get_err(res, x_star, f_star, orig_f):
    l_s, r_s = x_star
    if l_s <= res["x_hat"] <= r_s:
        ex = 0.0
    else:
        ex = min(abs(res["x_hat"] - l_s), abs(res["x_hat"] - r_s))
    return ex, orig_f(res["x_hat"]) - f_star


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out = {}

    c_val, r_val = 0.37, 0.4
    funcs = {
        "f1": (lambda x: x, (-2.0, -2.0), -2.0),
        "f2": (lambda x: -x, (2.0, 2.0), -2.0),
        "f3": (lambda x: (x - c_val) ** 2, (c_val, c_val), 0.0),
        "f4": (lambda x: abs(x - c_val), (c_val, c_val), 0.0),
        "f5": (lambda x: (x - c_val) ** 4, (c_val, c_val), 0.0),
        "f6": (lambda x: (max(abs(x - c_val) - r_val, 0.0)) ** 2, (c_val - r_val, c_val + r_val), 0.0),
    }

    f3 = funcs["f3"][0]
    rd = dichotomy(f3, -2.0, 2.0, eps_x=1e-4)
    rg = golden_section(f3, -2.0, 2.0, eps_x=1e-4)
    rf = fibonacci_search(f3, -2.0, 2.0, eps_x=1e-4)

    def lr_lists(res):
        ls = [b - a for a, b in res["hist"]]
        rs = [ls[i + 1] / ls[i] for i in range(len(ls) - 1)]
        return ls, rs

    ls_d, rs_d = lr_lists(rd)
    ls_g, rs_g = lr_lists(rg)
    ls_f, rs_f = lr_lists(rf)
    out["task3"] = {
        "dichotomy": {"iters": rd["iters"], "nf": rd["nf"], "r_first3": rs_d[:3], "r_last3": rs_d[-3:]},
        "golden": {"iters": rg["iters"], "nf": rg["nf"], "r_first3": rs_g[:3], "r_last3": rs_g[-3:]},
        "fibonacci": {"iters": rf["iters"], "nf": rf["nf"], "r_first3": rs_f[:3], "r_last3": rs_f[-3:]},
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ax1.semilogy(range(len(ls_d)), ls_d, "o-", markersize=3, label="Дихотомия")
    ax1.semilogy(range(len(ls_g)), ls_g, "s-", markersize=3, label="Золотое сечение")
    ax1.semilogy(range(len(ls_f)), ls_f, "^-", markersize=3, label="Фибоначчи")
    ax1.set_xlabel("Итерация k")
    ax1.set_ylabel("Длина L_k (log)")
    ax1.set_title("Длина интервала L_k (eps_x = 1e-4)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(range(len(rs_d)), rs_d, "o-", markersize=3, label="Дихотомия")
    ax2.plot(range(len(rs_g)), rs_g, "s-", markersize=3, label="Золотое сечение")
    ax2.plot(range(len(rs_f)), rs_f, "^-", markersize=3, label="Фибоначчи")
    ax2.axhline(0.5, color="gray", linestyle=":", alpha=0.7, label="0.5")
    ax2.axhline((math.sqrt(5) - 1) / 2, color="green", linestyle=":", alpha=0.7, label="tau ~ 0.618")
    ax2.set_xlabel("Итерация k")
    ax2.set_ylabel("Отношение r_k = L_(k+1) / L_k")
    ax2.set_title("Коэффициент сокращения r_k")
    ax2.set_ylim(0.45, 0.85)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "lab2_task3_intervals.png"))
    plt.close(fig)

    methods = [("grid", grid_search), ("dichotomy", dichotomy), ("golden", golden_section), ("fibonacci", fibonacci_search)]

    extra = []
    for name, fn, xs_star, f_star in [("f0(x)=1", lambda x: 1.0, (-2.0, 2.0), 1.0), ("(x-2)^2", lambda x: (x - 2.0) ** 2, (2.0, 2.0), 0.0)]:
        for mname, mfn in methods:
            r = mfn(fn, -2.0, 2.0, eps_x=1e-4)
            ex, ef = get_err(r, xs_star, f_star, fn)
            extra.append({"func": name, "method": mname, "nf": r["nf"], "len": r["len"], "x_hat": r["x_hat"], "Ex": ex, "Ef": ef, "reason": r["reason"]})
    out["task4_extra"] = extra

    t4_acc = []
    for fname, (fn, xs_star, f_star) in funcs.items():
        for eps in [1e-2, 1e-4, 1e-6]:
            for mname, mfn in methods:
                r = mfn(fn, -2.0, 2.0, eps_x=eps)
                ex, ef = (float("nan"), float("nan")) if math.isnan(r["f_hat"]) else get_err(r, xs_star, f_star, fn)
                t4_acc.append({"func": fname, "eps": eps, "method": mname, "nf": r["nf"], "len": r["len"], "x_hat": r["x_hat"], "Ex": ex, "Ef": ef, "reason": r["reason"]})
    out["task4_acc"] = t4_acc

    t4_bud = []
    for fname in ["f3", "f6"]:
        fn, xs_star, f_star = funcs[fname]
        for N in [10, 20, 40]:
            for mname, mfn in methods:
                r = mfn(fn, -2.0, 2.0, budget=N)
                ex, ef = get_err(r, xs_star, f_star, fn)
                t4_bud.append({"func": fname, "budget": N, "method": mname, "nf": r["nf"], "len": r["len"], "x_hat": r["x_hat"], "Ex": ex, "Ef": ef, "reason": r["reason"]})
    out["task4_budget"] = t4_bud

    plot_methods = [("grid", "Сетка", "x-"), ("dichotomy", "Дихотомия", "o-"), ("golden", "Золотое сечение", "s-"), ("fibonacci", "Фибоначчи", "^-")]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)
    eps_list = [1e-2, 1e-4, 1e-6]
    for mname, lbl, mk in plot_methods:
        nfs = [row["nf"] for row in t4_acc if row["func"] == "f3" and row["method"] == mname]
        ax1.loglog(eps_list, nfs, mk, label=lbl)
    ax1.invert_xaxis()
    ax1.set_xlabel("Точность eps_x")
    ax1.set_ylabel("Число вызовов Nf (log)")
    ax1.set_title("Nf от eps_x (f3)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    for mname, lbl, mk in plot_methods:
        pts = [(row["nf"], row["len"]) for row in t4_bud if row["func"] == "f3" and row["method"] == mname]
        ax2.semilogy([p[0] for p in pts], [p[1] for p in pts], mk, label=lbl)
    ax2.set_xlabel("Затраты Nf")
    ax2.set_ylabel("Итоговая длина L_k (log)")
    ax2.set_title("Длина L_k от Nf (f3, N=10,20,40)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    for mname, lbl, mk in plot_methods:
        pts = [(row["nf"], max(row["Ex"], 1e-16)) for row in t4_bud if row["func"] == "f3" and row["method"] == mname]
        ax3.semilogy([p[0] for p in pts], [p[1] for p in pts], mk, label=lbl)
    ax3.set_xlabel("Затраты Nf")
    ax3.set_ylabel("Ошибка Ex (log)")
    ax3.set_title("Ошибка Ex от Nf (f3, N=10,20,40)")
    ax3.grid(True, which="both", linestyle="--", alpha=0.4)
    ax3.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "lab2_task4_budget.png"))
    plt.close(fig)

    g = lambda x: min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)
    t5 = []
    for seg_name, (sa, sb) in [("[-2, 2]", (-2.0, 2.0)), ("[0.5, 2]", (0.5, 2.0))]:
        for mname, mfn in methods:
            r = mfn(g, sa, sb, eps_x=1e-4)
            ex, ef = get_err(r, (1.2, 1.2), 0.0, g)
            excl = None
            for idx, (ia, ib) in enumerate(r["hist"]):
                if not (ia <= 1.2 <= ib):
                    pr = r["probes"][idx - 1] if idx - 1 < len(r["probes"]) else None
                    gc, gd = (g(pr[0]), g(pr[1])) if pr and len(pr) >= 2 else (None, None)
                    excl = {"step": idx, "interval": (ia, ib), "probe": pr, "gc": gc, "gd": gd}
                    break
            t5.append({
                "segment": seg_name, "method": mname, "nf": r["nf"], "len": r["len"],
                "x_hat": r["x_hat"], "Ex": ex, "Ef": ef, "first_excluded": excl,
                "hist": r["hist"],
            })
    out["task5"] = t5

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    xs_p = np.linspace(-2.0, 2.0, 600)
    ax.plot(xs_p, [g(float(x)) for x in xs_p], label="g(x) = min((x-1.2)^2, (x+0.8)^2 + 0.15)")
    ax.axvspan(0.5, 2.0, color="green", alpha=0.12, label="Отрезок [0.5, 2] (унимодальна)")
    ax.scatter([-0.8, 1.2], [0.15, 0.0], color="red", zorder=5, label="Минимумы (-0.8 и 1.2)")
    ax.set_xlabel("x")
    ax.set_ylabel("g(x)")
    ax.set_title("Неунимодальная функция g(x) на [-2, 2]")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "lab2_task5_nonunimodal.png"))
    plt.close(fig)

    t6 = []
    for fname in ["f3", "f5"]:
        fn, xs_star, f_star = funcs[fname]
        for A in [1e-12, 1.0, 1e12]:
            for B in [0.0, 1e16]:
                f_sc = lambda x, _fn=fn, _A=A, _B=B: _A * _fn(x) + _B
                r = golden_section(f_sc, -2.0, 2.0, eps_x=1e-6)
                ex, ef = get_err(r, xs_star, f_star, fn)
                t6.append({"func": fname, "A": A, "B": B, "nf": r["nf"], "len": r["len"], "x_hat": r["x_hat"], "Ex": ex, "Ef_orig": ef})
    out["task6"] = t6

    mp.mp.dps = 80
    tau_mp = (mp.sqrt(5) - 1) / 2
    a_mp, b_mp = mp.mpf("-2"), mp.mpf("2")
    c_mp = b_mp - tau_mp * (b_mp - a_mp)
    d_mp = a_mp + tau_mp * (b_mp - a_mp)
    f_mp = lambda x: mp.mpf("1e-12") * (x - mp.mpf("0.37")) ** 2 + mp.mpf("1e16")
    fc_mp, fd_mp = f_mp(c_mp), f_mp(d_mp)
    fc_64 = 1e-12 * (float(c_mp) - 0.37) ** 2 + 1e16
    fd_64 = 1e-12 * (float(d_mp) - 0.37) ** 2 + 1e16
    out["task6_mpmath_check"] = {
        "c": float(c_mp), "d": float(d_mp),
        "mpmath_fc_lt_fd": bool(fc_mp <= fd_mp),
        "float64_fc_eq_fd": bool(fc_64 == fd_64),
        "float64_fc": fc_64, "float64_fd": fd_64,
    }

    t7 = []
    for fname in ["f3", "f4", "f5"]:
        fn, xs_star, f_star = funcs[fname]
        for eps in [1e-4, 1e-6]:
            rb = brent_method(fn, -2.0, 2.0, eps_x=eps)
            rg = golden_section(fn, -2.0, 2.0, eps_x=eps)
            exb, efb = get_err(rb, xs_star, f_star, fn)
            exg, efg = get_err(rg, xs_star, f_star, fn)
            t7.append({
                "func": fname, "eps": eps,
                "brent_nf": rb["nf"], "brent_iters": rb["iters"], "brent_len": rb["len"],
                "brent_Ex": exb, "brent_Ef": efb,
                "brent_parabolic_steps": rb["steps"].count("parabolic"),
                "brent_golden_steps": rb["steps"].count("golden"),
                "golden_nf": rg["nf"], "golden_len": rg["len"], "golden_Ex": exg, "golden_Ef": efg,
            })
    out["task7"] = t7

    for r in t7:
        print(f"{r['func']} eps={r['eps']:.0e}: brent Nf={r['brent_nf']} (Ex={r['brent_Ex']:.2e}), golden Nf={r['golden_nf']} (Ex={r['golden_Ex']:.2e})")
    print("lab2 done")


if __name__ == "__main__":
    main()
