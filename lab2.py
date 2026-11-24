import math
import numpy as np


class FuncWrap:
    def __init__(self, f, budget=None):
        self.f = f
        self.budget = budget
        self.nf = 0

    def __call__(self, x):
        self.nf += 1
        return float(self.f(x))


def grid_search(f, a, b, eps_x=None, budget=None):
    fw = FuncWrap(f, budget)
    n = math.ceil((b - a) / eps_x) + 1 if budget is None else max(2, budget)
    if n > 100000:
        n = 100000
    xs = np.linspace(a, b, n)
    vals = [fw(float(x)) for x in xs]
    idx = int(np.argmin(vals))
    a_new = float(xs[max(0, idx - 1)])
    b_new = float(xs[min(n - 1, idx + 1)])
    x_hat = 0.5 * (a_new + b_new)
    return {"method": "grid", "x_hat": x_hat, "f_hat": fw(x_hat), "len": b_new - a_new, "nf": fw.nf}


def dichotomy(f, a, b, eps_x=1e-4, delta=None):
    fw = FuncWrap(f)
    if delta is None:
        delta = eps_x / 4.0
    while (b - a) > 2.0 * eps_x:
        m = 0.5 * (a + b)
        c, d = m - delta, m + delta
        if fw(c) < fw(d):
            b = d
        else:
            a = c
    x_hat = 0.5 * (a + b)
    return {"method": "dichotomy", "x_hat": x_hat, "f_hat": fw(x_hat), "len": b - a, "nf": fw.nf}


def golden_section(f, a, b, eps_x=1e-4):
    tau = (math.sqrt(5.0) - 1.0) / 2.0
    fw = FuncWrap(f)
    c = b - tau * (b - a)
    d = a + tau * (b - a)
    fc, fd = fw(c), fw(d)
    while (b - a) > 2.0 * eps_x:
        if fc <= fd:
            b = d
            d, fd = c, fc
            c = b - tau * (b - a)
            fc = fw(c)
        else:
            a = c
            c, fc = d, fd
            d = a + tau * (b - a)
            fd = fw(d)
    x_hat = 0.5 * (a + b)
    return {"method": "golden", "x_hat": x_hat, "f_hat": fw(x_hat), "len": b - a, "nf": fw.nf}


def fibonacci_search(f, a, b, eps_x=1e-4):
    fw = FuncWrap(f)
    fibs = [1, 1]
    target = (b - a) / (2.0 * eps_x)
    while fibs[-1] < target:
        fibs.append(fibs[-1] + fibs[-2])
    m = len(fibs) - 1
    c = a + (fibs[m - 2] / fibs[m]) * (b - a)
    d = a + (fibs[m - 1] / fibs[m]) * (b - a)
    fc, fd = fw(c), fw(d)
    for k in range(1, m - 2):
        if fc <= fd:
            b = d
            d, fd = c, fc
            c = a + (fibs[m - k - 2] / fibs[m - k]) * (b - a)
            fc = fw(c)
        else:
            a = c
            c, fc = d, fd
            d = a + (fibs[m - k - 1] / fibs[m - k]) * (b - a)
            fd = fw(d)
    x_hat = 0.5 * (a + b)
    return {"method": "fibonacci", "x_hat": x_hat, "f_hat": fw(x_hat), "len": b - a, "nf": fw.nf}


if __name__ == "__main__":
    f3 = lambda x: (x - 0.37) ** 2
    for fn in [grid_search, dichotomy, golden_section, fibonacci_search]:
        print(fn(f3, -2.0, 2.0, eps_x=1e-4))
