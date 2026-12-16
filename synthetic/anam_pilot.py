"""Pilot: faithful & stable Actuarial NAM on ANAM's synthetic data (Laub, Pho & Wong, 2026, Eq. 20-21).

Components
- simulate():  ANAM generator; optional Gaussian copula correlation inside the true pairs.
- ANAM-style neural GA2M in JAX: MLP main effects, MLP pair effects, monotone (decreasing)
  piecewise-linear lattice for X3 and a 2-D bilinear lattice for X3:X4 that is decreasing in X3.
  Components are centred by their batch mean during training (as ANAM's batch-norm centring),
  with ANAM's soft marginal-clarity and smoothness penalties.
- purify_pair():  weighted least-squares projection of an interaction onto additive functions
  (functional-ANOVA purification with product weights; correlation-aware with joint weights),
  optionally keeping a main effect monotone (weighted isotonic regression inside block descent).
"""
import functools
import numpy as np
import jax
import jax.numpy as jnp
import optax
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression

P = 8                                   # X1..X8 (selection assumed correct; X9, X10 omitted)
PAIRS = [(2, 3), (4, 5), (6, 7)]        # X3:X4, X5:X6, X7:X8 (0-based)
MONO_MAIN = 2                           # X3: decreasing


# ---------------------------------------------------------------- truth
def f1(x): return np.abs(x) * np.sin(8 * x)
def f2(x): return 0.5 * np.sin(8 * x) ** 3 - 0.25 * np.cos(4 * x) + 0.25 * x ** 2
def f34(a, b): return -(a + 0.5) * np.exp(-b)
def f56(a, b): return 1.5 * np.sin(2 * np.pi * (a - 0.5) * (b + 0.5))
def f78(a, b): return np.sign(50 * (np.sin(10 * a) + 0.5)) * np.sign(50 * (np.sin(10 * b) - 0.5))
TRUE_MAIN = {0: f1, 1: f2}
TRUE_PAIR = {(2, 3): f34, (4, 5): f56, (6, 7): f78}


def simulate(n, phi, rho, seed):
    """X ~ U(-1,1) marginals; Gaussian copula with corr rho inside each true pair."""
    rng = np.random.default_rng(seed)
    C = np.eye(P)
    for j, k in PAIRS:
        C[j, k] = C[k, j] = rho
    Z = rng.standard_normal((n, P)) @ np.linalg.cholesky(C).T
    X = 2 * norm.cdf(Z) - 1
    eta = f1(X[:, 0]) + f2(X[:, 1]) + sum(TRUE_PAIR[p](X[:, p[0]], X[:, p[1]]) for p in PAIRS)
    mu = np.exp(eta)
    y = rng.gamma(shape=1 / phi, scale=mu * phi)
    return X.astype(np.float32), y.astype(np.float32)


# ---------------------------------------------------------------- model
def _mlp_init(key, sizes):
    params = []
    for k, (a, b) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        lim = np.sqrt(6 / (a + b))
        params.append((jax.random.uniform(k, (a, b), minval=-lim, maxval=lim), jnp.zeros(b)))
    return params


def _mlp(params, x):
    for W, b in params[:-1]:
        x = jax.nn.leaky_relu(x @ W + b, 0.01)
    W, b = params[-1]
    return (x @ W + b)[..., 0]


K1, K2 = 10, 8          # lattice vertices: 1-D (X3 main), per axis 2-D (X3:X4) -- as in ANAM


def init_params(key):
    ks = jax.random.split(key, P + len(PAIRS) + 2)
    p = {"bias": jnp.array(0.0), "main": {}, "pair": {}}
    for j in range(P):
        if j != MONO_MAIN:
            p["main"][str(j)] = _mlp_init(ks[j], [1, 32, 16, 1])
    # monotone lattices: value = start - cumsum(softplus(d)) -> guaranteed non-increasing in X3
    p["lat1"] = {"c": jnp.array(0.0), "d": jnp.full(K1 - 1, -2.0)}
    p["lat2"] = {"c": jnp.zeros(K2), "d": jnp.full((K2 - 1, K2), -2.0)}
    for i, pr in enumerate(PAIRS):
        if pr != (2, 3):
            p["pair"][f"{pr[0]}{pr[1]}"] = _mlp_init(ks[P + i], [2, 64, 32, 16, 1])
    return p


def _lat1(p, x):                       # x in [-1, 1]
    v = jnp.concatenate([p["c"][None], p["c"] - jnp.cumsum(jax.nn.softplus(p["d"]))])
    t = (x + 1) / 2 * (K1 - 1)
    i = jnp.clip(jnp.floor(t).astype(int), 0, K1 - 2)
    g = t - i
    return (1 - g) * v[i] + g * v[i + 1]


def _lat2(p, xa, xb):                  # decreasing in xa (X3)
    L = jnp.concatenate([p["c"][None, :], p["c"][None, :] - jnp.cumsum(jax.nn.softplus(p["d"]), 0)], 0)
    ta, tb = (xa + 1) / 2 * (K2 - 1), (xb + 1) / 2 * (K2 - 1)
    a = jnp.clip(jnp.floor(ta).astype(int), 0, K2 - 2)
    b = jnp.clip(jnp.floor(tb).astype(int), 0, K2 - 2)
    g1, g2 = ta - a, tb - b
    return ((1 - g1) * (1 - g2) * L[a, b] + g1 * (1 - g2) * L[a + 1, b]
            + (1 - g1) * g2 * L[a, b + 1] + g1 * g2 * L[a + 1, b + 1])


def components(p, X):
    """Uncentred component outputs: dict name -> (n,)"""
    out = {}
    for j in range(P):
        out[f"s{j}"] = _lat1(p["lat1"], X[:, j]) if j == MONO_MAIN else _mlp(p["main"][str(j)], X[:, j:j + 1])
    for j, k in PAIRS:
        out[f"h{j}{k}"] = (_lat2(p["lat2"], X[:, j], X[:, k]) if (j, k) == (2, 3)
                           else _mlp(p["pair"][f"{j}{k}"], X[:, [j, k]]))
    return out


def loss_fn(p, X, y, w_mc, w_sm, grid):
    comp = components(p, X)
    comp = {k: v - v.mean() for k, v in comp.items()}           # batch centring (ANAM: BatchNorm)
    eta = p["bias"] + sum(comp.values())
    nll = jnp.mean(y * jnp.exp(-eta) + eta)                      # Gamma NLL, log link, fixed shape
    mc = sum(jnp.abs(jnp.mean(comp[f"s{j}"] * comp[f"h{j}{k}"])) + jnp.abs(jnp.mean(comp[f"s{k}"] * comp[f"h{j}{k}"]))
             for j, k in PAIRS)                                  # ANAM Eq. 13 (soft)
    sm = 0.0
    for j in (0, 1):                                             # ANAM Eq. 10 on X1, X2
        s = _mlp(p["main"][str(j)], grid[:, None])
        hh = grid[1] - grid[0]
        sm = sm + jnp.mean(jnp.abs(s[2:] - 2 * s[1:-1] + s[:-2]) / hh ** 2)
    return nll + w_mc * mc + w_sm * sm, nll


def train(X_tr, y_tr, X_va, y_va, seed, w_mc=1e-4, w_sm=1e-4, lr=2e-3, bs=1000,
          max_epochs=400, patience=20):
    key = jax.random.PRNGKey(seed)
    p = init_params(key)
    p["bias"] = jnp.array(float(np.log(y_tr.mean())))
    opt = optax.adam(lr)
    st = opt.init(p)
    grid = jnp.linspace(-1, 1, 200)
    nb = len(X_tr) // bs
    Xt, yt = jnp.asarray(X_tr), jnp.asarray(y_tr)

    @jax.jit
    def epoch(p, st, perm):
        def step(carry, idx):
            p, st = carry
            (l, _), g = jax.value_and_grad(loss_fn, has_aux=True)(p, Xt[idx], yt[idx], w_mc, w_sm, grid)
            upd, st = opt.update(g, st, p)
            return (optax.apply_updates(p, upd), st), l
        (p, st), ls = jax.lax.scan(step, (p, st), perm[: nb * bs].reshape(nb, bs))
        return p, st, ls.mean()

    @jax.jit
    def val_nll(p):
        return loss_fn(p, jnp.asarray(X_va), jnp.asarray(y_va), 0.0, 0.0, grid)[1]

    rng = np.random.default_rng(seed)
    best, best_p, bad, ep = np.inf, p, 0, 0
    for ep in range(max_epochs):
        p, st, _ = epoch(p, st, jnp.asarray(rng.permutation(len(X_tr))))
        v = float(val_nll(p))
        if v < best - 1e-5:
            best, best_p, bad = v, p, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_p, best, ep + 1


def centring_offsets(p, X):
    return {k: float(v.mean()) for k, v in components(p, jnp.asarray(X)).items()}


def predict_eta(p, X, off):
    comp = components(p, jnp.asarray(X))
    return np.asarray(p["bias"] + sum(v - off[k] for k, v in comp.items()))


# ---------------------------------------------------------------- purification
def purify_pair(H, W, sj, sk, mono_j=None, tol=1e-12, max_iter=5000):
    """Move the best additive part of interaction H (G x G, rows = x_j grid) into main effects.

    Minimises sum W (H - a_j - b_k)^2, optionally s.t. sj + a_j monotone ('dec'/'inc').
    Returns purified (sj, sk, H), the intercept shift, and the minimised objective.
    Prediction-preserving by construction: sj+sk+H == sj'+sk'+H' + shift on every grid cell.
    """
    Wj, Wk = W.sum(1), W.sum(0)
    a, b = np.zeros(len(Wj)), np.zeros(len(Wk))
    iso = IsotonicRegression(increasing=(mono_j == "inc")) if mono_j else None
    prev = np.inf
    for _ in range(max_iter):
        b = (W * (H - a[:, None])).sum(0) / Wk
        a_free = (W * (H - b[None, :])).sum(1) / Wj
        a = iso.fit_transform(np.arange(len(sj)), sj + a_free, sample_weight=Wj) - sj if mono_j else a_free
        obj = float((W * (H - a[:, None] - b[None, :]) ** 2).sum())
        if prev - obj < tol:
            break
        prev = obj
    sj2, sk2, H2 = sj + a, sk + b, H - a[:, None] - b[None, :]
    cj, ck, ch = (Wj * sj2).sum(), (Wk * sk2).sum(), (W * H2).sum()
    return sj2 - cj, sk2 - ck, H2 - ch, cj + ck + ch, obj
