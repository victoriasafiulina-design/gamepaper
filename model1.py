#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Метаболическая гетерогенность миокарда: 6 ч/б карт (Норма + 5 патологий).
Добавлен расчёт Q_ct% — доли метаболического запроса каждого типа клеток
при t=0 после применения сценарной маски.

Исправления:
- validate_calibration: скалярные вызовы M_to_ATP/ATP_to_APD (NumPy 2.x safe).
- compute_Q: Q_ct% для рис. 1.
"""

import matplotlib
try:
    from IPython import get_ipython
    if get_ipython() is not None:
        try:
            matplotlib.use('module://matplotlib_inline.backend_inline')
        except Exception:
            matplotlib.use('Agg')
    else:
        matplotlib.use('Agg')
except Exception:
    matplotlib.use('Agg')

import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.interpolate import PchipInterpolator

# =====================================================================
# 1. КАНОНИЧЕСКИЕ ПАРАМЕТРЫ
# =====================================================================
N, steps, dt = 64, 1200, 0.025
RNG_SEED = 20240501
KM, FB, EK, IK = 0, 1, 2, 3
FRAC = [0.38, 0.13, 0.42, 0.07]

ATP_normal = 5.69
ATP_dysfunction = 3.70
M_normal = 0.59
M_dysfunction = 0.370
M_necrosis = 0.10
BETA_M_ATP = 0.923

D_R = 0.15
R_blood = 1.0
R_0 = 0.50
M_0 = 0.55
K_M_cost = 0.10

nu_vec = np.array([0.85, 0.75, 0.70, 1.20])
noise_std = 0.003
noise_std_norm = 0.001
k_learn = 1.0
SIGMA_MIN, SIGMA_MAX = 0.05, 1.00
OMEGA = 0.25
ZETA_FB = 0.3
M_target_vec = np.array([0.55, 0.52, 0.50, 0.20])
alpha_norm_vec = np.array([0.50, 0.40, 0.45, 0.40])
mu_vec = np.array([0.10, 0.06, 0.05, 0.05])
theta_vec = np.array([0.35, 0.50, 0.50, 0.50])
tau_M_vec = np.array([1.00, 1.40, 1.10, 1.50])
eta_vec = np.array([1.05, 0.70, 0.85, 0.75])
K_m_ct = np.array([0.20, 0.25, 0.15, 0.20])
lambda_0_vec = np.array([0.40, 0.24, 0.29, 0.26])
lambda_1_vec = np.array([0.30, 0.25, 0.20, 0.25])
alpha_max_base = np.array([0.90, 1.20, 0.90, 1.00])
ovf_weights = np.array([1.0, 0.1, 1.0, 0.0])
M_max_ct = np.array([0.85, 0.80, 0.85, 0.85])
zeta_vec = np.array([1.0, ZETA_FB, 1.0, 1.0])

G_base = np.array([
    [2.00, 0.40, 0.60, 0.20],
    [0.40, 0.15, 0.00, 0.20],
    [0.60, 0.00, 0.00, 0.20],
    [0.20, 0.20, 0.20, 0.00]
])

HEART_SIZE_MM = 30.0
DX_MM = HEART_SIZE_MM / N

M_FLOOR = {
    "Норма": 0.02,
    "Фиброз": 0.02,
    "Инфаркт": 0.01,
    "Воспаление": 0.02,
    "Аритмия": 0.02,
    "СНСФВ": 0.03,
}

SCENARIO_PARAMS = {
    "Норма": {"J_perf0": 0.80},
    "Фиброз": {"J_perf0": 0.80},
    "Инфаркт": {"J_perf0": 0.80},
    "Воспаление": {"J_perf0": 0.50},
    "Аритмия": {"J_perf0": 0.80},
    "СНСФВ": {"J_perf0": 0.32},
}

FIB_NUM_LINES, FIB_LINE_LENGTH = 14, 40
INFL_FOCI_COORDS = [
    (24, 26, 5), (42, 32, 4), (14, 42, 5),
    (52, 50, 4), (10, 10, 3), (50, 15, 4)
]
INFL_RING_WIDTH = 8
INFARCT_CENTER = (32, 32)
INFARCT_CORE_RADIUS = 11
INFARCT_RING_WIDTH = 6
ARRHYTH_N_SPOTS = 25
ARRHYTH_SPOT_R_MIN = 1
ARRHYTH_SPOT_R_MAX = 3
ARRHYTH_GAMMA_LOCAL = 0.35
ARRHYTH_GAMMA_THRESH = 0.50
ARRHYTH_ALPHA_FACTOR = 0.95

# =====================================================================
# 2. КАЛИБРОВКА M ↔ ATP ↔ APD
# =====================================================================
ATP_APD_ANCHORS = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 5.69, 7.0, 8.0])
APD_ANCHORS = np.array([100., 130., 150., 185., 212., 245., 255., 273., 285.])
_interp = PchipInterpolator(ATP_APD_ANCHORS, APD_ANCHORS)

def M_to_ATP(M):
    return ATP_normal * (np.maximum(M, 0.0) / M_normal) ** BETA_M_ATP

def ATP_to_APD(a):
    return _interp(np.clip(a, 0.0, 8.0))

def validate_calibration():
    # M=0.59 -> ATP=5.69 -> APD=255.0 (допуск ±0.5 мс)
    apd = float(ATP_to_APD(M_to_ATP(0.59)))
    assert abs(apd - 255.0) < 0.5, apd

    # M=0.370 -> ATP=3.70 (допуск ±0.01 мМ)
    atp_dys = float(M_to_ATP(0.370))
    assert abs(atp_dys - 3.70) < 0.01, atp_dys

    # M=0.10 -> ATP ~ 1.1 (модельное допущение, 0.8–1.4)
    atp_nec = float(M_to_ATP(M_necrosis))
    assert 0.8 <= atp_nec <= 1.4, atp_nec

    # Монотонность APD(ATP) на 512 точках
    grid = np.linspace(0, 8, 512)
    apd_grid = ATP_to_APD(grid)
    assert np.all(np.diff(apd_grid) >= -1e-9)

# =====================================================================
# 3. ВСПОМОГАТЕЛЬНЫЕ
# =====================================================================
def laplacian(F):
    return (
        np.roll(F, 1, 0) + np.roll(F, -1, 0)
        + np.roll(F, 1, 1) + np.roll(F, -1, 1) - 4 * F
    )

def phi(a, am):
    return SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) / (
        1 + np.exp((a / (am + 1e-9) - 0.5) / 0.1)
    )

def dphi(a, am):
    z = (a / (am + 1e-9) - 0.5) / 0.1
    ez = np.exp(z)
    return -(SIGMA_MAX - SIGMA_MIN) * ez / (1 + ez) ** 2 / 0.1 / (am + 1e-9)

def unit_var(x):
    return (x - x.mean()) / (x.std() + 1e-12)

def torus_dist(m):
    d = distance_transform_edt(~np.tile(m, (3, 3)))
    return d[N:2 * N, N:2 * N]

def coop(M, a, am, g, ct, G):
    t = np.zeros_like(M)
    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        Mn = np.roll(M, (di, dj), (0, 1))
        an = np.roll(a, (di, dj), (0, 1))
        amn = np.roll(am, (di, dj), (0, 1))
        gn = np.roll(g, (di, dj), (0, 1))
        ctn = np.roll(ct, (di, dj), (0, 1))
        t += G[ct, ctn] * phi(a, am) * phi(an, amn) * np.minimum(g, gn) * (Mn - M)
    return t

def dcoop(M, a, am, g, ct, G):
    t = np.zeros_like(M)
    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        Mn = np.roll(M, (di, dj), (0, 1))
        an = np.roll(a, (di, dj), (0, 1))
        amn = np.roll(am, (di, dj), (0, 1))
        gn = np.roll(g, (di, dj), (0, 1))
        ctn = np.roll(ct, (di, dj), (0, 1))
        t += G[ct, ctn] * dphi(a, am) * phi(an, amn) * np.minimum(g, gn) * (Mn - M)
    return t

def mean_abs_grad(F):
    gx = 0.5 * (np.roll(F, -1, 0) - np.roll(F, 1, 0))
    gy = 0.5 * (np.roll(F, -1, 1) - np.roll(F, 1, 1))
    return float(np.sqrt(gx ** 2 + gy ** 2).mean())

def compute_Q(cm, nu, alpha0):
    """
    Q_ct% — доля метаболического запроса каждого типа клеток
    в общем объёме интерстициального субстрата при t=0.
    alpha0 — начальное сценарное alpha после маски.
    """
    num = np.zeros(4)
    for ct in range(4):
        m = (cm == ct)
        num[ct] = np.sum(nu[m] * (1.0 + alpha0[m]))
    total = num.sum()
    if total == 0:
        return np.zeros(4)
    return 100.0 * num / total

def _display_or_save(path):
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
        if get_ipython() is not None:
            display(Image(filename=path))
            return
    except Exception:
        pass
    print(f" (инлайн-дисплей недоступен, файл: {path})")

# =====================================================================
# 4. МАСКИ
# =====================================================================
def build_masks(scen, cm_orig, rng):
    xx, yy = np.meshgrid(np.arange(N), np.arange(N))
    cm = cm_orig.copy()
    J = np.full((N, N), SCENARIO_PARAMS[scen]["J_perf0"])
    g = np.ones((N, N))
    ov = {}

    if scen == "Норма":
        s = unit_var(gaussian_filter(rng.standard_normal((N, N)), sigma=15))
        J = 0.80 * (1 + 0.02 * s)

    elif scen == "Фиброз":
        fm = np.zeros((N, N), dtype=bool)
        for _ in range(FIB_NUM_LINES):
            x0, y0 = rng.integers(0, N, 2)
            ang = rng.uniform(0, np.pi)
            for t in range(FIB_LINE_LENGTH):
                fm[int(x0 + t * np.cos(ang)) % N, int(y0 + t * np.sin(ang)) % N] = True
        cm[fm] = FB
        d = torus_dist(fm)
        J = 0.80 * np.clip(0.10 + 0.90 * np.tanh(d / 12.0), 0.10, 1.0)
        ring = (d >= 0.5) & (d <= 3.0) & (~fm)
        dil = (d >= 0.5) & (d <= 2.0) & (cm == KM) & (~fm)
        g[fm] = 0.30
        g[ring] = 0.50
        g[dil] = 0.70
        J[dil] = 0.20
        ov.update(fib_mask=fm, d_field=d, dil=dil, ring=ring)

    elif scen == "СНСФВ":
        s = unit_var(gaussian_filter(rng.standard_normal((N, N)), sigma=10))
        J = 0.32 * (1 + 0.02 * s)
        ov["ek"] = (cm == EK)
        g[ov["ek"]] = 0.50

    elif scen == "Инфаркт":
        cx, cy = INFARCT_CENTER
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        core = d2 < INFARCT_CORE_RADIUS ** 2
        ring = (
            (d2 >= INFARCT_CORE_RADIUS ** 2)
            & (d2 < (INFARCT_CORE_RADIUS + INFARCT_RING_WIDTH) ** 2)
        )
        J[ring] = 0.30
        g[ring] = 0.30
        c = np.clip(1.0 - np.sqrt(d2[core]) / INFARCT_CORE_RADIUS, 0.0, 1.0)
        J[core] = 0.30 * (1.0 - 0.98 * c)
        g[core] = 0.05
        ov.update(core=core, ring_inf=ring)

    elif scen == "Воспаление":
        foci = np.zeros((N, N), dtype=bool)
        ring = np.zeros((N, N), dtype=bool)
        for cx, cy, r in INFL_FOCI_COORDS:
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            conv = d2 < r ** 2
            cm[conv] = IK
            foci |= conv
            ring |= (
                (d2 >= r ** 2)
                & (d2 < (r + INFL_RING_WIDTH) ** 2)
                & (cm_orig == KM)
            )
        ov.update(foci=foci, ring=ring)

    elif scen == "Аритмия":
        am = np.zeros((N, N), dtype=bool)
        for _ in range(ARRHYTH_N_SPOTS):
            cx, cy = rng.integers(4, N - 4, 2)
            r = rng.integers(ARRHYTH_SPOT_R_MIN, ARRHYTH_SPOT_R_MAX + 1)
            am |= ((xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2)
        am_km = am & (cm == KM)
        apply_mask = am_km & (g > ARRHYTH_GAMMA_THRESH)
        g[apply_mask] = ARRHYTH_GAMMA_LOCAL
        ov["am"] = am_km

    return cm, J, g, ov

# =====================================================================
# 5. СИМУЛЯТОР
# =====================================================================
def simulate(scen, seed=RNG_SEED, g_scale=1.0):
    rng = np.random.default_rng(seed)
    cm_orig = rng.choice([KM, FB, EK, IK], size=(N, N), p=FRAC).astype(np.int32)
    cm, J, g, ov = build_masks(scen, cm_orig, rng)

    M_t = M_target_vec[cm]
    a_norm = alpha_norm_vec[cm]
    mu = mu_vec[cm]
    theta = theta_vec[cm]
    tau_M = tau_M_vec[cm]
    eta = eta_vec[cm]
    nu = nu_vec[cm]
    Km = K_m_ct[cm]
    lam0 = lambda_0_vec[cm]
    lam1 = lambda_1_vec[cm]
    amax = alpha_max_base[cm]
    ovf = ovf_weights[cm]
    Mmax = M_max_ct[cm]
    zeta = zeta_vec[cm]

    if scen == "Фиброз":
        fm = ov["fib_mask"]
        d = ov["d_field"]
        nu[fm] = 1.10
        amax[fm] = 1.20
        fac = np.clip(1.15 - 0.15 * np.tanh(d / 12.0), 1.00, 1.15)
        nu[ov["ring"]] = nu_vec[cm[ov["ring"]]] * fac[ov["ring"]]
        nu[ov["dil"]] = 0.60
    elif scen == "СНСФВ":
        nu[ov["ek"]] = 0.70 * nu_vec[EK]
    elif scen == "Инфаркт":
        for m in (ov["core"], ov["ring_inf"]):
            mk = m & (cm == KM)
            nu[mk] = 0.70 * nu_vec[KM]
    elif scen == "Воспаление":
        nu[ov["foci"]] = 2.00 * nu_vec[IK]
        amax[ov["foci"]] = 1.5
        J[ov["ring"]] = 0.15
        nu[ov["ring"]] = 0.25 * nu_vec[KM]

    R = np.full((N, N), R_0)
    M = np.full((N, N), M_0)
    a = a_norm.copy()

    if scen == "Фиброз":
        a[ov["fib_mask"]] = alpha_max_base[FB]
    if scen == "Воспаление":
        a[ov["foci"]] = 1.5
    if scen == "Аритмия":
        a[ov["am"]] = ARRHYTH_ALPHA_FACTOR * alpha_max_base[KM]

    # Q_ct% при t=0 после сценарной маски
    Q = compute_Q(cm, nu, a)

    M_f = np.full((N, N), M_FLOOR[scen])

    if scen == "Норма":
        noise_amp = noise_std_norm
    elif scen == "СНСФВ":
        noise_amp = 0.0
    else:
        noise_amp = noise_std

    G = G_base * g_scale

    for _ in range(steps):
        U = g * nu * R / (Km + R) * (1 + a)
        R = np.clip(R + dt * (D_R * laplacian(R) + J * (R_blood - R) - U), 0, 2)
        C = zeta * (lam0 + lam1 * np.maximum(0, a - a_norm)) * (
            1 + OMEGA * M / (M + K_M_cost)
        )
        Cc = coop(M, a, amax, g, cm, G)
        M = M + dt * (
            eta * U
            - C
            - (M - M_t) / tau_M
            - ovf * np.maximum(0, M - M_t) / tau_M
            + Cc
            + noise_amp * rng.standard_normal((N, N))
        )
        M_floor = M_f * (1 + 0.1 * np.tanh((M - M_f) / 0.05))
        M = np.minimum(np.maximum(M, M_floor), Mmax)
        Dc = dcoop(M, a, amax, g, cm, G)
        Da = (
            g * eta * nu * R / (Km + R)
            - zeta * lam1 * (a > a_norm) * (1 + OMEGA * M / (M + K_M_cost))
            + Dc
        )
        a = np.clip(
            a + dt * (mu * (a_norm - a) - theta * (M - M_t) / M_t + k_learn * Da),
            0, amax
        )

    M_KM = M[cm == KM]
    apd = ATP_to_APD(M_to_ATP(M))[cm == KM]

    return {
        "M": M, "R": R, "a": a, "cm": cm, "g": g, "J": J,
        "Q": Q,
        "mean_M": float(M_KM.mean()),
        "cv_M_KM": float(M_KM.std() / (M_KM.mean() + 1e-12)),
        "mean_apd": float(apd.mean()),
        "cv_apd_KM": float(apd.std() / (apd.mean() + 1e-12)),
        "frac_necrosis": float((M_KM < M_necrosis).mean() * 100),
        "frac_deficit": float(((M_KM >= M_necrosis) & (M_KM < M_dysfunction)).mean() * 100),
        "frac_penumbra": float(((M_KM >= M_dysfunction) & (M_KM < 0.55)).mean() * 100),
        "frac_homeo": float((M_KM >= 0.55).mean() * 100),
        "grad_J": mean_abs_grad(J),
        "grad_g": mean_abs_grad(g),
        "grad_M": mean_abs_grad(M),
    }

# =====================================================================
# 6. РИСУНКИ
# =====================================================================
def make_six_maps(results, filename="fig_metabolic_6maps.png"):
    order = ["Норма", "Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"]
    titles = {
        "Норма": "Норма", "Фиброз": "Фиброз (ХФП)",
        "Инфаркт": "Инфаркт", "Воспаление": "Воспаление",
        "Аритмия": "Аритмия", "СНСФВ": "СНСФВ",
    }
    fig, axes = plt.subplots(2, 3, figsize=(11, 8))
    vmin, vmax = 0.03, 0.65
    im = None
    for i, sc in enumerate(order):
        ax = axes[i // 3, i % 3]
        im = ax.imshow(
            results[sc]["M"], origin="lower", cmap="gray",
            vmin=vmin, vmax=vmax, extent=[0, N, 0, N],
            interpolation="nearest"
        )
        q = results[sc]["Q"]
        ax.set_title(
            f"{titles[sc]}\n"
            f"⟨M⟩ = {results[sc]['mean_M']:.2f} "
            f"CV(M) = {results[sc]['cv_M_KM']:.2f}\n"
            f"Q = {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}",
            fontsize=9
        )
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(right=0.88, hspace=0.35, wspace=0.10)
    cax = fig.add_axes([0.91, 0.15, 0.018, 0.70])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("метаболический капитал M", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    fig.suptitle("Метаболическая гетерогенность миокарда: норма и пять патологий",
                 fontsize=13, y=0.97)
    path = os.path.abspath(filename)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f" ✓ {filename} → {path} ({max(1, os.path.getsize(path) // 1024)} КБ)")
    plt.close(fig)
    _display_or_save(path)

def make_fig_S2(sens, sens_rel, filename="supp_fig_S2_gbase_sensitivity.png"):
    order = ["Фиброз", "СНСФВ"]
    scales = [0.5, 1.0, 2.0]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.2))
    vmin, vmax = 0.03, 0.65
    im = None
    for r, sc in enumerate(order):
        for c, scale in enumerate(scales):
            ax = axes[r, c]
            res = sens[(sc, scale)]
            im = ax.imshow(
                res["M"], origin="lower", cmap="gray",
                vmin=vmin, vmax=vmax, extent=[0, N, 0, N],
                interpolation="nearest"
            )
            ax.set_title(
                f"{sc} G×{scale:.1f}\n"
                f"⟨M⟩={res['mean_M']:.2f} "
                f"CV(M)={res['cv_M_KM']:.2f}",
                fontsize=9
            )
            ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(right=0.88, top=0.84, hspace=0.40, wspace=0.10)
    cax = fig.add_axes([0.91, 0.12, 0.018, 0.68])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("метаболический капитал M", fontsize=10)
    f_rel = sens_rel["Фиброз"]
    s_rel = sens_rel["СНСФВ"]
    suptitle = (
        "Figure S2. Чувствительность к масштабу G_base\n"
        f"Фиброз: ΔCV(M) ≈ {f_rel['cv_M_range_pct']:.1f}% от базы "
        f"(структурная мозаика); "
        f"СНСФВ: ΔCV(M) ≈ {s_rel['cv_M_range_pct']:.1f}%, "
        "но абсолютные CV(M) в 4–5 раз меньше (эмерджентная квазиоднородность)"
    )
    fig.suptitle(suptitle, fontsize=10, y=0.985)
    path = os.path.abspath(filename)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f" ✓ {filename} → {path} ({max(1, os.path.getsize(path) // 1024)} КБ)")
    plt.close(fig)
    _display_or_save(path)

def make_fig_S3(results, filename="supp_fig_S3_intermediate.png"):
    order = ["Инфаркт", "Воспаление", "Аритмия"]
    titles = {
        "Инфаркт": "A. Инфаркт",
        "Воспаление": "B. Воспаление",
        "Аритмия": "C. Аритмия",
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    vmin, vmax = 0.03, 0.65
    im = None
    for i, sc in enumerate(order):
        ax = axes[i]
        im = ax.imshow(
            results[sc]["M"], origin="lower", cmap="gray",
            vmin=vmin, vmax=vmax, extent=[0, N, 0, N],
            interpolation="nearest"
        )
        ax.set_title(
            f"{titles[sc]}\n"
            f"⟨M⟩ = {results[sc]['mean_M']:.2f} "
            f"CV(M) = {results[sc]['cv_M_KM']:.2f}",
            fontsize=10
        )
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(right=0.88, wspace=0.10)
    cax = fig.add_axes([0.91, 0.15, 0.018, 0.70])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("метаболический капитал M", fontsize=10)
    fig.suptitle(
        "Figure S3. Промежуточные сценарии: Инфаркт, Воспаление, Аритмия",
        fontsize=12, y=1.02
    )
    path = os.path.abspath(filename)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f" ✓ {filename} → {path} ({max(1, os.path.getsize(path) // 1024)} КБ)")
    plt.close(fig)
    _display_or_save(path)

# =====================================================================
# 7. LEGACY-ТОЧКИ (не PASS/FAIL)
# =====================================================================
LEGACY_S1 = {
    "Норма": (0.640, 0.020, 260.6, 0.006),
    "Фиброз": (0.338, 0.233, 220.6, 0.072),
    "Инфаркт": (0.539, 0.346, 243.6, 0.132),
    "Воспаление": (0.354, 0.424, 218.6, 0.126),
    "Аритмия": (0.624, 0.099, 258.9, 0.024),
    "СНСФВ": (0.385, 0.014, 232.8, 0.005),  # legacy
}

LEGACY_S2 = {
    "Норма": (0.00, 0.00, 0.00, 100.00),
    "Фиброз": (0.00, 66.59, 33.33, 0.08),
    "Инфаркт": (0.00, 23.27, 0.00, 76.73),
    "Воспаление": (0.00, 57.97, 34.50, 7.54),
    "Аритмия": (0.00, 0.00, 7.43, 92.57),
    "СНСФВ": (0.00, 62.00, 38.00, 0.00),  # legacy
}

def print_summary(results):
    print("\n" + "=" * 104)
    print("СВОДНАЯ ТАБЛИЦА: модель vs LEGACY_S1 (НЕ PASS/FAIL; см. финальные Table S1/S2)")
    print("=" * 104)
    header = (
        f"{'Сценарий':<14}"
        f"{'⟨M⟩ мод':>10}{'⟨M⟩ L_S1':>10}"
        f"{'CV(M) мод':>12}{'CV(M) L_S1':>12}"
        f"{'⟨APD⟩ мод':>12}{'⟨APD⟩ L_S1':>12}"
        f"{'CV(APD) мод':>14}{'CV(APD) L_S1':>14}"
    )
    print(header)
    print("-" * len(header))
    for sc in ["Норма", "Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"]:
        e = LEGACY_S1[sc]
        m = results[sc]
        print(
            f"{sc:<14}"
            f"{m['mean_M']:>10.3f}{e[0]:>10.3f}"
            f"{m['cv_M_KM']:>12.3f}{e[1]:>12.3f}"
            f"{m['mean_apd']:>12.1f}{e[2]:>12.1f}"
            f"{m['cv_apd_KM']:>14.3f}{e[3]:>14.3f}"
        )
    print("=" * len(header))

    print("\n" + "=" * 104)
    print("Q_ct% при t=0 (после сценарной маски): KM / FB / EK / IK")
    print("=" * 104)
    for sc in ["Норма", "Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"]:
        q = results[sc]["Q"]
        print(f"{sc:<14} {q[0]:5.1f} / {q[1]:5.1f} / {q[2]:5.1f} / {q[3]:5.1f}")
    print("=" * 104)

    print("\n" + "=" * 104)
    print("СВОДНАЯ ТАБЛИЦА: модель vs LEGACY_S2 (фракции КМ, %; НЕ PASS/FAIL)")
    print("=" * 104)
    header = (
        f"{'Сценарий':<14}"
        f"{'некроз мод':>12}{'некроз L_S2':>12}"
        f"{'дефицит мод':>14}{'дефицит L_S2':>14}"
        f"{'пенумбра мод':>15}{'пенумбра L_S2':>15}"
        f"{'гомеостаз мод':>16}{'гомеостаз L_S2':>16}"
    )
    print(header)
    print("-" * len(header))
    for sc in ["Норма", "Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"]:
        e = LEGACY_S2[sc]
        m = results[sc]
        print(
            f"{sc:<14}"
            f"{m['frac_necrosis']:>12.2f}{e[0]:>12.2f}"
            f"{m['frac_deficit']:>14.2f}{e[1]:>14.2f}"
            f"{m['frac_penumbra']:>15.2f}{e[2]:>15.2f}"
            f"{m['frac_homeo']:>16.2f}{e[3]:>16.2f}"
        )
    print("=" * len(header))

    actual_s1 = {
        sc: (
            r["mean_M"], r["cv_M_KM"], r["mean_apd"], r["cv_apd_KM"],
            r["Q"][0], r["Q"][1], r["Q"][2], r["Q"][3],
        )
        for sc, r in results.items()
    }
    actual_s2 = {
        sc: (
            r["frac_necrosis"], r["frac_deficit"],
            r["frac_penumbra"], r["frac_homeo"],
        )
        for sc, r in results.items()
    }

    with open("actual_S1.json", "w", encoding="utf-8") as f:
        json.dump(actual_s1, f, ensure_ascii=False, indent=2)
    with open("actual_S2.json", "w", encoding="utf-8") as f:
        json.dump(actual_s2, f, ensure_ascii=False, indent=2)

    print("Фактические метрики сохранены: actual_S1.json / actual_S2.json")
    print("LEGACY_S1/S2 — reference предыдущей версии, а не PASS/FAIL-критерий.")

# =====================================================================
# 8. MAIN
# =====================================================================
def main():
    try:
        os.chdir("/content")
    except Exception:
        pass

    validate_calibration()
    print("=" * 88)
    print("МОДЕЛЬ МЕТАБОЛИЧЕСКОЙ ЭКОСИСТЕМЫ МИОКАРДА")
    print("=" * 88)
    print("Калибровка M->ATP->APD: OK (якоря 5.69->255, 0.370->3.70, necrosis 0.8-1.4)")
    print("CV = spatial coefficient of variation (SD/mean); conduction velocity не считается")
    print("Q = Q_ct% при t=0 (KM / FB / EK / IK)")
    print("=" * 88)

    print("\nЗапуск 6 сценариев...")
    results = {}
    for sc in ["Норма", "Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"]:
        t0 = time.time()
        results[sc] = simulate(sc)
        m = results[sc]
        q = m["Q"]
        print(
            f" {sc:<12} ⟨M⟩={m['mean_M']:.3f} CV(M)={m['cv_M_KM']:.3f} "
            f"⟨APD⟩={m['mean_apd']:.1f} мс CV(APD)={m['cv_apd_KM']:.3f} "
            f"Q={q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}/{q[3]:.1f} "
            f"({time.time() - t0:.1f} с)"
        )

    print_summary(results)

    make_six_maps(results, "fig_metabolic_6maps.png")
    make_fig_S3(results, "supp_fig_S3_intermediate.png")

    # --- АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ к G_base (двухпроходный) ---
    print("\n" + "=" * 88)
    print("АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ к G_base (§3.4, Table S3.1)")
    print("=" * 88)
    print(
        f"{'Сценарий':<10}{'G_base':>8}"
        f"{'⟨M⟩':>9}{'CV(M)':>9}"
        f"{'ΔCV(M), %':>12}"
        f"{'⟨APD⟩':>9}{'CV(APD)':>10}"
        f"{'ΔCV(APD), %':>13}"
    )
    print("-" * 84)

    sens = {}
    sens_rel = {}
    for sc in ["Фиброз", "СНСФВ"]:
        for scale in [0.5, 1.0, 2.0]:
            sens[(sc, scale)] = simulate(sc, g_scale=scale)
        base = sens[(sc, 1.0)]
        cvs = [sens[(sc, s)]["cv_M_KM"] for s in [0.5, 1.0, 2.0]]
        cva = [sens[(sc, s)]["cv_apd_KM"] for s in [0.5, 1.0, 2.0]]
        sens_rel[sc] = {
            "cv_M_range_pct": (max(cvs) - min(cvs)) / base["cv_M_KM"] * 100,
            "cv_apd_range_pct": (max(cva) - min(cva)) / base["cv_apd_KM"] * 100,
        }
        for scale in [0.5, 1.0, 2.0]:
            r = sens[(sc, scale)]
            d_cvm = (r["cv_M_KM"] / base["cv_M_KM"] - 1) * 100
            d_cva = (r["cv_apd_KM"] / base["cv_apd_KM"] - 1) * 100
            print(
                f"{sc:<10}{scale:>8.1f}"
                f"{r['mean_M']:>9.3f}{r['cv_M_KM']:>9.3f}"
                f"{d_cvm:>+12.1f}"
                f"{r['mean_apd']:>9.1f}{r['cv_apd_KM']:>10.3f}"
                f"{d_cva:>+13.1f}"
            )
        print(
            f" → {sc}: полный размах CV(M) = "
            f"{sens_rel[sc]['cv_M_range_pct']:.1f}% от базы; "
            f"CV(APD) = {sens_rel[sc]['cv_apd_range_pct']:.1f}%"
        )
    print("-" * 84)

    with open("sens_rel.json", "w", encoding="utf-8") as f:
        json.dump(sens_rel, f, ensure_ascii=False, indent=2)

    print("Интерпретация:")
    print(" - Фиброз: структурная гетерогенность доминирует,")
    print("   G_base модулирует CV(M) лишь в пределах нескольких %.")
    print(" - СНСФВ: гетерогенность эмерджентная; относительная")
    print("   чувствительность к G_base выше, но абсолютные CV(M)")
    print("   остаются в 4–5 раз меньше, чем при фиброзе,")
    print("   поэтому квазиоднородность СНСФВ сохраняется.")
    print("sens_rel.json сохранён.")

    make_fig_S2(sens, sens_rel, "supp_fig_S2_gbase_sensitivity.png")

    print("\nГотово: fig_metabolic_6maps.png, supp_fig_S2_gbase_sensitivity.png,")
    print("        supp_fig_S3_intermediate.png,")
    print("        actual_S1.json, actual_S2.json, sens_rel.json")

if __name__ == "__main__":
    main()
