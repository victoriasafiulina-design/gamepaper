#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Пространственно-распределённая модель метаболического гомеостаза миокарда.
Ансамблевая симуляция (N = 20), анализ чувствительности к G_base,
контрольный абляционный тест (N = 10) и статистический анализ
(Шапиро-Уилк, t-критерий Стьюдента / U-критерий Манна-Уитни, поправка Холма-Бонферрони).
"""

import json
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.stats import mannwhitneyu, shapiro, ttest_ind

# ==========================================
# 1. КАНОНИЧЕСКИЕ ПАРАМЕТРЫ
# ==========================================
N = 64
steps = 3000          # T_total = 3000 * 0.01 = 30.0
dt = 0.01             # Безопасный шаг КФЛ с учётом анизотропии 2:1
BASE_SEED = 20240501
N_ENSEMBLE = 20

KM, FB, EK, IK = 0, 1, 2, 3
CELL_NAMES = ["КМ", "ФБ", "ЭК", "ИК"]

CELL_VOL_UM3 = np.array([25000.0, 2500.0, 1200.0, 800.0])
VOXEL_VOL_UM3 = 470.0 * 470.0 * 15.0

ATP_normal = 5.69
M_normal = 0.59
M_dysfunction = 0.370
M_necrosis = 0.10
BETA_M_ATP = 0.923

ANISO_X, ANISO_Y = 1.333, 0.667
D_R_BASE = 0.15
R_blood, R_0, M_0 = 1.0, 0.50, 0.55
K_M_cost, k_learn = 0.10, 1.0
SIGMA_MIN, SIGMA_MAX = 0.05, 1.00
OMEGA, ZETA_FB = 0.25, 0.3

noise_std = 0.003
noise_std_norm = 0.001
hfpef_spasm_std = 0.035

nu_vec = np.array([0.85, 0.75, 0.70, 1.20])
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

M_FLOOR = {"Норма": 0.02, "Фиброз": 0.02, "Инфаркт": 0.01, "Воспаление": 0.02, "Аритмия": 0.02, "СНСФВ": 0.03}
SCENARIO_J0 = {"Норма": 0.80, "Фиброз": 0.80, "Инфаркт": 0.80, "Воспаление": 0.50, "Аритмия": 0.80, "СНСФВ": 0.32}
INFL_FOCI_COORDS = [(24, 26, 5), (42, 32, 4), (14, 42, 5), (52, 50, 4), (10, 10, 3), (50, 15, 4)]

# ==========================================
# 2. КАЛИБРОВКА И МАТЕМАТИЧЕСКИЕ ОПЕРАТОРЫ
# ==========================================
ATP_APD_ANCHORS = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 5.69, 7.0, 8.0])
APD_ANCHORS = np.array([100., 130., 150., 185., 212., 245., 255., 273., 285.])
_interp = PchipInterpolator(ATP_APD_ANCHORS, APD_ANCHORS)

def M_to_ATP(M):
    return ATP_normal * (np.maximum(M, 0.0) / M_normal) ** BETA_M_ATP

def ATP_to_APD(a):
    return _interp(np.clip(a, 0.0, 8.0))

def validate_calibration():
    apd = float(ATP_to_APD(M_to_ATP(0.59)))
    assert abs(apd - 255.0) < 0.5, f"Ошибка якоря APD: {apd}"
    atp_dys = float(M_to_ATP(0.370))
    assert abs(atp_dys - 3.70) < 0.01, f"Ошибка якоря дисфункции: {atp_dys}"
    atp_nec = float(M_to_ATP(M_necrosis))
    assert 0.8 <= atp_nec <= 1.4, f"Ошибка якоря некроза: {atp_nec}"
    grid = np.linspace(0, 8, 512)
    assert np.all(np.diff(ATP_to_APD(grid)) >= -1e-9), "Нарушена монотонность сплайна"

def unit_var_2d(x):
    return (x - x.mean()) / (x.std() + 1e-12)

def torus_dist_2d(m):
    return distance_transform_edt(~np.tile(m, (3, 3)))[N:2 * N, N:2 * N]

def anisotropic_laplacian_batch(F):
    d2x = np.roll(F, 1, axis=2) + np.roll(F, -1, axis=2) - 2.0 * F
    d2y = np.roll(F, 1, axis=1) + np.roll(F, -1, axis=1) - 2.0 * F
    return ANISO_X * d2x + ANISO_Y * d2y

def phi(a, am):
    return SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) / (1.0 + np.exp((a / (am + 1e-9) - 0.5) / 0.1))

def dphi(a, am):
    z = (a / (am + 1e-9) - 0.5) / 0.1
    ez = np.exp(z)
    return -(SIGMA_MAX - SIGMA_MIN) * ez / (1.0 + ez) ** 2 / 0.1 / (am + 1e-9)

def coop_aniso_batch(M, a, am, g, ct, G, deriv=False):
    t = np.zeros_like(M)
    p_self = dphi(a, am) if deriv else phi(a, am)
    p_other = phi(a, am)
    for dy, dx, w_aniso in [(-1, 0, ANISO_Y), (1, 0, ANISO_Y), (0, -1, ANISO_X), (0, 1, ANISO_X)]:
        Mn = np.roll(M, (dy, dx), axis=(1, 2))
        pn = np.roll(p_other, (dy, dx), axis=(1, 2))
        gn = np.roll(g, (dy, dx), axis=(1, 2))
        ctn = np.roll(ct, (dy, dx), axis=(1, 2))
        t += w_aniso * G[ct, ctn] * p_self * pn * np.minimum(g, gn) * (Mn - M)
    return t

def mix_voxel_params(vol_b, param_vec):
    return np.einsum('bijk,k->bij', vol_b, param_vec)

# ==========================================
# 3. ГЕНЕРАЦИЯ ГИСТОЛОГИИ И СЦЕНАРИЕВ
# ==========================================
def generate_histology_one(rng):
    cm = np.full((N, N), KM, dtype=np.int32)
    vol_map = np.zeros((N, N, 4), dtype=np.float64)
    vol_map[:] = [0.85, 0.06, 0.07, 0.02]

    vessel_mask = np.zeros((N, N), dtype=bool)
    for y_base in range(3, N, 6):
        y_curr = y_base
        for x in range(N):
            if rng.random() < 0.15:
                y_curr = (y_curr + int(rng.choice([-1, 1]))) % N
            vessel_mask[y_curr, x] = True
            if rng.random() < 0.06:
                for dy in range(1, 5):
                    vessel_mask[(y_curr + dy) % N, x] = True

    cm[vessel_mask] = EK
    vol_map[vessel_mask] = [0.15, 0.10, 0.65, 0.10]

    perivasc = binary_dilation(vessel_mask, iterations=1) & (~vessel_mask)
    pv_coords = np.argwhere(perivasc)
    rng.shuffle(pv_coords)
    n_ik = int(0.28 * len(pv_coords))
    n_fb = int(0.35 * len(pv_coords))

    for y, x in pv_coords[:n_ik]:
        cm[y, x] = IK
        vol_map[y, x] = [0.35, 0.15, 0.15, 0.35]
    for y, x in pv_coords[n_ik:n_ik + n_fb]:
        cm[y, x] = FB
        vol_map[y, x] = [0.35, 0.45, 0.12, 0.08]

    return cm, vol_map, vessel_mask

def init_batch(scen, n_runs=N_ENSEMBLE):
    xx, yy = np.meshgrid(np.arange(N), np.arange(N))
    cm_b = np.zeros((n_runs, N, N), dtype=np.int32)
    vol_b = np.zeros((n_runs, N, N, 4), dtype=np.float64)
    J_b = np.zeros((n_runs, N, N), dtype=np.float64)
    g_b = np.ones((n_runs, N, N), dtype=np.float64)
    nu_b = np.zeros((n_runs, N, N), dtype=np.float64)
    amax_b = np.zeros((n_runs, N, N), dtype=np.float64)
    a_init_b = np.zeros((n_runs, N, N), dtype=np.float64)

    for b in range(n_runs):
        rng = np.random.default_rng(BASE_SEED + b * 101)
        cm, vol, vessel_mask = generate_histology_one(rng)
        J = np.full((N, N), SCENARIO_J0[scen]) * np.clip(1.15 - 0.08 * torus_dist_2d(vessel_mask), 0.75, 1.15)
        g = np.ones((N, N))
        ov = {}

        if scen == "Норма":
            J *= (1.0 + 0.02 * unit_var_2d(gaussian_filter(rng.standard_normal((N, N)), sigma=15)))
        elif scen == "Фиброз":
            fm = np.zeros((N, N), dtype=bool)
            for _ in range(14):
                x0, y0 = rng.integers(0, N, 2)
                ang = rng.normal(0.0, 0.35)
                for t in range(40):
                    fm[int(y0 + t * np.sin(ang)) % N, int(x0 + t * np.cos(ang)) % N] = True
            cm[fm] = FB
            vol[fm] = [0.15, 0.70, 0.08, 0.07]
            d = torus_dist_2d(fm)
            J *= np.clip(0.10 + 0.90 * np.tanh(d / 12.0), 0.10, 1.0)
            ring = (d >= 0.5) & (d <= 3.0) & (~fm)
            dil = (d >= 0.5) & (d <= 2.0) & (cm == KM) & (~fm)
            g[fm], g[ring], g[dil], J[dil] = 0.30, 0.50, 0.70, 0.20
            ov.update(fib_mask=fm, d_field=d, dil=dil, ring=ring)
        elif scen == "СНСФВ":
            J *= (1.0 + 0.05 * unit_var_2d(gaussian_filter(rng.standard_normal((N, N)), sigma=8)))
            ov["ek"] = (cm == EK)
            g[ov["ek"]] = 0.50
        elif scen == "Инфаркт":
            d2 = (xx - 32) ** 2 + (yy - 32) ** 2
            core, ring = d2 < 121, (d2 >= 121) & (d2 < 289)
            J[ring], g[ring] = 0.30, 0.30
            J[core] = 0.30 * (1.0 - 0.98 * np.clip(1.0 - np.sqrt(d2[core]) / 11.0, 0.0, 1.0))
            g[core] = 0.05
            ov.update(core=core, ring_inf=ring)
        elif scen == "Воспаление":
            cm_before = cm.copy()
            foci, ring = np.zeros((N, N), dtype=bool), np.zeros((N, N), dtype=bool)
            for cx, cy, r in INFL_FOCI_COORDS:
                d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                conv = d2 < r ** 2
                cm[conv] = IK
                vol[conv] = [0.10, 0.15, 0.10, 0.65]
                foci |= conv
                ring |= (d2 >= r ** 2) & (d2 < (r + 8) ** 2) & (cm_before == KM)
            ov.update(foci=foci, ring=ring)
        elif scen == "Аритмия":
            am = np.zeros((N, N), dtype=bool)
            for _ in range(25):
                cx, cy = rng.integers(4, N - 4, 2)
                r = rng.integers(1, 4)
                am |= ((xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2)
            am_km = am & (cm == KM)
            g[am_km & (g > 0.50)] = 0.35
            ov["am"] = am_km

        nu = np.einsum('ijk,k->ij', vol, nu_vec)
        amax = np.einsum('ijk,k->ij', vol, alpha_max_base)
        a_init = np.einsum('ijk,k->ij', vol, alpha_norm_vec)

        if scen == "Фиброз":
            fm, d = ov["fib_mask"], ov["d_field"]
            nu[fm], amax[fm], a_init[fm] = 1.10, 1.20, 1.20
            nu[ov["ring"]] *= np.clip(1.15 - 0.15 * np.tanh(d / 12.0), 1.00, 1.15)[ov["ring"]]
            nu[ov["dil"]] = 0.60
        elif scen == "СНСФВ":
            nu[ov["ek"]] *= 0.70
        elif scen == "Инфаркт":
            for m in (ov["core"], ov["ring_inf"]):
                nu[m & (cm == KM)] *= 0.70
        elif scen == "Воспаление":
            nu[ov["foci"]], amax[ov["foci"]], a_init[ov["foci"]] = 2.40, 1.50, 1.50
            J[ov["ring"]] = 0.15
            nu[ov["ring"]] *= 0.25
        elif scen == "Аритмия":
            a_init[ov["am"]] = 0.95 * alpha_max_base[KM]

        cm_b[b], vol_b[b], J_b[b], g_b[b] = cm, vol, J, g
        nu_b[b], amax_b[b], a_init_b[b] = nu, amax, a_init

    return cm_b, vol_b, J_b, g_b, nu_b, amax_b, a_init_b

# ==========================================
# 4. ОСНОВНАЯ СИМУЛЯЦИЯ И АБЛЯЦИОННЫЙ ТЕСТ
# ==========================================
def run_sim(scen, n_runs=N_ENSEMBLE, g_scale=1.0):
    cm_b, vol_b, J_base_b, g_b, nu_b, amax_b, a_b = init_batch(scen, n_runs)

    M_t = mix_voxel_params(vol_b, M_target_vec)
    a_norm = mix_voxel_params(vol_b, alpha_norm_vec)
    mu = mix_voxel_params(vol_b, mu_vec)
    theta = mix_voxel_params(vol_b, theta_vec)
    tau_M = mix_voxel_params(vol_b, tau_M_vec)
    eta = mix_voxel_params(vol_b, eta_vec)
    Km = mix_voxel_params(vol_b, K_m_ct)
    lam0 = mix_voxel_params(vol_b, lambda_0_vec)
    lam1 = mix_voxel_params(vol_b, lambda_1_vec)
    ovf = mix_voxel_params(vol_b, ovf_weights)
    Mmax = mix_voxel_params(vol_b, M_max_ct)
    zeta = mix_voxel_params(vol_b, zeta_vec)

    Q_runs = np.zeros((n_runs, 4))
    for b in range(n_runs):
        req_voxel = nu_b[b] * (1.0 + a_b[b])
        type_req = np.einsum('ij,ijk->k', req_voxel, vol_b[b])
        Q_runs[b] = 100.0 * type_req / (type_req.sum() + 1e-12)

    R = np.full((n_runs, N, N), R_0, dtype=np.float64)
    M = np.full((n_runs, N, N), M_0, dtype=np.float64)
    M_f = M_FLOOR[scen]
    noise_amp = noise_std_norm if scen == "Норма" else noise_std
    G = G_base * g_scale
    rng_dyn = np.random.default_rng(BASE_SEED + 9999)
    spasm = np.zeros((n_runs, N, N), dtype=np.float64)

    for step in range(steps):
        if scen == "СНСФВ":
            if step % 50 == 0:
                raw = rng_dyn.standard_normal((n_runs, N, N))
                for b in range(n_runs):
                    spasm[b] = hfpef_spasm_std * unit_var_2d(gaussian_filter(raw[b], sigma=3.0))
            J_curr = np.clip(J_base_b * (1.0 + spasm), 0.05, 1.0)
        else:
            J_curr = J_base_b

        U = g_b * nu_b * R / (Km + R) * (1.0 + a_b)
        R = np.clip(R + dt * (D_R_BASE * anisotropic_laplacian_batch(R) + J_curr * (R_blood - R) - U), 0.0, 2.0)

        C = zeta * (lam0 + lam1 * np.maximum(0.0, a_b - a_norm)) * (1.0 + OMEGA * M / (M + K_M_cost))
        Cc = coop_aniso_batch(M, a_b, amax_b, g_b, cm_b, G, deriv=False)
        M += dt * (
            eta * U
            - C
            - (M - M_t) / tau_M
            - ovf * np.maximum(0.0, M - M_t) / tau_M
            + Cc
            + noise_amp * rng_dyn.standard_normal((n_runs, N, N))
        )
        M = np.minimum(np.maximum(M, M_f * (1.0 + 0.1 * np.tanh((M - M_f) / 0.05))), Mmax)

        Dc = coop_aniso_batch(M, a_b, amax_b, g_b, cm_b, G, deriv=True)
        Da = g_b * eta * nu_b * R / (Km + R) - zeta * lam1 * (a_b > a_norm) * (1.0 + OMEGA * M / (M + K_M_cost)) + Dc
        a_b = np.clip(a_b + dt * (mu * (a_norm - a_b) - theta * (M - M_t) / M_t + k_learn * Da), 0.0, amax_b)

    apd_all = ATP_to_APD(M_to_ATP(M))
    res = {
        "M0": M[0], "cm0": cm_b[0], "g0": g_b[0], "J0": J_base_b[0],
        "vol_mean": vol_b.mean(axis=(0, 1, 2)),
        "Q_runs": Q_runs,
        "Q_mean": Q_runs.mean(axis=0),
        "Q_sd": Q_runs.std(axis=0, ddof=1) if n_runs > 1 else np.zeros(4),
        "raw": {}
    }

    vals = {k: [] for k in ["mean_M", "cv_M", "mean_apd", "cv_apd", "nec", "def", "pen", "hom"]}
    for b in range(n_runs):
        mk = M[b][cm_b[b] == KM]
        ak = apd_all[b][cm_b[b] == KM]
        vals["mean_M"].append(mk.mean())
        vals["cv_M"].append(mk.std() / (mk.mean() + 1e-12))
        vals["mean_apd"].append(ak.mean())
        vals["cv_apd"].append(ak.std() / (ak.mean() + 1e-12))
        vals["nec"].append((mk < M_necrosis).mean() * 100.0)
        vals["def"].append(((mk >= M_necrosis) & (mk < M_dysfunction)).mean() * 100.0)
        vals["pen"].append(((mk >= M_dysfunction) & (mk < 0.55)).mean() * 100.0)
        vals["hom"].append((mk >= 0.55).mean() * 100.0)

    for k, v in vals.items():
        arr = np.array(v, dtype=np.float64)
        res["raw"][k] = arr
        sd = float(arr.std(ddof=1)) if n_runs > 1 else 0.0
        ci95 = float(1.96 * sd / np.sqrt(n_runs))
        res[k] = (float(arr.mean()), sd, ci95)
    return res

def run_ablation(scen, mode="full", n_runs=10):
    """
    Контрольный абляционный тест:
    - 'full': полная модель (конкуренция + кооперация)
    - 'no_coop': отключение кооперации через щелевые контакты (G_base = 0)
    - 'no_comp': отключение адаптивной конкуренции (k_learn = 0, theta = 0, a = a_norm)
    """
    cm_b, vol_b, J_base_b, g_b, nu_b, amax_b, a_b = init_batch(scen, n_runs)

    M_t = mix_voxel_params(vol_b, M_target_vec)
    a_norm = mix_voxel_params(vol_b, alpha_norm_vec)
    mu = mix_voxel_params(vol_b, mu_vec)
    theta = np.zeros_like(M_t) if mode == "no_comp" else mix_voxel_params(vol_b, theta_vec)
    tau_M = mix_voxel_params(vol_b, tau_M_vec)
    eta = mix_voxel_params(vol_b, eta_vec)
    Km = mix_voxel_params(vol_b, K_m_ct)
    lam0 = mix_voxel_params(vol_b, lambda_0_vec)
    lam1 = mix_voxel_params(vol_b, lambda_1_vec)
    ovf = mix_voxel_params(vol_b, ovf_weights)
    Mmax = mix_voxel_params(vol_b, M_max_ct)
    zeta = mix_voxel_params(vol_b, zeta_vec)

    if mode == "no_comp":
        a_b = a_norm.copy()
        k_eff = 0.0
    else:
        k_eff = k_learn

    G = np.zeros_like(G_base) if mode == "no_coop" else G_base.copy()

    R = np.full((n_runs, N, N), R_0, dtype=np.float64)
    M = np.full((n_runs, N, N), M_0, dtype=np.float64)
    M_f = M_FLOOR[scen]
    noise_amp = noise_std_norm if scen == "Норма" else noise_std
    rng_dyn = np.random.default_rng(BASE_SEED + 7777)
    spasm = np.zeros((n_runs, N, N), dtype=np.float64)

    for step in range(steps):
        if scen == "СНСФВ":
            if step % 50 == 0:
                raw = rng_dyn.standard_normal((n_runs, N, N))
                for b in range(n_runs):
                    spasm[b] = hfpef_spasm_std * unit_var_2d(gaussian_filter(raw[b], sigma=3.0))
            J_curr = np.clip(J_base_b * (1.0 + spasm), 0.05, 1.0)
        else:
            J_curr = J_base_b

        U = g_b * nu_b * R / (Km + R) * (1.0 + a_b)
        R = np.clip(R + dt * (D_R_BASE * anisotropic_laplacian_batch(R) + J_curr * (R_blood - R) - U), 0.0, 2.0)

        C = zeta * (lam0 + lam1 * np.maximum(0.0, a_b - a_norm)) * (1.0 + OMEGA * M / (M + K_M_cost))
        Cc = coop_aniso_batch(M, a_b, amax_b, g_b, cm_b, G, deriv=False)
        M += dt * (
            eta * U
            - C
            - (M - M_t) / tau_M
            - ovf * np.maximum(0.0, M - M_t) / tau_M
            + Cc
            + noise_amp * rng_dyn.standard_normal((n_runs, N, N))
        )
        M = np.minimum(np.maximum(M, M_f * (1.0 + 0.1 * np.tanh((M - M_f) / 0.05))), Mmax)

        if mode != "no_comp":
            Dc = coop_aniso_batch(M, a_b, amax_b, g_b, cm_b, G, deriv=True)
            Da = g_b * eta * nu_b * R / (Km + R) - zeta * lam1 * (a_b > a_norm) * (1.0 + OMEGA * M / (M + K_M_cost)) + Dc
            a_b = np.clip(a_b + dt * (mu * (a_norm - a_b) - theta * (M - M_t) / M_t + k_eff * Da), 0.0, amax_b)

    mean_m_arr = np.zeros(n_runs, dtype=np.float64)
    cv_m_arr = np.zeros(n_runs, dtype=np.float64)
    for b in range(n_runs):
        mk = M[b][cm_b[b] == KM]
        mean_m_arr[b] = mk.mean()
        cv_m_arr[b] = mk.std() / (mk.mean() + 1e-12)

    return {
        "mean_M": (float(mean_m_arr.mean()), float(mean_m_arr.std(ddof=1))),
        "cv_M": (float(cv_m_arr.mean()), float(cv_m_arr.std(ddof=1))),
        "raw": {"mean_M": mean_m_arr, "cv_M": cv_m_arr}
    }

# ==========================================
# 5. СТАТИСТИЧЕСКИЙ АНАЛИЗ
# ==========================================
def holm_bonferroni(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    p_sorted = p[order]
    adj_sorted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank in range(m):
        val = p_sorted[rank] * (m - rank)
        running_max = max(running_max, val)
        adj_sorted[rank] = min(1.0, running_max)
    adj = np.zeros(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj.tolist()

def compare_two_samples(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.ptp(x) < 1e-12 and np.ptp(y) < 1e-12:
        if abs(x[0] - y[0]) < 1e-12:
            return 1.0, "identical_const"
        _, p_u = mannwhitneyu(x, y, alternative="two-sided")
        return float(p_u), "mann_whitney_const"
    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        _, p_u = mannwhitneyu(x, y, alternative="two-sided")
        return float(p_u), "mann_whitney_zero_var"
    p_sw_x = shapiro(x).pvalue
    p_sw_y = shapiro(y).pvalue
    if p_sw_x >= 0.05 and p_sw_y >= 0.05:
        _, p_t = ttest_ind(x, y, equal_var=False, alternative="two-sided")
        return float(p_t), "welch_t_test"
    _, p_u = mannwhitneyu(x, y, alternative="two-sided")
    return float(p_u), "mann_whitney_u"

def format_p(p):
    if p < 0.001:
        return f"{p:.2e} (***)"
    if p < 0.05:
        return f"{p:.4f} (*)"
    return f"{p:.4f} (н/з)"

def run_statistical_suite(out, sens_out, abl_out):
    stats_report = {"table1_and_2": {}, "table3_sensitivity": {}, "table4_ablation": {}}
    pathologies = ["Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"]
    metrics = ["mean_M", "cv_M", "mean_apd", "cv_apd", "nec", "def", "pen", "hom"]

    print("\n=== СТАТИСТИЧЕСКИЙ АНАЛИЗ (ТАБЛИЦЫ 1 И 2, ПОПРАВКА ХОЛМА-БОНФЕРРОНИ) ===", flush=True)
    for m in metrics:
        labels, p_raw_list, tests_used = [], [], []
        for sc in pathologies:
            p_val, t_name = compare_two_samples(out[sc]["raw"][m], out["Норма"]["raw"][m])
            labels.append(f"{sc}_vs_Норма")
            p_raw_list.append(p_val)
            tests_used.append(t_name)
        p_pair, t_pair = compare_two_samples(out["Фиброз"]["raw"][m], out["СНСФВ"]["raw"][m])
        labels.append("Фиброз_vs_СНСФВ")
        p_raw_list.append(p_pair)
        tests_used.append(t_pair)

        p_adj_list = holm_bonferroni(p_raw_list)
        stats_report["table1_and_2"][m] = {}
        print(f"\nМетрика: {m}", flush=True)
        for lbl, pr, pa, tn in zip(labels, p_raw_list, p_adj_list, tests_used):
            stats_report["table1_and_2"][m][lbl] = {"p_raw": pr, "p_adj": pa, "test": tn}
            print(f"  {lbl:<22} | {tn:<20} | p_raw={pr:.3e} | p_adj={format_p(pa)}", flush=True)

    q_ik_p, q_ik_t = compare_two_samples(out["Воспаление"]["Q_runs"][:, IK], out["Норма"]["Q_runs"][:, IK])
    q_km_p, q_km_t = compare_two_samples(out["Воспаление"]["Q_runs"][:, KM], out["Норма"]["Q_runs"][:, KM])
    q_adj = holm_bonferroni([q_ik_p, q_km_p])
    stats_report["table1_and_2"]["Q_inflammation"] = {
        "Q_IK_Воспаление_vs_Норма": {"p_raw": q_ik_p, "p_adj": q_adj[0], "test": q_ik_t},
        "Q_KM_Воспаление_vs_Норма": {"p_raw": q_km_p, "p_adj": q_adj[1], "test": q_km_t}
    }
    print(f"\nДоли запросов Q (Воспаление vs Норма): Q_ИК p_adj={format_p(q_adj[0])}, Q_КМ p_adj={format_p(q_adj[1])}", flush=True)

    print("\n=== СТАТИСТИЧЕСКИЙ АНАЛИЗ (ТАБЛИЦА 3: ЧУВСТВИТЕЛЬНОСТЬ К G_base) ===", flush=True)
    for sc in ["Фиброз", "СНСФВ"]:
        stats_report["table3_sensitivity"][sc] = {}
        for m in ["mean_M", "cv_M", "mean_apd", "cv_apd"]:
            pairs = [("0.5_vs_1.0", 0.5, 1.0), ("2.0_vs_1.0", 2.0, 1.0), ("0.5_vs_2.0", 0.5, 2.0)]
            p_raws, t_names = [], []
            for _, s1, s2 in pairs:
                pv, tn = compare_two_samples(sens_out[(sc, s1)]["raw"][m], sens_out[(sc, s2)]["raw"][m])
                p_raws.append(pv)
                t_names.append(tn)
            p_adjs = holm_bonferroni(p_raws)
            stats_report["table3_sensitivity"][sc][m] = {}
            for (lbl, _, _), pr, pa, tn in zip(pairs, p_raws, p_adjs, t_names):
                stats_report["table3_sensitivity"][sc][m][lbl] = {"p_raw": pr, "p_adj": pa, "test": tn}
                if m == "cv_M":
                    print(f"  {sc:<8} | CV(M) {lbl:<10} | {tn:<18} | p_adj={format_p(pa)}", flush=True)

    print("\n=== СТАТИСТИЧЕСКИЙ АНАЛИЗ (ТАБЛИЦА 4: АБЛЯЦИОННЫЙ ТЕСТ) ===", flush=True)
    for sc in ["Фиброз", "СНСФВ"]:
        stats_report["table4_ablation"][sc] = {}
        for m in ["mean_M", "cv_M"]:
            pairs = [("no_coop_vs_full", "no_coop"), ("no_comp_vs_full", "no_comp")]
            p_raws, t_names = [], []
            for _, m_code in pairs:
                pv, tn = compare_two_samples(abl_out[(sc, m_code)]["raw"][m], abl_out[(sc, "full")]["raw"][m])
                p_raws.append(pv)
                t_names.append(tn)
            p_adjs = holm_bonferroni(p_raws)
            stats_report["table4_ablation"][sc][m] = {}
            for (lbl, _), pr, pa, tn in zip(pairs, p_raws, p_adjs, t_names):
                stats_report["table4_ablation"][sc][m][lbl] = {"p_raw": pr, "p_adj": pa, "test": tn}
                print(f"  {sc:<8} | {m:<6} | {lbl:<16} | {tn:<18} | p_adj={format_p(pa)}", flush=True)

    return stats_report

# ==========================================
# 6. ТОЧКА ЗАПУСКА И ВЫВОД РЕЗУЛЬТАТОВ
# ==========================================
if __name__ == "__main__":
    validate_calibration()
    print("✓ Калибровка M ↔ [ATP] ↔ APD90 верифицирована успешно.", flush=True)

    scenarios = ["Норма", "Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"]
    out = {}

    print(f"\n=== ЗАПУСК АНСАМБЛЯ (N={N_ENSEMBLE}, steps={steps}, dt={dt}) ===", flush=True)
    for sc in scenarios:
        t0 = time.time()
        out[sc] = run_sim(sc)
        r = out[sc]
        m, cv, apd, cva = r["mean_M"], r["cv_M"], r["mean_apd"], r["cv_apd"]
        q = r["Q_mean"]
        print(
            f"{sc:<11} <M>={m[0]:.3f}+-{m[1]:.3f} (95%ДИ +-{m[2]:.3f}) | "
            f"CV(M)={cv[0]:.3f}+-{cv[1]:.3f} | <APD>={apd[0]:.1f}+-{apd[1]:.1f} | "
            f"CV(APD)={cva[0]:.3f}+-{cva[1]:.3f} | Q={q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f} "
            f"({time.time()-t0:.1f}с)", flush=True
        )

    vol_norm = out["Норма"]["vol_mean"]
    cells_per_voxel = (vol_norm * VOXEL_VOL_UM3) / CELL_VOL_UM3
    cell_num_frac = 100.0 * cells_per_voxel / cells_per_voxel.sum()
    print("\n=== ПЕРЕСЧЁТ ОБЪЁМНЫХ ДОЛЕЙ В ЧИСЛО КЛЕТОК НА УЗЕЛ 0.47x0.47x0.015 мм (Норма) ===", flush=True)
    for idx, name in enumerate(CELL_NAMES):
        print(
            f"{name:<4}: Объёмная доля = {vol_norm[idx]*100:5.1f}% | "
            f"Число клеток в узле ≈ {cells_per_voxel[idx]:6.1f} | "
            f"Численная доля = {cell_num_frac[idx]:5.1f}%", flush=True
        )

    print("\n=== ТАБЛИЦА 2: ФРАКЦИИ КМ (%, mean +- SD по ансамблю) ===", flush=True)
    for sc in scenarios:
        r = out[sc]
        print(
            f"{sc:<11} Некроз:{r['nec'][0]:5.2f}+-{r['nec'][1]:4.2f} | "
            f"Дефицит:{r['def'][0]:5.2f}+-{r['def'][1]:4.2f} | "
            f"Пенумбра:{r['pen'][0]:5.2f}+-{r['pen'][1]:4.2f} | "
            f"Гомеостаз:{r['hom'][0]:5.2f}+-{r['hom'][1]:4.2f}", flush=True
        )

    print("\n=== ТАБЛИЦА 3: ЧУВСТВИТЕЛЬНОСТЬ К G_base (N=20) ===", flush=True)
    sens_out = {}
    for sc in ["Фиброз", "СНСФВ"]:
        cvs = []
        for s in (0.5, 1.0, 2.0):
            rs = out[sc] if s == 1.0 else run_sim(sc, g_scale=s)
            sens_out[(sc, s)] = rs
            cvs.append(rs["cv_M"][0])
            print(
                f"{sc:<8} Gx{s:.1f}: <M>={rs['mean_M'][0]:.3f}+-{rs['mean_M'][1]:.3f} | "
                f"CV(M)={rs['cv_M'][0]:.3f}+-{rs['cv_M'][1]:.3f} | "
                f"<APD>={rs['mean_apd'][0]:.1f}+-{rs['mean_apd'][1]:.1f} | "
                f"CV(APD)={rs['cv_apd'][0]:.3f}+-{rs['cv_apd'][1]:.3f}", flush=True
            )
        rng_pct = (max(cvs) - min(cvs)) / cvs[1] * 100.0
        print(f"-> {sc}: полный размах CV(M) = {rng_pct:.1f}%", flush=True)

    # График 1: fig3_histology_revised.png
    fig, axes = plt.subplots(3, 6, figsize=(14.4, 8.8))
    plt.subplots_adjust(left=0.02, right=0.87, top=0.90, bottom=0.03, wspace=0.08, hspace=0.42)
    cmap_cm = ListedColormap(["#ffffff", "#c0c0c0", "#606060", "#000000"])
    norm_cm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)

    for i, sc in enumerate(scenarios):
        r = out[sc]
        im0 = axes[0, i].imshow(r["cm0"], origin="lower", cmap=cmap_cm, norm=norm_cm, interpolation="nearest")
        axes[0, i].set_title(sc, fontsize=10, fontweight="bold", pad=6)

        im1 = axes[1, i].imshow(
            r["g0"] if sc == "Аритмия" else r["J0"],
            origin="lower", cmap="gray", vmin=0.0, vmax=(1.0 if sc == "Аритмия" else 0.85),
            interpolation="nearest"
        )

        im2 = axes[2, i].imshow(r["M0"], origin="lower", cmap="gray", vmin=0.03, vmax=0.65, interpolation="nearest")
        axes[2, i].set_title(
            f"<M>={r['mean_M'][0]:.2f}±{r['mean_M'][1]:.2f}\nCV={r['cv_M'][0]:.2f}±{r['cv_M'][1]:.2f}",
            fontsize=8.5, pad=5
        )

        for row in range(3):
            axes[row, i].set_xticks([])
            axes[row, i].set_yticks([])

    center_x = 0.445
    fig.text(center_x, axes[0, 0].get_position().y1 + 0.048, "А. Гистологическая структура ткани (типы клеток и сосуды)", ha="center", va="bottom", fontsize=11, fontweight="bold")
    fig.text(center_x, axes[1, 0].get_position().y1 + 0.025, "Б. Карты перфузии J (и проводимости g для Аритмии)", ha="center", va="bottom", fontsize=11, fontweight="bold")
    fig.text(center_x, axes[2, 0].get_position().y1 + 0.058, "В. Итоговое распределение уровня метаболизма M", ha="center", va="bottom", fontsize=11, fontweight="bold")

    for row, (im, label, ticks, ticklabels) in enumerate([
        (im0, "Доминирующий тип", [0, 1, 2, 3], ["КМ", "ФБ", "ЭК (сосуды)", "ИК"]),
        (im1, "Перфузия J / связь g", None, None),
        (im2, "Метаболизм M", None, None)
    ]):
        pos = axes[row, 5].get_position()
        cax = fig.add_axes([0.885, pos.y0, 0.015, pos.height])
        cbar = fig.colorbar(im, cax=cax, ticks=ticks)
        if ticklabels:
            cbar.ax.set_yticklabels(ticklabels, fontsize=8.5)
        else:
            cbar.ax.tick_params(labelsize=8.5)
        cbar.set_label(label, fontsize=9)

    fig.savefig("fig3_histology_revised.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # График 2: supp_fig_S2_gbase_revised.png
    fig2, axes2 = plt.subplots(2, 3, figsize=(11.4, 7.6))
    plt.subplots_adjust(left=0.03, right=0.86, top=0.90, bottom=0.04, wspace=0.10, hspace=0.28)
    scales = [0.5, 1.0, 2.0]
    for r_idx, sc in enumerate(["Фиброз", "СНСФВ"]):
        for c_idx, s in enumerate(scales):
            r = sens_out[(sc, s)]
            im_s2 = axes2[r_idx, c_idx].imshow(r["M0"], origin="lower", cmap="gray", vmin=0.03, vmax=0.65, interpolation="nearest")
            axes2[r_idx, c_idx].set_title(
                f"{sc} (Gx{s:.1f})\n<M>={r['mean_M'][0]:.2f}±{r['mean_M'][1]:.2f}, CV={r['cv_M'][0]:.2f}±{r['cv_M'][1]:.2f}",
                fontsize=8.5
            )
            axes2[r_idx, c_idx].set_xticks([])
            axes2[r_idx, c_idx].set_yticks([])

    pos_top = axes2[0, 2].get_position()
    pos_bot = axes2[1, 2].get_position()
    cax2 = fig2.add_axes([0.88, pos_bot.y0, 0.02, pos_top.y1 - pos_bot.y0])
    cbar2 = fig2.colorbar(im_s2, cax=cax2)
    cbar2.ax.tick_params(labelsize=8.5)
    cbar2.set_label("Метаболизм M", fontsize=9.5)

    fig2.savefig("supp_fig_S2_gbase_revised.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig2)

    # Абляционный тест (Таблица 4)
    print("\n=== ТАБЛИЦА 4: КОНТРОЛЬНЫЙ АБЛЯЦИОННЫЙ ТЕСТ (N=10) ===", flush=True)
    modes = [
        ("full", "Полная модель (конкуренция + кооперация)"),
        ("no_coop", "Без кооперации (G_base = 0)"),
        ("no_comp", "Без адаптивной конкуренции (k_learn=0, theta=0)")
    ]
    abl_out = {}
    for sc in ["Фиброз", "СНСФВ"]:
        base_cv = None
        for m_code, m_label in modes:
            t0 = time.time()
            ab_res = run_ablation(sc, mode=m_code, n_runs=10)
            abl_out[(sc, m_code)] = ab_res
            mm, msd = ab_res["mean_M"]
            cvm, cvsd = ab_res["cv_M"]
            if m_code == "full":
                base_cv = cvm
            delta_pct = (cvm - base_cv) / base_cv * 100.0
            print(
                f"{sc:<8} | {m_label:<47} | <M>={mm:.3f}+-{msd:.3f} | "
                f"CV(M)={cvm:.3f}+-{cvsd:.3f} ({delta_pct:+.1f}%) [{time.time()-t0:.1f}с]",
                flush=True
            )

    # Расчёт статистической значимости
    stats_report = run_statistical_suite(out, sens_out, abl_out)

    # Сохранение сырых массивов ансамбля (ensemble_raw.npz)
    raw_npz = {}
    for sc in scenarios:
        for k, arr in out[sc]["raw"].items():
            raw_npz[f"main_{sc}_{k}"] = arr
        raw_npz[f"main_{sc}_Q_runs"] = out[sc]["Q_runs"]
    for (sc, s), rs in sens_out.items():
        for k, arr in rs["raw"].items():
            raw_npz[f"sens_{sc}_G{s:.1f}_{k}"] = arr
    for (sc, m_code), ab_res in abl_out.items():
        for k, arr in ab_res["raw"].items():
            raw_npz[f"abl_{sc}_{m_code}_{k}"] = arr
    np.savez_compressed("ensemble_raw.npz", **raw_npz)

    # Экспорт сводного JSON (метрики + p-значения)
    export_data = {"scenarios": {}, "statistics": stats_report}
    for sc in scenarios:
        r = out[sc]
        export_data["scenarios"][sc] = {
            "mean_M": r["mean_M"], "cv_M": r["cv_M"],
            "mean_apd": r["mean_apd"], "cv_apd": r["cv_apd"],
            "nec": r["nec"], "def": r["def"], "pen": r["pen"], "hom": r["hom"],
            "Q_mean": r["Q_mean"].tolist(), "Q_sd": r["Q_sd"].tolist()
        }
    with open("results_revised_ensemble.json", "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)

    print("\n✓ Все метрики, статистика, рисунки, ensemble_raw.npz и JSON успешно сохранены!", flush=True)
