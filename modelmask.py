import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.ndimage import gaussian_filter, distance_transform_edt
from IPython.display import Image, display

N, steps, dt, RNG_SEED = 64, 1200, 0.025, 20240501
KM, FB, EK, IK = 0, 1, 2, 3
FRAC = [0.38, 0.13, 0.42, 0.07]
D_R, R_blood, R_0, M_0, K_M_cost, k_learn = 0.15, 1.0, 0.50, 0.55, 0.10, 1.0
SIGMA_MIN, SIGMA_MAX, OMEGA, ZETA_FB = 0.05, 1.00, 0.25, 0.3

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
    [2.0, 0.4, 0.6, 0.2],
    [0.4, 0.15, 0.0, 0.2],
    [0.6, 0.0, 0.0, 0.2],
    [0.2, 0.2, 0.2, 0.0]
])

M_FLOOR = {"Норма": 0.02, "Фиброз": 0.02, "Инфаркт": 0.01, "Воспаление": 0.02, "Аритмия": 0.02, "СНСФВ": 0.03}
SCENARIO_PARAMS = {"Норма": 0.80, "Фиброз": 0.80, "Инфаркт": 0.80, "Воспаление": 0.50, "Аритмия": 0.80, "СНСФВ": 0.32}
INFL_FOCI = [(24, 26, 5), (42, 32, 4), (14, 42, 5), (52, 50, 4), (10, 10, 3), (50, 15, 4)]

def laplacian(F):
    return np.roll(F, 1, 0) + np.roll(F, -1, 0) + np.roll(F, 1, 1) + np.roll(F, -1, 1) - 4 * F

def phi(a, am):
    return SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) / (1 + np.exp((a / (am + 1e-9) - 0.5) / 0.1))

def dphi(a, am):
    z = (a / (am + 1e-9) - 0.5) / 0.1
    ez = np.exp(z)
    return -(SIGMA_MAX - SIGMA_MIN) * ez / (1 + ez) ** 2 / 0.1 / (am + 1e-9)

def unit_var(x):
    return (x - x.mean()) / (x.std() + 1e-12)

def torus_dist(m):
    return distance_transform_edt(~np.tile(m, (3, 3)))[N:2 * N, N:2 * N]

def coop_step(M, a, am, g, ct, deriv=False):
    t, fn = np.zeros_like(M), (dphi if deriv else phi)
    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        t += (G_base[ct, np.roll(ct, (di, dj), (0, 1))]
              * fn(a, am)
              * phi(np.roll(a, (di, dj), (0, 1)), np.roll(am, (di, dj), (0, 1)))
              * np.minimum(g, np.roll(g, (di, dj), (0, 1)))
              * (np.roll(M, (di, dj), (0, 1)) - M))
    return t

def simulate(scen):
    rng = np.random.default_rng(RNG_SEED)
    xx, yy = np.meshgrid(np.arange(N), np.arange(N))
    cm = rng.choice([KM, FB, EK, IK], size=(N, N), p=FRAC).astype(np.int32)
    cm_orig, J, g, ov = cm.copy(), np.full((N, N), SCENARIO_PARAMS[scen]), np.ones((N, N)), {}

    if scen == "Норма":
        J = 0.80 * (1 + 0.02 * unit_var(gaussian_filter(rng.standard_normal((N, N)), sigma=15)))
    elif scen == "Фиброз":
        fm = np.zeros((N, N), dtype=bool)
        for _ in range(14):
            x0, y0 = rng.integers(0, N, 2)
            ang = rng.uniform(0, np.pi)
            for t in range(40):
                fm[int(x0 + t * np.cos(ang)) % N, int(y0 + t * np.sin(ang)) % N] = True
        cm[fm] = FB
        d = torus_dist(fm)
        J = 0.80 * np.clip(0.10 + 0.90 * np.tanh(d / 12.0), 0.10, 1.0)
        ring = (d >= 0.5) & (d <= 3.0) & (~fm)
        dil = (d >= 0.5) & (d <= 2.0) & (cm == KM) & (~fm)
        g[fm], g[ring], g[dil], J[dil] = 0.30, 0.50, 0.70, 0.20
        ov.update(fm=fm, d=d, dil=dil, ring=ring)
    elif scen == "СНСФВ":
        J = 0.32 * (1 + 0.02 * unit_var(gaussian_filter(rng.standard_normal((N, N)), sigma=10)))
        ov["ek"] = (cm == EK)
        g[ov["ek"]] = 0.50
    elif scen == "Инфаркт":
        d2 = (xx - 32) ** 2 + (yy - 32) ** 2
        core, ring = d2 < 121, (d2 >= 121) & (d2 < 289)
        J[ring], g[ring] = 0.30, 0.30
        c = np.clip(1.0 - np.sqrt(d2[core]) / 11.0, 0.0, 1.0)
        J[core], g[core] = 0.30 * (1.0 - 0.98 * c), 0.05
        ov.update(core=core, ring=ring)
    elif scen == "Воспаление":
        foci, ring = np.zeros((N, N), dtype=bool), np.zeros((N, N), dtype=bool)
        for cx, cy, r in INFL_FOCI:
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            conv = d2 < r ** 2
            cm[conv] = IK
            foci |= conv
            ring |= (d2 >= r ** 2) & (d2 < (r + 8) ** 2) & (cm_orig == KM)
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

    M_t, a_norm = M_target_vec[cm], alpha_norm_vec[cm]
    mu, theta, tau_M, eta = mu_vec[cm], theta_vec[cm], tau_M_vec[cm], eta_vec[cm]
    nu, Km, lam0, lam1 = nu_vec[cm], K_m_ct[cm], lambda_0_vec[cm], lambda_1_vec[cm]
    amax, ovf, Mmax, zeta = alpha_max_base[cm], ovf_weights[cm], M_max_ct[cm], zeta_vec[cm]

    if scen == "Фиброз":
        nu[ov["fm"]], amax[ov["fm"]] = 1.10, 1.20
        nu[ov["ring"]] = nu_vec[cm[ov["ring"]]] * np.clip(1.15 - 0.15 * np.tanh(ov["d"] / 12.0), 1.00, 1.15)[ov["ring"]]
        nu[ov["dil"]] = 0.60
    elif scen == "СНСФВ":
        nu[ov["ek"]] = 0.70 * nu_vec[EK]
    elif scen == "Инфаркт":
        for m in (ov["core"], ov["ring"]):
            nu[m & (cm == KM)] = 0.70 * nu_vec[KM]
    elif scen == "Воспаление":
        nu[ov["foci"]], amax[ov["foci"]], J[ov["ring"]], nu[ov["ring"]] = 2.40, 1.5, 0.15, 0.25 * nu_vec[KM]

    R, M, a = np.full((N, N), R_0), np.full((N, N), M_0), a_norm.copy()
    if scen == "Фиброз":
        a[ov["fm"]] = 1.20
    if scen == "Воспаление":
        a[ov["foci"]] = 1.5
    if scen == "Аритмия":
        a[ov["am"]] = 0.95 * 0.90

    M_f = np.full((N, N), M_FLOOR[scen])
    noise_amp = 0.001 if scen == "Норма" else (0.0 if scen == "СНСФВ" else 0.003)

    for _ in range(steps):
        U = g * nu * R / (Km + R) * (1 + a)
        R = np.clip(R + dt * (D_R * laplacian(R) + J * (R_blood - R) - U), 0, 2)
        C = zeta * (lam0 + lam1 * np.maximum(0, a - a_norm)) * (1 + OMEGA * M / (M + K_M_cost))
        M += dt * (eta * U - C - (M - M_t) / tau_M - ovf * np.maximum(0, M - M_t) / tau_M
                   + coop_step(M, a, amax, g, cm) + noise_amp * rng.standard_normal((N, N)))
        M = np.minimum(np.maximum(M, M_f * (1 + 0.1 * np.tanh((M - M_f) / 0.05))), Mmax)
        Da = (g * eta * nu * R / (Km + R)
              - zeta * lam1 * (a > a_norm) * (1 + OMEGA * M / (M + K_M_cost))
              + coop_step(M, a, amax, g, cm, True))
        a = np.clip(a + dt * (mu * (a_norm - a) - theta * (M - M_t) / M_t + k_learn * Da), 0, amax)

    M_KM = M[cm == KM]
    return {
        "M": M, "cm": cm, "g": g, "J": J,
        "mean_M": float(M_KM.mean()),
        "cv_M_KM": float(M_KM.std() / (M_KM.mean() + 1e-12))
    }

results = {sc: simulate(sc) for sc in ["Норма", "Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"]}

def draw_clean(scenarios, filename):
    titles = {"Норма": "Норма", "Фиброз": "Фиброз (ХФП)", "Инфаркт": "Инфаркт",
              "Воспаление": "Воспаление", "Аритмия": "Аритмия", "СНСФВ": "СНСФВ"}
    cmap_cm = ListedColormap(["#ffffff", "#c0c0c0", "#606060", "#000000"])
    norm_cm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)
    n = len(scenarios)
    fig, axes = plt.subplots(3, n, figsize=(2.1 * n, 7.0))
    for i, sc in enumerate(scenarios):
        ax0, ax1, ax2 = axes[0, i], axes[1, i], axes[2, i]
        ax0.imshow(results[sc]["cm"], origin="lower", cmap=cmap_cm, norm=norm_cm, extent=[0, N, 0, N], interpolation="nearest")
        ax0.set_title(titles[sc], fontsize=10, fontweight="bold", pad=22)
        im_mask = ax1.imshow(results[sc]["g"] if sc == "Аритмия" else results[sc]["J"], origin="lower", cmap="gray", vmin=0.0, vmax=(1.0 if sc == "Аритмия" else 0.80), extent=[0, N, 0, N], interpolation="nearest")
        im_M = ax2.imshow(results[sc]["M"], origin="lower", cmap="gray", vmin=0.03, vmax=0.65, extent=[0, N, 0, N], interpolation="nearest")
        ax2.set_title(f"⟨M⟩={results[sc]['mean_M']:.2f}, CV={results[sc]['cv_M_KM']:.2f}", fontsize=8.5, pad=4)
        for ax in (ax0, ax1, ax2):
            ax.set_xticks([])
            ax.set_yticks([])
    fig.subplots_adjust(left=0.03, right=0.89, top=0.90, bottom=0.03, hspace=0.28, wspace=0.06)

    first_ax = next(iter(axes.flat))
    x_center = 0.5 * (first_ax.get_position().x0 + axes.flat[n - 1].get_position().x1)
    for r_idx, txt, dy in [
        (0, "Клеточные типы (cm)", 0.012),
        (1, "Сценарная маска (J или γ)", 0.012),
        (2, "Метаболический капитал M (t = 1200)", 0.032)
    ]:
        fig.text(x_center, axes.flat[r_idx * n].get_position().y1 + dy, txt, ha="center", va="bottom", fontsize=10, fontweight="bold")

    pos2, pos3 = axes.flat[2 * n - 1].get_position(), axes.flat[3 * n - 1].get_position()
    fig.colorbar(im_mask, cax=fig.add_axes([0.91, pos2.y0, 0.014, pos2.height])).set_label("J (γ для аритмии)", fontsize=9)
    fig.colorbar(im_M, cax=fig.add_axes([0.91, pos3.y0, 0.014, pos3.height])).set_label("капитал M", fontsize=9)
    fig.savefig(filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(Image(filename=filename))

draw_clean(["Норма", "Фиброз", "Инфаркт", "Воспаление", "Аритмия", "СНСФВ"], "fig_3rows_all6.png")
draw_clean(["Норма", "Фиброз", "СНСФВ"], "fig_3rows_key3.png")
