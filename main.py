import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

T = 5.0
W0 = 2.0 * np.pi / T
H_CONST = 0.8
H_PEAK = 2.0
SLOPE = (H_PEAK - H_CONST) / 1.0  # 1.2 por unidad en [1, 2] y [-2, -1]


def x_periodic(t: np.ndarray) -> np.ndarray:
    """Señal periódica x(t) con período T=5 y simetría par."""
    t_arr = np.asarray(t, dtype=float)
    tau = (t_arr + 3.0) % T - 3.0  # Período base [-3, 2)
    y = np.zeros_like(tau)

    m_down = (tau >= -2.0) & (tau < -1.0)
    m_const = (tau >= -1.0) & (tau < 1.0)
    m_up = (tau >= 1.0) & (tau < 2.0)

    y[m_down] = -SLOPE * tau[m_down] - 0.4
    y[m_const] = H_CONST
    y[m_up] = SLOPE * tau[m_up] - 0.4
    return y


def coeff_ak(k: int) -> complex:
    """Coeficiente exponencial complejo a_k calculado analíticamente."""
    if k == 0:
        area_ramp = 0.5 * (H_PEAK + H_CONST) * 1.0
        return complex((2.0 * area_ramp + 2.0 * H_CONST) / T, 0.0)

    kw = k * W0
    term_const = H_CONST * np.sin(kw) / kw
    f2 = SLOPE * 2.0 - 0.4
    f1 = SLOPE * 1.0 - 0.4
    int_ramp = (f2 * np.sin(2.0 * kw) - f1 * np.sin(kw)) / kw + (
            SLOPE * (np.cos(2.0 * kw) - np.cos(kw)) / (kw**2)
    )
    return complex((2.0 / T) * (term_const + int_ramp), 0.0)


def compute_coeffs(k_max: int = 100) -> tuple[np.ndarray, np.ndarray]:
    ks = np.arange(-k_max, k_max + 1)
    aks = np.array([coeff_ak(int(k)) for k in ks], dtype=complex)
    return ks, aks


def reconstruct(t: np.ndarray, n_harm: int, aks_full: np.ndarray, k_max: int) -> np.ndarray:
    """Síntesis x_N(t) = sum_{k=-N}^{N} a_k exp(j k w0 t)."""
    ks = np.arange(-n_harm, n_harm + 1)[None, :]
    ak_sub = aks_full[ks + k_max][0, :]
    basis = np.exp(1j * t[:, None] * (ks * W0))
    return np.real(basis @ ak_sub)


def parseval_power_x(samples: int = 20000) -> float:
    t_grid = np.linspace(-3.0, 2.0, samples, endpoint=False)
    return float(np.mean(np.abs(x_periodic(t_grid)) ** 2))


def print_table_k10(ks: np.ndarray, aks: np.ndarray) -> None:
    print("\nTabla de coeficientes espectrales (k in [-10, 10]):")
    print(f"{'k':>4} | {'Re(a_k)':>11} | {'Im(a_k)':>11} | {'|a_k|':>11} | {'angle(rad)':>11}")
    print("-" * 60)
    for k, ak in zip(ks, aks):
        if -10 <= k <= 10:
            mag = float(np.abs(ak))
            phase = 0.0 if mag < 1e-12 else float(np.angle(ak))
            print(f"{int(k):4d} | {ak.real:11.6f} | {ak.imag:11.6f} | {mag:11.6f} | {phase:11.6f}")


def save_static_plots(ks: np.ndarray, aks: np.ndarray) -> None:
    mask10 = (ks >= -10) & (ks <= 10)
    ks10, aks10 = ks[mask10], aks[mask10]

    # Tres períodos completos
    t3 = np.linspace(-7.5, 7.5, 3000)
    fig1, ax1 = plt.subplots(figsize=(10, 3.5))
    ax1.plot(t3, x_periodic(t3), lw=1.8)
    ax1.set_title("Señal periódica x(t) — Tres períodos completos (T = 5)")
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("x(t)")
    ax1.grid(True, alpha=0.35)
    fig1.tight_layout()
    fig1.savefig("senal_3_periodos.png", dpi=180)
    plt.close(fig1)

    # Espectros para k in [-10, 10]
    fig2, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    phases = np.where(np.abs(aks10) < 1e-12, 0.0, np.angle(aks10))
    panels = [
        (axes[0, 0], aks10.real, "Re{a_k}"),
        (axes[0, 1], aks10.imag, "Im{a_k}"),
        (axes[1, 0], np.abs(aks10), "|a_k|"),
        (axes[1, 1], phases, "∠a_k [rad]"),
    ]
    for ax, vals, title in panels:
        markerline, _, _ = ax.stem(ks10, vals)
        plt.setp(markerline, markersize=4)
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.set_xticks(ks10)
        ax.grid(True, alpha=0.35)
    fig2.tight_layout()
    fig2.savefig("espectros_k10.png", dpi=180)
    plt.close(fig2)


def run_interactive(k_max: int = 100) -> None:
    ks_all, aks_full = compute_coeffs(k_max)
    print_table_k10(ks_all, aks_full)
    save_static_plots(ks_all, aks_full)

    px = parseval_power_x()
    t = np.linspace(-3.0, 7.0, 2500)
    x_true = x_periodic(t)
    mags_all = np.abs(aks_full)

    n_init = 10
    x_rec = reconstruct(t, n_init, aks_full, k_max)
    err = x_true - x_rec

    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.25, bottom=0.14)

    ax_orig = fig.add_subplot(gs[0, 0])
    ax_comp = fig.add_subplot(gs[0, 1])
    ax_harm = fig.add_subplot(gs[1, 0])
    ax_spec = fig.add_subplot(gs[1, 1])
    ax_err = fig.add_subplot(gs[2, :])

    ax_orig.plot(t, x_true, color="black", lw=1.5)
    ax_orig.set_title("Señal original x(t)")
    ax_orig.grid(True, alpha=0.3)

    ax_comp.plot(t, x_true, color="black", lw=1.2, alpha=0.6, label="x(t)")
    (line_rec,) = ax_comp.plot(t, x_rec, color="tab:blue", lw=1.5, label=f"x_N(t), N={n_init}")
    ax_comp.set_title("Original vs. Reconstruida")
    ax_comp.legend(loc="upper right")
    ax_comp.grid(True, alpha=0.3)

    harm1 = np.real(aks_full[k_max + 1] * np.exp(1j * W0 * t))
    harm_n = np.real(aks_full[k_max + n_init] * np.exp(1j * W0 * t))
    (line_h1,) = ax_harm.plot(t, harm1, lw=1.2, label="k=±1")
    (line_hn,) = ax_harm.plot(t, harm_n, lw=1.2, ls="--", label=f"k=±{n_init}")
    ax_harm.set_title("Componentes armónicas seleccionadas (Re)")
    ax_harm.legend(loc="upper right")
    ax_harm.grid(True, alpha=0.3)

    stem_bg = ax_spec.stem(ks_all, mags_all, linefmt="gray", markerfmt="o", basefmt=" ")
    plt.setp(stem_bg[0], markersize=2.5, alpha=0.35)
    mask_init = np.abs(ks_all) <= n_init
    scatter_active = ax_spec.scatter(ks_all[mask_init], mags_all[mask_init], color="tab:red", s=16, zorder=4)
    ax_spec.set_title("Espectro de magnitud |a_k| (activos en rojo)")
    ax_spec.set_xlabel("k")
    ax_spec.grid(True, alpha=0.3)

    (line_err,) = ax_err.plot(t, err, color="tab:orange", lw=1.2)
    ax_err.set_title("Error de reconstrucción e_N(t) = x(t) - x_N(t)")
    ax_err.set_xlabel("t [s]")
    ax_err.grid(True, alpha=0.3)

    def update(val: float) -> None:
        n_val = int(round(val))
        rec = reconstruct(t, n_val, aks_full, k_max)
        line_rec.set_ydata(rec)
        line_rec.set_label(f"x_N(t), N={n_val}")
        ax_comp.legend(loc="upper right")

        h1 = np.real(aks_full[k_max + 1] * np.exp(1j * W0 * t))
        hn = np.real(aks_full[k_max + n_val] * np.exp(1j * W0 * t)) if n_val > 0 else np.zeros_like(t)
        line_h1.set_ydata(h1)
        line_hn.set_ydata(hn)
        line_hn.set_label(f"k=±{n_val}")
        ax_harm.legend(loc="upper right")

        active = np.abs(ks_all) <= n_val
        scatter_active.set_offsets(np.column_stack([ks_all[active], mags_all[active]]))
        line_err.set_ydata(x_true - rec)

        pn = float(np.sum(np.abs(aks_full[k_max - n_val : k_max + n_val + 1]) ** 2))
        pct = (pn / px * 100.0) if px > 0 else 0.0
        fig.suptitle(f"Fourier N={n_val} | P_x={px:.5f} | P_N={pn:.5f} ({pct:.2f}%)", fontsize=12)
        fig.canvas.draw_idle()

    ax_slider = fig.add_axes([0.18, 0.04, 0.64, 0.035])
    slider = Slider(ax_slider, "Armónicos N", 0, k_max, valinit=n_init, valstep=1)
    slider.on_changed(update)
    update(n_init)

    for snap in (1, 5, 10, 50, 100):
        slider.set_val(snap)
        fig.savefig(f"reconstruccion_N{snap}.png", dpi=160)

    slider.set_val(n_init)
    plt.show()


if __name__ == "__main__":
    run_interactive(k_max=100)