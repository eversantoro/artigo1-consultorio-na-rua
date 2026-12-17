"""Figuras do manuscrito a partir de resultados/ (rodar depois de experimentos.py e resumir.py)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import modelo as m

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
FIG = RAIZ / "figuras"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "savefig.dpi": 300})
TURNOS = {"MANHA": "Manhã", "TARDE": "Tarde", "NOITE": "Noite"}
CORES = ["#1b6ca8", "#e07b39", "#3a9d5d", "#8e44ad", "#7f7f7f", "#c0392b"]
ROTULO_PLANO = {
    "densidade": ("densidade", "x"), "densidade_filtro": ("densidade com filtro", "+"),
    "vulnerabilidade": ("vulnerabilidade", "v"), "aleatoria": ("aleatória", "."),
    "indice": ("índice", "o"), "rodizio": ("rodízio", "D"),
    "modelo": ("modelo", "*"), "modelo_eq1": ("modelo, $f=1$", "s"), "modelo_eq2": ("modelo, $f=2$", "^"),
}


def virgula(x: float, casas: int) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def salvar(fig, nome: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / f"{nome}.pdf")
    fig.savefig(FIG / f"{nome}.png", dpi=110)
    plt.close(fig)


def mapa() -> None:
    fig, eixos = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True, sharey=True)
    todos = [pd.read_csv(RES / f"registros_sad_{t}.csv") for t in TURNOS]
    x0 = min(d.x_m.min() for d in todos)
    y0 = min(d.y_m.min() for d in todos)
    for ax, (t, rot), d in zip(eixos, TURNOS.items(), todos):
        for i, zona in enumerate(d.zona.value_counts().index):
            s = d[d.zona == zona]
            ax.scatter((s.x_m - x0) / 1000, (s.y_m - y0) / 1000, s=4 + 3 * s.nivel_periculosidade,
                       c=CORES[i], alpha=0.55, linewidths=0, label=f"zona {i + 1} (n={len(s)})")
        ax.set_title(rot)
        ax.set_xlabel("km (leste)")
        ax.legend(loc="lower left", fontsize=6, frameon=False, handletextpad=0.2, markerscale=1.5)
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: virgula(v, 1)))
    eixos[0].set_ylabel("km (norte)")
    salvar(fig, "fig_mapa_zonas")


def _ternario(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return w[:, 1] + 0.5 * w[:, 2], (np.sqrt(3) / 2) * w[:, 2]


def triangulo() -> None:
    fig, eixos = plt.subplots(1, 2, figsize=(7.0, 3.7))
    for ax, fam, titulo in zip(eixos, ("sad", "gamma_pos"), ("Focos fixos", r"$\gamma=+0{,}7$")):
        dados = np.load(RES / f"pesos_{fam}_NOITE.npz")
        x, y = _ternario(dados["pesos"])
        z = pd.read_csv(RES / f"zonas_{fam}_NOITE.csv")
        for k in range(len(z)):
            sel = dados["vencedor"] == k
            if sel.any():
                ax.scatter(x[sel], y[sel], s=2, c=CORES[k], alpha=0.6, linewidths=0,
                           label=f"zona {k + 1} (n={int(z.n[k])}, $\\bar{{p}}$={virgula(z.p_med[k], 2)}): {z.b1_media[k]:.0%}")
        for nome, marca in (("referencia", "*"), ("iguais", "o"), ("seguranca_frente", "s")):
            w, _ = m.pesos_ahp(*m.JULGAMENTOS[nome])
            px, py = _ternario(w[None, :])
            ax.scatter(px, py, marker=marca, s=45, facecolors="white", edgecolors="black", zorder=5)
            ax.annotate({"referencia": "ref.", "iguais": "iguais", "seguranca_frente": "seg."}[nome],
                        (px[0], py[0]), xytext=(4, 3), textcoords="offset points", fontsize=7)
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], c="black", lw=0.8)
        ax.text(-0.02, -0.06, "$w_D=1$", fontsize=8)
        ax.text(0.92, -0.06, "$w_V=1$", fontsize=8)
        ax.text(0.42, 0.90, "$w_{Seg}=1$", fontsize=8)
        ax.set_title(titulo)
        ax.axis("off")
        ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.02), fontsize=6, frameon=False, markerscale=4)
    salvar(fig, "fig_triangulo_pesos")


def planos() -> None:
    r = pd.read_csv(RES / "resumo_alocacao.csv")
    fig, eixos = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, pol, titulo in zip(eixos, ("rotina", "reforco"), ("Protocolo de rotina", "Protocolo reforçado")):
        d = r[r.politica == pol]
        for _, l in d.iterrows():
            rot, mk = ROTULO_PLANO[l.plano]
            ax.scatter(l.valor_rel, l.eleg_vis, marker=mk, s=40, c="black" if "modelo" in l.plano else "#555555",
                       label=rot)
        ax.set_xlabel("valor relativo ao modelo sem piso")
        ax.set_title(titulo)
        ax.grid(alpha=0.3, lw=0.5)
    eixos[0].set_ylabel("fração de microterritórios\nelegíveis visitados")
    eixos[1].legend(fontsize=6.5, frameon=False, loc="lower left")
    salvar(fig, "fig_planos")


if __name__ == "__main__":
    mapa()
    triangulo()
    planos()
    print("figuras ok")
