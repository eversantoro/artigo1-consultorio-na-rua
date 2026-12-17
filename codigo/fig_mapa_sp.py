"""Mapa dos 21 territórios de São Paulo e das células acima do limiar de perigo.

Grava figuras/fig_mapa_sp.{pdf,png}. Cada quadrado é uma célula de 500 m com pessoas do
censo de 2021; a cor é o número de turnos (0 a 3) em que a célula fica acima do limiar
p* = 4, isto é, no quintil mais violento da cidade. Células com menos de 5 pessoas
ficam em cinza, sem o nível de perigo, pela regra de não divulgação. O número marca a mediana de cada
território (1 a 11: centro e arredores; 12 a 21: periferia); no centro, o número que cairia sobre outro
é deslocado e ligado à mediana por um traço.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

import modelo as m
import sp_familia as spf

RAIZ = Path(__file__).resolve().parent.parent
TINTA = "#1f2933"
CORES = ListedColormap(["#fbeee4", "#f4c7a1", "#e07b39", "#9a3412"])
CINZA = "#b8bcc2"  # célula com menos de N_MIN pessoas: nível de perigo não divulgado
N_MIN = 5
D_MIN = 0.45  # km: distância mínima entre rótulos no painel do centro


def rotular(eixo, pos: dict, caixa) -> None:
    """Escreve o número de cada território na mediana. No painel do centro (caixa dada), o rótulo
    que cairia sobre outro é deslocado e ligado à mediana por um traço."""
    fundo = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
    postos: list[tuple[float, float]] = []
    for k, (cx, cy) in pos.items():
        alvo = (cx, cy)
        if caixa is not None and any(np.hypot(cx - a, cy - b) < D_MIN for a, b in postos):
            x0, x1, y0, y1 = caixa
            margem = 0.25
            livres = [(cx + r * np.cos(np.radians(g)), cy + r * np.sin(np.radians(g)))
                      for r in (0.7, 1.0, 1.3) for g in (135, 90, 180, 45, 225, 0, 270, 315)]
            livres = [(tx, ty) for tx, ty in livres
                      if x0 + margem <= tx <= x1 - margem and y0 + margem <= ty <= y1 - margem
                      and all(np.hypot(tx - a, ty - b) >= D_MIN for a, b in postos + list(pos.values()))]
            if livres:
                alvo = livres[0]
        postos.append(alvo)
        if alvo == (cx, cy):
            eixo.annotate(str(k + 1), (cx, cy), fontsize=6.5, color=TINTA, ha="center", va="center", bbox=fundo)
        else:
            eixo.plot(cx, cy, "o", ms=1.8, color=TINTA, zorder=4)
            eixo.annotate(str(k + 1), (cx, cy), xytext=alvo, textcoords="data", fontsize=6.5, color=TINTA,
                          ha="center", va="center", bbox=fundo,
                          arrowprops=dict(arrowstyle="-", lw=0.5, color=TINTA, shrinkA=0, shrinkB=0))


def main() -> None:
    p = spf.pessoas()
    rot = spf.territorios()
    p = p.assign(territorio=rot.to_numpy(), celula=spf._celula(p["x_m"], p["y_m"]))
    p = p[p["territorio"] >= 0]
    niv = spf.perigo("violentos")
    celulas = p.groupby("celula").agg(x=("x_m", "first"), y=("y_m", "first"), n=("x_m", "size"))
    pequena = celulas["n"].to_numpy() < N_MIN
    acima = sum((niv.reindex(t + "|" + celulas.index).to_numpy() > m.Operacao().limiar_p).astype(int)
                for t in m.TURNOS)
    lado = 500.0
    ij = celulas.index.str.split("_", expand=True).to_frame().astype(int).to_numpy()

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax, az) = plt.subplots(1, 2, figsize=(6.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    x0, y0 = ij[:, 0].min() * lado, ij[:, 1].min() * lado
    km = lambda v, o: (v - o) / 1000
    centro = p[p["territorio"] < 11]
    cx0, cx1 = np.quantile(km(centro["x_m"], x0), [0.01, 0.99])
    cy0, cy1 = np.quantile(km(centro["y_m"], y0), [0.01, 0.99])
    for eixo in (ax, az):
        for (i, j), a, peq in zip(ij, acima, pequena):
            eixo.add_patch(Rectangle((km(i * lado, x0), km(j * lado, y0)), lado / 1000, lado / 1000,
                                     facecolor=CINZA if peq else CORES(a), edgecolor="white", linewidth=0.2))
        eixo.set_aspect("equal")
        for s_ in ("top", "right"):
            eixo.spines[s_].set_visible(False)
    ax.autoscale_view()
    ax.add_patch(Rectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, fill=False, edgecolor=TINTA, linewidth=0.8))
    az.set_xlim(cx0, cx1); az.set_ylim(cy0, cy1)
    pos = {}
    for k in range(spf.n_territorios()):
        d = p[p["territorio"] == k]
        pos[k] = (np.median(km(d["x_m"], x0)), np.median(km(d["y_m"], y0)))
    rotular(ax, {k: v for k, v in pos.items() if k >= 11}, None)
    rotular(az, {k: v for k, v in pos.items() if k < 11}, (cx0, cx1, cy0, cy1))
    ax.set_title("(a) Cidade: territórios 12 a 21", loc="left", fontsize=8)
    az.set_title("(b) Centro: territórios 1 a 11", loc="left", fontsize=8)
    ax.set_xlabel("km"); az.set_xlabel("km"); ax.set_ylabel("km")
    alcas = [Rectangle((0, 0), 1, 1, facecolor=CORES(a), edgecolor="none") for a in range(4)]
    alcas.append(Rectangle((0, 0), 1, 1, facecolor=CINZA, edgecolor="none"))
    fig.legend(alcas, ["0", "1", "2", "3", f"menos de {N_MIN} pessoas"],
               title="Turnos da célula acima do limiar de perigo",
               loc="lower center", ncol=5, fontsize=7, title_fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.2)
    (RAIZ / "figuras").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(RAIZ / "figuras" / f"fig_mapa_sp.{ext}", dpi=300)
    print("células:", len(celulas), "| com algum turno acima:", int((acima > 0).sum()),
          f"| acinzentadas (<{N_MIN} pessoas):", int(pequena.sum()))


if __name__ == "__main__":
    main()
