"""Figura valor x cobertura x exposição dos planos de envio.

Lê resultados/rodada4_justos.csv e grava figuras/fig_valor_cobertura.{pdf,png}.
Cada ponto é a média das instâncias viáveis de um plano. O valor é relativo ao
ótimo sem piso do mesmo protocolo, como na tabela de planos do artigo.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
TINTA = "#1f2933"
CINZA = "#6b7280"

# plano -> (rótulo, deslocamento do rótulo em pontos por protocolo)
PLANOS = {
    "densidade": ("Densidade", {"rotina": (12, -3), "reforco": (-10, -3)}),
    "densidade_custo": ("Densidade$/r_j$", {"reforco": (9, -3)}),
    "densidade_filtro": ("Dens. com filtro", {"rotina": (8, -3), "reforco": (0, -8)}),
    "vulnerabilidade": ("Vulnerabilidade", {"rotina": (12, -3), "reforco": (10, -3)}),
    "vulnerabilidade_custo": ("Vulnerab.$/r_j$", {"reforco": (9, -3)}),
    "indice_filtro": ("Índice com filtro", {"rotina": (8, -3), "reforco": (-8, 6)}),
    "exato": ("Modelo, $f=0$", {"rotina": (-9, 6), "reforco": (9, 3)}),
    "exato_f1": ("Modelo, $f=1$", {"rotina": (-9, 7), "reforco": (9, 2)}),
}


def medias() -> dict[tuple[str, str], tuple[float, float, float]]:
    val, cob, acima = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    with open(RAIZ / "resultados" / "rodada4_justos.csv", encoding="utf-8") as arq:
        for r in csv.DictReader(arq):
            if r["viavel"] != "True":
                continue
            chave, inst = (r["politica"], r["plano"]), (r["familia"], r["semente"])
            val[chave][inst] = float(r["valor"])
            cob[chave][inst] = float(r["frac_alta"])
            acima[chave][inst] = float(r["visitas_acima"])
    out = {}
    for (pol, plano), v in val.items():
        base = val[(pol, "exato")]
        out[(pol, plano)] = (
            float(np.mean([cob[(pol, plano)][i] for i in v])),
            float(np.mean([v[i] / base[i] for i in v])),
            float(np.mean([acima[(pol, plano)][i] for i in v])),
        )
    return out


def area(visitas: float) -> float:
    return 18 + 16 * visitas


def main() -> None:
    m = medias()
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, eixos = plt.subplots(1, 2, figsize=(6.3, 3.4), sharex=True, sharey=True)
    for ax, pol, titulo in zip(eixos, ("rotina", "reforco"), ("Protocolo de rotina", "Protocolo reforçado")):
        for plano, (rotulo, desloc) in PLANOS.items():
            if pol not in desloc:
                continue
            x, y, v = m[(pol, plano)]
            vazio = v < 0.05
            ax.scatter(x, y, s=area(v), facecolor="white" if vazio else TINTA, edgecolor=TINTA,
                       linewidth=1.1 if vazio else 0.8, zorder=3)
            dx, dy = desloc[pol]
            ax.annotate(rotulo, (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha="center" if dx == 0 else "left" if dx > 0 else "right", va="center" if abs(dy) <= 3 else "bottom" if dy > 0 else "top",
                        fontsize=8, color=TINTA)
        ax.set_title(titulo, fontsize=9.5, color=TINTA, loc="left")
        ax.set_xlabel("Cobertura (alta vulnerabilidade)", color=TINTA)
        ax.grid(True, color="#e5e7eb", linewidth=0.6, zorder=0)
        ax.tick_params(colors=CINZA, length=0)
        for lado in ("top", "right", "left", "bottom"):
            ax.spines[lado].set_visible(False)
    eixos[0].set_ylabel("Valor relativo ao ótimo do protocolo", color=TINTA)
    eixos[0].set_xlim(0.37, 0.70)
    eixos[0].set_ylim(0.77, 1.02)
    eixos[0].set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    eixos[0].xaxis.set_major_formatter(lambda x, _: f"{x:.2f}".replace(".", ","))
    eixos[0].yaxis.set_major_formatter(lambda y, _: f"{y:.2f}".replace(".", ","))

    marcas = [plt.scatter([], [], s=area(0), facecolor="white", edgecolor=TINTA, linewidth=1.1)]
    marcas += [plt.scatter([], [], s=area(v), facecolor=TINTA, edgecolor=TINTA) for v in (2, 5, 10)]
    fig.legend(marcas, ["0", "2", "5", "10"], title="Visitas acima do limiar de perigo", ncol=4, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=8, title_fontsize=8,
               columnspacing=1.6, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    (RAIZ / "figuras").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(RAIZ / "figuras" / f"fig_valor_cobertura.{ext}", dpi=300)


if __name__ == "__main__":
    main()
