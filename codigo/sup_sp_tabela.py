"""Gera secoes/sup_sp_tab.tex: variantes da família São Paulo (resultados/sp_robustez.csv)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
NOMES = {
    "base": "Caso-base",
    "pessoa": "Só violência contra a pessoa",
    "territorio": "Limiar no quintil do território",
    "pessoa_territorio": "As duas anteriores",
    "nu_3": "$\\nu=3$",
    "sorteios": "Nove novos sorteios de turno (faixa)",
}


def pct(x: float) -> str:
    return f"{100 * x:.0f}".replace(".", ",")


def main() -> None:
    r = pd.read_csv(RAIZ / "resultados" / "sp_robustez.csv")
    linhas = []
    for v in ("base", "pessoa", "territorio", "pessoa_territorio", "nu_3"):
        d = r[r.variante == v]
        c, p = d[d.centro], d[~d.centro]
        linhas.append(
            f"{NOMES[v]} & {pct(c.frac_perigosos.mean())} & {pct(c.recusa.mean())} & {pct(c.reforco.mean())} & "
            f"{pct(p.recusa.mean())} & {pct(p.reforco.mean())} & {int((d.indice_reforco > 1 - 1e-9).sum())} & "
            f"{d.elegiveis.mean():.1f}".replace(".", ",") + " & "
            + f"{100 * d.pe_f1_reforco.mean():.1f}".replace(".", ",") + " \\\\")
    s = r[r.variante.str.startswith("sorteio")]
    g = s.groupby("variante")
    cs = s[s.centro].groupby("variante")
    ps = s[~s.centro].groupby("variante")
    faixa = lambda x: f"{pct(x.min())}--{pct(x.max())}"
    linhas.append(
        f"{NOMES['sorteios']} & {faixa(cs.frac_perigosos.mean())} & {faixa(cs.recusa.mean())} & "
        f"{faixa(cs.reforco.mean())} & {faixa(ps.recusa.mean())} & {faixa(ps.reforco.mean())} & "
        f"{g.indice_reforco.apply(lambda x: int((x > 1 - 1e-9).sum())).min()}--21 & 3,0 & -- \\\\")
    tex = r"""\begin{table}[ht]
\centering
\caption{Variantes da família São Paulo. Perig.: \% dos pares célula $\times$ turno acima do limiar. Recusa e Reforço: \% do valor ótimo da rotina, médias dos 11 territórios do centro e dos 10 da periferia. Índice: territórios em que a regra do índice dividido pelo custo igualou o ótimo com reforço. Eleg.: elegíveis por território. PE: preço do piso $f=1$ com reforço, em \%, nos territórios com elegíveis.}
\label{tab:spvar}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccccc}
\toprule
& \multicolumn{3}{c}{Centro} & \multicolumn{2}{c}{Periferia} & & & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Variante & Perig. & Recusa & Reforço & Recusa & Reforço & Índice & Eleg. & PE \\
\midrule
""" + "\n".join(linhas) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (RAIZ / "secoes" / "sup_sp_tab.tex").write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
