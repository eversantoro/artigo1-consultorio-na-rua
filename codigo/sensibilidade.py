"""Sensibilidade à banda do núcleo (aceitabilidade zonal) e ao lado do microterritório (plano)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import gerador
import modelo as m

SAIDA = Path(__file__).resolve().parent.parent / "resultados"
SEMENTES = range(42, 52)
FAMILIAS = {"sad": lambda s: gerador.gerar(s, "sad"), "gamma_pos": lambda s: gerador.gerar_estrutural(s, 0.7)}


def main() -> None:
    linhas = []
    for fam, gerar in FAMILIAS.items():
        for s in SEMENTES:
            dados = gerar(s)
            for banda in (250, 400, 600):
                crit = m.criterios(dados, banda)
                c = crit[crit.turno == "NOITE"].reset_index(drop=True)
                rot, _, _ = m.zonear(c, s)
                z = m.resumo_zonas(c, rot)
                acc = m.aceitabilidade(z, 5000, np.random.default_rng(s))
                linhas.append({"familia": fam, "semente": s, "fator": "banda", "nivel": banda,
                               "b1_media_noite": acc["media"]["b1"][0]})
            crit = m.criterios(dados)
            for lado in (350, 500, 700):
                op = replace(m.Operacao(), lado_m=lado)
                pares, chave = m.microterritorios(crit, op)
                g = m.rendimento(crit, chave, pares, m.W_REF, op.capacidade)
                for reforco in (False, True):
                    x0 = m.alocar_milp(pares, g, op, reforco)
                    x1 = m.alocar_milp(pares, g, op, reforco, 1)
                    xd = m.alocar_regra(pares, pares["n"].to_numpy(float), op, reforco)
                    v0 = m.valor(g, x0, op)
                    linhas.append({"familia": fam, "semente": s, "fator": "lado", "nivel": lado,
                                   "politica": "reforco" if reforco else "rotina", "pares": len(pares),
                                   "elegiveis": int(m.elegiveis(pares, op).sum()), "viavel_f1": x1 is not None,
                                   "preco_f1": (v0 - m.valor(g, x1, op)) / v0 if x1 is not None else np.nan,
                                   "perda_densidade": (v0 - m.valor(g, xd, op)) / v0})
    d = pd.DataFrame(linhas)
    d.to_csv(SAIDA / "sensibilidade_banda_lado.csv", index=False)
    pd.set_option("display.width", 200)
    print(d[d.fator == "banda"].groupby(["familia", "nivel"]).b1_media_noite.mean().round(3))
    print(d[d.fator == "lado"].groupby(["familia", "politica", "nivel"])[
        ["pares", "elegiveis", "viavel_f1", "preco_f1", "perda_densidade"]].mean().round(3))


if __name__ == "__main__":
    main()
