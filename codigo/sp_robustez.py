"""Robustez da família São Paulo: medida de perigo, escala do limiar, sorteio dos turnos e nu.

Grava resultados/sp_robustez.csv (uma linha por variante e território).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import modelo as m
import sp_familia as s

SAIDA = Path(__file__).resolve().parent.parent / "resultados"
OP = m.Operacao()
VARIANTES = (
    [("base", {}, OP),
     ("pessoa", {"medida": "pessoa"}, OP),
     ("territorio", {"escala": "territorio"}, OP),
     ("pessoa_territorio", {"medida": "pessoa", "escala": "territorio"}, OP),
     ("nu_3", {}, replace(OP, n_min_elegivel=3))]
    + [(f"sorteio_{i}", {"sorteio": i}, OP) for i in range(1, 10)]
)


def medir(df: pd.DataFrame, op: m.Operacao) -> dict:
    crit = m.criterios(df)
    pares, chave = m.microterritorios(crit, op)
    g = m.rendimento(crit, chave, pares, m.W_REF, op.capacidade)
    perig = pares["p_med"].to_numpy() > op.limiar_p
    v0 = m.valor(g, m.alocar_exato(pares, g, op, False, 0), op)
    out = {"pares": len(pares), "frac_perigosos": float(perig.mean()),
           "elegiveis": int(m.elegiveis(pares, op).sum()), "V0": v0}
    rec = m.alocar_regra(pares, np.where(perig, -np.inf, g), op, False, por_custo=True, desempate=True)
    out["recusa"] = m.valor(g, rec, op) / v0
    for pol, ref in (("rotina", False), ("reforco", True)):
        x = m.alocar_exato(pares, g, op, ref, 0)
        v = m.valor(g, x, op)
        xi = m.alocar_regra(pares, g, op, ref, por_custo=True, desempate=True)
        xd = m.alocar_regra(pares, pares["n"].to_numpy(float), op, ref)
        out[f"valor_{pol}"] = v / v0
        out[f"indice_{pol}"] = m.valor(g, xi, op) / v
        out[f"densidade_{pol}"] = m.valor(g, xd, op) / v
        out[f"acima_{pol}"] = float(x[perig].sum())
        out[f"visitas_{pol}"] = float(x.sum())
        x1 = m.alocar_exato(pares, g, op, ref, 1)
        out[f"viavel_f1_{pol}"] = x1 is not None
        out[f"pe_f1_{pol}"] = (v - m.valor(g, x1, op)) / v if x1 is not None and out["elegiveis"] else np.nan
    out["reforco"] = out["valor_reforco"]
    return out


def main() -> None:
    linhas = []
    for nome, kw, op in VARIANTES:
        for k in range(s.n_territorios()):
            linhas.append({"variante": nome, "territorio": k, "centro": k <= 10} | medir(s.gerar_sp(42 + k, **kw), op))
        print(nome, flush=True)
    pd.DataFrame(linhas).to_csv(SAIDA / "sp_robustez.csv", index=False)


if __name__ == "__main__":
    main()
