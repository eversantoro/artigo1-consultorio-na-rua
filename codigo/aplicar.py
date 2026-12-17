"""Aplica o método a um CSV municipal.

Uso:
    python aplicar.py registros.csv [--dias 20] [--equipes 2] [--capacidade 12] [--limiar 4.0]
                                    [--reforco] [--piso 1] [--saida pasta]

Colunas obrigatórias: turno (MANHA, TARDE, NOITE), longitude, latitude (WGS 84),
nivel_vulnerabilidade (1-5), nivel_periculosidade (1-5). Os códigos seguem a Tabela S1 do material suplementar.
Nenhuma coluna identificadora é lida; as saídas são agregadas por microterritório de lado --lado metros.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import modelo as m

COLUNAS = ["turno", "longitude", "latitude", "nivel_vulnerabilidade", "nivel_periculosidade"]


def validar(df: pd.DataFrame) -> pd.DataFrame:
    falta = [c for c in COLUNAS if c not in df.columns]
    if falta:
        raise SystemExit(f"colunas ausentes: {falta}")
    df = df[COLUNAS].copy()
    df["turno"] = df["turno"].str.upper().str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
    ruins = ~df["turno"].isin(m.TURNOS)
    for c in ("nivel_vulnerabilidade", "nivel_periculosidade"):
        ruins |= ~df[c].between(1, 5)
    if ruins.any():
        print(f"aviso: {int(ruins.sum())} registros descartados por turno ou nível inválido")
    return df[~ruins].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--dias", type=int, default=20)
    ap.add_argument("--equipes", type=int, default=2)
    ap.add_argument("--capacidade", type=int, default=12)
    ap.add_argument("--limiar", type=float, default=4.0)
    ap.add_argument("--lado", type=float, default=500.0)
    ap.add_argument("--reforco", action="store_true")
    ap.add_argument("--piso", type=int, default=0, help="visitas mínimas por microterritório elegível")
    ap.add_argument("--amostras", type=int, default=10_000)
    ap.add_argument("--saida", default="saida_aplicacao")
    a = ap.parse_args()

    saida = Path(a.saida)
    saida.mkdir(exist_ok=True)
    op = m.Operacao(dias=a.dias, equipes=a.equipes, capacidade=a.capacidade, limiar_p=a.limiar, lado_m=a.lado)
    crit = m.criterios(validar(pd.read_csv(a.csv)))
    rng = np.random.default_rng(0)

    zonas = []
    for t in m.TURNOS:
        c = crit[crit.turno == t].reset_index(drop=True)
        if len(c) < 10:
            continue
        rot, k, _ = m.zonear(c, 0)
        z = m.resumo_zonas(c, rot, op.capacidade)
        acc = m.aceitabilidade(z, a.amostras, rng)
        zonas.append(z.assign(turno=t, **{f"b1_{n}": acc[n]["b1"] for n in ("media", "soma", "rendimento")}))
    pd.concat(zonas).to_csv(saida / "zonas.csv", index=False)

    pares, chave = m.microterritorios(crit, op)
    g = m.rendimento(crit, chave, pares, m.W_REF, op.capacidade)
    viavel, b_min = m.viabilidade_equidade(pares, op, a.reforco, a.piso) if a.piso else (True, 0)
    if not viavel:
        print(f"piso de {a.piso} visita(s) inviável: exige {b_min} turnos de equipe, há {op.turnos_equipe}")
    registro = []
    x = m.alocar_milp(pares, g, op, a.reforco, a.piso if viavel else 0, registro)
    plano = pares.assign(rendimento=g, visitas=x, elegivel=m.elegiveis(pares, op))
    cel = plano["par"].str.split("|").str[1].str.split("_", expand=True).astype(int)
    plano["x_centro_m"], plano["y_centro_m"] = (cel[0] + 0.5) * op.lado_m, (cel[1] + 0.5) * op.lado_m
    plano[["par", "turno", "x_centro_m", "y_centro_m", "n", "N_alta", "p_med", "rendimento", "elegivel", "visitas"]].sort_values(
        ["turno", "visitas"], ascending=[True, False]).to_csv(saida / "plano.csv", index=False)
    met = m.avaliar(pares, x, g, op) | {"B_min_piso": b_min, "piso_aplicado": a.piso if viavel else 0,
                                        "tempo_solver_s": registro[-1]["tempo_s"]}
    pd.Series(met).to_csv(saida / "metricas.csv", header=["valor"])
    print(pd.Series(met).round(3).to_string())
    print(f"saídas em {saida.resolve()}")


if __name__ == "__main__":
    main()
