"""Correções da rodada 3: comparação justa, separação da segurança, sensibilidade e SMAA.

Grava resultados/rodada4_*.csv. Não altera os CSVs da rodada anterior.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import gerador
import modelo as m
import sp_familia

RAIZ = Path(__file__).resolve().parent.parent
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
SEMENTES = list(range(42, 42 + N))
SO = sys.argv[2].split(",") if len(sys.argv) > 2 else None
SAIDA = RAIZ / "resultados" / ("parcial_" + "_".join(SO) if SO else "")
SAIDA.mkdir(exist_ok=True)
OP = m.Operacao()
W_SEM_SEG = np.array([2 / 3, 1 / 3, 0.0])
FAMILIAS = {
    "sad": lambda s: gerador.gerar(s, "sad"),
    "sp": sp_familia.gerar_sp,
    "gamma_neg": lambda s: gerador.gerar_estrutural(s, -0.7),
    "gamma_0": lambda s: gerador.gerar_estrutural(s, 0.0),
    "gamma_pos": lambda s: gerador.gerar_estrutural(s, 0.7),
}


def instancia(fam: str, seed: int, op: m.Operacao = OP):
    crit = m.criterios(FAMILIAS[fam](seed))
    pares, chave = m.microterritorios(crit, op)
    g = m.rendimento(crit, chave, pares, m.W_REF, op.capacidade)
    return crit, pares, chave, g


def linha(nome, x, pares, g, op, extra):
    base = extra | {"plano": nome, "viavel": x is not None}
    if x is None:
        return base
    return base | m.avaliar(pares, x, g, op)


def planos_justos(pares, g, op, reforco):
    n = pares["n"].to_numpy(float)
    alta = pares["N_alta"].to_numpy(float)
    filtro_n = np.where(pares["p_med"].to_numpy() > op.limiar_p, -np.inf, n)
    filtro_g = np.where(pares["p_med"].to_numpy() > op.limiar_p, -np.inf, g)
    return {
        "densidade": m.alocar_regra(pares, n, op, reforco),
        "densidade_custo": m.alocar_regra(pares, n, op, reforco, por_custo=True),
        "vulnerabilidade": m.alocar_regra(pares, alta, op, reforco),
        "vulnerabilidade_custo": m.alocar_regra(pares, alta, op, reforco, por_custo=True),
        "indice": m.alocar_regra(pares, g, op, reforco, por_custo=True, desempate=True),
        "indice_filtro": m.alocar_regra(pares, filtro_g, op, reforco, por_custo=True, desempate=True),
        "densidade_filtro": m.alocar_regra(pares, filtro_n, op, reforco),
        "exato": m.alocar_exato(pares, g, op, reforco, 0),
        "exato_f1": m.alocar_exato(pares, g, op, reforco, 1),
    }


def main() -> None:
    justos, sem_seg, sens, smaa, cert = [], [], [], [], []
    rng = np.random.default_rng(20260925)
    for fam in FAMILIAS:
        if SO and fam not in SO:
            continue
        for seed in (SEMENTES[:sp_familia.n_territorios()] if fam == "sp" else SEMENTES):
            crit, pares, chave, g = instancia(fam, seed)
            g0 = m.rendimento(crit, chave, pares, W_SEM_SEG, OP.capacidade)
            v0 = None
            for reforco in (False, True):
                pol = "reforco" if reforco else "rotina"
                pl = planos_justos(pares, g, OP, reforco)
                if not reforco:
                    v0 = m.valor(g, pl["exato"], OP)
                extra = {"familia": fam, "semente": seed, "politica": pol, "V0": v0}
                for nome, x in pl.items():
                    justos.append(linha(nome, x, pares, g, OP, extra))
                if reforco:
                    x_sem = m.alocar_exato(pares, g0, OP, True, 0)
                    # valor medido com g de referência, para separar o efeito no plano
                    sem_seg.append(linha("exato_sem_seg", x_sem, pares, g, OP, extra))
                    x_rot = m.alocar_exato(pares, g, OP, False, 0)
                    sem_seg.append(linha("exato_rotina", x_rot, pares, g, OP, extra | {"politica": "rotina_ref"}))
            # certificação: exato contra o programa inteiro em 1 de cada 10 sementes
            if seed % 10 == 2:
                for reforco in (False, True):
                    x_m = m.alocar_milp(pares, g, OP, reforco, 0)
                    x_e = m.alocar_exato(pares, g, OP, reforco, 0)
                    cert.append({
                        "familia": fam, "semente": seed, "reforco": reforco,
                        "valor_milp": m.valor(g, x_m, OP), "valor_exato": m.valor(g, x_e, OP),
                        "igual": bool(np.array_equal(x_m, x_e)),
                    })
            # sensibilidade barata: guloso/exato,  todas as sementes nas famílias, parâmetros
            for nome, op in (
                ("theta_0.5", replace(OP, decaimento=0.5)),
                ("theta_0.9", replace(OP, decaimento=0.9)),
                ("nu_3", replace(OP, n_min_elegivel=3)),
                ("nu_7", replace(OP, n_min_elegivel=7)),
                ("kappa_1.5", replace(OP, custo_reforco=2)),  # inteiro; kappa fracionário não entra no exato
                ("c_6", replace(OP, capacidade=6)),
                ("c_24", replace(OP, capacidade=24)),
            ):
                if nome.startswith("c_"):
                    _, pares_c, chave_c, g_c = instancia(fam, seed, op)
                else:
                    pares_c, g_c = pares, g
                for reforco in (False, True):
                    if nome.startswith("kappa"):
                        continue
                    x = m.alocar_exato(pares_c, g_c, op, reforco, 0)
                    x1 = m.alocar_exato(pares_c, g_c, op, reforco, 1)
                    base = {"familia": fam, "semente": seed, "variacao": nome,
                            "politica": "reforco" if reforco else "rotina"}
                    sens.append(linha("exato", x, pares_c, g_c, op, base))
                    sens.append(linha("exato_f1", x1, pares_c, g_c, op, base))
            # kappa inteiro 3 (custo triplo) contra 2, só reforço
            opk = replace(OP, custo_reforco=3)
            xk = m.alocar_exato(pares, g, opk, True, 0)
            xk1 = m.alocar_exato(pares, g, opk, True, 1)
            sens.append(linha("exato", xk, pares, g, opk, {"familia": fam, "semente": seed, "variacao": "kappa_3", "politica": "reforco"}))
            sens.append(linha("exato_f1", xk1, pares, g, opk, {"familia": fam, "semente": seed, "variacao": "kappa_3", "politica": "reforco"}))
            # SMAA: 100 pesos, rotina e reforço, f=0, algoritmo exato
            pesos = rng.dirichlet(np.ones(3), size=100)
            for reforco in (False, True):
                x_ref = m.alocar_exato(pares, g, OP, reforco, 0)
                arreps = []
                for w in pesos:
                    gw = m.rendimento(crit, chave, pares, w, OP.capacidade)
                    xw = m.alocar_exato(pares, gw, OP, reforco, 0)
                    vw = m.valor(gw, xw, OP)
                    arreps.append(0.0 if vw <= 1e-12 else (vw - m.valor(gw, x_ref, OP)) / vw)
                arr = np.array(arreps)
                smaa.append({
                    "familia": fam, "semente": seed, "politica": "reforco" if reforco else "rotina",
                    "n_pesos": len(pesos), "arrependimento_medio": float(arr.mean()),
                    "arrependimento_p95": float(np.quantile(arr, 0.95)),
                    "arrependimento_max": float(arr.max()),
                })
            print(f"{fam} {seed}", flush=True)
        print(f"familia {fam} concluida", flush=True)

    pd.DataFrame(justos).to_csv(SAIDA / "rodada4_justos.csv", index=False)
    pd.DataFrame(sem_seg).to_csv(SAIDA / "rodada4_seguranca.csv", index=False)
    pd.DataFrame(sens).to_csv(SAIDA / "rodada4_sensibilidade.csv", index=False)
    pd.DataFrame(smaa).to_csv(SAIDA / "rodada4_smaa.csv", index=False)
    pd.DataFrame(cert).to_csv(SAIDA / "rodada4_certificacao.csv", index=False)
    print("ok", flush=True)


if __name__ == "__main__":
    main()
