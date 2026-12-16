"""Reanálises pedidas no parecer de 19/11/2026.

1. Certificação do algoritmo exato contra o programa inteiro em todas as instâncias
   (rotina e reforço, f = 0 e f = 1).
2. Limite de duplas: as visitas reforçadas não passam de H*floor(E/kappa) no mês.
   Rodado com E = 1 e E = 3 (com E = 2 o limite é automático).
3. Retorno saturante (esgotamento): a k-ésima visita vale a soma do k-ésimo bloco de c
   pessoas de maior índice da célula; a célula se esgota quando não há mais pessoas.

Grava resultados/reanalise_{certificacao,duplas,saturante}.csv.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

import modelo as m
import rodada4 as r4
import sp_familia

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "resultados"
SAIDA.mkdir(exist_ok=True)
OP = m.Operacao()
EPS = m.EPS_DESEMPATE
import os
SO = os.environ["FAMILIAS"].split(",") if os.environ.get("FAMILIAS") else None


# ----------------------------------------------------------------- valores marginais

def marg_theta(g: np.ndarray, op: m.Operacao) -> np.ndarray:
    return np.outer(g, op.decaimento ** np.arange(op.max_visitas))


def marg_saturante(crit, chave, pares, w, op: m.Operacao) -> np.ndarray:
    """k-ésima visita = soma do k-ésimo bloco de c maiores índices da célula."""
    s = pd.Series(m.indice(crit, w), index=crit.index)
    grupos = s.groupby(chave.values)
    out = np.zeros((len(pares), op.max_visitas))
    for i, par in enumerate(pares["par"]):
        v = np.sort(grupos.get_group(par).to_numpy())[::-1]
        for k in range(op.max_visitas):
            out[i, k] = v[k * op.capacidade:(k + 1) * op.capacidade].sum()
    return out


def valor_M(M: np.ndarray, x: np.ndarray) -> float:
    return float(sum(M[j, :x[j]].sum() for j in range(len(x))))


# ----------------------------------------------------------------- otimização genérica

def milp_M(pares, M, op, reforco, f_min=0, max_duplas=None):
    mm, K = M.shape
    pm = pares["p_med"].to_numpy(float)
    r = m.custos(pares, op, reforco)
    c = -(M - EPS * pm[:, None]).ravel()
    n_lin = mm * (K - 1) + len(m.TURNOS) + 1 + (1 if max_duplas is not None else 0)
    A = lil_matrix((n_lin, mm * K))
    lo, hi, i = [], [], 0
    for j in range(mm):
        for k in range(1, K):
            A[i, j * K + k] = 1; A[i, j * K + k - 1] = -1
            lo.append(-np.inf); hi.append(0); i += 1
    for t in m.TURNOS:
        for j in np.where((pares["turno"] == t).to_numpy())[0]:
            A[i, j * K:(j + 1) * K] = r[j]
        lo.append(-np.inf); hi.append(op.teto_turno(t)); i += 1
    for j in range(mm):
        A[i, j * K:(j + 1) * K] = r[j]
    lo.append(-np.inf); hi.append(op.turnos_equipe); i += 1
    if max_duplas is not None:
        for j in np.where(r > 1)[0]:
            A[i, j * K:(j + 1) * K] = 1
        lo.append(-np.inf); hi.append(max_duplas); i += 1
    lb = np.zeros((mm, K))
    if f_min:
        lb[m.elegiveis(pares, op), :f_min] = 1
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(mm * K),
               bounds=Bounds(lb.ravel(), np.ones(mm * K)), options={"time_limit": 120})
    if res.status != 0:
        return None
    return np.rint(res.x.reshape(mm, K)).sum(1).astype(int)


def regra(pares, op, reforco, escore, permitido=None, rodizio_ordem=None, max_duplas=None):
    """Guloso: a cada turno de equipe, a célula de maior escore(j, x_j) que ainda cabe."""
    mm = len(pares)
    x = np.zeros(mm, dtype=int)
    r = m.custos(pares, op, reforco)
    turno = pares["turno"].to_numpy()
    uso = {t: 0.0 for t in m.TURNOS}
    orc = float(op.turnos_equipe)
    duplas = 0
    perm = np.ones(mm, bool) if permitido is None else permitido

    def cabe(j):
        if not perm[j] or x[j] >= op.max_visitas or r[j] > orc or uso[turno[j]] + r[j] > op.teto_turno(turno[j]):
            return False
        return not (max_duplas is not None and r[j] > 1 and duplas >= max_duplas)

    def visitar(j):
        nonlocal orc, duplas
        x[j] += 1; orc -= r[j]; uso[turno[j]] += r[j]; duplas += int(r[j] > 1)

    if rodizio_ordem is not None:
        e = m.elegiveis(pares, op)
        for j in rodizio_ordem:
            if e[j] and cabe(j):
                visitar(j)
    while True:
        viaveis = [j for j in range(mm) if cabe(j)]
        if not viaveis:
            return x
        sc = [escore(j, x[j]) for j in viaveis]
        visitar(viaveis[int(np.argmax(sc))])


def planos_M(pares, M, op, reforco, max_duplas=None):
    """Mesmas regras da Tabela 3, com o valor marginal M no lugar de theta^(k-1) g."""
    n = pares["n"].to_numpy(float)
    alta = pares["N_alta"].to_numpy(float)
    p = pares["p_med"].to_numpy(float)
    r = m.custos(pares, op, reforco)
    th = op.decaimento
    seguro = p <= op.limiar_p
    idx = lambda j, k: M[j, k] / r[j] - EPS * p[j] if k < M.shape[1] else -np.inf
    kw = dict(max_duplas=max_duplas)
    out = {
        "densidade": regra(pares, op, reforco, lambda j, k: n[j] * th ** k, **kw),
        "densidade_custo": regra(pares, op, reforco, lambda j, k: n[j] * th ** k / r[j], **kw),
        "densidade_filtro": regra(pares, op, reforco, lambda j, k: n[j] * th ** k, permitido=seguro, **kw),
        "vulnerabilidade": regra(pares, op, reforco, lambda j, k: alta[j] * th ** k, **kw),
        "vulnerabilidade_custo": regra(pares, op, reforco, lambda j, k: alta[j] * th ** k / r[j], **kw),
        "indice": regra(pares, op, reforco, idx, **kw),
        "indice_filtro": regra(pares, op, reforco, idx, permitido=seguro, **kw),
        "rodizio": regra(pares, op, reforco, idx, rodizio_ordem=np.argsort(-(M[:, 0] / r)), **kw),
        "exato": milp_M(pares, M, op, reforco, 0, max_duplas),
        "exato_f1": milp_M(pares, M, op, reforco, 1, max_duplas),
    }
    return out


def metricas(nome, x, pares, M, op, extra):
    base = extra | {"plano": nome, "viavel": x is not None}
    if x is None:
        return base
    av = m.avaliar(pares, x, np.zeros(len(pares)), op)
    av["valor"] = valor_M(M, x)
    return base | av


def instancias():
    for fam in r4.FAMILIAS:
        if SO and fam not in SO:
            continue
        sem = r4.SEMENTES[:sp_familia.n_territorios()] if fam == "sp" else r4.SEMENTES
        for seed in sem:
            yield fam, seed


def main():
    cert, duplas, sat = [], [], []
    for fam, seed in instancias():
        crit, pares, chave, g = r4.instancia(fam, seed)
        Mt = marg_theta(g, OP)
        base = {"familia": fam, "semente": seed}
        # 1. certificação
        for reforco in (False, True):
            for f in (0, 1):
                xe = m.alocar_exato(pares, g, OP, reforco, f)
                xm = milp_M(pares, Mt, OP, reforco, f)
                cert.append(base | {"reforco": reforco, "f": f,
                                    "viavel_exato": xe is not None, "viavel_milp": xm is not None,
                                    "valor_exato": np.nan if xe is None else m.valor(g, xe, OP),
                                    "valor_milp": np.nan if xm is None else m.valor(g, xm, OP)})
        # 2. limite de duplas, E = 1 e E = 3, reforço
        for eq in (1, 3):
            ope = replace(OP, equipes=eq)
            lim = OP.dias * (eq // OP.custo_reforco)
            for nome_lim, md in (("sem_limite", None), ("com_limite", lim)):
                pl = planos_M(pares, Mt, ope, True, md)
                for nome in ("densidade", "densidade_filtro", "indice", "rodizio", "exato", "exato_f1"):
                    duplas.append(metricas(nome, pl[nome], pares, Mt, ope,
                                           base | {"equipes": eq, "limite": nome_lim, "max_duplas": md}))
        # 3. retorno saturante, E = 2
        Ms = marg_saturante(crit, chave, pares, m.W_REF, OP)
        for reforco in (False, True):
            pl = planos_M(pares, Ms, OP, reforco)
            for nome, x in pl.items():
                sat.append(metricas(nome, x, pares, Ms, OP, base | {"politica": "reforco" if reforco else "rotina"}))
        print(fam, seed, flush=True)
    suf = ("_" + "_".join(SO)) if SO else ""
    pd.DataFrame(cert).to_csv(SAIDA / f"reanalise_certificacao{suf}.csv", index=False)
    pd.DataFrame(duplas).to_csv(SAIDA / f"reanalise_duplas{suf}.csv", index=False)
    pd.DataFrame(sat).to_csv(SAIDA / f"reanalise_saturante{suf}.csv", index=False)
    print("ok", flush=True)


if __name__ == "__main__":
    main()
