"""Executa todos os experimentos do manuscrito e grava resultados/.

Uso: python experimentos.py [n_sementes] [familia,familia,...]
Com a lista de famílias, grava resultados/parcial_<familias>/ em vez de resultados/.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

import gerador
import modelo as m
import sp_familia

RAIZ = Path(__file__).resolve().parent.parent
N_SEMENTES = int(sys.argv[1]) if len(sys.argv) > 1 else 30
SEMENTES = list(range(42, 42 + N_SEMENTES))
SO = sys.argv[2].split(",") if len(sys.argv) > 2 else None
SAIDA = RAIZ / "resultados" / ("parcial_" + "_".join(SO) if SO else "")
SAIDA.mkdir(exist_ok=True)
SEMENTES_SMAA_PLANO = SEMENTES[:10]
SEMENTE_FIGURA = 43
AMOSTRAS_ZONA = 10_000
AMOSTRAS_PLANO = 30
SORTEIOS_ALEATORIA = 20
OP = m.Operacao()

FAMILIAS = {
    "sad": lambda s: gerador.gerar(s, "sad"),
    "sp": sp_familia.gerar_sp,
    "gamma_neg": lambda s: gerador.gerar_estrutural(s, -0.7),
    "gamma_0": lambda s: gerador.gerar_estrutural(s, 0.0),
    "gamma_pos": lambda s: gerador.gerar_estrutural(s, 0.7),
}


def sementes(fam: str) -> list[int]:
    return SEMENTES[:sp_familia.n_territorios()] if fam == "sp" else SEMENTES


def analise_zonas(crit: pd.DataFrame, seed: int, rng: np.random.Generator) -> tuple[list[dict], dict]:
    linhas, guardar = [], {}
    for t in m.TURNOS:
        c = crit[crit.turno == t].reset_index(drop=True)
        rot, k, sil = m.zonear(c, seed)
        z = m.resumo_zonas(c, rot, OP.capacidade)
        acc = m.aceitabilidade(z, AMOSTRAS_ZONA, rng)
        crit_z = z[["D_med", "V_med", "Seg_med"]].to_numpy()
        lab_h = HDBSCAN(min_cluster_size=10, copy=True).fit_predict(c[["x_m", "y_m"]].to_numpy())
        linhas.append({
            "turno": t, "K": k, "silhueta": sil[k], "n_maior": int(z.n.iat[0]), "p_maior": float(z.p_med.iat[0]),
            "p_menores": float(z.p_med.iloc[1:].mean()),
            "b1_media": float(acc["media"]["b1"][0]), "b1_soma": float(acc["soma"]["b1"][0]),
            "b1_rendimento": float(acc["rendimento"]["b1"][0]),
            "maior_1o_ref": float(np.argmax(crit_z @ m.W_REF) == 0),
            "maior_1o_seg": float(np.argmax(crit_z @ m.W_SEG) == 0),
            "ari_hdbscan": float(adjusted_rand_score(rot, lab_h)),
        })
        guardar[t] = (z, c.assign(zona=rot), acc)
    return linhas, guardar


def planos(pares: pd.DataFrame, g: np.ndarray, op: m.Operacao, reforco: bool, reg: list,
           rng: np.random.Generator) -> dict[str, np.ndarray | None]:
    n = pares["n"].to_numpy(float)
    filtro = np.where(pares["p_med"].to_numpy() > op.limiar_p, -np.inf, n)
    out = {
        "densidade": m.alocar_regra(pares, n, op, reforco),
        "densidade_filtro": m.alocar_regra(pares, filtro, op, reforco),
        "vulnerabilidade": m.alocar_regra(pares, pares["N_alta"].to_numpy(float), op, reforco),
        "indice": m.alocar_regra(pares, g, op, reforco, por_custo=True),
        "rodizio": m.alocar_regra(pares, g, op, reforco, rodizio=True, g=g, por_custo=True),
        "modelo": m.alocar_milp(pares, g, op, reforco, 0, reg),
        "modelo_eq1": m.alocar_milp(pares, g, op, reforco, 1, reg),
        "modelo_eq2": m.alocar_milp(pares, g, op, reforco, 2, reg),
    }
    out["aleatoria"] = [m.alocar_regra(pares, n, op, reforco, rng=rng) for _ in range(SORTEIOS_ALEATORIA)]
    return out


def linhas_planos(pl: dict, pares: pd.DataFrame, g: np.ndarray, op: m.Operacao, extra: dict) -> list[dict]:
    out = []
    for nome, x in pl.items():
        base = extra | {"plano": nome, "viavel": x is not None}
        if x is None:
            out.append(base)
        elif isinstance(x, list):
            met = pd.DataFrame([m.avaliar(pares, xi, g, op) for xi in x]).mean().to_dict()
            out.append(base | met)
        else:
            out.append(base | m.avaliar(pares, x, g, op))
    return out


def smaa_plano(crit: pd.DataFrame, chave: pd.Series, pares: pd.DataFrame, g_ref: np.ndarray,
               rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    x_ref = m.alocar_milp(pares, g_ref, OP)
    visitado = np.zeros(len(pares))
    arrep, jac = [], []
    for w in rng.dirichlet(np.ones(3), size=AMOSTRAS_PLANO):
        g_w = m.rendimento(crit, chave, pares, w, OP.capacidade)
        x_w = m.alocar_milp(pares, g_w, OP)
        v_w = m.valor(g_w, x_w, OP)
        arrep.append((v_w - m.valor(g_w, x_ref, OP)) / v_w)
        jac.append(m.jaccard(x_w, x_ref))
        visitado += x_w > 0
    freq = visitado / AMOSTRAS_PLANO
    alguma = freq > 0
    return {
        "arrependimento_medio": float(np.mean(arrep)), "arrependimento_p95": float(np.quantile(arrep, 0.95)),
        "jaccard_medio": float(np.mean(jac)),
        "frac_nucleo": float((freq[alguma] >= 0.9).mean()),
        "frac_disputados": float(((freq > 0.1) & (freq < 0.9))[alguma].mean()),
        "frac_raros": float(((freq > 0) & (freq <= 0.1))[alguma].mean()),
    }, freq


def main() -> None:
    reg_zonas, reg_aloc, reg_viab, reg_smaa, reg_solver = [], [], [], [], []
    for fam, gerar in FAMILIAS.items():
        if SO and fam not in SO:
            continue
        for seed in sementes(fam):
            rng = np.random.default_rng(10_000 + seed)
            crit = m.criterios(gerar(seed))
            # zonas só nas famílias sintéticas: no centro de SP há territórios num único ponto
            guardar = {}
            if fam != "sp":
                lz, guardar = analise_zonas(crit, seed, rng)
                reg_zonas += [{"familia": fam, "semente": seed} | l for l in lz]

            pares, chave = m.microterritorios(crit, OP)
            g_ref = m.rendimento(crit, chave, pares, m.W_REF, OP.capacidade)
            base = {"familia": fam, "semente": seed}
            reg = []
            for reforco in (False, True):
                pol = {"politica": "reforco" if reforco else "rotina"}
                pl = planos(pares, g_ref, OP, reforco, reg, rng)
                reg_aloc += linhas_planos(pl, pares, g_ref, OP, base | pol | {"variacao": "base"})
                for f in (1, 2):
                    viavel, b_min = m.viabilidade_equidade(pares, OP, reforco, f)
                    reg_viab.append(base | pol | {"f": f, "viavel_formula": viavel, "B_min": b_min,
                                                  "viavel_modelo": pl[f"modelo_eq{f}"] is not None})
                for p in (3.5, 4.5):
                    opp = m.com_limiar(OP, p)
                    plp = {k: v for k, v in planos(pares, g_ref, opp, reforco, reg, rng).items()
                           if k in ("densidade", "densidade_filtro", "indice", "rodizio", "modelo", "modelo_eq1")}
                    reg_aloc += linhas_planos(plp, pares, g_ref, opp, base | pol | {"variacao": f"p{p}"})
                for eq in (1, 3):
                    ope = replace(OP, equipes=eq)
                    ple = {k: v for k, v in planos(pares, g_ref, ope, reforco, reg, rng).items()
                           if k in ("densidade", "densidade_filtro", "indice", "rodizio", "modelo", "modelo_eq1")}
                    reg_aloc += linhas_planos(ple, pares, g_ref, ope, base | pol | {"variacao": f"equipes{eq}"})
            reg_solver += [base | r for r in reg]

            if seed in SEMENTES_SMAA_PLANO:
                res, freq = smaa_plano(crit, chave, pares, g_ref, rng)
                reg_smaa.append(base | res)
            if seed == SEMENTE_FIGURA:
                for t, (z, c, acc) in guardar.items():
                    c.to_csv(SAIDA / f"registros_{fam}_{t}.csv", index=False)
                    z.assign(**{f"b1_{a}": acc[a]["b1"] for a in ("media", "soma", "rendimento")}).to_csv(
                        SAIDA / f"zonas_{fam}_{t}.csv", index=False)
                    np.savez_compressed(SAIDA / f"pesos_{fam}_{t}.npz", pesos=acc["pesos"][:6000],
                                        vencedor=acc["media"]["vencedor"][:6000],
                                        posicao=acc["media"]["posicao"], centrais=acc["media"]["centrais"])
                pares.assign(g_ref=g_ref).to_csv(SAIDA / f"pares_{fam}.csv", index=False)
                if fam == "sad":
                    gerar(seed).to_csv(SAIDA / "dados_sinteticos_semente_figura_sad.csv", index=False)
        print(f"familia {fam} concluida", flush=True)

    pd.DataFrame(reg_zonas).to_csv(SAIDA / "zonas_por_semente.csv", index=False)
    pd.DataFrame(reg_aloc).to_csv(SAIDA / "alocacao_por_semente.csv", index=False)
    pd.DataFrame(reg_viab).to_csv(SAIDA / "equidade_viabilidade.csv", index=False)
    pd.DataFrame(reg_smaa).to_csv(SAIDA / "smaa_plano.csv", index=False)
    pd.DataFrame(reg_solver).to_csv(SAIDA / "solver.csv", index=False)
    print("ok")


if __name__ == "__main__":
    main()
