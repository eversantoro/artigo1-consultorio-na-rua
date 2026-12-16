"""Plano ótimo do artigo (retorno theta) avaliado pelo valor saturante, contra as regras."""
import os
import numpy as np, pandas as pd
import modelo as m, rodada4 as r4, reanalise as ra, sp_familia
SO = os.environ.get("FAMILIAS", "").split(",")
out = []
for fam in r4.FAMILIAS:
    if fam not in SO:
        continue
    for seed in (r4.SEMENTES[:sp_familia.n_territorios()] if fam == "sp" else r4.SEMENTES):
        crit, pares, chave, g = r4.instancia(fam, seed)
        Ms = ra.marg_saturante(crit, chave, pares, m.W_REF, ra.OP)
        n = pares["n"].to_numpy(float)
        for reforco in (False, True):
            x_theta = m.alocar_exato(pares, g, ra.OP, reforco, 0)
            x_sat = ra.milp_M(pares, Ms, ra.OP, reforco, 0)
            x_dens = m.alocar_regra(pares, n, ra.OP, reforco, por_custo=reforco)
            v = ra.valor_M(Ms, x_sat)
            out.append({"familia": fam, "semente": seed, "reforco": reforco,
                        "theta_sob_sat": ra.valor_M(Ms, x_theta) / v, "dens_sob_sat": ra.valor_M(Ms, x_dens) / v})
pd.DataFrame(out).to_csv(ra.SAIDA / f"reanalise_cruzada_{'_'.join(SO)}.csv", index=False)
print("ok")
