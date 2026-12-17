"""Resume resultados/ em tabelas do manuscrito (resultados/resumo_*.csv)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SAIDA = Path(__file__).resolve().parent.parent / "resultados"
ORDEM_PLANO = ["densidade", "densidade_filtro", "vulnerabilidade", "aleatoria", "indice", "rodizio",
               "modelo", "modelo_eq1", "modelo_eq2"]


def q(s: pd.Series, a: float) -> float:
    return float(s.quantile(a))


def ler_alocacao() -> pd.DataFrame:
    """Como no artigo, a fração de elegíveis visitados usa só as instâncias com algum elegível."""
    a = pd.read_csv(SAIDA / "alocacao_por_semente.csv")
    a["frac_elegiveis_visitados"] = a["frac_elegiveis_visitados"].where(a["elegiveis"] > 0)
    return a


def zonas() -> pd.DataFrame:
    z = pd.read_csv(SAIDA / "zonas_por_semente.csv")
    r = z.groupby(["familia", "turno"]).agg(
        K=("K", "mean"), b1_media=("b1_media", "mean"), b1_media_p10=("b1_media", lambda s: q(s, .1)),
        b1_media_p90=("b1_media", lambda s: q(s, .9)), b1_soma=("b1_soma", "mean"),
        b1_rend=("b1_rendimento", "mean"), maior_ref=("maior_1o_ref", "mean"),
        maior_seg=("maior_1o_seg", "mean"), ari=("ari_hdbscan", "median"),
        p_maior=("p_maior", "mean"), p_menores=("p_menores", "mean")).reset_index()
    return r


def alocacao() -> tuple[pd.DataFrame, pd.DataFrame]:
    a = ler_alocacao()
    base = a[a.variacao == "base"].copy()
    ref = base[base.plano == "modelo"].set_index(["familia", "semente", "politica"])["valor"]
    base["valor_rel"] = base.apply(lambda l: l.valor / ref[(l.familia, l.semente, l.politica)], axis=1)
    viaveis = base[base.viavel]
    r = viaveis.groupby(["politica", "plano"]).agg(
        n=("valor", "size"), valor_rel=("valor_rel", "mean"), valor_rel_min=("valor_rel", "min"),
        frac_alta=("frac_alta", "mean"), risco=("risco_medio", "mean"), acima=("visitas_acima", "mean"),
        eleg_vis=("frac_elegiveis_visitados", "mean")).reset_index()
    r["plano"] = pd.Categorical(r.plano, ORDEM_PLANO)
    r = r.sort_values(["politica", "plano"])

    pares = []
    for (fam, pol), d in base.groupby(["familia", "politica"]):
        m = d[d.plano == "modelo"].set_index("semente")
        for plano in ("indice", "rodizio", "densidade", "densidade_filtro"):
            p = d[d.plano == plano].set_index("semente")
            dif = (m.valor - p.valor) / m.valor
            pares.append({"familia": fam, "politica": pol, "plano": plano,
                          "iguala_modelo": float((dif.abs() < 1e-6).mean()),
                          "perda_media": float(dif.mean()), "perda_max": float(dif.max()),
                          "melhor_seguranca": float((p.risco_medio < m.risco_medio - 1e-9).mean())})
    return r, pd.DataFrame(pares)


def equidade() -> pd.DataFrame:
    v = pd.read_csv(SAIDA / "equidade_viabilidade.csv")
    a = ler_alocacao()
    a = a[a.variacao == "base"]
    eleg = a[a.plano == "modelo"].set_index(["familia", "semente", "politica"])["elegiveis"]
    val = a.pivot_table(index=["familia", "semente", "politica"], columns="plano", values="valor")
    linhas = []
    for (fam, pol, f), d in v.groupby(["familia", "politica", "f"]):
        preco = []
        for s in d[d.viavel_modelo].semente:
            if eleg.loc[(fam, s, pol)] == 0:  # sem elegível não há piso, e o preço não se define
                continue
            b, e = val.loc[(fam, s, pol), "modelo"], val.loc[(fam, s, pol), f"modelo_eq{f}"]
            preco.append((b - e) / b)
        linhas.append({"familia": fam, "politica": pol, "f": f, "viavel": d.viavel_modelo.mean(),
                       "concorda_formula": float((d.viavel_formula == d.viavel_modelo).mean()),
                       "B_min_med": d.B_min.median(), "B_min_min": d.B_min.min(), "B_min_max": d.B_min.max(),
                       "preco_medio": float(np.mean(preco)) if preco else np.nan,
                       "preco_max": float(np.max(preco)) if preco else np.nan, "n_viaveis": len(preco)})
    return pd.DataFrame(linhas)


def sensibilidade() -> pd.DataFrame:
    a = ler_alocacao()
    a = a[a.viavel & a.plano.isin(["densidade", "densidade_filtro", "indice", "modelo", "modelo_eq1"])]
    return a.groupby(["variacao", "politica", "plano"]).agg(
        n=("valor", "size"), risco=("risco_medio", "mean"), acima=("visitas_acima", "mean"),
        eleg_vis=("frac_elegiveis_visitados", "mean"), frac_alta=("frac_alta", "mean")).reset_index()


def main() -> None:
    zonas().to_csv(SAIDA / "resumo_zonas.csv", index=False)
    r, p = alocacao()
    r.to_csv(SAIDA / "resumo_alocacao.csv", index=False)
    p.to_csv(SAIDA / "resumo_pareado.csv", index=False)
    equidade().to_csv(SAIDA / "resumo_equidade.csv", index=False)
    sensibilidade().to_csv(SAIDA / "resumo_sensibilidade.csv", index=False)
    s = pd.read_csv(SAIDA / "smaa_plano.csv")
    s.groupby("familia").mean(numeric_only=True).drop(columns="semente").to_csv(SAIDA / "resumo_smaa_plano.csv")
    sv = pd.read_csv(SAIDA / "solver.csv")
    sv.agg({"tempo_s": ["max", "median"], "variaveis": ["min", "max"], "restricoes": ["min", "max"]}).to_csv(
        SAIDA / "resumo_solver.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 300)
    for nome in ("zonas", "alocacao", "pareado", "equidade", "sensibilidade", "smaa_plano", "solver"):
        print(f"\n=== {nome}")
        print(pd.read_csv(SAIDA / f"resumo_{nome}.csv").round(3).to_string(index=False))
    print("\nstatus do solver:", sv.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
