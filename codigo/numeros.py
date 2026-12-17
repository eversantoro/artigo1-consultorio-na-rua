"""Calcula os números citados na Seção 5 e na tabela suplementar a partir de resultados/*.csv.

Médias de fração de elegíveis visitados e de preço do piso usam só as instâncias com ao menos
um elegível. Os intervalos de 95% do texto são de bootstrap por geografia e saem de ic_geografia.py; ic() abaixo é bootstrap por instância, só diagnóstico.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent / "resultados"
FAM = ["sad", "gamma_neg", "gamma_0", "gamma_pos", "sp"]
RNG = np.random.default_rng(20261014)
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)


def ic(x) -> str:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    b = RNG.choice(x, size=(10_000, len(x))).mean(1)
    return f"{x.mean():.4f} [{np.quantile(b, .025):.4f}; {np.quantile(b, .975):.4f}] n={len(x)}"


def titulo(t: str) -> None:
    print(f"\n===== {t}")


j = pd.read_csv(R / "rodada4_justos.csv")
a = pd.read_csv(R / "alocacao_por_semente.csv")
v = pd.read_csv(R / "equidade_viabilidade.csv")
seg = pd.read_csv(R / "rodada4_seguranca.csv")
smaa = pd.read_csv(R / "rodada4_smaa.csv")
sens = pd.read_csv(R / "rodada4_sensibilidade.csv")
cert = pd.read_csv(R / "rodada4_certificacao.csv")
for d in (j, a, sens):
    d["frac_elegiveis_visitados"] = d["frac_elegiveis_visitados"].where(d["elegiveis"] > 0)

ID = ["familia", "semente"]
titulo("instâncias e pares")
b0 = a[(a.variacao == "base") & (a.plano == "modelo") & (a.politica == "rotina")]
print(b0.groupby("familia").agg(n=("pares", "size"), pares=("pares", "mean"), eleg=("elegiveis", "mean"),
                                 eleg_min=("elegiveis", "min"), eleg_max=("elegiveis", "max"),
                                 sem_eleg=("elegiveis", lambda s: int((s == 0).sum()))))
print("total", len(b0))

# ---------------------------------------------------------------- Tabela de planos
titulo("Tabela de planos (justos + rodízio)")
ex = j[j.plano == "exato"].set_index(ID + ["politica"])["valor"]
j["rel"] = j["valor"] / ex.reindex(pd.MultiIndex.from_frame(j[ID + ["politica"]])).to_numpy()
rod = a[(a.variacao == "base") & (a.plano == "rodizio")].copy()
rod["rel"] = rod["valor"] / ex.reindex(pd.MultiIndex.from_frame(rod[ID + ["politica"]])).to_numpy()
tab = pd.concat([j, rod.assign(plano="rodizio")])
tab = tab[tab.viavel]
cols = dict(valor=("rel", "mean"), cob=("frac_alta", "mean"), risco=("risco_medio", "mean"),
            acima=("visitas_acima", "mean"), eleg=("frac_elegiveis_visitados", "mean"), n=("rel", "size"))
print(tab.groupby(["politica", "plano"]).agg(**cols).round(3))
titulo("Tabela de planos, só SP")
print(tab[tab.familia == "sp"].groupby(["politica", "plano"]).agg(**cols).round(3))
titulo("Tabela de planos, sintéticas")
print(tab[tab.familia != "sp"].groupby(["politica", "plano"]).agg(**cols).round(3))

# ---------------------------------------------------------------- regras
titulo("índice/r igual ao exato")
for pol in ("rotina", "reforco"):
    d = j[(j.politica == pol) & (j.plano == "indice")]
    perda = 1 - d.rel
    print(pol, "iguais:", int((perda.abs() < 1e-9).sum()), "de", len(d), "| perda máx %.5f" % perda.max(),
          "| SP iguais:", int((perda[d.familia == "sp"].abs() < 1e-9).sum()))
ab = a[a.plano.isin(["indice", "modelo"]) & a.viavel]
pv = ab.pivot_table(index=ID + ["politica", "variacao"], columns="plano", values="valor")
pv["perda"] = 1 - pv.indice / pv.modelo
print("perda máx do índice por variação (experimentos.py):")
print(pv.groupby(["variacao", "politica"]).perda.max().round(5))

titulo("perdas das regras (1 - rel)")
for pol in ("rotina", "reforco"):
    for pl in ("densidade", "densidade_custo", "vulnerabilidade", "vulnerabilidade_custo"):
        d = j[(j.politica == pol) & (j.plano == pl)]
        fam = d.groupby("familia").rel.mean().map(lambda x: round(1 - x, 4)).to_dict()
        print(pol, pl, "perda", ic(1 - d.rel), "| fam", fam, "| acima %.2f" % d.visitas_acima.mean())

# ---------------------------------------------------------------- recusa x reforço
titulo("recusa x reforço (denominador: ótimo da rotina)")
rec = j[(j.politica == "rotina") & (j.plano == "indice_filtro")].set_index(ID)
ref = j[(j.politica == "reforco") & (j.plano == "exato")].set_index(ID)
r_rec, r_ref = rec.valor / rec.V0, ref.valor / ref.V0
dif = (r_ref - r_rec)
print("recusa", round(r_rec.mean(), 4), "reforço", round(r_ref.mean(), 4), "dif", ic(dif))
print(pd.DataFrame({"recusa": r_rec, "reforco": r_ref, "dif": dif}).groupby("familia").agg(
    recusa=("recusa", "mean"), reforco=("reforco", "mean"), dif=("dif", "mean"), dif_max=("dif", "max"),
    dif_min=("dif", "min")).round(4))
for f in FAM:
    print(f, "IC dif:", ic(dif.xs(f, level="familia")))
print("risco recusa %.2f acima %.2f | risco reforço %.2f acima %.2f" % (
    rec.risco_medio.mean(), rec.visitas_acima.mean(), ref.risco_medio.mean(), ref.visitas_acima.mean()))
ss = seg[seg.plano == "exato_sem_seg"]
print("w_seg=0, reforço: acima %.2f | rotina exato acima %.2f" % (
    ss.visitas_acima.mean(), j[(j.politica == "rotina") & (j.plano == "exato")].visitas_acima.mean()))
print("SP: recusa por território:", r_rec.xs("sp", level="familia").round(3).tolist())
print("SP: reforço por território:", r_ref.xs("sp", level="familia").round(3).tolist())

# ---------------------------------------------------------------- equidade
titulo("equidade")
base = a[a.variacao == "base"]
val = base.pivot_table(index=ID + ["politica"], columns="plano", values="valor")
el = base[base.plano == "modelo"].set_index(ID + ["politica"])["elegiveis"]
lin, precos = [], {}
for (fam, pol, f), d in v.groupby(["familia", "politica", "f"]):
    ok = d[d.viavel_modelo]
    pe = []
    for s in ok.semente:
        k = (fam, s, pol)
        if el[k] > 0:
            pe.append((val.loc[k, "modelo"] - val.loc[k, f"modelo_eq{f}"]) / val.loc[k, "modelo"])
    precos[(fam, pol, f)] = pe
    lin.append({"familia": fam, "politica": pol, "f": f, "viavel": round(d.viavel_modelo.mean(), 2),
                "concorda": d.viavel_formula.eq(d.viavel_modelo).mean(),
                "Bmin_med": d.B_min.median(), "Bmin_min": d.B_min.min(), "Bmin_max": d.B_min.max(),
                "PE": round(100 * np.mean(pe), 1) if pe else np.nan, "PEmax": round(100 * np.max(pe), 1) if pe else np.nan,
                "n_PE": len(pe), "n": len(d)})
print(pd.DataFrame(lin).to_string(index=False))
for pol in ("rotina", "reforco"):
    todos = sum((precos[(f, pol, 1)] for f in FAM), [])
    sint = sum((precos[(f, pol, 1)] for f in FAM if f != "sp"), [])
    print(pol, "PE f=1 todas:", ic(todos), "| sintéticas:", ic(sint), "| máx %.4f" % max(todos))
inv = v[(v.politica == "reforco") & (v.f == 1) & ~v.viavel_modelo][ID]
rr = base[(base.plano == "rodizio") & (base.politica == "reforco")].merge(inv, on=ID)
print("reforço f=1 inviáveis:", len(inv), inv.familia.value_counts().to_dict(),
      "| rodízio visita %.3f (mín %.3f) | sem visita média %.1f mediana %.0f máx %.0f" % (
          rr.frac_elegiveis_visitados.mean(), rr.frac_elegiveis_visitados.min(), rr.elegiveis_sem_visita.mean(),
          rr.elegiveis_sem_visita.median(), rr.elegiveis_sem_visita.max()))
ex0 = base[(base.plano == "modelo") & (base.politica == "rotina")]
print("plano sem piso, rotina: elegíveis visitados %.3f (sem SP %.3f)" % (
    ex0.frac_elegiveis_visitados.mean(), ex0[ex0.familia != "sp"].frac_elegiveis_visitados.mean()))
for eq in ("equipes1", "equipes3"):
    d = a[(a.variacao == eq) & (a.plano == "modelo_eq1")]
    print(eq, d.groupby("politica").viavel.agg(["sum", "size"]).to_dict("index"),
          "| SP:", d[d.familia == "sp"].groupby("politica").viavel.sum().to_dict())

# ---------------------------------------------------------------- SMAA
titulo("arrependimento (%)")
print((smaa.groupby(["familia", "politica"]).agg(medio=("arrependimento_medio", "mean"),
                                                 maximo=("arrependimento_max", "max")) * 100).round(1))

# ---------------------------------------------------------------- sensibilidade
titulo("sensibilidade: preço do piso f=1 (exato vs exato_f1), instâncias com elegíveis")
s = sens.copy()
pv = s.pivot_table(index=ID + ["variacao", "politica"], columns="plano", values="valor")
via = s[s.plano == "exato_f1"].set_index(ID + ["variacao", "politica"])
pv["eleg"] = via["elegiveis"]
pv["viavel"] = via["viavel"]
pv["pe"] = (pv.exato - pv.exato_f1) / pv.exato
print(pv[(pv.eleg > 0) & pv.viavel].groupby(["variacao", "politica"]).pe.mean().mul(100).round(1).unstack())
print(pv.groupby(["variacao", "politica"]).viavel.mean().round(2).unstack())
titulo("Tabela S3: preço (%) e viabilidade do piso f=1, só nas 120 instâncias sintéticas")
vb = v[(v.f == 1) & (v.familia != "sp")]
print("caso-base viável:", vb.groupby("politica").viavel_modelo.mean().round(2).to_dict(),
      "| PE: ver 'rotina/reforco PE f=1 ... sintéticas' acima")
ps = pv.reset_index()
ps = ps[ps.familia != "sp"]
print(pd.concat({"PE": ps[(ps.eleg > 0) & ps.viavel.astype(bool)].groupby(["variacao", "politica"]).pe.mean().mul(100).round(1).unstack(),
                 "viavel": ps.groupby(["variacao", "politica"]).viavel.mean().round(2).unstack()}, axis=1))
titulo("limiar e equipes (alocacao)")
for var in ("p3.5", "base", "p4.5", "equipes1", "equipes3"):
    d = a[a.variacao == var]
    ac = d[(d.politica == "reforco") & d.plano.isin(["densidade", "modelo"])].groupby("plano").visitas_acima.mean()
    vi = d[d.plano == "modelo_eq1"].groupby("politica").viavel.mean()
    print(var, "acima reforço:", ac.round(1).to_dict(), "| f=1 viável:", vi.round(2).to_dict())

titulo("certificação")
print(cert.groupby("familia").agg(n=("igual", "size"), mesmo_valor=("valor_milp", lambda x: True)))
c = cert.assign(dv=(cert.valor_milp - cert.valor_exato).abs())
print("maior diferença de valor MILP x exato:", c.dv.max(), "| iguais:", int(cert.igual.sum()), "de", len(cert))
