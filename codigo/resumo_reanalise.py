"""Resume resultados/reanalise_*.csv em resultados/reanalise_numeros.txt."""
import glob
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parent.parent / "resultados"
L = lambda k: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / f"reanalise_{k}_*.csv")))])
linhas = []
p = linhas.append

c = L("certificacao")
c["dif"] = (c.valor_milp - c.valor_exato).abs() / c.valor_milp
p("===== certificação: algoritmo exato x programa inteiro")
p(f"casos {len(c)} | viabilidade igual {(c.viavel_exato == c.viavel_milp).sum()} | viáveis {c.dif.notna().sum()} | maior diferença relativa {c.dif.max():.2e}")
p(c.groupby(["reforco", "f"]).agg(n=("dif", "size"), viaveis=("viavel_milp", "sum"), max_dif=("dif", "max")).to_string())

d = L("duplas")
p("\n===== limite de duplas H*floor(E/kappa), protocolo reforçado")
for eq in (1, 3):
    for lim in ("sem_limite", "com_limite"):
        s = d[(d.equipes == eq) & (d.limite == lim)]
        ex = s[s.plano == "exato"].set_index(["familia", "semente"])
        f1 = s[s.plano == "exato_f1"].set_index(["familia", "semente"])
        ind = s[s.plano == "indice"].set_index(["familia", "semente"])
        den = s[s.plano == "densidade"]
        sint = ex.index.get_level_values(0) != "sp"
        p(f"E={eq} {lim}: f=1 viável {int(f1.viavel.sum())}/141 (sintéticas {int(f1.viavel[sint].sum())}/120) | "
          f"perda máx. do índice/r {(1 - ind.valor / ex.valor).max():.5f} | visitas acima (modelo) {ex.visitas_acima.mean():.2f} | "
          f"máx. visitas reforçadas {ex.visitas_acima.max():.0f} | visitas acima (densidade) {den.visitas_acima.mean():.2f}")
        p("   viável por família: " + str(f1.groupby(level=0).viavel.mean().round(2).to_dict()))

s = L("saturante")
ex = s[s.plano == "exato"][["familia", "semente", "politica", "valor"]].rename(columns={"valor": "V0"})
s = s.merge(ex, on=["familia", "semente", "politica"])
s["rel"] = s.valor / s.V0
p("\n===== retorno saturante: tabela de planos (médias; Eleg. só instâncias com elegível)")
s["eleg_ok"] = s.elegiveis > 0
t = s.groupby(["politica", "plano"]).agg(valor=("rel", "mean"), cob=("frac_alta", "mean"), risco=("risco_medio", "mean"),
                                         acima=("visitas_acima", "mean"), n=("rel", "count"))
t["eleg"] = s[s.eleg_ok].groupby(["politica", "plano"]).frac_elegiveis_visitados.mean()
p(t.round(3).to_string())
for pol in ("rotina", "reforco"):
    q = s[(s.politica == pol) & (s.plano == "indice")]
    p(f"{pol}: índice/r igual ao ótimo em {(q.rel > 1 - 1e-9).sum()} de {len(q)}; perda máx. {(1 - q.rel).max():.4f}")
    for pl in ("densidade", "densidade_custo", "vulnerabilidade", "vulnerabilidade_custo"):
        q = s[(s.politica == pol) & (s.plano == pl)]
        p(f"   {pl}: perda {1 - q.rel.mean():.4f} | por família {(1 - q.groupby('familia').rel.mean()).round(3).to_dict()}")
f1 = s[(s.plano == "exato_f1") & s.viavel.astype(bool) & s.eleg_ok].assign(pe=lambda v: 1 - v.rel)
p("preço do piso f=1 (todas): " + str(f1.groupby("politica").pe.mean().round(4).to_dict()))
p("preço do piso f=1 (sintéticas): " + str(f1[f1.familia != "sp"].groupby("politica").pe.mean().round(4).to_dict()))
p("   por família: " + str(f1.groupby(["politica", "familia"]).pe.mean().round(3).to_dict()))
rr = s[s.plano == "exato"].pivot_table(index=["familia", "semente"], columns="politica", values="valor")
fl = s[(s.plano == "indice_filtro") & (s.politica == "rotina")].set_index(["familia", "semente"]).valor
p("ganho do reforço sobre a recusa (ótimo da rotina no denominador): " + str(((rr.reforco - fl) / rr.rotina).groupby(level=0).mean().round(3).to_dict()))
sp_r, sp_f = rr.loc["sp"], fl.loc["sp"]
p(f"São Paulo, centro (11 primeiros): recusa {(sp_f / sp_r.rotina).iloc[:11].mean():.3f} | reforço {(sp_r.reforco / sp_r.rotina).iloc[:11].mean():.3f}")

x = L("cruzada")
x["dens_vence"] = x.dens_sob_sat > x.theta_sob_sat + 1e-12
p("\n===== plano ótimo do artigo (theta) avaliado pelo valor saturante")
p(x.groupby(["reforco", "familia"]).agg(plano_theta=("theta_sob_sat", "mean"), minimo=("theta_sob_sat", "min"),
                                        densidade=("dens_sob_sat", "mean"), densidade_vence=("dens_vence", "sum"),
                                        n=("dens_vence", "size")).round(3).to_string())
p(x.groupby("reforco").agg(plano_theta=("theta_sob_sat", "mean"), densidade=("dens_sob_sat", "mean"),
                           densidade_vence=("dens_vence", "sum")).round(3).to_string())
(R / "reanalise_numeros.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")
print("\n".join(linhas))
