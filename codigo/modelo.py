"""Índice territorial, zonas, aceitabilidade de pesos e alocação de turnos de equipe."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KernelDensity

EPSG_UTM = "EPSG:31982"
_TRANSF = Transformer.from_crs("EPSG:4326", EPSG_UTM, always_xy=True)
RI_SAATY = {3: 0.58}
ALTA_VULNERABILIDADE = 4
TURNOS = ("MANHA", "TARDE", "NOITE")
EPS_DESEMPATE = 1e-4


def pesos_ahp(a12: float, a13: float, a23: float) -> tuple[np.ndarray, float]:
    a = np.array([[1, a12, a13], [1 / a12, 1, a23], [1 / a13, 1 / a23, 1]], dtype=float)
    val, vec = np.linalg.eig(a)
    k = int(np.argmax(val.real))
    w = np.abs(vec[:, k].real)
    w /= w.sum()
    ci = (val[k].real - 3) / 2
    return w, max(0.0, ci / RI_SAATY[3])


JULGAMENTOS = {
    "referencia": (2, 2, 1),
    "iguais": (1, 1, 1),
    "densidade_forte": (4, 4, 1),
    "vulnerabilidade_frente": (1 / 3, 1, 2),
    "seguranca_frente": (1, 1 / 3, 1 / 2),
}
W_REF = pesos_ahp(*JULGAMENTOS["referencia"])[0]
W_SEG = pesos_ahp(*JULGAMENTOS["seguranca_frente"])[0]


# --------------------------------------------------------------------------- critérios

def criterios(df: pd.DataFrame, banda_m: float = 400.0) -> pd.DataFrame:
    """D é a densidade absoluta (pessoas/km²) dividida pelo máximo dos três turnos."""
    x, y = _TRANSF.transform(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    out = df.copy()
    out["x_m"], out["y_m"] = x, y
    dens = np.zeros(len(df))
    for t in out["turno"].unique():
        sel = (out["turno"] == t).to_numpy()
        xy = np.column_stack([x[sel], y[sel]])
        kde = KernelDensity(bandwidth=banda_m, kernel="gaussian").fit(xy)
        dens[sel] = np.exp(kde.score_samples(xy)) * sel.sum() * 1e6
    out["dens_km2"] = dens
    out["D"] = dens / dens.max()
    out["V"] = (out["nivel_vulnerabilidade"] - 1) / 4
    out["Seg"] = (5 - out["nivel_periculosidade"]) / 4
    return out


def indice(df: pd.DataFrame, w: np.ndarray) -> np.ndarray:
    return w[0] * df["D"].to_numpy() + w[1] * df["V"].to_numpy() + w[2] * df["Seg"].to_numpy()


# --------------------------------------------------------------------------- zonas (P1)

def zonear(df: pd.DataFrame, seed: int, ks=range(2, 7)) -> tuple[np.ndarray, int, dict]:
    xy = df[["x_m", "y_m"]].to_numpy()
    sil, melhor = {}, None
    for k in ks:
        lab = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(xy)
        sil[k] = float(silhouette_score(xy, lab))
        if melhor is None or sil[k] > sil[melhor[0]]:
            melhor = (k, lab)
    return melhor[1], melhor[0], sil


def resumo_zonas(df: pd.DataFrame, rotulos: np.ndarray, capacidade: int = 12) -> pd.DataFrame:
    d = df.assign(zona=rotulos, alta=(df["nivel_vulnerabilidade"] >= ALTA_VULNERABILIDADE))
    g = d.groupby("zona").agg(
        n=("D", "size"), N_alta=("alta", "sum"), D_med=("D", "mean"), V_med=("V", "mean"),
        Seg_med=("Seg", "mean"), p_med=("nivel_periculosidade", "mean"))
    g["rend_V"] = np.minimum(g["n"], capacidade) / capacidade
    return g.sort_values("n", ascending=False).reset_index()


def aceitabilidade(z: pd.DataFrame, n_amostras: int, rng: np.random.Generator) -> dict:
    """SMAA-2 com critérios determinísticos: aceitabilidade de posição e pesos centrais."""
    w = rng.dirichlet(np.ones(3), size=n_amostras)
    crit = z[["D_med", "V_med", "Seg_med"]].to_numpy()
    media = w @ crit.T
    agregados = {
        "media": media,
        "soma": media * z["n"].to_numpy()[None, :],
        "rendimento": media * z["rend_V"].to_numpy()[None, :],
    }
    k = len(z)
    out = {"pesos": w}
    for nome, m in agregados.items():
        ordem = np.argsort(-m, axis=1)
        pos = np.zeros((k, k))
        for r in range(k):
            pos[:, r] = np.bincount(ordem[:, r], minlength=k) / n_amostras
        vencedor = ordem[:, 0]
        centrais = np.array([w[vencedor == i].mean(0) if (vencedor == i).any() else np.full(3, np.nan) for i in range(k)])
        out[nome] = {"posicao": pos, "b1": pos[:, 0], "centrais": centrais, "vencedor": vencedor}
    return out


# --------------------------------------------------------------------------- microterritórios

@dataclass(frozen=True)
class Operacao:
    dias: int = 20
    equipes: int = 2
    capacidade: int = 12
    decaimento: float = 0.7
    max_visitas: int = 8
    limiar_p: float = 4.0
    custo_reforco: int = 2
    lado_m: float = 500.0
    n_min_elegivel: int = 5

    @property
    def turnos_equipe(self) -> int:
        return self.equipes * self.dias

    def teto_turno(self, t: str) -> int:
        return self.dias if t == "NOITE" else self.equipes * self.dias


def microterritorios(crit: pd.DataFrame, op: Operacao) -> tuple[pd.DataFrame, pd.Series]:
    cel = (np.floor(crit["x_m"] / op.lado_m).astype(int).astype(str) + "_"
           + np.floor(crit["y_m"] / op.lado_m).astype(int).astype(str))
    d = crit.assign(celula=cel, alta=crit["nivel_vulnerabilidade"] >= ALTA_VULNERABILIDADE)
    chave = d["turno"] + "|" + d["celula"]
    g = d.groupby(chave).agg(turno=("turno", "first"), n=("D", "size"), N_alta=("alta", "sum"),
                            p_med=("nivel_periculosidade", "mean"))
    g = g[g["n"] >= 2]
    return g.reset_index(names="par"), chave


def rendimento(crit: pd.DataFrame, chave: pd.Series, pares: pd.DataFrame, w: np.ndarray, c: int) -> np.ndarray:
    """Soma do índice das c pessoas de maior índice do par: o que uma visita pode encontrar."""
    s = pd.Series(indice(crit, w), index=crit.index)
    topo = s.groupby(chave.values).apply(lambda v: np.sort(v.to_numpy())[::-1][:c].sum())
    return topo.reindex(pares["par"]).to_numpy()


def custos(pares: pd.DataFrame, op: Operacao, reforco: bool) -> np.ndarray:
    if not reforco:
        return np.ones(len(pares))
    return np.where(pares["p_med"].to_numpy() > op.limiar_p, op.custo_reforco, 1).astype(float)


def elegiveis(pares: pd.DataFrame, op: Operacao) -> np.ndarray:
    return pares["N_alta"].to_numpy() >= op.n_min_elegivel


def viabilidade_equidade(pares: pd.DataFrame, op: Operacao, reforco: bool, f: int) -> tuple[bool, int]:
    """Condição fechada: as visitas mínimas cabem no orçamento e no teto de cada turno."""
    r, e = custos(pares, op, reforco), elegiveis(pares, op)
    b_min = int(f * r[e].sum())
    por_turno = all(f * r[e & (pares["turno"] == t).to_numpy()].sum() <= op.teto_turno(t) for t in TURNOS)
    return (b_min <= op.turnos_equipe) and por_turno and f <= op.max_visitas, b_min


def alocar_milp(pares: pd.DataFrame, g: np.ndarray, op: Operacao, reforco: bool = False,
                f_min: int = 0, registro: list | None = None) -> np.ndarray | None:
    """Maximiza o valor com retornos decrescentes de revisita.

    z_jk = 1 se o par j recebe ao menos k visitas; o valor da k-ésima visita é
    decaimento^(k-1) * g_j.
    """
    m, K = len(pares), op.max_visitas
    n_var = m * K
    th = op.decaimento ** np.arange(K)
    pm = pares["p_med"].to_numpy(float)
    r = custos(pares, op, reforco)
    c = -(np.outer(g, th) - EPS_DESEMPATE * pm[:, None]).ravel()

    linhas = []
    A = lil_matrix((m * (K - 1) + len(TURNOS) + 1, n_var))
    lo, hi = [], []
    i = 0
    for j in range(m):
        for k in range(1, K):
            A[i, j * K + k] = 1
            A[i, j * K + k - 1] = -1
            lo.append(-np.inf); hi.append(0); i += 1
    for t in TURNOS:
        sel = np.where((pares["turno"] == t).to_numpy())[0]
        for j in sel:
            A[i, j * K:(j + 1) * K] = r[j]
        lo.append(-np.inf); hi.append(op.teto_turno(t)); i += 1
    for j in range(m):
        A[i, j * K:(j + 1) * K] = r[j]
    lo.append(-np.inf); hi.append(op.turnos_equipe)

    lb = np.zeros((m, K))
    if f_min > 0:
        lb[elegiveis(pares, op), :f_min] = 1
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(n_var),
               bounds=Bounds(lb.ravel(), np.ones(n_var)), options={"time_limit": 60})
    if registro is not None:
        registro.append({"status": int(res.status), "tempo_s": time.perf_counter() - t0, "variaveis": n_var,
                         "restricoes": A.shape[0], "gap": getattr(res, "mip_gap", np.nan),
                         "reforco": reforco, "f_min": f_min})
    if res.status != 0:
        return None
    return np.rint(res.x.reshape(m, K)).sum(1).astype(int)


def alocar_regra(pares: pd.DataFrame, prioridade: np.ndarray, op: Operacao, reforco: bool = False,
                 rodizio: bool = False, g: np.ndarray | None = None,
                 rng: np.random.Generator | None = None, por_custo: bool = False,
                 desempate: bool = False) -> np.ndarray:
    """Envio guloso com retorno decrescente.

    Com por_custo, a prioridade é dividida pelo custo da visita. Com desempate, o
    escore usa o mesmo termo -eps * p_barra do programa inteiro.
    """
    m = len(pares)
    x = np.zeros(m, dtype=int)
    r = custos(pares, op, reforco)
    p = pares["p_med"].to_numpy(float)
    base = prioridade.astype(float).copy()
    g_ord = None if g is None else g.astype(float).copy()
    if por_custo:
        base = base / r
        g_ord = None if g_ord is None else g_ord / r
    turno = pares["turno"].to_numpy()
    uso = {t: 0.0 for t in TURNOS}
    orc = float(op.turnos_equipe)
    permitido = np.isfinite(base)

    def cabe(j: int) -> bool:
        return permitido[j] and x[j] < op.max_visitas and r[j] <= orc and uso[turno[j]] + r[j] <= op.teto_turno(turno[j])

    def visitar(j: int) -> None:
        nonlocal orc
        x[j] += 1; orc -= r[j]; uso[turno[j]] += r[j]

    if rodizio:
        e = elegiveis(pares, op)
        ordem = np.argsort(-(g_ord if g_ord is not None else base))
        for j in ordem:
            if e[j] and cabe(j):
                visitar(j)
    while True:
        viaveis = [j for j in range(m) if cabe(j)]
        if not viaveis:
            break
        if rng is not None:
            j = int(rng.choice(viaveis))
        else:
            xv = x[viaveis]
            sc = base[viaveis] * op.decaimento ** xv
            if desempate:
                sc = sc - EPS_DESEMPATE * p[viaveis]
            j = viaveis[int(np.argmax(sc))]
        visitar(j)
    return x


def _guloso_residual(pares: pd.DataFrame, g: np.ndarray, op: Operacao, x: np.ndarray,
                     r: np.ndarray, uso: dict, orc: float) -> np.ndarray:
    p = pares["p_med"].to_numpy(float)
    turno = pares["turno"].to_numpy()
    x = x.copy()
    while True:
        viaveis = [j for j in range(len(g))
                   if x[j] < op.max_visitas and r[j] <= orc and uso[turno[j]] + r[j] <= op.teto_turno(turno[j])]
        if not viaveis:
            return x
        sc = np.array([op.decaimento ** x[j] * g[j] - EPS_DESEMPATE * p[j] for j in viaveis])
        j = viaveis[int(np.argmax(sc))]
        x[j] += 1
        orc -= r[j]
        uso[turno[j]] += r[j]


def _slots(idx: np.ndarray, g: np.ndarray, p: np.ndarray, x0: np.ndarray, op: Operacao) -> list[tuple[float, int]]:
    out = []
    for j in idx:
        for k in range(int(x0[j]), op.max_visitas):
            out.append((op.decaimento ** k * g[j] - EPS_DESEMPATE * p[j], int(j)))
    out.sort(key=lambda t: t[0], reverse=True)
    return out


def alocar_exato(pares: pd.DataFrame, g: np.ndarray, op: Operacao, reforco: bool = False,
                 f_min: int = 0) -> np.ndarray | None:
    """Ótimo exato. Na rotina, o guloso. No reforço, enumeração dos orçamentos de custo 2 por turno.

    Com r_j em {1, kappa}, cada classe (turno, custo) é uma mochila côncava. Fixado o número de
    visitas de custo kappa em cada turno, o restante é um polimatroide de custo unitário.
    """
    if f_min and not viabilidade_equidade(pares, op, reforco, f_min)[0]:
        return None
    if not reforco or op.custo_reforco == 1:
        if f_min == 0:
            return alocar_regra(pares, g, op, reforco=False, desempate=True)
        x = np.zeros(len(pares), dtype=int)
        e = elegiveis(pares, op)
        r = np.ones(len(pares))
        turno = pares["turno"].to_numpy()
        uso = {t: 0.0 for t in TURNOS}
        orc = float(op.turnos_equipe)
        for j in np.argsort(-g):
            if not e[j]:
                continue
            for _ in range(f_min):
                if x[j] >= op.max_visitas or r[j] > orc or uso[turno[j]] + 1 > op.teto_turno(turno[j]):
                    return None
                x[j] += 1
                orc -= 1
                uso[turno[j]] += 1
        # capacidade residual: guloso com as visitas já feitas
        return _guloso_residual(pares, g, op, x, np.ones(len(pares)), uso, orc)
    m = len(pares)
    r = custos(pares, op, True)
    p = pares["p_med"].to_numpy(float)
    turno = pares["turno"].to_numpy()
    x0 = np.zeros(m, dtype=int)
    if f_min:
        x0[elegiveis(pares, op)] = f_min
    gasto = float((r * x0).sum())
    uso0 = {t: float((r * x0)[turno == t].sum()) for t in TURNOS}
    if gasto > op.turnos_equipe + 1e-9:
        return None
    kappa = float(op.custo_reforco)
    pref, cel2 = [], []
    for t in TURNOS:
        slots = _slots(np.where((turno == t) & (r > 1))[0], g, p, x0, op)
        vals = np.array([v for v, _ in slots], dtype=float)
        pref.append(np.concatenate([[0.0], np.cumsum(vals)]))
        cel2.append(np.array([j for _, j in slots], dtype=int))
    unit = _slots(np.where(np.isclose(r, 1))[0], g, p, x0, op)
    uj = np.array([j for _, j in unit], dtype=int)
    uv = np.array([v for v, _ in unit], dtype=float)
    ut = np.array([TURNOS.index(turno[j]) for j in uj], dtype=int)
    base_obj = valor(g, x0, op) - EPS_DESEMPATE * float((p * x0).sum())
    lim = [int((op.teto_turno(t) - uso0[t]) // kappa) for t in TURNOS]
    lim = [min(lim[i], len(cel2[i])) for i in range(3)]
    orc0 = float(op.turnos_equipe) - gasto
    cap0 = [float(op.teto_turno(t) - uso0[t]) for t in TURNOS]
    melhor_n, melhor_obj = (0, 0, 0), -np.inf
    for n0 in range(lim[0] + 1):
        for n1 in range(lim[1] + 1):
            resto = orc0 - kappa * (n0 + n1)
            if resto < -1e-9:
                break
            n2_max = min(lim[2], int(resto // kappa))
            p0, p1 = pref[0][n0], pref[1][n1]
            for n2 in range(n2_max + 1):
                budget = resto - kappa * n2
                caps = [cap0[0] - kappa * n0, cap0[1] - kappa * n1, cap0[2] - kappa * n2]
                extra = p0 + p1 + pref[2][n2]
                for k in range(len(uj)):
                    t = ut[k]
                    if caps[t] >= 1.0 and budget >= 1.0:
                        caps[t] -= 1.0
                        budget -= 1.0
                        extra += uv[k]
                        if budget < 1.0:
                            break
                obj = base_obj + extra
                if obj > melhor_obj:
                    melhor_obj = obj
                    melhor_n = (n0, n1, n2)
    x = x0.copy()
    for i, n in enumerate(melhor_n):
        for j in cel2[i][:n]:
            x[j] += 1
    budget = orc0 - kappa * sum(melhor_n)
    caps = [cap0[i] - kappa * melhor_n[i] for i in range(3)]
    for k in range(len(uj)):
        t = int(ut[k])
        if caps[t] >= 1.0 and budget >= 1.0:
            caps[t] -= 1.0
            budget -= 1.0
            x[uj[k]] += 1
    return x


def valor(g: np.ndarray, x: np.ndarray, op: Operacao) -> float:
    return float(sum(g[j] * (1 - op.decaimento ** x[j]) / (1 - op.decaimento) for j in range(len(g))))


def avaliar(pares: pd.DataFrame, x: np.ndarray, g_ref: np.ndarray, op: Operacao) -> dict[str, float]:
    N = pares["N_alta"].to_numpy(float)
    pm = pares["p_med"].to_numpy(float)
    e = elegiveis(pares, op)
    vis = x.sum()
    return {
        "valor": valor(g_ref, x, op),
        "alcancados_alta": float(np.minimum(N, op.capacidade * x).sum()),
        "frac_alta": float(np.minimum(N, op.capacidade * x).sum() / N.sum()),
        "risco_medio": float((pm * x).sum() / vis) if vis else float("nan"),
        "visitas_acima": float(x[pm > op.limiar_p].sum()),
        "elegiveis": float(e.sum()),
        "elegiveis_sem_visita": float((e & (x == 0)).sum()),
        "frac_elegiveis_visitados": float((e & (x > 0)).sum() / max(e.sum(), 1)),
        "visitas": float(vis),
        "pares": float(len(pares)),
    }


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    A, B = a > 0, b > 0
    uni = (A | B).sum()
    return float((A & B).sum() / uni) if uni else 1.0


def com_limiar(op: Operacao, p: float) -> Operacao:
    return replace(op, limiar_p=p)
