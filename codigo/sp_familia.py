"""Família São Paulo: territórios de equipe recortados do censo de rua de 2021.

A cidade é dividida em territórios disjuntos de 885 pessoas (295 por turno, a escala das
famílias sintéticas). Cada território começa no ponto com mais vizinhos num raio de 1 km
entre as pessoas ainda livres e reúne as 885 mais próximas dele.

O censo não registra o turno: cada pessoa vai a um turno ao acaso. Vulnerabilidade: 5 com
criança junto (acompanhada ou sozinha no ponto), 2 sem. Periculosidade: quintil, entre os
pares célula × turno ocupados da cidade, das ocorrências violentas de 2022 na célula de
500 m e no turno, por hora do turno (a noite vai das 18h às 6h); empates ficam no mesmo nível.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import modelo as m

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados_reais"
TAMANHO = 885
RAIO_M = 1000.0
TURNOS = m.TURNOS
VIOLENTOS = ("ROUBO", "LESÃO CORPORAL DOLOSA", "LESÃO CORPORAL SEGUIDA DE MORTE", "HOMICÍDIO DOLOSO",
             "TENTATIVA DE HOMIC", "LATROCÍNIO")
HORAS = {"MANHA": 6.0, "TARDE": 6.0, "NOITE": 12.0}


def _xy(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    return m._TRANSF.transform(np.asarray(lon, float), np.asarray(lat, float))


def _celula(x, y, lado: float = 500.0) -> np.ndarray:
    return (np.floor(np.asarray(x) / lado).astype(int).astype(str) + "_"
            + np.floor(np.asarray(y) / lado).astype(int).astype(str))


@lru_cache(maxsize=1)
def pessoas() -> pd.DataFrame:
    df = pd.read_csv(DADOS / "censo_rua_sp_2021_rua.csv")
    df["x_m"], df["y_m"] = _xy(df["longitude"], df["latitude"])
    return df


@lru_cache(maxsize=1)
def territorios() -> pd.Series:
    """Rótulo de território por pessoa (-1 para quem sobra)."""
    df = pessoas()
    xy = df[["x_m", "y_m"]].to_numpy()
    rot = np.full(len(df), -1)
    livre = np.ones(len(df), bool)
    k = 0
    while livre.sum() >= TAMANHO:
        idx = np.where(livre)[0]
        arv = cKDTree(xy[idx])
        viz = np.array([len(v) for v in arv.query_ball_point(xy[idx], RAIO_M)])
        centro = xy[idx[int(np.argmax(viz))]]
        _, perto = arv.query(centro, k=TAMANHO)
        rot[idx[perto]] = k
        livre[idx[perto]] = False
        k += 1
    return pd.Series(rot, index=df.index)


def _turno(hora: pd.Series, periodo: pd.Series) -> pd.Series:
    h = pd.to_numeric(hora, errors="coerce") * 24
    t = pd.Series(np.where(h < 6, "NOITE", np.where(h < 12, "MANHA", np.where(h < 18, "TARDE", "NOITE"))),
                  index=hora.index).where(h.notna())
    per = periodo.fillna("").str.upper()
    alt = np.select([per.str.contains("MANH"), per.str.contains("TARDE"),
                     per.str.contains("NOITE") | per.str.contains("MADRUGADA")],
                    ["MANHA", "TARDE", "NOITE"], default=None)
    return t.fillna(pd.Series(alt, index=hora.index))


CONTRA_PESSOA = ("LESÃO CORPORAL DOLOSA", "LESÃO CORPORAL SEGUIDA DE MORTE", "HOMICÍDIO DOLOSO",
                 "TENTATIVA DE HOMIC", "LATROCÍNIO")
MEDIDAS = {"violentos": VIOLENTOS, "pessoa": CONTRA_PESSOA}


@lru_cache(maxsize=4)
def taxa(medida: str = "violentos") -> pd.Series:
    """Ocorrências por hora do turno, por chave 'turno|célula', nas células ocupadas da cidade."""
    oc = pd.read_csv(DADOS / "ssp" / "ocorrencias_capital_2022.csv")
    oc = oc[oc["natureza"].fillna("").str.upper().str.startswith(MEDIDAS[medida])]
    oc["turno"] = _turno(oc["hora"], oc["periodo"])
    oc = oc.dropna(subset=["turno"])
    x, y = _xy(oc["longitude"], oc["latitude"])
    cont = (oc["turno"] + "|" + _celula(x, y)).value_counts()
    p = pessoas()
    celulas = pd.Index(_celula(p["x_m"], p["y_m"])).unique()
    chaves = pd.Index([f"{t}|{c}" for t in TURNOS for c in celulas])
    return cont.reindex(chaves, fill_value=0) / chaves.str.split("|").str[0].map(HORAS).to_numpy()


def nivel(t: pd.Series) -> pd.Series:
    """1 + piso(5 x fração de pares com taxa estritamente menor): empates ficam no mesmo nível."""
    abaixo = (t.rank(method="min") - 1) / len(t)
    return (1 + np.floor(5 * abaixo)).clip(1, 5).astype(int)


@lru_cache(maxsize=4)
def perigo(medida: str = "violentos") -> pd.Series:
    """Nível 1 a 5 por chave 'turno|célula', relativo às células ocupadas da cidade."""
    return nivel(taxa(medida))


def gerar_sp(seed: int, medida: str = "violentos", escala: str = "cidade", sorteio: int = 0) -> pd.DataFrame:
    """Território seed - 42 (sementes 42, 43, ...); turnos sorteados com a semente.

    escala="territorio" põe o limiar no quintil do próprio território; sorteio > 0 refaz o
    sorteio dos turnos.
    """
    k = seed - 42
    rot = territorios()
    if k < 0 or k > rot.max():
        raise ValueError(f"território inexistente: {k}")
    df = pessoas()[rot == k]
    rng = np.random.default_rng(300_000 + seed + 1_000_000 * sorteio)
    turno = np.array(TURNOS)[rng.permutation(np.arange(len(df)) % 3)]
    cel = _celula(df["x_m"], df["y_m"])
    if escala == "cidade":
        niv = perigo(medida)
    else:
        proprias = pd.Index([f"{t}|{c}" for t in TURNOS for c in pd.unique(cel)])
        niv = nivel(taxa(medida).reindex(proprias))
    out = pd.DataFrame({
        "id": [f"SP-{k}-{i}" for i in df["id"]],
        "turno": turno,
        "longitude": df["longitude"].to_numpy(),
        "latitude": df["latitude"].to_numpy(),
        "nivel_vulnerabilidade": np.where(df["crianca_junto"].to_numpy(), 5, 2),
        "nivel_periculosidade": niv.reindex(pd.Index(turno) + "|" + cel).to_numpy(),
    })
    return out


def n_territorios() -> int:
    return int(territorios().max()) + 1


if __name__ == "__main__":
    p, rot = pessoas(), territorios()
    print("territórios:", n_territorios(), "| sobram:", int((rot == -1).sum()))
    for k in range(n_territorios()):
        d = p[rot == k]
        cel = pd.Series(_celula(d["x_m"], d["y_m"])).value_counts()
        ext = np.hypot(d["x_m"] - d["x_m"].median(), d["y_m"] - d["y_m"].median()).quantile(0.9) / 1000
        print(f"{k:2d} {d['subprefeitura'].mode()[0][:22]:22s} células={len(cel):3d} maior={cel.iloc[0]:4d} "
              f"raio90={ext:5.1f} km criança={d['crianca_junto'].mean():.0%}")
