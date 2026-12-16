"""Gerador sintético de registros de população em situação de rua por turno.

Reproduz a lógica do gerador do SAD (scripts/modelo_preditivo_ia.py) com duas
diferenças deliberadas:

1. A semente de cada turno é determinística (seed + 1000 * índice do turno).
   O gerador original usava hash(turno), que o Python aleatoriza por processo.
2. Os ajustes por turno do SAD (vulnerabilidade +1 no centro de manhã;
   vulnerabilidade e periculosidade 5 no viaduto e na periferia à noite) ficam
   explícitos e podem ser desligados com cenario="neutro".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BBOX = {"min_lon": -49.15, "max_lon": -49.00, "min_lat": -22.40, "max_lat": -22.25}

LOCAIS = {
    "centro_comercial": (-49.0606, -22.3149, 4, 2),
    "praca": (-49.0700, -22.3200, 4, 3),
    "viaduto": (-49.0400, -22.3550, 5, 4),
    "periferia_norte": (-49.0950, -22.2900, 5, 4),
}

PESOS_POR_TURNO = {
    "MANHA": {"centro_comercial": 0.72, "praca": 0.12, "viaduto": 0.04, "periferia_norte": 0.12},
    "TARDE": {"centro_comercial": 0.12, "praca": 0.70, "viaduto": 0.06, "periferia_norte": 0.12},
    "NOITE": {"centro_comercial": 0.05, "praca": 0.08, "viaduto": 0.72, "periferia_norte": 0.15},
}

TURNOS = ("MANHA", "TARDE", "NOITE")
SIGMA_GRAUS = 0.0035
N_POR_TURNO = 240
NUCLEO_EXTRA = 55
CENARIOS = ("sad", "neutro")


def _epicentros(turno: str, cenario: str) -> list[tuple[float, float, float, int, int]]:
    out = []
    for chave, (lon, lat, vuln, peri) in LOCAIS.items():
        v, p = vuln, peri
        if cenario == "sad":
            if turno == "NOITE" and chave in ("viaduto", "periferia_norte"):
                v, p = 5, 5
            if turno == "MANHA" and chave == "centro_comercial":
                v = min(5, vuln + 1)
        out.append((lon, lat, PESOS_POR_TURNO[turno][chave], v, p))
    return out


def gerar_turno(turno: str, seed: int = 42, cenario: str = "sad", n: int = N_POR_TURNO) -> pd.DataFrame:
    if cenario not in CENARIOS:
        raise ValueError(f"cenario invalido: {cenario}")
    rng = np.random.default_rng(seed + 1000 * TURNOS.index(turno))
    epic = _epicentros(turno, cenario)
    pesos = np.array([e[2] for e in epic], dtype=float)
    pesos /= pesos.sum()
    escolhas = rng.choice(len(epic), size=n, p=pesos)

    lon, lat, vul, per = [], [], [], []
    for idx in escolhas:
        lon0, lat0, _, vb, pb = epic[int(idx)]
        lon.append(lon0 + rng.normal(0, SIGMA_GRAUS))
        lat.append(lat0 + rng.normal(0, SIGMA_GRAUS))
        vul.append(int(np.clip(vb + int(rng.integers(-4, 3)), 1, 5)))
        per.append(int(np.clip(rng.integers(pb - 1, pb + 2), 1, 5)))

    dom = int(np.argmax(pesos))
    lon0, lat0, _, _, pdom = epic[dom]
    for _ in range(NUCLEO_EXTRA):
        lon.append(lon0 + rng.normal(0, SIGMA_GRAUS * 0.45))
        lat.append(lat0 + rng.normal(0, SIGMA_GRAUS * 0.45))
        vul.append(int(rng.integers(3, 6)))
        per.append(int(np.clip(pdom, 1, 5)))

    df = pd.DataFrame(
        {
            "longitude": np.clip(lon, BBOX["min_lon"], BBOX["max_lon"]).round(6),
            "latitude": np.clip(lat, BBOX["min_lat"], BBOX["max_lat"]).round(6),
            "nivel_vulnerabilidade": vul,
            "nivel_periculosidade": per,
        }
    )
    df.insert(0, "turno", turno)
    df.insert(0, "id", [f"R-{turno[0]}-{seed}-{i:04d}" for i in range(len(df))])
    return df


def gerar(seed: int = 42, cenario: str = "sad") -> pd.DataFrame:
    return pd.concat([gerar_turno(t, seed, cenario) for t in TURNOS], ignore_index=True)


def gerar_estrutural(seed: int, gamma: float, n_por_turno: int = 295) -> pd.DataFrame:
    """Família estrutural: locais, pesos e perigo sorteados por instância.

    gamma controla a correlação, em cada turno, entre a concentração de um
    local e a sua periculosidade de base: -1 (onde há mais gente é mais seguro),
    0 (independentes), +1 (onde há mais gente é mais perigoso).
    """
    rng = np.random.default_rng(100_000 + seed)
    n_loc = int(rng.integers(4, 9))
    lon_l = rng.uniform(-49.13, -49.02, n_loc)
    lat_l = rng.uniform(-22.38, -22.27, n_loc)
    v_l = rng.integers(3, 6, n_loc)
    quadros = []
    for t in TURNOS:
        w = rng.dirichlet(np.full(n_loc, 0.7))
        z_w = (w - w.mean()) / (w.std() + 1e-12)
        escore = gamma * z_w + np.sqrt(1 - gamma**2) * rng.normal(size=n_loc)
        p_l = np.clip(np.rint(3 + 1.2 * escore), 1, 5).astype(int)
        loc = rng.choice(n_loc, size=n_por_turno, p=w)
        quadros.append(pd.DataFrame({
            "turno": t,
            "longitude": np.clip(lon_l[loc] + rng.normal(0, SIGMA_GRAUS, n_por_turno), BBOX["min_lon"], BBOX["max_lon"]).round(6),
            "latitude": np.clip(lat_l[loc] + rng.normal(0, SIGMA_GRAUS, n_por_turno), BBOX["min_lat"], BBOX["max_lat"]).round(6),
            "nivel_vulnerabilidade": np.clip(v_l[loc] + rng.integers(-2, 2, n_por_turno), 1, 5),
            "nivel_periculosidade": np.clip(p_l[loc] + rng.integers(-1, 2, n_por_turno), 1, 5),
        }))
    df = pd.concat(quadros, ignore_index=True)
    df.insert(0, "id", [f"E-{seed}-{i:04d}" for i in range(len(df))])
    return df
