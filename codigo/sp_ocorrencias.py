"""Extrai das planilhas SPDadosCriminais (SSP-SP) as ocorrências da capital com coordenada.

Entrada: dados_reais/ssp/SPDadosCriminais_<ano>.xlsx.
Saída: dados_reais/ssp/ocorrencias_capital_<ano>.csv (latitude, longitude, hora, período, natureza, local).
"""

from __future__ import annotations

import csv
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / "dados_reais" / "ssp"
COLUNAS = {"D": "cidade", "I": "hora", "J": "periodo", "K": "local", "O": "latitude",
           "P": "longitude", "T": "municipio", "W": "natureza"}


CELULA = re.compile(rb'<c r="([A-Z]+)\d+"(?: s="\d+")?(?: t="(\w+)")?><v>([^<]*)</v></c>')


def _linhas(fh, bloco: int = 1 << 24):
    """Lê <row>...</row> em fluxo, sem parser XML: o arquivo da SSP tem trechos corrompidos."""
    resto = b""
    while True:
        b = fh.read(bloco)
        if not b:
            return
        partes = (resto + b).split(b"</row>")
        resto = partes.pop()
        yield from partes


def extrair(ano: int) -> None:
    z = zipfile.ZipFile(PASTA / f"SPDadosCriminais_{ano}.xlsx")
    ns = "{%s}" % ET.parse(z.open("xl/workbook.xml")).getroot().tag.split("}")[0][1:]
    ss = []
    for _, el in ET.iterparse(z.open("xl/sharedStrings.xml")):
        if el.tag == ns + "si":
            ss.append("".join(t.text or "" for t in el.iter(ns + "t")))
            el.clear()
    folhas = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml", n))[1:]
    lidas = gravadas = 0
    with open(PASTA / f"ocorrencias_capital_{ano}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["latitude", "longitude", "hora", "periodo", "natureza", "local"])
        for folha in folhas:
            primeira = True
            for linha in _linhas(z.open(folha)):
                d = {}
                for letra, tipo, v in CELULA.findall(linha):
                    letra = letra.decode()
                    if letra not in COLUNAS:
                        continue
                    try:
                        d[COLUNAS[letra]] = ss[int(v)] if tipo == b"s" else v.decode()
                    except (ValueError, IndexError):
                        pass
                if primeira:
                    primeira = False
                    continue
                lidas += 1
                if d.get("municipio") != "S.PAULO":
                    continue
                try:
                    lat, lon = float(d.get("latitude", "0")), float(d.get("longitude", "0"))
                except ValueError:
                    continue
                if lat == 0 or lon == 0:
                    continue
                w.writerow([f"{lat:.6f}", f"{lon:.6f}", d.get("hora", ""), d.get("periodo", ""),
                            d.get("natureza", ""), d.get("local", "")])
                gravadas += 1
            print(f"{folha}: lidas {lidas}, gravadas {gravadas}", flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["2022"]:
        extrair(int(a))
