"""Libreria pronta: migliaia di modelli veri con licenza libera, la stessa del telefono (release «libreria-v6» su GitHub).
Sul PC stanno solo l'indice e le anteprime (16 MB, scaricati la prima volta che si cerca); ogni modello arriva quando lo si sceglie."""
from __future__ import annotations

import gzip
import json
import re
import struct
import threading
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://github.com/Wonderland-Creation/Foto3d-app/releases/download/libreria-v6/"
QUI = Path(__file__).resolve().parent
SEGNO = 0x4D334446


def _prendi(url, da=None, quanti=None, limite=120):
    r = urllib.request.Request(url, headers={"Range": f"bytes={da}-{da + quanti - 1}"} if da is not None else {})
    with urllib.request.urlopen(r, timeout=limite) as f:
        if da is not None and f.status != 206:
            raise RuntimeError("Il sito non lascia scaricare un modello per volta: riprova più tardi")
        return f.read()


def piatto(t):
    return unicodedata.normalize("NFD", t.lower()).encode("ascii", "ignore").decode()


class Libreria:
    def __init__(self, dove: Path):
        self.dove, self.lock, self.voci, self.testi = dove, threading.Lock(), None, None
        self.parole = json.loads((QUI / "pc" / "parole.json").read_text(encoding="utf-8"))

    def apri(self):
        with self.lock:
            if self.voci is None:
                self.dove.mkdir(parents=True, exist_ok=True)
                for n in ("index.json", "anteprime.bin"):
                    if not (self.dove / n).exists():
                        t = self.dove / (n + ".parte")
                        t.write_bytes(_prendi(BASE + n))
                        t.replace(self.dove / n)
                self.voci = json.loads((self.dove / "index.json").read_text(encoding="utf-8"))["items"]
                self.testi = [piatto(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", x["name"]) + " " + x.get("sub", "")) for x in self.voci]
        return self.voci

    def cerca(self, q, famiglia="", da=0, quante=48):
        voci = self.apri()
        t = " " + piatto(q) + " "
        chiavi = [w for w in re.split(r"[^a-z0-9]+", t) if len(w) > 1]
        inglese = t
        for it in sorted(self.parole, key=len, reverse=True):
            inglese = re.sub(rf"(?<![a-z]){re.escape(piatto(it))}(?![a-z])", self.parole[it], inglese)
        en = [w for w in re.split(r"[^a-z0-9]+", inglese) if len(w) > 1 and w not in ("of", "di", "da", "con", "the", "with")]
        trovate = []
        for n, (x, s) in enumerate(zip(self.voci, self.testi)):
            if famiglia and x.get("family") != famiglia:
                continue
            voto = 0
            for gruppo in (en, chiavi) if en != chiavi else (en,):
                # parola intera meglio di un pezzo di parola: «hat» non è «Hatsune»; il plurale vale quanto il singolare
                v = sum(2 if re.search(rf"(?<![a-z]){re.escape(w.rstrip('s') or w)}(e?s)?(?![a-z])", s) else 1 if len(w) > 4 and w in s else 0 for w in gruppo)
                voto = max(voto, v / (2 * len(gruppo)) if gruppo else 1)
            if voto >= .5:
                trovate.append((-voto, len(s), n))
        if q.strip():
            trovate.sort()
        return {"totale": len(trovate), "voci": [self.voce(n) for _, _, n in trovate[da:da + quante]]}

    def voce(self, n):
        x = self.apri()[n]
        return {"n": n, "nome": x["name"], "famiglia": x.get("family", ""), "licenza": x.get("license", ""), "autore": x.get("author", ""),
                "pagina": x.get("url", ""), "mm": x.get("size"), "triangoli": x.get("tri")}

    def anteprima(self, n):
        x = self.apri()[n]
        if x.get("tb", 0) <= 0:
            return None
        with (self.dove / "anteprime.bin").open("rb") as f:
            f.seek(x["to"])
            return f.read(x["tb"])

    def modello(self, n) -> Path:
        """Il modello nel formato dell'app: segno, vertici, triangoli, colori sì/no, poi i dati. Scaricato una volta sola."""
        x, p = self.apri()[n], self.dove / f"{n}.bin"
        if not p.exists():
            b = gzip.decompress(_prendi(BASE + f"modelli_{x.get('m', 0)}.bin", x["o"], x["b"]))
            leggi(b)
            p.with_suffix(".parte").write_bytes(b)
            p.with_suffix(".parte").replace(p)
        return p


def leggi(b: bytes):
    """Un modello nel formato dell'app → (vertici, triangoli, colori o None)."""
    if len(b) < 16 or struct.unpack_from("<i", b)[0] != SEGNO:
        raise RuntimeError("Il modello è arrivato rovinato: riprova")
    nv, nt, c = struct.unpack_from("<3i", b, 4)
    if nv <= 0 or nt <= 0 or len(b) < 16 + nv * 12 + nt * 12 + (nv * 12 if c == 1 else 0):
        raise RuntimeError("Il modello è arrivato rovinato: riprova")
    v = np.frombuffer(b, "<f4", nv * 3, 16).reshape(-1, 3)
    t = np.frombuffer(b, "<i4", nt * 3, 16 + nv * 12).reshape(-1, 3)
    return v, t, np.frombuffer(b, "<f4", nv * 3, 16 + nv * 12 + nt * 12).reshape(-1, 3) if c == 1 else None


def installa(app, dove: Path):
    from fastapi import HTTPException
    from fastapi.responses import FileResponse, Response
    lib = Libreria(dove)

    def prova(f, *a):
        try:
            return f(*a)
        except IndexError:
            raise HTTPException(404, "Modello non trovato nella libreria")
        except (OSError, EOFError) as e:
            raise HTTPException(502, f"La libreria non risponde: serve internet ({str(e)[:90]})")
        except Exception as e:
            raise HTTPException(400, str(e) or e.__class__.__name__)

    @app.get("/api/libreria")
    def cerca(q: str = "", famiglia: str = "", da: int = 0):
        return prova(lib.cerca, q[:120], famiglia, max(0, da))

    @app.get("/api/libreria/{n}/anteprima")
    def anteprima(n: int):
        b = prova(lib.anteprima, abs(n))
        if not b:
            raise HTTPException(404, "Senza anteprima")
        return Response(b, media_type="image/png" if b[:4] == b"\x89PNG" else "image/jpeg")

    @app.get("/api/libreria/{n}/modello.bin")
    def modello(n: int):
        return FileResponse(prova(lib.modello, abs(n)), media_type="application/octet-stream")
    return lib
