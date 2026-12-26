"""Quello che serve alla rifinitura completa di TripoSG (pc/rifinisci.py) e che non sta nel repo: Java e la rete delle normali.
Si scaricano da soli la prima volta, controllati con la loro impronta, in strumenti/. Chi li ha già può indicarli in config.json
("java", "normali"). Se qualcosa manca il motore lavora lo stesso, con la superficie semplice e un avviso."""
import hashlib
import os
import shutil
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOVE = Path(os.environ.get("FOTO3D_STRUMENTI", ROOT / "strumenti"))
JRE = ("https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.17%2B10/OpenJDK17U-jre_x64_windows_hotspot_17.0.17_10.zip",
       "bd17db1cc08b3a8a98cedc7b8b8a203f683793be65a9ffbe4ceaacde71fc2b6b")
NORMALI = ("https://github.com/Wonderland-Creation/Foto3d-app/releases/download/aiuti-v1/moge2_vitb_normal.onnx",
           "bb6a6dbd5b93202929d560c1094b7e290e9001cc1cfd98b4bb0d1769b8cff51b")
_uno = threading.Lock()


def scarica(url, sha, dove: Path, nome, dillo):
    """Riprende da dove era rimasto; il file prende il suo nome solo se l'impronta torna."""
    dove.parent.mkdir(parents=True, exist_ok=True)
    parte = dove.with_name(dove.name + ".parte")
    fatto = parte.stat().st_size if parte.exists() else 0
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={fatto}-"} if fatto else {}), timeout=60)
    except urllib.error.HTTPError as e:
        if e.code != 416:
            raise
        parte.unlink()       # era già tutto qui ma non è mai stato controllato: si rifà
        return scarica(url, sha, dove, nome, dillo)
    if fatto and r.status != 206:
        fatto = 0
    tot = fatto + int(r.headers.get("Content-Length") or 0)
    with parte.open("ab" if fatto else "wb") as f:
        while (b := r.read(1 << 20)):      # a ogni MB: è anche il battito che tiene vivo il lavoro nell'app
            f.write(b)
            fatto += len(b)
            if tot:
                dillo(f"Scarico {nome} (solo la prima volta): {fatto * 100 // tot}% di {tot // 10**6} MB")
    h = hashlib.sha256()
    with parte.open("rb") as f:
        while (b := f.read(1 << 22)):
            h.update(b)
    if h.hexdigest() != sha:
        parte.unlink()
        raise RuntimeError(f"{nome}: file scaricato male, riprovo al prossimo lavoro")
    os.replace(parte, dove)


def java(cfg, dillo):
    if cfg.get("java"):
        return cfg["java"]
    if os.name != "nt":
        return shutil.which("java")
    exe = next(iter(sorted(DOVE.glob("jdk-*-jre/bin/java.exe"))), None)
    if not exe:
        z = DOVE / "jre.zip"
        scarica(*JRE, z, "Java", dillo)
        with zipfile.ZipFile(z) as f:
            f.extractall(DOVE)
        z.unlink()
        exe = next(iter(sorted(DOVE.glob("jdk-*-jre/bin/java.exe"))), None)
    return exe and str(exe)


def normali(cfg, dillo):
    f = Path(cfg.get("normali") or DOVE / "moge2_vitb_normal.onnx")
    if not f.exists():
        scarica(*NORMALI, f, "la rete delle normali", dillo)
    return str(f)


def ambiente(cfg, visi: Path, dillo=lambda t: None) -> dict:
    """Le variabili che servono a pc/rifinisci.py. Quello che non si riesce ad avere resta fuori: lo dice il motore."""
    env = {"FOTO3D_PY_SERVER": sys.executable, "FOTO3D_VISI": str(visi)}
    with _uno:
        for chiave, f in (("FOTO3D_JAVA", java), ("FOTO3D_NORMALI", normali)):
            try:
                if (v := f(cfg, dillo)):
                    env[chiave] = str(v)
            except Exception as e:
                print(f"\n  {chiave}: {e}", flush=True)
    return env
