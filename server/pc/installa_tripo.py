"""Aggiunge TripoSR e TripoSG al server Foto3D su un PC Windows. Si lancia con INSTALLA-TRIPO.bat.

Crea tutto in «server/motori-tripo» (ambiente Python, codice dei motori, pesi) e aggiunge i due motori a
«server/config.json» senza toccare quelli che ci sono già (una copia va in config.json.prima-di-tripo).
Si può rilanciare: salta quello che è già fatto.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

QUI = Path(__file__).resolve().parent
SERVER = QUI.parent
BASE = SERVER / "motori-tripo"
VENV = BASE / "venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
# versioni fissate del codice dei motori (verificate il 17/12/2026)
CODICE = {
    "TripoSR": "https://github.com/VAST-AI-Research/TripoSR/archive/107cefdc244c39106fa830359024f6a2f1c78871.zip",
    "TripoSG": "https://github.com/VAST-AI-Research/TripoSG/archive/fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c.zip",
}
TORCH = ["torch==2.5.1", "torchvision==0.20.1", "--index-url", "https://download.pytorch.org/whl/cu121"]
LIBRERIE = [
    "numpy<2", "transformers==4.49.0", "diffusers==0.32.2", "huggingface_hub>=0.27,<1", "accelerate==1.3.0",
    "peft==0.14.0", "einops", "omegaconf", "scikit-image<0.26", "opencv-python-headless<4.11", "rembg==2.0.61",
    "onnxruntime<1.21", "imageio", "jaxtyping", "typeguard", "fast-simplification",
]


def passo(testo):
    print(f"\n=== {testo} ===", flush=True)


def esegui(*cmd):
    subprocess.run([str(c) for c in cmd], check=True)


def scarica_codice(nome, url):
    dest = BASE / nome
    if (dest / ".completo").exists():
        return
    passo(f"Scarico il codice di {nome}")
    with urllib.request.urlopen(url, timeout=600) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    tmp = BASE / f"_{nome}"
    shutil.rmtree(tmp, ignore_errors=True)
    z.extractall(tmp)
    shutil.rmtree(dest, ignore_errors=True)
    next(tmp.iterdir()).rename(dest)
    shutil.rmtree(tmp, ignore_errors=True)
    (dest / ".completo").write_text("ok")


def aggiungi_motori(percorso: Path):
    cfg = {}
    if percorso.exists():
        cfg = json.loads(percorso.read_text(encoding="utf-8-sig"))  # se è rovinato ci si ferma qui, senza toccarlo
        copia = percorso.with_name("config.json.prima-di-tripo")
        if not copia.exists():
            shutil.copyfile(percorso, copia)
    cfg.setdefault("nome", "PC")
    cfg.setdefault("porta", 8010)
    motori = cfg.setdefault("engines", {})
    comune = {"python": str(PY), "up_axis": "y", "output_ext": ".glb"}
    motori.setdefault("triposr_pc", dict(
        comune, label="TripoSR – veloce", note="Bozza rapida", cwd=str(BASE / "TripoSR"), up_axis="z",
        args=[str(QUI / "motore_triposr.py"), "{image}", "{outdir}"], timeout_s=3600,
        env={"HF_HUB_OFFLINE": "1"}))
    motori.setdefault("triposg_pc", dict(
        comune, label="TripoSG – alta fedeltà", note="Più dettaglio, più lento", cwd=str(BASE / "TripoSG"),
        args=[str(QUI / "motore_triposg.py"), "{image}", "{outdir}", "--passi", "30"], timeout_s=14400,
        env={"HF_HUB_OFFLINE": "1"}))
    percorso.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        sys.exit("Serve Python 3.10, 3.11 o 3.12 (consigliato 3.11).")
    BASE.mkdir(exist_ok=True)
    libero = shutil.disk_usage(BASE).free / 2**30
    if not (BASE / ".installato").exists() and libero < 20:
        sys.exit(f"Spazio insufficiente: liberi {libero:.0f} GB, ne servono circa 20.")

    if not PY.exists():
        passo("Creo l'ambiente Python")
        esegui(sys.executable, "-m", "venv", VENV)
    passo("Installo PyTorch per la scheda NVIDIA (circa 2,5 GB)")
    esegui(PY, "-m", "pip", "install", "--upgrade", "pip")
    esegui(PY, "-m", "pip", "install", *TORCH)
    passo("Installo le librerie dei motori e del server")
    req = SERVER / "requirements.txt"
    if not req.exists():  # cartelle del PC messe insieme a mano: si usa la copia accanto all'installatore
        req = QUI / "requirements.txt"
    esegui(PY, "-m", "pip", "install", "-r", req, *LIBRERIE)
    for nome, url in CODICE.items():
        scarica_codice(nome, url)

    passo("Scarico i pesi dei modelli (diversi GB, serve internet solo adesso)")
    esegui(PY, "-c",
           "from huggingface_hub import snapshot_download as s, hf_hub_download as h;"
           "h('stabilityai/TripoSR','config.yaml'); h('stabilityai/TripoSR','model.ckpt');"
           "h('facebook/dino-vitb16','config.json');"
           f"s('VAST-AI/TripoSG', local_dir=r'{BASE / 'TripoSG' / 'pretrained_weights' / 'TripoSG'}');"
           "import rembg; rembg.new_session('u2net')")

    passo("Aggiungo i due motori a config.json")
    aggiungi_motori(SERVER / "config.json")
    if not (SERVER / "AVVIA-FOTO3D.bat").exists():  # dove c'è già l'avvio del PC (con il controllo librerie) si usa quello
        (SERVER / "AVVIA-TRIPO.bat").write_text(
            f'@echo off\r\ncd /d "%~dp0"\r\n"{PY}" server.py\r\npause\r\n', encoding="mbcs" if os.name == "nt" else "utf-8",
            newline="")
    (BASE / ".installato").write_text("ok")
    cuda = subprocess.run([str(PY), "-c", "import torch;print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"],
                          capture_output=True, text=True).stdout.strip()
    print(f"\nScheda video vista dai motori: {cuda}" if cuda else
          "\nATTENZIONE: i motori non vedono la scheda NVIDIA (aggiorna il driver): andrebbero sul processore.")
    print("Fatto. Avvia il server con AVVIA-TRIPO.bat (o con il tuo AVVIA-FOTO3D.bat).")


if __name__ == "__main__":
    main()
