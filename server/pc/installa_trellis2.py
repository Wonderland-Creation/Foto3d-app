"""Installa TRELLIS.2 (attraverso ComfyUI) in motori-trellis, tutto sul disco della cartella del server. Si può rilanciare: riprende da dov'era."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent
QUI = RADICE / "motori-trellis"
COMFY = QUI / "ComfyUI"
VENV = QUI / "venv"
WIN = os.name == "nt"
PY = VENV / ("Scripts/python.exe" if WIN else "bin/python")
UV = RADICE / "strumenti" / ("uv.exe" if WIN else "uv")
VERSIONE = "v0.50.0"
HF = "https://huggingface.co/"
PESI = [
    ("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors"),
    ("Comfy-Org/TRELLIS.2", "clip_vision/dino_v3_vit_l.safetensors"),
    ("Comfy-Org/TRELLIS.2", "vae/trellis_2_shape_vae_bf16.safetensors"),
    ("Comfy-Org/TRELLIS.2", "vae/trellis_2_texture_vae_bf16.safetensors"),
    ("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors"),
]
# solo quello che serve al motore: niente interfaccia web, modelli di flussi e manuali
NON_SERVE = re.compile(r"^(comfyui-(frontend-package|workflow-templates|embedded-docs)|torch|torchvision|torchsde|#|$)", re.I)


def dici(t):
    print(f"\n=== {t} ===", flush=True)


def basta(t):
    print(f"\nPROBLEMA: {t}\nPuoi rilanciare questo file: riprende da dov'era.", flush=True)
    sys.exit(1)


def esegui(*cmd, prove=3, muto=False):
    for n in range(prove):
        r = subprocess.run([str(c) for c in cmd], capture_output=muto, text=True)
        if r.returncode == 0:
            return r.stdout or ""
        if n + 1 < prove:
            print(f"  riprovo ({n + 2} di {prove})…", flush=True)
            time.sleep(5)
    return None


def apri(url, da=0):
    h = {"User-Agent": "Foto3D-PC"}
    if da:
        h["Range"] = f"bytes={da}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60)


def scarica(url, dest, misura=0, sha=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (not misura or dest.stat().st_size == misura):
        print(f"  già qui   {dest.name}", flush=True)
        return
    parte = dest.with_name(dest.name + ".parte")
    for prova in range(8):
        try:
            da = parte.stat().st_size if parte.exists() else 0
            if not misura or da < misura:
                with apri(url, da) as r:
                    if da and r.status != 206:
                        da = 0
                    tutto = misura or da + int(r.headers.get("Content-Length") or 0)
                    t0, fatti, ultimo = time.time(), 0, 0
                    with open(parte, "ab" if da else "wb") as f:
                        while (b := r.read(4 << 20)):
                            f.write(b)
                            fatti += len(b)
                            if time.time() - ultimo > 2:
                                ultimo = time.time()
                                v = fatti / 1e6 / max(.1, ultimo - t0)
                                resta = (tutto - da - fatti) / 1e6 / max(.1, v)
                                print(f"\r  {dest.name}: {(da + fatti) / 1e9:.2f} di {tutto / 1e9:.2f} GB · {v:.0f} MB/s · mancano {int(resta) // 60}:{int(resta) % 60:02d}   ", end="", flush=True)
            if misura and parte.stat().st_size != misura:
                raise OSError("scaricamento interrotto")
            if sha:
                print(f"\r  {dest.name}: controllo che sia intero…" + " " * 40, end="", flush=True)
                h = hashlib.sha256()
                with open(parte, "rb") as f:
                    while (b := f.read(8 << 20)):
                        h.update(b)
                if h.hexdigest() != sha:
                    parte.unlink()
                    raise OSError("file rovinato, lo riscarico")
            os.replace(parte, dest)
            print(f"\r  fatto     {dest.name}" + " " * 60, flush=True)
            return
        except Exception as e:
            print(f"\n  {type(e).__name__}: {e}", flush=True)
            time.sleep(min(30, 3 * (prova + 1)))
    basta(f"non riesco a scaricare {dest.name}: controlla internet")


def comfy():
    dici("ComfyUI " + VERSIONE)
    segno = COMFY / ".versione"
    if segno.exists() and segno.read_text() == VERSIONE:
        print("  già qui", flush=True)
        return
    z = QUI / "comfy.zip"
    scarica(f"https://codeload.github.com/comfyanonymous/ComfyUI/zip/refs/tags/{VERSIONE}", z)
    nuovo = QUI / "nuovo"
    shutil.rmtree(nuovo, ignore_errors=True)
    with zipfile.ZipFile(z) as f:
        f.extractall(nuovo)
    dentro = next(p for p in nuovo.iterdir() if p.is_dir())
    if (COMFY / "models").exists():      # i pesi già scaricati restano
        for p in (COMFY / "models").rglob("*"):
            if p.is_file() and p.stat().st_size > 1_000_000:
                q = dentro / "models" / p.relative_to(COMFY / "models")
                q.parent.mkdir(parents=True, exist_ok=True)
                os.replace(p, q)
        shutil.rmtree(COMFY)
    os.replace(dentro, COMFY)
    shutil.rmtree(nuovo, ignore_errors=True)
    z.unlink()
    segno.write_text(VERSIONE)


def cuda_del_driver():
    try:
        t = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
        m, d = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", t), re.search(r"Driver Version:\s*([\d.]+)", t)
        return tuple(int(x) for x in m.group(1).split(".")[:2]), d.group(1) if d else "?"
    except Exception:
        return None, "?"


PROVA_TORCH = ("import torch;assert torch.cuda.is_available(),'PyTorch non vede la scheda video';"
               "a=torch.randn(512,512,device='cuda');b=torch.randn(64,64);c=float((a@a).sum())+float((b@b).sum());"
               "print('PyTorch',torch.__version__,'·',torch.cuda.get_device_name(0))")


def librerie():
    dici("Python e PyTorch")
    if not PY.exists():
        if esegui(UV, "python", "install", "3.12") is None or esegui(UV, "venv", "--python", "3.12", VENV) is None:
            basta("Python 3.12 non si è installato")
    ok = subprocess.run([str(PY), "-c", PROVA_TORCH], capture_output=True, text=True)
    if ok.returncode != 0:
        cuda, driver = cuda_del_driver()
        print(f"  Driver NVIDIA {driver}, CUDA fino a {'.'.join(map(str, cuda)) if cuda else '?'}", flush=True)
        if not cuda:
            basta("non trovo il driver NVIDIA (nvidia-smi)")
        scelte = [i for i, v in (("cu132", (13, 2)), ("cu130", (13, 0)), ("cu128", (12, 8))) if cuda >= v]
        if not scelte:
            basta(f"il driver NVIDIA {driver} è troppo vecchio: aggiornalo dall'app NVIDIA (serve CUDA 12.8 o più) e rilancia")
        for i in scelte:
            print(f"  Installo PyTorch {i} (circa 3 GB)…", flush=True)
            if esegui(UV, "pip", "install", "--python", PY, "--reinstall-package", "torch", "--index-url", f"https://download.pytorch.org/whl/{i}", "torch", "torchvision", prove=2) is None:
                continue
            ok = subprocess.run([str(PY), "-c", PROVA_TORCH], capture_output=True, text=True)
            if ok.returncode == 0:
                break
            print(f"  con {i} non va (uscita {ok.returncode & 0xFFFFFFFF:#x}): {(ok.stderr or '').strip()[-300:]}", flush=True)
        else:
            basta("nessuna versione di PyTorch funziona su questo PC")
    print("  " + ok.stdout.strip(), flush=True)
    dici("Librerie di ComfyUI")
    righe = [r.strip() for r in (COMFY / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    req = QUI / "librerie.txt"
    req.write_text("\n".join([r for r in righe if not NON_SERVE.match(r)] + ["torchsde"]) + "\n", encoding="utf-8")
    if esegui(UV, "pip", "install", "--python", PY, "-r", req) is None:
        basta("le librerie di ComfyUI non si sono installate")


def pesi():
    dici("Modelli (circa 9 GB)")
    for repo in dict.fromkeys(r for r, _ in PESI):
        with apri(f"{HF}api/models/{repo}?blobs=true") as r:
            info = {s["rfilename"]: s for s in json.load(r)["siblings"]}
        for rr, nome in PESI:
            if rr == repo:
                s = info.get(nome) or basta(f"{nome} non c'è più in {repo}")
                scarica(f"{HF}{repo}/resolve/main/{nome}", COMFY / "models" / nome, s.get("size") or 0, (s.get("lfs") or {}).get("sha256"))


def prova():
    dici("Controllo che ComfyUI parta")
    web = QUI / "vetrina"
    web.mkdir(exist_ok=True)
    (web / "index.html").write_text("ok")
    r = subprocess.run([str(PY), "main.py", "--quick-test-for-ci", "--disable-all-custom-nodes", "--offline", "--front-end-root", str(web),
                        "--database-url", "sqlite:///:memory:"], cwd=COMFY, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    if r.returncode != 0:
        (QUI / "errore.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        basta(f"ComfyUI non parte (uscita {r.returncode & 0xFFFFFFFF:#x}): vedi motori-trellis\\errore.log\n" + (r.stdout + r.stderr)[-800:])
    for riga in (r.stdout + r.stderr).splitlines():
        if re.search(r"Total VRAM|Device:|aimdo|kitchen|dynamic vram", riga, re.I):
            print("  " + re.sub(r"\x1b\[[\d;]*m", "", riga)[:150], flush=True)
    print("  parte", flush=True)


def configura():
    dici("Aggiungo i motori al server")
    f = RADICE / "config.json"
    cfg = json.loads(f.read_text(encoding="utf-8-sig"))
    m = cfg.setdefault("engines", {})
    for eid, ris, nome, nota in (("trellis2", 1024, "TRELLIS.2 – a colori", "Forma chiusa e modello a colori · dettaglio 1024"),
                                 ("trellis2_max", 1536, "TRELLIS.2 – massimo dettaglio", "Forma chiusa e modello a colori · dettaglio fino a 1536, più lento")):
        m[eid] = {"python": str(PY), "up_axis": "y", "output_ext": ".glb", "cwd": str(QUI), "timeout_s": 10800,
                  "args": [str(RADICE / "pc" / "motore_trellis2.py"), "{image}", "{outdir}", "--risoluzione", str(ris)], "label": nome, "note": nota,
                  # le teste rifatte da sole raddoppiano il tempo e non cambiano il modello a colori: qui i visi sono già buoni
                  "teste_a_parte": False}
    nuovo = json.dumps(cfg, ensure_ascii=False, indent=2)
    riserva = RADICE / "versioni" / f"config-{time.strftime('%Y%m%d-%H%M%S')}.json"
    riserva.parent.mkdir(exist_ok=True)
    shutil.copyfile(f, riserva)
    f.write_text(nuovo, encoding="utf-8")
    print("  TRELLIS.2 – a colori · TRELLIS.2 – massimo dettaglio", flush=True)


if __name__ == "__main__":
    QUI.mkdir(exist_ok=True)
    libero = shutil.disk_usage(QUI).free / 1e9
    if libero < 25 and not (COMFY / "models" / PESI[0][1]).exists():
        basta(f"servono 25 GB liberi, ce ne sono {libero:.0f}")
    comfy()
    librerie()
    pesi()
    prova()
    configura()
    print("\nTRELLIS.2 PRONTO. Chiudi la finestra del server Foto3D e riaprilo: lo trovi fra i motori.", flush=True)
