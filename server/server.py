"""Server Foto3D: lo stesso programma sul Mac e sul PC (Windows).

L'app parla con lui con il protocollo di sempre (/api/config, /api/jobs, /api/jobs/{id}, file, reprocess, /mobile).
Ogni motore gira in un processo a parte con il suo ambiente Python: a fine lavoro la memoria torna libera.

Due tipi di motore in config.json:
  - «a comando» (sezione "engines", il formato del vecchio server del Mac): un programma qualunque con i suoi
    argomenti, es. TRELLIS.2 (trellis-mac) o TripoSR. L'avanzamento si legge dalle barre di tqdm.
  - «worker» (sezioni "hunyuan21" e "direct3d-s2" del PC): uno script nella cartella del server che stampa
    «@PROG frazione fase», «@ETA secondi», «@ERR messaggio». Gli script dei motori privati restano solo sul PC.

Cose fatte per non perdere lavori:
  - il computer non va in stop mentre calcola (caffeinate sul Mac, SetThreadExecutionState su Windows);
  - un lavoro interrotto da un riavvio riparte da solo sul server (al massimo 2 volte), l'app non deve rimandarlo;
  - tempo massimo per motore (timeout_s): il processo viene chiuso con tutti i figli invece di restare appeso;
  - la foto si controlla prima di partire (screenshot = lastra dopo ore di calcolo).

Codice: ogni richiesta dell'app porta il codice mostrato all'avvio (salvato in codice.txt). Senza, chi è sulla stessa rete
potrebbe scaricare le foto e i modelli dei lavori. Va scritto una volta sola nell'app (Opzioni → PC o Mac).

Teste a parte (teste.py): se nella foto il viso è piccolo, lo stesso motore genera la testa da sola e la si rimette sul corpo,
ma non se torna peggio con la foto. Si spegne dall'app o con "teste_a_parte": false in config.json (anche per un solo motore).
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

import officina
import post
import strumenti
import teste

VERSIONE = "2026.12.26.2"
ROOT = Path(__file__).resolve().parent
MAC = sys.platform == "darwin"
WIN = os.name == "nt"
CFG_PATH = Path(os.environ.get("FOTO3D_CONFIG", ROOT / "config.json"))
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8-sig")) if CFG_PATH.exists() else {}
NOME = CFG.get("nome") or ("Mac" if MAC else "PC")
JOBS = Path(os.path.expanduser(CFG.get("lavori", str(ROOT / "lavori"))))
JOBS.mkdir(parents=True, exist_ok=True)
MAX_RIPRESE = 2


def xp(p):
    """Percorso dal config: ~ e variabili espansi (lo stesso config va bene su Mac e Windows)."""
    return os.path.expandvars(os.path.expanduser(str(p))) if p else p


# ------------------------------------------------------------------ motori
# motori «worker» del PC: (etichetta, script). Lo script deve stare nella cartella del server.
WORKERS = {"hunyuan21": ("Hunyuan3D-2.1", "worker_hunyuan.py"), "direct3d-s2": ("Direct3D-S2", "worker_d3s2.py")}


def build_engines():
    out = {}
    for eid, c in (CFG.get("engines") or {}).items():
        e = dict(c)
        e["kind"] = "worker" if e.get("worker") else "comando"
        e.setdefault("label", eid)
        out[eid] = e
    for eid, (label, script) in WORKERS.items():
        c = CFG.get(eid)
        if isinstance(c, dict) and eid not in out:
            out[eid] = dict(c, kind="worker", worker=script, label=c.get("label", label), legacy=True)
    return out


ENGINES = build_engines()


def available():
    return [e for e, c in ENGINES.items() if c.get("enabled", True)]


# Stato degli ambienti Python (controlla.py, solo dove c'è: il PC). Un motore con librerie mancanti
# rifiuta subito il lavoro invece di fermarsi dopo minuti o ore.
ENV: dict[str, dict] = {}


def check_envs():
    stato = ROOT / "motori" / "stato_ambienti.json"
    if os.environ.get("FOTO3D_CONTROLLATO") == "1" and stato.exists():
        try:
            ENV.update(json.loads(stato.read_text(encoding="utf-8")))
        except Exception:
            pass
    elif (ROOT / "controlla.py").exists():
        try:
            r = subprocess.run([sys.executable, str(ROOT / "controlla.py"), "--verifica", "--json"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
            ENV.update(json.loads(r.stdout.strip().splitlines()[-1]))
        except Exception as e:
            print(f"Controllo librerie non riuscito: {e}", flush=True)
    for eid in available():
        bad = env_problem(eid)
        print(f"  {ENGINES[eid]['label']}: {'OK' if not bad else 'NON PRONTO - ' + bad}", flush=True)


def env_problem(eid):
    c = ENGINES[eid]
    py = xp(c.get("python"))
    if not py:
        return "manca \"python\" in config.json"
    if not Path(py).exists() and not shutil.which(py):
        return f"Python del motore non trovato ({py})"
    cwd = xp(c.get("cwd") or c.get("repo"))
    if cwd and not Path(cwd).is_dir():
        return f"cartella del motore non trovata ({cwd})"
    if c["kind"] == "worker" and not (ROOT / c["worker"]).exists():
        return f"script {c['worker']} mancante nella cartella del server"
    st = ENV.get(eid)
    if st is not None and not st.get("ok"):
        return st.get("msg", "ambiente incompleto")
    return None


def engine_note(eid):
    if (bad := env_problem(eid)):
        return "NON PRONTO: " + bad
    c = ENGINES[eid]
    if eid == "hunyuan21":
        dev = c.get("device", "cuda")
        if dev == "cpu" and ENV.get(eid, {}).get("pezzi"):
            return "Solo forma · scheda video a pezzi (opzione «Scheda video del PC»), se non basta processore"
        if dev == "cpu":
            return "Solo forma · sul processore (scheda video troppo piccola): lento, circa 3 ore"
        return f"Solo forma · scheda video · griglia {c.get('octree', 384)}"
    if eid == "direct3d-s2":
        return f"Solo forma · scheda video · {c.get('sdf_resolution', 512)}³"
    note = c.get("note", "")
    typ = last_duration(eid)
    if typ:
        note += (" · " if note else "") + f"ultimo lavoro {fmt_dur(typ)}"
    return note


def fmt_dur(s):
    s = int(s)
    if s < 60:
        return f"{s} s"
    return f"{s // 3600} h {s % 3600 // 60} min" if s >= 3600 else f"{max(1, s // 60)} min"


# ------------------------------------------------------------------ codice di accesso
LETTERE = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # senza I, L, O, 0, 1: si copiano a mano sul telefono


def liscio(c):
    return re.sub(r"[^A-Z0-9]", "", str(c).upper())


def leggi_codice():
    """Il codice di config.json ("codice"), altrimenti quello di codice.txt accanto; la prima volta se ne crea uno."""
    if liscio(CFG.get("codice") or ""):
        return str(CFG["codice"]).strip()
    f = CFG_PATH.with_name("codice.txt")
    try:
        if liscio(c := f.read_text(encoding="utf-8")):
            return c.strip()
    except OSError:
        pass
    c = "".join(secrets.choice(LETTERE) for _ in range(8))
    c = c[:4] + "-" + c[4:]
    try:
        f.write_text(c + "\n", encoding="utf-8")
    except OSError as e:
        print(f"codice.txt non si può scrivere ({e}): al prossimo avvio il codice sarà diverso", flush=True)
    return c


CODICE = leggi_codice()


def autorizzato(request: Request) -> bool:
    dato = request.headers.get("authorization", "")
    return dato[:7].lower() == "bearer " and secrets.compare_digest(liscio(dato[7:]), liscio(CODICE))


# ------------------------------------------------------------------ lavori
app = FastAPI(title="Foto3D server")


def da_qui(request: Request) -> bool:
    """Richiesta del browser di questo computer (l'Host si controlla contro i siti che puntano a 127.0.0.1)."""
    return bool(request.client) and request.client.host in ("127.0.0.1", "::1") \
        and request.url.hostname in ("localhost", "127.0.0.1", "::1")


@app.middleware("http")
async def solo_con_il_codice(request: Request, call_next):
    locale = request.url.path in ("/stato", "/stato.json") and da_qui(request)
    if request.url.path != "/api/salute" and not locale and not autorizzato(request):
        # le foto in arrivo si leggono e si buttano: se si chiude a metà invio l'app vede «rete caduta» e non questo messaggio
        async for _ in request.stream():
            pass
        return JSONResponse({"detail": f"Codice mancante o errato: è scritto nella finestra del server Foto3D sul {NOME}"}, 401)
    return await call_next(request)

lock = threading.Lock()
queue: list[str] = []
jobs: dict[str, dict] = {}
procs: dict[str, subprocess.Popen] = {}
wake = threading.Event()


def jdir(jid):
    return JOBS / jid


def save(j):
    p = jdir(j["id"]) / "job.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def load_jobs():
    for d in sorted(JOBS.iterdir()):
        f = d / "job.json"
        if not f.exists():
            continue
        try:
            j = json.loads(f.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if j.get("status") == "running":
            # server riavviato a metà calcolo: le foto sono qui, il lavoro riparte da solo (l'app aspetta in coda)
            n = j.get("riprese", 0) + 1
            if n <= MAX_RIPRESE and j.get("engine") in ENGINES:
                j.update(status="queued", riprese=n, step=f"Ripreso dopo il riavvio del {NOME} ({n} di {MAX_RIPRESE})",
                         progress=0.0, eta_until=None)
            else:
                j.update(status="interrupted", error=f"Calcolo interrotto: {NOME} riavviato più volte")
            save(j)
        jobs[j["id"]] = j
        if j.get("status") == "queued":
            queue.append(j["id"])


@app.get("/api/config")
def config():
    return {
        "name": NOME, "version": VERSIONE, "platform": sys.platform,
        "engines": [{"id": e, "label": ENGINES[e]["label"], "note": engine_note(e)} for e in available()],
    }


@app.get("/api/salute")
def salute(request: Request):
    """Stato del server per controlli a mano dal browser: coda, spazio libero, motori. I lavori solo con il codice."""
    free = shutil.disk_usage(JOBS).free / 2**30
    run = [j for j in jobs.values() if j.get("status") == "running"]
    return {"name": NOME, "version": VERSIONE, "platform": sys.platform, "coda": len(queue),
            "in_corso": [{"id": j["id"], "motore": j["engine"], "fase": j.get("step")} for j in run] if autorizzato(request) else len(run),
            "spazio_libero_gb": round(free, 1),
            "motori": {e: (env_problem(e) or "pronto") for e in available()}}


PAGINA = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Foto3D - lavori</title>
<style>
body{font:16px system-ui;background:#161412;color:#eee;margin:0 auto;max-width:860px;padding:16px}
h1 b{color:#d96c35}.c{background:#23201d;border-radius:14px;padding:16px;margin:12px 0}
.b{height:12px;background:#3a3531;border-radius:6px;overflow:hidden;margin:10px 0}
.b i{display:block;height:100%;background:#d96c35}
.v i{width:30%;animation:v 1.4s ease-in-out infinite alternate}@keyframes v{to{margin-left:70%}}
pre{background:#000;padding:10px;border-radius:8px;white-space:pre-wrap;word-break:break-all;font-size:12px}
small{color:#aaa}
</style>
<h1>Foto<b>3D</b> - lavori del computer</h1><div id="l">Carico...</div>
<script>
const T=s=>s<60?s+" s":Math.floor(s/60)+" min "+String(s%60).padStart(2,"0")+" s";
const E=s=>String(s??"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const N={queued:"In coda",running:"In corso",done:"Finito",error:"Errore",interrupted:"Interrotto"};
async function giro(){
 try{
  const d=await (await fetch("/stato.json")).json();
  l.innerHTML=d.length?d.map(j=>{
   const run=j.status=="running", p=j.status=="done"?1:j.progress;
   return `<div class="c"><b>${E(j.name)}</b> <small>${E(j.motore)}</small><br>${N[j.status]||E(j.status)}: ${E(j.error||j.step)}`+
    (run?`<div class="b ${p==null?"v":""}"><i ${p==null?"":`style="width:${p*100}%"`}></i></div>`+
     `da ${T(j.elapsed_s)}${p==null?"":" - "+Math.round(p*100)+"%"}${j.eta_s==null?"":" - mancano circa "+T(j.eta_s)}`+
     `<br><small>ultimo segnale dal motore ${T(j.heartbeat_age_s)} fa</small><pre>${E(j.righe)}</pre>`:"")+`</div>`}).join(""):"Nessun lavoro.";
 }catch(e){l.textContent="Il server non risponde."}
 setTimeout(giro,1000);
}
giro();
</script>"""


def ultime_righe(jid, quante=8):
    try:
        with (jdir(jid) / "motore.log").open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 4000))
            testo = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join([r for r in testo.replace("\r", "\n").split("\n") if r.strip()][-quante:])


@app.get("/stato", response_class=HTMLResponse)
def stato_pagina():
    return PAGINA


@app.get("/stato.json")
def stato_dati():
    fuori = []
    for j in sorted(list(jobs.values()), key=lambda x: x.get("created", x.get("started", 0)), reverse=True)[:8]:
        d = status(j["id"])
        d["name"] = j.get("name") or j["id"]
        d["motore"] = ENGINES.get(j.get("engine"), {}).get("label", j.get("engine"))
        if j.get("status") == "running":
            d["righe"] = ultime_righe(j["id"])
        fuori.append(d)
    return fuori


@app.post("/api/jobs")
async def create(
    files: list[UploadFile] = File(...),
    main: int = Form(0),
    engine: str = Form(...),
    name: str = Form(""),
    dim_mm: str = Form(""),
    dim_axis: str = Form("altezza"),
    flat_base: str = Form("true"),
    base_cut_mm: str = Form("1.0"),
    rotate: str = Form("nessuna"),
    gpu: str = Form("auto"),
    teste_a_parte: str = Form("auto"),
    maschera: Optional[UploadFile] = File(None),
    scontornata: str = Form(""),
):
    if engine not in available():
        raise HTTPException(400, f"Motore «{engine}» non disponibile su questo {NOME}")
    if (bad := env_problem(engine)):
        raise HTTPException(503, f"{ENGINES[engine]['label']} non è pronto sul {NOME}: {bad}")
    if shutil.disk_usage(JOBS).free < 2 * 2**30:
        raise HTTPException(507, f"Spazio su disco quasi finito sul {NOME} (meno di 2 GB): libera spazio e riprova")
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = jdir(jid)
    d.mkdir(parents=True)
    names = []
    for i, f in enumerate(files):
        p = d / f"input_{i}.jpg"
        p.write_bytes(await f.read())
        names.append(p.name)
    if not names:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "Nessuna foto ricevuta")
    if maschera is not None:
        (d / "maschera.png").write_bytes(await maschera.read())
    j = {
        "id": jid, "name": name, "engine": engine, "status": "queued", "created": time.time(),
        "inputs": names, "main": max(0, min(main, len(names) - 1)),
        "params": post.params(dim_mm, dim_axis, flat_base, base_cut_mm, rotate),
        "scontornata": maschera is not None and scontornata == "si",   # lo sfondo l'ha tolto chi manda la foto: vale la sua sagoma
        "step": "In coda", "progress": 0.0,
        "gpu": "no" if gpu.strip().lower() in ("no", "off", "false", "0") else "auto",
        "teste": teste_a_parte.strip().lower() not in ("no", "off", "false", "0"),
    }
    with lock:
        jobs[jid] = j
        save(j)
        queue.append(jid)
    wake.set()
    return {"id": jid}


@app.get("/api/jobs/{jid}")
def status(jid: str):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Lavoro sconosciuto")
    out = {k: j.get(k) for k in ("id", "status", "step", "error", "result", "generate_s")}
    with lock:
        out["queue_pos"] = queue.index(jid) if (jid in queue and j["status"] == "queued") else 0
    if j["status"] == "running":
        el = time.time() - j["started"]
        out["elapsed_s"] = int(el)
        out["heartbeat_age_s"] = int(time.time() - j.get("beat", j["started"]))
        pr = j.get("progress", 0.0)
        typ = last_duration(j["engine"])
        if j.get("eta_until"):            # stima del motore stesso, passo per passo
            eta = max(0, int(j["eta_until"] - time.time()))
        elif typ:                          # durata dell'ultimo lavoro finito con lo stesso motore
            eta = max(0, int(typ - el)) if el < typ else None
        elif j.get("barra") and pr > 0.05:
            eta = int(el * (1 - pr) / pr)
        else:
            eta = None
        if eta is not None:
            out["eta_s"] = eta
            pr = max(pr, min(0.97, el / (el + eta + 1)))
        if eta is not None or j.get("barra"):   # senza, l'app del telefono farebbe la stessa stima falsa
            out["progress"] = round(min(pr, 0.99), 3)
    return out


def riga(j, giro):
    """Barra del lavoro in corso per la finestra del server (solo caratteri semplici: vale in ogni console)."""
    d = status(j["id"])
    pr = d.get("progress")
    if pr is None:   # percentuale vera non disponibile: un blocchetto che va avanti e indietro
        k = giro % 34
        k = k if k <= 17 else 34 - k
        barra, quanto = "." * k + "###" + "." * (17 - k), "   "
    else:
        barra, quanto = ("#" * round(pr * 20)).ljust(20, "."), f"{round(pr * 100):2d}%"
    el = d.get("elapsed_s", 0)
    resta = f" - restano ~{d['eta_s'] // 60}:{d['eta_s'] % 60:02d}" if d.get("eta_s") is not None else ""
    return f"  [{barra}] {quanto} {el // 60}:{el % 60:02d}{resta}  {j.get('step') or ''}"


def nome_fase(t):
    """«Forma 2 di 4: passo 7 di 30» → «Forma»: le fasi senza i numeri, per sommarne il tempo."""
    return re.sub(r"\s*(\d+ di \d+)?\s*(:\s*(passo )?\d.*|\(.*|\d.*)$", "", t).strip(" :") or "Avvio"


def mostra_lavori():
    """Nella finestra del server: lavoro ricevuto, barra che si aggiorna sulla stessa riga, esito."""
    visti = {k: j.get("status") for k, j in list(jobs.items())}
    larga, giro = 0, 0
    tempi, ultimo = {}, time.time()      # per ogni lavoro, secondi passati in ciascuna fase
    while True:
        time.sleep(0.5)
        giro += 1
        passati, ultimo = time.time() - ultimo, time.time()
        try:
            for k, j in list(jobs.items()):
                st, prima, nome = j.get("status"), visti.get(k), j.get("name") or k
                if st == "running":
                    fase = nome_fase(j.get("step") or "")
                    tempi.setdefault(k, {})[fase] = tempi.get(k, {}).get(fase, 0) + passati
                if st != prima:
                    visti[k] = st
                    testo = []
                    if prima is None:
                        testo.append(f"Lavoro ricevuto: {nome} - {ENGINES.get(j.get('engine'), {}).get('label', j.get('engine'))}")
                    if st == "done":
                        testo.append(f"Finito: {nome}")
                        if (t := tempi.pop(k, None)):
                            testo.append("Tempo: " + " · ".join(f"{f} {fmt_dur(s)}" for f, s in sorted(t.items(), key=lambda x: -x[1]) if s >= 2))
                            (jdir(k) / "tempi.json").write_text(json.dumps({f: round(s, 1) for f, s in t.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
                    elif st in ("error", "interrupted"):
                        testo.append(f"NON riuscito: {nome} - {j.get('error')}")
                    for t in testo:
                        print("\r" + " " * larga + "\r" + time.strftime("%H:%M:%S  ") + t, flush=True)
                        larga = 0
                if st == "running":
                    r = riga(j, giro)[:max(40, shutil.get_terminal_size().columns - 1)]
                    print("\r" + r.ljust(larga), end="", flush=True)
                    larga = len(r)
        except Exception:   # la finestra è solo un di più: non deve mai fermarsi né dare fastidio al server
            pass


@app.get("/api/jobs/{jid}/files/{name}")
def file(jid: str, name: str, request: Request):
    if "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(400, "Nome file non valido")
    p = jdir(jid) / name
    if jid not in jobs or not p.exists():
        raise HTTPException(404, "File non trovato")
    if name in ((jobs[jid].get("result") or {}).get("files") or []):
        chi = "a questo PC" if request.client and request.client.host in ("127.0.0.1", "::1") else f"a {request.client.host if request.client else 'un dispositivo'}"
        print(f"\n{time.strftime('%H:%M:%S')}  Consegno {chi}: {name}", flush=True)
    return FileResponse(p)


@app.post("/api/jobs/{jid}/reprocess")
def reprocess(
    jid: str,
    dim_mm: str = Form(""),
    dim_axis: str = Form("altezza"),
    flat_base: str = Form("true"),
    base_cut_mm: str = Form("1.0"),
    rotate: str = Form("nessuna"),
):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Lavoro sconosciuto")
    raw = jdir(jid) / j.get("raw", "grezzo.glb")
    if not raw.exists():
        raise HTTPException(409, "Il modello grezzo non c'è ancora")
    j["params"] = post.params(dim_mm, dim_axis, flat_base, base_cut_mm, rotate)
    j["result"] = rifinisci(j)
    save(j)
    return {"ok": True}


def soggetto_del_lavoro(j):
    """La foto principale con la sagoma nella trasparenza: quella mandata da chi ha fatto il lavoro, se no quella del motore. None se manca."""
    d = jdir(j["id"])
    if (d / "maschera.png").exists() and (p := con_sagoma(j, d)):
        return p
    p = d / "ritaglio.png"       # Hunyuan lo lascia qui, ma ritagliato: vale solo se è grande quanto la foto
    if p.exists():
        from PIL import Image
        with Image.open(p) as r, Image.open(prepare_photo(d / j["inputs"][j["main"]])) as f:
            if r.size == f.size:
                return p
    return prepare_photo(d / j["inputs"][j["main"]])


def lavoro_per_officina(jid):
    j = jobs.get(jid)
    r = (j or {}).get("result")
    if not r:
        raise RuntimeError("Questo lavoro non ha ancora un modello")
    d = jdir(jid)
    p = d / ("modello_colori.glb" if "modello_colori.glb" in r["files"] else "modello.stl")
    return p, max(r["dimensioni_mm"]), post_nome(j), soggetto_del_lavoro(j), "triposr" in j["engine"]


def post_nome(j):
    return re.sub(r"[^\w -]", "_", j.get("name") or j["id"])[:40] or j["id"]


banchi = officina.installa(app, CFG, ENGINES, JOBS.parent / "officina", lavoro_per_officina)


def up_of(eid):
    c = ENGINES.get(eid, {})
    return c.get("up_axis", "y")


def post_cfg(eid):
    return dict(CFG.get("postprocess") or {}, **(ENGINES.get(eid, {}).get("postprocess") or {}))


def last_duration(engine):
    done = [j for j in jobs.values() if j.get("engine") == engine and j.get("generate_s") and j.get("status") == "done"]
    if not done:
        return None
    return max(done, key=lambda j: j["created"])["generate_s"]


# ------------------------------------------------------------------ niente stop durante il calcolo
class Sveglio:
    """Tiene sveglio il computer finché il motore calcola. Sul Mac con il coperchio chiuso e senza
    alimentatore e monitor esterno lo stop arriva lo stesso: lì serve tenere il coperchio aperto."""

    def __init__(self, pid):
        self.p = None
        if MAC and shutil.which("caffeinate"):
            # -i: niente stop per inattività; -s: niente stop con l'alimentatore; -w: finché vive il motore
            self.p = subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(pid)])
        elif WIN:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED

    def stop(self):
        if self.p and self.p.poll() is None:
            self.p.terminate()
        if WIN:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def kill_tree(p):
    if p.poll() is not None:
        return
    try:
        if WIN:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        else:
            os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        p.kill()


# ------------------------------------------------------------------ esecuzione
TQDM_PCT = re.compile(r"(\d{1,3})%\|")
TQDM_N = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")
MESH_EXT = (".glb", ".gltf", ".obj", ".ply", ".stl", ".off")


def prepare_photo(src: Path) -> Path:
    """Come il vecchio server del Mac: foto girata secondo l'EXIF del telefono, RGB, lato massimo 2048, PNG.
    Senza questo una foto in verticale può arrivare al motore coricata."""
    from PIL import Image, ImageOps
    dst = src.with_name(src.stem + "_motore.png")
    if not dst.exists():
        img = ImageOps.exif_transpose(Image.open(src))
        img = img.convert("RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB")
        img.thumbnail((2048, 2048))
        img.save(dst)
    return dst


def command(j, c, d, img=None, testa=False):
    """Riga di comando del motore e cartella di lavoro. [img] = una foto già pronta (le teste a parte), altrimenti quella del lavoro."""
    img = str(img or prepare_photo(d / j["inputs"][j["main"]]))
    if c["kind"] == "worker":
        cc = {k: v for k, v in c.items() if k not in ("kind", "worker", "legacy")}
        if j.get("gpu") == "no":
            cc["scheda_video"] = "no"
        cmd = [xp(c["python"]), str(ROOT / c["worker"]), "--image", img, "--out", str(d / "grezzo.glb"),
               "--config", json.dumps(cc)]
        return cmd, xp(c.get("repo") or c.get("cwd")) or str(ROOT)
    outdir = d / "motore"
    outdir.mkdir(exist_ok=True)
    args = [str(a).replace("{image}", img).replace("{outdir}", str(outdir)).replace("{job}", str(d))
            for a in c.get("args", [])]
    if completo(c):   # le teste rifatte a parte sono un ritocco: una forma sola
        args += ["--forme", str(1 if testa else quante_forme(c))]
    return [xp(c["python"])] + args, xp(c.get("cwd")) or str(ROOT)


def find_mesh(d, c):
    if c["kind"] == "worker":
        p = d / "grezzo.glb"
        return p if p.exists() else None
    found = [p for p in (d / "motore").rglob("*") if p.suffix.lower() in MESH_EXT and p.stat().st_size > 0]
    if not found:
        return None
    # preferisce il formato indicato nel config, poi il più recente
    pref = c.get("output_ext")
    if pref:
        found.sort(key=lambda p: (p.suffix.lower() != pref, -p.stat().st_mtime))
    else:
        found.sort(key=lambda p: -p.stat().st_mtime)
    src = found[0]
    dst = d / ("grezzo" + src.suffix.lower())
    shutil.copyfile(src, dst)
    return dst


MAX_RIFAI_S = 40 * 60    # una lastra si rifà da sola solo se il motore è abbastanza veloce: tre ore in più si chiedono, non si prendono


def completo(c):
    """Motore TripoSG del PC: fa più forme e rifinisce la migliore come l'app (pc/rifinisci.py). «Foto intera» no: senza scontorno non si
    può confrontare con la foto. Si spegne con "forme": 0 in config.json."""
    return (c["kind"] == "comando" and any(str(a).replace("\\", "/").rsplit("/", 1)[-1] == "motore_triposg.py" for a in c.get("args", []))
            and str((c.get("env") or {}).get("FOTO3D_SCONTORNO", "si")).strip().lower() not in ("no", "0", "off") and quante_forme(c) > 0)


def quante_forme(c):
    """Quattro con una scheda da 8 GB in su ("vram_gb" in config.json); una sola, rifinita lo stesso, dove ognuna costa troppo tempo."""
    return max(0, min(8, int(c.get("forme", CFG.get("forme", 4 if float(CFG.get("vram_gb") or 0) >= 8 else 1)))))


def con_sagoma(j, d):
    """La foto con la sagoma mandata dall'app come trasparenza: motore e rifinitura lavorano sullo stesso soggetto che si vede nell'app.
    None = niente sagoma (o non è di questa foto): scontorna il motore."""
    try:
        import numpy as np
        from PIL import Image
        im, al = Image.open(prepare_photo(d / j["inputs"][j["main"]])), Image.open(d / "maschera.png").convert("L")
        if im.mode != "RGB" or abs(al.width / al.height - im.width / im.height) > .02 * im.width / im.height:
            return None
        al = al.resize(im.size, Image.BILINEAR)
        if not .01 < (np.asarray(al) > 127).mean() < .99:
            return None
        im.putalpha(al)
        im.save(d / "con_sagoma.png")
        return d / "con_sagoma.png"
    except Exception:
        return None


def run_one(jid):
    j = jobs[jid]
    eid = j["engine"]
    c = ENGINES[eid]
    d = jdir(jid)
    j.update(status="running", started=time.time(), beat=time.time(), step="Controllo la foto", progress=0.0,
             eta_until=None, error=None)
    save(j)
    if c.get("controllo_foto", True):
        try:
            from PIL import Image
            from controllo_foto import verifica_foto
            from PIL import ImageOps
            if (why := verifica_foto(ImageOps.exif_transpose(Image.open(d / j["inputs"][j["main"]])))):
                raise RuntimeError(why)
        except ImportError:
            pass
    j["avvisi_teste"] = []
    intera = str((c.get("env") or {}).get("FOTO3D_SCONTORNO", "si")).strip().lower() in ("no", "0", "off")
    mesh = lancia(jid, c, d, con_sagoma(j, d) if completo(c) or (j.get("scontornata") and not intera) else None)
    mesh = senza_lastra(jid, c, d, mesh)
    j["raw"] = mesh.name
    if (nuova := teste_a_parte_su(jid, c, d, mesh)):
        j["raw"] = nuova.name
    j["step"] = "Rifinitura e misure"
    j["progress"] = max(j.get("progress", 0), 0.96)
    j["result"] = rifinisci(j)
    for f in ("campo.f32", "normali.f32", "maschera.f32", "mesh.bin"):   # servivano solo alla rifinitura: 240 MB a lavoro
        for p in d.rglob(f):
            p.unlink(missing_ok=True)


def senza_lastra(jid, c, d, mesh):
    """Se il motore ha preso tutta la foto per l'oggetto (una lastra con lo sfondo in rilievo) lo si rifà una volta con lo sfondo tolto,
    con la sagoma mandata dall'app o, se manca, con quella fatta dal motore. Qualunque intoppo: resta il modello di prima. Si spegne con "rifai_lastra": false in config.json."""
    j = jobs[jid]
    dell_app = (d / "maschera.png").exists()
    if not ((dell_app or (d / "ritaglio.png").exists()) and CFG.get("rifai_lastra", True) and c.get("rifai_lastra", True)):
        return mesh
    try:
        import numpy as np
        from PIL import Image
        foto = Image.open(prepare_photo(d / j["inputs"][j["main"]]))
        al = Image.open(d / "maschera.png").convert("L") if dell_app else Image.open(d / "ritaglio.png").convert("RGBA").getchannel("A")
        if foto.mode != "RGB" or abs(al.width / al.height - foto.width / foto.height) > .02 * foto.width / foto.height:
            return mesh
        al = al.resize(foto.size, Image.BILINEAR)
        si = np.asarray(al) > 127
        if not post.lastra(mesh, up_of(j["engine"]), foto.size, si):
            return mesh
        durata = time.time() - j["started"]
        if durata > MAX_RIFAI_S:
            j["avvisi_teste"].append("Il motore ha preso tutta la foto per l'oggetto e ha fatto una lastra: rifai con un motore che toglie lo sfondo")
            return mesh
        ys, xs = np.nonzero(si)
        foto.putalpha(al)
        png = d / "senza_sfondo.png"
        foto.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)).save(png)
        prima = mesh.with_name("lastra" + mesh.suffix)
        shutil.copyfile(mesh, prima)
        j.update(progress=0.0, eta_until=None)
        try:
            # un altro seme e, per Hunyuan, il caricamento sicuro: se il guasto era lì non si ripete
            nuova = lancia(jid, dict(c, seed=int(c.get("seed", 1234)) + 1, dritto_sulla_scheda=False), d, png, "Rifaccio senza sfondo")
        except Exception as e:
            print(f"{jid} senza sfondo: {e}", flush=True)
            shutil.copyfile(prima, mesh)
            return mesh
        j["avvisi_teste"].append("Con lo sfondo era venuta una lastra: rifatto con lo sfondo tolto")
        return nuova
    except Exception:
        import traceback
        traceback.print_exc()
        return mesh


def rifinisci(j):
    r = post.finish(jdir(j["id"]), j["params"], j.get("raw", "grezzo.glb"), up_of(j["engine"]), post_cfg(j["engine"]))
    r["avvisi"] = list(j.get("avvisi_teste") or []) + r["avvisi"]
    return r


def teste_a_parte_su(jid, c, d, mesh):
    """Le teste piccole rifatte da sole con lo stesso motore. Qualunque intoppo: resta il modello di prima, con un avviso."""
    j = jobs[jid]
    if not (j.get("teste", True) and CFG.get("teste_a_parte", True) and c.get("teste_a_parte", True)):
        return None
    j.update(step="Teste a parte", progress=0.0, eta_until=None)
    try:
        if (why := teste.manca()):
            j["avvisi_teste"].append(f"Teste a parte saltate: {why}")
            return None

        def fase(t, p):
            j.update(step=t, progress=p, beat=time.time())

        def genera(png, nome):
            dd = d / "teste" / nome
            dd.mkdir(parents=True, exist_ok=True)
            try:
                return lancia(jid, c, dd, png, j["step"].split(":")[0], testa=True)
            except Exception as e:
                print(f"{jid} {nome}: {e}", flush=True)
                return None
        (d / "teste").mkdir(exist_ok=True)
        nuova, avvisi, rap = teste.rifai(prepare_photo(d / j["inputs"][j["main"]]), mesh, up_of(j["engine"]), d / "teste", genera, fase,
                                         d / "maschera.png", c.get("fronte"))
        (d / "teste.json").write_text(json.dumps(rap, ensure_ascii=False, indent=1), encoding="utf-8")
        j["avvisi_teste"] += avvisi
        if nuova is None:
            return None
        dst = d / "grezzo_teste.glb"
        shutil.copyfile(nuova, dst)
        return dst
    except Exception as e:
        import traceback
        traceback.print_exc()
        j["avvisi_teste"].append(f"Teste a parte non riuscite ({e.__class__.__name__}: {str(e)[:120]}): resta il modello intero")
        return None


# TripoSR e TripoSG restano accesi fra un lavoro e l'altro (pc/resta.py). Uno solo alla volta, per la memoria.
acceso: dict = {}     # {"chiave": ..., "p": processo, "ultimo": istante}
acceso_lock = threading.Lock()
RESTA = ("motore_triposr.py", "motore_triposg.py")


def resta_acceso(c, cmd):
    return (not MAC and c["kind"] == "comando" and len(cmd) > 2 and c.get("resta_acceso", CFG.get("resta_acceso", True))
            and Path(cmd[1]).name in RESTA and (ROOT / "pc" / "resta.py").exists())


def spegni():
    """Chiude il motore rimasto acceso e libera la sua memoria."""
    p = acceso.pop("p", None)
    acceso.clear()
    if p and p.poll() is None:
        kill_tree(p)
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            pass


def motore_acceso(cmd, cwd, env, kw):
    chiave = (cmd[0], cmd[1], cwd, env.get("HF_HOME"))
    p = acceso.get("p")
    if not (p and p.poll() is None and acceso.get("chiave") == chiave):
        spegni()
        p = subprocess.Popen([cmd[0], str(ROOT / "pc" / "resta.py"), cmd[1]], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace", env=env, cwd=cwd, **kw)
        acceso.update(chiave=chiave, p=p)
    p.stdin.write(json.dumps({"argv": cmd[2:], "env": env}) + "\n")
    p.stdin.flush()
    return p


def lancia(jid, c, d, img=None, titolo="", testa=False):
    """Fa girare il motore su una foto e torna la mesh; l'avanzamento va nel lavoro [jid]. Errore se il motore si ferma."""
    j = jobs[jid]
    cmd, cwd = command(j, c, d, img, testa)
    primo = f"{titolo}: " if titolo else ""
    j["step"] = primo + "Avvio del motore"
    j.update(barra=False, eta_until=None)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if WIN:   # i file provvisori dei motori stanno col server, non nella cartella temporanea di C:
        provv = ROOT / "cache" / "tmp"
        provv.mkdir(parents=True, exist_ok=True)
        env.update(TEMP=str(provv), TMP=str(provv))
    if MAC:
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # operazioni che MPS non ha: sul processore, non errore
    if completo(c):
        env.update(strumenti.ambiente(CFG, teste.MODELLO, lambda t: j.update(step=t, beat=time.time())))
    env.update({k: str(v) for k, v in (c.get("env") or {}).items()})
    log = (d / "motore.log").open("w", encoding="utf-8")
    log.write("$ " + " ".join(cmd) + "\n")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    resta = resta_acceso(c, cmd)
    if resta:
        p = motore_acceso(cmd, cwd, env, kw)
    else:
        spegni()    # gli altri motori vogliono la memoria tutta per loro
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace", env=env, cwd=cwd, **kw)
    procs[jid] = p
    sveglio = Sveglio(p.pid)
    limite = float(c.get("timeout_s") or 0)
    scaduto = threading.Event()

    def scadenza():
        scaduto.set()
        kill_tree(p)
    timer = threading.Timer(limite, scadenza) if limite > 0 else None
    if timer:
        timer.daemon = True
        timer.start()
    fasi = max(1, int(c.get("fasi", 1)))
    bar, last_pct = 0, 0.0
    last_err, err_msg = "", ""
    fine = None
    try:
        for raw in p.stdout:
            if resta and raw.startswith("@FINE "):
                fine = int(raw.split()[1])
                break
            log.write(raw)
            log.flush()
            j["beat"] = time.time()
            for line in (x.strip() for x in raw.replace("\r", "\n").split("\n")):
                if not line:
                    continue
                for tag in ("@PROG ", "@ETA ", "@ERR ", "@AVVISO "):
                    k = line.find(tag)
                    if k > 0:
                        line = line[k:]
                if line.startswith("@PROG "):
                    parts = line.split(" ", 2)
                    try:
                        j["progress"] = float(parts[1])
                    except ValueError:
                        pass
                    if len(parts) > 2:
                        j["step"] = primo + parts[2]
                elif line.startswith("@ETA "):
                    try:
                        j["eta_until"] = time.time() + int(line.split()[1])
                    except ValueError:
                        pass
                elif line.startswith("@ERR "):
                    err_msg = line[5:]
                elif line.startswith("@AVVISO "):
                    if not testa:
                        j["avvisi_teste"].append(line[8:])
                elif c["kind"] == "comando" and (m := TQDM_PCT.search(line)):
                    # barre di tqdm: quando la percentuale riparte da capo è cominciata la fase dopo
                    pct = int(m.group(1)) / 100
                    if pct + 0.3 < last_pct and bar + 1 < fasi:
                        bar += 1
                    last_pct = pct
                    j["barra"] = True
                    j["progress"] = min(0.95, (bar + pct) / fasi)
                    n = TQDM_N.search(line)
                    passo = f" · passo {n.group(1)} di {n.group(2)}" if n else ""
                    j["step"] = primo + (f"Calcolo, fase {bar + 1} di {fasi}" if fasi > 1 else "Calcolo") + f" {int(pct * 100)}%{passo}"
                else:
                    last_err = line
        if fine is None:
            rc = p.wait()
        else:
            rc = fine
            acceso["ultimo"] = time.time()
            if rc != 0:   # il processo sta uscendo: il prossimo lavoro ne parte uno nuovo
                spegni()
    finally:
        if timer:
            timer.cancel()
        sveglio.stop()
        procs.pop(jid, None)
        log.close()
    if err_msg:
        raise RuntimeError(err_msg)
    if scaduto.is_set():
        raise RuntimeError(f"{c['label']} ha superato il tempo massimo ({fmt_dur(limite)}): fermato. "
                           f"Si può alzare \"timeout_s\" in config.json")
    if rc in (-9, 137) and not WIN:
        raise RuntimeError(f"Il {NOME} ha finito la memoria e il sistema ha chiuso {c['label']}. "
                           "Chiudi gli altri programmi o usa la versione più leggera del motore")
    mesh = find_mesh(d, c)
    if rc != 0 or mesh is None:
        rel = os.path.relpath(d / "motore.log", JOBS.parent)
        raise RuntimeError(f"{c['label']} si è fermato (codice {rc}): {last_err[-300:]} (dettagli in {rel})")
    return mesh


def loop():
    while True:
        wake.wait(5)
        wake.clear()
        if not queue and acceso and time.time() - acceso.get("ultimo", 0) > float(CFG.get("spegni_dopo_s") or 900):
            spegni()
        while True:
            with lock:
                if not queue:
                    break
                jid = queue[0]
            j = jobs[jid]
            try:
                run_one(jid)
                j.update(status="done", step="Pronto", progress=1.0,
                         generate_s=int(time.time() - j["started"]), error=None)
            except Exception as e:
                j.update(status="error", error=str(e) or e.__class__.__name__, step="Errore")
            with lock:
                if jid in queue:
                    queue.remove(jid)
            save(j)


def heartbeat():
    # durante il caricamento dei pesi il motore può tacere a lungo: il battito lo dà il processo vivo
    while True:
        time.sleep(20)
        for jid, p in list(procs.items()):
            if p.poll() is None and jid in jobs:
                jobs[jid]["beat"] = time.time()


def mount_mobile():
    """File dei modelli per il telefono («Scarica modello dal Mac»), se ci sono."""
    from fastapi.staticfiles import StaticFiles
    for cand in [CFG.get("mobile_dir"), ROOT / "mobile", "~/foto3d/mobile"]:
        if cand and Path(xp(cand)).is_dir():
            app.mount("/mobile", StaticFiles(directory=xp(cand)), name="mobile")
            return xp(cand)
    return None


def start():
    load_jobs()
    threading.Thread(target=loop, daemon=True).start()
    threading.Thread(target=heartbeat, daemon=True).start()
    if queue:
        wake.set()


if __name__ == "__main__":
    import uvicorn

    print(f"Foto3D server {VERSIONE} · {NOME} · config {CFG_PATH}", flush=True)
    if not ENGINES:
        print("Nessun motore in config.json: il server parte ma l'app non vedrà motori.", flush=True)
    check_envs()
    mob = mount_mobile()
    if mob:
        print(f"  File per il telefono: {mob}", flush=True)
    start()
    print(f"\n  CODICE PER L'APP: {CODICE}   (Opzioni > {'Mac' if MAC else 'PC'} > Codice, una volta sola)\n", flush=True)
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(CFG.get("porta") or (8000 if MAC else 8010))
    threading.Thread(target=mostra_lavori, daemon=True).start()
    pagina = f"http://localhost:{port}/stato"
    print(f"  LAVORI IN DIRETTA (su questo computer): {pagina}\n", flush=True)
    if WIN:   # si apre da sola nel browser, appena il server ascolta
        import webbrowser
        t = threading.Timer(2, webbrowser.open, (pagina,))
        t.daemon = True
        t.start()
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
