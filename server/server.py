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

Fermare e spegnere: un lavoro si ferma da chiunque abbia il codice (telefono o PC) con /api/jobs/{id}/ferma; il server si spegne con
/api/spegni e chi era a metà riparte alla prossima accensione. Per riaccenderlo a distanza c'è guardiano.py, che è facoltativo.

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

import identita
import libreria
import mani
import officina
import post
import strumenti
import teste

for _u in (sys.stdout, sys.stderr):      # con la finestra nascosta Windows scrive in cp1252: un carattere che non ha fermava il lavoro
    try:
        _u.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
VERSIONE = "2026.12.30.1"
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
    if officina.JAR.exists():       # quelli del telefono che non hanno bisogno della scheda video
        # «busto» e «mini» (Somiglianza) il server li sa fare, ma provati il 27/12/2026 escono peggio di Hunyuan e TRELLIS.2: si accendono solo
        # con "officina": {"busto": {"enabled": true}} in config.json
        for eid, label, note, acceso_di_serie in (("busto", "Somiglianza – busto", "Un busto dai punti del viso · serve un viso di fronte", False),
                                                  ("mini", "Somiglianza – mini figura", "Testa somigliante su un corpo da statuina", False),
                                                  ("meccanico", "Pezzo meccanico", "Viti, dadi, perni e boccole visti di lato · scrivi la misura vera", True)):
            out[eid] = {"kind": "officina", "label": label, "note": note, "python": sys.executable, "up_axis": "z", "teste_a_parte": False, "del_telefono": True, "enabled": acceso_di_serie,
                        **((CFG.get("officina") or {}).get(eid) or {})}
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
    if request.url.path not in ("/api/salute", "/api/chi") and not locale and not autorizzato(request):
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
chiusura = threading.Event()      # il server si sta spegnendo: i lavori a metà restano da riprendere, non diventano errori


class Fermato(BaseException):
    """Lavoro fermato da qualcuno o server che si spegne. Non è una Exception: i passaggi facoltativi («qualunque intoppo: resta il
    modello di prima») non la devono scambiare per un loro intoppo e andare avanti."""


def vivo(jid):
    """Da chiamare fra un passaggio e l'altro: se il lavoro è stato fermato si esce da lì."""
    if chiusura.is_set() or jobs[jid].get("ferma"):
        raise Fermato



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
def config(tutti: str = ""):
    """[tutti]=1: anche i motori che l'app del telefono ha già dentro (la pagina del PC li chiede, l'app no)."""
    return {
        "name": NOME, "version": VERSIONE, "platform": sys.platform, "puo": ["ferma", "spegni", "chiave"],
        "engines": [{"id": e, "label": ENGINES[e]["label"], "note": engine_note(e), "teste": teste_di_serie(ENGINES[e]),
                     "colori": any("motore_trellis2" in str(a) for a in ENGINES[e].get("args", [])), "attrezzo": ENGINES[e]["kind"] == "officina"}
                    for e in available() if tutti or not ENGINES[e].get("del_telefono")],
    }


def teste_di_serie(c):
    """Le teste a parte si fanno se nessuno dice niente? Lo decide config.json, in alto o motore per motore (TRELLIS.2: no)."""
    return bool(CFG.get("teste_a_parte", True) and c.get("teste_a_parte", True))


@app.get("/api/salute")
def salute(request: Request):
    """Stato del server per controlli a mano dal browser: coda, spazio libero, motori. I lavori solo con il codice."""
    free = shutil.disk_usage(JOBS).free / 2**30
    run = [j for j in jobs.values() if j.get("status") == "running"]
    return {"name": NOME, "version": VERSIONE, "platform": sys.platform, "coda": len(queue),
            "in_corso": [{"id": j["id"], "motore": j["engine"], "fase": j.get("step")} for j in run] if autorizzato(request) else len(run),
            "spazio_libero_gb": round(free, 1),
            "motori": {e: (env_problem(e) or "pronto") for e in available()}}


@app.get("/api/chi")
def chi(request: Request, n: str = ""):
    """L'app cerca questo computer sulla rete e controlla che sia lui, prima di mandargli il codice (identita.py)."""
    ip, porta = request.scope.get("server") or ("", 0)
    if not (r := identita.rispondi("foto3d", liscio(CODICE), n, ip, porta or 0)):
        raise HTTPException(400, "Numero non valido")
    return r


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


def con_chiave(chiave):
    return next((j["id"] for j in list(jobs.values()) if j.get("chiave") == chiave), None) if chiave else None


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
    viste: str = Form(""),          # una per foto: 0 non so, 1 sinistra del soggetto, 2 destra, 3 dietro
    occhi: str = Form("auto"),      # «no» = gli occhi del modello a colori restano come li dipinge il motore; «auto» = come dice config.json
    bocca: str = Form("auto"),      # lo stesso per la bocca
    naso: str = Form("auto"),       # e per il naso
    orecchie: str = Form("auto"),   # e per le orecchie (orecchie.py)
    peli: str = Form("auto"),       # e per capelli, barba e baffi a ciocche (peli.py)
    fisionomia: str = Form("auto"), # e per le proporzioni del viso, riportate a quelle della foto (fisionomia.py)
    viso_stampa: str = Form("auto"),     # «si» = naso, bocca e occhi veri anche dentro a STL e 3MF; «auto» = come dice config.json (di serie no)
    colori: str = Form("no"),       # «si» = colori dalle foto, se il motore non li dà già (l'app del telefono se li fa da sola)
    chiave: str = Form(""),         # uguale quando l'app ripete un invio di cui non ha avuto risposta: il lavoro è lo stesso, non un doppione
):
    if (gia := con_chiave(chiave)):
        return {"id": gia}
    if chiusura.is_set():
        raise HTTPException(503, f"Il server del {NOME} si sta spegnendo")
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
        dati = await f.read()
        est = "png" if dati[:4] == b"\x89PNG" and i else "jpg"     # le foto in più arrivano già ritagliate, con la trasparenza
        p = d / f"input_{i}.{est}"
        p.write_bytes(dati)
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
        "viste": [int(x) if x.strip() in ("1", "2", "3") else 0 for x in (viste.split(",") + [""] * len(names))[:len(names)]],
        "colori": colori.strip().lower() not in ("no", "off", "false", "0"),
        "occhi": None if (o := occhi.strip().lower()) == "auto" else o not in ("no", "off", "false", "0"),
        "bocca": None if (o := bocca.strip().lower()) == "auto" else o not in ("no", "off", "false", "0"),
        "naso": None if (o := naso.strip().lower()) == "auto" else o not in ("no", "off", "false", "0"),
        "orecchie": None if (o := orecchie.strip().lower()) == "auto" else o not in ("no", "off", "false", "0"),
        "peli": None if (o := peli.strip().lower()) == "auto" else o not in ("no", "off", "false", "0"),
        "fisionomia": None if (o := fisionomia.strip().lower()) == "auto" else o not in ("no", "off", "false", "0"),
        "viso_stampa": None if (o := viso_stampa.strip().lower()) == "auto" else o not in ("no", "off", "false", "0"),
        "step": "In coda", "progress": 0.0,
        "gpu": "no" if gpu.strip().lower() in ("no", "off", "false", "0") else "auto",
        # «si» = chieste apposta, valgono anche dove di serie sono spente; «auto» = come dice config.json
        "teste": "si" if (t := teste_a_parte.strip().lower()) in ("si", "sì", "on", "true", "1") else t not in ("no", "off", "false", "0"),
    }
    with lock:
        gia = con_chiave(chiave)
        if not gia:
            j["chiave"] = chiave
            jobs[jid] = j
            save(j)
            queue.append(jid)
    if gia:
        shutil.rmtree(d, ignore_errors=True)
        return {"id": gia}
    wake.set()
    return {"id": jid}


@app.get("/api/jobs")
def elenco():
    """I lavori fatti, dal più recente: per riaprirli."""
    out = []
    for j in sorted(jobs.values(), key=lambda j: -j["created"])[:200]:
        r = j.get("result") or {}
        out.append({"id": j["id"], "nome": j.get("name") or j["id"], "motore": ENGINES.get(j["engine"], {}).get("label", j["engine"]), "stato": j["status"],
                    "quando": int(j["created"]), "mm": r.get("dimensioni_mm"), "sagoma": r.get("sagoma"), "colori": "modello_colori.glb" in (r.get("files") or [])})
    return {"lavori": out}


@app.get("/api/jobs/{jid}")
def status(jid: str):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Lavoro sconosciuto")
    out = {k: j.get(k) for k in ("id", "status", "step", "error", "result", "generate_s", "name", "engine")}
    out["fermato"] = bool(j.get("fermato"))
    out["foto"] = [{"vista": v, "file": n} for v, n in zip(j.get("viste") or [0] * len(j["inputs"]), j["inputs"])]
    with lock:
        out["queue_pos"] = queue.index(jid) if (jid in queue and j["status"] == "queued") else 0
    if j["status"] == "running":
        el = time.time() - j["started"]
        out["elapsed_s"] = int(el)
        out["heartbeat_age_s"] = int(time.time() - j.get("beat", j["started"]))
        pr = j.get("progress", 0.0)
        typ = None if j.get("dopo") else last_duration(j["engine"])      # un ritocco non dura quanto il modello intero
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


def segna_fermato(j):
    """Com'era prima, se un modello c'era già (teste, mani o colori chiesti dopo); se no fermato, con scritto da chi."""
    chi = j.get("ferma") or f"dal {NOME}"
    if j.get("result"):
        j.pop("azione", None)
        j["result"]["avvisi"] = [f"Ritocco fermato {chi}: resta il modello di prima"] + j["result"].get("avvisi", [])
        j.update(status="done", step="Pronto", progress=1.0, error=None)
        if (t := j.pop("tieni_tempo", None)):
            j["generate_s"] = t
    else:
        j.update(status="error", step="Fermato", error=f"Fermato {chi}", fermato=True)


def chiudi_motore(jid):
    if (p := procs.get(jid)):
        kill_tree(p)


@app.post("/api/jobs/{jid}/ferma")
def ferma(jid: str, da: str = Form("")):
    """Ferma un lavoro in corso o in coda. [da]: chi lo chiede, per dirlo dall'altra parte («dal telefono», «dal PC»)."""
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Lavoro sconosciuto")
    with lock:
        if j["status"] not in ("queued", "running"):
            return {"ok": True, "status": j["status"]}      # era già finito: non è un errore
        j["ferma"] = re.sub(r"[^\w .'-]", "", da)[:40].strip() or f"dal {NOME}"
        if j["status"] == "queued" and jid in queue:
            queue.remove(jid)
            segna_fermato(j)
            save(j)
            return {"ok": True, "status": j["status"]}
    j["step"] = "Mi fermo"
    chiudi_motore(jid)
    return {"ok": True, "status": "running"}


@app.post("/api/accendi")
def accendi():
    """La stessa richiesta che si fa al guardiano quando il server è spento: qui è già acceso."""
    return {"ok": True, "stato": "acceso"}


@app.post("/api/spegni")
def spegni_server(comunque: str = Form("no")):
    """Spegne il server. Con un calcolo in corso serve «comunque=si»; quel lavoro e la coda ripartono alla prossima accensione."""
    with lock:
        vivi = [j for j in jobs.values() if j["status"] in ("queued", "running")]
        if (vivi or officina.occupata()) and comunque != "si":
            raise HTTPException(409, f"Il {NOME} sta lavorando" + (f" ({len(vivi)} fra in corso e in coda)" if vivi else ""))
        chiusura.set()
        for j in vivi:
            if j.get("dopo") or j.get("azione"):
                j["ferma"] = "spegnendo il server"
                j.pop("dopo", None)
                segna_fermato(j)
                j.pop("ferma")
            else:
                j.update(status="queued", step="Riparte quando si riaccende il server", progress=0.0, eta_until=None)
            save(j)
    threading.Thread(target=esci, daemon=True).start()
    return {"ok": True, "ripartono": sum(j["status"] == "queued" for j in vivi)}


def esci():
    time.sleep(.5)       # la risposta deve arrivare a chi ha chiesto
    print(f"\n{time.strftime('%H:%M:%S')}  Server spento a comando.", flush=True)
    for jid in list(procs):
        chiudi_motore(jid)
    spegni()
    os._exit(0)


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
    if j["status"] in ("queued", "running"):
        raise HTTPException(409, "Sto già lavorando su questo modello")
    j["params"] = post.params(dim_mm, dim_axis, flat_base, base_cut_mm, rotate)
    if not j.get("result") or j["engine"] not in ENGINES:
        j["result"] = rifinisci(j)
        save(j)
        return {"ok": True}
    # in coda come gli altri ritocchi: rifare occhi, naso e bocca prende un minuto, e il telefono dopo dieci secondi senza risposta si arrendeva
    j["azione"] = {"misure": True}
    j.pop("ferma", None)
    j.update(status="queued", step="In coda", progress=0.0)
    with lock:
        save(j)
        queue.append(jid)
    wake.set()
    for _ in range(60):      # se bastano pochi secondi la risposta arriva a cose fatte, come prima
        if j["status"] not in ("queued", "running"):
            break
        time.sleep(.1)
    return {"ok": True, "finito": j["status"] == "done"}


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
    pelle = d / "modello_colori.glb" if "modello_colori.glb" in r["files"] else None
    return d / "modello.stl", max(r["dimensioni_mm"]), post_nome(j), soggetto_del_lavoro(j), "triposr" in j["engine"], pelle


def post_nome(j):
    return re.sub(r"[^\w -]", "_", j.get("name") or j["id"])[:40] or j["id"]


lib = libreria.installa(app, JOBS.parent / "libreria", ENGINES)
banchi = officina.installa(app, CFG, ENGINES, JOBS.parent / "officina", lavoro_per_officina, lib)


@app.post("/api/jobs/{jid}/rifai")
async def rifai(jid: str, teste: str = Form("no"), mani: str = Form("no"), colori: str = Form("no"), viste: str = Form(""), occhi: str = Form(""),
                bocca: str = Form(""), naso: str = Form(""), orecchie: str = Form(""), peli: str = Form(""), fisionomia: str = Form(""), viso_stampa: str = Form(""), files: list[UploadFile] = File([])):
    """Sul modello già pronto, che resta se qualcosa va storto: teste a parte, mani a parte, colori dalle foto (con altre foto, se arrivano).
    [occhi], [bocca], [naso], [orecchie], [peli], [fisionomia] = «si» o «no»: rimette o toglie gli occhi a strati, la bocca vera, il naso vero, le orecchie vere, capelli e barba a ciocche o le proporzioni della foto, dal modello a colori;
    [viso_stampa] = li mette o li toglie dal modello da stampare."""
    j = jobs.get(jid)
    if not j or not j.get("result"):
        raise HTTPException(404, "Questo lavoro non ha ancora un modello")
    if j["status"] in ("queued", "running"):
        raise HTTPException(409, "Sto già lavorando su questo modello")
    if (bad := env_problem(j["engine"])) and "si" in (teste, mani):
        raise HTTPException(503, bad)
    d = jdir(jid)
    if files:       # le foto in più si sostituiscono tutte insieme
        j["inputs"], j["viste"] = [j["inputs"][j["main"]]], [0]
        j["main"] = 0
        for i, (f, x) in enumerate(zip(files, viste.split(",") + [""] * len(files)), 1):
            dati = await f.read()
            est = "png" if dati[:4] == b"\x89PNG" else "jpg"
            p = d / f"altra_{int(time.time())}_{i}.{est}"
            p.write_bytes(dati)
            j["inputs"].append(p.name)
            j["viste"].append(int(x) if x.strip() in ("1", "2", "3") else 0)
    if occhi in ("si", "no"):
        j["occhi"] = occhi == "si"
    if bocca in ("si", "no"):
        j["bocca"] = bocca == "si"
    if naso in ("si", "no"):
        j["naso"] = naso == "si"
    if orecchie in ("si", "no"):
        j["orecchie"] = orecchie == "si"
    if peli in ("si", "no"):
        j["peli"] = peli == "si"
    if fisionomia in ("si", "no"):
        j["fisionomia"] = fisionomia == "si"
    if viso_stampa in ("si", "no"):
        j["viso_stampa"] = viso_stampa == "si"
    j["azione"] = {"teste": teste == "si", "mani": mani == "si", "colori": colori == "si" or bool(files)}
    j.pop("ferma", None)
    j.update(status="queued", step="In coda", progress=0.0)
    with lock:
        save(j)
        queue.append(jid)
    wake.set()
    return {"ok": True}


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
    vivo(jid)
    eid = j["engine"]
    c = ENGINES[eid]
    d = jdir(jid)
    j.update(status="running", started=time.time(), beat=time.time(), step="Controllo la foto", progress=0.0,
             eta_until=None, error=None)
    save(j)
    if j.get("azione"):
        return dopo_il_modello(j, c, d)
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
    if c["kind"] == "officina":
        attrezzo(j, d)
        j["step"] = "Rifinitura e misure"
        j["result"] = rifinisci(j)
        return
    intera = str((c.get("env") or {}).get("FOTO3D_SCONTORNO", "si")).strip().lower() in ("no", "0", "off")
    mesh = lancia(jid, c, d, con_sagoma(j, d) if completo(c) or (j.get("scontornata") and not intera) else None)
    mesh = senza_lastra(jid, c, d, mesh)
    j["raw"] = mesh.name
    if (nuova := teste_a_parte_su(jid, c, d, mesh)):
        j["raw"] = nuova.name
    vivo(jid)
    (d / "colorato.glb").unlink(missing_ok=True)
    if j.get("colori", True):
        colora(j, c, d)
    vivo(jid)
    j["step"] = "Rifinitura e misure"
    j["progress"] = max(j.get("progress", 0), 0.96)
    j["result"] = rifinisci(j)
    for f in ("campo.f32", "normali.f32", "maschera.f32", "mesh.bin"):   # servivano solo alla rifinitura: 240 MB a lavoro
        for p in d.rglob(f):
            p.unlink(missing_ok=True)


def attrezzo(j, d):
    """Busto, mini figura e pezzo meccanico: li fa il codice dell'app, senza reti né scheda video."""
    from PIL import Image

    def dillo(t, p):
        vivo(j["id"])
        j.update(step=t, progress=round(.02 + .92 * p, 3), beat=time.time(), eta_until=None)
    quale, b, p = j["engine"], d / "motore", j["params"]
    b.mkdir(exist_ok=True)
    dillo("Preparo la foto", 0)
    im = Image.open(officina.senza_sfondo(ENGINES, [soggetto_del_lavoro(j)], dillo)[0]).convert("RGBA")
    officina.scrivi_argb(b / "foto_0.argb", im)
    if quale == "meccanico":
        r = officina.esegui(CFG, b, "meccanico", dillo, mm=p["dim_mm"], asse=p["dim_axis"])
    else:
        import numpy as np
        if (why := teste.manca()):
            raise RuntimeError(f"Per la somiglianza {why}")
        dillo("Cerco il viso", .02)
        with teste.Visi() as det:
            visi = det.cerca(np.asarray(prepara_bianco(im)))
        if not visi:
            raise RuntimeError("Nella foto non trovo un viso: per il busto serve una persona di fronte, con il viso visibile")
        max(visi, key=teste.largo).astype("<f4").tofile(b / "viso.f32")
        r = officina.esegui(CFG, b, "somiglianza", dillo, mini=int(quale == "mini"), testa=officina.testa(),
                            mm=p["dim_mm"] if p["dim_axis"] == "altezza" else None)
        if len(visi) > 1:
            r["note"].insert(0, f"Nella foto ci sono {len(visi)} visi: ho fatto il più grande")
    v, f, _ = officina.leggi_bin(b / "dopo.bin")
    import trimesh
    trimesh.Trimesh(v, f, process=False).export(d / "grezzo.stl")
    j["raw"] = "grezzo.stl"
    j["avvisi_teste"] = r["note"]
    if not p["dim_mm"]:      # ha già la sua misura vera: non si porta a 100 mm
        j["params"] = dict(p, dim_mm=float(np_ptp(v)), dim_axis="max")
    (b / "foto_0.argb").unlink(missing_ok=True)


def np_ptp(v):
    return (v.max(0) - v.min(0)).max()


def prepara_bianco(im):
    from PIL import Image
    b = Image.new("RGBA", im.size, "white")
    b.alpha_composite(im)
    return b.convert("RGB")


def dopo_il_modello(j, c, d):
    """Teste, mani e colori chiesti a modello finito. Se non riesce resta il modello di prima, e gli avvisi dicono perché."""
    a = j.pop("azione")
    j["dopo"] = True
    tempo, rifatte = j.get("generate_s"), False
    vecchi, j["avvisi_teste"] = [x for x in j.get("avvisi_teste") or [] if "a parte" not in x and "rifatt" not in x and "olori" not in x], []
    try:
        for cosa, f in (("teste", teste_a_parte_su), ("mani", mani_a_parte_su)):
            if a.get(cosa) and (nuova := f(j["id"], c, d, d / j.get("raw", "grezzo.glb"), chieste=True)):
                j["raw"], rifatte = nuova.name, True
            respira()
            vivo(j["id"])
        if a.get("colori") or (rifatte and "modello_colori.glb" in j["result"]["files"]):     # la forma è cambiata: i colori vanno rimessi
            colora(j, c, d, chiesti=True)
            respira()
        vivo(j["id"])
        j.update(step="Rifinitura e misure", progress=.96)
        j["avvisi_teste"] += vecchi
        j["result"] = rifinisci(j)
    finally:
        respira()
        j.pop("dopo", None)
        j["tempo_dopo"] = int(time.time() - j["started"])
        if tempo:
            j["tieni_tempo"] = tempo


def colora(j, c, d, chiesti=False):
    """I colori delle foto sul modello: sempre per i motori che fanno solo la forma; per TRELLIS.2 quando ci sono altre foto o teste rifatte."""
    gia = d / "motore" / "colorato.glb.pronto"
    ci_sono, nuova_forma = gia.exists(), j.get("raw") not in ("grezzo.glb", None)
    if ci_sono and not (chiesti or nuova_forma or len(j["inputs"]) > 1):
        return
    if (why := officina.manca(CFG)):
        j["avvisi_teste"].append(f"Colori dalla foto saltati: {why}")
        return

    def dillo(t, p):
        vivo(j["id"])
        j.update(step=f"Colori: {t[:1].lower() + t[1:]}", progress=round(.02 + .95 * p, 3), beat=time.time(), eta_until=None)
    try:
        dillo("Preparo le foto", 0)
        altre = [d / n for k, n in enumerate(j["inputs"]) if k != j["main"]]
        foto = officina.senza_sfondo(ENGINES, [soggetto_del_lavoro(j), *altre], dillo)
        viste = [0] + [v for k, v in enumerate(j.get("viste") or [0] * len(j["inputs"])) if k != j["main"]]
        r = officina.colora(CFG, d / "colori", d / j.get("raw", "grezzo.glb"), up_of(j["engine"]), foto, viste, d / "colorato.glb",
                            gia if ci_sono else None, dillo)
        j["sagoma"] = round(100 * r["foto"][0]["combacia"]) if r["foto"][0]["usata"] else None
        fuori = [x["vista"] for x in r["foto"][1:] if not x["usata"]]
        if fuori:
            j["avvisi_teste"].append(f"Colori: {len(fuori)} foto non combaciano con il modello e non sono state usate ({', '.join(fuori)})")
        elif altre:
            j["avvisi_teste"].append(f"Colori presi da {r['usate']} foto")
    except Exception as e:
        import traceback
        traceback.print_exc()
        j["avvisi_teste"].append(f"Colori dalla foto non riusciti: {str(e)[:160]}")


def pulita(mesh, d, nome):
    """Il corpo da cui si toglie il pezzo vecchio dev'essere un solido: via gli spigoli doppi e le briciole. Senza, il 27/12/2026 la testa
    nuova della sposa, dopo 13 minuti di calcolo, non si è saldata."""
    p = d / "teste" / f"{nome}.glb"
    m = post.load(mesh)
    if m.is_watertight:
        return mesh
    post.drop_crumbs(post.sciogli(m), []).export(p)
    return p


def mani_a_parte_su(jid, c, d, mesh, chieste=False):
    return parti_a_parte(jid, c, d, mesh, mani, "Mani a parte", "grezzo_mani.glb")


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


def occhi_su(j, r) -> list:
    """Il modello a colori da guardare: pelle senza puntini, viso nelle proporzioni della foto (fisionomia.py), occhi a strati (occhi.py), bocca, naso e orecchie veri (bocca.py, naso.py, orecchie.py), capelli e barba a ciocche (peli.py). Quello da stampare è a parte
    (viso_in_stampa). Torna gli avvisi."""
    d, strati, bocca, naso = jdir(j["id"]), j.get("occhi"), j.get("bocca"), j.get("naso")
    dst, fatto, note = d / "modello_colori.glb", d / "occhi.glb", d / "occhi.json"
    if "modello_colori.glb" not in r["files"]:
        return []
    strati, avvisi = CFG.get("occhi_a_strati", True) if strati is None else strati, []
    bocca = CFG.get("bocca_vera", True) if bocca is None else bocca
    naso = CFG.get("naso_vero", True) if naso is None else naso
    orecchi, peli = (CFG.get(c, True) if j.get(k) is None else j[k] for k, c in (("orecchie", "orecchie_vere"), ("peli", "peli_veri")))
    forma = CFG.get("fisionomia_foto", True) if j.get("fisionomia") is None else j["fisionomia"]
    try:
        import hashlib
        import occhi
        import teste
        if (strati or bocca or naso or orecchi or peli or forma) and (why := teste.manca()):
            strati, bocca, naso, orecchi, peli, forma, avvisi = False, False, False, False, False, False, [f"Fisionomia, occhi, naso, bocca, orecchie e capelli saltati: {why}"]
        with open(dst, "rb") as h:
            segno = [hashlib.file_digest(h, "sha1").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha1(h.read()).hexdigest(), bool(strati), occhi.VERSIONE, bool(bocca), bool(naso), bool(forma), bool(orecchi), bool(peli)]
        v = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
        if v.get("segno") != segno:      # cambiando solo misura o base i colori sono gli stessi: non si rifà
            fatto.unlink(missing_ok=True)

            def dillo(t, p):
                vivo(j["id"])
                if j["status"] == "running":
                    j.update(step=t, beat=time.time())
            _, a, rap = occhi.rifai(dst, fatto, prepare_photo(d / j["inputs"][j["main"]]), dillo, strati=strati, con_bocca=bocca, con_naso=naso, con_forma=forma, con_orecchie=orecchi, con_peli=peli)
            v = {"segno": segno, "avvisi": a, "rapporto": rap}
            note.write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
        if fatto.exists():
            shutil.copyfile(fatto, dst)
        fitti_agli_occhi(d, r, v.get("rapporto") or [])
        return avvisi + v["avvisi"]
    except Exception as e:
        if j.get("ferma"):
            raise
        import traceback
        traceback.print_exc()
        return avvisi + [f"Occhi, naso, bocca, orecchie e capelli non riusciti ({str(e)[:120]}): resta il modello a colori del motore"]


def fitti_agli_occhi(d, r, rapporto):
    """Triangoli più fitti attorno agli occhi nel modello da stampare. Il telefono ci mette i colori sui vertici, e su un viso piccolo l'occhio ne aveva otto: l'iride
    non ci stava. Se non riesce resta il modello com'è."""
    dove = [x["dove"] for v in rapporto for x in v.values() if isinstance(x, dict) and "dove" in x]
    if not dove or not (d / "posa.json").exists():
        return
    try:
        import numpy as np
        import occhi
        import trimesh
        m = occhi.occhi_fitti(trimesh.load(d / "modello.stl"), dove, np.array(json.loads((d / "posa.json").read_text(encoding="utf-8"))))
        m.export(d / "modello.stl.tmp", file_type="stl")
        (d / "modello.stl.tmp").replace(d / "modello.stl")
        r["facce"] = int(len(m.faces))
    except Exception:
        import traceback
        traceback.print_exc()


def viso_in_stampa(j):
    """Chi mette naso, bocca, occhi, orecchie e capelli dentro al modello da stampare (viso_stampa.py), per post.finish; None se non è acceso."""
    acceso = CFG.get("viso_in_stampa", False) if j.get("viso_stampa") is None else j["viso_stampa"]
    parti = {k: CFG.get(c, True) if j.get(x) is None else j[x] for k, x, c in (("occhi", "occhi", "occhi_a_strati"), ("bocca", "bocca", "bocca_vera"), ("naso", "naso", "naso_vero"),
                                                                             ("forma", "fisionomia", "fisionomia_foto"), ("orecchie", "orecchie", "orecchie_vere"), ("peli", "peli", "peli_veri"))}
    if not acceso or not any(parti.values()):
        return None

    def viso(m, T):
        d = jdir(j["id"])
        try:
            import viso_stampa
            if (why := viso_stampa.manca(CFG)):
                return m, [f"Viso rifatto nella stampa saltato: {why}"]

            def dillo(t, p):
                vivo(j["id"])
                if j["status"] == "running":
                    j.update(step=t, beat=time.time())
            pelle = next((c for c in (d / "colorato.glb", d / "motore" / "colorato.glb.pronto") if c.exists()), None)
            nuovo, nota, rap = viso_stampa.fondi(CFG, m, prepare_photo(d / j["inputs"][j["main"]]), d / "viso_stampa", viso_stampa.colori_su(m, pelle, T), dillo, **parti)
            (d / "viso_stampa" / "rapporto.json").write_text(json.dumps(rap, ensure_ascii=False, indent=1), encoding="utf-8")
            if nuovo is None:
                return m, [f"Viso rifatto nella stampa: {nota}. Resta la forma del motore"]
            return nuovo, [nota]
        except Exception as e:
            if j.get("ferma"):
                raise
            import traceback
            traceback.print_exc()
            return m, [f"Viso rifatto nella stampa non riuscito ({str(e)[:120]}): resta la forma del motore"]
    return viso


def rifinisci(j):
    r = post.finish(jdir(j["id"]), j["params"], j.get("raw", "grezzo.glb"), up_of(j["engine"]), post_cfg(j["engine"]), viso_in_stampa(j))
    r["avvisi"] = list(j.get("avvisi_teste") or []) + occhi_su(j, r) + r["avvisi"]
    if j.get("sagoma"):     # quanto la sagoma del modello è quella della foto, su 100: per scegliere fra due motori
        r["sagoma"] = j["sagoma"]
    respira()
    return r


def teste_a_parte_su(jid, c, d, mesh, chieste=False):
    """Le teste piccole rifatte da sole con lo stesso motore."""
    t = jobs[jid].get("teste", True)
    if not (chieste or t == "si" or (t and teste_di_serie(c))):
        return None
    return parti_a_parte(jid, c, d, mesh, teste, "Teste a parte", "grezzo_teste.glb", chieste or t == "si")


def parti_a_parte(jid, c, d, mesh, modulo, titolo, esce, chieste=True):
    """Teste (teste.py) o mani (mani.py) rifatte dal motore dal loro ritaglio e rimesse al loro posto. Qualunque intoppo: resta il modello
    di prima, con un avviso."""
    j = jobs[jid]
    j.update(step=titolo, progress=0.0, eta_until=None)
    try:
        if (why := teste.manca()):
            j["avvisi_teste"].append(f"{titolo} saltate: {why}")
            return None

        def fase(t, p):
            vivo(jid)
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
        foto = soggetto_del_lavoro(j)
        if modulo is mani:      # la sagoma qui serve sempre: se il motore non l'ha lasciata si rifà
            foto = officina.senza_sfondo(ENGINES, [foto], lambda t, p: fase(t, 0))[0]
        nuova, avvisi, rap = modulo.rifai(foto, pulita(mesh, d, esce[7:-4] + "_corpo"), up_of(j["engine"]), d / "teste", genera, fase,
                                          d / "maschera.png", c.get("fronte"), **({"forza": True} if chieste and modulo is teste else {}))
        (d / f"{esce[7:-4]}.json").write_text(json.dumps(rap, ensure_ascii=False, indent=1), encoding="utf-8")
        if chieste and not nuova and not avvisi:      # se nessuno le ha chieste, una foto senza visi piccoli passa in silenzio
            perche = "; ".join(dict.fromkeys(r["esito"] for r in rap if r.get("esito")))
            avvisi = [f"{titolo}: {perche or 'nella foto non ne trovo di piccole da rifare'}"]
        j["avvisi_teste"] += avvisi
        if nuova is None:
            return None
        dst = d / esce
        shutil.copyfile(nuova, dst)
        return dst
    except Exception as e:
        import traceback
        traceback.print_exc()
        j["avvisi_teste"].append(f"{titolo} non riuscite ({e.__class__.__name__}: {str(e)[:120]}): resta il modello di prima")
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


def respira():
    """Le mesh grosse restano in memoria finché Python non le raccoglie (oltre 1,5 GB dopo un modello con le teste): su un PC da 8 GB è lo spazio
    del motore. Si restituisce subito."""
    import gc
    gc.collect()
    if sys.platform.startswith("linux"):
        import ctypes
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def libera_ia():
    """ALIAJ (Ollama) tiene il suo modello nella scheda video anche quando nessuno gli parla: prima di un modello 3D si fa uscire. Alla prossima
    domanda si ricarica da solo. Se è spento non succede niente."""
    if MAC or not CFG.get("libera_ia", True):
        return
    import urllib.request
    apri = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    try:
        with apri("http://127.0.0.1:11434/api/ps", timeout=2) as r:
            nomi = [x["name"] for x in json.load(r).get("models") or []]
        for n in nomi:
            apri(urllib.request.Request("http://127.0.0.1:11434/api/generate", json.dumps({"model": n, "keep_alive": 0}).encode(),
                                        {"Content-Type": "application/json"}), timeout=15).close()
    except Exception:
        pass


def ricontrolla():
    """Un motore si è fermato male: forse è una libreria. All'accensione dopo controlla.py (solo sul PC) rifà il controllo completo."""
    if (ROOT / "controlla.py").exists():
        try:
            (ROOT / "motori" / "ricontrolla").write_text("")
        except OSError:
            pass


def lancia(jid, c, d, img=None, titolo="", testa=False):
    """Fa girare il motore su una foto e torna la mesh; l'avanzamento va nel lavoro [jid]. Errore se il motore si ferma."""
    j = jobs[jid]
    vivo(jid)
    cmd, cwd = command(j, c, d, img, testa)
    primo = f"{titolo}: " if titolo else ""
    j["step"] = primo + "Avvio del motore"
    j.update(barra=False, eta_until=None)
    libera_ia()
    respira()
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
    if j.get("ferma") or chiusura.is_set():      # chiesto mentre il motore partiva
        kill_tree(p)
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
    vivo(jid)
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
        ricontrolla()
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
                         generate_s=j.pop("tieni_tempo", None) or int(time.time() - j["started"]), error=None)
            except Fermato:
                if chiusura.is_set():
                    return
                segna_fermato(j)
            except Exception as e:
                if chiusura.is_set():
                    return
                if j.get("ferma"):
                    segna_fermato(j)
                elif j.pop("tieni_tempo", None) and j.get("result"):      # il modello c'era già: un ritocco andato male non lo toglie
                    j["result"]["avvisi"] = [f"Non riuscito: {e}"] + j["result"].get("avvisi", [])
                    j.update(status="done", step="Pronto", progress=1.0, error=None)
                else:
                    j.update(status="error", error=str(e) or e.__class__.__name__, step="Errore")
            j.pop("ferma", None)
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


def chiedi_porta(porta):
    """Se sulla porta c'è il guardiano (server acceso dal PC e non dal telefono), gliela si chiede: la lascia in un attimo."""
    import socket

    def presa():
        with socket.socket() as s:
            s.settimeout(1)
            return s.connect_ex(("127.0.0.1", porta)) == 0
    if (ROOT / "guardiano.py").exists() and presa():
        (CFG_PATH.parent / "guardiano.cedi").write_text("")
        fine = time.time() + 15
        while presa() and time.time() < fine:
            time.sleep(.2)
        (CFG_PATH.parent / "guardiano.cedi").unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    print(f"Foto3D server {VERSIONE} · {NOME} · config {CFG_PATH}", flush=True)
    if not ENGINES:
        print("Nessun motore in config.json: il server parte ma l'app non vedrà motori.", flush=True)
    threading.Thread(target=identita.chiave, args=(liscio(CODICE),), daemon=True).start()     # pronta prima che il telefono la chieda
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
    if WIN and os.environ.get("FOTO3D_A_DISTANZA") != "1":   # si apre da sola nel browser, appena il server ascolta
        import webbrowser
        t = threading.Timer(2, webbrowser.open, (pagina,))
        t.daemon = True
        t.start()
    chiedi_porta(port)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
