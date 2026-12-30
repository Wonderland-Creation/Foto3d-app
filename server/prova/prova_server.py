"""Prova del server senza motori veri: python prova/prova_server.py (gira su Mac, Windows e Linux).
Un motore finto stampa barre di tqdm e scrive un modello; si controllano avanzamento, risultato, misure,
foto-screenshot, memoria finita (non su Windows), tempo massimo, motore non pronto e ripresa dopo un riavvio."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
tmp = Path(tempfile.mkdtemp())
from PIL import Image  # noqa: E402

Image.new("RGB", (600, 800), (200, 100, 50)).save(tmp / "foto.jpg")
import numpy as np  # noqa: E402
# screenshot vero: barra di stato e interfaccia fino ai bordi (non una tela uniforme)
Image.fromarray(np.random.default_rng(0).integers(0, 255, (1400, 600, 3), dtype=np.uint8)).save(tmp / "screen.jpg")
# ritaglio già scontornato su tela alta e bianca: NON è uno screenshot
_t = Image.new("RGB", (688, 1504), "white")
_t.paste((150, 180, 210), (150, 400, 550, 1200))
_t.save(tmp / "ritaglio_alto.jpg")
F = str(QUI / "motore_finto.py")
# TripoSG finto: dice con che cosa è stato chiamato e fa una mesh
(tmp / "motore_triposg.py").write_text("""
import json, os, sys, trimesh
from PIL import Image
foto, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
json.dump({"args": sys.argv[3:], "modo": Image.open(foto).mode, "py": os.environ.get("FOTO3D_PY_SERVER")}, open(out + "/chiamata.json", "w"))
print("@AVVISO Provate 4 forme", flush=True)
Image.new("L", (40, 40)).save(out + "/forme.png")
trimesh.creation.icosphere(3).export(out + "/mesh.glb")
""", encoding="utf-8")
os.environ["FOTO3D_STRUMENTI"] = str(tmp / "strumenti")
(tmp / "java").write_text("")
(tmp / "rete.onnx").write_text("")
PY = sys.executable
cfg = {"nome": "Prova", "vram_gb": 12, "java": str(tmp / "java"), "normali": str(tmp / "rete.onnx"), "lavori": str(tmp / "lavori"), "engines": {
    "trellis_stampa": {"label": "Finto", "python": PY, "cwd": str(tmp), "args": [F, "{image}", "{outdir}/raw", "ok"],
                       "up_axis": "y", "fasi": 2, "timeout_s": 120},
    "oom": {"label": "Pesante", "python": PY, "args": [F, "{image}", "{outdir}", "oom"]},
    "lento": {"label": "Lento", "python": PY, "args": [F, "{image}", "{outdir}", "lento"], "timeout_s": 3},
    "lastra": {"label": "Foto intera", "python": PY, "args": [F, "{image}", "{outdir}", "lastra"], "up_axis": "y"},
    "lastra_ritaglio": {"label": "Scontorna da sé", "python": PY, "args": [F, "{image}", "{outdir}", "lastra_ritaglio"], "up_axis": "y"},
    "sg": {"label": "TripoSG", "python": PY, "args": [str(tmp / "motore_triposg.py"), "{image}", "{outdir}"], "resta_acceso": False},
    "sg_intera": {"label": "TripoSG intera", "python": PY, "args": [str(tmp / "motore_triposg.py"), "{image}", "{outdir}"], "resta_acceso": False,
                  "env": {"FOTO3D_SCONTORNO": "no"}},
    "senza_teste": {"label": "Teste spente", "python": PY, "args": [F, "{image}", "{outdir}", "ok"], "up_axis": "y", "teste_a_parte": False},
    "rotto": {"label": "Rotto", "python": str(tmp / "non-esiste" / "python")},
}}
(tmp / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
os.environ["FOTO3D_CONFIG"] = str(tmp / "config.json")

from fastapi.testclient import TestClient  # noqa: E402
import server  # noqa: E402

server.start()
chiuso = TestClient(server.app)   # chi è sulla stessa rete e non ha il codice
c = TestClient(server.app, headers={"Authorization": f"Bearer {server.CODICE}"})
errori = []


def ok(cond, msg):
    print(("OK   " if cond else "ERRORE ") + msg, flush=True)
    if not cond:
        errori.append(msg)


def lavoro(engine, foto="foto.jpg", maschera=None, **kw):
    with open(tmp / foto, "rb") as fh:
        altri = [("maschera", ("m.png", (tmp / maschera).read_bytes()))] if maschera else []
        r = c.post("/api/jobs", files=[("files", fh)] + altri, data=dict(engine=engine, **kw))
    if r.status_code != 200:
        return r.status_code, r.json(), []
    jid = r.json()["id"]
    visti = []
    for _ in range(600):
        s = c.get(f"/api/jobs/{jid}").json()
        visti.append(s)
        if s["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    return jid, s, visti


ok((tmp / "codice.txt").read_text(encoding="utf-8").strip() == server.CODICE == server.leggi_codice(), "codice creato una volta e riletto")
conf = c.get("/api/config").json()
ok(conf["name"] == "Prova" and len(conf["engines"]) == 9, "config: nome e motori")
ok(next(e for e in conf["engines"] if e["id"] == "rotto")["note"].startswith("NON PRONTO"), "motore senza Python segnalato")
jid, s, visti = lavoro("trellis_stampa", dim_mm="120")
ok(s["status"] == "done", f"lavoro finito ({s.get('error')})")
r = s.get("result") or {}
ok(abs(r.get("dimensioni_mm", [0, 0, 0])[2] - 120) < 0.6, f"altezza 120 mm con la base piana: {r.get('dimensioni_mm')}")
ok(r.get("chiusa") is True, "superficie chiusa")
ok(any("pezzetti" in a for a in r.get("avvisi", [])), "briciola tolta")
if os.environ.get("CI"):   # con internet: librerie e modello dei visi si installano da soli, e una foto senza visi passa liscia
    ok(not any("este a parte" in a for a in r.get("avvisi", [])), f"teste a parte pronte: {r.get('avvisi')}")
ok(any("fase 2 di 2" in (v.get("step") or "") for v in visti), "fasi lette dalle barre di tqdm")
ok(c.get(f"/api/jobs/{jid}/files/modello.stl").status_code == 200, "STL scaricabile")
ok(c.post(f"/api/jobs/{jid}/reprocess", data=dict(dim_mm="50", flat_base="false")).json()["ok"], "rifinitura di nuovo")
ok(abs(server.jobs[jid]["result"]["dimensioni_mm"][2] - 50) < 0.1, "nuova misura 50 mm")
_, s, _ = lavoro("trellis_stampa", foto="screen.jpg")
ok(s["status"] == "error" and "screenshot" in s["error"], "screenshot fermato prima del motore")
_, s, _ = lavoro("trellis_stampa", foto="ritaglio_alto.jpg")
ok(s["status"] == "done", f"ritaglio su tela alta bianca accettato ({s.get('error')})")
if os.name != "nt":
    _, s, _ = lavoro("oom")
    ok(s["status"] == "error" and "memoria" in s["error"], "memoria finita spiegata")
# un motore che si ferma male chiede il controllo completo all'accensione dopo (solo dove c'è controlla.py)
vera, server.ROOT = server.ROOT, tmp
(tmp / "controlla.py").write_text("")
(tmp / "motori").mkdir()
server.ENGINES["rotto_a_meta"] = dict(server.ENGINES["oom"], label="A metà", args=[str(tmp / "a_meta.py")])
(tmp / "a_meta.py").write_text("import sys; print('ImportError: DLL'); sys.exit(3)")
_, s, _ = lavoro("rotto_a_meta")
ok(s["status"] == "error" and "ImportError: DLL" in s["error"] and (tmp / "motori" / "ricontrolla").exists(), f"motore fermato male: {s.get('error')}, da ricontrollare")
server.ROOT = vera
del server.ENGINES["rotto_a_meta"]
t0 = time.time()
_, s, _ = lavoro("lento")
ok(s["status"] == "error" and "tempo massimo" in s["error"] and time.time() - t0 < 25, f"tempo massimo ({s.get('error')})")
# teste a parte: spente di serie su un motore, si fanno se chieste apposta
vera, server.teste.manca = server.teste.manca, lambda: "prova"
fatte = lambda m, v: any("Teste a parte saltate: prova" in a for a in lavoro(m, teste_a_parte=v)[1]["result"]["avvisi"])
ok([fatte("senza_teste", v) for v in ("auto", "si", "no")] == [False, True, False] and [fatte("trellis_stampa", v) for v in ("auto", "si", "no")] == [True, True, False],
   "teste a parte: di serie, chieste, rifiutate")
server.teste.manca = vera
ok({e["id"]: e["teste"] for e in conf["engines"]}["senza_teste"] is False and conf["engines"][0]["teste"] is True, "la pagina sa cosa fa ogni motore")
# due cubi che si toccano in uno spigolo, un triangolo doppio e uno spigolo in comune a tutti e due i capi: nessun buco, deve risultare chiuso
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import post  # noqa: E402
_a = trimesh.creation.box([1, 1, 1])
_b = _a.copy()
_b.apply_translation([1, 1, 0])
_c = trimesh.util.concatenate([_a, _b])
_c.merge_vertices()
_c.faces = np.concatenate([_c.faces, _c.faces[:1], _c.faces[:1, ::-1]])
_d = post.sciogli(_c.copy())
ok(not _c.is_watertight and _d.is_watertight and abs(_d.volume - 2) < 1e-3, f"pareti che si toccano: chiusa, volume {_d.volume:.4f}")
import io  # noqa: E402
ok(trimesh.load(io.BytesIO(_d.export(file_type="stl")), file_type="stl").is_watertight, "chiusa anche riletta dallo STL")
# il motore prende tutta la foto per l'oggetto: con la sagoma dell'app il server se ne accorge e rifà senza sfondo
from PIL import ImageDraw  # noqa: E402
_m = Image.new("L", (300, 400))
ImageDraw.Draw(_m).ellipse((60, 40, 240, 390), fill=255)
_m.save(tmp / "sagoma.png")
_s = Image.new("L", (300, 400))
_s.paste(255, (30, 40, 270, 360))
_s.save(tmp / "scatola.png")
rifatto = "rifatto con lo sfondo tolto"
jid2, s, _ = lavoro("lastra", maschera="sagoma.png", teste_a_parte="no")
av, dim = (s.get("result") or {}).get("avvisi", []), sorted((s.get("result") or {}).get("dimensioni_mm", [0]))
ok(s["status"] == "done" and any(rifatto in a for a in av) and dim[0] > 40, f"lastra riconosciuta e rifatta: {dim} {av}")
ok((tmp / "lavori" / jid2 / "lastra.glb").exists(), "la lastra resta nella cartella del lavoro")
_, s, _ = lavoro("lastra", teste_a_parte="no")
ok(s["status"] == "done" and not any(rifatto in a for a in s["result"]["avvisi"]), "senza sagoma non si rifà niente")
_, s, _ = lavoro("lastra_ritaglio", teste_a_parte="no")
ok(s["status"] == "done" and any(rifatto in a for a in s["result"]["avvisi"]), "senza sagoma dell'app vale quella fatta dal motore")
jid2, s, _ = lavoro("lastra", maschera="sagoma.png", scontornata="si", teste_a_parte="no")
ok(s["status"] == "done" and not any(rifatto in a for a in s["result"]["avvisi"]) and (tmp / "lavori" / jid2 / "con_sagoma.png").exists(),
   "sfondo già tolto da chi manda la foto: il motore riceve il ritaglio al primo colpo")
_, s, _ = lavoro("lastra", maschera="scatola.png", teste_a_parte="no")
ok(s["status"] == "done" and not any(rifatto in a for a in s["result"]["avvisi"]), "un oggetto squadrato non è una lastra")
_, s, _ = lavoro("trellis_stampa", teste_a_parte="no", viso_stampa="si")
av = " ".join((s.get("result") or {}).get("avvisi", []))
ok(s["status"] == "done" and "Viso rifatto nella stampa" in av and s["result"]["chiusa"] is not None, f"viso nella stampa chiesto su un modello senza viso: resta la forma del motore ({av[:160]})")
_, s, _ = lavoro("trellis_stampa", teste_a_parte="no")
ok("Viso rifatto nella stampa" not in " ".join(s["result"]["avvisi"]), "se nessuno lo chiede non se ne parla")
_, s, _ = lavoro("trellis_stampa", maschera="sagoma.png", teste_a_parte="no")
ok(s["status"] == "done" and not any(rifatto in a for a in s["result"]["avvisi"]), "una figura non è una lastra")
# giro completo di TripoSG: più forme, foto con la sagoma dell'app, avvisi del motore nel risultato
chiamata = lambda j: json.loads((tmp / "lavori" / j / "motore" / "chiamata.json").read_text())
jid3, s, _ = lavoro("sg", maschera="sagoma.png", teste_a_parte="no")
r, k = s.get("result") or {}, chiamata(jid3)
ok(k["args"] == ["--forme", "4"] and k["modo"] == "RGBA" and k["py"] == PY, f"quattro forme, sagoma dell'app, Python del server: {k}")
ok("Provate 4 forme" in r.get("avvisi", []), "avvisi del motore nel risultato")
ok(set(r.get("files", [])) == {"modello.stl", "modello.3mf", "modello.glb", "anteprima.png", "forme.png"}, f"file consegnati: {r.get('files')}")
ok(all(c.get(f"/api/jobs/{jid3}/files/{f}").status_code == 200 for f in r["files"]), "tutti scaricabili")
jid3, s, _ = lavoro("sg", teste_a_parte="no")
ok(chiamata(jid3)["modo"] == "RGB", "senza sagoma scontorna il motore")
jid3, s, _ = lavoro("sg_intera", maschera="sagoma.png", teste_a_parte="no")
ok(chiamata(jid3)["args"] == [] and chiamata(jid3)["modo"] == "RGB", "foto intera: come prima")
code, body, _ = lavoro("rotto")
ok(code == 503, "motore non pronto rifiutato subito")
ok(c.get("/api/jobs/nessuno").status_code == 404, "lavoro sconosciuto = 404 (l'app rimanda)")

# senza codice non si vede e non si manda niente
prima = len(server.jobs)
with open(tmp / "foto.jpg", "rb") as fh:
    r = chiuso.post("/api/jobs", files=[("files", fh)], data=dict(engine="trellis_stampa"))
ok(r.status_code == 401 and "Codice" in r.json()["detail"] and len(server.jobs) == prima, "foto senza codice rifiutata")
for url in ("/api/config", f"/api/jobs/{jid}", f"/api/jobs/{jid}/files/input_0.jpg", "/mobile/meta.json", "/openapi.json", "/docs"):
    ok(chiuso.get(url).status_code == 401, f"401 senza codice: {url.replace(jid, '…')}")
ok(chiuso.post(f"/api/jobs/{jid}/reprocess", data={}).status_code == 401, "401 senza codice: rifinitura")
for h in ("Bearer ", "Bearer AAAA-AAAA", server.CODICE, "Basic " + server.CODICE):
    ok(chiuso.get("/api/config", headers={"Authorization": h}).status_code == 401, "codice sbagliato rifiutato")
ok(chiuso.get("/api/config", headers={"Authorization": f"bearer {server.CODICE.lower().replace('-', ' ')}"}).status_code == 200,
   "codice scritto in minuscolo e senza trattino accettato")
# riconoscersi senza mandare il codice
import identita  # noqa: E402
n = "0123456789abcdef" * 2
r = chiuso.get(f"/api/chi?n={n}").json()
ok(r == {"chi": "foto3d", "prova": identita.prova("foto3d", server.liscio(server.CODICE), n, "testserver", 80)}, "chi sei: risposta firmata, senza codice nella domanda")
ok(r["prova"] != identita.prova("foto3d", "ALTROCOD", n, "testserver", 80) and r["prova"] != identita.prova("foto3d", server.liscio(server.CODICE), n, "10.0.0.9", 80),
   "la firma cambia con il codice e con l'indirizzo")
ok(identita.prova("foto3d", "K7QM4RTX", n, "192.168.1.30", 8010) == "2c17ac557e7f731d979487da1959a5c43f32bf24e53c08ac022f716c75c1f7ef", "stesso calcolo dell'app (RicercaTest.kt)")
ok(chiuso.get("/api/chi?n=ciao").status_code == 400 and chiuso.get("/api/chi").status_code == 400, "domande strane rifiutate")
s = chiuso.get("/api/salute").json()
ok(isinstance(s["in_corso"], int) and "motori" in s, "stato del server senza codice: niente nomi dei lavori")

# fermare: in corso e in coda, dal telefono e dal PC; il motore si chiude davvero e il lavoro dopo parte
def manda(engine, **kw):
    with open(tmp / "foto.jpg", "rb") as fh:
        return c.post("/api/jobs", files=[("files", fh)], data=dict(engine=engine, **kw)).json()["id"]


def aspetta(f, quanto=15):
    fine = time.time() + quanto
    while not f() and time.time() < fine:
        time.sleep(.05)
    return bool(f())


stato = lambda i: c.get(f"/api/jobs/{i}").json()
server.ENGINES["lento"]["timeout_s"] = 120
ok({"ferma", "spegni", "chiave"} <= set(conf["puo"]), "l'app sa che cosa può chiedere a questo server")
uno, due, tre = manda("lento"), manda("lento"), manda("trellis_stampa", teste_a_parte="no")
aspetta(lambda: uno in server.procs)
p = server.procs[uno]
ok(chiuso.post(f"/api/jobs/{uno}/ferma").status_code == 401 and p.poll() is None, "senza codice non si ferma niente")
c.post(f"/api/jobs/{due}/ferma", data={"da": "dal telefono"})
ok(stato(due)["status"] == "error" and stato(due)["error"] == "Fermato dal telefono" and stato(due)["fermato"], "fermato in coda, dal telefono")
t0 = time.time()
c.post(f"/api/jobs/{uno}/ferma")
ok(aspetta(lambda: stato(uno)["status"] == "error") and p.poll() is not None and time.time() - t0 < 5, f"fermato in corso, motore chiuso in {time.time() - t0:.1f} s")
ok(stato(uno)["error"] == "Fermato dal Prova", "dall'altra parte si legge chi l'ha fermato")
ok(aspetta(lambda: stato(tre)["status"] == "done", 60), "il lavoro dopo parte da solo e finisce")
ok(c.post(f"/api/jobs/{tre}/ferma").json()["status"] == "done" and stato(tre)["status"] == "done", "fermare un lavoro finito non lo rovina")
# un ritocco fermato lascia il modello che c'era
import threading  # noqa: E402
entrato, vera = threading.Event(), server.teste_a_parte_su


def lunga(jid, *a, **k):
    entrato.set()
    while True:
        time.sleep(.05)
        server.vivo(jid)


server.teste_a_parte_su = lunga
c.post(f"/api/jobs/{tre}/rifai", data={"teste": "si"})
entrato.wait(10)
c.post(f"/api/jobs/{tre}/ferma", data={"da": "dal telefono"})
ok(aspetta(lambda: stato(tre)["status"] == "done") and "fermato dal telefono" in stato(tre)["result"]["avvisi"][0]
   and c.get(f"/api/jobs/{tre}/files/modello.stl").status_code == 200, "ritocco fermato: resta il modello di prima")
server.teste_a_parte_su = vera
# la rete cade dopo l'invio: l'app lo ripete con la stessa chiave e il lavoro resta uno
n = len(server.jobs)
a, b = manda("trellis_stampa", chiave="abc", teste_a_parte="no"), manda("trellis_stampa", chiave="abc", teste_a_parte="no")
ok(a == b and len(server.jobs) == n + 1 and len(list((tmp / "lavori").iterdir())) == n + 1, "invio ripetuto: un lavoro solo, nessuna cartella in più")
aspetta(lambda: stato(a)["status"] == "done", 60)

# riavvio: un lavoro lasciato «running» riparte da solo
j = dict(server.jobs[jid])
j.update(id="riavvio", status="running", started=time.time(), riprese=0)
d = tmp / "lavori" / "riavvio"
d.mkdir()
(d / "input_0.jpg").write_bytes((tmp / "foto.jpg").read_bytes())
(d / "job.json").write_text(json.dumps(j), encoding="utf-8")
server.jobs.clear()
server.load_jobs()
ok(server.jobs["riavvio"]["status"] == "queued", "lavoro interrotto rimesso in coda")
server.wake.set()
for _ in range(300):
    if server.jobs["riavvio"]["status"] in ("done", "error"):
        break
    time.sleep(0.1)
ok(server.jobs["riavvio"]["status"] == "done", "lavoro ripreso e finito dopo il riavvio")
print(json.dumps(c.get("/api/salute").json(), ensure_ascii=False))
print("TUTTO OK" if not errori else f"{len(errori)} ERRORI", flush=True)
sys.exit(1 if errori else 0)
