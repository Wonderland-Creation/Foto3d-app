"""Prova del guardiano con il server vero e un motore finto: python prova/prova_guardiano.py (Mac, Windows e Linux).
Accendere e spegnere «dal telefono», codice sbagliato, spegnere a metà lavoro, avvio che non riesce, accensione a mano sul PC."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

QUI = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    PORTA = s.getsockname()[1] % 20000 + 20000
F = str(QUI / "motore_finto.py")
(tmp / "config.json").write_text(json.dumps({"nome": "PC", "porta": PORTA, "codice": "PROV-ABCD", "lavori": str(tmp / "lavori"), "engines": {
    "lento": {"label": "Lento", "python": sys.executable, "args": [F, "{image}", "{outdir}", "lento"], "controllo_foto": False, "teste_a_parte": False}}}), encoding="utf-8")
avvio = tmp / "avvio.py"       # al posto di AVVIA-FOTO3D.bat
avvio.write_text(f"""import os, runpy, sys, pathlib
if pathlib.Path({str(tmp / 'rotto')!r}).exists():
    pathlib.Path({str(tmp / 'avvio.log')!r}).write_text("Hunyuan3D: PROBLEMA manca torch")
    sys.exit(1)
sys.argv = [{str(QUI.parent / 'server.py')!r}]
sys.path.insert(0, {str(QUI.parent)!r})
runpy.run_path(sys.argv[0], run_name="__main__")
""", encoding="utf-8")
env = dict(os.environ, FOTO3D_CONFIG=str(tmp / "config.json"), FOTO3D_AVVIO=json.dumps([sys.executable, str(avvio)]), FOTO3D_CONTROLLATO="1", PYTHONUTF8="1")
apri = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
errori = []


def ok(cond, msg):
    print(("OK   " if cond else "ERRORE ") + msg, flush=True)
    if not cond:
        errori.append(msg)


def chiedi(via, dati=None, codice="PROV-ABCD", tipo="application/x-www-form-urlencoded", metodo=None):
    r = urllib.request.Request(f"http://127.0.0.1:{PORTA}{via}", dati, {"Authorization": "Bearer " + codice, **({"Content-Type": tipo} if dati is not None else {})}, method=metodo)
    try:
        with apri(r, timeout=8) as x:
            return x.status, json.load(x)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)
    except OSError:
        return 0, {}


def aspetta(f, quanto=60):
    fine = time.time() + quanto
    while time.time() < fine:
        if f():
            return True
        time.sleep(.2)
    return False


spento = lambda: chiedi("/api/salute")[1].get("spento")
acceso = lambda: chiedi("/api/config")[0] == 200
nuovo = lambda: subprocess.Popen([sys.executable, str(QUI.parent / "guardiano.py")], env=env)
g = nuovo()
try:
    ok(aspetta(spento, 15), "server spento: risponde il guardiano, sulla stessa porta")
    due = nuovo()
    ok(due.wait(10) is not None, "un secondo guardiano si ritira")
    ok(chiedi("/api/config")[0] == 503 and "spento" in chiedi("/api/config")[1]["detail"], "chi chiede altro sa che è spento")
    sys.path.insert(0, str(QUI.parent))
    import identita
    firma = lambda: chiedi("/api/chi?n=" + "ab" * 16, codice="")[1].get("prova") == identita.prova("foto3d", "PROVABCD", "ab" * 16, "127.0.0.1", PORTA)
    ok(firma(), "il guardiano si fa riconoscere senza ricevere il codice")
    ok(chiedi("/api/accendi", b"", codice="AAAA-AAAA")[0] == 401 and chiedi("/api/accendi")[0] == 503 and spento(), "senza codice, o senza un comando vero, non si accende")
    t0 = time.time()
    ok(chiedi("/api/accendi", b"")[1].get("stato") == "avvio" and aspetta(acceso), f"acceso dal telefono in {time.time() - t0:.0f} s")
    ok(firma(), "e il server acceso allo stesso modo")
    ok(chiedi("/api/accendi", b"")[1].get("stato") == "acceso", "chiederlo due volte non fa danni")
    # un lavoro in corso: per spegnere bisogna dirlo due volte, e il lavoro riparte alla prossima accensione
    from PIL import Image
    import io
    b = io.BytesIO()
    Image.new("RGB", (300, 400), "red").save(b, "JPEG")
    corpo = b'--x\r\nContent-Disposition: form-data; name="engine"\r\n\r\nlento\r\n--x\r\nContent-Disposition: form-data; name="files"; filename="f.jpg"\r\nContent-Type: image/jpeg\r\n\r\n' + b.getvalue() + b"\r\n--x--\r\n"
    jid = chiedi("/api/jobs", corpo, tipo="multipart/form-data; boundary=x")[1]["id"]
    ok(aspetta(lambda: chiedi(f"/api/jobs/{jid}")[1].get("status") == "running"), "lavoro in corso")
    n, r = chiedi("/api/spegni", b"")
    ok(n == 409 and "lavorando" in r["detail"] and acceso(), "con un lavoro in corso non si spegne per sbaglio")
    n, r = chiedi("/api/spegni", b"comunque=si")
    ok(n == 200 and r["ripartono"] == 1 and aspetta(spento, 20), "spento lo stesso se lo si conferma, e il guardiano riprende la porta")
    n, r = chiedi(f"/api/jobs/{jid}")
    ok(n == 503, "chi segue il lavoro aspetta (503), non lo crede perso (404)")
    n, r = chiedi("/api/jobs", corpo, tipo="multipart/form-data; boundary=x")
    ok(n == 503 and "spento" in r["detail"], "foto mandate a server spento: risposta chiara")
    chiedi("/api/accendi", b"")
    ok(aspetta(acceso) and aspetta(lambda: chiedi(f"/api/jobs/{jid}")[1].get("status") in ("queued", "running")), "riacceso: il lavoro riparte da solo")
    chiedi(f"/api/jobs/{jid}/ferma", b"da=dal+telefono")
    ok(aspetta(lambda: chiedi(f"/api/jobs/{jid}")[1].get("error") == "Fermato dal telefono", 10), "e si ferma dal telefono")
    ok(chiedi("/api/spegni", b"")[0] == 200 and aspetta(spento, 20), "spento senza lavori: subito")
    # avvio che non riesce: il motivo arriva sul telefono
    (tmp / "rotto").write_text("")
    chiedi("/api/accendi", b"")
    ok(aspetta(lambda: "PROBLEMA manca torch" in str(chiedi("/api/salute")[1].get("errore")), 20), f"avvio fallito: {chiedi('/api/salute')[1].get('errore')}")
    (tmp / "rotto").unlink()
    # accensione a mano sul PC (doppio clic): il server chiede la porta al guardiano
    a_mano = subprocess.Popen([sys.executable, str(avvio)], env=env)
    ok(aspetta(acceso), "acceso a mano: il guardiano lascia la porta")
    time.sleep(3)

    def libera():
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", PORTA)) != 0
    a_mano.kill()
    a_mano.wait()
    ok(aspetta(spento, 15), "finestra chiusa sul PC: il telefono può riaccenderlo")
    (tmp / "guardiano.esci").write_text("")
    ok(g.wait(10) == 0 and libera(), "disattivato: non resta niente in ascolto")
finally:
    g.kill()
    if acceso():
        chiedi("/api/spegni", b"comunque=si")
print("TUTTO OK" if not errori else f"{len(errori)} ERRORI", flush=True)
sys.exit(1 if errori else 0)
