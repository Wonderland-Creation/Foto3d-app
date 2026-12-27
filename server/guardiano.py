"""Guardiano di Foto3D: accende il server a distanza. Facoltativo: parte con Windows solo se lo si attiva da Wonderland Studio.

Quando il server è spento risponde lui sulla stessa porta (8010), così sul telefono indirizzo e codice restano quelli di sempre e nel
firewall non c'è niente da aprire. Quando il server deve partire gli lascia la porta; quando il server si spegne, la riprende.

  GET  /api/salute   senza codice: {"guardiano": true, "stato": "spento" | "avvio", "errore": …}
  POST /api/accendi  col codice: avvia AVVIA-FOTO3D.bat, come il doppio clic
  tutto il resto     503 «spento» (l'app aspetta e riprova, non perde il lavoro)

Come il server, risponde a GET /api/chi senza ricevere il codice (identita.py): l'app lo ritrova anche se il router gli cambia indirizzo.

Usa solo Python, senza librerie, e non apre il server a nessun altro: senza codice non si accende niente.
File nella cartella del server: guardiano.cedi = lascia la porta (lo scrive server.py quando parte), guardiano.esci = chiuditi (lo scrive Studio).
"""
from __future__ import annotations

import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from urllib.parse import parse_qs, urlsplit

import identita

ROOT = Path(__file__).resolve().parent
WIN = os.name == "nt"
CFG_PATH = Path(os.environ.get("FOTO3D_CONFIG", ROOT / "config.json"))
QUI = CFG_PATH.parent
CEDI, ESCI, REGISTRO = QUI / "guardiano.cedi", QUI / "guardiano.esci", QUI / "guardiano.log"
ATTESA_AVVIO = 420      # secondi: il controllo delle librerie con il disco lento dura qualche minuto
ATTESA_PORTA = 40       # chi chiede la porta è già pronto a usarla
apri = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def cfg():
    try:
        return json.loads(CFG_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


PORTA = int(cfg().get("porta") or 8010)
UNICO = PORTA + 1000     # solo su questo computer: impedisce due guardiani insieme


def liscio(c):
    return re.sub(r"[^A-Z0-9]", "", str(c).upper())


def codice():
    """Riletto ogni volta: è lo stesso del server, anche se cambia."""
    c = liscio(cfg().get("codice") or "")
    if not c:
        try:
            c = liscio((QUI / "codice.txt").read_text(encoding="utf-8-sig"))
        except OSError:
            pass
    return c


def scrivi(t):
    try:
        if REGISTRO.exists() and REGISTRO.stat().st_size > 200_000:
            REGISTRO.unlink()
        with REGISTRO.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%d/%m %H:%M:%S  ") + t + "\n")
    except OSError:
        pass


class Stato:
    stato, errore = "spento", None
    vuole = threading.Event()       # qualcuno ha chiesto di accendere


class Risposte(BaseHTTPRequestHandler):
    server_version, sys_version, timeout = "Foto3D", "", 20

    def log_message(self, *a):
        pass

    def rispondi(self, n, o):
        b = json.dumps(o, ensure_ascii=False).encode()
        self.send_response(n)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b)

    def butta(self):
        """Le foto in arrivo si leggono e si buttano: chiudendo a metà l'app vedrebbe «rete caduta» e non questo messaggio."""
        n = min(int(self.headers.get("Content-Length") or 0), 400_000_000)
        while n > 0 and (b := self.rfile.read(min(n, 1 << 16))):
            n -= len(b)

    def ammesso(self):
        d, c = self.headers.get("Authorization", ""), codice()
        return bool(c) and d[:7].lower() == "bearer " and secrets.compare_digest(liscio(d[7:]), c)

    def fai(self):
        self.butta()
        via = self.path.split("?")[0]
        come = {"guardiano": True, "spento": True, "stato": Stato.stato, "errore": Stato.errore}
        if via == "/api/salute":
            return self.rispondi(200, come)
        if via == "/api/chi":
            r = identita.rispondi("foto3d", codice(), parse_qs(urlsplit(self.path).query).get("n", [""])[0], *self.connection.getsockname()[:2])
            return self.rispondi(200, r) if r else self.rispondi(400, {"detail": "Numero non valido"})
        if not self.ammesso():
            time.sleep(1)       # chi prova codici a caso va piano
            return self.rispondi(401, {"detail": "Codice mancante o errato: è scritto nella finestra del server Foto3D sul PC"})
        if via == "/api/accendi" and self.command == "POST":
            Stato.stato, Stato.errore = "avvio", None
            self.rispondi(200, {"ok": True, "stato": "avvio"})
            scrivi(f"acceso a richiesta di {self.client_address[0]}")
            return Stato.vuole.set()
        self.rispondi(503, {**come, "detail": "Il server Foto3D sul PC è spento: accendilo da Opzioni → PC"})

    do_GET = do_POST = fai


class Porta(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = not WIN       # su Windows vorrebbe dire rubare la porta al server acceso

    def server_bind(self):
        if WIN:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        # non HTTPServer.server_bind: chiede alla rete il nome del computer, e con un DNS lento resta appeso mezzo minuto
        TCPServer.server_bind(self)
        self.server_name, self.server_port = "Foto3D", self.server_address[1]

    def handle_error(self, *a):
        pass


def server_acceso():
    try:
        with apri(f"http://127.0.0.1:{PORTA}/api/salute", timeout=3) as r:
            return "guardiano" not in json.load(r)
    except Exception:
        return False


def libera():
    """Nessuno ascolta sulla porta."""
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", PORTA)) != 0


def avvia():
    """Come il doppio clic, ma senza «premi un tasto» alla fine e senza aprire il browser: davanti al PC non c'è nessuno."""
    env = dict(os.environ, FOTO3D_A_DISTANZA="1")
    if (prova := os.environ.get("FOTO3D_AVVIO")):
        with (QUI / "avvio.log").open("a", encoding="utf-8") as f:
            return subprocess.Popen(json.loads(prova), cwd=ROOT, env=env, stderr=f)
    return subprocess.Popen(["cmd", "/c", str(ROOT / "AVVIA-FOTO3D.bat")], cwd=ROOT, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)


def perche():
    """Il motivo per cui non è partito, dalle righe che AVVIA-FOTO3D.bat ha lasciato in avvio.log."""
    try:
        righe = [r.strip() for r in (QUI / "avvio.log").read_text(encoding="utf-8", errors="replace").splitlines() if r.strip()]
    except OSError:
        righe = []
    scelte = [r for r in righe if re.search(r"PROBLEMA|occupata|Error\b", r)] or righe[-1:]
    return "Il server non è partito" + (": " + " ".join(scelte[-2:])[:240] if scelte else "")


def via(f):
    try:
        f.unlink()
        return True
    except OSError:
        return False


def main():
    unico = socket.socket()
    try:
        if WIN:
            unico.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        unico.bind(("127.0.0.1", UNICO))
        unico.listen(1)
    except OSError:
        return      # ce n'è già uno
    via(ESCI), via(CEDI)
    scrivi("guardiano acceso")
    mia, figlio, scade = None, None, 0.0

    def lascia():
        nonlocal mia
        if mia:
            mia.shutdown()
            mia.server_close()
            mia = None

    while not via(ESCI):
        chiesto, ceduta = Stato.vuole.is_set(), via(CEDI)
        if mia and (chiesto or ceduta):
            if chiesto:
                time.sleep(.3)      # la risposta deve essere partita
                via(QUI / "avvio.log")
            lascia()
            Stato.vuole.clear()
            Stato.stato, scade, figlio = "avvio", time.time() + (ATTESA_AVVIO if chiesto else ATTESA_PORTA), avvia() if chiesto else None
        elif not mia:
            if server_acceso():
                Stato.stato, scade, figlio = "acceso", 0.0, None
            elif Stato.stato == "avvio" and time.time() < scade and not (figlio and figlio.poll() is not None):
                pass        # sta partendo: la porta è sua
            elif libera():
                if Stato.stato == "avvio":
                    Stato.errore = perche() if figlio else None
                    if Stato.errore:
                        scrivi(Stato.errore)
                Stato.stato, figlio = "spento", None
                try:
                    mia = Porta(("0.0.0.0", PORTA), Risposte)
                    threading.Thread(target=mia.serve_forever, kwargs={"poll_interval": .3}, daemon=True).start()
                except OSError:
                    mia = None
        time.sleep(.4 if mia else 1)
    lascia()
    scrivi("guardiano spento")


if __name__ == "__main__":
    if sys.stdout is None:      # pythonw: nessuna finestra
        sys.stdout = sys.stderr = open(os.devnull, "w")
    main()
