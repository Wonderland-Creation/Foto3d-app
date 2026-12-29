#!/bin/bash
# Foto3D sul Mac: installa (o aggiorna) il server unico in ~/foto3d-server. Doppio clic, oppure nel Terminale:
#   bash ~/Downloads/server/mac/installa-mac.command
# Non tocca il vecchio server in ~/foto3d (start.sh e la vecchia icona restano com'erano): usa i suoi motori
# (trellis-mac, TripoSR) e i file per il telefono (~/foto3d/mobile).
set -u
SRC="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HOME/foto3d-server"
echo "=== Foto3D: installazione del server sul Mac ==="
echo "Da: $SRC"
echo "In: $DEST"
mkdir -p "$DEST"

# 1. file del server (config.json e lavori restano)
mkdir -p "$DEST/pc"
for f in server.py identita.py post.py teste.py mani.py occhi.py facce.py bocca.py bocca.bin naso.py naso.bin orecchie.py orecchio.bin peli.py fisionomia.py viso.bin viso_stampa.py officina.py stampa.py libreria.py strumenti.py controllo_foto.py requirements.txt requirements-teste.txt config.mac.esempio.json \
         pc/rifinitura.jar pc/scontorna.py pc/parole.json pc/impronta.py pc/capelli.tflite; do
  cp "$SRC/$f" "$DEST/$f" || { echo "Manca $SRC/$f: scarica di nuovo la cartella server"; read -r -p "Invio per chiudere"; exit 1; }
done
cp "$SRC/mac/avvia.sh" "$DEST/avvia.sh"
chmod +x "$DEST/avvia.sh"

# 2. Python 3.9 o più recente
PY=""
for c in python3.12 python3.11 python3.10 /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then
    PY="$(command -v "$c")"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Non trovo Python 3.9 o più recente. Installa gli strumenti da riga di comando con:  xcode-select --install"
  read -r -p "Invio per chiudere"; exit 1
fi
echo "Python: $PY ($("$PY" --version 2>&1))"

# 3. ambiente del server (solo le librerie del server, i motori hanno i loro)
if [ ! -x "$DEST/venv/bin/python" ]; then
  "$PY" -m venv "$DEST/venv" || { echo "Creazione dell'ambiente non riuscita"; read -r -p "Invio per chiudere"; exit 1; }
fi
"$DEST/venv/bin/python" -m pip install -q --upgrade pip
"$DEST/venv/bin/python" -m pip install -q -r "$DEST/requirements.txt" || {
  echo "Installazione delle librerie non riuscita (serve internet)"; read -r -p "Invio per chiudere"; exit 1; }
# per le teste a parte: se non si installano il server funziona lo stesso
"$DEST/venv/bin/python" -m pip install -q -r "$DEST/requirements-teste.txt" || echo "Avviso: librerie delle teste a parte non installate, quel passaggio verrà saltato."

# 4. config.json: si tiene se c'è già; altrimenti si prendono i motori del vecchio server (~/foto3d/config.json)
if [ ! -f "$DEST/config.json" ]; then
  "$DEST/venv/bin/python" - "$DEST" <<'EOF'
import json, os, sys
dest = sys.argv[1]
base = json.load(open(os.path.join(dest, "config.mac.esempio.json"), encoding="utf-8"))
old = os.path.expanduser("~/foto3d/config.json")
if os.path.exists(old):
    try:
        o = json.load(open(old, encoding="utf-8-sig"))
        eng = o.get("engines") or {}
        for eid, e in eng.items():
            e.setdefault("output_ext", ".glb")
            if "trellis" in eid or "trellis" in str(e.get("cwd", "")):
                e.setdefault("fasi", 2 if "--no-texture" in e.get("args", []) and "1024_cascade" not in e.get("args", []) else 3)
                e["timeout_s"] = max(int(e.get("timeout_s") or 0), 14400)   # un lavoro lungo non va chiuso a metà
        if eng:
            base["engines"] = eng
            print("Motori presi dal vecchio server:", ", ".join(eng))
        if o.get("postprocess"):
            base["postprocess"] = {k: v for k, v in o["postprocess"].items() if k in ("default_max_mm",)}
    except Exception as ex:
        print("Vecchio config.json non leggibile, uso quello di esempio:", ex)
json.dump(base, open(os.path.join(dest, "config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
EOF
else
  echo "config.json già presente: lo tengo."
fi

# 5. icona sulla Scrivania (nome nuovo: la vecchia «Avvia Foto3D» resta per il vecchio server)
L="$HOME/Desktop/Foto3D server.command"
cat > "$L" <<EOF
#!/bin/bash
exec "$DEST/avvia.sh"
EOF
chmod +x "$L"
xattr -d com.apple.quarantine "$L" "$DEST/avvia.sh" 2>/dev/null

# 6. prova: i motori si vedono?
echo
echo "=== Controllo dei motori ==="
cd "$DEST" && "$DEST/venv/bin/python" -c "
import server
for e in server.available():
    print('  ', server.ENGINES[e]['label'], '->', server.env_problem(e) or 'pronto')
print()
print('Codice da scrivere nell\\'app (Opzioni > Mac > Codice):', server.CODICE)
"
echo
echo "Fatto. Per avviare: doppio clic su «Foto3D server» sulla Scrivania."
read -r -p "Invio per chiudere" || true
