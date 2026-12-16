#!/bin/bash
# Avvio del server Foto3D sul Mac (lo lancia l'icona «Foto3D server» sulla Scrivania).
cd "$(dirname "$0")" || exit 1
PORTA=$(./venv/bin/python -c "import json;print(json.load(open('config.json')).get('porta',8000))" 2>/dev/null || echo 8000)
printf '\033]0;Foto3D server\007'

# un server Foto3D già acceso sulla stessa porta (anche il vecchio start.sh) si chiude; altri programmi no
for pid in $(lsof -ti tcp:"$PORTA" -sTCP:LISTEN 2>/dev/null); do
  cmd=$(ps -o command= -p "$pid")
  if echo "$cmd" | grep -qiE "foto3d|server.py|uvicorn"; then
    echo "Chiudo il server rimasto acceso (processo $pid)"; kill "$pid"; sleep 2
  else
    echo "La porta $PORTA è occupata da un altro programma: $cmd"; read -r -p "Invio per chiudere"; exit 1
  fi
done

echo
echo "=== Indirizzo da mettere nell'app (Opzioni > Mac) ==="
for i in en0 en1 en2; do ip=$(ipconfig getifaddr $i 2>/dev/null) && [ -n "$ip" ] && echo "   in casa:      $ip:$PORTA"; done
TS=""
for t in tailscale /Applications/Tailscale.app/Contents/MacOS/Tailscale; do
  command -v "$t" >/dev/null 2>&1 || [ -x "$t" ] || continue
  TS=$("$t" ip -4 2>/dev/null | head -1); [ -n "$TS" ] && break
done
[ -n "$TS" ] && echo "   fuori casa:   $TS:$PORTA (Tailscale)"
echo
echo "Lascia aperta questa finestra e il coperchio aperto: mentre calcola il Mac non va in stop da solo."
echo "Per spegnere: chiudi la finestra."
echo
./venv/bin/python server.py "$PORTA"
echo
echo "Il server si è fermato (vedi sopra il motivo)."
read -r -p "Invio per chiudere"
