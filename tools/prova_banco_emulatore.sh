#!/usr/bin/env bash
# Installa app e prova sull'emulatore, le lancia e fotografa il Banco aperto sul disegno appena fatto.
set -uo pipefail
O=prova-banco; mkdir -p $O
adb install -r -g "$(ls app/build/outputs/apk/debug/*.apk | head -1)"
adb install -r "$(ls app/build/outputs/apk/androidTest/debug/*.apk | head -1)"
adb shell settings put global hide_error_dialogs 1  # gli avvisi del sistema (launcher lento) coprirebbero la schermata
adb logcat -c
# prima il silenzio: app appena installata, motori IA usati, e si guarda chi cerca di uscire (nomi chiesti al DNS)
adb root >/dev/null 2>&1; adb wait-for-device; sleep 5
U=$(adb shell pm list packages -U it.nik.foto3d | tr -d '\r' | grep -E 'foto3d uid' | grep -oE '[0-9]+$' | head -1); echo "uid dell'app: $U"
for t in iptables ip6tables; do adb shell $t -I OUTPUT ! -o lo -m owner --uid-owner "$U" -j NFLOG --nflog-group 30; done
adb shell 'tcpdump -i nflog:30 -s 0 -U -w /data/local/tmp/app.pcap' >/dev/null 2>&1 & TCP=$!
sleep 2
adb shell am instrument -w -e class it.nik.foto3d.SilenzioTest it.nik.foto3d.test/androidx.test.runner.AndroidJUnitRunner | tee $O/silenzio.txt
adb shell 'pkill tcpdump'; sleep 1; kill $TCP 2>/dev/null; adb pull /data/local/tmp/app.pcap $O/app.pcap
echo "A chi si collega l'app da sola (deve essere vuoto):"; adb shell 'tcpdump -n -r /data/local/tmp/app.pcap 2>/dev/null' | tee $O/app-pacchetti.txt | cut -c1-170 | head -40
echo "Nomi dei server (SNI):"; strings -n 6 $O/app.pcap | grep -E '^[^ ]*[a-z0-9-]+\.(com|net|org|io|it|goog)' | sort | uniq -c | head -20
[ -s $O/app-pacchetti.txt ] && { echo "::error title=L'app manda dati da sola::$(cut -c1-150 $O/app-pacchetti.txt | head -3 | tr '\n' ' ')"; esito_silenzio=1; }
adb shell am force-stop it.nik.foto3d
# controprova: con le altre prove, che scaricano davvero, la stessa registrazione deve vedere del traffico
adb shell 'tcpdump -i nflog:30 -s 0 -U -w /data/local/tmp/app2.pcap' >/dev/null 2>&1 & TCP=$!
sleep 2
adb shell am instrument -w -e notClass it.nik.foto3d.SilenzioTest it.nik.foto3d.test/androidx.test.runner.AndroidJUnitRunner | tee $O/prova.txt
adb shell 'pkill tcpdump'; sleep 1; kill $TCP 2>/dev/null
n=$(adb shell 'tcpdump -n -r /data/local/tmp/app2.pcap 2>/dev/null' | wc -l); echo "controprova: $n pacchetti registrati mentre scarica"
adb logcat -d > $O/logcat.txt
grep -E "BancoProva|ReteProva" $O/logcat.txt
esito=${esito_silenzio:-0}
[ "$n" -gt 20 ] || { echo "::error::La registrazione dei pacchetti non funziona: il silenzio non prova niente"; esito=1; }
grep -q "^OK (" $O/silenzio.txt || { echo "::error title=L'app manda dati da sola::$(grep -m3 -E 'AssertionError|Exception|crash' $O/silenzio.txt | tr '\n' ' ')"; esito=1; }
grep -q "^OK (" $O/prova.txt || { echo "::error title=Prove sull'emulatore::$(grep -m8 -E 'AssertionError|Exception|FAILURES|crash' $O/prova.txt | tr '\n' ' ')"; esito=1; }
# un'altra app (qui la shell) non deve entrare
adb shell content call --uri content://it.nik.foto3d.banco --method stato > $O/estraneo.txt 2>&1
cat $O/estraneo.txt
grep -q "riservato ad ALIAJ" $O/estraneo.txt || { echo "::error::Il Banco ha risposto a un'app senza firma"; esito=1; }
# «Apri nel Banco»: la schermata vera
id=$(grep -oE "disegno=[A-Za-z0-9_-]+" $O/logcat.txt | tail -1 | cut -d= -f2)
adb shell am start -W -a it.nik.foto3d.BANCO -n it.nik.foto3d/.MainActivity --es disegno "$id"
sleep 30
# launcher dell'emulatore troppo lento: si tocca «Wait», altrimenti l'avviso copre la vista
adb shell dumpsys window | grep -q "Application Not Responding" && { adb shell input tap 300 1364; sleep 3; }
adb exec-out screencap -p > $O/banco-3d.png
pip install -q pillow websocket-client >/dev/null 2>&1
python3 tools/prova_banco_pagina.py 2>&1 | tee $O/pagina.txt
adb shell input swipe 500 1100 640 1160 400; sleep 6; adb exec-out screencap -p > $O/banco-3d-ruotato.png
adb logcat -d | grep -iE "chromium|gralloc|egl|gles|SharedImage" | grep -iE "error|fail|lost|console|warn" | tail -25 | cut -c1-240 | sed 's/^/GRAFICA /'
adb shell am start -W -n it.nik.foto3d/.banco.SvegliaActivity; sleep 2; adb exec-out screencap -p > $O/dopo-sveglia.png
adb logcat -d -b crash > $O/crash.txt; grep -q "it.nik.foto3d" $O/crash.txt && { echo "::error::L'app si è chiusa con un errore"; head -40 $O/crash.txt; esito=1; }
# copia ridotta delle schermate nel registro: si guardano anche senza scaricare gli artefatti
python3 - $O/banco-3d.png $O/banco-3d-ruotato.png $O/dopo-sveglia.png <<'PY' || true
import base64, io, os, sys
from PIL import Image
for p in sys.argv[1:]:
    i = Image.open(p).convert('RGB'); i.thumbnail((540, 1200)); b = io.BytesIO(); i.save(b, 'JPEG', quality=70)
    s = base64.b64encode(b.getvalue()).decode()
    for k in range(0, len(s), 4000): print('IMG', os.path.basename(p), s[k:k + 4000])
PY
exit $esito
