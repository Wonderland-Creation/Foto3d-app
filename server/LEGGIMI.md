# Server Foto3D (Mac e PC)

Lo stesso server per il Mac e per il PC Windows. L'app ci parla come sempre: Opzioni → Mac oppure PC → indirizzo → Verifica.

## Mac
1. Scarica la cartella `server` (dal repository oppure lo zip dalla chat).
2. Doppio clic su `mac/installa-mac.command`. Se macOS dice «sviluppatore non identificato»: tasto destro → Apri → Apri.
   In alternativa nel Terminale: `bash ~/Downloads/server/mac/installa-mac.command`.
   - Installa in `~/foto3d-server`, con un suo ambiente Python (circa 200 MB).
   - Prende i motori dal vecchio server (`~/foto3d/config.json`: TRELLIS.2 e TripoSR) e usa i file per il telefono
     di `~/foto3d/mobile`. Il vecchio server, `start.sh` e la sua icona restano come sono.
   - Crea l'icona **Foto3D server** sulla Scrivania.
3. Doppio clic su **Foto3D server**. Mostra l'indirizzo per l'app (in casa e, se c'è, Tailscale) e chiude da solo un
   server Foto3D rimasto acceso sulla stessa porta (anche il vecchio). La prima volta macOS chiede se Python può
   ricevere connessioni: **Consenti**.

Per aggiornare: rifai il punto 2 con la cartella nuova. `config.json` e i lavori restano.

## PC (Windows)
Nella cartella `Documenti\Foto3D-PC` vanno sostituiti `server.py`, `post.py` e `controllo_foto.py`; il resto
(motori privati, `config.json`, `AVVIA-FOTO3D.bat`) resta com'è. Hunyuan3D-2.1 e i suoi script restano solo sul PC.

### TripoSR e TripoSG sul PC (anche con 4 GB di scheda video)
1. Cartella `server` sul PC (anche una nuova, es. sul MSI), doppio clic su `pc\INSTALLA-TRIPO.bat`. Serve internet e circa 20 GB liberi;
   se manca Python 3.11 propone di installarlo con winget. Non serve Visual Studio né CUDA: `diso` e `torchmcubes` sono sostituiti da scikit-image.
2. Fa tutto in `server\motori-tripo` (ambiente, codice, pesi) e aggiunge `triposr_pc` e `triposg_pc` a `config.json`
   senza toccare i motori che ci sono (copia in `config.json.prima-di-tripo`). Rilanciabile.
3. Si avvia con `AVVIA-TRIPO.bat` oppure col tuo `AVVIA-FOTO3D.bat`; nell'app: Opzioni → PC → Verifica.
- **TripoSR**: blocchi da 2048; se la memoria finisce li riduce, poi passa al processore.
- **TripoSG**: un pezzo alla volta sulla scheda, 16 bit; se escono numeri non validi o la memoria finisce rifà in 32 bit
  a blocchi (lento). Passi e risoluzione si cambiano negli `args` di `config.json` (`--passi 30`, `--risoluzione 385`, `--precisione 32`).
- Provati qui solo su processore con modelli in miniatura (forma, orientamento, chiusura della mesh, config e server): i tempi e
  le strade «16 bit» e «a blocchi» sulla GTX 1650 vanno misurati sul PC.

## Cosa fa in più del vecchio server
- **Niente stop durante il calcolo**: sul Mac `caffeinate` finché il motore lavora, su Windows lo stesso con il
  sistema. Con il coperchio del Mac chiuso (senza alimentatore e monitor esterno) lo stop arriva lo stesso.
- **Riavvio senza perdere il lavoro**: un lavoro rimasto a metà riparte da solo quando il server si riaccende
  (al massimo 2 volte); l'app lo vede «in coda» e non rimanda le foto.
- **Avanzamento vero**: legge le barre del motore (`"fasi"` = quante barre ha il motore), più il tempo
  dell'ultimo lavoro finito con lo stesso motore per dire quanto manca.
- **Tempo massimo** (`"timeout_s"`): un motore bloccato viene chiuso con tutti i suoi processi.
- **Memoria finita** sul Mac: messaggio chiaro invece di «codice -9».
- **Controllo della foto** prima di partire (uno screenshot dà una lastra dopo ore).
- **Base piana anche senza librerie**: se il taglio con chiusura non riesce, il fondo si schiaccia alla quota.
  Prima il lavoro finiva con «Base piana non riuscita» e il modello intero.
- **Altezza esatta con la base piana**: con quota «altezza» il millimetro del taglio non si perde più.
- **Briciole tolte**: i pezzetti staccati sotto lo 0,2% delle facce (e sotto 200 facce) spariscono.
- `http://indirizzo:porta/api/salute` nel browser: coda, lavoro in corso, spazio libero, motori pronti.
- Spazio su disco sotto 2 GB: il lavoro viene rifiutato subito.

## config.json
Motori «a comando» nella sezione `engines` (il formato del vecchio server del Mac): `python`, `cwd`, `args` con
`{image}`, `{outdir}`, `{job}`, e poi `up_axis` (`y` o `z`), `fasi`, `output_ext`, `timeout_s`, `env`,
`controllo_foto` (false per oggetti davvero piatti). Motori «worker» del PC: sezioni `hunyuan21` e `direct3d-s2`.
Il resto: `nome`, `porta` (Mac 8000, PC 8010), `lavori`, `mobile_dir`, `postprocess.default_max_mm`.

## Prova
`python prova/prova_server.py`: motore finto, niente IA. Gira da solo su GitHub (workflow «Prova server») su
macOS, Windows e Linux a ogni modifica della cartella `server`.
