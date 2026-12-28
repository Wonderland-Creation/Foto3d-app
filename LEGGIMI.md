# Foto3D per Android

App che trasforma foto in modelli 3D **sul telefono, offline**: TripoSR (veloce) e TripoSG (alta fedeltà).
Restituisce 3MF/STL in mm, chiusi, con base piana, pronti per la stampante; OBJ, PLY e GLB per altri programmi.
Le foto non escono dal telefono.

Copyright © 2026 Wonderland-Creation. Tutti i diritti riservati (vedi `LICENSE` nel repository).

## Installazione
1. Dalla pagina **Releases** del repository (release «modello-v1») scarica **Foto3D.apk** dal telefono e aprilo.
   HyperOS chiede di consentire l'installazione da quella sorgente: consenti.
2. Nell'app, **Opzioni**, una volta sola e meglio in Wi-Fi:
   - **Scarica il modello** (TripoSR, ~1,6 GB);
   - **TripoSG**: «Veloce · 4 bit» oppure **«Alta · 8 bit»** (1,55 GB, forma uguale alla piena precisione al
     96,8%: consigliata con 12 GB di RAM), «Molto alta · 16 bit» (~2,9 GB, forma quasi identica alla piena
     precisione) o «Massima · 32 bit» (~5,8 GB, solo con molta memoria libera);
   - **Guida della forma → Scarica gli aiuti** (~110 MB) e **Libreria → Scarica la libreria pronta**.
3. Da lì tutto funziona senza rete. Lo scontorno usa ML Kit: al primo uso Google Play services scarica un
   piccolo modulo. Con gli aiuti c'è anche lo **scontorno offline** (ISNet, ~180 MB, Apache 2.0). Interviene
   se ML Kit non c'è, se manca la rete al primo uso o se ML Kit non trova il soggetto. Lo si vede nella diagnosi
   dello scontorno. Chi ha già gli aiuti lo aggiunge con «Riscarica / aggiorna gli aiuti», che scarica solo lui.

## Cosa passa dalla rete
L'app si collega a internet solo quando lo chiedi tu: «Scarica…» in Opzioni e in Libreria, «Cerca in rete», il traduttore
dell'italiano la prima volta (~30 MB). Con «retro dalla libreria» acceso (spento di serie) scarica anche il modello scelto; senza rete lo salta. Le foto partono solo verso il *tuo* Mac o PC, e solo se scegli quel motore.
Le statistiche d'uso delle librerie (ONNX Runtime di Microsoft, ML Kit di Google, WebView) sono spente: vedi
`AndroidManifest.xml`, `res/xml/rete.xml` ed `engine/Rete.kt`. Quando si aggiorna una libreria, ricontrollare: ONNX Runtime
le ha accese di serie dalla 1.29. Le pagine interne (visore, Banco, Componi) non possono uscire dall'app.

## Uso
- **Nuovo**: scegli le foto (o dalla galleria *Condividi → Foto3D*), il motore, la quota reale → **Genera**.
  Il calcolo continua in secondo piano; se la memoria è agli sgoccioli l'app aspetta invece di chiudersi.
- **Più foto dello stesso oggetto** (davanti, lati, retro, dall'alto): l'app trova da sola da che lato è
  ogni foto, le usa per colori, sagoma e forma. Le foto con il soggetto tagliato dal bordo vanno bene: conta
  solo la parte dentro la foto.
- **Riquadri facoltativi** accanto alla foto principale (il davanti): *Sinistra*, *Destra* (i lati del soggetto) e
  *Dietro*. Indicare la vista evita lo scambio sinistra/destra, che dalla sola sagoma non si distingue: la foto si
  cerca solo attorno a quel lato (±45°, non serve scattare dal punto preciso né alla stessa scala). Se non combacia
  con la sagoma della principale viene ignorata e il modello si fa senza; la cosa si legge nelle note del modello.
  Le foto scelte in blocco (o i fotogrammi da video) restano senza indicazione e si provano tutti i lati, come prima.
- **Risultato**: anteprima 3D, dimensioni, volume, grammi di PLA. *Invia 3MF* (Bambu Handy/Studio),
  *Invia STL* o *Salva in Download/Foto3D*.
- **Colori / Bianco (per la stampa)**, sotto l'anteprima: «Bianco» vale per anteprima, OBJ, PLY e GLB (STL e
  3MF non hanno mai colori). Si cambia quando vuoi, senza rigenerare.
- **Correggi senza rigenerare**: quota, base, orientamento in pochi secondi. **Rielabora** rifà un lavoro con
  l'altro motore.
- **Fedeltà alle foto (0–100)**, sotto le misure del modello. Misura quanto il modello rispetta le foto vere:
  - la sagoma della foto principale pesa il 50%;
  - le sagome delle altre foto allineate pesano il 30%;
  - l'accordo con la profondità stimata dalla foto pesa il 20%.

  In «Rielabora», fra le versioni dello stesso soggetto, la più fedele ha la stella **★ più fedele**, ma solo se
  supera le altre di almeno 2 punti. Il dettaglio è nel rapporto di prova, alla voce `fedelta`.
  Vale per TripoSR e TripoSG sul telefono.
  **Prova tutti i motori e tieni il più fedele**, sempre in «Rielabora», rifà il soggetto con i motori del
  telefono che mancano. Li fa uno alla volta, perché due insieme non stanno nella memoria. Alla fine la stella
  indica la versione migliore.
- **Capelli a parte** (persone, TripoSR e TripoSG). Il segmentatore dei capelli di MediaPipe trova i capelli
  nella foto principale. Davanti decide la foto; sulla nuca e dietro conta la fascia dei capelli vista nella
  foto. Nel 3MF i triangoli dei capelli sono dipinti per il **filamento 2** (`paint_color`, come Bambu Studio e
  Orca). In Bambu Studio basta dare al filamento 2 il colore dei capelli; se c'è un solo filamento, va aggiunto.
  La mesh resta una sola e chiusa. Lo fa da solo se negli aiuti c'è il segmentatore: per chi ha già gli
  aiuti, «Riscarica / aggiorna gli aiuti» lo scarica (meno di 1 MB). Vale anche per «Invia 3MF» del
  modello pieno.
- **Durante il calcolo** si vede la memoria dal vivo: quanta ne usa l'app e quanta ne resta ad Android.
  In rosso quando ne resta poca.

## Foto buone per il 3D
- **Persone e teste**: fotocamera posteriore, **zoom 2×, almeno 1 m**. Il selfie (grandangolo da vicino)
  ingrandisce il naso e fa rientrare orecchie e guance: l'app lo segnala nelle note del modello.
- **Testa ferma, giri tu** attorno al soggetto: se tra una foto e l'altra la testa si piega o si gira, le
  viste non combaciano e l'app le pesa meno o le scarta.
- Luce diffusa, sfondo semplice; il soggetto può uscire dal bordo, ma la parte importante deve essere dentro.

## Generatore di immagini (scheda «Immagini»), offline
Crea immagini dal testo direttamente sul telefono, senza internet. Usa SDXS-512-DreamShaper: un solo
passo, 0,3 miliardi di parametri, licenza openrail++.
- La prima volta: Opzioni → «Scarica il generatore da internet» (circa 1,4 GB, in Wi-Fi).
- Scrivi in inglese, frasi brevi. Con «Per il 3D» chiede una statuina intera su fondo bianco, o un
  gruppo unito se nomini più soggetti.
- «Trasforma in 3D» manda l'immagine alla scheda Nuovo.
- Qualità: è un modello piccolo e velocissimo, pensato per i telefoni, quindi i dettagli sono meno
  curati di FLUX sul Mac. Va bene per soggetti semplici da stampare.
- GitHub, quando lo prepara, salva due immagini di prova («prova-generatore» nella pagina dell'esecuzione):
  una fatta dal percorso del telefono e una dall'originale, che devono essere uguali.

## Visore 3D (scheda «Visore»)
Il visore è dentro l'app e funziona offline. Apre STL, 3MF (anche enormi, con vista leggera automatica),
OBJ, PLY, GLB, GLTF in un file unico, FBX, DAE, 3DS, AMF, WRL, USDZ e OFF. Ha misure in mm, volume e grammi,
sezione, misura tra due punti, colori dei filamenti e viste rapide.
- Da un lavoro: «Apri nel visore».
- I colori: STL e 3MF non li portano. Per i lavori del PC/Mac l'app scarica anche `modello_colori.glb` e ne mette i colori
  sull'anteprima (`mesh/SkinColor.kt`: ritrova scala, rotazione e taglio del fondo, poi ogni vertice prende il colore del punto più
  vicino); il visore apre un PLY a colori con le stesse misure del 3MF. Se le due versioni non combaciano (oltre l'1,5% del lato
  lungo) il modello resta grigio e un avviso dice perché. I modelli arrivati prima del 28/12/2026 prendono i colori quando si
  aprono, se il computer è acceso e ha ancora il lavoro.
- Da altre app: «Apri con → Foto3D» o «Condividi → Foto3D» su un file 3D. Le foto condivise invece
  vanno, come prima, in «Nuovo».

### Scheda «Modifica»
Vale per qualsiasi file aperto, non solo per i modelli generati. Misure, rotazioni, specchio e «appoggia sul
piatto» non toccano il file: parti, materiali e texture restano veri (anche nel GLB, GLTF e USDZ salvati).
Taglio, forme e riparazioni invece uniscono il file in un pezzo solo: texture e colori diventano colori sui
vertici (sui modelli con pochi triangoli le texture fini si perdono).
- **Misure**: X, Y, Z in mm, proporzionali o libere, o in percentuale.
- **Ruota e specchia**: a 90° o di un angolo qualsiasi attorno a X, Y, Z; specchio lungo un asse (le facce restano
  verso l'esterno). **Appoggia una faccia sul piatto**: tocchi la faccia che deve stare sotto.
- **Taglia** con un piano orizzontale o verticale: tieni sotto, sopra o dividi in due pezzi staccati; il taglio si
  chiude con una faccia piatta (anche con fori e più pezzi). L'anteprima nasconde la parte che va via.
- **Forme**: cilindro, cubo, sfera, cono, prisma esagonale, anello, o un altro file 3D. Si sposta/ruota/scala con le
  frecce e poi: Unisci, Fora, Tieni la parte comune, Aggiungi senza fondere. La forma resta per altri fori.
- **Mesh**: riduci triangoli, chiudi i buchi, togli i frammenti staccati, gira le facce, controlla se è chiusa.
- Annulla / Ripeti / Torna all'originale per ogni passo.

### Scheda «Salva» (convertitore)
Si scelgono uno o più formati: STL (binario o testo), 3MF (con colori), OBJ, PLY (binario o testo), GLB, GLTF,
USDZ, OFF, AMF, WRL. Unità a scelta (mm, cm, m, pollici) per i formati da stampa, con Z verso l'alto e il pezzo
al centro del piatto; GLB, GLTF e USDZ in metri con Y verso l'alto. I file vanno in Download/Foto3D/Convertiti.
FBX e STEP non si scrivono: FBX è chiuso (Autodesk), STEP non si ricava da una mesh di triangoli.

### Scheda «Scolpisci» (scalpello a mano)
Un dito scolpisce, due dita girano e ingrandiscono la vista (anche a scalpello acceso: il tratto appena
iniziato dal primo dito si toglie da solo quando appoggi il secondo). Annulla e Ripeti stanno sopra il modello.
Sul PC: tasto sinistro scolpisce, destro gira, rotella ingrandisce, **Maiuscole** = Leviga al volo, **Ctrl+Z / Ctrl+Y**,
**+ e −** per il raggio. Con una penna a pressione la forza segue la mano.
- **Dettaglio dinamico** (acceso di serie): sotto il pennello i triangoli grandi si dividono, così il segno resta anche su
  una mesh rozza. La **Finezza** dice quanto; segue il raggio: pennello piccolo = triangoli piccoli. I punti nuovi seguono
  la curvatura (niente sfaccettature), facce piane e spigoli vivi restano intatti, la mesh non si apre mai. Tetto: 1,5 milioni di triangoli sul telefono, 4 sul PC.
- **Livelli** (fino a 8): quello che scolpisci su un livello si dosa da 0 a 150%, si unisce alla base o si elimina.
  **Gomma** cancella solo dal livello scelto. Si salva quello che si vede.
- **Incidi**: solco netto (palpebre, bocca, rughe, ciocche). **Leviga, Spiana, Definisci, Pizzica, Gonfia, Scava** come prima;
  sulle mesh fitte Leviga ripassa più volte, sennò non si vedrebbe. Sui lembi sottili i pennelli non muovono più il retro.
- **Argilla**: riporta materiale a strati piatti (piano un po' sopra la superficie che spinge su solo ciò che
  sta sotto): volumi puliti senza le bolle di «Gonfia».
- **Sposta**: afferra la zona sotto il dito e la trascina parallela allo schermo; ogni movimento riparte dalle
  posizioni iniziali, quindi niente deriva. La Forza non conta. Dove la superficie si stira, si infittisce.
- **Proteggi / Libera**: dipingi un velo arancione sulle zone da non toccare; tutti i pennelli le saltano.
  «Inverti protezione» per lavorare solo lì, «Togli protezione» per azzerare.
- **Simmetria** destra/sinistra vale per tutti, anche Sposta e la protezione.
- **Annulla / Ripeti** (60 passi) anche per livelli, intensità e protezione.

Il motore è `app/src/main/assets/scalpello.js`, senza schermo né librerie; `node tools/prova_scalpello.mjs` lo prova (mesh
sempre chiusa, annulla esatto, ricerca uguale a quella a tappeto) e gira prima di ogni APK. **`visore.html`, `modifica.js` e
`scalpello.js` stanno anche in Wonderland Studio (cartella `apps/`): si cambiano qui e si ricopiano là.**

## Banco 2D e 3D

Un solo file, `app/src/main/assets/banco2d.html` (offline, motore OpenCascade preparato da `tools/prepara_lib_banco.sh`).

- **2D**: vincoli geometrici (coincidente, orizzontale, parallelo, tangente, uguale…) messi anche da soli mentre disegni,
  quote che **comandano** la misura, parametri con nome (`spessore=8`) e formule in ogni campo, componenti con misure di norma
  (flange PN16, linguette, ingranaggi a evolvente, cuscinetti, NEMA, dadi, fori su cerchio e a griglia), raccordi come archi
  veri anche in DXF.
- **3D**: cronologia modificabile, fori e filetti ISO (disegnati o veri fino a 16 giri), raccordi, smussi, guscio, loft, sweep,
  serie, sezione con tratteggio, materiale e peso, importazione **STEP** da lavorare, annulla unico per 2D e 3D. Tocca una
  faccia o uno spigolo per vederne le misure e lavorarlo.
- **Tavola**: viste al primo diedro con linee nascoste, quote automatiche e cartiglio, in PDF, SVG o DXF.
- **Comandi scritti** (`>_`): `piastra 80x50x5 r=4`, `fori_angoli m=8 vite=M5`, `aiuto` per l'elenco.

**Porta per ALIAJ Kreshnik AI** (`banco/BancoProvider.kt`, `content://it.nik.foto3d.banco`): ALIAJ manda i comandi, Foto3D
disegna in una WebView senza schermo e rende anteprima e file. Entra solo l'app con il nome **e** la firma di ALIAJ; se un
giorno ALIAJ cambia chiave, va aggiornata l'impronta in `BancoProvider.AMICI`. I disegni sono gli stessi del Banco sullo
schermo. Il workflow «Prova Banco 2D e 3D» (`banco2d.yml`) rifà tutto il giro su un emulatore Android a ogni modifica.

Limiti: niente DWG (salva in DXF), i filetti veri oltre 16 giri restano disegnati, il montaggio di più pezzi non c'è.

## Come lavora il motore del telefono
Foto → scontorno ML Kit → ritaglio quadrato su sfondo grigio (come TripoSR) → encoder ONNX (triplane) → campionamento della densità su una griglia n³ → rimozione frammenti e riempimento cavità → taglio piano della base → superficie con Surface Nets (chiusa per costruzione) → levigatura Taubin con base bloccata → colori dal decoder → rotazione Z-su, scala in mm, centratura → STL + 3MF.

## Se qualcosa non va
- **Modello capovolto o sdraiato**: *Correggi → Avanzate → lato verso l'alto*.
- **L'app si chiude con TripoSG a piena precisione**: passa a «Alta · 8 bit» (dal lavoro dopo lo fa da sola).
- **Errore di memoria con risoluzione alta**: scendi di un livello (TripoSR 160, TripoSG 385).
- **Lo sfondo finisce nel modello**: lo scontorno non ha riconosciuto il soggetto; sfondo più uniforme.
- **Il modello non somiglia**: «Condividi diagnosi scontorno (zip)» e «Copia rapporto» nel modello, da mandarmi.

## Libreria pronta e modelli dalla rete
**Libreria pronta (v6).** Al primo caricamento su GitHub, dopo TripoSG, partono tre passaggi in più:
- *libreria_piano*: fa l'elenco dei modelli. Sono circa 1000 oggetti scansionati da Google (CC-BY 4.0) e circa 6500 modelli Objaverse con licenza CC0, CC-BY o CC-BY-SA: cinque per categoria, fino a 32 per le categorie umane (persone, statue, busti, teste, mani, figurine). In più **131 parti generate da MakeHuman (CC0)**, tutte chiuse e in misura reale: 28 teste (7 forme del cranio × uomo/donna, giovane/anziano), 12 nasi, 12 orecchie, 8 bocche, 2 occhi, 7 mani, 6 piedi, 18 corpi interi (uomo/donna/bambino/anziano × magro/medio/robusto), 14 acconciature (rasati, corti, medi, voluminosi, caschetto, coda, chignon), 16 capi (maglietta, maglia, canottiera, giacca, pantaloni, pantaloncini, scarpe, gonna, collant) e 8 accessori (occhiali tondi e squadrati, berretto, cappello con tesa, anello, bracciale, orologio, collana). Lo stesso passaggio prepara la **testa deformabile** (`testa.bin`, 37 forme e 21 punti del viso) usata dalla guida.
- *libreria*: 24 lavori in parallelo, circa 2-3 ore. Per ogni modello applica gli **standard d'ingresso**:
  - **mesh pulita**: vertici uniti, triangoli degeneri e doppi tolti, frammenti volanti tolti, **buchi chiusi** (anelli di bordo quasi piani, chiusi a ventaglio col verso giusto; i bordi aperti per scelta, come foglie e gusci storti, restano); scarta mesh rotte, modelli piatti (quadri, decal) e troppo frammentati;
  - **posa canonica**: Z in su, appoggiato a terra; se c'è un piano di simmetria verticale lo porta su X = 0 (davanti/dietro = ±Y); riconosce la simmetria di rotazione (vasi, tazze, ruote);
  - **misura reale**: gli oggetti scansionati sono già in mm veri; gli altri vanno alla misura tipica della loro categoria (un'auto 4,5 m, una tazza 120 mm…), se nota;
  - **famiglia con pesi e sottofamiglia** (duri, morbidi, abbigliamento, accessori, veicoli, astronavi, architettura, parti del viso e del corpo, capelli). Decide prima la categoria LVIS (scelta a mano); **CLIP** guarda il modello e pesa poco se la categoria è nota, tutto se non lo è, e scarta scene e stanze. Nella v2 CLIP metteva in Meccanica centinaia di oggetti grigi (armadi, scarpe, scatole): ora conta la frase più simile per famiglia e Meccanica ha frasi strette;
  - poi alleggerisce a 40.000 triangoli e fa le **impronte**: 24 viste (8 azimut × alzi 5°, 22°, 45°), sagome 96×96, profondità 32×32 e impronte del lettore di TripoSG.
- *libreria_pubblica*: crea la release **libreria-v6**, con autori e licenze in `ATTRIBUZIONI.txt` e il conteggio degli scartati per motivo. Sagome, profondità e impronte sono compresse e le impronte ridotte da 1024 a 256 numeri (componenti principali, errore medio sul confronto 0,007): l'indice da scaricare passa da circa 345 MB a circa 75 MB.

**Ricerca in due passi.** «Cerca simili» confronta la foto con tutte le viste (sagoma, anche specchiata, e contenuto), poi sui migliori controlla contorno e profondità e affina l'angolo fra le viste vicine. Ogni risultato dice se la somiglianza è *affidabile* (da 80%), *discreta* o *debole* (sotto 60%; senza TripoSG installato le soglie salgono a 90% e 75%, perché la sola sagoma distingue poco). Soglie e pesi sono tarati sulla libreria vera: 400 modelli visti da angoli fuori dalle 24 viste, con sagoma rovinata e profondità stimata finta; il modello giusto esce primo l'89% delle volte con l'impronta di contenuto, il 50% con la sola forma. «Usa come base» allinea il modello vero alla sagoma della foto al grado (±30° di azimut, ±15° di alzo, specchio) prima di girarlo e adattarne la larghezza.

**Impronte vecchie.** I modelli della tua libreria descritti col formato 1 (8 viste) funzionano ancora; in **Libreria** compare «Aggiorna le impronte di N modelli» per rifarle nel formato 2. Lo stesso pulsante appare quando aggiorni TripoSG e le impronte di contenuto vanno rifatte.

Nell'app: **Libreria → Scarica la libreria pronta**. Scarica solo l'indice: circa 75 MB con la *libreria-v6* (compressa), circa 350 MB con la vecchia *libreria-v5*. Si scarica dall'app, non è dentro l'APK. Da quel momento «Cerca simili nella libreria» guarda anche lì, e «Usa come base» scarica soltanto quel modello.

**Dalla rete.** Nella pagina «Nuovo», sotto i risultati della libreria, trovi **Cerca in rete**. L'app riconosce l'oggetto da sola (offline) oppure usa le parole che scrivi tu, in inglese. Poi cerca su Sketchfab e su Thingiverse e ordina i risultati in base alla somiglianza con la foto. Per scaricare servono le chiavi gratuite del tuo account, da inserire in **Libreria → Ricerca in rete**:
- Sketchfab: sketchfab.com → Impostazioni → *Password & API* → **API Token**.
- Thingiverse (facoltativa): thingiverse.com/developers → *Create an App* → **App Token**.

Per rifare la libreria pronta, elimina la release *libreria-v6* e ricarica il progetto. **La libreria corrente è la v6.** La *libreria-v5* è solo per compatibilità: i telefoni che l'hanno installata prima della v6 (o con un APK vecchio) scaricano da lì i singoli modelli con «Usa come base», quindi non va cancellata finché qualcuno la usa. L'app nuova prova sempre prima la v6. Le precedenti sono state eliminate.

## Guida della forma
Dopo il motore (TripoSG o TripoSR), la forma si corregge con la foto principale. Le superfici si spostano **solo lungo la direzione di vista**, quindi la sagoma vista dalla foto resta identica:
- **Davanti dalla profondità della foto** (Depth Anything V2 Small), **spento di serie**: misurato con TripoSR su 8 teste e statue di forma nota (dicembre 2026) peggiora quasi sempre il davanti (Max Planck da 47 a 26 punti F1, nefertiti da 46 a 37; dove va meglio non cambia niente). Resta in Opzioni per provarlo. La stima è relativa: si adatta alla forma del motore (due passate, scartando i pixel che sbagliano di più) e si usa solo se l'accordo arriva a `Thresholds.DEPTH_MIN_AGREEMENT`; il peso cresce con l'accordo ed è pieno da `Thresholds.DEPTH_FULL_TRUST`. Da questa voce dipendono anche il viso e le mani fini e la correzione dalle altre foto.
- **Viso**: 478 punti di MediaPipe, ritaglio della foto ad alta risoluzione con la sua profondità. Il rilievo prende la scala dai punti 3D, così naso e occhi non escono né schiacciati né gonfiati. Peso 90%.
- **Mani**: 21 punti per mano, stesso dettaglio fine (peso 75%). Dove la foto mostra lo spazio fra le dita, il volume lì si toglie («palmo palmato»), con un limite di sicurezza: se toglierebbe più del 30%, l'allineamento è sbagliato e non tocca niente.
- **Retro dalla libreria**, **spento di serie** (al banco, con un modello simile ma non uguale, la forma intera peggiora: nefertiti da 63 a 53 punti F1, Lee Perry-Smith da 40 a 31): il modello più simile (tuo o della libreria pronta, solo se la somiglianza è almeno «discreta»), allineato al grado, dà la forma del retro, che è dove il motore inventa. Peso 60% se affidabile, 35% se discreta. Se il modello è simmetrico e la foto lo vede di fronte o di schiena, la correzione si fa simmetrica destra/sinistra.
- La rifinitura della superficie interroga il motore nel punto «di partenza» corrispondente, quindi non annulla le correzioni.

- **Altre foto**: ogni foto allineata (di lato, di schiena; sagoma d'accordo almeno `Thresholds.EXTRA_VIEW_MIN_IOU`) corregge con la sua profondità il lato che vede, dopo la foto principale. Con una foto di schiena il retro dalla libreria pesa meno (×0,3): la foto vera vale di più.
- **Teste a parte** (anche con TripoSR, `engine/HeadPatch.kt`): se il viso è piccolo nella foto (fra `HeadPatch.MIN_FACE` e `HeadPatch.MAX_FACE` del soggetto) TripoSR lo fa piatto, come un bassorilievo. La testa si ritaglia dalla foto a piena risoluzione, il motore la genera da sola e torna al suo posto (scala dai pixel, profondità dal davanti del viso). Il ritaglio ha la **forma di una testa**: con le spalle se i lati sono liberi, solo ovale e collo dove la foto finisce o c'è una mano, perché con un taglio dritto TripoSR fa una cartolina con il viso in rilievo. **I lineamenti tornano dove sono nella foto**: TripoSR guarda con la prospettiva e naso, bocca e mento gli escono il 7–9% di viso più in alto (misurato su una foto vera e su tre teste note); l'app rende la testa in creta, MediaPipe ci ritrova i suoi punti e la differenza la corregge (`HeadPatch.warp`). Dal lato che la foto taglia, solchi e buchi fra viso e nuca si chiudono (`HeadPatch.mend`). Se il viso esce al contrario o piatto (di profilo può succedere), o se sulla testa generata MediaPipe non ritrova un viso (volti di 20–30 pixel), resta quello di prima. I codici restano nel modello: «Applica» non rigenera le teste.
  - **Griglia più fitta da sola**: di serie il volume di TripoSR è a 160, dove un viso piccolo è largo una ventina di celle e gli occhi spariscono. Quando c'è una testa da rifare la griglia sale a 257, 321 o 385, secondo quanto è piccola la testa e quanta memoria c'è (`finerGrid`). La superficie in più la decide la rifinitura, che chiede al motore. Sulla foto vera l'accordo del dettaglio del viso con le normali della foto va da 0,54 (160) a 0,58 (257) e 0,69 (385); sulle teste note, che sono lisce, l'errore non cambia. Se la memoria non basta si torna alla griglia di partenza.
  - **Teste di profilo** (`engine/HeadMold.kt`): di profilo TripoSR fa la testa a rovescio, una scodella, e MediaPipe non vede il viso nella foto intera. Dove ci sono capelli senza un viso l'app guarda più da vicino, con riquadri di tre misure e cinque inclinazioni, e accetta il profilo solo se almeno 5 prove concordano (`HeadMold.agree`). La testa la dà quella deformabile, con la rotazione vera e il cranio allargato fino ai capelli visti nella foto. Limiti: capelli lisci, niente ciuccio o berretto, orecchio del modello. Serve `hair_segmenter.tflite` (negli aiuti).
- **Teste a parte per i motori del PC e del Mac** (`server/teste.py`, vedi `server/LEGGIMI.md`): lo stesso passaggio fatto dal server sulle mesh, con il motore scelto. L'app manda la foto, la sagoma del soggetto e la scelta fatta in Opzioni.
- **Mani ricostruite dai 21 punti**, **spente di serie**: falangi come cilindri arrotondati con proporzioni anatomiche, palmo pieno, avambraccio. Escono ossute e, con la mano appoggiata a testa o corpo, prima cancellavano la mano e scavavano un buco. Ora in quei casi (e se la mano resterebbe staccata) si lascia quella del motore. Solo se la mano, vista dalla foto, cade dentro la sagoma almeno per `Thresholds.HAND_MIN_INSIDE`.
- **Testa completa dai punti del viso** (la testa deformabile è dentro l'app): il motore a volte fa solo una maschera, vuota dietro, o la foto taglia la testa in alto. La testa deformabile si adatta ai punti 3D del viso (posizione, rotazione, scala e 37 forme) e poi:
  - si stringe dentro la sagoma della foto, senza mai essere tagliata in piano;
  - se la testa del motore è già tonda (profonda almeno `HeadFit.DEEP_ENOUGH` di quella adattata) si schiaccia su di lei e chiude solo i buchi; se manca meno di `Thresholds.HEAD_MIN_MISSING` non si tocca niente, così capelli e cappelli restano;
  - riempie tutto quello che sta fra il viso del motore e la nuca, senza passare davanti a quello che la foto vede;
  - il collo scende e rientra finché entra nella schiena;
  - se il bordo della foto taglia i capelli, la cima si chiude tonda continuando la sezione dei capelli.
  Si usa solo se i punti tornano con una testa (errore sotto `Thresholds.HEAD_FIT_MAX_ERROR`) e se cade nella sagoma almeno per `Thresholds.HEAD_MIN_INSIDE`. Misure sul PC, distanza media dalla forma vera su tutto l'oggetto (più bassa è meglio): Max Planck 5,1 → 2,1, Igea 3,5 → 2,4, Max Planck tagliato dalla foto 11,5 → 3,3; dove la testa era già intera resta uguale.

I modelli servono una volta: **Opzioni → Guida della forma → Scarica gli aiuti** (release *aiuti-v1*, circa 110 MB, licenze Apache 2.0). Ogni passo è descritto nelle note del modello.

## Esportazione, rapporto, visualizzatore
- **GLB con texture**: il colore del modello completo cotto su un'immagine (2048 o 4096 px), così il modello leggero tiene il dettaglio del colore e si vede colorato in Windows, Android e sui siti (molti ignorano i colori sui vertici). In prova su strisce sottili: colore giusto sul 97% dei triangoli, contro il 31% coi soli colori ai vertici.
- **Rapporto di prova** (nel modello): motore, griglia, allineamento delle foto, candidati della libreria con le parti del punteggio, accordo della profondità, zone fini, mani, tempi e opzioni, in un file JSON da condividere per tarare le soglie sulle foto vere.
- **Visualizzatore di immagini**: tocca una foto (nel modello, nell'elaborazione, nelle immagini generate) o la lente sulle miniature: schermo intero, due dita per ingrandire fino a 10×, doppio tocco per 3× nel punto toccato, scorrimento per passare alla foto dopo.
- **Velocità di TripoSG**: in Opzioni si può provare XNNPACK (sperimentale); il rapporto di prova riporta i tempi per confrontare.

## Scanner 3D (ARCore)
Dalla schermata iniziale: **Scanner 3D · gira attorno all'oggetto**.
1. Scegli la grandezza del cubo (≤ 25 cm, ≤ 50 cm, ≤ 1 m, ≤ 2,5 m): 128 voxel per lato, quindi 2 mm, 4 mm, 8 mm, 20 mm di dettaglio.
2. Inquadra e **tocca il piano** su cui poggia l'oggetto (consigliato: la base viene tagliata piatta) oppure l'oggetto stesso.
3. Gira attorno piano. La superficie cresce sopra l'oggetto: **rosso** = vista poco, **giallo**, **verde** = vista bene.
   La cupola in basso mostra i lati già fotografati (spicchi = giro attorno, anelli = altezza; il pallino bianco sei tu);
   in alto il suggerimento su dove andare e gli avvisi (troppo veloce, sfocato, poca luce).
4. **Fine**: modello chiuso in millimetri in più formati: `scan.glb` (colori, lo apre quasi ogni visore), `scan.stl`,
   `scan.obj`, `scan.3mf` (Bambu/Orca) e `scan.ply`. Vengono **copiati da soli in `Download/Foto3D/Scansioni/<data>/`**,
   quindi restano anche chiudendo o disinstallando l'app. «Apri GLB con…» lo manda direttamente al tuo visore.
5. **Rifinitura fotogrammetrica** (automatica se hai scaricato gli «aiuti per la forma»): per ogni foto chiave
   (fino a 48) Depth Anything stima una profondità fine, che si tara in metri sul volume di ARCore e si accetta
   solo entro 2 voxel dalla superficie nota; le foto si fondono in un volume a **voxel metà** (1 mm nel cubo da
   25 cm). La forma resta quella misurata, il dettaglio arriva dalle foto. Nel risultato: da quante foto.

6. **Fotogrammetria densa** (automatica): per ogni foto chiave una mappa di profondità dal confronto con 4 foto
   vicine (plane-sweep stereo, come COLMAP/OpenMVS, con le pose di ARCore). Un punto resta solo se almeno due
   foto vicine lo vedono alla stessa profondità. Poi tutto si fonde nel volume.
   - **Telefoni senza profondità di ARCore** (o profondità che non arriva): la forma viene tutta dalle foto.
     Si cerca anche oltre il cubo, così lo sfondo con trama (tavolo, pavimento) svuota lo spazio attorno
     all'oggetto. Un voxel diventa vuoto solo se lo dicono almeno 4 foto: un falso abbinamento da solo non
     scava gallerie. Quello che nessuna foto vede (sotto l'oggetto) resta pieno fino al piano, quindi il
     modello esce chiuso. Servono un oggetto con trama, uno sfondo non uniforme e tante foto da angolazioni vicine.
     Prova sintetica (32 foto, senza profondità): nel prototipo la parte vista ha 0,6 mm di errore mediano e
     l'85% entro 4 mm; il test richiede meno di 1,5 mm e almeno il 75%.
   - **Con la profondità**: si cerca solo a ±4 voxel dalla superficie nota, a doppia risoluzione. È dettaglio
     misurato che si aggiunge alla forma.
7. **Dettaglio dal confronto fra le foto** (automatico, non serve scaricare niente): è la fotogrammetria vera.
   Ogni punto della superficie si sposta avanti o indietro lungo la sua normale, al massimo di 1,5 voxel, finché un
   quadratino 5×5 attorno a lui combacia nella foto che lo vede meglio e in altre 4 foto prese da angolazioni
   diverse (correlazione normalizzata, quindi indifferente all'esposizione). Prima di tutto ogni foto si riallinea
   al modello, spostandola al massimo di 4 pixel, così gli errori di posa di ARCore non diventano finto rilievo.
   Dove la trama manca (superfici lisce e uniformi) la superficie non si tocca. Se alla fine le foto non combaciano
   meglio di prima, la mesh torna com'era. I numeri sono in `scan.json` alla voce `mvs`.
   Prova sintetica (sfera con rilievo di ±2,4 mm, 32 foto): il test richiede che l'errore scenda almeno del 30%;
   nel prototipo è sceso da 0,88 a 0,35 mm. Con errori di posa simulati di 2 mm e 0,3° per foto il test richiede
   che la superficie non peggiori; nel prototipo l'errore è sceso a 0,53 mm.

Ogni scansione resta in `files/scans/<data>/`: le foto chiave (`frames/`), `poses.json` e le pose in formato COLMAP
(`colmap/sparse/0/`), in scala vera, pronte per una fotogrammetria densa (COLMAP / OpenMVS / Meshroom).
Superfici lucide, trasparenti o tutte uguali vanno opacizzate (spray per scansioni). Serve ARCore (Google Play Services per AR):
se manca, lo scanner chiede di installarlo; senza profondità salva solo foto e pose.

## TripoSG: precisione e memoria
In Opzioni → TripoSG: **Veloce · 4 bit**, **Alta · 8 bit**, **Molto alta · 16 bit**, **Massima · 32 bit**. L'app guarda la memoria libera prima di
ogni lavoro e sceglie da sola: piena precisione normale, piena precisione *snella* (pesi letti dal file senza la seconda
copia pre-impacchettata, guida con/senza foto in due tempi) oppure 8 bit. Se la piena precisione fa chiudere l'app,
dal lavoro dopo usa da sola l'8 bit (pulsante «Riprova» per tornare indietro).
L'8 bit lo crea GitHub (job `triposg_q8`) dalla piena precisione già pubblicata e lo pubblica solo se la forma
coincide con la piena precisione almeno al 95% (IoU). È «solo pesi»: pesi int8 per canale (1/4 della memoria),
calcolo a piena precisione. Risultato della prova: forma uguale al 96,8%, 1,55 GB, circa 1,5× il tempo per passo
della piena precisione sul server. La quantizzazione dinamica (anche le attivazioni a 8 bit) si fermava all'85%.

Il 16 bit è un'alternativa in più (non sostituisce niente): job `triposg_q16`, script `tools/quantize_triposg_q16.py`.
Pesi int16 per canale + DequantizeLinear (~2,9 GB, metà della piena precisione), calcolo a 32 bit; si pubblica solo
se la forma coincide con la piena precisione almeno al 99% (IoU). Non è float16 apposta: sul telefono ONNX Runtime
converte i pesi float16 in float32 al caricamento e la memoria tornerebbe ~5,8 GB; DequantizeLinear invece resta a
16 bit in memoria (stesso trucco dell'8 bit), e un intero a 16 bit per canale è più preciso del float16 sul peso.
I dati superano i 2 GB di un file di release: sono in pezzi `transformer_q16.partN.data` che l'app riunisce.
Gira sempre in modalità snella: in modalità normale il picco al caricamento arrivava a ~1,7× i pesi e HyperOS chiudeva l'app.
Prima di aprirlo l'app riordina il grafo (`engine/OnnxLight.kt`, meno di 1 MB, i pesi non si riscaricano): ONNX Runtime
riportava a 32 bit ~3 GB di pesi tutti all'inizio di ogni chiamata, e per farci stare quelli Android buttava fuori i pesi
compatti, riletti poi dalla flash a ogni passo. Ora una matrice alla volta: memoria di lavoro da 4,1 a 1,8 GB, forma identica al bit.

## Ricreare l'app da zero su GitHub
Così l'app è del tutto indipendente: scarica il modello da internet una volta sola e poi lavora offline.
1. Su github.com crea un account e un repository nuovo **pubblico** (es. `foto3d-app`), con la spunta
   «Add a README». Deve essere pubblico perché l'app possa scaricare il modello senza password.
   Pubblico non vuol dire libero: con il file `LICENSE` (tutti i diritti riservati) il codice resta tuo.
2. Carica i file del progetto **così come sono nel repository** (cartelle `app`, `tools`, `gradle`, `.github`
   e i file alla radice), non uno zip: con i file veri si vede cosa cambia in ogni commit e i test girano.
3. Il workflow è già in `.github/workflows/apk.yml`.
4. Scheda **Actions** → «Crea app Foto3D». La prima volta prepara anche il modello: circa 20–30 minuti.
5. Quando è verde, apri la pagina **Releases** del repository (colonna a destra), scarica **Foto3D.apk** dal
   telefono e installalo, consentendo le app sconosciute.
6. Nell'app: **Impostazioni → Scarica il modello da internet** (circa 1,6 GB, meglio in Wi-Fi), una volta sola.
Da lì il motore del telefono funziona sempre, senza rete e senza Mac. Il Mac resta un'opzione in più
per la qualità alta (TRELLIS.2), quando è raggiungibile.


## Facoltativo: il Mac (TRELLIS.2)
Il Mac non serve. Se vuoi usarlo come motore in più (TRELLIS.2, qualità alta) quando è nella stessa Wi-Fi:
1. Sul Mac, con internet: `cd ~/foto3d && bash prepara_telefono.sh`. Prepara il modello 3D (TripoSR) e il
   generatore di immagini (SDXS) per il telefono, circa 3 GB, e controlla che diano gli stessi risultati
   degli originali.
2. Crea l'APK con **Android Studio** sul Mac (Open → cartella del repository → Build → Build APK(s)) e installalo.
3. Avvia il server (icona **Foto3D server**, vedi `server/LEGGIMI.md`; il vecchio `start.sh` funziona ancora).
   Nell'app: Opzioni → indirizzo del Mac e codice che mostra il server → Verifica, poi **«Scarica modello dal Mac»** e
   **«Scarica il generatore dal Mac»**.
Da quel momento il telefono genera 3D e immagini da solo: senza internet, senza Mac, senza GitHub.

Poi **Opzioni → Indirizzo del Mac** (quello mostrato da `start.sh`, es. `192.168.1.23:8000`) → **Verifica**.
Con il motore Mac puoi chiudere l'app: il lavoro continua sul Mac e il risultato si scarica quando riapri.

**A che punto è e quanto manca.** Nella scheda «In corso» un lavoro sul Mac mostra le fasi (invio foto con la
percentuale vera dei byte inviati, coda, calcolo, download del modello), la percentuale complessiva, il tempo
trascorso e quanto manca; le stesse cose sono nella notifica, che tiene vivo l'invio anche a schermo spento.
Il tempo rimanente viene dal Mac se lo manda, altrimenti dall'ultimo lavoro finito con lo stesso motore.

**Perché non si fermi.** L'invio riprova da solo 5 volte (attese di 5, 15, 30 e 60 s). Se il Mac non risponde il
telefono aspetta fino a 2 ore invece di arrendersi. Se il Mac non conosce più il lavoro (risposta 404, server
riavviato) o lo dichiara interrotto, le foto si rimandano da sole (al massimo 3 volte). Un lavoro rimasto a metà
quando l'app è stata chiusa riparte da solo alla riapertura, o con «Riprendi».

Campi facoltativi che il server del Mac può aggiungere a `GET /api/jobs/{id}` (l'app li usa se ci sono):
`progress` (0–1) o `pct` (0–100) del calcolo, `eta_s` (secondi che mancano), `heartbeat_age_s` (secondi
dall'ultimo segno di vita del calcolo: oltre 180 il lavoro si considera perso) oppure `stale: true`, e
`status` = `lost`/`interrupted` per un lavoro che dopo un riavvio non ha più nessun calcolo dietro.

## Somiglianza (busto e mini figura)
Due motori nuovi nella pagina «Nuovo», senza IA pesante (circa un minuto, poca memoria):
- **Somiglianza: busto** — la testa deformabile (MakeHuman, 37 forme) si adatta ai 478 punti del viso di MediaPipe, in
  millimetri veri (scala dalla distanza fra le pupille). Capelli dalla foto (zona né pelle né viso attaccata alla testa,
  spessore dalla sagoma, capelli lunghi dietro e sulle spalle), busto dalla larghezza della sagoma riga per riga.
- **Somiglianza: mini figura** — stessa testa con lineamenti ammorbiditi, corpo piccolo in proporzione (≈ 2,3 teste).
Tutto finisce in un volume unico: superficie chiusa e stampabile, colori dalla foto davanti e colori medi dietro.
Servono gli «aiuti per la forma» (punti del viso) e la testa deformabile (dentro l'app).
La «Quota reale» con asse «altezza» decide l'altezza in mm (predefinita 120 per il busto, 90 per la mini figura).
- **Dettaglio del viso oltre le forme**: le 37 forme danno le proporzioni ma un viso «medio». Dopo l'adattamento, i ~468
  punti del viso tirano il davanti della testa con una deformazione liscia (bilaplaciana, soprattutto lungo la normale):
  la curva del naso, gli zigomi e la bocca di quella persona. Il retro non si muove; si tiene solo se avvicina i punti e
  non peggiora i 21 punti sicuri (`engine/FaceWarp.kt`, provato in `FaceWarpTest`).
- **Lineamenti accentuati** (Opzioni, 0–60%, predefinito spento): allontana il viso dalla testa media nella stessa posa,
  a parità di grandezza della testa. Un 20–30% rende la statuina più riconoscibile; oltre diventa caricatura.

## Scalpello e dettaglio dalla foto
Dopo la rifinitura sulla superficie vera (`mesh/Sculpt.kt`):
- **Spigoli vivi**: normali vere dal gradiente del modello, ogni vertice nel punto che sta meglio sui piani tangenti suoi e
  dei vicini (come il Dual Contouring), con controllo sul campo.
- **Dettaglio dalla foto** (shape-from-shading): si stimano la luce della foto e il colore del materiale (albedo). L'albedo
  si media solo dentro le zone dello stesso colore (cromaticità) e non attraversa i salti netti di luminosità, così
  disegni, scritte e strisce non diventano rilievo. Lo spostamento dei vertici si trova in un colpo solo ai minimi
  quadrati, imponendo per ogni triangolo la pendenza lungo la direzione della luce: è l'unica che le ombre di una foto
  sola osservano; di traverso decide una continuità debole. Il rilievo più largo di ~45 archi della mesh si toglie: la
  forma lenta la decide il motore.
- Forza (Opzioni → «Dettaglio dalla foto»): 60% = il rilievo nella misura che le ombre indicano, 100% = accentuato.
- Prova sintetica (sfera con bozzi, `SculptTest`): ampiezza ricostruita dall'11% al 57% del rilievo vero, correlazione da
  0,69 a 0,77; con strisce di colore sopra, rilievo inventato da 0,105 a 0,017 celle e rilievo vero ritrovato (correlazione
  da 0,03 a 0,73). Sono prove sul server: dicono se una modifica peggiora, non la fedeltà su una foto vera.

### Tutto si accende e spegne da Opzioni
| Opzione | Predefinito | A cosa serve |
|---|---|---|
| Scalpello: spigoli vivi | acceso | spigoli e angoli netti dopo la rifinitura |
| Dettaglio dalla foto | spento | rilievo fine dalle ombre; al banco, con il rilievo dalle normali acceso, in media non aggiunge niente |
| Disegni e scritte non diventano rilievo | acceso | spegnere solo su oggetti di un colore se sparisce rilievo vero |
| Riduzione del rumore | automatica | foto in poca luce: da ISO 1600 (più forte da 3200); «Sempre» anche con buona luce |
| Somiglianza: dettaglio del viso dai 468 punti | acceso | naso, zigomi, bocca veri oltre le forme medie |
| Somiglianza: lineamenti accentuati | spento | 20–30% più riconoscibile, oltre caricatura |
| Anteprima dal vivo della forma | acceso | nuvola di punti durante il calcolo |
| Dati dello scatto nel rapporto | acceso | ISO, tempo, diaframma, flash, formato di ogni foto (niente posizione né data) |

Ogni scelta finisce nel rapporto di prova (`opzioni`), così un risultato si può sempre ricondurre alle opzioni usate.
Codice in `engine/Likeness.kt` (Kotlin puro, provato anche sul PC).

## Correzioni di dicembre 2026
- **Controllo generale di TripoSR (23/12)**: ogni passaggio acceso di serie misurato da solo contro forme note (`tools/bench/bench_tripoSR.py`
  + `cli/BancoSR.kt`, che fa girare il codice vero dell'app). Punti F1 sull'oggetto intero o sul davanti, più alti = meglio:

  | Passaggio | Cosa è venuto fuori | Adesso |
  |---|---|---|
  | Testa completa (prima) | seconda testa staccata dietro il viso, collo a blocco | rifatta |
  | Davanti dalla profondità, viso e mani fini | peggiora quasi sempre: Max Planck davanti 47 → 26 | spento |
  | Retro dalla libreria | nefertiti intera 63 → 53, Lee Perry-Smith 40 → 31 | spento |
  | Correzione di bianco ed esposizione | peggiora 7 volte su 8: media 40,4 → 37,8 con foto giuste, 40,1 → 39,2 con foto buie | tolta |
  | Dettaglio dalle ombre | con il rilievo dalle normali acceso non aggiunge niente | spento |
  | Rilievo dalle normali | migliora la superficie, soprattutto sulla pelle vera: 46,6 → 50,1 | acceso |
  | Scalpello, rifinitura, sagoma rifilata | non cambiano quasi niente | accesi |
  | Mani dai 21 punti | su una foto vera cancellavano la mano nei capelli e bucavano la testa | spente |
  | Teste a parte (nuovo) | tre teste note su un corpo: errore del davanti da 2,19% a 1,52% dell'altezza della testa, accordo delle normali da 0,84 a 0,90; foto vera: accordo del viso con le normali della foto da 0,94 a 0,98, lineamenti fuori posto 3,0% del viso (4,0% il motore, 7,2% la testa a parte senza correzione) | accese |
- **Anelli concentrici sulla superficie** (guida della forma): il davanti e il dietro del volume si leggevano a gradini
  di mezza cella; spostando la superficie verso una profondità liscia, i gradini restavano impressi come curve di
  livello. Ora si cerca il punto esatto lungo il raggio di vista (`ShapeGuide.refine`).
- **Profondità che peggiora il modello**: si usa solo se segue la forma del motore (accordo almeno `Thresholds.DEPTH_MIN_AGREEMENT`) e con un peso che
  cresce con l'accordo; freno sulle pendenze (niente crepe fra mento e collo); retro dalla libreria più prudente.
- **16 bit che faceva chiudere l'app**: modalità snella, memoria contata al netto della soglia di Android, dopo un
  minuto di attesa si passa all'8 bit; se il 16 bit chiude comunque l'app, da lì si usa l'8 bit (Opzioni → Riprova).

## Gusci vuoti, rilievo e reti delle normali (22-23 dicembre 2026)

- **Gusci vuoti** (`mesh/Shells.kt`): TripoSG spesso non dà un pieno ma una buccia più sottile di una cella della griglia. La
  griglia la prendeva a tratti (sulla testa di Max Planck 3.257 frammenti) e la pulizia li buttava: viso sparito. Ora le
  pareti perse si ritrovano chiedendo al motore il valore proprio lì, e l'interno si riempie se è chiuso o aperto solo da
  sotto con la parete sottile (il taglio di un busto). Tazze, vasi, finestre e basi cave a parete spessa restano com'erano.
  Max Planck: distanza media dalla mesh vera da 5,6% a 1,3%, F-score 1% da 35 a 61. Costa due o tre secondi. Vale anche con
  «Rielabora» sui modelli già fatti; si spegne in Opzioni.
  Il pieno scende anche dentro l'orlo strappato di un busto, finché almeno metà del bordo è ancora parete.
  Dove la parete si attacca a una parte già piena non restano più crepe, la superficie segue la cresta della parete anche se
  il campo lì non arriva alla soglia, e i punti di cui il motore non è sicuro seguono i vicini invece di fare grumi (normali
  di Max Planck 0,881 → 0,906, Igea 0,823 → 0,843).
- **Lamiere aperte** (carrozzerie, vestiti, foglie): non hanno un dentro da riempire e finivano in briciole, o in «Superficie
  vuota». Ora si ingrossano fino a due celle, e i tratti in cui il motore vede la parete ma con poca forza (la portiera del
  maggiolino) si chiudono; finestrini e passaruota restano aperti. Maggiolino vero: F-score 1% da 14 a 69.
- **Forme da provare** (Opzioni → TripoSG, da 1 a 4): lo stesso motore con la stessa foto dà forme diverse da un seme all'altro
  (F-score 1% da 58 a 78 sull'armadillo). L'app le genera intere, le vota con la foto e tiene la migliore. Sul banco (10
  soggetti, 4 semi) il voto sceglie la migliore 6 volte su 10 e mai la peggiore: in media +2,6 con 3 forme, +4,1 con 4. Il
  tempo si moltiplica. Scegliere dopo i primi passi non funziona: la stima a 4-9 passi non dice ancora chi vincerà.
- **Viso sulla nuca** (`engine/Nape.kt`, Opzioni → TripoSG «Togli il viso sulla nuca», acceso): nei ritratti TripoSG a volte rifà occhi e
  occhiali anche dietro la testa. La foto non lo vede, e nemmeno il voto. L'app rende la testa in creta da dietro, MediaPipe (soglia bassa,
  `Nape.CONFIDENCE`) ci cerca un viso e, se le orbite sono davvero incavate (`Nape.SOCKET`), la zona torna sulla curva della nuca; con «Forme da
  provare» quella forma perde `Nape.PENALTY`. Sul banco (`tools/bench/bench_nuca.py`): 16 forme di 4 teste note, nessuna nuca vera toccata; con un
  viso stampato dietro apposta, a tre forze su due teste, lo toglie 5 volte su 6 (il più debole gli sfugge) e la superficie passa da 6–22° a
  5–16° di scarto dalla nuca vera. Limite: con gli occhiali molto sporgenti o i capelli folti MediaPipe può non vederlo.
- **Lineamenti dei ritratti TripoSG: provati e scartati.** La correzione delle teste a parte (punti del viso ritrovati sulla creta) portata sui visi
  grandi: su 11 forme corrette i lineamenti si allontanano dal vero (1,36% → 1,52% del viso, peggio 9 volte su 11), la bocca resta uguale. TripoSG li mette già
  dove MediaPipe riesce a misurare; l'espressione è una questione di forma, non di posizione. Codice e banco sul ramo `ritratti`.
- **Fedeltà**: si misura sul pezzo FINITO, dopo tutti i ritocchi: sagoma 35%, altre foto 15%, forma (normali lente) 30%,
  dettaglio (normali veloci) 20%. I voti vecchi non sono confrontabili e spariscono finché non si preme «Rielabora».
- **Foto allineate al modello** (`engine/PhotoAlign.kt`): colori, rilievo e voto dipendono da dove la foto cade sul modello, e
  cadeva male: 2-6 mm fuori posto in media su un pezzo di 8 cm. Due cause: la sagoma del modello si allargava di una cella
  prima del confronto (scala 5% troppo piccola), e la fotocamera era sempre dritta e lontanissima. Ora si cercano anche giro
  fino, inclinazione e vicinanza della fotocamera (`ShapeGuide.View`: `pitch`, `persp`, `toView`), prima con la sagoma, poi,
  sulla superficie finita, con le normali della rete (`refine`). Errore medio, contro la fotocamera vera del banco: Max Planck
  3,2 → 0,3 mm, Lee Perry-Smith 2,3 → 0,7, Igea 3,3 → 0,9, bimba 3,8 → 1,5, maggiolino 5,7 → 1,1. La guida della forma
  (TripoSR) usa ancora la vista dritta (`Fit.flat`). Con le normali si decide anche fra direzioni che la sagoma confonde
  (davanti e dietro, o un ritratto tagliato dal bordo: Max Planck tagliato al naso, da 16 a 0,6 mm).
- **Rilievo dalle normali** (`Sculpt.normalRelief`): con la foto al posto sbagliato peggiorava la forma, con quella giusta la
  migliora ovunque. In più: niente cicatrici (lo spostamento si spegne da solo oltre la zona vista), poco peso accanto ai
  salti di profondità e dove la normale della foto è lontanissima da quella del pezzo. Nelle parti sottili le due facce si muovono insieme, e sulle
  carrozzerie (tutta lamiera) il rilievo non si fa. Due giri: 60 archi, poi 30. Media su
  otto teste e statue, sul davanti: normali +0,010, F-score 1% +1,3. Se la sagoma combacia poco con la foto il peso cala
  (`Thresholds.reliefTrust`).
- **Rete delle normali**: MoGe-2 (MIT) per tutto. Per gli oggetti mancava proprio nella release degli aiuti, e finivano alla
  rete addestrata sulle persone; ora si converte dai pesi originali (`tools/normali.py`). Anche sulle teste il rilievo con
  MoGe-2 viene meglio che con Sapiens (non commerciale), che resta solo di riserva e non si scarica più.
- **Banco**: «Banco del rilievo» (`tools/bench/bench_rilievo.py`) usa il codice vero dell'app, non una copia
  (`tools/bench/cli/Banco.kt`), e fra i soggetti ci sono pezzi senza viso.

## Memoria degli altri motori e lavori in coda (27 dicembre 2026)
I motori con i pesi dentro il file .onnx (TripoSR, lettore d'immagine e decoder di TripoSG, generatore di immagini, sei
viste, normali, scontorno) tenevano in memoria una o due copie dei pesi. Ora `engine/OnnxLight.kt` scrive accanto un grafo
piccolo (`*.ord.onnx`, pochi MB) i cui pesi puntano dentro il file scaricato, e `lightSession` apre quello; se non va, apre
l'originale. Picchi misurati su ARM (4 core, ORT 1.32), stessi risultati:

| Motore | Prima | Ora |
|---|---|---|
| TripoSR, analisi della foto | 3,7 GB | 2,1 GB |
| TripoSG, lettore d'immagine | 2,0 GB | 0,06 GB |
| TripoSG, preparazione del decoder | 1,3 GB | 0,5 GB |
| Immagini, disegnatore veloce | 1,6 GB | 0,3 GB |
| Immagini, disegnatore di qualità | 1,9 GB | 0,9 GB |
| Immagini, decoder di qualità | 1,6 GB | 1,0 GB |
| Normali Sapiens | 5,2 GB | 3,2 GB |

- I motori 3D girano uno alla volta (`heavyTurn` in AppViewModel): il secondo lavoro resta «In coda». Prima partivano
  insieme, e quello che aspettava memoria dopo 20 minuti finiva in errore.
- Gli scaricamenti interrotti riprendono da dove erano arrivati (`MacClient.download`: Range + ETag).
- La CPU resta accesa per 6 ore dall'ultimo avanzamento, non dall'inizio del lavoro.

## Memoria del trasformatore TripoSG: la catena di ripiego
La scelta del livello è in `engine/SgTierPolicy.kt` (Kotlin puro, provata in `app/src/test`):
- ordine fisso dal più fedele: 32 bit → 32 bit snello → 16 bit → 8 bit → 4 bit. Si scende e basta: i test
  controllano, per ogni combinazione di file scaricati e di memoria, che dopo una chiusura il livello non risalga
  e che la catena si fermi in pochi passi;
- prima di caricare, il telefono deve avere libera la memoria stimata (al netto della soglia di Android); il 16 bit
  aspetta al massimo un minuto, poi passa al livello sotto;
- un file segno (`caricamento_fp32.txt`, con livello e lavoro) resta su disco finché il trasformatore lavora: se
  al riavvio c'è ancora, Android ha chiuso l'app lì e quel livello si segna. Vale per tutti i livelli (anche l'8 bit
  → si passa al 4). Una chiusura voluta (arresto forzato, aggiornamento dell'app) non conta;
- dopo ogni passo il latente va su disco: dopo una chiusura il lavoro riprende dal passo salvato, anche con un
  livello diverso;
- `diagnosi/memoria.txt` del modello registra memoria libera, memoria del processo e **picco** prima del
  caricamento, ogni 5 passi e alla chiusura: resta anche se l'app viene chiusa, ed entra nel «Copia rapporto».

Nota tecnica: i pesi ONNX stanno in memoria nativa. Quando finisce non arriva un `OutOfMemoryError` di Java: o
ONNX Runtime dà errore, o Android chiude il processo. Per questo conta il controllo prima di caricare, non il catch.

## Misure: cosa vogliono dire
Le percentuali in questo file (forma uguale al 96,8%, giusto primo l'89%, 97% dei triangoli, 73% della nuca)
sono **prove sintetiche sul server**: confronti fra versioni del motore o casi costruiti apposta. Servono a
decidere se una modifica peggiora qualcosa, non dicono quanto è fedele il 3D di una foto vera su un telefono.
Il numero da citare fuori è un altro: una serie fissa di ~20 foto vere, generate sul telefono, con tempo, picco
di memoria (da `memoria.txt`), livello usato e voto 1–5 su somiglianza, forma e stampabilità.
