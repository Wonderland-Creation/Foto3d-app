# Server Foto3D (Mac e PC)

Lo stesso server per il Mac e per il PC Windows. L'app ci parla come sempre: Opzioni → Mac oppure PC → indirizzo → Verifica.

**Codice.** Quando parte, il server mostra un codice (per esempio `K7QM-4RTX`): si scrive una volta sola nell'app, in Opzioni →
Mac o PC → Codice. Senza codice non si vedono motori, lavori, foto e modelli. È salvato in `codice.txt` nella cartella del server:
cancellando il file se ne crea uno nuovo. Per sceglierlo tu, o per averne uno solo su Mac e PC: `"codice": "…"` in `config.json`.
Serve l'app aggiornata; l'app nuova con un server vecchio funziona lasciando il campo vuoto.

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
Nella cartella `Documenti\Foto3D-PC` vanno copiati `server.py`, `identita.py`, `guardiano.py`, `post.py`, `teste.py`, `strumenti.py`, `controllo_foto.py`,
`requirements-teste.txt` e la cartella `pc` (sostituendo quelli che ci sono); il resto (motori privati, `config.json`, `AVVIA-FOTO3D.bat`) resta com'è. Hunyuan3D-2.1 e i suoi script restano solo sul PC.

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

### Giro completo di TripoSG (`pc/rifinisci.py`)
Il PC non consegna più la forma come esce dal motore: fa gli stessi passaggi del telefono, con lo stesso codice (`pc/rifinitura.jar`,
compilato dai sorgenti dell'app con `tools/compila_rifinitura.sh`: va rifatto quando cambiano `mesh/` o `engine/`).
1. **Più forme**: 4 con una scheda da 8 GB in su (`"vram_gb"`), 1 altrimenti; si cambia con `"forme"` in `config.json`, `0` = come prima.
2. **Voto con la foto**: sagoma e normali, come nell'app. Nei ritratti metà del voto è del viso e della bocca: la stessa foto con lo stesso
   seme può dare un viso o un muso, e guardando tutta la figura il muso vinceva. Il foglio con tutte le forme e i voti è `forme.png`.
3. **Rifinitura della migliore**: gusci vuoti riempiti, superficie presa dal motore punto per punto (griglia 385, `--griglia`), rilievo dalle
   normali della foto (MoGe-2, licenza MIT), viso sulla nuca tolto nei ritratti. Niente colori: STL e 3MF escono bianchi come prima.
- **La prima volta** scarica da solo Java (44 MB) e la rete delle normali (419 MB) in `strumenti/`, con controllo dell'impronta. Chi li ha
  già: `"java"` e `"normali"` in `config.json`. Se manca qualcosa il modello esce lo stesso, più semplice, e gli avvisi dicono perché.
- «Foto intera» resta com'era: senza scontorno non c'è niente con cui confrontare la forma.

## Fermare, spegnere e accendere (dal telefono e da Wonderland Studio)
- **Fermare un lavoro**: `POST /api/jobs/{id}/ferma` (`da` = chi lo chiede, si legge dall'altra parte). In corso il motore si chiude subito e
  parte il prossimo; in coda esce dalla coda; un ritocco (teste, mani, colori) fermato lascia il modello che c'era. Il telefono può anche
  chiuderlo «Solo qui»: il PC lo finisce e l'app lo ritrova con «Riprendi».
- **Spegnere il server**: `POST /api/spegni`. Con lavori in corso risponde 409; con `comunque=si` si spegne lo stesso e quei lavori
  ripartono alla prossima accensione.
- **Accendere a distanza** (`guardiano.py`, facoltativo): si attiva in Wonderland Studio, Foto → 3D → «Dal telefono». È un piccolo programma che parte
  con Windows e, quando il server è spento, risponde al suo posto sulla stessa porta; con `POST /api/accendi` e il codice avvia
  `AVVIA-FOTO3D.bat`. Se l'avvio non riesce il motivo arriva sul telefono (`avvio.log`). Serve il PC acceso e non in sospensione.
- **Fuori casa**: una VPN verso la rete di casa; l'indirizzo lo trova l'app. Le porte non vanno aperte sul router: il collegamento non è cifrato.
- **Indirizzo che cambia**: non serve fissarlo sul router. Se il PC non risponde più al suo indirizzo, l'app lo cerca sulla rete e lo
  riconosce da `GET /api/chi?n=…`: il server firma un numero a caso con il codice, che quindi non viaggia finché non è lui (`identita.py`).
- **Invio ripetuto**: `chiave` in `POST /api/jobs`; la stessa chiave è lo stesso lavoro, non un doppione.

## Usarlo da altri programmi (multiutility, assistenti)
Base `http://localhost:8010` (PC). Ogni richiesta porta `Authorization: Bearer CODICE`; sullo stesso computer il codice si legge da `codice.txt`.
1. `GET /api/config` → `engines`: `id`, `label`, `note` («NON PRONTO: …» se manca qualcosa).
2. `POST /api/jobs` (multipart) → `{"id"}`. Servono `files` (una o più foto) ed `engine`. Facoltativi: `main` (quale foto è quella davanti),
   `name`, `dim_mm`, `dim_axis` (`altezza`, `larghezza`, `profondita`), `flat_base`, `base_cut_mm`, `rotate`, `teste_a_parte`,
   `maschera` (PNG, soggetto bianco su nero; senza, scontorna il motore).
3. `GET /api/jobs/{id}` ogni 2 secondi → `status`: `queued`, `running` (con `step`, `progress`, `eta_s`), `done`, `error` (con `error`).
4. Finito: `result.files` da `GET /api/jobs/{id}/files/{nome}`. `modello.stl` e `modello.3mf` per la stampa (Z in alto), `modello.glb`
   per visori e motori grafici (Y in alto), `anteprima.png` (davanti, di lato, dietro), `forme.png`. In `result` anche misure e `avvisi`.
5. `POST /api/jobs/{id}/reprocess` con le misure rifà solo la rifinitura (misure, base, viso rifatto). Risponde entro 6 secondi: con `finito` falso il
   lavoro va avanti, e si segue come al punto 3.

Un lavoro per volta: gli altri aspettano in coda. Da riga di comando, nella cartella del server:

    curl -H "Authorization: Bearer CODICE" -F engine=triposg_pc -F files=@foto.jpg http://localhost:8010/api/jobs

## Teste a parte (`teste.py`)
Nelle foto con il corpo o con più persone il viso è piccolo e il motore lo fa povero. Il server ritaglia la testa, la fa
generare da sola **allo stesso motore**, qualunque sia, e la rimette sul corpo.
- **Quando**: viso fra il 4% e il 33% del modello, al massimo 4 per foto. Costa circa una generazione in più per testa.
- **Il viso nuovo si scarta** se la sua forma 3D torna chiaramente peggio di quella vecchia con i punti del viso nella foto. Il
  controllo vede la forma larga, non il dettaglio. Il corpo non cambia: si taglia e si unisce solo la testa, il collo si raccorda.
- **Teste vuote dietro** (maschere): si riempiono, guardando solo dentro l'ovale della testa (un colletto alto non conta).
- **La testa rimessa si scarta** anche se, vista dalla foto, esce dalla sagoma del modello di prima e del ritaglio.
- **Se il viso della foto non si ritrova sul modello** la testa resta com'era e il lavoro lo dice negli avvisi.
- **Provato con** TripoSR (tre teste note su un corpo e una foto vera) e TripoSG (una testa nota: errore dalla forma vera da 1,60%
  a 1,39% dell'altezza della testa). Hunyuan3D, TRELLIS.2 e Direct3D-S2 non sono stati provati: girano solo sui computer di casa.
- I visi di profilo che MediaPipe non vede restano com'erano.
- **Se qualcosa manca** (librerie, modello dei visi, superfici non chiuse) il lavoro finisce come prima, con un avviso.
- **La prima volta** installa da solo le librerie di `requirements-teste.txt` e scarica i modelli di MediaPipe (serve internet).
  Se l'installazione non riesce non riprova: cancella il file `.teste_provate` nella cartella del server.
- L'app manda anche la sagoma del soggetto (`maschera`): serve a capire da che lato guarda il modello. Con un'app vecchia il
  server cerca i visi sul modello.
- **Si sceglie** nella pagina del PC (casella «Rifai le teste a parte») e nell'app (Nuovo → Testa a parte: No, Automatica, Sempre); `teste_a_parte` = `si` le fa anche dove di serie sono spente.
- **Oggetti accanto al viso** (megafono, cartellina): con «Automatica» la testa resta quella del modello intero, che viene meglio, e un avviso
  lo dice. Con «Sempre» si prova: il ritaglio si stringe per lasciarli fuori, il riempimento di una testa cava resta dietro al viso e, se il
  viso nuovo finisse coperto o si perdesse un pezzo della figura, si tiene la testa di prima.
- **Si spegne** nell'app (Nuovo → Testa a parte → No) o con `"teste_a_parte": false` in `config.json`, in alto per tutti i motori o
  dentro un motore. `"fronte": gradi` dice da che parte guarda un motore se non è il solito (+Z con Y in alto, +X con Z in alto).
- Nella cartella del lavoro restano `grezzo.glb` (com'era), `grezzo_teste.glb` e `teste.json` con i voti dei visi.

## A modello finito
- `POST /api/jobs/{id}/rifai` con `teste`, `mani`, `colori` = `si`: migliora un modello già fatto, senza rifarlo. Si possono mandare
  altre `files` con `viste` (0 non so, 1 sinistra del soggetto, 2 destra, 3 dietro): danno i colori veri di quei lati.
- **Mani a parte** (`mani.py`): come le teste. Le mani che toccano qualcosa (un mazzo di fiori) restano com'erano, e l'avviso lo dice.
- **Colori dalla foto** (`officina.colora`): `colori` = `si` anche su `POST /api/jobs`. Escono in `modello_colori.glb`; dove la foto non
  vede il colore arriva dalle parti vicine. Con TRELLIS.2, che ha colori suoi, subito dietro il contorno di qualcosa che sta davanti (il
  viso dietro un mazzo di fiori) valgono i suoi e non quelli della foto: lì prendeva il verde delle foglie. `result.sagoma` = quanto il modello combacia con la foto (0-100).
- `GET /api/jobs` elenca i lavori fatti; `GET /api/config?tutti=1` mostra anche il pezzo meccanico, che non usa IA.

## Officina e Libreria
- `officina.py` fa girare sul PC il codice vero dell'app (`pc/rifinitura.jar`, si rifà con `tools/compila_rifinitura.sh`): Clean Studio,
  Statua, colori, confronto con la foto, pezzo meccanico. Indirizzi `/api/officina…`; i modelli aperti restano 3 giorni in `officina/`.
- `libreria.py`: 6.800 modelli liberi, gli stessi del telefono. `GET /api/libreria?q=cappello` cerca anche in italiano (`pc/parole.json`),
  `/api/libreria/{n}/modello.bin` scarica solo quello. Indice e anteprime (16 MB) arrivano in `libreria/` alla prima ricerca.
  `POST /api/libreria/foto` (campo `foto`) cerca i modelli che somigliano a una foto: confronta il contenuto con la rete DINOv2 che
  TripoSG ha già sul PC e, se TripoSG non c'è, solo la sagoma (meno preciso). La prima volta scarica 55 MB di impronte.
- `occhi.py`: **occhi a strati** nel modello a colori (`modello_colori.glb`), da 20 a 25 secondi in più. MediaPipe trova i visi sul modello visto da più lati; la forma
  delle palpebre, lo sguardo e il colore dell'iride vengono dalla foto. La pelle attorno si rifà e dentro ci vanno pezzi separati: bulbo con l'iride incassata, pupilla,
  cornea trasparente (rifrazione 1,376), lacrima, ciglia; le sopracciglia diventano peli dove il motore le ha dipinte. Con gli occhiali la lente diventa
  vetro con la tinta della foto e l'occhio si fa sotto; se invece il motore al posto della lente ha fatto un bozzo color pelle, e la foto dice che lì c'è un occhio, il bozzo
  si toglie. Occhi chiusi, coperti da altro o troppo piccoli restano com'erano. L'app fa lo stesso da sola
  sui modelli del telefono (`LayeredEyes.kt`). Con più persone nella foto, chi è chi lo dicono la forma del viso, il posto che ha accanto agli altri e da che
  parte guardava la macchina: chi china la testa o è mezzo nascosto si ritrova, un viso finto fra i capelli no. In STL e 3MF ci va solo con `viso_stampa`. Si spegne con `"occhi_a_strati": false` in config.json, per un lavoro con `occhi=no` in
  `POST /api/jobs`, e su un modello già fatto con `POST /api/jobs/{id}/rifai` e `occhi=si` o `no`. La pelle tolta resta nel file in una mesh che nessun nodo usa
  (`extras.foto3d = "prima"`): Clean Studio e l'app la rimettono al suo posto quando serve una superficie sola, e dopo la pulizia gli occhi tornano nel GLB.
  Chi vuole una superficie sola (anteprima del telefono, OBJ, PLY, Clean Studio) ritrova la forma del motore, ma con l'immagine dell'occhio rifatto: quello che il
  motore dipinge a volte è una macchia bianca. Attorno agli occhi i triangoli sono più fitti, anche nell'STL (5% in più in tutto), sennò l'iride non ci sta.
- `bocca.py`: **bocca vera** nel modello a colori, nello stesso giro degli occhi (circa 6 secondi in più). La forma è quella media di scansioni vere (`bocca.bin`, da
  ICT-FaceKit): si cerca la posa che mette bordo del rosso e rima dove sono nella foto, poi ci si posa sul viso del modello e la pelle vecchia lì sotto si toglie. Il
  contorno di MediaPipe si corregge guardando dove la foto diventa più rossa. Colore e chiaroscuro vengono dalla foto alla luce del modello; solchi, pori e umido stanno
  nelle mappe. Se è aperta ci sono denti uno per uno, gengive, lingua, palato e fondo. Una bocca coperta (fiori, mano, mascherina) resta com'era: lo dicono quanto
  sporge e il colore nella foto. L'app fa lo stesso da sola sui modelli del telefono (`RealMouth.kt`, `MouthShape.kt`, `MouthPhoto.kt`): chi cambia una misura qui la cambia
  anche là, e `app/src/main/assets/bocca/bocca.bin` dev'essere una copia di `bocca.bin`. In STL e 3MF ci va solo con `viso_stampa`. Si spegne con `"bocca_vera": false` in config.json, per un lavoro con `bocca=no` in `POST /api/jobs`, e su un modello già fatto con `POST /api/jobs/{id}/rifai` e `bocca=si` o `no`.
- `naso.py`: **naso vero** nel modello a colori, nello stesso giro di occhi e bocca (circa 8 secondi in più) e prima della bocca, che si ferma dove comincia lui. La forma è
  quella media di scansioni vere (`naso.bin`, da ICT-FaceKit: dorso, punta, ali, columella e due narici cave) con le forme che può prendere: i punti del viso dicono dove
  stanno ali, punta e narici, la superficie del modello quanto sporgono. Il naso sporge, quindi prima si ricava da dove è stata scattata la foto: senza, punta e narici
  finivano un paio di millimetri più su. L'apertura di ogni narice si legge nella foto, una per una; se lì si vede pelle vuol dire che la punta la copre, e si chiude. Dalla
  foto si prende il disegno della pelle, non la luce: mezzo naso in ombra non lascia macchie. I baffi arrivano fino alla base del naso, e la rampa che i motori del telefono fanno dal labbro alla punta si spiana. I triangoli grandi della pelle vecchia si tagliano lungo il bordo (`occhi.taglia`); pori, lucido e ombra dentro le
  narici stanno nelle mappe. Un naso coperto, troppo di lato o che non è di persona resta com'era. L'app fa lo stesso da sola sui modelli del telefono (`RealNose.kt`,
  `NoseShape.kt`): chi cambia una misura qui la cambia anche là, e `app/src/main/assets/naso/naso.bin` dev'essere una copia di `naso.bin`. In STL e 3MF ci va solo con `viso_stampa`. Si spegne
  con `"naso_vero": false` in config.json, per un lavoro con `naso=no` in `POST /api/jobs`, e su un modello già fatto con `POST /api/jobs/{id}/rifai` e `naso=si` o `no`.
- `orecchie.py`: **orecchie vere** nel modello a colori, una per lato e mai specchiate (un paio di secondi). La testa si guarda di fianco: la gobba che c'è sul modello dà posto, altezza,
  larghezza, inclinazione e sporgenza; le pieghe (elice, antelice, conca, trago, lobo) sono quelle medie di scansioni vere (`orecchio.bin`, da ICT-FaceKit, fatto da `tools/export_orecchio.py`), perché
  dal modello non si leggono: il rapporto lo dice. Se la gobba non somiglia a un orecchio, o lì ci sono capelli, cuffie o un cappello, resta com'era: niente orecchie inventate. Si spegne con
  `"orecchie_vere": false`, `orecchie=no` in `POST /api/jobs`, e su un modello già fatto con `rifai` e `orecchie=si` o `no`.
- `peli.py`: **capelli, barba e baffi a ciocche**, tre pezzi separati sopra alla massa del motore, che resta (15-20 secondi in più). Dove sono i capelli lo dice la rete di `pc/capelli.tflite` su sette
  viste; il verso si legge nelle righe del colore e del rilievo, e dove non se ne vedono vale quello di natura. La barba è dove il colore non è quello della pelle, anche grigia o bianca; se c'è davvero, e
  se è corta o lunga, lo dice la foto, da quanto mento e labbro sono più ruvidi delle guance: un viso rasato resta liscio. La lunghezza dei peli è una stima. Si spegne con `"peli_veri": false`,
  `peli=no` in `POST /api/jobs`, e su un modello già fatto con `rifai` e `peli=si` o `no`. L'app fa lo stesso da sola sui modelli del telefono (`RealEar.kt`, `Strands.kt`): chi cambia una misura qui
  la cambia anche là, e `app/src/main/assets/orecchio/orecchio.bin` dev'essere una copia di `orecchio.bin`. In STL e 3MF ci vanno solo con `viso_stampa`.
- `fisionomia.py`: **fisionomia e punti del viso**, il primo passo sui visi del modello a colori, prima di occhi, naso e bocca (circa 15 secondi in più). I motori azzeccano i colori ma non le
  proporzioni: viso largo, mento corto, naso di un altro, profilo piatto. Il modello si guarda dallo stesso punto da cui è stata scattata la foto e i 468 punti di MediaPipe si confrontano lì,
  così i suoi errori si annullano; dai punti della foto si ricava la forma intera, profondità compresa, con una regola imparata su 5200 teste disegnate dalle scansioni di ICT-FaceKit (`viso.bin`,
  fatto da `tools/export_viso.py`). La pelle si sposta in modo liscio, prima di lato e poi in profondità: triangoli, texture e chiusura non cambiano, rughe, barba e asimmetrie restano. Capelli,
  barba, occhiali e quello che copre il viso non contano; un cartone si corregge solo di lato; se riguardando il modello i punti non sono al loro posto, resta com'era. Nel GLB restano scritti
  (`scenes[0].extras.foto3d_viso`) i punti anatomici (glabella, nasion, pronasale, subnasale, cheilion, pogonion, menton, zygion, gonion…) e le proporzioni prima, dopo e nella foto: il visore
  li mostra con «Punti del viso». L'app fa lo stesso da sola sui modelli del telefono (`FaceShape.kt`): chi cambia una misura qui la cambia anche là, e `app/src/main/assets/viso/viso.bin` dev'essere
  una copia di `viso.bin`. In STL e 3MF ci va solo con `viso_stampa`. Si spegne con `"fisionomia_foto": false` in config.json, per un lavoro con `fisionomia=no` in `POST /api/jobs`, e su un modello
  già fatto con `POST /api/jobs/{id}/rifai` e `fisionomia=si` o `no`.
- `viso_stampa.py`: gli stessi **naso, bocca, occhi, orecchie, capelli e barba dentro al modello da stampare** (STL, 3MF e `modello.glb`), circa un minuto in più. Di serie è **spento**, perché cambia la forma
  delle stampe: si accende con `"viso_in_stampa": true` in config.json, per un lavoro con `viso_stampa=si` in `POST /api/jobs` (l'app lo manda se l'interruttore in Opzioni è acceso), e su un
  modello già fatto con `POST /api/jobs/{id}/rifai` e `viso_stampa=si` o `no`. Le parti sono quelle accese per il modello a colori. La pelle del motore si taglia lungo il bordo della
  parte nuova e questa si cuce al suo posto, con gli stessi punti sui due lati: resta una superficie sola, chiusa. Le narici sono cave ma si fermano a mezzo centimetro (su un naso
  vero), in una bocca aperta denti, gengive e lingua sono attaccati al fondo, gli occhi sono in rilievo con l'iride e la pupilla incise di qualche decimo; niente ciglia, cornee e lenti,
  che una stampante non può fare. Le orecchie si cuciono di fianco allo stesso modo; se il padiglione verrebbe più sottile di un millimetro l'orecchio si riempie dietro. Capelli, barba e baffi non sono
  nastri ma ciocche in rilievo, larghe almeno 0,85 mm (0,60 la barba) e alte almeno mezzo: la pelle si infittisce e si sposta, senza tagli. Servono i colori, e un viso largo almeno 9 mm. Un orecchio
  attaccato a un cappello o a una mano resta com'era. Una parte che non si riesce a cucire resta com'era: succede coi modelli che sono un guscio bucato, e lì prima va rifatta la superficie con Clean Studio. Il perché sta in `viso_stampa/rapporto.json` nella cartella del lavoro. Il calcolo è codice dell'app
  (`PrintFace.kt`, `Relief.kt` e `MeshSeam.kt`, dentro `pc/rifinitura.jar`): quando gli servono i visi di un'immagine li chiede a MediaPipe di qui (`officina.esegui`, `visi=`), e allo stesso modo dove sono i capelli (`capelli=`).
- `facce.py`: via i puntini scuri dalla pelle di TRELLIS.2. Il motore fa un guscio a due pareti distanti pochi decimi e dove si toccano la normale è quella della parete
  interna; si rifanno solo quelle sbagliate, senza spostare niente.
- `stampa.py`: preparazione alla stampa, `POST /api/officina/{id}/stampa` con `che` = `teste` (staccate col perno, gioco 0,2 mm),
  `altezza` (taglio in due a una quota, col perno), `busto`, `mini`, `intero`; `capelli=1` mette i capelli nel secondo filamento
  (riconosciuti sulla foto da `pc/capelli.tflite`, Google MediaPipe, Apache 2.0: serve la foto o un modello a colori).
  `GET …/file/dopo.3mf?profilo=` scrive il 3MF con un oggetto per pezzo e il profilo scelto.
- Il rilievo dalle normali della foto (quello di TripoSG) è stato provato su Hunyuan e TRELLIS.2 e **non** si usa: +0,1 sulla sagoma,
  ma la superficie esce punteggiata.

## Memoria della scheda video
Prima di ogni lavoro il server fa uscire dalla scheda video i modelli di ALIAJ (Ollama): rientrano da soli alla domanda dopo.
Si spegne con `"libera_ia": false` in `config.json`.

## Lastre rifatte da sole
I motori «foto intera» non tolgono lo sfondo: con una persona davanti a un capannone può uscire una lastra con tutta la foto in
rilievo. Se il modello è un rettangolo pieno con le proporzioni della foto e il soggetto (la sagoma mandata dall'app) non lo è, il
server lo rifà una volta con lo sfondo tolto e lo scrive negli avvisi. La lastra resta in `lastra.glb`.
- Solo se il motore ci ha messo meno di 40 minuti; altrimenti c'è l'avviso e basta.
- Per tenersi le lastre: `"rifai_lastra": false` in `config.json`, in alto o dentro un motore.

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
- `http://indirizzo:porta/api/salute` nel browser: quanti lavori, spazio libero, motori pronti (senza codice).
- Spazio su disco sotto 2 GB: il lavoro viene rifiutato subito.

## config.json
Motori «a comando» nella sezione `engines` (il formato del vecchio server del Mac): `python`, `cwd`, `args` con
`{image}`, `{outdir}`, `{job}`, e poi `up_axis` (`y` o `z`), `fasi`, `output_ext`, `timeout_s`, `env`,
`controllo_foto` (false per oggetti davvero piatti). Motori «worker» del PC: sezioni `hunyuan21` e `direct3d-s2`.
Il resto: `nome`, `porta` (Mac 8000, PC 8010), `lavori`, `mobile_dir`, `postprocess.default_max_mm`.

## Prova
`python prova/prova_rifinitura.py`: il giro completo su un busto finto, senza reti (serve Java). `python prova/prova_teste.py` e `prova_mani.py`: gli innesti su forme semplici. `python prova/prova_fisionomia.py`: la fisionomia su una testa deformata apposta. `python prova/prova_occhi.py`: gli occhi a strati sulla testa dell'app. `python prova/prova_bocca.py`: la bocca vera, chiusa, aperta e coperta. `python prova/prova_naso.py`: il naso vero, le narici, il punto di vista della foto e quando non si deve fare. `python prova/prova_officina.py`: pulizia, statua, colori, fusione delle parti (serve Java). `python prova/prova_stampa.py`: perni, tagli, busto, 3MF. `python prova/prova_server.py`: motore finto, niente IA. Gira da solo su GitHub (workflow «Prova server») su
macOS, Windows e Linux a ogni modifica della cartella `server`.
