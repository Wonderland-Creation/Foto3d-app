# Foto3D

**Da una foto a un modello 3D da stampare, tutto sul telefono e offline per impostazione predefinita.**

Foto3D è un'app Android che trasforma una o più foto di un oggetto, di una persona o di un animale in un
modello 3D chiuso, in millimetri, pronto per la stampante 3D (3MF / STL) o per altri programmi (OBJ, PLY, GLB).
Tutto il calcolo avviene sul telefono: le foto non vengono inviate a nessun server.

**Cosa usa internet, e quando.** I modelli di IA si scaricano dalle Releases di questo repository la prima volta
(poi l'app lavora senza rete). La ricerca di modelli su **Sketchfab** e **Thingiverse** è facoltativa: se la usi,
la parola cercata parte verso quei servizi insieme al *tuo* token, che resta solo sul telefono; le foto non
partono mai. La traduzione italiano→inglese scarica il suo modello una volta, poi è offline.

## Cosa fa
- **Due motori 3D sul telefono**: TripoSR (veloce) e TripoSG (alta fedeltà, a 4, 8, 16 bit o piena precisione).
- **Più foto dello stesso oggetto**: si allineano da sole, colorano fianchi e retro e correggono la sagoma.
- **Guida della forma**: profondità della foto, viso (478 punti) e mani rifatti con precisione, testa completa
  da un modello parametrico, retro preso da una libreria di migliaia di modelli.
- **Scanner 3D** con ARCore: giri attorno all'oggetto e vedi in tempo reale cosa è già stato acquisito.
- **Generatore di immagini** offline, con traduzione dall'italiano, e **Banco 2D/3D**: CAD parametrico in mm (vincoli, quote che comandano, raccordi, filetti, tavola quotata in PDF, STEP/DXF/STL),
  comandabile anche da ALIAJ Kreshnik AI.
- **Visore 3D** che apre STL, 3MF, OBJ, PLY, GLB/GLTF, FBX, DAE, 3DS, AMF, WRL, USDZ, OFF, e registra un
  **video 360°** del modello (Aspetto → «Video 360°», salvato in Film/Foto3D).
- **Modifica 3D** anche dei file importati: misure, rotazioni, specchio, appoggia una faccia sul piatto, taglio con
  chiusura, unisci/fora con forme o con un altro file, riduci triangoli, chiudi buchi, togli frammenti; tutto annullabile.
- **Scalpello** a mano sul modello, con dettaglio dinamico (crea i triangoli che servono sotto il dito), livelli da dosare,
  zone protette, simmetria e annulla.
- **Convertitore**: salva in STL, 3MF, OBJ, PLY, GLB, GLTF, USDZ, OFF, AMF, WRL (più formati insieme, unità a scelta).
- Finitura a colori (dalle foto) o **bianca per la stampa**.

## Scarica
L'APK più recente è nella pagina **[Releases](https://github.com/Wonderland-Creation/Foto3d-app/releases/tag/modello-v1)**
(file `Foto3D.apk`). Serve Android 10 o superiore (arm64). I modelli si scaricano dall'app la prima volta,
poi funziona offline.

## Requisiti
- **Android 10 o superiore, arm64.**
- **RAM**: con 12 GB è consigliato TripoSG «Alta · 8 bit»; «16 bit» e «32 bit» servono molta memoria libera.
- **Spazio per i modelli** (si scaricano una volta, dall'app): TripoSR ~1,6 GB · TripoSG 8 bit ~1,55 GB
  (16 bit ~2,9 GB, 32 bit ~5,8 GB) · generatore di immagini ~1,4 GB · aiuti ~110 MB · indice della libreria ~75 MB.

## Limiti noti
- Da **una sola foto** il retro è stimato: la guida della forma e la libreria lo correggono, ma con più foto
  (o con lo Scanner 3D) la fedeltà è molto più alta.
- **Volti**: la somiglianza dipende molto dalla foto (zoom 2×, almeno 1 m, luce diffusa). Il selfie da vicino
  deforma naso e guance.
- **Oggetti sottili, trasparenti o lucidi** (fili, vetro, metallo cromato): lo scontorno e la profondità sbagliano
  più spesso.
- **TripoSG a piena precisione** può chiudersi per memoria anche con 12 GB: l'app ripiega da sola su 8 bit.

## Segnalare un problema
Apri una **[segnalazione](https://github.com/Wonderland-Creation/Foto3d-app/issues/new/choose)** e incolla il
**rapporto di prova** del modello: contiene motore, tempi, soglie e note, e senza quello è difficile capire.

## Licenza
Copyright © 2026 Wonderland-Creation. **Tutti i diritti riservati.** Puoi installare e usare l'app; copiare,
modificare o ridistribuire il codice richiede il permesso scritto dell'autore. Dettagli e licenze dei
componenti di terzi (fonte, licenza, se si può ridistribuire) in [NOTICE.md](NOTICE.md).

## Codice
Il progetto Android è alla radice del repository (`app/`, `tools/`, `gradle/`): niente più zip da caricare.
Ogni ramo si compila e si prova da solo con «Verifica ramo» (APK di prova negli artefatti, più i test JVM in
`app/src/test`); `main` crea e pubblica l'APK con «Crea app Foto3D». Dettagli tecnici in [LEGGIMI.md](LEGGIMI.md).

## Banco di prova della fedeltà
Ogni modifica al motore si misura, non si giudica a occhio. Il workflow **«Banco di prova»** (Actions → Run
workflow) rende con Blender foto di busti e statue veri (Max Planck, Nefertiti, Igea, Bimba, Lucy, Buddha, Armadillo,
testa Lee Perry-Smith), fa generare TripoSG con le configurazioni scelte e confronta ogni forma con la mesh vera:
Chamfer (distanza media), F-score a 0,5% / 1% / 2% del lato (quanta superficie è entro quella distanza) e coerenza
delle normali. La tabella va nel riepilogo del giro; i numeri restano nella release `banco`, così il giro dopo mostra
di quanto si è migliorato o peggiorato. Codice in `tools/bench/`.
