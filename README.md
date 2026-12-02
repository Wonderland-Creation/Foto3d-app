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
- **Generatore di immagini** offline, con traduzione dall'italiano, e **Banco 2D** per il disegno tecnico in mm
  da trasformare in pezzi 3D.
- **Visore 3D** che apre STL, 3MF, OBJ, PLY, GLB/GLTF, FBX, DAE, 3DS, AMF, WRL, USDZ, OFF.
- Finitura a colori (dalle foto) o **bianca per la stampa**.

## Scarica
L'APK più recente è nella pagina **[Releases](https://github.com/Wonderland-Creation/Foto3d-app/releases/tag/modello-v1)**
(file `Foto3D.apk`). Serve Android 10 o superiore (arm64). I modelli si scaricano dall'app la prima volta,
poi funziona offline.

## Licenza
Copyright © 2026 Wonderland-Creation. **Tutti i diritti riservati.** Puoi installare e usare l'app; copiare,
modificare o ridistribuire il codice richiede il permesso scritto dell'autore. Dettagli e licenze dei
componenti di terzi (fonte, licenza, se si può ridistribuire) in [NOTICE.md](NOTICE.md).

## Codice
Il progetto Android è alla radice del repository (`app/`, `tools/`, `gradle/`): niente più zip da caricare.
Ogni ramo si compila e si prova da solo con «Verifica ramo» (APK di prova negli artefatti, più i test JVM in
`app/src/test`); `main` crea e pubblica l'APK con «Crea app Foto3D». Dettagli tecnici in [LEGGIMI.md](LEGGIMI.md).
