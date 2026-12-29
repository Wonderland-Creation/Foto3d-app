# Componenti di terzi in Foto3D

Il codice di Foto3D è «tutti i diritti riservati» (vedi `LICENSE`). I modelli e le librerie qui sotto restano
sotto le loro licenze, che prevalgono per quelle parti. Nessun modello di IA è dentro l'APK: l'app li scarica la
prima volta dalle Releases di questo repository, dove li ricrea il workflow «Crea app Foto3D».

Verificato il 2 dicembre 2026 sulle schede dei modelli. Tutte le licenze qui sotto **permettono di
ridistribuire i pesi e l'uso commerciale**; le OpenRAIL aggiungono limiti d'uso (niente usi vietati nella
licenza) e l'obbligo di passare la licenza a chi riceve il modello.

## Modelli di IA (Releases)

| Componente | Release | Fonte | Licenza | Ridistribuzione | Uso commerciale |
|---|---|---|---|---|---|
| TripoSR | `modello-v1` | [stabilityai/TripoSR](https://huggingface.co/stabilityai/TripoSR) | MIT | sì, con la nota MIT | sì |
| TripoSG (trasformatore 32/16/8/4 bit, VAE) | `triposg-v1` | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT | sì, con la nota MIT | sì |
| DINOv2 (lettore d'immagine di TripoSG, impronte della libreria) | `triposg-v1` | Meta, tramite TripoSG | Apache 2.0 | sì, con licenza e NOTICE | sì |
| SDXS-512-DreamShaper (generatore di immagini) | `immagini-v1` | [IDKiro/sdxs-512-dreamshaper](https://huggingface.co/IDKiro/sdxs-512-dreamshaper) | CreativeML OpenRAIL++-M | sì, passando la licenza e i suoi limiti d'uso | sì, nei limiti d'uso |
| LCM DreamShaper v7 (generatore «qualità») | `immagini-v1` | [SimianLuo/LCM_Dreamshaper_v7](https://huggingface.co/SimianLuo/LCM_Dreamshaper_v7) | MIT | sì, con la nota MIT | sì |
| VAE sd-vae-ft-mse | `immagini-v1` | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | MIT | sì, con la nota MIT | sì |
| ISNet «general use» (scontorno offline, riserva di ML Kit) | `aiuti-v1` | [xuebinqin/DIS](https://github.com/xuebinqin/DIS), ONNX dal pacchetto [rembg](https://github.com/danielgatis/rembg) | Apache 2.0 (modello), MIT (rembg) | sì | sì |
| MediaPipe hair segmenter (capelli a parte) | `aiuti-v1` | Google | Apache 2.0 | sì | sì |
| Depth Anything V2 **Small** (solo la Small: Base e Large sono CC-BY-NC e NON vanno usate) | `aiuti-v1` | [onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small) | Apache 2.0 | sì | sì |
| MoGe-2 ViT-B «normal» (normali per il dettaglio degli oggetti) | `aiuti-v1` | [microsoft/MoGe](https://github.com/microsoft/MoGe), pesi [Ruicheng/moge-2-vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal), convertita in ONNX da `tools/normali.py` | MIT | sì | sì |
| MediaPipe Face/Hand Landmarker | `aiuti-v1` | Google | Apache 2.0 | sì | sì |
| Testa deformabile e parti del corpo | `testa-v2`, `libreria-v6` | [MakeHuman](https://github.com/makehumancommunity/makehuman) (solo i dati, non il codice AGPL) | CC0 | sì | sì |
| Stampo della bocca (`server/bocca.bin` e la copia nell'app, `app/src/main/assets/bocca/bocca.bin`: labbra, denti, gengive, lingua e pose) | nel repository | [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit), USC Institute for Creative Technologies, ridotto da `tools/export_bocca.py` | MIT (testo in `server/bocca-LICENZA.txt`) | sì, con la nota MIT | sì |
| Stampo del naso (`server/naso.bin` e la copia nell'app, `app/src/main/assets/naso/naso.bin`: forma media, somiglianze e narici) | nel repository | [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit), USC Institute for Creative Technologies, ridotto da `tools/export_naso.py` | MIT (testo in `server/bocca-LICENZA.txt`) | sì, con la nota MIT | sì |
| Stampo dell'orecchio (`server/orecchio.bin` e la copia nell'app, `app/src/main/assets/orecchio/orecchio.bin`) | nel repository | [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit), USC Institute for Creative Technologies, ridotto da `tools/export_orecchio.py` | MIT (testo in `server/bocca-LICENZA.txt`) | sì, con la nota MIT | sì |
| Forma del viso (`server/viso.bin` e la copia nell'app, `app/src/main/assets/viso/viso.bin`: forma media, modi di cambiare e regola dai punti di MediaPipe) | nel repository | [ICT-FaceKit](https://github.com/ICT-VGL/ICT-FaceKit), USC Institute for Creative Technologies, ridotto da `tools/export_viso.py` | MIT (testo in `server/bocca-LICENZA.txt`) | sì, con la nota MIT | sì |
| Libreria pronta (modelli 3D) | `libreria-v6`, `libreria-v5` | Objaverse 1.0 / LVIS (Sketchfab), Google Scanned Objects | solo CC0, CC-BY 4.0, CC-BY-SA 4.0 — autore e licenza di ogni modello in `ATTRIBUZIONI.txt` nella release | sì, con attribuzione (e stessa licenza per i CC-BY-SA) | sì |

Condizione da rispettare: il generatore di immagini (OpenRAIL++-M) non va usato per gli scopi vietati
dall'allegato A della licenza; il testo della licenza va reso disponibile a chi scarica il modello.

## Librerie nell'APK

| Libreria | Licenza |
|---|---|
| ONNX Runtime (Android) | MIT |
| Jetpack Compose, AndroidX, Kotlin coroutines | Apache 2.0 |
| MediaPipe Tasks Vision | Apache 2.0 |
| Google ML Kit (scontorno, pose, etichette, lingua, traduzione), Play services, ARCore | termini di Google (gratuiti, non open source) |
| three.js (visore e Banco 2D) | MIT |

## Contenuti dalla rete (facoltativi)

La ricerca su Sketchfab e Thingiverse è una funzione a scelta: l'app non incorpora né ridistribuisce quei
modelli, li scarica solo su richiesta e restano sotto la licenza del loro autore.

## Regola per i modelli nuovi

Prima di aggiungere un modello a una release: licenza dalla scheda ufficiale, riga in questa tabella, e niente
pesi «non commercial» (CC-BY-NC, licenze di ricerca) o che vietano la ridistribuzione.

## Idee prese da altri progetti

Qui sotto ci sono idee viste in altri progetti e rifatte da zero in Foto3D. Da questi progetti non è stato copiato codice. Le citiamo per correttezza.

| In Foto3D | Idea vista in | Link |
|---|---|---|
| Scanner: rifinitura multivista per coerenza fra le foto (`scan/MvsRefine.kt`) | il passo RefineMesh di OpenMVS, portato sul telefono da «Photos to 3D Model Offline» | [cdcseacave/openMVS](https://github.com/cdcseacave/openMVS), [yeicor/colmap-openmvs-app](https://github.com/yeicor/colmap-openmvs-app) |
| Fedeltà alle foto per confrontare le versioni fatte con motori diversi (`engine/Fidelity.kt`) | pipeline che fa girare più motori sulla stessa foto e tiene il migliore | [dreamers-laboratory/image-to-3d-pipeline](https://github.com/dreamers-laboratory/image-to-3d-pipeline) |
| Memoria dal vivo durante il calcolo | indicatore della RAM di Modly | [lightningpixel/modly](https://github.com/lightningpixel/modly) |
| Scanner: fotogrammetria densa, profondità per foto dal confronto con le vicine (`scan/DenseMvs.kt`) | plane-sweep stereo di COLMAP e OpenMVS, «Photos to 3D Model Offline» | [colmap/colmap](https://github.com/colmap/colmap), [cdcseacave/openMVS](https://github.com/cdcseacave/openMVS), [yeicor/colmap-openmvs-app](https://github.com/yeicor/colmap-openmvs-app) |
| Capelli come parte a sé, dipinti per il filamento 2 nel 3MF (`engine/Hair.kt`) | SRM-Hair: capelli ricostruiti come pezzo separato dalla testa | [wang-zidu/SRM-Hair](https://github.com/wang-zidu/SRM-Hair) |
| «Prova tutti i motori e tieni il più fedele» | stessa pipeline: più motori sullo stesso ingresso, poi si sceglie | [dreamers-laboratory/image-to-3d-pipeline](https://github.com/dreamers-laboratory/image-to-3d-pipeline) |
| Scontorno con un modello proprio sul telefono, senza servizi esterni | app Android mobai-assist e la demo «3D on mobile» di Arm | [yapaymizeka/image-to-3d](https://huggingface.co/yapaymizeka/image-to-3d), [blog Arm](https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/can-mobile-phones-generate-a-3d-object-at-game-runtime-in-unity-here-is-what-actually-happens) |


| Sei viste della stessa figura da una sola immagine (`tools/mv`) | MV-Adapter (Huang et al., ICCV 2025), Apache-2.0, su Stable Diffusion 2.1 (CreativeML Open RAIL++-M); scontorno BiRefNet (MIT) | [huanngzh/MV-Adapter](https://github.com/huanngzh/MV-Adapter) |
