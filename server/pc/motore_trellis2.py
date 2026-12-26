"""TRELLIS.2 (Microsoft, MIT) sul PC attraverso ComfyUI: foto → modello chiuso da stampare + modello a colori (GLB).

Gira nell'ambiente motori-trellis\\venv:  python motore_trellis2.py foto cartella_uscita [--risoluzione 1024]
Accende ComfyUI su questo computer (solo 127.0.0.1), gli passa il grafo ufficiale di TRELLIS.2 e lo spegne alla fine:
così la scheda video torna libera. Nella cartella d'uscita: mesh.glb (chiusa, senza colori) e colorato.glb (con le texture).
"""
import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

QUI = Path(__file__).resolve().parent
RADICE = Path(os.environ.get("TRELLIS2_DIR") or QUI.parent / "motori-trellis")
COMFY = RADICE / "ComfyUI"


def prog(x, fase):
    print(f"@PROG {x:.3f} {fase}", flush=True)


def errore(msg):
    print(f"@ERR {msg}", flush=True)
    sys.exit(1)


def grafo(foto, maschera, ris, passi, facce, texture, seme, prefisso):
    """Il flusso ufficiale «Pixal3D & TRELLIS.2: Image to Model», ramo TRELLIS.2, senza anteprime e senza ombre cotte."""
    g = {
        "rete": ("UNETLoader", dict(unet_name="trellis_2_int8_convrot.safetensors", weight_dtype="default")),
        "occhio": ("CLIPVisionLoader", dict(clip_name="dino_v3_vit_l.safetensors")),
        "vae_forma": ("VAELoader", dict(vae_name="trellis_2_shape_vae_bf16.safetensors")),
        "vae_colore": ("VAELoader", dict(vae_name="trellis_2_texture_vae_bf16.safetensors")),
        "foto": ("LoadImage", dict(image=foto)),
        "ritaglio": ("ImageCropToMask", dict(images=["foto", 0], masks=["sagoma", 0], width=1024, height=1024, pad_factor=1.0,
                                             grow_mask=0, background="#000000")),
        "cond": ("Trellis2Conditioning", dict(clip_vision_model=["occhio", 0], image=["ritaglio", 0])),
        # come il programma originale di Microsoft: guida solo nella prima parte dei passi
        "m_a": ("CFGOverride", dict(model=["rete", 0], cfg=1.0, start_percent=0.667, end_percent=1.0)),
        "m_a2": ("RescaleCFG", dict(model=["m_a", 0], multiplier=0.7)),
        "m_struttura": ("ModelSamplingSD3", dict(model=["m_a2", 0], shift=5.0)),
        "m_b": ("CFGOverride", dict(model=["rete", 0], cfg=1.0, start_percent=0.769, end_percent=1.0)),
        "m_forma": ("RescaleCFG", dict(model=["m_b", 0], multiplier=0.5)),
        "vuoto": ("EmptyTrellis2LatentStructure", dict(batch_size=1)),
        "struttura": ("KSampler", dict(model=["m_struttura", 0], seed=seme, steps=passi, cfg=7.5, sampler_name="euler", scheduler="normal",
                                       positive=["cond", 0], negative=["cond", 1], latent_image=["vuoto", 0], denoise=1.0)),
        "voxel": ("VaeDecodeStructureTrellis2", dict(samples=["struttura", 0], vae=["vae_forma", 0], resolution="32")),
        "s1": ("Trellis2ShapeStage", dict(positive=["cond", 0], negative=["cond", 1], voxel=["voxel", 0])),
        "forma": ("KSampler", dict(model=["m_forma", 0], seed=seme + 1, steps=20, cfg=7.5, sampler_name="euler", scheduler="normal",
                                   positive=["s1", 0], negative=["s1", 1], latent_image=["s1", 2], denoise=1.0)),
        "s2": ("Trellis2UpsampleStage", dict(positive=["s1", 0], negative=["s1", 1], shape_latent=["forma", 0], vae=["vae_forma", 0],
                                             target_resolution=ris)),
        "forma2": ("KSampler", dict(model=["m_forma", 0], seed=seme + 1, steps=passi, cfg=7.5, sampler_name="euler", scheduler="simple",
                                    positive=["s2", 0], negative=["s2", 1], latent_image=["s2", 2], denoise=1.0)),
        "mesh": ("VaeDecodeShapeTrellis", dict(samples=["forma2", 0], vae=["vae_forma", 0])),
        "s3": ("Trellis2TextureStage", dict(positive=["s2", 0], negative=["s2", 1], shape_latent=["forma2", 0])),
        "colore": ("KSampler", dict(model=["rete", 0], seed=seme + 2, steps=passi, cfg=1.0, sampler_name="euler", scheduler="normal",
                                    positive=["s3", 0], negative=["s3", 1], latent_image=["s3", 2], denoise=1.0)),
        "colori": ("VaeDecodeTextureTrellis", dict(samples=["colore", 0], vae=["vae_colore", 0], shape_subdivides=["mesh", 1])),
        # superficie «solida»: chiusa, senza pareti interne. È quella che si stampa
        "solida": ("RemeshMesh", {"mesh": ["mesh", 0], "resolution": 768, "sign_mode": "solid", "sign_mode.fill": 20.0, "sign_mode.qef": False,
                                  "band": 1.0, "project_back": 0.0, "fix_poles": False, "smooth_iters": 0, "drop_small_components": 0.01,
                                  "precluster_max_verts": 20000000}),
        "leggera": ("DecimateMesh", dict(mesh=["solida", 0], target_face_count=facce, placement_mode="midpoint")),
        "liscia": ("MeshSmoothNormals", dict(mesh=["leggera", 0], crease_angle=180.0)),
        "stampa": ("SaveGLB", dict(mesh=["leggera", 0], filename_prefix=prefisso + "/stampa")),
        "uv": ("UnwrapMesh", dict(mesh=["liscia", 0], segmenter="pec", resolution=texture, padding=1, weld_distance=0.0002)),
        "tinta": ("BakeTextureFromVoxel", dict(mesh=["uv", 0], voxel_colors=["colori", 0], texture_size=texture, reference_mesh=["mesh", 0])),
        "rilievo": ("BakeNormalMapFromMesh", dict(low_poly=["uv", 0], high_poly=["solida", 0], resolution=min(texture, 2048),
                                                  cage_distance=0.05, ignore_backfaces=True)),
        "vestita": ("ApplyTextureToMesh", dict(mesh=["uv", 0], base_color=["tinta", 0], metallic=["tinta", 1], roughness=["tinta", 2],
                                               normal_map=["rilievo", 0])),
        "finita": ("MeshSmoothNormals", dict(mesh=["vestita", 0], crease_angle=180.0)),
        "salva": ("SaveGLB", dict(mesh=["finita", 0], filename_prefix=prefisso + "/colorato")),
    }
    if maschera:   # sagoma già pronta (foto trasparente, o scelta nell'app)
        g["sagoma"] = ("LoadImageMask", dict(image=maschera, channel="red"))
    else:
        g["ritagliatore"] = ("LoadBackgroundRemovalModel", dict(bg_removal_name="birefnet.safetensors"))
        g["sagoma"] = ("RemoveBackground", dict(bg_removal_model=["ritagliatore", 0], image=["foto", 0], resolution=1024))
    return {k: {"class_type": t, "inputs": i} for k, (t, i) in g.items()}


# nodo → (inizio, fine, cosa si vede). Le quote sono a occhio: contano l'ordine e il fatto che la barra non torni indietro
FASI = {
    "ritagliatore": (.04, .05, "Stacco il soggetto dallo sfondo"), "sagoma": (.05, .07, "Stacco il soggetto dallo sfondo"),
    "occhio": (.07, .10, "Leggo il modello che guarda la foto"), "cond": (.10, .12, "Guardo la foto"),
    "rete": (.12, .16, "Leggo TRELLIS.2 dal disco"), "struttura": (.16, .25, "Forma grezza"),
    "vae_forma": (.25, .26, "Forma grezza"), "voxel": (.26, .27, "Forma grezza"), "forma": (.27, .37, "Forma"),
    "s2": (.37, .39, "Aumento il dettaglio"), "forma2": (.39, .60, "Dettaglio"), "mesh": (.60, .64, "Costruisco la superficie"),
    "colore": (.64, .74, "Colori"), "vae_colore": (.74, .75, "Colori"), "colori": (.75, .78, "Colori"),
    "solida": (.78, .84, "Chiudo la superficie per la stampa"), "leggera": (.84, .87, "Alleggerisco il modello"),
    "uv": (.87, .92, "Preparo la pelle del modello"), "tinta": (.92, .95, "Metto i colori"), "rilievo": (.95, .98, "Aggiungo il rilievo fine"),
    "salva": (.98, .99, "Salvo"),
}


# passate della rete per ogni passo: con la guida sono due, e la guida c'è solo nella prima parte dei passi (vedi «m_b» nel grafo)
def passate(nodo, passo, passi):
    return 2 if nodo == "forma2" and passo <= round(passi * .83) else 1


ALTRO_S = 200    # dopo le due reti lunghe: superficie, pelle, colori, rilievo e rifinitura del server (misurato sul Dell il 26/12/2026)


def rattoppa():
    """Il programma di Microsoft, se la figura ha troppi punti, abbassa la risoluzione di 128 alla volta finché ci sta; ComfyUI no: il
    26/12/2026 due persone con un mazzo di fiori hanno preso 12 volte il tempo di un pupazzetto e poi finito i 12 GB della scheda
    costruendo la superficie. Quanti punti avrà la superficie si sa già a 512: crescono col quadrato della risoluzione."""
    f = COMFY / "comfy_extras" / "nodes_trellis2.py"
    s = f.read_text(encoding="utf-8")
    segno = "        # Rewrite batch column to match per-sample offset and concat.\n"
    if "FOTO3D_LIMITE" in s or s.count(segno) != 1 or "quant_unique_list" not in s:
        return
    f.write_text(s.replace(segno, """        # Foto3D: limite di punti (come max_num_tokens nel programma originale) e di memoria della scheda video
        import json as _json, os as _os
        try:
            _lim = _json.loads(open(_os.environ["FOTO3D_LIMITE"], encoding="utf-8").read())
        except Exception:
            _lim = {}
        _fini = max(int(h.shape[0]) for h in sample_hr_coords)
        _gb = lambda r: 2.2 + _fini * (r / lr_resolution) ** 2 * 600 / 1024 ** 3
        while hr_resolution > 768 and (max(int(q.shape[0]) for q in quant_unique_list) >= _lim.get("punti", 49152) or _gb(hr_resolution) > _lim.get("gb", 10)):
            hr_resolution -= 128
            quant_unique_list = [cls._quantize_unique(h, lr_resolution, hr_resolution, pixal3d_mode) for h in sample_hr_coords]
        print(f"@PUNTI {max(int(q.shape[0]) for q in quant_unique_list)} {hr_resolution} {_gb(hr_resolution):.1f} {_gb(target_resolution):.1f} {_fini}", flush=True)

""" + segno), encoding="utf-8")


def altri_gb():
    """Memoria della scheda già presa da Windows e dagli altri programmi. Il lavoro prima può averla appena lasciata: se è tanta si riguarda."""
    minimo = None
    for _ in range(4):
        try:
            t = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            ora = int(t.split()[0]) / 1024
        except Exception:
            return .7 if minimo is None else minimo
        minimo = ora if minimo is None else min(minimo, ora)
        if minimo < 1.5:
            break
        time.sleep(2)
    return minimo


async def segui(porta, richiesta, processo, scadenza, registro=None, limite=None):
    """[limite]: (file, valori) letto da ComfyUI a ogni lavoro. Se la memoria finisce lo stesso, si riprova più bassi: quello che è già
    calcolato fino alla forma piccola resta buono."""
    import aiohttp
    base = f"http://127.0.0.1:{porta}"
    async with aiohttp.ClientSession() as s:
        t0, chiesta = time.time(), richiesta["s2"]["inputs"]["target_resolution"]
        while True:
            if processo.poll() is not None:
                errore("ComfyUI si è chiuso da solo: guarda comfy.log nella cartella del lavoro")
            try:
                async with s.get(base + "/api/system_stats", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        d = (await r.json())["devices"][0]
                        print(f"Scheda: {d['name']}, liberi {d['vram_free'] / 2**30:.1f} di {d['vram_total'] / 2**30:.1f} GB · accesa in {time.time() - t0:.0f} s", flush=True)
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            if time.time() - t0 > 300:
                errore("ComfyUI non si è acceso in 5 minuti")
            await asyncio.sleep(1)
        async with s.ws_connect(f"{base}/ws?clientId=foto3d", max_msg_size=0, heartbeat=None) as ws:
            async def invia():
                async with s.post(base + "/api/prompt", json={"prompt": richiesta, "client_id": "foto3d"}) as r:
                    o = await r.json()
                    if r.status != 200 or o.get("node_errors"):
                        errore("Il grafo non è valido: " + json.dumps(o, ensure_ascii=False)[:600])
                    return o["prompt_id"]

            mio, nodo, inizio, tempi, prima, riprove, usata, previsti = await invia(), None, time.time(), {}, None, 0, chiesta, 99

            def chiudi():
                if nodo:
                    tempi[nodo] = round(tempi.get(nodo, 0) + time.time() - inizio, 1)

            while True:
                if time.time() > scadenza:
                    errore("Ci ha messo troppo: fermato")
                try:
                    m = await ws.receive(timeout=20)
                except asyncio.TimeoutError:
                    if processo.poll() is not None:
                        errore("ComfyUI si è chiuso a metà lavoro (di solito memoria finita): guarda comfy.log")
                    continue
                if m.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSING):
                    errore("ComfyUI si è chiuso a metà lavoro (di solito memoria finita): guarda comfy.log")
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
                e = json.loads(m.data)
                d = e.get("data") or {}
                if d.get("prompt_id") not in (None, mio):
                    continue
                if e["type"] == "executing":
                    chiudi()
                    nodo, inizio = d.get("node"), time.time()
                    if nodo is None:
                        break
                    prima = None
                    if nodo in FASI:
                        prog(FASI[nodo][0], FASI[nodo][2])
                    if nodo == "forma2" and registro:
                        punti = [r.split() for r in Path(registro).read_text(encoding="utf-8", errors="replace").splitlines() if r.startswith("@PUNTI ")]
                        if punti:
                            n, r, gb, voleva = int(punti[-1][1]), int(punti[-1][2]), punti[-1][3], punti[-1][4]
                            print(f"Figura: {n} punti a {r}, superficie prevista in {gb} GB (a {richiesta['s2']['inputs']['target_resolution']}: {voleva} GB)", flush=True)
                            usata, previsti = r, float(gb)
                elif e["type"] == "progress" and d.get("node") in FASI and d.get("max"):
                    a, b, cosa = FASI[d["node"]]
                    prog(a + (b - a) * d["value"] / d["max"], f"{cosa}: {d['value']} di {d['max']}" if d["max"] < 100 else f"{cosa}: {100 * d['value'] // d['max']}%")
                    if d["node"] in ("forma2", "colore") and d["value"] >= 1:
                        # quanto manca: le due reti lunghe vanno a passo costante, e quella dei colori ha gli stessi punti della forma
                        ora, n, fatti = time.time(), d["max"], d["value"]
                        if prima and fatti > prima[1]:
                            una = (ora - prima[0]) / sum(passate(d["node"], i, n) for i in range(prima[1] + 1, fatti + 1))
                            resta = sum(passate(d["node"], i, n) for i in range(fatti + 1, n + 1)) + (n if d["node"] == "forma2" else 0)
                            print(f"@ETA {int(una * resta + ALTRO_S)}", flush=True)
                        if not prima or fatti > prima[1]:
                            prima = (ora, fatti)
                elif e["type"] == "execution_error":
                    t = f"{d.get('exception_type', '')}: {d.get('exception_message', '')}".strip()
                    if "outofmemory" in t.lower().replace(" ", "") and limite and riprove < 2:
                        riprove += 1
                        # la prima volta un gradino sotto (e sotto quello che è appena fallito), la seconda molto sotto
                        limite[1]["gb"] = min(limite[1]["gb"] * .85, previsti * .95) if riprove == 1 else limite[1]["gb"] * .6
                        limite[0].write_text(json.dumps(limite[1]), encoding="utf-8")
                        r = richiesta["s2"]["inputs"]["target_resolution"]
                        richiesta["s2"]["inputs"]["target_resolution"] = r - 128 if r > 1024 else r + 128    # basta che cambi: decide il limite
                        print(f"Memoria della scheda finita in «{d.get('node_id')}»: riprovo entro {limite[1]['gb']:.1f} GB", flush=True)
                        nodo, prima = None, None
                        mio = await invia()
                        continue
                    if "outofmemory" in t.lower().replace(" ", ""):
                        errore(f"Memoria della scheda video finita in «{FASI.get(d.get('node_id'), (0, 0, d.get('node_id')))[2]}»: ho provato anche con meno dettaglio. Chiudi gli altri programmi e riprova")
                    errore(f"{d.get('node_type')}: {t}"[:500])
                elif e["type"] in ("execution_success", "execution_interrupted"):
                    chiudi()
                    nodo = None
                    if e["type"] == "execution_interrupted":
                        errore("Lavoro interrotto")
                    break
        if usata < chiesta:
            print(f"@AVVISO Soggetto molto ricco: dettaglio {usata} invece di {chiesta}, per non riempire la scheda video", flush=True)
        print("Tempi: " + " · ".join(f"{k} {v} s" for k, v in sorted(tempi.items(), key=lambda x: -x[1]) if v >= 1), flush=True)


def leggi_in_fila(*file):
    """Legge i file dei pesi dal primo all'ultimo byte prima che li chieda ComfyUI: su un disco meccanico, a pezzetti sparsi, ci
    vorrebbero minuti. Restano nella memoria del disco di Windows, senza occuparne altra."""
    tutto, fatti, t0, buf = sum(f.stat().st_size for f in file), 0, time.time(), bytearray(16 << 20)
    for f in file:
        with open(f, "rb", buffering=0) as h:
            while (n := h.readinto(buf)):
                fatti += n
                if (fatti // len(buf)) % 24 == 0:
                    prog(.01 + .03 * fatti / tutto, f"Leggo i modelli dal disco: {100 * fatti // tutto}% ({fatti / 1e6 / max(.01, time.time() - t0):.0f} MB/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("foto")
    ap.add_argument("uscita")
    ap.add_argument("--risoluzione", type=int, default=1024)
    ap.add_argument("--passi", type=int, default=12)
    ap.add_argument("--facce", type=int, default=500000)
    ap.add_argument("--texture", type=int, default=2048)
    ap.add_argument("--seme", type=int, default=42)
    ap.add_argument("--gb", type=float, default=11.5, help="memoria della scheda video da non superare, compresa quella di Windows")
    ap.add_argument("--processore", action="store_true", help="solo per le prove senza scheda video")
    ap.add_argument("--solo-grafo", action="store_true", help="controlla il grafo e basta")
    a = ap.parse_args()
    uscita = Path(a.uscita).resolve()
    if not (COMFY / "main.py").exists():
        errore("TRELLIS.2 non è installato: lancia INSTALLA-TRELLIS2.bat nella cartella del server")
    prog(0.005, "Preparo la foto")
    base = uscita / "comfy"
    shutil.rmtree(base, ignore_errors=True)
    for c in ("input", "output", "temp", "user"):
        (base / c).mkdir(parents=True, exist_ok=True)
    im = Image.open(a.foto)
    maschera = None
    if im.mode in ("RGBA", "LA", "P") and im.convert("RGBA").getchannel("A").getextrema()[0] < 250:
        im = im.convert("RGBA")
        im.getchannel("A").convert("RGB").save(base / "input" / "sagoma.png")
        maschera = "sagoma.png"
    im.convert("RGB").save(base / "input" / "foto.png")
    vetrina = base / "vetrina"
    vetrina.mkdir()
    (vetrina / "index.html").write_text("ok")
    g = grafo("foto.png", maschera, a.risoluzione, a.passi, a.facce, a.texture, a.seme, "esce")
    mod = COMFY / "models"
    if not a.solo_grafo:
        leggi_in_fila(mod / "clip_vision/dino_v3_vit_l.safetensors", mod / "diffusion_models/trellis_2_int8_convrot.safetensors")
    prog(.04, "Accendo TRELLIS.2")
    try:
        rattoppa()
    except OSError as e:
        print(f"Limite di punti non messo: {e}", flush=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        porta = s.getsockname()[1]
    cmd = [sys.executable, "-u", str(COMFY / "main.py"), "--listen", "127.0.0.1", "--port", str(porta), "--disable-all-custom-nodes", "--offline",
           "--disable-metadata", "--front-end-root", str(vetrina), "--input-directory", str(base / "input"),
           "--output-directory", str(base / "output"), "--temp-directory", str(base / "temp"), "--user-directory", str(base / "user"),
           "--database-url", "sqlite:///:memory:"]
    if a.processore:
        cmd.append("--cpu")
    altri = altri_gb()
    limite = (base / "limite.json", {"gb": max(a.gb - altri, 5), "punti": 49152})
    print(f"Memoria della scheda: {altri:.1f} GB presi da Windows e altri programmi, al motore fino a {limite[1]['gb']:.1f} GB", flush=True)
    limite[0].write_text(json.dumps(limite[1]), encoding="utf-8")
    amb = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", DO_NOT_TRACK="1", FOTO3D_LIMITE=str(limite[0]))
    amb.pop("PYTHONPATH", None)
    log = open(uscita / "comfy.log", "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, cwd=COMFY, env=amb, stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        asyncio.run(segui(porta, g, p, time.time() + 3 * 3600, uscita / "comfy.log", limite))
    finally:
        p.terminate()
        try:
            p.wait(15)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()
    escono = base / "output" / "esce"
    colorato, stampa = (sorted(escono.glob(n + "*.glb")) for n in ("colorato", "stampa"))
    if not stampa:
        errore("TRELLIS.2 non ha prodotto il modello: guarda comfy.log")
    if colorato:
        shutil.move(colorato[-1], uscita / "colorato.glb.pronto")   # nome diverso: il server cerca da solo i .glb, e deve prendere quello chiuso
    shutil.move(stampa[-1], uscita / "mesh.glb")
    shutil.rmtree(base, ignore_errors=True)
    prog(1.0, "Forma pronta")


if __name__ == "__main__":
    main()
