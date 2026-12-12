"""TripoSG a 8 bit «veloce»: dal trasformatore a piena precisione già pubblicato (release «triposg-v1») a una versione
con i pesi a 8 bit in MatMulNBits (blocchi da 32, simmetrici, accuracy_level 4).

Perché un secondo 8 bit:
  - il vecchio 8 bit (DequantizeLinear + MatMul) risparmia memoria ma CALCOLA A 32 BIT: a ogni passo riporta i pesi
    a float32 e fa la moltiplicazione normale. Non è più veloce della piena precisione;
  - MatMulNBits a 8 bit con accuracy_level 4 moltiplica davvero a 8 bit: su ARM con ONNX Runtime ≥ 1.2x usa i nuclei
    i8mm / SME2 (KleidiAI, attivo di serie nelle build ufficiali per arm64, compreso onnxruntime-android). Il Dimensity
    9500 dello Xiaomi 17T Pro ha i core Arm C1 con SME2;
  - scala ogni 32 pesi invece che per colonna intera: errore sul peso più piccolo del vecchio 8 bit.

Si misura tutto sul server ARM di GitHub (ubuntu-24.04-arm, Neoverse con i8mm), con lo stesso ciclo del telefono
e dallo stesso rumore:
  - forma contro la piena precisione (IoU dei volumi, 1 = identiche) per il nuovo 8 bit e, se presenti, per il
    vecchio 8 bit e per il 4 bit;
  - secondi per passo di ognuno.
Si provano più varianti (blocchi da 32 o 16, ingressi a 8 o a 32 bit) e si tiene la più fedele fra quelle non più lente
del vecchio 8 bit. Si pubblica solo se è più fedele del vecchio 8 bit, cioè di quello che l'app usa oggi (senza vecchio
8 bit: sopra FOTO3D_Q8N_MIN_IOU, default 0.95).
Prima misura (12 passi, guida piena, 2048 gettoni, ARM 4 core, ORT 1.32): piena precisione 67,2 s/passo; blocchi 32
ingressi 8 bit 37,7 s/passo forma 93,1%; vecchio 8 bit 37,7 s/passo forma 87,5%; 4 bit 70,9 s/passo forma 72,9%.

Uso (lo lancia GitHub, job «triposg_q8n»):
  python quantize_triposg_q8n.py <cartella con meta.json, transformer_fp32.onnx(.data), image_encoder.onnx,
                                  vae_latents.onnx, vae_query.onnx, prova_input.png
                                  [, transformer_q8.onnx(.data), transformer.onnx(.data)]>
Scrive in quella cartella: transformer_q8n.onnx, transformer_q8n.onnx.data, meta.json aggiornato, misure_q8n.json.
"""
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

T0 = time.time()
MIN_IOU = float(os.environ.get("FOTO3D_Q8N_MIN_IOU", "0.95"))
TOK = int(os.environ.get("FOTO3D_Q8N_TOKENS", "1024"))
STEPS = int(os.environ.get("FOTO3D_Q8N_STEPS", "15"))
BLOCK = int(os.environ.get("FOTO3D_Q8N_BLOCK", "32"))
GRID = 96


def log(m):
    print(f"[q8n {int(time.time() - T0)}s] {m}", flush=True)


def notice(title, text):
    print(f"::notice title={title}::" + text.replace("%", "%25").replace("\n", "%0A"), flush=True)


def main(d: Path):
    import onnx
    import onnxruntime as ort
    from PIL import Image

    log(f"onnxruntime {ort.__version__} · {os.cpu_count()} core")
    meta = json.loads((d / "meta.json").read_text())
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # ---- condizionamento dalla foto di prova (stessa preparazione del lettore originale e dell'app)
    im = meta.get("image", {})
    size = int((im.get("size") or [224])[0])
    resize_to = int(im.get("resize_to", 256))
    mean = np.array(im.get("mean") or [0.485, 0.456, 0.406], np.float32)
    std = np.array(im.get("std") or [0.229, 0.224, 0.225], np.float32)
    pil = Image.open(d / "prova_input.png").convert("RGB")
    w, h = pil.size
    k = resize_to / min(w, h)
    pil = pil.resize((max(size, round(w * k)), max(size, round(h * k))), Image.BICUBIC)
    w, h = pil.size
    l, t = (w - size) // 2, (h - size) // 2
    arr = (np.asarray(pil.crop((l, t, l + size, t + size))).astype(np.float32) / 255 - mean) / std
    pv = arr.transpose(2, 0, 1)[None].astype(np.float32)
    enc = ort.InferenceSession(str(d / "image_encoder.onnx"), so)
    cond = enc.run(None, {"pixel_values": pv})[0]
    del enc

    global STEPS
    sched = meta["schedule"]
    if str(STEPS) not in sched:
        alt = min((int(k) for k in sched), key=lambda k: abs(k - STEPS))
        log(f"nessuno schema a {STEPS} passi nel meta.json: uso {alt}")
        STEPS = alt
    S = sched[str(STEPS)]
    C = int(meta["latent_channels"])
    sign = float(meta.get("step_sign", 1.0))
    g = float(meta.get("guidance", 7.0))
    noise = np.random.default_rng(42).standard_normal((1, TOK, C)).astype(np.float32)
    c0 = np.zeros_like(cond)

    def loop(path):
        """ciclo dell'app con guida su TUTTI i passi (impostazione «Alta» ufficiale), chiamate da 1"""
        sess = ort.InferenceSession(str(path), so)
        x = noise.copy()
        times = []
        for i in range(STEPS):
            t1 = time.time()
            tt = np.array([S["timesteps"][i]], np.float32)
            vu = sess.run(None, {"latents": x, "timestep": tt, "cond": c0})[0]
            vc = sess.run(None, {"latents": x, "timestep": tt, "cond": cond})[0]
            v = vu + g * (vc - vu)
            x = x + sign * (S["sigmas"][i] - S["sigmas"][i + 1]) * v
            times.append(time.time() - t1)
        del sess
        gc.collect()
        # il primo passo contiene il pre-impacchettamento dei pesi: si esclude dalla media
        per = float(np.mean(times[1:])) if len(times) > 1 else times[0]
        return x, per

    names = meta.get("memory_names") or ["mem0"]
    b = float(meta.get("bounds", 1.005))
    gl = np.linspace(-b, b, GRID, dtype=np.float32)
    P = np.stack(np.meshgrid(gl, gl, gl, indexing="ij"), -1).reshape(-1, 3)

    def field(x):
        s_lat = ort.InferenceSession(str(d / "vae_latents.onnx"), so)
        s_q = ort.InferenceSession(str(d / "vae_query.onnx"), so)
        mm = dict(zip(names, s_lat.run(None, {"latents": x})))
        F = np.empty(len(P), np.float32)
        for s0 in range(0, len(P), 32768):
            F[s0:s0 + 32768] = s_q.run(None, {"points": P[None, s0:s0 + 32768], **mm})[0].reshape(-1)
        return F > 0

    def iou(a, bb):
        return float((a & bb).sum() / max(1, (a | bb).sum()))

    misure = {"onnxruntime": ort.__version__, "tokens": TOK, "steps": STEPS, "guida": "tutti i passi",
              "macchina": os.uname().machine, "core": os.cpu_count()}

    # ---- riferimento: piena precisione
    x_ref, per_ref = loop(d / "transformer_fp32.onnx")
    F_ref = field(x_ref)
    misure["fp32"] = {"s_passo": round(per_ref, 2), "iou": 1.0}
    log(f"piena precisione: {per_ref:.2f} s/passo · volume {F_ref.mean() * 100:.2f}% della griglia")

    # ---- vecchio 8 bit (quello che l'app usa oggi): è il termine di paragone per pubblicare
    old = None
    if (d / "transformer_q8.onnx").exists() and (d / "transformer_q8.onnx.data").exists():
        xx, pp = loop(d / "transformer_q8.onnx")
        old = {"s_passo": round(pp, 2), "iou": round(iou(field(xx), F_ref), 4)}
        misure["q8_vecchio"] = old
        log(f"vecchio 8 bit: forma al {old['iou'] * 100:.1f}% · {pp:.2f} s/passo")
    if os.environ.get("FOTO3D_Q8N_MISURA_Q4") == "1" and (d / "transformer.onnx.data").exists():
        xx, pp = loop(d / "transformer.onnx")
        misure["q4"] = {"s_passo": round(pp, 2), "iou": round(iou(field(xx), F_ref), 4)}
        log(f"4 bit: forma al {misure['q4']['iou'] * 100:.1f}% · {pp:.2f} s/passo")

    # ---- nuovo 8 bit: MatMulNBits. Si provano più varianti e si tiene la più fedele che non è più lenta del vecchio.
    #      accuracy_level 4 = anche gli ingressi a 8 bit (nuclei int8, il più veloce); 1 = ingressi a 32 bit (più fedele)
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
    gr = onnx.load(str(d / "transformer_fp32.onnx"), load_external_data=False).graph
    keep = ("proj_in", "proj_out", "time_", "norm_out")
    excl = [nd.name for nd in gr.node if nd.op_type == "MatMul" and any(kk in nd.name for kk in keep)]
    del gr
    log(f"{len(excl)} moltiplicazioni piccole (ingresso, uscita, tempo) restano a piena precisione")
    out = d / "transformer_q8n.onnx"
    cands = [tuple(int(x) for x in c.split("/")) for c in os.environ.get("FOTO3D_Q8N_VARIANTI", "32/4,16/4,32/1").split(",")]
    best = None
    for blk, acc in cands:
        tmp = d / f"cand_{blk}_{acc}.onnx"
        cfg = DefaultWeightOnlyQuantConfig(block_size=blk, is_symmetric=True, accuracy_level=acc, bits=8)
        q = MatMulNBitsQuantizer(onnx.load(str(d / "transformer_fp32.onnx")), bits=8, block_size=blk, is_symmetric=True,
                                 accuracy_level=acc, nodes_to_exclude=excl, algo_config=cfg)
        q.process()
        mdl = q.model.model if hasattr(q.model, "model") else q.model
        n_nb = sum(1 for nd in mdl.graph.node if nd.op_type == "MatMulNBits")
        onnx.save_model(mdl, str(tmp), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=tmp.name + ".data", size_threshold=1024)
        del q, mdl
        gc.collect()
        if n_nb == 0:
            raise RuntimeError("nessuna MatMulNBits nel grafo: quantizzazione non applicata")
        x8, per8 = loop(tmp)
        sc8 = iou(field(x8), F_ref)
        key = f"q8n_b{blk}_a{acc}"
        misure[key] = {"s_passo": round(per8, 2), "iou": round(sc8, 4)}
        log(f"{key}: {n_nb} MatMulNBits · forma al {sc8 * 100:.1f}% · {per8:.2f} s/passo")
        fast_enough = old is None or per8 <= old["s_passo"] * 1.05
        if fast_enough and (best is None or sc8 > best[2]):
            if best is not None:
                for f in d.glob(best[3].name + "*"):
                    f.unlink()
            best = (blk, acc, sc8, tmp, per8)
        else:
            for f in d.glob(tmp.name + "*"):
                f.unlink()
    (d / "misure_q8n.json").write_text(json.dumps(misure, indent=1))

    if best is None:
        raise RuntimeError(f"nessuna variante dell'8 bit veloce è veloce quanto il vecchio: non pubblico ({misure})")
    blk, acc, sc8, tmp, per8 = best
    # si pubblica se è più fedele di quello che l'app usa oggi (o, senza vecchio 8 bit, sopra la soglia assoluta)
    if old is not None and sc8 <= old["iou"]:
        raise RuntimeError(f"8 bit veloce non più fedele del vecchio ({sc8:.4f} contro {old['iou']}): non pubblico")
    if old is None and sc8 < MIN_IOU:
        raise RuntimeError(f"8 bit veloce non abbastanza fedele ({sc8:.4f} < {MIN_IOU}): non pubblico")
    for f in d.glob("transformer_q8n.onnx*"):
        f.unlink()
    # il grafo punta al suo file di dati per nome: si riscrive col nome definitivo
    m = onnx.load(str(tmp))
    onnx.save_model(m, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="transformer_q8n.onnx.data", size_threshold=1024)
    del m
    for f in d.glob(tmp.name + "*"):
        f.unlink()
    BLOCK = blk
    log(f"scelta: blocchi da {blk}, accuracy_level {acc} · forma {sc8 * 100:.1f}% · {per8:.2f} s/passo")

    data = Path(str(out) + ".data")
    if data.stat().st_size > 1_990_000_000:
        raise RuntimeError(f"dati 8 bit troppo grandi per una release: {data.stat().st_size}")
    meta["transformer_q8n"] = {"mode": "matmulnbits", "bits": 8, "block_size": BLOCK, "accuracy_level": acc,
                               "iou_vs_fp32": round(sc8, 4), "graph": out.name, "data": data.name,
                               "seconds_per_step_arm": round(per8, 2), "seconds_per_step_arm_fp32": round(per_ref, 2),
                               "misure": misure}
    files = meta.setdefault("files", {})
    files[out.name] = out.stat().st_size
    files[data.name] = data.stat().st_size
    # la «version» NON cambia: chi ha già scaricato gli altri file non deve riscaricarli
    (d / "meta.json").write_text(json.dumps(meta))
    righe = [f"{k}: {v['s_passo']} s/passo, forma {v['iou'] * 100:.1f}%" for k, v in misure.items() if isinstance(v, dict)]
    notice("TripoSG 8 bit veloce pronto", f"ORT {ort.__version__} su {misure['macchina']} ({misure['core']} core)\n" + "\n".join(righe))


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except SystemExit:
        raise
    except BaseException:
        tb = traceback.format_exc().strip().splitlines()[-14:]
        print("::error title=Errore TripoSG 8 bit veloce::" + "%0A".join(x.replace("%", "%25") for x in tb), flush=True)
        raise
