"""TripoSG a 8 bit: dal trasformatore a piena precisione già pubblicato (release «triposg-v1») a una versione con
pesi int8 per canale, circa 1/4 della memoria.

Prima prova «solo pesi»: i pesi restano int8 nel file e in memoria, e vengono riportati a piena precisione da
DequantizeLinear al momento di ogni moltiplicazione; i calcoli restano a piena precisione. È la più fedele: la
quantizzazione dinamica (anche le attivazioni a 8 bit) sul DiT di TripoSG si ferma all'85% di forma uguale.
Se «solo pesi» non passa la soglia, si provano quella dinamica per canale e per tensore.

Verifica (obbligatoria prima di pubblicare): lo stesso ciclo del telefono (15 passi, guida nei primi passi, batch 2)
con la piena precisione e con l'8 bit, dallo stesso rumore e dalla stessa foto; le due forme si confrontano come
volumi (IoU, 1 = identiche). Si pubblica solo se la forma resta fedele (soglia FOTO3D_Q8_MIN_IOU, default 0.95).

Uso (lo lancia GitHub, job «triposg_q8»):
  python quantize_triposg_q8.py <cartella con meta.json, transformer_fp32.onnx(.data), image_encoder.onnx,
                                 vae_latents.onnx, vae_query.onnx, prova_input.png>
Scrive in quella cartella: transformer_q8.onnx, transformer_q8.onnx.data, meta.json aggiornato.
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
MIN_IOU = float(os.environ.get("FOTO3D_Q8_MIN_IOU", "0.95"))
TOK = int(os.environ.get("FOTO3D_Q8_TOKENS", "1024"))
STEPS = 15
GRID = 96


def log(m):
    print(f"[q8 {int(time.time() - T0)}s] {m}", flush=True)


def notice(title, text):
    print(f"::notice title={title}::" + text.replace("%", "%25").replace("\n", "%0A"), flush=True)


def main(d: Path):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from PIL import Image

    meta = json.loads((d / "meta.json").read_text())
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # ---- condizionamento dalla foto di prova (stessa preparazione del lettore originale)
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
    log(f"caratteristiche della foto {cond.shape}")

    C = int(meta["latent_channels"])
    # il meta.json della release può venire da un export più vecchio senza 15 passi: si usa il numero di passi
    # disponibile più vicino (per il confronto di forma fra 8 bit e piena precisione conta solo che sia lo stesso)
    global STEPS
    sched = meta["schedule"]
    if str(STEPS) not in sched:
        alt = min((int(k) for k in sched), key=lambda k: abs(k - STEPS))
        log(f"nessuno schema a {STEPS} passi nel meta.json: uso {alt}")
        STEPS = alt
    S = sched[str(STEPS)]
    sign = float(meta.get("step_sign", 1.0))
    g = float(meta.get("guidance", 7.0))
    n_cfg = max(1, math.ceil(STEPS * float(meta.get("cfg_frac", 0.6))))
    noise = np.random.default_rng(42).standard_normal((1, TOK, C)).astype(np.float32)
    c2 = np.concatenate([np.zeros_like(cond), cond])

    def loop(path):
        """il ciclo del telefono: batch 2 con guida nei primi n_cfg passi, poi solo con la foto"""
        sess = ort.InferenceSession(str(path), so)
        # il trasformatore della release triposg-v1 è esportato a batch fisso 1: allora con e senza immagine vanno
        # in due chiamate (come fa l'app quando il batch 2 non c'è)
        bdim = next((i.shape[0] for i in sess.get_inputs() if i.name == "latents"), 1)
        batch2 = not (isinstance(bdim, int) and bdim == 1)
        x = noise.copy()
        t1 = time.time()
        for i in range(STEPS):
            tt = np.float32(S["timesteps"][i])
            if i < n_cfg:
                if batch2:
                    v = sess.run(None, {"latents": np.concatenate([x, x]), "timestep": np.array([tt, tt], np.float32), "cond": c2})[0]
                    v = v[:1] + g * (v[1:] - v[:1])
                else:
                    t1v = np.array([tt], np.float32)
                    vu = sess.run(None, {"latents": x, "timestep": t1v, "cond": c2[:1]})[0]
                    vc = sess.run(None, {"latents": x, "timestep": t1v, "cond": cond})[0]
                    v = vu + g * (vc - vu)
            else:
                v = sess.run(None, {"latents": x, "timestep": np.array([tt], np.float32), "cond": cond})[0]
            x = x + sign * (S["sigmas"][i] - S["sigmas"][i + 1]) * v
        per = (time.time() - t1) / STEPS
        del sess
        gc.collect()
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

    # ---- riferimento: piena precisione
    x_ref, per_ref = loop(d / "transformer_fp32.onnx")
    F_ref = field(x_ref)
    log(f"piena precisione: {per_ref:.1f} s/passo sul server · volume {F_ref.mean() * 100:.2f}% della griglia")

    # ---- 8 bit: per canale (più fedele), altrimenti per tensore
    gr = onnx.load(str(d / "transformer_fp32.onnx"), load_external_data=False).graph
    keep = ("proj_in", "proj_out", "time_", "norm_out")
    excl = [nd.name for nd in gr.node if nd.op_type == "MatMul" and any(kk in nd.name for kk in keep)]
    del gr
    log(f"{len(excl)} moltiplicazioni piccole (ingresso, uscita, tempo) restano a piena precisione")
    out = d / "transformer_q8.onnx"
    best = None

    # ---- 1) solo pesi: int8 simmetrico per colonna (canale d'uscita) + DequantizeLinear davanti alla MatMul.
    # ORT non ripiega DequantizeLinear in costanti (resta int8 in memoria) e non lo fonde con la MatMul (int8 a
    # 8 bit non ha un nucleo «MatMulNBits»): il calcolo resta a piena precisione, la memoria dei pesi scende a 1/4.
    try:
        from onnx import helper, numpy_helper, TensorProto
        from onnx.external_data_helper import load_external_data_for_tensor
        for f in d.glob("transformer_q8.onnx*"):
            f.unlink()

        def load_t(t):
            # dati esterni dentro il tensore, poi lo si segna come interno (altrimenti to_array/save li rileggono)
            if t.HasField("data_location") and t.data_location == TensorProto.EXTERNAL:
                load_external_data_for_tensor(t, str(d))
                t.data_location = TensorProto.DEFAULT
                del t.external_data[:]

        m = onnx.load(str(d / "transformer_fp32.onnx"), load_external_data=False)
        g0 = m.graph
        inits = {t.name: t for t in g0.initializer}
        uses = {}
        for nd in g0.node:
            for i in nd.input:
                uses[i] = uses.get(i, 0) + 1
        new_nodes = []
        done = 0
        for nd in g0.node:
            wn = nd.input[1] if nd.op_type == "MatMul" and len(nd.input) == 2 else None
            t = inits.get(wn) if wn else None
            if t is None or nd.name in excl or len(t.dims) != 2 or t.data_type != TensorProto.FLOAT \
                    or t.dims[0] * t.dims[1] < 65536 or uses.get(wn, 0) != 1:
                new_nodes.append(nd)
                continue
            load_t(t)
            w = numpy_helper.to_array(t).astype(np.float32)
            sc = np.maximum(np.abs(w).max(axis=0), 1e-12) / 127.0
            q = np.clip(np.rint(w / sc), -127, 127).astype(np.int8)
            qt = numpy_helper.from_array(q, wn + "_q8")
            st = numpy_helper.from_array(sc.astype(np.float32), wn + "_q8_scala")
            zt = numpy_helper.from_array(np.zeros(sc.shape, np.int8), wn + "_q8_zero")
            g0.initializer.remove(t)
            g0.initializer.extend([qt, st, zt])
            new_nodes.append(helper.make_node("DequantizeLinear", [qt.name, st.name, zt.name], [wn + "_dq"],
                                              name=nd.name + "_dq", axis=1))
            nd.input[1] = wn + "_dq"
            new_nodes.append(nd)
            done += 1
            del w, q
        del g0.node[:]
        g0.node.extend(new_nodes)
        # gli altri pesi (piccoli o esclusi) restano a piena precisione: si caricano prima di riscrivere i dati
        for t in g0.initializer:
            load_t(t)
        if not any(o.domain in ("", "ai.onnx") and o.version >= 13 for o in m.opset_import):
            raise RuntimeError("opset < 13: DequantizeLinear per canale non disponibile")
        onnx.save_model(m, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                        location="transformer_q8.onnx.data", size_threshold=1024)
        del m, g0, inits
        gc.collect()
        log(f"8 bit solo pesi: {done} moltiplicazioni con pesi int8")
        x8, per8 = loop(out)
        sc8 = iou(field(x8), F_ref)
        log(f"8 bit solo pesi: forma uguale alla piena precisione al {sc8 * 100:.1f}% · {per8:.1f} s/passo sul server")
        best = {"mode": "solo_pesi", "per_channel": True, "iou_vs_fp32": round(sc8, 4),
                "seconds_per_step_server": round(per8, 1), "seconds_per_step_server_fp32": round(per_ref, 1)}
    except Exception as e:
        log(f"8 bit solo pesi non riuscito: {e}")
        best = None

    for per_channel in ((True, False) if best is None or best["iou_vs_fp32"] < MIN_IOU else ()):
        for f in (out, Path(str(out) + ".data")):
            f.unlink(missing_ok=True)
        try:
            quantize_dynamic(str(d / "transformer_fp32.onnx"), str(out), op_types_to_quantize=["MatMul"],
                             per_channel=per_channel, reduce_range=False, weight_type=QuantType.QInt8,
                             nodes_to_exclude=excl, use_external_data_format=True,
                             extra_options={"MatMulConstBOnly": True})
            gc.collect()
            # un solo file di dati con nome fisso (quello che l'app si aspetta)
            m = onnx.load(str(out))
            for f in d.glob("transformer_q8.onnx*"):
                f.unlink()
            onnx.save_model(m, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                            location="transformer_q8.onnx.data", size_threshold=1024)
            del m
            gc.collect()
            x8, per8 = loop(out)
            sc = iou(field(x8), F_ref)
            log(f"8 bit {'per canale' if per_channel else 'per tensore'}: forma uguale alla piena precisione al "
                f"{sc * 100:.1f}% · {per8:.1f} s/passo sul server")
            best = {"mode": "dinamica", "per_channel": per_channel, "iou_vs_fp32": round(sc, 4), "seconds_per_step_server": round(per8, 1),
                    "seconds_per_step_server_fp32": round(per_ref, 1)}
            if sc >= MIN_IOU:
                break
        except Exception as e:
            log(f"8 bit {'per canale' if per_channel else 'per tensore'} non riuscito: {e}")
            best = None
    if best is None or best["iou_vs_fp32"] < MIN_IOU:
        raise RuntimeError(f"8 bit non abbastanza fedele ({best}): non pubblico")

    data = Path(str(out) + ".data")
    if data.stat().st_size > 1_990_000_000:
        raise RuntimeError(f"dati 8 bit troppo grandi per una release: {data.stat().st_size}")
    best.update({"graph": out.name, "data": data.name})
    meta["transformer_q8"] = best
    files = meta.setdefault("files", {})
    files[out.name] = out.stat().st_size
    files[data.name] = data.stat().st_size
    # la «version» NON cambia: chi ha già scaricato gli altri file non deve riscaricarli
    (d / "meta.json").write_text(json.dumps(meta))
    notice("TripoSG 8 bit pronto",
           f"forma al {best['iou_vs_fp32'] * 100:.1f}% della piena precisione · "
           f"{(out.stat().st_size + data.stat().st_size) / 1e9:.2f} GB · {best['seconds_per_step_server']} s/passo sul server "
           f"(piena precisione {best['seconds_per_step_server_fp32']} s/passo)")


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except SystemExit:
        raise
    except BaseException:
        tb = traceback.format_exc().strip().splitlines()[-14:]
        print("::error title=Errore TripoSG 8 bit::" + "%0A".join(x.replace("%", "%25") for x in tb), flush=True)
        raise
