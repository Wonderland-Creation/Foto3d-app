"""TripoSG a 16 bit: dal trasformatore a piena precisione già pubblicato (release «triposg-v1») a una versione con
pesi a 16 bit, circa metà della memoria (~2,9 GB invece di ~5,8 GB). È un'ALTERNATIVA in più: la piena precisione,
l'8 bit e il 4 bit restano come sono.

Perché interi a 16 bit per canale e non float16:
  - sul telefono ONNX Runtime (CPU) non ha tutte le moltiplicazioni in float16: inserisce da solo una conversione
    a float32 davanti, e l'ottimizzatore la «ripiega» nei pesi → in memoria tornano 5,8 GB e il guadagno sparisce;
  - DequantizeLinear invece NON viene ripiegato (è lo stesso trucco dell'8 bit, già provato sul telefono): i pesi
    restano a 16 bit in memoria e diventano float32 solo al momento di ogni moltiplicazione;
  - un intero a 16 bit con scala per canale ha 65 535 livelli uniformi sul campo del canale: errore sul peso più
    piccolo del float16 (11 bit di mantissa) a parità di memoria. I calcoli restano tutti in float32.

Prima di toccare il modello grande si prova un mini-modello con lo stesso schema: deve dare gli stessi numeri e
l'ottimizzatore non deve sciogliere DequantizeLinear (altrimenti niente risparmio di memoria). Si prova prima
DequantizeLinear del dominio com.microsoft (int16 da ORT 1.17, quindi anche nell'app con ORT 1.20), poi quello
standard (serve opset ≥ 21).

Verifica (obbligatoria prima di pubblicare): lo stesso ciclo del telefono (15 passi, guida nei primi passi) con la
piena precisione e con il 16 bit, dallo stesso rumore e dalla stessa foto; le forme si confrontano come volumi
(IoU, 1 = identiche). Si pubblica solo sopra FOTO3D_Q16_MIN_IOU (default 0.99; l'8 bit è al 96,8%).

I dati superano i 2 GB di un file di release: si dividono in pezzi (come la piena precisione) che l'app riunisce.

Uso (lo lancia GitHub, job «triposg_q16»):
  python quantize_triposg_q16.py <cartella con meta.json, transformer_fp32.onnx(.data), image_encoder.onnx,
                                  vae_latents.onnx, vae_query.onnx, prova_input.png>
Scrive in quella cartella: transformer_q16.onnx, transformer_q16.partN.data, meta.json aggiornato.
"""
import gc
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

T0 = time.time()
MIN_IOU = float(os.environ.get("FOTO3D_Q16_MIN_IOU", "0.99"))
TOK = int(os.environ.get("FOTO3D_Q16_TOKENS", "1024"))
PART = 1_900_000_000  # pezzi sotto il limite di 2 GB per file di release
STEPS = 15
GRID = 96
QMAX = 32767.0


def log(m):
    print(f"[q16 {int(time.time() - T0)}s] {m}", flush=True)


def notice(title, text):
    print(f"::notice title={title}::" + text.replace("%", "%25").replace("\n", "%0A"), flush=True)


def quant16(w):
    """int16 simmetrico per colonna (canale d'uscita di MatMul [K, N]): scala = max|w| / 32767."""
    sc = np.maximum(np.abs(w).max(axis=0), 1e-12) / QMAX
    q = np.clip(np.rint(w / sc), -QMAX, QMAX).astype(np.int16)
    return q, sc.astype(np.float32)


def dq_node(domain, q, s, z, out, name):
    from onnx import helper
    kw = {"domain": domain} if domain else {}
    return helper.make_node("DequantizeLinear", [q, s, z], [out], name=name, axis=1, **kw)


def probe_domain(so_level):
    """Mini-modello x[4,64] @ W[64,96] con W int16 + DequantizeLinear: quale dominio funziona e NON viene ripiegato."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    w = (rng.standard_normal((64, 96)) * 0.05).astype(np.float32)
    x = rng.standard_normal((4, 64)).astype(np.float32)
    q, sc = quant16(w)
    ref = x @ w
    for domain, opset in (("com.microsoft", 17), ("", 21)):
        try:
            inits = [numpy_helper.from_array(q, "w_q16"), numpy_helper.from_array(sc, "w_s"),
                     numpy_helper.from_array(np.zeros(sc.shape, np.int16), "w_z")]
            nodes = [dq_node(domain, "w_q16", "w_s", "w_z", "w_dq", "dq"),
                     helper.make_node("MatMul", ["x", "w_dq"], ["y"], name="mm")]
            g = helper.make_graph(nodes, "prova16", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 64])],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 96])], inits)
            ops = [helper.make_opsetid("", opset)] + ([helper.make_opsetid("com.microsoft", 1)] if domain else [])
            m = helper.make_model(g, opset_imports=ops)
            m.ir_version = 10 if opset >= 21 else 8
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "m.onnx"
                opt = Path(td) / "opt.onnx"
                onnx.save(m, str(p))
                so = ort.SessionOptions()
                so.graph_optimization_level = so_level
                so.optimized_model_filepath = str(opt)
                y = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
                kept = any(n.op_type == "DequantizeLinear" for n in onnx.load(str(opt)).graph.node)
            err = float(np.abs(y - ref).max() / (np.abs(ref).max() + 1e-12))
            log(f"prova DequantizeLinear int16 ({domain or 'standard'}, opset {opset}): errore relativo {err:.2e}, "
                f"{'resta a 16 bit in memoria' if kept else 'RIPIEGATO in float32 (niente risparmio)'}")
            if err < 1e-3 and kept:
                return domain, opset
        except Exception as e:
            log(f"prova DequantizeLinear int16 ({domain or 'standard'}): non va ({str(e).splitlines()[0][:200]})")
    raise RuntimeError("DequantizeLinear a 16 bit non disponibile in questo ONNX Runtime: non pubblico")


def main(d: Path):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    from onnx.external_data_helper import load_external_data_for_tensor
    from PIL import Image

    meta = json.loads((d / "meta.json").read_text())
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    domain, need_opset = probe_domain(ort.GraphOptimizationLevel.ORT_ENABLE_ALL)

    # ---- condizionamento dalla foto di prova (stessa preparazione del lettore originale e dello script 8 bit)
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
    gc.collect()
    log(f"caratteristiche della foto {cond.shape}")

    C = int(meta["latent_channels"])
    global STEPS
    sched = meta["schedule"]
    if str(STEPS) not in sched:
        alt = min((int(kk) for kk in sched), key=lambda kk: abs(kk - STEPS))
        log(f"nessuno schema a {STEPS} passi nel meta.json: uso {alt}")
        STEPS = alt
    S = sched[str(STEPS)]
    sign = float(meta.get("step_sign", 1.0))
    g = float(meta.get("guidance", 7.0))
    n_cfg = max(1, math.ceil(STEPS * float(meta.get("cfg_frac", 0.6))))
    noise = np.random.default_rng(42).standard_normal((1, TOK, C)).astype(np.float32)
    c2 = np.concatenate([np.zeros_like(cond), cond])

    def loop(path):
        """il ciclo del telefono: guida con/senza foto nei primi n_cfg passi, poi solo con la foto"""
        sess = ort.InferenceSession(str(path), so)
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

    # ---- conversione: stesse moltiplicazioni dell'8 bit (le piccole di ingresso/uscita/tempo restano float32)
    out = d / "transformer_q16.onnx"
    data_name = "transformer_q16.onnx.data"
    for f in d.glob("transformer_q16*"):
        f.unlink()
    keep = ("proj_in", "proj_out", "time_", "norm_out")

    def load_t(t):
        if t.HasField("data_location") and t.data_location == TensorProto.EXTERNAL:
            load_external_data_for_tensor(t, str(d))
            t.data_location = TensorProto.DEFAULT
            del t.external_data[:]

    m = onnx.load(str(d / "transformer_fp32.onnx"), load_external_data=False)
    if not domain:
        cur = next((o for o in m.opset_import if o.domain in ("", "ai.onnx")), None)
        if cur is None or cur.version < need_opset:
            raise RuntimeError(f"il grafo ha opset {cur.version if cur else '?'}: DequantizeLinear int16 standard "
                               f"chiede opset {need_opset} e com.microsoft non è disponibile")
    elif not any(o.domain == "com.microsoft" for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    g0 = m.graph
    inits = {t.name: t for t in g0.initializer}
    uses = {}
    for nd in g0.node:
        for i in nd.input:
            uses[i] = uses.get(i, 0) + 1
    new_nodes = []
    done = kept_fp32 = 0
    worst = 0.0
    for nd in g0.node:
        wn = nd.input[1] if nd.op_type == "MatMul" and len(nd.input) == 2 else None
        t = inits.get(wn) if wn else None
        if t is None or any(kk in nd.name for kk in keep) or len(t.dims) != 2 or t.data_type != TensorProto.FLOAT \
                or t.dims[0] * t.dims[1] < 65536 or uses.get(wn, 0) != 1:
            if t is not None and nd.op_type == "MatMul":
                kept_fp32 += 1
            new_nodes.append(nd)
            continue
        load_t(t)
        w = numpy_helper.to_array(t).astype(np.float32)
        q, sc = quant16(w)
        # errore relativo peggiore sul peso (controllo di sanità, deve stare intorno a 1e-5)
        worst = max(worst, float((np.abs(q.astype(np.float32) * sc - w).max(axis=0) / np.maximum(np.abs(w).max(axis=0), 1e-12)).max()))
        qt = numpy_helper.from_array(q, wn + "_q16")
        st = numpy_helper.from_array(sc, wn + "_q16_scala")
        zt = numpy_helper.from_array(np.zeros(sc.shape, np.int16), wn + "_q16_zero")
        g0.initializer.remove(t)
        g0.initializer.extend([qt, st, zt])
        new_nodes.append(dq_node(domain, qt.name, st.name, zt.name, wn + "_dq16", nd.name + "_dq16"))
        nd.input[1] = wn + "_dq16"
        new_nodes.append(nd)
        done += 1
        del w, q
    del g0.node[:]
    # i DequantizeLinear per primi: ORT li esegue uno alla volta quando servono (vedi OnnxOrder.kt nell'app)
    g0.node.extend(sorted(new_nodes, key=lambda nd: nd.op_type != "DequantizeLinear"))
    for t in g0.initializer:
        load_t(t)
    onnx.save_model(m, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data_name, size_threshold=1024)
    del m, g0, inits, new_nodes
    gc.collect()
    data = d / data_name
    log(f"16 bit: {done} moltiplicazioni con pesi int16 ({kept_fp32} piccole restano float32) · "
        f"errore peggiore sul peso {worst:.1e} · {data.stat().st_size / 1e9:.2f} GB")

    # ---- verifica di forma contro la piena precisione
    x16, per16 = loop(out)
    sc16 = iou(field(x16), F_ref)
    lat_err = float(np.abs(x16 - x_ref).max() / (np.abs(x_ref).max() + 1e-12))
    log(f"16 bit: forma uguale alla piena precisione al {sc16 * 100:.2f}% · latente {lat_err:.1e} · "
        f"{per16:.1f} s/passo sul server (piena precisione {per_ref:.1f})")
    if sc16 < MIN_IOU:
        raise RuntimeError(f"16 bit non abbastanza fedele (IoU {sc16:.4f} < {MIN_IOU}): non pubblico")

    # ---- pezzi sotto i 2 GB (l'app li riunisce come fa con la piena precisione)
    parts = []
    with open(data, "rb") as src:
        i = 0
        while True:
            chunk = src.read(PART)
            if not chunk:
                break
            pn = f"transformer_q16.part{i}.data"
            (d / pn).write_bytes(chunk)
            parts.append(pn)
            i += 1
            del chunk
    total = data.stat().st_size
    if sum((d / p).stat().st_size for p in parts) != total:
        raise RuntimeError("pezzi del 16 bit di dimensione sbagliata")
    data.unlink()

    meta["transformer_q16"] = {"mode": "solo_pesi_int16", "domain": domain or "ai.onnx", "per_channel": True,
                               "iou_vs_fp32": round(sc16, 4), "latent_rel_err_vs_fp32": lat_err,
                               "seconds_per_step_server": round(per16, 1), "seconds_per_step_server_fp32": round(per_ref, 1),
                               "graph": out.name, "data": data_name, "parts": parts}
    files = meta.setdefault("files", {})
    files[out.name] = out.stat().st_size
    for p in parts:
        files[p] = (d / p).stat().st_size
    # la «version» NON cambia: chi ha già scaricato gli altri file non deve riscaricarli
    (d / "meta.json").write_text(json.dumps(meta))
    notice("TripoSG 16 bit pronto",
           f"forma al {sc16 * 100:.2f}% della piena precisione (8 bit: "
           f"{meta.get('transformer_q8', {}).get('iou_vs_fp32', '?')}) · {total / 1e9:.2f} GB in {len(parts)} pezzi · "
           f"{round(per16, 1)} s/passo sul server (piena precisione {round(per_ref, 1)})")


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except SystemExit:
        raise
    except BaseException:
        tb = traceback.format_exc().strip().splitlines()[-14:]
        print("::error title=Errore TripoSG 16 bit::" + "%0A".join(x.replace("%", "%25") for x in tb), flush=True)
        raise
