"""
Banco dei semi: si riconosce la forma migliore dopo pochi passi?

Per ogni oggetto e per ogni seme TripoSG fa solo i primi passi; da lì si stima la forma finale (come TripoSgEngine.screen),
la si legge su una griglia piccola e il codice vero dell'app (Banco.kt «misura») dice quanto somiglia alla foto: sagoma e
normali. I voti si confrontano con la bontà VERA della forma finita dello stesso seme (giro del «Banco di prova»).

  bench_semi.py <sg> <reti> <rese/oggetto> <risultati_finali.json|-> <lavoro> <uscita.json> "<java … banco.jar>"
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import bench_triposg as B
import bench_rilievo as R

SEMI = [int(x) for x in os.environ.get("FOTO3D_SEMI", "1234,1,2,3").split(",")]
FERMATE = tuple(int(x) for x in os.environ.get("FOTO3D_FERMATE", "4,6,9").split(","))
PASSI, GUIDA, GETTONI = 30, 0.6, 2048
LIVELLI = {"": 0.0, "g": -1.6}   # «g» = gusci sottili compresi: soglia più bassa di mezza cella grossa


def field(e, lat, res=97):
    """campo grosso (res³, positivo = dentro) su assi [x, y, z] di TripoSG"""
    ort = e.ort
    names = e.meta.get("memory_names") or ["mem0"]
    b = float(e.meta.get("bounds", 1.005))
    s = ort.InferenceSession(str(e.d / "vae_latents.onnx"), e.so)
    mm = dict(zip(names, s.run(None, {"latents": lat})))
    s = ort.InferenceSession(str(e.d / "vae_query.onnx"), e.so)
    a = np.linspace(-b, b, res, dtype=np.float32)
    P = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
    F = np.concatenate([s.run(None, {"points": P[None, i:i + B.CHUNK], **mm})[0].reshape(-1) for i in range(0, len(P), B.CHUNK)]).reshape(res, res, res)
    return (F if e.meta.get("inside_positive", True) else -F), b


def mesh(F, b, level):
    from skimage import measure
    G = np.pad(F, 1, constant_values=-12.0)
    if G.max() <= level:
        return None
    v, f, _, _ = measure.marching_cubes(G, level)
    h = 2 * b / (F.shape[0] - 1)
    return ((v - 1) * h - b).astype(np.float32), f.astype(np.int32)[:, ::-1]  # le facce di skimage guardano verso i valori più alti


def main(sg, nets, rese, finali, d, out, cmd):
    d.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)
    rgb, box = R.photo(rese, d)
    fcs = R.faces(rgb, os.environ.get("FOTO3D_FACE_TASK", ""))
    R.normals(nets, rgb, box, fcs, d)
    T = R.Truth(np.load(rese / "vero.npz"))
    res = {"finali": {}, "stime": {}}
    if finali and Path(finali).exists():
        res["finali"] = next(iter(json.loads(Path(finali).read_text()).values()))
    e = B.Engine(sg)
    e.so.enable_cpu_mem_arena = e.so.enable_mem_pattern = False   # se no il server resta senza memoria
    tutti = {}
    cond = e.encode(B.prep_photo(rese / "foto.png", e.meta))
    tier = "q8n" if e.has("q8n") else "q8"
    for s in SEMI:
        early, sec = e.sample(cond, tier, PASSI, GUIDA, GETTONI, s, FERMATE)
        print(f"seme {s}: {sec:.0f} s", flush=True)
        for k, (lat, _) in early.items():
            tutti[f"s{s}_p{k}"] = lat.astype(np.float16)
            t = time.time(); F, b = field(e, lat)
            for res_, G in (("97", F), ("49", F[::2, ::2, ::2])):
                for ln, l in LIVELLI.items():
                    m = mesh(G, b, l * (2 if res_ == "49" else 1))
                    n = f"s{s}_p{k}_{res_}{ln}"
                    if m is None:
                        continue
                    R.write_bin(d / f"mesh_{n}.bin", *m)
                    if res_ == "97":
                        res["stime"][n] = T.measure(*m, T.align(*m))
            print(f"  passo {k}: campo e misure {time.time() - t:.0f} s", flush=True)
    np.savez_compressed(out.with_name(out.stem + "_latenti.npz"), **tutti)
    R.run(cmd, "misura", d)
    for n, s in R.photo_scores(d).items():
        res["stime"].setdefault(n, {})["foto"] = s
    out.write_text(json.dumps(res, indent=1))
    for n, m in res["stime"].items():
        print(n, json.dumps(m), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(Path(a[1]), Path(a[2]), Path(a[3]), a[4], Path(a[5]), Path(a[6]), a[7])
