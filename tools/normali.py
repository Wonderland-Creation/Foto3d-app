"""Reti delle normali: scarica, prova e descrive (sezione «normals» di meta.json, letta da NormalEngine.kt).

  sapiens   Meta Sapiens normal 0.3B (addestrata su persone), CC-BY-NC 4.0, ONNX di onnx-community
  moge      Microsoft MoGe-2 ViT-S, moge_b ViT-B, moge_l ViT-L (oggetti e scene, persone comprese), MIT, ONNX ufficiali

MoGe-2 normalizza la foto da sola: vuole i pixel 0–1 così come sono (con la normalizzazione di ImageNet sbaglia le normali).
Ogni rete si prova su una sfera finta: fra le normalizzazioni possibili dell'ingresso si tiene quella le cui normali
somigliano di più a quelle vere. Una rete che non si scarica o non passa la prova si salta con un avviso, le altre restano.

Uso: python normali.py <cartella> <meta.json> <rete> [<rete> ...]     (aggiorna meta.json sul posto)
"""
import itertools
import json
import os
import subprocess
import sys

import numpy as np

HF = "https://huggingface.co/{}/resolve/main/{}"
RETI = {
    "sapiens": dict(file="sapiens_normal_0.3b.onnx", da=[("onnx-community/sapiens-normal-0.3b", "onnx/model.onnx")], h=1024, w=768, norm="sapiens255",
                    lic="Meta Sapiens normal 0.3B, CC-BY-NC 4.0 (uso non commerciale), ONNX di onnx-community"),
}
for k, v, tok, h, w in (("moge", "vits", 1800, 672, 504), ("moge_b", "vitb", 3600, 966, 728), ("moge_l", "vitl", 3600, 966, 728)):
    RETI[k] = dict(file=f"moge2_{v}_normal.onnx", da=[(f"microsoft/moge-2-{v}-normal-onnx", "model.onnx"), (f"Ruicheng/moge-2-{v}-normal-onnx", "model.onnx")],
                   h=h, w=w, tok=tok, vit=v, norm="raw01", lic=f"Microsoft MoGe-2 {v.replace('vit', 'ViT-').upper().replace('VIT', 'ViT')} normal, MIT")
NORMS = {
    "sapiens255": ([123.5, 116.5, 103.5], [58.5, 57.0, 57.5], True),
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], False),
    "raw01": ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], False),
}


def avviso(k, m):
    print(f"::warning title=Normali {k}::{str(m)[:300]}", flush=True)


def prendi(url, f):
    """Scarica url in f; torna il codice HTTP («000» = niente risposta)."""
    c = subprocess.run(["curl", "-sSL", "--retry", "4", "-w", "%{http_code}", "-o", f + ".part", url], capture_output=True, text=True).stdout[-3:]
    if c == "200":
        os.rename(f + ".part", f)
    elif os.path.exists(f + ".part"):
        os.remove(f + ".part")
    return c


def scarica(d, k):
    r = RETI[k]
    f = os.path.join(d, r["file"])
    if os.path.exists(f):
        return True
    esiti = []
    for repo, name in r["da"]:
        c = prendi(HF.format(repo, name), f)
        if c == "200":
            print(k, "da", repo, os.path.getsize(f) // 1_000_000, "MB", flush=True)
            return True
        esiti.append(f"{repo}: {c}")
    if "vit" in r:
        # niente ONNX pronto: si converte dai pesi originali col codice di Microsoft (docs/onnx.md)
        pt = os.path.join(d, r["vit"] + ".pt")
        for repo in (f"Ruicheng/moge-2-{r['vit']}-normal", f"microsoft/moge-2-{r['vit']}-normal"):
            c = prendi(HF.format(repo, "model.pt"), pt)
            esiti.append(f"{repo} (pt): {c}")
            if c == "200":
                try:
                    esporta(pt, f, r["tok"], r["h"], r["w"])
                    return True
                except Exception as e:
                    esiti.append("conversione: " + repr(e)[:150])
                finally:
                    os.remove(pt)
    avviso(k, "; ".join(esiti))
    return False


def esporta(pt, f, tok, h, w):
    if not os.path.isdir("MoGe"):
        sh = lambda *c: subprocess.run(c, check=True)
        sh(sys.executable, "-m", "pip", "install", "-q", "torch==2.5.1", "torchvision==0.20.1", "--index-url", "https://download.pytorch.org/whl/cpu")
        sh(sys.executable, "-m", "pip", "install", "-q", "onnx", "huggingface-hub", "opencv-python-headless", "scipy", "trimesh", "matplotlib", "pillow",
           "git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37")
        sh("git", "clone", "-q", "https://github.com/microsoft/MoGe", "MoGe")
        sh("git", "-C", "MoGe", "checkout", "-q", "7ff472ddecc2f05fa2efc5396337b3e0de5f7247")
    code = f"""
import os; os.environ['XFORMERS_DISABLED'] = '1'
import sys; sys.path.insert(0, 'MoGe')
import torch
from moge.model.v2 import MoGeModel
m = MoGeModel.from_pretrained({pt!r}).eval()
m.onnx_compatible_mode = True
torch.onnx.export(m, (torch.rand(1, 3, {h}, {w}), torch.tensor({tok})), {f!r}, input_names=['image', 'num_tokens'],
                  output_names=['points', 'normal', 'mask', 'metric_scale'], opset_version=17)
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode or not os.path.exists(f):
        raise RuntimeError(p.stderr[-600:])
    print("convertita", f, os.path.getsize(f) // 1_000_000, "MB", flush=True)


def sfera(H, W):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    R = min(H, W) * 0.38
    x, y = (xx - W / 2) / R, (yy - H / 2) / R
    r2 = x * x + y * y
    inside = r2 < 1
    n = np.stack([x, y, np.sqrt(np.clip(1 - r2, 0, 1))], -1)  # destra, giù, verso chi guarda
    L = np.array([-0.4, -0.5, 0.77])
    L /= np.linalg.norm(L)
    sh = np.clip(n @ L, 0, 1) * 0.85 + 0.12
    img = np.full((H, W, 3), 0.35, np.float32)
    img[inside] = sh[inside][:, None] * np.array([0.85, 0.7, 0.6])
    return img, n, inside


def accordo(pred, n, inside):
    p, t = pred[inside], n[inside]
    p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-6)
    return max(float((p[:, perm] * np.array(sg) * t).sum(1).mean())
               for perm in itertools.permutations(range(3)) for sg in itertools.product([1, -1], repeat=3))


def prova(d, k):
    import onnxruntime as ort
    r = RETI[k]
    s = ort.InferenceSession(os.path.join(d, r["file"]), providers=["CPUExecutionProvider"])
    ins, outs = s.get_inputs(), s.get_outputs()
    print(k, "ingressi", [(i.name, i.shape, i.type) for i in ins], "uscite", [(o.name, o.shape) for o in outs], flush=True)
    shp = ins[0].shape
    nchw = not (len(shp) == 4 and shp[-1] == 3)
    a, b = (2, 3) if nchw else (1, 2)
    H = shp[a] if isinstance(shp[a], int) else r["h"]
    W = shp[b] if isinstance(shp[b], int) else r["w"]
    extra = {}
    for i in ins[1:]:
        assert "int" in i.type, ("ingresso in più non intero", i.name, i.type)
        extra[i.name] = r.get("tok", 1800) if "token" in i.name.lower() else 1
    img, n, inside = sfera(H, W)
    res = []
    out = sorted(outs, key=lambda o: 0 if "normal" in o.name.lower() else 1)[0].name
    for nk, (mean, std, s255) in NORMS.items():
        x = (img * (255 if s255 else 1) - np.array(mean, np.float32)) / np.array(std, np.float32)
        x = (x.transpose(2, 0, 1)[None] if nchw else x[None]).astype(np.float32)
        o = np.asarray(s.run([out], {ins[0].name: x, **{e: np.array(v, np.int64) for e, v in extra.items()}})[0], np.float32)
        o = o[0].transpose(1, 2, 0) if o.shape[1] == 3 else o[0]
        yi, xi = np.arange(H) * o.shape[0] // H, np.arange(W) * o.shape[1] // W
        o = o[yi][:, xi]
        if np.isfinite(o).all():
            res.append((accordo(o, n, inside), nk))
        print(k, nk, out, "accordo sfera", [round(q[0], 3) for q in res[-1:]], flush=True)
    res.sort(reverse=True)
    assert res and res[0][0] > 0.5, (k, res)
    # a parità (entro 0,01) vince la normalizzazione ufficiale del modello: sulle foto vere conta
    sc, nk = next((q for q in res if q[1] == r["norm"] and q[0] >= res[0][0] - 0.01), res[0])
    mean, std, s255 = NORMS[nk]
    return {"file": r["file"], "input": ins[0].name, "output": out, "layout": "nchw" if nchw else "nhwc", "h": int(H), "w": int(W),
            "mean": mean, "std": std, "scale255": s255, "extra": extra, "sphere_agreement": sc, "license": r["lic"]}


def main(d, meta_path, reti):
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for s in ("normals", "files", "licenses"):
        meta.setdefault(s, {})
    ok = 0
    for k in reti:
        if not scarica(d, k):  # il perché è già nell'avviso
            continue
        try:
            meta["normals"][k] = prova(d, k)
            f = RETI[k]["file"]
            meta["files"][f] = os.path.getsize(os.path.join(d, f))
            meta["licenses"]["normals_" + k] = RETI[k]["lic"]
            ok += 1
        except Exception as e:
            avviso(k, repr(e))
            os.remove(os.path.join(d, RETI[k]["file"]))
    json.dump(meta, open(meta_path, "w"), indent=1)
    print(json.dumps(meta["normals"], indent=1))
    assert ok > 0, "nessuna rete delle normali funziona"


if __name__ == "__main__":
    if len(sys.argv) > 4:  # una rete per processo: la memoria di una torna libera prima dell'altra
        r = [subprocess.run([sys.executable, __file__, *sys.argv[1:3], k]).returncode for k in sys.argv[3:]]
        sys.exit(0 if 0 in r else 1)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
