"""Prepara il generatore di immagini per il telefono: SDXS-512-DreamShaper (1 solo passo, 0,3 miliardi di
parametri, licenza openrail++) convertito in ONNX, con tutto quello che serve all'app per rifare gli stessi
calcoli in Kotlin. Lo lancia GitHub (workflow), non serve il Mac.

Uscita (cartella FOTO3D_SD_OUT):
    text_encoder.onnx   token (1,77) -> embedding (1,77,768)   [pesi int8: 4 volte più piccolo]
    unet.onnx           latente rumoroso + passo + embedding -> rumore previsto
    vae_decoder.onnx    latente -> immagine 512×512 (TAESD, decoder minuscolo)
    vocab.json, merges.txt   tokenizzatore CLIP
    meta.json           numeri del campionatore (calcolati dal campionatore vero) + prove del tokenizzatore
    prova_onnx.png, prova_diffusers.png   la stessa immagine fatta dai due percorsi: devono coincidere
"""
import json
import os
import sys
import time
from pathlib import Path

import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")  # i TracerWarning riempiono il registro e nascondono l'errore vero

REPO = os.environ.get("FOTO3D_SD_REPO", "IDKiro/sdxs-512-dreamshaper")
OUT = Path(os.environ.get("FOTO3D_SD_OUT", "sd_models"))
TESTS = ["a cute turtle figurine", "a Warhammer hero, a single figurine, full body",
         "Teddy bear with SUNGLASSES!!", "two dragons, 3d render", "caffè e cornetto"]


def log(m):
    print(f"[sd] {m}", flush=True)


def mem():
    try:
        info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        return f"memoria libera {int(info['MemAvailable'].split()[0]) // 1024} MB"
    except Exception:
        return ""


def main():
    from diffusers import StableDiffusionPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"carico {REPO}…")
    pipe = StableDiffusionPipeline.from_pretrained(REPO, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    pipe.safety_checker = None  # il confronto deve vedere l'immagine vera
    tok, te, unet, vae = pipe.tokenizer, pipe.text_encoder.eval(), pipe.unet.eval(), pipe.vae.eval()
    log(f"VAE: {type(vae).__name__}, scaling {vae.config.scaling_factor}; campionatore {type(pipe.scheduler).__name__}")

    # ---- campionatore a 1 passo: ricavato dal campionatore vero, così Kotlin rifà esattamente la stessa cosa
    import copy
    sch = copy.deepcopy(pipe.scheduler)
    sch.set_timesteps(1)
    t = sch.timesteps[0]
    init_sigma = float(sch.init_noise_sigma)
    in_scale = float(sch.scale_model_input(torch.ones(1, 4, 8, 8), t).mean())

    def step(eps, x):
        s2 = copy.deepcopy(pipe.scheduler)
        s2.set_timesteps(1)
        return s2.step(eps, s2.timesteps[0], x).prev_sample

    z = torch.zeros(1, 4, 8, 8)
    a = float(step(z, torch.ones_like(z)).mean())     # coefficiente del latente
    b = float(step(torch.ones_like(z), z).mean())     # coefficiente del rumore previsto
    log(f"passo t={int(t)}: x0 = {a:.6f}·x + {b:.6f}·eps  (rumore iniziale ×{init_sigma:.4f}, ingresso ×{in_scale:.4f})")

    # ---- immagine di riferimento con diffusers, fatta subito: dopo l'esportazione i modelli PyTorch si liberano
    prompt = "a cute turtle figurine, isolated on a plain white background"
    g = torch.Generator().manual_seed(42)
    noise = torch.randn(1, 4, 64, 64, generator=g)
    with torch.no_grad():
        # la pipeline moltiplica da sola i latenti iniziali per init_noise_sigma
        ref = pipe(prompt, num_inference_steps=1, guidance_scale=0, latents=noise, output_type="np").images[0]
    vae_scaling = float(vae.config.scaling_factor)
    tid = np.array([tok(prompt, padding="max_length", max_length=77, truncation=True).input_ids], dtype=np.int64)
    x = noise.numpy() * init_sigma
    with torch.no_grad():
        hid_t = te(torch.from_numpy(tid))[0]
        eps_t = unet(torch.from_numpy(x * in_scale).float(), t, encoder_hidden_states=hid_t).sample
        x0_t = a * torch.from_numpy(x) + b * eps_t
        img_t = vae.decode((x0_t / vae_scaling).float()).sample[0].numpy()
    img_t = np.clip(img_t.transpose(1, 2, 0) / 2 + 0.5, 0, 1)
    hid_t, eps_t = hid_t.numpy(), eps_t.numpy()
    d_math = float(np.abs(img_t - ref).mean())
    log(f"passi dell'app rifatti in PyTorch contro la pipeline: differenza {d_math:.4f}")

    # ---- esportazione
    class TE(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, ids): return s.m(ids)[0]

    class UN(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, sample, timestep, ctx): return s.m(sample, timestep, encoder_hidden_states=ctx).sample

    class VD(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, lat): return s.m.decode(lat).sample

    ids = tok(["a photo"], padding="max_length", max_length=tok.model_max_length, truncation=True,
              return_tensors="pt").input_ids
    with torch.no_grad():
        ctx = te(ids)[0]
    lat = torch.randn(1, 4, 64, 64)
    ts = torch.tensor([float(t)], dtype=torch.float32)
    with torch.no_grad():
        log("esporto text_encoder…")
        torch.onnx.export(TE(te), (ids,), str(OUT / "text_encoder_fp32.onnx"), opset_version=17, dynamo=False,
                          input_names=["input_ids"], output_names=["hidden"], do_constant_folding=True)
        log("esporto unet…")
        torch.onnx.export(UN(unet), (lat, ts, ctx), str(OUT / "unet.onnx"), opset_version=17, dynamo=False,
                          input_names=["sample", "timestep", "context"], output_names=["eps"], do_constant_folding=True)
        log("esporto vae_decoder…")
        torch.onnx.export(VD(vae), (lat,), str(OUT / "vae_decoder.onnx"), opset_version=17, dynamo=False,
                          input_names=["latent"], output_names=["image"], do_constant_folding=True)

    # riduzione a int8 in un processo a parte (la memoria qui è piena di modelli): se non riesce resta in fp32
    import gc
    import subprocess
    del pipe, te, unet, vae
    gc.collect()
    log(f"riduco il text_encoder a int8… ({mem()})")
    src, q8 = OUT / "text_encoder_fp32.onnx", OUT / "text_encoder_int8.onnx"
    code = ("import sys\nfrom onnxruntime.quantization import QuantType, quantize_dynamic\n"
            "quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=QuantType.QInt8)\n")
    r = subprocess.run([sys.executable, "-c", code, str(src), str(q8)])
    if r.returncode != 0:
        log(f"riduzione int8 non riuscita (codice {r.returncode})")
        q8.unlink(missing_ok=True)

    log(f"salvo il tokenizzatore… ({mem()})")
    # ---- tokenizzatore e prove per l'app
    tok.save_pretrained(str(OUT / "tok"))
    for f in ("vocab.json", "merges.txt"):
        (OUT / "tok" / f).rename(OUT / f)
    tests = []
    for p in TESTS:
        tests.append({"testo": p, "token": tok(p, padding="max_length", max_length=77, truncation=True).input_ids})

    # ---- prova completa: ONNX (come farà il telefono) contro diffusers
    import onnxruntime as ort
    log(f"prova completa con ONNX Runtime… ({mem()})")
    so = ort.SessionOptions()
    s_un = ort.InferenceSession(str(OUT / "unet.onnx"), so)
    s_vd = ort.InferenceSession(str(OUT / "vae_decoder.onnx"), so)
    ts1 = np.array([float(t)], np.float32)

    def onnx_path(te_file):
        hid = ort.InferenceSession(str(te_file), so).run(None, {"input_ids": tid})[0]
        eps = s_un.run(None, {"sample": (x * in_scale).astype(np.float32), "timestep": ts1,
                              "context": hid.astype(np.float32)})[0]
        x0 = a * x + b * eps
        im = s_vd.run(None, {"latent": (x0 / vae_scaling).astype(np.float32)})[0][0]
        im = np.clip(im.transpose(1, 2, 0) / 2 + 0.5, 0, 1)
        return hid, im, {"testo": float(np.abs(hid - hid_t).max()), "unet": float(np.abs(eps - eps_t).max()),
                         "immagine": float(np.abs(im - ref).mean())}

    # parti singole con ingressi identici a PyTorch: dicono quale pezzo si discosta
    eps_same = s_un.run(None, {"sample": (x * in_scale).astype(np.float32), "timestep": ts1,
                               "context": hid_t.astype(np.float32)})[0]
    d_unet = float(np.abs(eps_same - eps_t).max())
    x0_same = (a * x + b * eps_t) / vae_scaling
    im_same = s_vd.run(None, {"latent": x0_same.astype(np.float32)})[0][0]
    d_vae = float(np.abs(np.clip(im_same.transpose(1, 2, 0) / 2 + 0.5, 0, 1) - img_t).mean())
    log(f"singole parti ONNX contro PyTorch: unet max {d_unet:.4f} · decoder media {d_vae:.4f}")

    results = {}
    for name, f in (("int8", q8), ("fp32", src)):
        if f.exists():
            hid, im, d = onnx_path(f)
            results[name] = (hid, im, d)
            log(f"text_encoder {name}: " + " · ".join(f"{k} {v:.4f}" for k, v in d.items()))
    ok = [n for n in ("int8", "fp32") if n in results and results[n][2]["immagine"] <= 0.05]
    pick = ok[0] if ok else min(results, key=lambda n: results[n][2]["immagine"])
    hid, img, dd = results[pick]
    diff = dd["immagine"]
    (q8 if pick == "int8" else src).rename(OUT / "text_encoder.onnx")
    for f in (q8, src):
        f.unlink(missing_ok=True)
    log(f"uso il text_encoder {pick}")
    summary = (f"pipeline contro passi dell'app in PyTorch {d_math:.4f}; unet ONNX {d_unet:.4f}; decoder ONNX {d_vae:.4f}; "
               + "; ".join(f"{n}: " + ", ".join(f"{k} {v:.4f}" for k, v in r[2].items()) for n, r in results.items()))
    from PIL import Image
    Image.fromarray((img * 255).astype(np.uint8)).save(OUT / "prova_onnx.png")
    Image.fromarray((ref * 255).astype(np.uint8)).save(OUT / "prova_diffusers.png")
    log(f"differenza media ONNX/diffusers: {diff:.4f} (0 = identiche; sotto 0,03 va bene)")

    meta = {
        "version": int(time.time()), "model": REPO, "license": "openrail++",
        "size": 512, "latent": 64, "context_len": 77, "context_dim": int(hid.shape[-1]),
        "timestep": float(t), "init_noise_sigma": init_sigma, "input_scale": in_scale,
        "x_coef": a, "eps_coef": b, "vae_scaling": vae_scaling,
        "bos": int(tok.bos_token_id), "eos": int(tok.eos_token_id), "pad": int(tok.pad_token_id),
        "token_tests": tests, "check_diff": diff,
        "files": {f: (OUT / f).stat().st_size for f in
                  ("text_encoder.onnx", "unet.onnx", "vae_decoder.onnx", "vocab.json", "merges.txt")},
    }
    (OUT / "meta.json").write_text(json.dumps(meta))
    log(f"fatto: {sum(meta['files'].values()) / 1e6:.0f} MB in tutto")
    if diff > 0.05:
        print("::error title=Generatore diverso dall'originale::" + summary.replace("%", "%25"), flush=True)
        sys.exit(1)
    print("::notice title=Generatore verificato::" + summary.replace("%", "%25"), flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:  # errore breve e leggibile negli avvisi pubblici di GitHub
        import traceback
        tb = traceback.format_exc().strip().splitlines()[-12:]
        print("::error title=Errore generatore::" + "%0A".join(x.replace("%", "%25") for x in tb), flush=True)
        raise
