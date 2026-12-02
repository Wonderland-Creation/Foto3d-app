"""Generatore di immagini «qualità» per il telefono: LCM-DreamShaper v7 (Stable Diffusion 1.5 distillato con
Latent Consistency, 4–8 passi) convertito in ONNX, con i numeri del campionatore già calcolati per l'app.

Rispetto a SDXS (1 passo, UNet ridotto) è più lento ma molto più coerente: oggetti interi, anatomia, dettagli.
Usa gli stessi decoder già pubblicati (TAESD e quello di qualità): qui si prepara solo testo + UNet.
Lo lancia GitHub (workflow, job «immagini_lcm»).

Uscita (FOTO3D_SD_OUT, default sd_lcm/):
    text_encoder_lcm.onnx   token (1,77) -> embedding (1,77,768)
    unet_lcm.onnx           latente + passo + embedding + guida -> rumore previsto   [pesi int8]
    vocab_lcm.json, merges_lcm.txt   tokenizzatore CLIP
    lcm.json                tabelle del campionatore per 4/6/8 passi, guida, prove del tokenizzatore, file e pesi
    confronto_lcm_*.png     la stessa immagine: PyTorch originale, passi dell'app in PyTorch, ONNX come il telefono

Per ogni passo i il telefono fa esattamente:
    eps = unet(x, t_i, testo, guida)
    den = a_i·x + b_i·eps                      (stima dell'immagine pulita, già con le condizioni al bordo LCM)
    x   = c_i·den + d_i·rumore_nuovo           (tranne l'ultimo passo, dove x = den)
I coefficienti a, b vengono dal campionatore vero (LCMScheduler.step), c, d dalla sua tabella alphas_cumprod;
lo script controlla che la formula coincida con il campionatore e che la pipeline intera dia la stessa immagine.
"""
import copy
import gc
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
REPO = os.environ.get("FOTO3D_LCM_REPO", "SimianLuo/LCM_Dreamshaper_v7")
OUT = Path(os.environ.get("FOTO3D_SD_OUT", "sd_lcm"))
STEPS = [4, 6, 8]
GUIDANCE = float(os.environ.get("FOTO3D_LCM_GUIDANCE", "8.5"))
TOL = 0.06  # differenza media massima (0..1) fra immagine ONNX e PyTorch per dire «uguale»
TESTS = ["a cute turtle figurine", "a Warhammer hero, a single figurine, full body", "Teddy bear with SUNGLASSES!!"]


def log(m):
    print(f"[lcm] {m}", flush=True)


def mem():
    try:
        info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        return f"memoria libera {int(info['MemAvailable'].split()[0]) // 1024} MB"
    except Exception:
        return ""


def to_img(x):
    return np.clip(np.asarray(x).transpose(1, 2, 0) / 2 + 0.5, 0, 1)


def save_png(a, path):
    from PIL import Image
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(path)


def license_of(repo):
    try:
        from huggingface_hub import model_info
        cd = model_info(repo).card_data
        lic = (cd or {}).get("license") if isinstance(cd, dict) else getattr(cd, "license", None)
        return lic or "vedi la pagina del modello"
    except Exception as e:
        return f"non letta ({type(e).__name__})"


def main():
    from diffusers import LatentConsistencyModelPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    lic = license_of(REPO)
    log(f"carico {REPO} (licenza: {lic})… {mem()}")
    pipe = LatentConsistencyModelPipeline.from_pretrained(REPO, torch_dtype=torch.float32,
                                                          safety_checker=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    tok, te, unet, vae = pipe.tokenizer, pipe.text_encoder.eval(), pipe.unet.eval(), pipe.vae.eval()
    sch0 = pipe.scheduler
    cfg = sch0.config
    log(f"campionatore {type(sch0).__name__}: clip_sample={cfg.get('clip_sample')}, thresholding={cfg.get('thresholding')}, "
        f"prediction_type={cfg.get('prediction_type')}, timestep_scaling={cfg.get('timestep_scaling')}")
    if cfg.get("clip_sample") or cfg.get("thresholding"):
        raise RuntimeError("il campionatore taglia i valori (clip/thresholding): le formule lineari dell'app non valgono")
    cond_dim = int(unet.config.time_cond_proj_dim or 0)
    if cond_dim <= 0:
        raise RuntimeError("questo UNet non ha l'ingresso della guida (time_cond_proj_dim): non è un modello LCM completo")
    vae_scaling = float(vae.config.scaling_factor)
    init_sigma = float(sch0.init_noise_sigma)

    # ---- guida (w) come vettore fisso: la pipeline usa w = guidance_scale - 1
    w = torch.tensor([GUIDANCE - 1.0])
    w_emb = pipe.get_guidance_scale_embedding(w, embedding_dim=cond_dim).float()  # (1, cond_dim)

    # ---- tabelle del campionatore per ogni numero di passi
    def fresh(n):
        s = copy.deepcopy(sch0)
        s.set_timesteps(n)
        return s

    schedules = {}
    for n in STEPS:
        s = fresh(n)
        ts = [int(t) for t in s.timesteps]
        A, B, C, D = [], [], [], []
        z = torch.zeros(1, 4, 8, 8)
        for i, t in enumerate(ts):
            a = float(fresh(n).step(z, ts[i], torch.ones_like(z), return_dict=True).denoised.mean())
            b = float(fresh(n).step(torch.ones_like(z), ts[i], z, return_dict=True).denoised.mean())
            if i < len(ts) - 1:
                ap = float(s.alphas_cumprod[ts[i + 1]])
                C.append(ap ** 0.5); D.append((1 - ap) ** 0.5)
            else:
                C.append(1.0); D.append(0.0)
            A.append(a); B.append(b)
        # controllo: formula dell'app contro il campionatore vero, su numeri a caso (anche il rumore aggiunto)
        g1 = torch.Generator().manual_seed(7); g2 = torch.Generator().manual_seed(7)
        x_ref = torch.randn(1, 4, 16, 16); x_app = x_ref.clone()
        sref = fresh(n); err = 0.0
        for i, t in enumerate(ts):
            e = torch.randn(1, 4, 16, 16)
            out = sref.step(e, t, x_ref, generator=g1, return_dict=True)
            den = A[i] * x_app + B[i] * e
            err = max(err, float((den - out.denoised).abs().max()))
            if i < len(ts) - 1:
                x_app = C[i] * den + D[i] * torch.randn(x_app.shape, generator=g2)
            else:
                x_app = den
            x_ref = out.prev_sample
            err = max(err, float((x_app - x_ref).abs().max()))
        log(f"{n} passi, t = {ts}: formula dell'app contro campionatore, scarto massimo {err:.2e}")
        if err > 1e-4:
            raise RuntimeError(f"le formule dell'app non coincidono col campionatore ({n} passi, scarto {err:.3g})")
        schedules[str(n)] = {"timesteps": ts, "a": A, "b": B, "c": C, "d": D}

    # ---- riferimento: pipeline originale e passi dell'app in PyTorch, stessa immagine attesa
    N = STEPS[0]
    prompt = "a cute turtle figurine, isolated on a plain white background"
    noise = torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        ref = pipe(prompt, num_inference_steps=N, guidance_scale=GUIDANCE, latents=noise.clone(),
                   generator=torch.Generator().manual_seed(123), output_type="np").images[0]
    tid = np.array([tok(prompt, padding="max_length", max_length=77, truncation=True).input_ids], dtype=np.int64)
    sc = schedules[str(N)]
    with torch.no_grad():
        hid_t = te(torch.from_numpy(tid))[0]
        g = torch.Generator().manual_seed(123)
        x = noise * init_sigma
        steps_in = []  # (x, t) di ogni passo, per provare l'UNet ONNX con ingressi identici
        for i, t in enumerate(sc["timesteps"]):
            steps_in.append((x.numpy().copy(), t))
            eps = unet(x, t, encoder_hidden_states=hid_t, timestep_cond=w_emb).sample
            den = sc["a"][i] * x + sc["b"][i] * eps
            x = sc["c"][i] * den + sc["d"][i] * torch.randn(x.shape, generator=g) if i < N - 1 else den
        eps0_t = unet(torch.from_numpy(steps_in[0][0]), sc["timesteps"][0], encoder_hidden_states=hid_t,
                      timestep_cond=w_emb).sample.numpy()
        img_t = to_img(vae.decode(x / vae_scaling).sample[0].numpy())
    d_math = float(np.abs(img_t - ref).mean())
    log(f"passi dell'app in PyTorch contro la pipeline: differenza {d_math:.4f}")
    save_png(ref, OUT / "confronto_lcm_1_pipeline.png")
    save_png(img_t, OUT / "confronto_lcm_2_passi_app.png")
    if d_math > 0.01:
        raise RuntimeError(f"i passi dell'app non riproducono la pipeline (differenza {d_math:.4f})")
    # rumori dei passi, gli stessi che userà il controllo ONNX
    g = torch.Generator().manual_seed(123)
    step_noise = [torch.randn(1, 4, 64, 64, generator=g).numpy() for _ in range(N - 1)]
    hid_np = hid_t.numpy()

    # ---- esportazione (UNet in una cartella a parte: oltre 2 GB va in più file)
    class TE(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, ids): return s.m(ids)[0]

    class UN(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, sample, timestep, ctx, wcond):
            return s.m(sample, timestep, encoder_hidden_states=ctx, timestep_cond=wcond).sample

    raw = OUT / "unet_fp32"; raw.mkdir(exist_ok=True)
    ids = torch.from_numpy(tid)
    with torch.no_grad():
        log("esporto text_encoder…")
        torch.onnx.export(TE(te), (ids,), str(OUT / "te_fp32.onnx"), opset_version=17, dynamo=False,
                          input_names=["input_ids"], output_names=["hidden"], do_constant_folding=True)
        log(f"esporto unet (fp32, ~3,4 GB)… {mem()}")
        torch.onnx.export(UN(unet), (torch.from_numpy(steps_in[0][0]), torch.tensor([float(sc["timesteps"][0])]), hid_t, w_emb),
                          str(raw / "unet.onnx"), opset_version=17, dynamo=False,
                          input_names=["sample", "timestep", "context", "wcond"], output_names=["eps"],
                          do_constant_folding=True)
    tests = [{"testo": p, "token": tok(p, padding="max_length", max_length=77, truncation=True).input_ids} for p in TESTS]
    bos, eos, pad = int(tok.bos_token_id), int(tok.eos_token_id), int(tok.pad_token_id)
    tok.save_pretrained(str(OUT / "tok"))
    (OUT / "tok" / "vocab.json").rename(OUT / "vocab_lcm.json")
    (OUT / "tok" / "merges.txt").rename(OUT / "merges_lcm.txt")
    del pipe, te, unet
    gc.collect()
    # i pesi originali sono già in memoria / esportati: la copia scaricata occupa ~4 GB di disco che servono dopo
    try:
        import shutil
        from huggingface_hub.constants import HF_HUB_CACHE
        shutil.rmtree(Path(HF_HUB_CACHE) / ("models--" + REPO.replace("/", "--")), ignore_errors=True)
    except Exception:
        pass

    # ---- riduzione a int8 in processi a parte (memoria); si provano due varianti, vince la più fedele
    def quantize(src, dst, wtype, per_channel):
        code = ("import sys\nfrom onnxruntime.quantization import QuantType, quantize_dynamic\n"
                "quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=getattr(QuantType, sys.argv[3]),"
                " per_channel=sys.argv[4]=='1', op_types_to_quantize=['MatMul','Conv'])\n")
        r = subprocess.run([sys.executable, "-c", code, str(src), str(dst), wtype, "1" if per_channel else "0"])
        return r.returncode == 0 and dst.exists()

    import onnxruntime as ort
    so = ort.SessionOptions()

    def run_unet(path, hid):
        s = ort.InferenceSession(str(path), so)
        x = steps_in[0][0].astype(np.float32)
        eps0 = None
        for i, t in enumerate(sc["timesteps"]):
            eps = s.run(None, {"sample": x.astype(np.float32), "timestep": np.array([float(t)], np.float32),
                               "context": hid.astype(np.float32), "wcond": w_emb.numpy().astype(np.float32)})[0]
            if eps0 is None: eps0 = eps
            den = sc["a"][i] * x + sc["b"][i] * eps
            x = sc["c"][i] * den + sc["d"][i] * step_noise[i] if i < N - 1 else den
        del s
        with torch.no_grad():
            im = to_img(vae.decode(torch.from_numpy(x).float() / vae_scaling).sample[0].numpy())
        return im, float(np.abs(eps0 - eps0_t).max())

    cands = {}
    # QInt8 per canale è la più fedele; ConvInteger con pesi int8 non c'è in ogni versione di ONNX Runtime,
    # per questo si prova anche uint8 (sempre supportato). Ognuna si verifica facendola girare davvero.
    for name, wt, pc in (("int8_canale", "QInt8", True), ("int8", "QInt8", False), ("uint8", "QUInt8", False)):
        dst = OUT / f"unet_{name}.onnx"
        log(f"riduco l'UNet a {name}… {mem()}")
        if not quantize(raw / "unet.onnx", dst, wt, pc):
            log(f"  {name}: riduzione non riuscita"); continue
        try:
            im, d1 = run_unet(dst, hid_np)
        except Exception as e:
            log(f"  {name}: non gira in ONNX Runtime ({type(e).__name__}: {e})"); dst.unlink(missing_ok=True); continue
        d = float(np.abs(im - img_t).mean())
        log(f"  {name}: {dst.stat().st_size / 1e6:.0f} MB · primo passo max {d1:.4f} · immagine media {d:.4f}")
        save_png(im, OUT / f"confronto_lcm_3_onnx_{name}.png")
        cands[name] = (dst, d)
    if not cands:
        raise RuntimeError("nessuna versione int8 dell'UNet è riuscita")
    best = min(cands, key=lambda k: cands[k][1])
    for k, (f, _) in cands.items():
        if k != best: f.unlink(missing_ok=True)
    cands[best][0].rename(OUT / "unet_lcm.onnx")
    import shutil
    shutil.rmtree(raw, ignore_errors=True)
    d_unet = cands[best][1]
    if (OUT / "unet_lcm.onnx").stat().st_size > 1_990_000_000:
        raise RuntimeError("unet_lcm.onnx supera i 2 GB: GitHub non lo accetta come file di una Release")

    # ---- text encoder: int8 se non cambia l'immagine, altrimenti fp32
    te_q = OUT / "te_int8.onnx"
    code = ("import sys\nfrom onnxruntime.quantization import QuantType, quantize_dynamic\n"
            "quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=QuantType.QInt8)\n")
    te_pick, te_note = OUT / "te_fp32.onnx", "fp32"
    if subprocess.run([sys.executable, "-c", code, str(OUT / "te_fp32.onnx"), str(te_q)]).returncode == 0 and te_q.exists():
        hid_q = ort.InferenceSession(str(te_q), so).run(None, {"input_ids": tid})[0]
        im_q, _ = run_unet(OUT / "unet_lcm.onnx", hid_q)
        d_q = float(np.abs(im_q - img_t).mean())
        log(f"text_encoder int8: immagine media {d_q:.4f} (solo UNet: {d_unet:.4f})")
        if d_q <= d_unet + 0.015:
            te_pick, te_note = te_q, "int8"
            save_png(im_q, OUT / "confronto_lcm_4_onnx_finale.png")
    te_pick.rename(OUT / "text_encoder_lcm.onnx")
    for f in (OUT / "te_fp32.onnx", te_q):
        f.unlink(missing_ok=True)
    final = d_unet if te_note == "fp32" else d_q

    files = ["text_encoder_lcm.onnx", "unet_lcm.onnx", "vocab_lcm.json", "merges_lcm.txt"]
    meta = {
        "version": int(time.time()), "model": REPO, "license": lic, "size": 512, "latent": 64,
        "context_len": 77, "context_dim": int(hid_np.shape[-1]), "bos": bos, "eos": eos, "pad": pad,
        "init_noise_sigma": init_sigma, "vae_scaling": vae_scaling, "guidance": GUIDANCE,
        "wcond_dim": cond_dim, "w_embedding": [float(v) for v in w_emb[0]],
        "default_steps": STEPS[0], "schedules": schedules, "token_tests": tests,
        "unet_variant": best, "text_encoder": te_note, "check_diff": final,
        "files": {f: (OUT / f).stat().st_size for f in files},
    }
    (OUT / "lcm.json").write_text(json.dumps(meta))
    summary = (f"modello {REPO} (licenza {lic}); passi app/pipeline {d_math:.4f}; UNet {best}; "
               f"text encoder {te_note}; immagine ONNX contro PyTorch {final:.4f}; "
               f"{sum(meta['files'].values()) / 1e6:.0f} MB in tutto")
    log(summary)
    if final > TOL:
        # si pubblica lo stesso (le immagini di confronto dicono se va bene a occhio), ma con un avviso ben visibile
        print("::warning title=Generatore qualità: ONNX un po' diverso da PyTorch::" + summary.replace("%", "%25"), flush=True)
    else:
        print("::notice title=Generatore qualità verificato::" + summary.replace("%", "%25"), flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:
        import traceback
        tb = traceback.format_exc().strip().splitlines()[-12:]
        print("::error title=Errore generatore qualità::" + "%0A".join(x.replace("%", "%25") for x in tb), flush=True)
        raise
