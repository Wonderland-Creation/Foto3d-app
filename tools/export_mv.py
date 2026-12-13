"""Sei viste per il telefono: MV-Adapter (Huang et al., ICCV 2025, Apache-2.0) su Stable Diffusion 2.1-base, in ONNX.

Da UNA immagine (soggetto scontornato) genera la stessa figura vista da 6 lati, camere ortografiche ad alzo 0:
0° davanti, 45°, 90° (destra di chi guarda), 180° dietro, 270° (sinistra), 315°.

Il telefono fa esattamente questo (e questo script controlla che coincida con la pipeline originale):
    rif   = unet_ref(latente_rif, testo+)                    una volta sola: «memoria» dell'immagine per ogni strato
    x     = rumore (6,4,64,64)
    ogni passo i:
        eps+ = unet(x, t_i, testo+, rif)                     le 6 viste insieme (si guardano a vicenda per riga)
        eps- = unet(x, t_i, testo-, zeri)                    stesso, senza immagine né testo: per la guida
        eps  = eps- + guida·(eps+ − eps-)
        x    = a_i·x + b_i·eps + c_i·rumore_nuovo            campionatore DDPM con il rumore spostato di MV-Adapter
    viste = vae_decoder(x[v]) per v = 0..5
Le cose che non cambiano mai (testo «high quality» e negativo, camere delle 6 viste → adattatore) sono già calcolate:
il testo sta in mv_testo.bin, le camere sono costanti dentro unet_mv.onnx. Niente codificatore di testo sul telefono.

L'attenzione è spezzata a blocchi di righe (stesso risultato): una matrice 4096×4096 per 6 viste e 5 teste
occuperebbe 2 GB alla volta, a blocchi ne occupa un quarto. Così ci sta nella memoria di un telefono.

Uscita (FOTO3D_MV_OUT, default mv_models/):
    unet_mv.onnx, unet_ref_mv.onnx       [pesi int8]
    vae_encoder_mv.onnx, vae_decoder_mv.onnx
    mv_testo.bin                          float32: testo+ (77×1024) poi testo- (77×1024)
    mv.json                               campionatore per 15/20/30 passi, nomi e forme di «rif», file e controlli
    confronto_mv_*.png                    pipeline originale, passi dell'app in PyTorch, ONNX come il telefono
"""
import copy
import gc
import importlib
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "mv"))
import mva_stub  # noqa: F401  (moduli finti della texturizzazione, prima di importare MV-Adapter)

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
MVA = os.environ.get("FOTO3D_MVA", "mva")
OUT = Path(os.environ.get("FOTO3D_MV_OUT", "mv_models"))
IMG = os.environ.get("FOTO3D_MV_IMG", str(Path(__file__).resolve().parent / "mv" / "prove" / "statuina_demo.png"))
STEPS = [15, 20, 30]
CHECK_N = int(os.environ.get("FOTO3D_MV_CHECK_STEPS", "10"))
GUIDANCE = 3.0
POS = "high quality"
NEG = "watermark, ugly, deformed, noisy, blurry, low contrast"
AZ = [0, 45, 90, 180, 270, 315]
NOMI = ["davanti", "davanti_destra", "destra", "dietro", "sinistra", "davanti_sinistra"]
BASI = ["stabilityai/stable-diffusion-2-1-base", "sd2-community/stable-diffusion-2-1-base",
        "Manojb/stable-diffusion-2-1-base"]
NV = 6
CHUNK = 1024
TOL = 0.06


def log(m):
    print(f"[mv] {m}", flush=True)


def mem():
    try:
        info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        return f"memoria libera {int(info['MemAvailable'].split()[0]) // 1024} MB"
    except Exception:
        return ""


# ------------------------------------------------------------------ attenzione a blocchi (stesso risultato)
_sdpa = F.scaled_dot_product_attention


def sdpa_blocchi(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    if attn_mask is not None or is_causal or q.shape[-2] <= CHUNK:
        return _sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
    s = scale if scale is not None else q.shape[-1] ** -0.5
    kt = k.transpose(-1, -2)
    out = [torch.softmax(torch.matmul(q[..., i:i + CHUNK, :], kt) * s, dim=-1) @ v for i in range(0, q.shape[-2], CHUNK)]
    return torch.cat(out, dim=-2)


F.scaled_dot_product_attention = sdpa_blocchi


def to_img(x):  # (3,H,W) in [-1,1] -> (H,W,3) in [0,1]
    return np.clip(np.asarray(x).transpose(1, 2, 0) / 2 + 0.5, 0, 1)


def save_png(a, path):
    from PIL import Image
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(path)


def strip(views):  # lista di (H,W,3) -> una striscia
    return np.concatenate(list(views), axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, MVA)
    scr = importlib.import_module("scripts.inference_i2mv_sd")
    pmod = importlib.import_module("mvadapter.pipelines.pipeline_mvadapter_i2mv_sd")
    from mvadapter.utils.mesh_utils import get_orthogonal_camera
    from mvadapter.utils.geometry import get_plucker_embeds_from_cameras_ortho

    pipe, base = None, None
    for b in BASI:
        try:
            pipe = scr.prepare_pipeline(base_model=b, vae_model=None, unet_model=None, lora_model=None,
                                        adapter_path="huanngzh/mv-adapter", scheduler="ddpm", num_views=NV,
                                        device="cpu", dtype=torch.float32)
            base = b
            break
        except Exception as e:
            log(f"base {b}: {type(e).__name__}: {str(e)[:200]}")
    if pipe is None:
        raise RuntimeError("nessuna copia di SD2.1-base scaricabile")
    pipe.set_progress_bar_config(disable=True)
    unet, vae = pipe.unet.eval(), pipe.vae.eval()
    sf = float(vae.config.scaling_factor)
    sch0 = pipe.scheduler
    cfg = sch0.config
    log(f"base {base}; campionatore {type(sch0).__name__}: prediction_type={cfg.get('prediction_type')}, "
        f"clip_sample={cfg.get('clip_sample')}, thresholding={cfg.get('thresholding')}, "
        f"variance_type={cfg.get('variance_type')}, spacing={cfg.get('timestep_spacing')}, offset={cfg.get('steps_offset')}")
    if cfg.get("clip_sample") or cfg.get("thresholding") or cfg.get("prediction_type") != "epsilon" \
            or cfg.get("variance_type") not in (None, "fixed_small"):
        raise RuntimeError("campionatore diverso da quello previsto: le formule lineari dell'app non valgono")
    if float(getattr(sch0, "init_noise_sigma", 1.0)) != 1.0:
        raise RuntimeError("init_noise_sigma diverso da 1")

    # ---- campionatore: x' = a·x + b·eps + c·z (z nuovo rumore, estratto a OGNI passo come fa diffusers)
    def fresh(n):
        s = copy.deepcopy(sch0)
        s.set_timesteps(n)
        return s

    schedules = {}
    for n in sorted(set(STEPS + [CHECK_N])):
        s = fresh(n)
        ts = [int(t) for t in s.timesteps]
        A, B, C = [], [], []
        for t in ts:
            prev = int(s.previous_timestep(t))
            ab = float(s.alphas_cumprod[t])
            abp = float(s.alphas_cumprod[prev]) if prev >= 0 else float(s.one)
            beta = 1 - ab / abp
            c0 = abp ** 0.5 * beta / (1 - ab)
            c1 = (ab / abp) ** 0.5 * (1 - abp) / (1 - ab)
            A.append(c1 + c0 / ab ** 0.5)
            B.append(-c0 * (1 - ab) ** 0.5 / ab ** 0.5)
            C.append(float(s._get_variance(t)) ** 0.5 if t > 0 else 0.0)
        # controllo contro il campionatore vero, rumore compreso
        g1 = torch.Generator().manual_seed(7); g2 = torch.Generator().manual_seed(7)
        x_ref = torch.randn(NV, 4, 8, 8); x_app = x_ref.clone(); sref = fresh(n); err = 0.0
        for i, t in enumerate(ts):
            e = torch.randn(NV, 4, 8, 8)
            x_ref = sref.step(e, t, x_ref, generator=g1, return_dict=False)[0]
            z = torch.randn(x_app.shape, generator=g2)
            x_app = A[i] * x_app + B[i] * e + C[i] * z
            err = max(err, float((x_app - x_ref).abs().max()))
        log(f"{n} passi, t = {ts[:3]}…{ts[-2:]}: formula dell'app contro campionatore, scarto {err:.2e}")
        if err > 1e-3:
            raise RuntimeError(f"formule dell'app diverse dal campionatore ({n} passi, scarto {err:.3g})")
        schedules[str(n)] = {"timesteps": ts, "a": A, "b": B, "c": C}

    # ---- costanti: testo e camere
    with torch.no_grad():
        pe, ne = pipe.encode_prompt(POS, "cpu", 1, True, NEG)
    ctx_pos, ctx_neg = pe.float(), ne.float()  # (1,77,1024)
    cams = get_orthogonal_camera(elevation_deg=[0] * NV, distance=[1.8] * NV, left=-0.55, right=0.55, bottom=-0.55,
                                 top=0.55, azimuth_deg=[x - 90 for x in AZ], device="cpu")
    plucker = get_plucker_embeds_from_cameras_ortho(cams.c2w, [1.1] * NV, 512)
    control = ((plucker + 1.0) / 2.0).clamp(0, 1)
    with torch.no_grad():
        cf = pipe.prepare_control_image(image=control, width=512, height=512, batch_size=NV, num_images_per_prompt=1,
                                        device="cpu", dtype=torch.float32, do_classifier_free_guidance=False)
        adapter = [a.float().clone() for a in pipe.cond_encoder(cf)]
    log("adattatore delle camere: " + ", ".join(str(tuple(a.shape)) for a in adapter))

    # ---- immagine di prova (scontornata come in prova_viste.py)
    from PIL import Image
    from transformers import AutoModelForImageSegmentation
    from torchvision import transforms
    bir = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).float().eval()
    tr = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ref_pil = scr.preprocess_image(scr.remove_bg(Image.open(IMG).convert("RGB"), bir, tr, "cpu"), 512, 512)
    del bir; gc.collect()
    ref_pil.save(OUT / "confronto_mv_0_riferimento.png")
    ref_t = pipe.image_processor.preprocess(ref_pil).float()  # (1,3,512,512) in [-1,1]
    with torch.no_grad():
        ref_lat = vae.encode(ref_t).latent_dist.mode() * sf

    # ---- i passi dell'app in PyTorch
    N = CHECK_N
    sc = schedules[str(N)]
    noise0 = torch.randn(NV, 4, 64, 64, generator=torch.Generator().manual_seed(42))
    gstep = torch.Generator().manual_seed(123)
    step_noise = [torch.randn(NV, 4, 64, 64, generator=gstep) for _ in range(N)]

    with torch.no_grad():
        cache = {}
        unet(ref_lat, torch.zeros(1), encoder_hidden_states=ctx_pos,
             cross_attention_kwargs={"cache_hidden_states": cache, "use_mv": False, "use_ref": False}, return_dict=False)
    names = list(cache.keys())
    refs = [cache[k].float().clone() for k in names]
    log(f"memoria dell'immagine: {len(names)} strati, {sum(r.numel() for r in refs) / 1e6:.1f} M numeri")

    def run_main(x, t, ctx, rr):
        return unet(x, torch.tensor([float(t)]), encoder_hidden_states=ctx.expand(NV, -1, -1),
                    cross_attention_kwargs={"num_views": NV, "mv_scale": 1.0, "ref_scale": 1.0,
                                            "ref_hidden_states": {k: r.expand(NV, -1, -1) for k, r in zip(names, rr)}},
                    down_intrablock_additional_residuals=[a.clone() for a in adapter], return_dict=False)[0]

    zeros = [torch.zeros_like(r) for r in refs]
    t0 = time.time()
    with torch.no_grad():
        x = noise0.clone()
        eps0_c = None
        for i, t in enumerate(sc["timesteps"]):
            ec = run_main(x, t, ctx_pos, refs)
            eu = run_main(x, t, ctx_neg, zeros)
            if eps0_c is None: eps0_c, eps0_u = ec.numpy().copy(), eu.numpy().copy()
            eps = eu + GUIDANCE * (ec - eu)
            x = sc["a"][i] * x + sc["b"][i] * eps + sc["c"][i] * step_noise[i]
            log(f"  PyTorch passo {i + 1}/{N} ({time.time() - t0:.0f} s)")
        x_app = x.numpy().copy()
        img_app = [to_img(vae.decode(x[v:v + 1] / sf).sample[0].numpy()) for v in range(NV)]
    sec_torch = time.time() - t0
    save_png(strip(img_app), OUT / "confronto_mv_2_passi_app.png")

    # ---- pipeline originale con lo stesso rumore (latente dell'immagine = media, come l'app)
    pmod.retrieve_latents = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
    with torch.no_grad():
        ref_imgs = pipe(POS, height=512, width=512, num_inference_steps=N, guidance_scale=GUIDANCE,
                        num_images_per_prompt=NV, control_image=control, control_conditioning_scale=1.0,
                        reference_image=ref_pil, reference_conditioning_scale=1.0, negative_prompt=NEG,
                        latents=noise0.clone(), generator=torch.Generator().manual_seed(123), output_type="np").images
    d_math = float(np.mean([np.abs(a - b).mean() for a, b in zip(img_app, ref_imgs)]))
    save_png(strip(ref_imgs), OUT / "confronto_mv_1_pipeline.png")
    log(f"passi dell'app in PyTorch contro la pipeline originale: differenza media {d_math:.4f}")
    if d_math > 0.01:
        raise RuntimeError(f"i passi dell'app non riproducono la pipeline (differenza {d_math:.4f})")

    # ---- esportazione
    class Enc(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, img): return s.m.encode(img).latent_dist.mode() * sf

    class Dec(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, z): return s.m.decode(z / sf).sample

    class Ref(torch.nn.Module):
        keep = []
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, lat, ctx):
            c = {}
            s.m(lat, torch.zeros(1), encoder_hidden_states=ctx,
                cross_attention_kwargs={"cache_hidden_states": c, "use_mv": False, "use_ref": False}, return_dict=False)
            return tuple(c[names[j]] for j in s.keep)

    class Main(torch.nn.Module):
        def __init__(s, m):
            super().__init__(); s.m = m
            for j, a in enumerate(adapter): s.register_buffer(f"cam{j}", a)
        def forward(s, sample, timestep, ctx, *rr):
            return s.m(sample, timestep, encoder_hidden_states=ctx.expand(NV, -1, -1),
                       cross_attention_kwargs={"num_views": NV, "mv_scale": 1.0, "ref_scale": 1.0,
                                               "ref_hidden_states": {k: r.expand(NV, -1, -1) for k, r in zip(names, rr)}},
                       down_intrablock_additional_residuals=[getattr(s, f"cam{j}") for j in range(len(adapter))],
                       return_dict=False)[0]

    rnames = [f"rif{j}" for j in range(len(names))]
    raw = OUT / "fp32"; (raw / "ref").mkdir(parents=True, exist_ok=True); (raw / "main").mkdir(exist_ok=True)
    with torch.no_grad():
        log("esporto vae_encoder / vae_decoder…")
        torch.onnx.export(Enc(vae), (ref_t,), str(OUT / "vae_encoder_mv.onnx"), opset_version=17, dynamo=False,
                          input_names=["image"], output_names=["latent"], do_constant_folding=True)
        torch.onnx.export(Dec(vae), (torch.from_numpy(x_app[:1]),), str(OUT / "vae_decoder_mv.onnx"), opset_version=17,
                          dynamo=False, input_names=["latent"], output_names=["image"], do_constant_folding=True)
        log(f"esporto unet (fp32)… {mem()}")
        torch.onnx.export(Main(unet), (noise0, torch.tensor([float(sc['timesteps'][0])]), ctx_pos, *refs),
                          str(raw / "main" / "unet.onnx"), opset_version=17, dynamo=False,
                          input_names=["sample", "timestep", "context"] + rnames, output_names=["eps"],
                          do_constant_folding=True)
        gc.collect()
        # la memoria degli strati di attenzione incrociata (testo) non la usa nessuno: l'esportatore toglie quegli
        # ingressi, e allora il grafo «rif» deve dare solo quelli che restano
        import onnx
        used = {i.name for i in onnx.load(str(raw / "main" / "unet.onnx"), load_external_data=False).graph.input}
        keep = [j for j, nm in enumerate(rnames) if nm in used]
        log(f"strati di memoria usati dal disegnatore: {len(keep)} su {len(rnames)}")
        Ref.keep = keep
        log(f"esporto unet_ref (fp32)… {mem()}")
        torch.onnx.export(Ref(unet), (ref_lat, ctx_pos), str(raw / "ref" / "unet.onnx"), opset_version=17, dynamo=False,
                          input_names=["latent", "context"], output_names=[rnames[j] for j in keep], do_constant_folding=True)
    rnames = [rnames[j] for j in keep]
    refs = [refs[j] for j in keep]
    ref_shapes = [list(r.shape) for r in refs]
    lat_np, ctxp, ctxn = ref_lat.numpy(), ctx_pos.numpy(), ctx_neg.numpy()
    refs_np = [r.numpy() for r in refs]
    noise_np = [z.numpy() for z in step_noise]
    ref_img_np = ref_t.numpy()
    del pipe, unet, cache, refs, zeros
    gc.collect()
    try:
        import shutil
        from huggingface_hub.constants import HF_HUB_CACHE
        for rep in BASI + ["huanngzh/mv-adapter", "ZhengPeng7/BiRefNet"]:
            shutil.rmtree(Path(HF_HUB_CACHE) / ("models--" + rep.replace("/", "--")), ignore_errors=True)
    except Exception:
        pass

    # ---- ONNX Runtime: controlli e riduzione a int8 (in processi a parte per la memoria)
    import onnxruntime as ort
    so = ort.SessionOptions()

    enc = ort.InferenceSession(str(OUT / "vae_encoder_mv.onnx"), so)
    d_enc = float(np.abs(enc.run(None, {"image": ref_img_np})[0] - lat_np).max()); del enc
    log(f"vae_encoder ONNX contro PyTorch: scarto massimo {d_enc:.2e}")
    dec = ort.InferenceSession(str(OUT / "vae_decoder_mv.onnx"), so)

    def decode(xx):
        return [to_img(dec.run(None, {"latent": xx[v:v + 1].astype(np.float32)})[0][0]) for v in range(NV)]

    def quantize(src, dst, wtype, per_channel, ops):
        code = ("import sys\nfrom onnxruntime.quantization import QuantType, quantize_dynamic\n"
                "quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=getattr(QuantType, sys.argv[3]),"
                " per_channel=sys.argv[4]=='1', op_types_to_quantize=sys.argv[5].split(','), use_external_data_format=False)\n")
        r = subprocess.run([sys.executable, "-c", code, str(src), str(dst), wtype, "1" if per_channel else "0", ops])
        return r.returncode == 0 and dst.exists()

    def run_ref(path):
        s = ort.InferenceSession(str(path), so)
        out = s.run(None, {"latent": lat_np, "context": ctxp}); del s
        return out

    def feeds(xx, t, ctx, rr):
        f = {"sample": xx.astype(np.float32), "timestep": np.array([float(t)], np.float32), "context": ctx}
        f.update({n: r for n, r in zip(rnames, rr)})
        return f

    def run_loop(main_path, rr):
        s = ort.InferenceSession(str(main_path), so)
        zz = [np.zeros_like(r) for r in rr]
        xx = noise0.numpy().copy(); d0 = None; t1 = time.time()
        for i, t in enumerate(sc["timesteps"]):
            ec = s.run(None, feeds(xx, t, ctxp, rr))[0]
            eu = s.run(None, feeds(xx, t, ctxn, zz))[0]
            if d0 is None: d0 = max(float(np.abs(ec - eps0_c).max()), float(np.abs(eu - eps0_u).max()))
            xx = sc["a"][i] * xx + sc["b"][i] * (eu + GUIDANCE * (ec - eu)) + sc["c"][i] * noise_np[i]
            log(f"  ONNX passo {i + 1}/{N} ({time.time() - t1:.0f} s)")
        sec = time.time() - t1
        del s
        return xx, d0, sec

    cands = {}
    # ConvInteger con pesi int8 non c'è in ONNX Runtime per CPU: o uint8 su tutto, o int8 per canale solo sui MatMul
    for name, wt, pc, ops in (("uint8", "QUInt8", False, "MatMul,Conv"), ("int8_matmul", "QInt8", True, "MatMul")):
        dm, dr = OUT / f"unet_mv_{name}.onnx", OUT / f"unet_ref_mv_{name}.onnx"
        log(f"riduco i due UNet a {name}… {mem()}")
        if not (quantize(raw / "main" / "unet.onnx", dm, wt, pc, ops) and quantize(raw / "ref" / "unet.onnx", dr, wt, pc, ops)):
            log(f"  {name}: riduzione non riuscita"); continue
        try:
            rr = run_ref(dr)
            d_ref = max(float(np.abs(a - b).max()) for a, b in zip(rr, refs_np))
            xx, d0, sec = run_loop(dm, rr)
        except Exception as e:
            log(f"  {name}: non gira in ONNX Runtime ({type(e).__name__}: {e})")
            dm.unlink(missing_ok=True); dr.unlink(missing_ok=True); continue
        ims = decode(xx)
        d = float(np.mean([np.abs(a - b).mean() for a, b in zip(ims, img_app)]))
        log(f"  {name}: {dm.stat().st_size / 1e6:.0f}+{dr.stat().st_size / 1e6:.0f} MB · rif max {d_ref:.3f} · "
            f"primo passo max {d0:.3f} · immagini media {d:.4f} · {sec:.0f} s per {N} passi")
        save_png(strip(ims), OUT / f"confronto_mv_3_onnx_{name}.png")
        cands[name] = (dm, dr, d, sec)
        if d <= TOL:
            break  # la prima buona basta: ogni prova costa decine di minuti
    if not cands:
        raise RuntimeError("nessuna versione int8 degli UNet gira")
    best = min(cands, key=lambda k: cands[k][2])
    for k, (a, b, _, _) in cands.items():
        if k != best: a.unlink(missing_ok=True); b.unlink(missing_ok=True)
    cands[best][0].rename(OUT / "unet_mv.onnx"); cands[best][1].rename(OUT / "unet_ref_mv.onnx")
    import shutil
    shutil.rmtree(raw, ignore_errors=True)
    final, sec_onnx = cands[best][2], cands[best][3]
    for f in ("unet_mv.onnx", "unet_ref_mv.onnx", "vae_encoder_mv.onnx", "vae_decoder_mv.onnx"):
        if (OUT / f).stat().st_size > 1_990_000_000:
            raise RuntimeError(f"{f} supera i 2 GB: GitHub non lo accetta come file di una Release")

    np.concatenate([ctxp.reshape(-1), ctxn.reshape(-1)]).astype("<f4").tofile(OUT / "mv_testo.bin")
    files = ["unet_mv.onnx", "unet_ref_mv.onnx", "vae_encoder_mv.onnx", "vae_decoder_mv.onnx", "mv_testo.bin"]
    meta = {
        "version": int(time.time()), "model": "huanngzh/mv-adapter (mvadapter_i2mv_sd21)", "base": base,
        "license": "Apache-2.0 (MV-Adapter), CreativeML Open RAIL++-M (Stable Diffusion 2.1)",
        "size": 512, "latent": 64, "views": NV, "azimuth": AZ, "names": NOMI,
        "context_len": int(ctxp.shape[1]), "context_dim": int(ctxp.shape[2]), "guidance": GUIDANCE,
        "fit": 0.9, "background": 0.5, "vae_scaling": sf,
        "ref_inputs": rnames, "ref_shapes": ref_shapes, "default_steps": 20, "schedules": schedules,
        "unet_variant": best, "check_steps": N, "check_diff": final, "check_math": d_math,
        "seconds_torch": round(sec_torch), "seconds_onnx": round(sec_onnx), "cpu": os.cpu_count(),
        "files": {f: (OUT / f).stat().st_size for f in files},
    }
    (OUT / "mv.json").write_text(json.dumps(meta))
    summary = (f"base {base}; passi app/pipeline {d_math:.4f}; UNet {best}; ONNX contro PyTorch {final:.4f}; "
               f"{N} passi in {sec_onnx:.0f} s su {os.cpu_count()} nuclei; {sum(meta['files'].values()) / 1e6:.0f} MB")
    log(summary)
    kind = "warning" if final > TOL else "notice"
    print(f"::{kind} title=Sei viste::" + summary.replace("%", "%25"), flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        tb = traceback.format_exc().strip().splitlines()[-12:]
        print("::error title=Errore sei viste::" + "%0A".join(x.replace("%", "%25") for x in tb), flush=True)
        raise
