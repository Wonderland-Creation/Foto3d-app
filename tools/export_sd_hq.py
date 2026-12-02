"""Decoder «di qualità» per il generatore di immagini del telefono.

SDXS usa un decoder minuscolo (TAESD): velocissimo ma impasta i dettagli fini. Il decoder completo di
Stable Diffusion (sd-vae-ft-mse, licenza MIT) legge gli stessi latenti e restituisce immagini più nitide:
occhi, scritte, texture. Questo script lo converte in ONNX e verifica che dia lo stesso risultato di PyTorch.
Lo lancia GitHub (workflow, job «immagini_hq»).

Uscita (FOTO3D_SD_OUT, default sd_hq/):
    vae_decoder_hq.onnx   latente / 0.18215 -> immagine 512×512
    hq.json               {"file", "vae_scaling", "size", "check_diff"}
    confronto_tiny.png, confronto_hq.png   la stessa immagine con i due decoder
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
REPO = os.environ.get("FOTO3D_SD_REPO", "IDKiro/sdxs-512-dreamshaper")
VAE = os.environ.get("FOTO3D_SD_VAE", "stabilityai/sd-vae-ft-mse")
OUT = Path(os.environ.get("FOTO3D_SD_OUT", "sd_hq"))


def log(m):
    print(f"[hq] {m}", flush=True)


def to_png(img, path):
    from PIL import Image
    a = np.clip(img.transpose(1, 2, 0) / 2 + 0.5, 0, 1)
    Image.fromarray((a * 255).round().astype(np.uint8)).save(path)
    return a


def main():
    from diffusers import AutoencoderKL, StableDiffusionPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"carico {REPO} e il decoder {VAE}…")
    pipe = StableDiffusionPipeline.from_pretrained(REPO, torch_dtype=torch.float32, safety_checker=None)
    pipe.set_progress_bar_config(disable=True)
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float32).eval()
    scaling = float(vae.config.scaling_factor)

    # latenti veri di SDXS (stesso spazio che il decoder completo sa leggere)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        lat = pipe("a cute turtle figurine with a small red hat, plain white background, 3d render",
                   num_inference_steps=1, guidance_scale=0, generator=g, output_type="latent").images
        tiny = pipe.vae.decode(lat / pipe.vae.config.scaling_factor).sample[0].numpy()
        ref = vae.decode(lat / scaling).sample[0].numpy()
    to_png(tiny, OUT / "confronto_tiny.png")
    ref_img = to_png(ref, OUT / "confronto_hq.png")

    class VD(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, latent): return s.m.decode(latent).sample

    log("esporto vae_decoder_hq…")
    with torch.no_grad():
        torch.onnx.export(VD(vae), (lat / scaling,), str(OUT / "vae_decoder_hq.onnx"), opset_version=17, dynamo=False,
                          input_names=["latent"], output_names=["image"], do_constant_folding=True)

    import onnxruntime as ort
    out = ort.InferenceSession(str(OUT / "vae_decoder_hq.onnx")).run(None, {"latent": (lat / scaling).numpy().astype(np.float32)})[0][0]
    diff = float(np.abs(np.clip(out.transpose(1, 2, 0) / 2 + 0.5, 0, 1) - ref_img).mean())
    sharp_tiny = float(np.abs(np.diff(tiny, axis=2)).mean())
    sharp_hq = float(np.abs(np.diff(ref, axis=2)).mean())
    log(f"ONNX contro PyTorch: differenza {diff:.5f} · nitidezza tiny {sharp_tiny:.4f} → hq {sharp_hq:.4f}")
    size = (OUT / "vae_decoder_hq.onnx").stat().st_size
    (OUT / "hq.json").write_text(json.dumps({"file": "vae_decoder_hq.onnx", "vae_scaling": scaling, "size": size,
                                             "check_diff": diff, "vae": VAE}))
    summary = f"decoder di qualità: {size / 1e6:.0f} MB, differenza ONNX {diff:.5f}, nitidezza {sharp_tiny:.4f} → {sharp_hq:.4f}"
    if diff > 0.01:
        print("::error title=Decoder di qualità diverso::" + summary, flush=True)
        sys.exit(1)
    print("::notice title=Decoder di qualità verificato::" + summary, flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        tb = traceback.format_exc().strip().splitlines()[-12:]
        print("::error title=Errore decoder di qualità::" + "%0A".join(x.replace("%", "%25") for x in tb), flush=True)
        raise
