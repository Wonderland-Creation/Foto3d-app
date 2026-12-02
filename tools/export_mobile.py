"""
Converte TripoSR in due modelli ONNX per l'app Android e li verifica.

Uso (sul Mac, dopo setup_mac.sh):
    bash prepara_telefono.sh

Uscita in ~/foto3d/mobile_models/:
    encoder.onnx   immagine 512x512 -> triplane (scene codes)
    decoder.onnx   (scene codes, punti xyz) -> densità + colore
    meta.json      parametri che l'app legge (raggio, soglia, versione)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path.home() / "foto3d"
# sul Mac: ~/foto3d/TripoSR → ~/foto3d/mobile_models; su GitHub i percorsi arrivano dalle variabili d'ambiente
TRIPO = Path(os.environ.get("FOTO3D_TRIPO", ROOT / "TripoSR"))
OUT = Path(os.environ.get("FOTO3D_OUT", ROOT / "mobile_models"))
sys.path.insert(0, str(TRIPO))

from einops import rearrange  # noqa: E402
from tsr.system import TSR  # noqa: E402


def log(msg):
    print(f"[export] {msg}", flush=True)


class Encoder(torch.nn.Module):
    """Stessi passaggi di TSR.forward, senza la parte PIL non tracciabile."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image):  # (1, 512, 512, 3) float 0..1, sfondo grigio 0.5
        rgb_cond = image[:, None]  # B Nv H W C
        img_tokens = self.m.image_tokenizer(rearrange(rgb_cond, "B Nv H W C -> B Nv C H W", Nv=1))
        img_tokens = rearrange(img_tokens, "B Nv C Nt -> B (Nv Nt) C", Nv=1)
        tokens = self.m.tokenizer(1)
        tokens = self.m.backbone(tokens, encoder_hidden_states=img_tokens)
        return self.m.post_processor(self.m.tokenizer.detokenize(tokens))


class Decoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, scene_codes, positions):  # (1,3,C,H,W), (N,3) in [-r, r]
        out = self.m.renderer.query_triplane(self.m.decoder, positions, scene_codes[0])
        return out["density_act"], out["color"]


def test_image():
    from PIL import Image
    ex = TRIPO / "examples"
    for name in ("chair.png", "hamburger.png", "unicorn.png"):
        if (ex / name).exists():
            return Image.open(ex / name)
    files = sorted(ex.glob("*.png"))
    return Image.open(files[0]) if files else None


def prep(img):
    """Stesso pre-processing di run.py (immagine di esempio già scontornata)."""
    from tsr.utils import resize_foreground
    img = img.convert("RGBA")
    img = resize_foreground(img, 0.85)
    a = np.asarray(img).astype(np.float32) / 255.0
    rgb = a[:, :, :3] * a[:, :, 3:4] + (1 - a[:, :, 3:4]) * 0.5
    from PIL import Image
    rgb = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).resize((512, 512), Image.BICUBIC))
    return rgb.astype(np.float32) / 255.0


def freeze_pos_encoding(model):
    """Il ViT di TripoSR ridimensiona le posizioni con interpolate(bicubic, scale_factor), che il tracciamento ONNX
    non sa esportare. L'immagine è sempre 512×512, quindi il risultato è sempre lo stesso: lo calcolo una volta
    in modo normale e da lì in poi lo uso come costante. Restituisce la funzione che «congela»."""
    cache, mods = {}, []
    for m in model.modules():
        if hasattr(m, "interpolate_pos_encoding") and callable(m.interpolate_pos_encoding):
            orig = m.interpolate_pos_encoding

            def rec(*a, _orig=orig, _m=m, **k):
                out = _orig(*a, **k)
                cache[id(_m)] = out.detach().clone()
                return out
            m.interpolate_pos_encoding = rec
            mods.append(m)

    def freeze():
        for m in mods:
            if id(m) in cache:
                const = cache[id(m)]
                m.interpolate_pos_encoding = lambda *a, _c=const, **k: _c
        log(f"posizioni del ViT fissate per 512×512 ({len(cache)} moduli)")
    return freeze


def main():
    OUT.mkdir(exist_ok=True)
    log("carico TripoSR (pesi dalla cache di Hugging Face)…")
    model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(0)
    model.eval()
    radius = float(model.renderer.cfg.radius)

    freeze = freeze_pos_encoding(model)
    enc, dec = Encoder(model).eval(), Decoder(model).eval()
    img = test_image()
    x = torch.from_numpy(prep(img))[None] if img is not None else torch.rand(1, 512, 512, 3)

    with torch.no_grad():
        codes = enc(x)
        log(f"scene codes: {tuple(codes.shape)}")
        # controllo: il wrapper deve dare gli stessi codici di TSR.forward
        if img is not None:
            from PIL import Image
            ref = model([Image.fromarray((x[0].numpy() * 255).astype(np.uint8))], device="cpu")
            diff = (ref - codes).abs().max().item()
            log(f"differenza col modello originale: {diff:.2e}")
            if diff > 5e-2:
                log("ATTENZIONE: differenza alta, il wrapper non coincide col modello originale.")
        pts = (torch.rand(4096, 3) * 2 - 1) * radius
        dens, col = dec(codes, pts)
        freeze()
        codes2 = enc(x)
        log(f"stesso risultato con le posizioni fissate: diff {(codes2 - codes).abs().max().item():.2e}")
        log(f"decoder ok: densità {tuple(dens.shape)}, colore {tuple(col.shape)}")

    log("esporto encoder.onnx (qualche minuto)…")
    torch.onnx.export(enc, (x,), str(OUT / "encoder.onnx"), opset_version=17, dynamo=False,
                      input_names=["image"], output_names=["scene_codes"], do_constant_folding=True)
    log("esporto decoder.onnx…")
    torch.onnx.export(dec, (codes, pts), str(OUT / "decoder.onnx"), opset_version=17, dynamo=False,
                      input_names=["scene_codes", "positions"], output_names=["density", "color"],
                      dynamic_axes={"positions": {0: "n"}, "density": {0: "n"}, "color": {0: "n"}},
                      do_constant_folding=True)

    log("verifico con ONNX Runtime…")
    import onnxruntime as ort
    se = ort.InferenceSession(str(OUT / "encoder.onnx"), providers=["CPUExecutionProvider"])
    sd = ort.InferenceSession(str(OUT / "decoder.onnx"), providers=["CPUExecutionProvider"])
    c_onnx = se.run(None, {"image": x.numpy()})[0]
    d_onnx = sd.run(None, {"scene_codes": c_onnx, "positions": pts.numpy()})[0]
    log(f"encoder: diff {np.abs(c_onnx - codes.numpy()).max():.2e} | "
        f"decoder: diff {np.abs(d_onnx - dens.numpy()).max():.2e} (su densità fino a ~{dens.max().item():.0f})")

    meta = {
        "version": int(time.time()),
        "model": "TripoSR",
        "image_size": 512,
        "foreground_ratio": 0.85,
        "radius": radius,
        "threshold": 25.0,
        "up": "PZ",
        "scene_codes_shape": list(codes.shape),
        "files": {f: (OUT / f).stat().st_size for f in ("encoder.onnx", "decoder.onnx")},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"fatto: {OUT}  (encoder {meta['files']['encoder.onnx'] / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
