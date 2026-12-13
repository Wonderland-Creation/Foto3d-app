"""
Prova delle sei viste (MV-Adapter, SD2.1, Apache-2.0 — https://github.com/huanngzh/MV-Adapter).

Da UNA immagine genera la stessa figura vista da 6 lati (camere ortografiche, alzo 0):
davanti 0°, davanti-destra 45°, destra 90°, dietro 180°, sinistra 270°, davanti-sinistra 315°.
Sopra e sotto il modello non li fa: è addestrato solo sul giro attorno.

Gira sul processore (niente scheda video) per vedere la qualità VERA del modello originale prima di portarlo
sul telefono. Uso:  python prova_viste.py --mva /percorso/MV-Adapter --img foto.png --out cartella [--passi 30]
"""
import argparse, importlib.abc, importlib.machinery, os, sys, time, types

# Moduli del pacchetto MV-Adapter che servono solo alla texturizzazione (scheda video NVIDIA): finti, non usati qui.
FINTI = ("nvdiffrast", "cvcuda", "open3d", "pymeshlab", "spandrel", "pytorch_lightning")
# triton NON si finge (torch lo cerca e crederebbe di averlo): si finge solo il file di MV-Adapter che lo usa.
FINTI_MODULI = ("mvadapter.utils.mesh_utils.blend",)


class _Finto(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in FINTI or name in FINTI_MODULI:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__ = []
        m.__getattr__ = lambda attr: type(attr, (), {"__init__": lambda *a, **k: None})
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _Finto())

NOMI = ["davanti", "davanti_destra", "destra", "dietro", "sinistra", "davanti_sinistra"]
# Stability ha tolto alcuni repository SD2.1: si prova l'originale e poi le copie identiche della comunità.
BASI = ["stabilityai/stable-diffusion-2-1-base", "sd2-community/stable-diffusion-2-1-base",
        "Manojb/stable-diffusion-2-1-base"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mva", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--testo", default="high quality")
    ap.add_argument("--passi", type=int, default=30)
    ap.add_argument("--guida", type=float, default=3.0)
    ap.add_argument("--seme", type=int, default=42)
    a = ap.parse_args()

    sys.path.insert(0, a.mva)
    import torch
    from PIL import Image, ImageDraw
    torch.set_num_threads(os.cpu_count() or 4)
    scr = importlib.import_module("scripts.inference_i2mv_sd")

    pipe, base = None, None
    for b in BASI:
        try:
            pipe = scr.prepare_pipeline(base_model=b, vae_model=None, unet_model=None, lora_model=None,
                                        adapter_path="huanngzh/mv-adapter", scheduler="ddpm", num_views=6,
                                        device="cpu", dtype=torch.float32)
            base = b
            break
        except Exception as e:  # repository mancante: si passa alla copia successiva
            print(f"[basi] {b}: {type(e).__name__}: {str(e)[:200]}")
    if pipe is None:
        sys.exit("Nessuna copia di SD2.1-base scaricabile")
    print(f"[basi] uso {base}")

    from transformers import AutoModelForImageSegmentation
    from torchvision import transforms
    bir = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).float().eval()
    tr = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    togli_fondo = lambda x: scr.remove_bg(x, bir, tr, "cpu")

    t0 = time.time()
    viste, rif = scr.run_pipeline(pipe, num_views=6, text=a.testo, image=a.img, height=512, width=512,
                                  num_inference_steps=a.passi, guidance_scale=a.guida, seed=a.seme, lora_scale=1.0,
                                  reference_conditioning_scale=1.0,
                                  negative_prompt="watermark, ugly, deformed, noisy, blurry, low contrast",
                                  device="cpu", remove_bg_fn=togli_fondo)
    sec = time.time() - t0

    os.makedirs(a.out, exist_ok=True)
    nome = os.path.splitext(os.path.basename(a.img))[0]
    rif.save(os.path.join(a.out, f"{nome}_0_riferimento.png"))
    for v, n in zip(viste, NOMI):
        v.save(os.path.join(a.out, f"{nome}_{n}.png"))
    # foglio unico: riferimento + 6 viste con il nome sotto
    W = 512
    foglio = Image.new("RGB", (W * 7, W + 40), "white")
    d = ImageDraw.Draw(foglio)
    for i, (im, n) in enumerate([(rif, "riferimento")] + list(zip(viste, NOMI))):
        foglio.paste(im.convert("RGB").resize((W, W)), (i * W, 0))
        d.text((i * W + 10, W + 12), n.replace("_", " "), fill="black")
    foglio.save(os.path.join(a.out, f"{nome}_FOGLIO.png"))
    with open(os.path.join(a.out, f"{nome}_tempo.txt"), "w") as f:
        f.write(f"base {base}, {a.passi} passi, guida {a.guida}, seme {a.seme}: {sec:.0f} s sul processore "
                f"({os.cpu_count()} nuclei)\n")
    print(f"fatto in {sec:.0f} s")


if __name__ == "__main__":
    main()
