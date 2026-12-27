"""scontorna.py foto uscita [foto uscita …]: toglie lo sfondo con rembg (u2net). Gira nell'ambiente di TripoSR, che ce l'ha già."""
import sys

from PIL import Image, ImageOps


def main():
    import rembg
    s = rembg.new_session("u2net")
    for foto, esce in zip(sys.argv[1::2], sys.argv[2::2]):
        im = ImageOps.exif_transpose(Image.open(foto)).convert("RGB")
        im.thumbnail((2048, 2048))
        rembg.remove(im, session=s).convert("RGBA").save(esce)
        print(esce, flush=True)


if __name__ == "__main__":
    main()
