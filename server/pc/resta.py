"""Tiene un motore TripoSR/TripoSG acceso fra un lavoro e l'altro: librerie e pesi si caricano una volta sola.

python resta.py motore_tripoXX.py — poi una riga JSON per lavoro: {"argv": [...], "env": {...}}; alla fine stampa «@FINE codice».
Fra un lavoro e l'altro i modelli stanno in RAM: la scheda video resta libera come prima.
"""
import gc
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

PRONTI = {}


def ricorda(classe):
    vera = classe.from_pretrained  # già legata alla classe

    def carica(cls, *a, **k):
        chiave = (cls.__name__, str(a), str(sorted(k.items())))
        if chiave in PRONTI:
            return PRONTI[chiave]
        m = vera(*a, **k)
        if "float32" in str(k.get("torch_dtype")) and k.get("subfolder") == "transformer":
            return m  # la via a blocchi lo modifica: non si riusa
        PRONTI[chiave] = m
        return m

    classe.from_pretrained = classmethod(carica)


def in_ram():
    """Modelli fuori dalla scheda video."""
    for m in PRONTI.values():
        try:
            m.to("cpu")
        except Exception:
            traceback.print_exc()
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepara(script: Path):
    sys.path.insert(0, str(script.parent))
    sys.path.insert(0, os.getcwd())
    spec = importlib.util.spec_from_file_location("motore", script)
    motore = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(motore)
    if script.stem == "motore_triposg":
        from transformers import Dinov2Model
        from triposg.models.autoencoders import TripoSGVAEModel
        from triposg.models.transformers import TripoSGDiTModel
        for c in (Dinov2Model, TripoSGDiTModel, TripoSGVAEModel):
            ricorda(c)
        vera = motore.libera

        def libera():   # fra una fase e l'altra la scheda si svuota, come quando i modelli si buttavano
            in_ram()
            vera()

        motore.libera = libera
    else:
        from tsr.system import TSR
        ricorda(TSR)
    return motore


def main():
    script = Path(sys.argv[1]).resolve()
    motore = None
    for riga in sys.stdin:
        lavoro = json.loads(riga)
        codice = 0
        try:
            os.environ.clear()
            os.environ.update(lavoro["env"])
            if motore is None:
                motore = prepara(script)
            sys.argv = [str(script)] + lavoro["argv"]
            motore.main()
        except SystemExit as e:
            codice = e.code if isinstance(e.code, int) else 1
        except BaseException:
            traceback.print_exc()
            codice = 1
        chiudi = codice != 0      # dopo un errore si riparte puliti
        if not chiudi:
            try:
                in_ram()
            except Exception:
                traceback.print_exc()
                chiudi = True
        sys.stderr.flush()
        print(f"\n@FINE {codice}", flush=True)
        if chiudi:
            sys.exit(codice)


if __name__ == "__main__":
    main()
