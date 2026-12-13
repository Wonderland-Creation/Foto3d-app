"""Moduli finti per importare MV-Adapter senza le parti di texturizzazione (scheda video NVIDIA)."""
import importlib.abc, importlib.machinery, sys, types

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
