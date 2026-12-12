"""Banco di prova Foto3D — 3) riepilogo: unisce i risultati degli oggetti, fa la tabella e la confronta col giro
precedente (se c'è). Scrive risultati.json e riepilogo.md; la tabella va anche nel riepilogo del giro su GitHub.

Uso: python riepilogo.py <cartella con risultati_*.json> <uscita> [risultati.json del giro precedente]
"""
import json
import sys
from pathlib import Path

KEYS = [("chamfer", "Chamfer ↓", 3), ("f05", "F 0,5% ↑", 1), ("f1", "F 1% ↑", 1), ("f2", "F 2% ↑", 1),
        ("normali", "Normali ↑", 3), ("secondi_motore", "Secondi", 0)]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main(src: Path, out: Path, prev_path: Path | None):
    allr = {}
    for f in sorted(src.rglob("risultati_*.json")):
        allr.update(json.loads(f.read_text()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "risultati.json").write_text(json.dumps(allr, indent=1))
    prev = json.loads(prev_path.read_text()) if prev_path and prev_path.exists() else {}

    confs = []
    for o in allr.values():
        for c in o:
            if c not in confs:
                confs.append(c)
    L = ["## Banco di prova TripoSG", "",
         "Media sugli oggetti presenti in tutte le configurazioni (stesso seme, stessa foto). ↓ = più basso è meglio.", ""]
    common = [o for o, r in allr.items() if all(c in r for c in confs)]
    L.append("| Configurazione | " + " | ".join(k[1] for k in KEYS) + " |")
    L.append("|---|" + "---|" * len(KEYS))
    for c in confs:
        row = [c]
        for k, _, nd in KEYS:
            v = mean([allr[o][c][k] for o in common])
            pv = [prev[o][c][k] for o in common if o in prev and c in prev[o] and k in prev[o][c]]
            cell = f"{v:.{nd}f}"
            if len(pv) == len(common) and pv and k != "secondi_motore":
                d = v - mean(pv)
                cell += f" ({d:+.{nd}f})"
            row.append(cell)
        L.append("| " + " | ".join(row) + " |")
    L += ["", f"Oggetti: {', '.join(common)}", "", "### Per oggetto", ""]
    L.append("| Oggetto | Configurazione | Chamfer ↓ | F 0,5% ↑ | F 1% ↑ | Normali ↑ |")
    L.append("|---|---|---|---|---|---|")
    for o, r in allr.items():
        for c, m in r.items():
            L.append(f"| {o} | {c} | {m['chamfer']:.3f} | {m['f05']:.1f} | {m['f1']:.1f} | {m['normali']:.3f} |")
    md = "\n".join(L) + "\n"
    (out / "riepilogo.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
