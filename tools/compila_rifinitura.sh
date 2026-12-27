#!/usr/bin/env bash
# Compila server/pc/rifinitura.jar dai sorgenti dell'app: va rifatto quando cambiano mesh/*.kt o i file di engine elencati qui.
set -euo pipefail
cd "$(dirname "$0")/.."
S=app/src/main/java/it/nik/foto3d
"${KOTLINC:-kotlinc}" -nowarn -jvm-target 1.8 -include-runtime -d server/pc/rifinitura.jar $S/mesh/*.kt \
  $S/engine/{ShapeGuide,PhotoAlign,NormalAlign,NormalMap,Fidelity,SeedScreen,Thresholds,PhotoMeasure,Nape,HeadPatch,HeadFit,HandParts,FaceWarp,PhotoColor,Mechanical,Likeness}.kt server/rifinitura/*.kt
# con due main (Rifinitura e Officina) kotlinc non scrive quale avviare, e «java -jar» non parte
python3 - <<'P'
import os, zipfile
p = "server/pc/rifinitura.jar"
with zipfile.ZipFile(p) as a, zipfile.ZipFile(p + ".n", "w", zipfile.ZIP_DEFLATED) as b:
    for i in a.infolist():
        d = a.read(i)
        if i.filename == "META-INF/MANIFEST.MF" and b"Main-Class" not in d:
            d = d.rstrip() + b"\r\nMain-Class: RifinituraKt\r\n\r\n"
        b.writestr(i, d)
os.replace(p + ".n", p)
P
