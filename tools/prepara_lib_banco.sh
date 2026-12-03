#!/usr/bin/env bash
# Librerie del Banco 2D dentro l'app, così funziona tutto anche senza internet:
#  three.js (vista 3D), Clipper (unisci/sottrai nel 2D), replicad + OpenCascade (motore CAD dello spazio 3D).
# Versioni fissate: sono le stesse che la pagina usa dal CDN quando gira fuori dall'app.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/app/src/main/assets/lib"
TMP="$(mktemp -d)"
cd "$TMP"
npm init -y >/dev/null
npm install --no-audit --no-fund three@0.160.0 clipper-lib@6.4.2 replicad@0.23.1 replicad-opencascadejs@0.23.0 esbuild@0.24.0 >/dev/null
rm -rf "$OUT"
mkdir -p "$OUT/three/build" "$OUT/clipper" "$OUT/replicad"
cp node_modules/three/build/three.module.js "$OUT/three/build/"
cp node_modules/clipper-lib/clipper.js "$OUT/clipper/"
# replicad in un solo file (dentro anche opentype.js e flatbush), niente richieste esterne
# opentype.js chiede «fs» solo quando gira in Node: nel telefono non serve, si sostituisce con un modulo vuoto
echo 'module.exports = {};' > vuoto.cjs
npx esbuild node_modules/replicad/dist/replicad.js --bundle --format=esm --platform=browser --minify \
  --alias:fs=./vuoto.cjs --alias:path=./vuoto.cjs --outfile="$OUT/replicad/replicad.js" --log-level=warning
cp node_modules/replicad-opencascadejs/src/replicad_single.js node_modules/replicad-opencascadejs/src/replicad_single.wasm "$OUT/replicad/"
# licenze delle librerie incluse
for p in three clipper-lib replicad replicad-opencascadejs; do
  f=$(ls node_modules/$p/LICENSE* 2>/dev/null | head -1 || true); [ -n "$f" ] && cp "$f" "$OUT/LICENSE-$p.txt" || true
done
du -sh "$OUT"/*
