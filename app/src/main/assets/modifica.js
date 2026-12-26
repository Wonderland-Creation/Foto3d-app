/* Foto3D · strumenti di modifica del visore 3D (offline, solo JavaScript).
   Funzioni pure sulla geometria (three.js BufferGeometry): si provano anche fuori dal telefono.
   - unire le parti di un file (OBJ, GLB, FBX…) in un pezzo solo, con i colori e le texture riportati sui vertici
   - applicare scala / rotazione / specchio (con il verso dei triangoli corretto)
   - tagliare con un piano chiudendo il taglio, togliere frammenti, chiudere buchi, invertire le facce
   - unire / sottrarre / intersecare con un'altra forma (three-bvh-csg, caricato solo quando serve)
   - scrivere STL, 3MF, OBJ, PLY, OFF, AMF, WRL (unità a scelta, colori in sRGB come vogliono gli altri programmi) */
import * as THREE from 'three';

/* ====================================================================== utilità */
const lin2srgb = c => c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
const srgb2lin = c => c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
const byte = c => Math.max(0, Math.min(255, Math.round(lin2srgb(Math.max(0, Math.min(1, c))) * 255)));

export function triCount(g) { return g.index ? g.index.count / 3 : g.attributes.position.count / 3 }

/** Saldatura: vertici nella stessa posizione → uno solo; via i triangoli degeneri. Torna geometria indicizzata (Uint32). */
export function weld(g, tol = 1e-6) {
  const p = g.attributes.position.array, c = g.attributes.color ? g.attributes.color.array : null;
  const cs = g.attributes.color ? g.attributes.color.itemSize : 3;
  const n = g.attributes.position.count, src = g.index ? g.index.array : null;
  const box = new THREE.Box3().setFromBufferAttribute(g.attributes.position);
  const q = 1 / ((box.getSize(new THREE.Vector3()).length() || 1) * tol);
  // tabella a indirizzamento aperto sulle coordinate arrotondate: stesso risultato di una Map con chiavi di testo, molto più veloce
  let size = 1024; while (size < n * 2) size *= 2;
  const tab = new Int32Array(size).fill(-1), K = new Float64Array(n * 3), remap = new Int32Array(n);
  const P = new Float32Array(n * 3), C = c ? new Float32Array(n * 3) : null;
  let nv = 0;
  for (let i = 0; i < n; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2], a = Math.round(x * q), b = Math.round(y * q), d = Math.round(z * q);
    let h = Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(d, 83492791); h = Math.imul(h ^ h >>> 15, 0x2c1b3c6d); h = (h ^ h >>> 13) & size - 1;
    let v; while ((v = tab[h]) >= 0 && !(K[v * 3] === a && K[v * 3 + 1] === b && K[v * 3 + 2] === d)) h = h + 1 & size - 1;
    if (v < 0) {
      v = nv++; tab[h] = v; K[v * 3] = a; K[v * 3 + 1] = b; K[v * 3 + 2] = d; P[v * 3] = x; P[v * 3 + 1] = y; P[v * 3 + 2] = z;
      if (c) { C[v * 3] = c[i * cs]; C[v * 3 + 1] = c[i * cs + 1]; C[v * 3 + 2] = c[i * cs + 2] }
    }
    remap[i] = v;
  }
  const nt = src ? src.length / 3 : n / 3;
  const idx = new Uint32Array(nt * 3); let w = 0;
  for (let t = 0; t < nt; t++) {
    const a = remap[src ? src[t * 3] : t * 3], b = remap[src ? src[t * 3 + 1] : t * 3 + 1], d = remap[src ? src[t * 3 + 2] : t * 3 + 2];
    if (a === b || b === d || a === d) continue;
    idx[w++] = a; idx[w++] = b; idx[w++] = d;
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(P.slice(0, nv * 3), 3));
  if (C) out.setAttribute('color', new THREE.BufferAttribute(C.slice(0, nv * 3), 3));
  out.setIndex(new THREE.BufferAttribute(idx.slice(0, w), 1));
  return out;
}

/** Copia leggera per la cronologia (annulla / ripeti). */
export function snapshot(g) {
  const s = {pos: g.attributes.position.array.slice(), idx: g.index ? g.index.array.slice() : null,
    col: g.attributes.color ? g.attributes.color.array.slice() : null};
  s.bytes = s.pos.byteLength + (s.idx ? s.idx.byteLength : 0) + (s.col ? s.col.byteLength : 0);
  return s;
}
export function restore(s) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(s.pos.slice(), 3));
  if (s.col) g.setAttribute('color', new THREE.BufferAttribute(s.col.slice(), 3));
  if (s.idx) g.setIndex(new THREE.BufferAttribute(s.idx.slice(), 1));
  return g;
}

/**
 * Geometria per la vista: normali «spezzate» sugli spigoli vivi (oltre angle) e morbide altrove, come fanno i CAD.
 * Dalla mesh saldata (indicizzata) a una non indicizzata. I vertici condivisi restano nella geometria di lavoro.
 */
export function creased(g, angle = Math.PI * 35 / 180) {
  const P = g.attributes.position.array, I = g.index.array, C = g.attributes.color ? g.attributes.color.array : null;
  const nv = P.length / 3, nt = I.length / 3, cos = Math.cos(angle);
  const fw = new Float32Array(nt * 3), fn = new Float32Array(nt * 3);   // normale pesata (area) e unitaria
  for (let t = 0; t < nt; t++) {
    const a = I[t * 3] * 3, b = I[t * 3 + 1] * 3, c = I[t * 3 + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], wx = P[c] - P[a], wy = P[c + 1] - P[a + 1], wz = P[c + 2] - P[a + 2];
    const x = uy * wz - uz * wy, y = uz * wx - ux * wz, z = ux * wy - uy * wx, l = Math.hypot(x, y, z) || 1;
    fw[t * 3] = x; fw[t * 3 + 1] = y; fw[t * 3 + 2] = z; fn[t * 3] = x / l; fn[t * 3 + 1] = y / l; fn[t * 3 + 2] = z / l;
  }
  const start = new Int32Array(nv + 1);
  for (let i = 0; i < I.length; i++) start[I[i] + 1]++;
  for (let v = 0; v < nv; v++) start[v + 1] += start[v];
  const vf = new Int32Array(I.length), fill = start.slice(0, nv);
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) vf[fill[I[t * 3 + k]]++] = t;
  const pos = new Float32Array(nt * 9), nrm = new Float32Array(nt * 9), col = C ? new Float32Array(nt * 9) : null;
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) {
    const v = I[t * 3 + k], o = (t * 3 + k) * 3;
    pos[o] = P[v * 3]; pos[o + 1] = P[v * 3 + 1]; pos[o + 2] = P[v * 3 + 2];
    if (col) { col[o] = C[v * 3]; col[o + 1] = C[v * 3 + 1]; col[o + 2] = C[v * 3 + 2] }
    let x = 0, y = 0, z = 0;
    for (let q = start[v]; q < start[v + 1]; q++) {
      const f = vf[q];
      if (fn[f * 3] * fn[t * 3] + fn[f * 3 + 1] * fn[t * 3 + 1] + fn[f * 3 + 2] * fn[t * 3 + 2] < cos) continue;
      x += fw[f * 3]; y += fw[f * 3 + 1]; z += fw[f * 3 + 2];
    }
    const l = Math.hypot(x, y, z) || 1;
    nrm[o] = x / l; nrm[o + 1] = y / l; nrm[o + 2] = z / l;
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  if (col) out.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return out;
}

/* ====================================================================== unire le parti */
const PLAIN = new Set();
/** Il materiale grigio del visore (e simili) non porta colore. */
export function markPlain(m) { PLAIN.add(m) }

function matColorInfo(m) {
  if (!m || PLAIN.has(m)) return null;
  const hasMap = !!(m.map && m.map.image);
  const col = m.color ? m.color : null;
  const white = !col || (Math.abs(col.r - 1) < 1e-3 && Math.abs(col.g - 1) < 1e-3 && Math.abs(col.b - 1) < 1e-3);
  if (!hasMap && white && !m.vertexColors) return null;
  return {col, map: hasMap ? m.map : null};
}

/**
 * Tutte le mesh sotto root in una geometria sola, nelle coordinate date da M · matrixWorld della mesh.
 * I colori (colore del materiale × texture × colori dei vertici) finiscono sui vertici, in lineare come in three.js.
 * opts.sampleTex(texture, uv) → [r, g, b] in sRGB 0..1 (senza: conta solo il colore del materiale);
 * opts.matOf(mesh) / opts.geoOf(mesh): materiale e geometria da usare (il visore può mostrare il grigio o la vista leggera).
 * Torna {geo (non saldata), colored, parts, textured}.
 */
export function flatten(root, M = new THREE.Matrix4(), opts = {}) {
  const sampleTex = opts.sampleTex || null, matOf = opts.matOf || (o => o.material), geoOf = opts.geoOf || (o => o.geometry);
  root.updateMatrixWorld(true);
  const meshes = [];
  root.traverse(o => { if (o.isMesh && geoOf(o) && geoOf(o).attributes.position && o.visible !== false && !o.userData.scMask) meshes.push(o) });
  if (!meshes.length) throw new Error('nel file non c\'è una superficie (solo punti o linee)');
  let colored = false, textured = false, total = 0;
  for (const o of meshes) {
    const g = geoOf(o);
    total += g.index ? g.index.count : g.attributes.position.count;
    const mats = [].concat(matOf(o));
    if (g.attributes.color && mats.some(m => m && m.vertexColors)) colored = true;
    for (const m of mats) { const i = matColorInfo(m); if (i) { colored = true; if (i.map) textured = true } }
  }
  const pos = new Float32Array(total * 3), col = colored ? new Float32Array(total * 3) : null;
  const v = new THREE.Vector3(), uv = new THREE.Vector2(), mw = new THREE.Matrix4();
  let w = 0;
  for (const o of meshes) {
    const g = geoOf(o), p = g.attributes.position, ix = g.index, cA = g.attributes.color, uvA = g.attributes.uv;
    mw.multiplyMatrices(M, o.matrixWorld);
    const flip = mw.determinant() < 0;
    const mats = [].concat(matOf(o));
    const groups = g.groups && g.groups.length && mats.length > 1 ? g.groups
      : [{start: 0, count: ix ? ix.count : p.count, materialIndex: 0}];
    for (const gr of groups) {
      const m = mats[gr.materialIndex] || mats[0];
      const info = colored ? matColorInfo(m) : null;
      const useVC = cA && m && m.vertexColors;
      const end = Math.min(gr.start + gr.count, ix ? ix.count : p.count);
      for (let i = gr.start; i + 2 < end; i += 3) {
        for (let k = 0; k < 3; k++) {
          const kk = flip ? (k === 0 ? 0 : 3 - k) : k;   // specchiato: si gira il triangolo
          const vi = ix ? ix.getX(i + kk) : i + kk;
          v.fromBufferAttribute(p, vi).applyMatrix4(mw);
          pos[w * 3] = v.x; pos[w * 3 + 1] = v.y; pos[w * 3 + 2] = v.z;
          if (col) {
            let r = 1, gg = 1, b = 1;
            if (info) {
              if (info.col) { r = info.col.r; gg = info.col.g; b = info.col.b }
              if (info.map && uvA && sampleTex) {
                uv.fromBufferAttribute(uvA, vi);
                const s = sampleTex(info.map, uv);
                if (s) { r *= srgb2lin(s[0]); gg *= srgb2lin(s[1]); b *= srgb2lin(s[2]) }
              }
            } else if (!useVC) { r = gg = b = 0.75 }   // parte senza colore in un file colorato: grigio chiaro
            if (useVC) { r *= cA.getX(vi); gg *= cA.getY(vi); b *= cA.getZ(vi) }
            col[w * 3] = r; col[w * 3 + 1] = gg; col[w * 3 + 2] = b;
          }
          w++;
        }
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos.slice(0, w * 3), 3));
  if (col) geo.setAttribute('color', new THREE.BufferAttribute(col.slice(0, w * 3), 3));
  return {geo, colored, textured, parts: meshes.length};
}

/* ====================================================================== trasformazioni */
/** Applica la matrice ai vertici; se specchia gira i triangoli (le facce restano verso l'esterno). */
export function bake(g, m) {
  g.applyMatrix4(m);
  if (m.determinant() < 0) {
    if (g.index) { const a = g.index.array; for (let i = 0; i < a.length; i += 3) { const t = a[i + 1]; a[i + 1] = a[i + 2]; a[i + 2] = t } g.index.needsUpdate = true }
    else flipNonIndexed(g);
  }
  g.deleteAttribute('normal');
  g.computeBoundingBox(); g.computeBoundingSphere();
  return g;
}
function flipNonIndexed(g) {
  for (const name of Object.keys(g.attributes)) {
    const a = g.attributes[name], s = a.itemSize, arr = a.array;
    for (let t = 0; t < a.count; t += 3) for (let k = 0; k < s; k++) { const x = arr[(t + 1) * s + k]; arr[(t + 1) * s + k] = arr[(t + 2) * s + k]; arr[(t + 2) * s + k] = x }
    a.needsUpdate = true;
  }
}
/** Gira tutte le facce (modelli «rovesciati» che lo slicer vede al contrario). */
export function flipFaces(g) {
  if (g.index) { const a = g.index.array; for (let i = 0; i < a.length; i += 3) { const t = a[i + 1]; a[i + 1] = a[i + 2]; a[i + 2] = t } g.index.needsUpdate = true }
  else flipNonIndexed(g);
  g.deleteAttribute('normal');
  return g;
}

/* ====================================================================== pezzi staccati */
/** Componenti connesse (geometria saldata). Torna l'etichetta per triangolo e i conteggi. */
export function components(g) {
  const idx = g.index.array, nv = g.attributes.position.count, nt = idx.length / 3;
  const par = new Int32Array(nv); for (let i = 0; i < nv; i++) par[i] = i;
  const find = x => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x] } return x };
  for (let t = 0; t < nt; t++) {
    const a = find(idx[t * 3]), b = find(idx[t * 3 + 1]), c = find(idx[t * 3 + 2]);
    if (a !== b) par[a] = b; const b2 = find(b); if (find(c) !== b2) par[find(c)] = b2;
  }
  const lab = new Map(), triLab = new Int32Array(nt), counts = [];
  for (let t = 0; t < nt; t++) {
    const r = find(idx[t * 3]);
    let l = lab.get(r); if (l === undefined) { l = counts.length; lab.set(r, l); counts.push(0) }
    triLab[t] = l; counts[l]++;
  }
  return {triLab, counts};
}
/** Toglie i pezzi con meno di minFrac dei triangoli del pezzo più grande. Torna {geo, removed}. */
export function removeIslands(g, minFrac = 0.02) {
  const {triLab, counts} = components(g);
  const max = Math.max(...counts), keep = counts.map(c => c >= max * minFrac);
  const idx = g.index.array, out = []; let removed = 0;
  for (let t = 0; t < triLab.length; t++) if (keep[triLab[t]]) out.push(idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]);
  removed = keep.filter(k => !k).length;
  const o = g.clone(); o.setIndex(new THREE.BufferAttribute(Uint32Array.from(out), 1));
  return {geo: compact(o), removed, parts: counts.length};
}
/** Via i vertici non usati. */
export function compact(g) {
  const idx = g.index.array, nv = g.attributes.position.count, map = new Int32Array(nv).fill(-1);
  let n = 0; for (let i = 0; i < idx.length; i++) if (map[idx[i]] < 0) map[idx[i]] = n++;
  const out = new THREE.BufferGeometry();
  for (const name of ['position', 'color']) {
    const a = g.attributes[name]; if (!a) continue;
    const s = a.itemSize, src = a.array, dst = new Float32Array(n * s);
    for (let v = 0; v < nv; v++) if (map[v] >= 0) for (let k = 0; k < s; k++) dst[map[v] * s + k] = src[v * s + k];
    out.setAttribute(name, new THREE.BufferAttribute(dst, s));
  }
  const ni = new Uint32Array(idx.length); for (let i = 0; i < idx.length; i++) ni[i] = map[idx[i]];
  out.setIndex(new THREE.BufferAttribute(ni, 1));
  return out;
}

/* ====================================================================== controllo e buchi */
/** Bordi aperti (lati usati da un solo triangolo) e lati «non manifold» (più di due triangoli). */
export function edgeCheck(g) {
  const idx = g.index.array, nv = g.attributes.position.count, cnt = new Map();
  for (let i = 0; i < idx.length; i += 3) for (let k = 0; k < 3; k++) {
    const a = idx[i + k], b = idx[i + (k + 1) % 3], key = a < b ? a * nv + b : b * nv + a;
    cnt.set(key, (cnt.get(key) || 0) + 1);
  }
  let open = 0, nonManifold = 0;
  for (const c of cnt.values()) { if (c === 1) open++; else if (c > 2) nonManifold++ }
  return {open, nonManifold, closed: open === 0 && nonManifold === 0};
}

/** Anelli di bordo, ognuno nel verso dei lati dei triangoli esistenti. */
function boundaryLoops(g) {
  const idx = g.index.array, nv = g.attributes.position.count, half = new Map();
  for (let i = 0; i < idx.length; i += 3) for (let k = 0; k < 3; k++) {
    const a = idx[i + k], b = idx[i + (k + 1) % 3];
    half.set(a * nv + b, 1);
  }
  const next = new Map();   // lato di bordo a→b (non ha il gemello b→a)
  for (const key of half.keys()) {
    const a = Math.floor(key / nv), b = key - a * nv;
    if (!half.has(b * nv + a)) { if (!next.has(a)) next.set(a, []); next.get(a).push(b) }
  }
  const loops = [];
  for (const start of [...next.keys()]) {
    while (next.has(start) && next.get(start).length) {
      const loop = [start]; let cur = next.get(start).pop(); let guard = 0;
      while (cur !== start && guard++ < 1e7) {
        loop.push(cur);
        const nx = next.get(cur);
        if (!nx || !nx.length) { loop.length = 0; break }
        cur = nx.pop();
      }
      if (!next.get(start).length) next.delete(start);
      if (loop.length >= 3) loops.push(loop);
    }
  }
  return loops;
}

/** Triangola un anello di punti 3D (quasi piano) sul suo piano medio. Torna terne di indici locali. */
function triangulateLoop(pts, wantNormal) {
  const n = new THREE.Vector3();
  for (let i = 0; i < pts.length; i++) {   // normale di Newell
    const a = pts[i], b = pts[(i + 1) % pts.length];
    n.x += (a.y - b.y) * (a.z + b.z); n.y += (a.z - b.z) * (a.x + b.x); n.z += (a.x - b.x) * (a.y + b.y);
  }
  if (n.lengthSq() < 1e-30) return [];
  n.normalize();
  const u = new THREE.Vector3(1, 0, 0); if (Math.abs(n.x) > 0.9) u.set(0, 1, 0);
  u.sub(n.clone().multiplyScalar(u.dot(n))).normalize();
  const vv = new THREE.Vector3().crossVectors(n, u);
  const p2 = pts.map(p => new THREE.Vector2(p.dot(u), p.dot(vv)));
  let faces;
  try { faces = THREE.ShapeUtils.triangulateShape(p2, []) } catch { faces = [] }
  if (!faces.length) for (let i = 1; i < pts.length - 1; i++) faces.push([0, i, i + 1]);   // ventaglio di riserva
  const want = wantNormal || n.clone().negate();
  const e1 = new THREE.Vector3(), e2 = new THREE.Vector3();
  return faces.map(([a, b, c]) => {
    e1.subVectors(pts[b], pts[a]); e2.subVectors(pts[c], pts[a]);
    return e1.cross(e2).dot(want) < 0 ? [a, c, b] : [a, b, c];
  });
}

/** Chiude i buchi (anelli di bordo con al massimo maxEdges lati). Torna {geo, filled, skipped}. */
export function fillHoles(g, maxEdges = 20000) {
  const loops = boundaryLoops(g);
  const P = g.attributes.position, C = g.attributes.color;
  const add = []; let filled = 0, skipped = 0;
  for (const loop of loops) {
    if (loop.length > maxEdges) { skipped++; continue }
    const pts = loop.map(i => new THREE.Vector3().fromBufferAttribute(P, i));
    // il tappo va percorso al contrario del bordo: normale opposta a quella dell'anello
    const tris = triangulateLoop(pts, null);
    for (const [a, b, c] of tris) add.push(loop[a], loop[b], loop[c]);
    filled++;
  }
  if (!add.length) return {geo: g, filled: 0, skipped};
  const old = g.index.array, ni = new Uint32Array(old.length + add.length);
  ni.set(old); ni.set(add, old.length);
  const out = g.clone(); out.setIndex(new THREE.BufferAttribute(ni, 1)); out.deleteAttribute('normal');
  if (C) out.setAttribute('color', C.clone());
  return {geo: out, filled, skipped};
}

/**
 * Cuce i giunti a T: un vertice di bordo che cade dentro un lato di bordo del vicino divide quel triangolo.
 * Dopo, i lati combaciano e la mesh torna chiusa. Si ripete finché cambia qualcosa (al massimo 6 giri).
 */
export function fixTJunctions(g) {
  for (let it = 0; it < 6; it++) {
    const P = g.attributes.position.array, idx = g.index.array, nv = P.length / 3, nt = idx.length / 3;
    const half = new Map();
    for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) half.set(idx[t * 3 + k] * nv + idx[t * 3 + (k + 1) % 3], t * 3 + k);
    const open = [];   // [a, b, triangolo, posizione del lato]
    const onB = new Set();
    for (const [key, tk] of half) {
      const a = Math.floor(key / nv), b = key - a * nv;
      if (!half.has(b * nv + a)) { open.push([a, b, (tk / 3) | 0, tk % 3]); onB.add(a); onB.add(b) }
    }
    if (!open.length) return g;
    const box = new THREE.Box3().setFromBufferAttribute(g.attributes.position);
    const diag = box.getSize(new THREE.Vector3()).length() || 1, tol = diag * 2e-7;
    const cell = Math.max(diag / 200, tol * 10), grid = new Map();
    const ck = (x, y, z) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`;
    for (const v of onB) { const k = ck(P[v * 3], P[v * 3 + 1], P[v * 3 + 2]); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(v) }
    const splits = new Map();   // triangolo → {k: lato, pts: [vertici ordinati lungo il lato]}
    for (const [a, b, t, k] of open) {
      if (splits.has(t)) continue;
      const ax = P[a * 3], ay = P[a * 3 + 1], az = P[a * 3 + 2], dx = P[b * 3] - ax, dy = P[b * 3 + 1] - ay, dz = P[b * 3 + 2] - az;
      const L2 = dx * dx + dy * dy + dz * dz; if (L2 < tol * tol) continue;
      const lo = [Math.min(ax, ax + dx), Math.min(ay, ay + dy), Math.min(az, az + dz)], hi = [Math.max(ax, ax + dx), Math.max(ay, ay + dy), Math.max(az, az + dz)];
      const found = [];
      for (let i = Math.floor((lo[0] - tol) / cell); i <= Math.floor((hi[0] + tol) / cell); i++)
        for (let j = Math.floor((lo[1] - tol) / cell); j <= Math.floor((hi[1] + tol) / cell); j++)
          for (let l = Math.floor((lo[2] - tol) / cell); l <= Math.floor((hi[2] + tol) / cell); l++) {
            const list = grid.get(`${i},${j},${l}`); if (!list) continue;
            for (const v of list) {
              if (v === a || v === b) continue;
              const px = P[v * 3] - ax, py = P[v * 3 + 1] - ay, pz = P[v * 3 + 2] - az;
              const s = (px * dx + py * dy + pz * dz) / L2;
              if (s <= 1e-6 || s >= 1 - 1e-6) continue;
              const ex = px - s * dx, ey = py - s * dy, ez = pz - s * dz;
              if (ex * ex + ey * ey + ez * ez < tol * tol) found.push([s, v]);
            }
          }
      if (found.length) { found.sort((x, y) => x[0] - y[0]); splits.set(t, {k, pts: found.map(f => f[1])}) }
    }
    if (!splits.size) return g;
    const out = [];
    for (let t = 0; t < nt; t++) {
      const sp = splits.get(t);
      if (!sp) { out.push(idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]); continue }
      const a = idx[t * 3 + sp.k], b = idx[t * 3 + (sp.k + 1) % 3], c = idx[t * 3 + (sp.k + 2) % 3];
      const chain = [a, ...sp.pts, b];
      for (let i = 0; i < chain.length - 1; i++) out.push(chain[i], chain[i + 1], c);   // ventaglio dal vertice opposto
    }
    const ng = g.clone(); ng.setIndex(new THREE.BufferAttribute(dropTwins(out), 1));
    g = ng;
  }
  return g;
}
/** Via le coppie di triangoli identici con verso opposto (lamelle a spessore zero) e i doppioni. */
function dropTwins(idx) {
  const seen = new Map(), kill = new Uint8Array(idx.length / 3);
  for (let t = 0; t < idx.length / 3; t++) {
    const a = idx[t * 3], b = idx[t * 3 + 1], c = idx[t * 3 + 2];
    const k = [a, b, c].sort((x, y) => x - y).join(',');
    const o = seen.get(k);
    if (o === undefined) { seen.set(k, t); continue }
    kill[t] = 1;
    // stesso verso = doppione (se ne tiene uno); verso opposto = lamella (vanno via tutti e due)
    const oa = idx[o * 3], ob = idx[o * 3 + 1], oc = idx[o * 3 + 2];
    const same = (oa === a && ob === b) || (oa === b && ob === c) || (oa === c && ob === a);
    if (!same) { kill[o] = 1; seen.delete(k) }
  }
  const out = [];
  for (let t = 0; t < kill.length; t++) if (!kill[t]) out.push(idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]);
  return Uint32Array.from(out);
}

/* ====================================================================== taglio con un piano */
/**
 * Tiene la parte con n·p − d ≤ 0 (n normale unitaria del piano). cap: chiude il taglio con una faccia piana.
 * g deve essere saldata (indicizzata). Torna {geo (saldata), loops}.
 */
export function cutPlane(g, n, d, cap = true) {
  const P = g.attributes.position.array, C = g.attributes.color ? g.attributes.color.array : null;
  const idx = g.index.array, nv = P.length / 3, nt = idx.length / 3;
  const box = new THREE.Box3().setFromBufferAttribute(g.attributes.position);
  const eps = (box.getSize(new THREE.Vector3()).length() || 1) * 1e-7;
  const s = new Float64Array(nv);
  for (let i = 0; i < nv; i++) { let v = n.x * P[i * 3] + n.y * P[i * 3 + 1] + n.z * P[i * 3 + 2] - d; if (Math.abs(v) < eps) v = eps; s[i] = v }
  const outP = [], outC = [];
  const put = (x, y, z, r, gg, b) => { outP.push(x, y, z); if (C) outC.push(r, gg, b) };
  const vert = i => put(P[i * 3], P[i * 3 + 1], P[i * 3 + 2], C && C[i * 3], C && C[i * 3 + 1], C && C[i * 3 + 2]);
  // punti sul piano: un punto per lato tagliato, con chiave condivisa dai due triangoli vicini
  const cutPts = new Map();
  const cutPt = (a, b) => {   // a dentro, b fuori
    const key = a < b ? a * nv + b : b * nv + a;
    let q = cutPts.get(key);
    if (!q) {
      const t = s[a] / (s[a] - s[b]);
      q = {key, x: P[a * 3] + (P[b * 3] - P[a * 3]) * t, y: P[a * 3 + 1] + (P[b * 3 + 1] - P[a * 3 + 1]) * t, z: P[a * 3 + 2] + (P[b * 3 + 2] - P[a * 3 + 2]) * t,
        r: C ? C[a * 3] + (C[b * 3] - C[a * 3]) * t : 0, g: C ? C[a * 3 + 1] + (C[b * 3 + 1] - C[a * 3 + 1]) * t : 0, b: C ? C[a * 3 + 2] + (C[b * 3 + 2] - C[a * 3 + 2]) * t : 0};
      cutPts.set(key, q);
    }
    return q;
  };
  const putQ = q => put(q.x, q.y, q.z, q.r, q.g, q.b);
  const segs = [];
  for (let t = 0; t < nt; t++) {
    const v = [idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]];
    const inn = v.map(i => s[i] <= 0), k = inn.filter(Boolean).length;
    if (k === 3) { vert(v[0]); vert(v[1]); vert(v[2]); continue }
    if (k === 0) continue;
    // ruota in modo che il vertice «diverso» sia il primo
    let r = 0;
    if (k === 1) r = inn.indexOf(true); else r = inn.indexOf(false);
    const a = v[r], b = v[(r + 1) % 3], c = v[(r + 2) % 3];
    if (k === 1) {        // a dentro: un triangolo
      const qab = cutPt(a, b), qac = cutPt(a, c);
      vert(a); putQ(qab); putQ(qac);
      segs.push([qab, qac]);
    } else {              // a fuori: un quadrilatero (b, c dentro)
      const qba = cutPt(b, a), qca = cutPt(c, a);
      vert(b); vert(c); putQ(qca);
      vert(b); putQ(qca); putQ(qba);
      segs.push([qca, qba]);
    }
  }
  let loops = 0;
  if (cap && segs.length) {
    // concatena i segmenti in anelli
    const adj = new Map();
    const link = (p, q) => { if (!adj.has(p.key)) adj.set(p.key, []); adj.get(p.key).push(q) };
    for (const [p, q] of segs) { link(p, q); link(q, p) }
    const used = new Set(), rings = [];
    for (const [p0] of segs) {
      if (used.has(p0.key)) continue;
      const ring = [p0]; used.add(p0.key);
      let prev = null, cur = p0;
      for (;;) {
        const nb = (adj.get(cur.key) || []).filter(q => q !== prev && q.key !== (prev && prev.key));
        const nx = nb.find(q => !used.has(q.key)) || nb.find(q => q.key === p0.key);
        if (!nx || nx.key === p0.key) break;
        ring.push(nx); used.add(nx.key); prev = cur; cur = nx;
      }
      if (ring.length >= 3) rings.push(ring);
    }
    // 2D sul piano, annidamento: profondità pari = contorno, dispari = foro
    const u = new THREE.Vector3(1, 0, 0); if (Math.abs(n.x) > 0.9) u.set(0, 1, 0);
    u.sub(n.clone().multiplyScalar(u.dot(n))).normalize();
    const w = new THREE.Vector3().crossVectors(n, u);
    const r2 = rings.map(ring => ring.map(q => new THREE.Vector2(q.x * u.x + q.y * u.y + q.z * u.z, q.x * w.x + q.y * w.y + q.z * w.z)));
    const inside = (pt, poly) => {
      let c = false;
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const a = poly[i], b = poly[j];
        if ((a.y > pt.y) !== (b.y > pt.y) && pt.x < (b.x - a.x) * (pt.y - a.y) / (b.y - a.y) + a.x) c = !c;
      }
      return c;
    };
    const depth = r2.map((poly, i) => r2.reduce((dd, other, j) => dd + (j !== i && inside(poly[0], other) ? 1 : 0), 0));
    const parentOf = r2.map((poly, i) => {
      let best = -1, bestArea = Infinity;
      r2.forEach((other, j) => {
        if (j === i || depth[j] !== depth[i] - 1 || !inside(poly[0], other)) return;
        const ar = Math.abs(THREE.ShapeUtils.area(other)); if (ar < bestArea) { bestArea = ar; best = j }
      });
      return best;
    });
    const e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), A = new THREE.Vector3(), B = new THREE.Vector3(), Cc = new THREE.Vector3();
    for (let i = 0; i < rings.length; i++) {
      if (depth[i] % 2) continue;
      const holes = rings.map((_, j) => j).filter(j => parentOf[j] === i && depth[j] === depth[i] + 1);
      const all = rings[i].concat(...holes.map(j => rings[j]));
      let faces;
      try { faces = THREE.ShapeUtils.triangulateShape(r2[i].slice(), holes.map(j => r2[j].slice())) } catch { faces = [] }
      for (const [a, b, c] of faces) {
        const qa = all[a], qb = all[b], qc = all[c];
        A.set(qa.x, qa.y, qa.z); B.set(qb.x, qb.y, qb.z); Cc.set(qc.x, qc.y, qc.z);
        e1.subVectors(B, A); e2.subVectors(Cc, A);
        // la faccia del taglio guarda verso la parte tolta (+n)
        if (e1.cross(e2).dot(n) >= 0) { putQ(qa); putQ(qb); putQ(qc) } else { putQ(qa); putQ(qc); putQ(qb) }
      }
      loops++;
    }
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(new Float32Array(outP), 3));
  if (C) out.setAttribute('color', new THREE.BufferAttribute(new Float32Array(outC), 3));
  return {geo: weld(out), loops};
}

/** Unisce più geometrie (stessi attributi) in una, senza operazioni booleane. */
export function concat(geos) {
  const colored = geos.some(g => g.attributes.color);
  let nv = 0, ni = 0;
  for (const g of geos) { nv += g.attributes.position.count; ni += g.index ? g.index.count : g.attributes.position.count }
  const P = new Float32Array(nv * 3), C = colored ? new Float32Array(nv * 3) : null, I = new Uint32Array(ni);
  let ov = 0, oi = 0;
  for (const g of geos) {
    const n = g.attributes.position.count;
    P.set(g.attributes.position.array, ov * 3);
    if (C) { if (g.attributes.color) C.set(g.attributes.color.array.subarray(0, n * 3), ov * 3); else C.fill(0.75, ov * 3, (ov + n) * 3) }
    if (g.index) for (let i = 0; i < g.index.count; i++) I[oi++] = g.index.array[i] + ov;
    else for (let i = 0; i < n; i++) I[oi++] = ov + i;
    ov += n;
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(P, 3));
  if (C) out.setAttribute('color', new THREE.BufferAttribute(C, 3));
  out.setIndex(new THREE.BufferAttribute(I, 1));
  return out;
}

/* ====================================================================== forme e booleane */
/** Forme base in mm, con l'asse verticale Y (come la vista): base appoggiata a y = 0. */
export function primitive(kind, w, h, dd) {
  let g;
  switch (kind) {
    case 'cubo': g = new THREE.BoxGeometry(w, h, dd); break;
    case 'cilindro': g = new THREE.CylinderGeometry(w / 2, w / 2, h, 96, 1); g.scale(1, 1, dd / w); break;
    case 'cono': g = new THREE.CylinderGeometry(0, w / 2, h, 96, 1); g.scale(1, 1, dd / w); break;
    case 'sfera': g = new THREE.SphereGeometry(0.5, 96, 64); g.scale(w, h, dd); break;
    case 'toro': g = new THREE.TorusGeometry(w / 2 - h / 2, h / 2, 48, 128); g.rotateX(Math.PI / 2); g.scale(1, 1, dd / w); break;
    case 'prisma': g = new THREE.CylinderGeometry(w / 2, w / 2, h, 6, 1); g.scale(1, 1, dd / w); break;
    default: throw new Error('forma sconosciuta');
  }
  g.translate(0, h / 2, 0);
  const out = weld(g.toNonIndexed());   // vertici condivisi: CSG e scalpello vogliono superfici chiuse
  out.computeVertexNormals();
  return out;
}

let csgLib = null;
/**
 * Operazione booleana tra A (geometria del modello) e B (forma o altro modello) già nelle stesse coordinate.
 * op: 'unisci' | 'sottrai' | 'interseca'. Torna geometria saldata.
 */
export async function boolean(gA, gB, op) {
  if (!csgLib) csgLib = await import('three-bvh-csg');
  const {Brush, Evaluator, ADDITION, SUBTRACTION, INTERSECTION} = csgLib;
  const prep = (g, colored) => {
    const c = g.index ? g.clone() : weld(g);
    c.deleteAttribute('normal'); c.computeVertexNormals();
    for (const k of Object.keys(c.attributes)) if (!['position', 'normal', 'color'].includes(k)) c.deleteAttribute(k);
    if (colored && !c.attributes.color) c.setAttribute('color', new THREE.BufferAttribute(new Float32Array(c.attributes.position.count * 3).fill(0.75), 3));
    if (!colored) c.deleteAttribute('color');
    c.clearGroups();
    return c;
  };
  const colored = !!(gA.attributes.color || gB.attributes.color);
  const a = new Brush(prep(gA, colored)), b = new Brush(prep(gB, colored));
  a.updateMatrixWorld(); b.updateMatrixWorld();
  const ev = new Evaluator();
  ev.attributes = colored ? ['position', 'normal', 'color'] : ['position', 'normal'];
  ev.useGroups = false;
  const r = ev.evaluate(a, b, {unisci: ADDITION, sottrai: SUBTRACTION, interseca: INTERSECTION}[op]);
  const g = r.geometry; g.deleteAttribute('normal');
  // la CSG lascia «giunti a T» (un vertice a metà del lato del vicino): si cuciono, sennò la mesh risulta aperta
  let out = fixTJunctions(weld(fixTJunctions(weld(g)), 1e-5));
  a.geometry.dispose(); b.geometry.dispose();
  // ultimi spiragli (lamelle sottilissime dove le superfici si sfiorano): si chiudono se sono piccoli
  const e = edgeCheck(out);
  if (e.open) {
    const f = fillHoles(out, 64), e2 = edgeCheck(f.geo);
    if (e2.open + e2.nonManifold < e.open + e.nonManifold) out = f.geo;
  }
  return out;
}

/* ====================================================================== scrittura dei formati */
export const UNITS = {mm: {k: 1, name: 'millimeter'}, cm: {k: 0.1, name: 'centimeter'}, m: {k: 0.001, name: 'meter'}, in: {k: 1 / 25.4, name: 'inch'}};
const num = v => { const s = (Math.round(v * 1e5) / 1e5).toString(); return s === '-0' ? '0' : s };

/** Parti di testo a blocchi (niente stringhe da centinaia di MB). */
class Txt { constructor() { this.parts = []; this.buf = [] } add(s) { this.buf.push(s); if (this.buf.length > 20000) this.flush() }
  flush() { if (this.buf.length) { this.parts.push(this.buf.join('')); this.buf = [] } } blob(type) { this.flush(); return new Blob(this.parts, {type}) }
  bytes() { this.flush(); const enc = new TextEncoder(), arrs = this.parts.map(p => enc.encode(p)); let n = 0; for (const a of arrs) n += a.length;
    const out = new Uint8Array(n); let o = 0; for (const a of arrs) { out.set(a, o); o += a.length } return out } }

function faceNormal(P, a, b, c) {
  const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
  const wx = P[c] - P[a], wy = P[c + 1] - P[a + 1], wz = P[c + 2] - P[a + 2];
  const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx, l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
}

export function writeStl(g, name = 'modello') {
  const P = g.attributes.position.array, idx = g.index.array, nt = idx.length / 3;
  const buf = new ArrayBuffer(84 + nt * 50), dv = new DataView(buf);
  const head = ('Foto3D ' + name).slice(0, 79);
  for (let i = 0; i < head.length; i++) dv.setUint8(i, head.charCodeAt(i) & 0x7f);
  dv.setUint32(80, nt, true);
  for (let t = 0; t < nt; t++) {
    const o = 84 + t * 50, a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const nrm = faceNormal(P, a, b, c);
    dv.setFloat32(o, nrm[0], true); dv.setFloat32(o + 4, nrm[1], true); dv.setFloat32(o + 8, nrm[2], true);
    let q = o + 12;
    for (const v of [a, b, c]) for (let k = 0; k < 3; k++) { dv.setFloat32(q, P[v + k], true); q += 4 }
  }
  return new Blob([buf], {type: 'model/stl'});
}

export function writeStlAscii(g, name = 'modello') {
  const P = g.attributes.position.array, idx = g.index.array, nt = idx.length / 3, T = new Txt();
  const nm = name.replace(/\s+/g, '_');
  T.add(`solid ${nm}\n`);
  for (let t = 0; t < nt; t++) {
    const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3, n = faceNormal(P, a, b, c);
    T.add(`facet normal ${num(n[0])} ${num(n[1])} ${num(n[2])}\n outer loop\n`);
    for (const v of [a, b, c]) T.add(`  vertex ${num(P[v])} ${num(P[v + 1])} ${num(P[v + 2])}\n`);
    T.add(' endloop\nendfacet\n');
  }
  T.add(`endsolid ${nm}\n`);
  return T.blob('model/stl');
}

export function writeObj(g, name = 'modello') {
  const P = g.attributes.position.array, C = g.attributes.color ? g.attributes.color.array : null, idx = g.index.array, T = new Txt();
  T.add(`# Foto3D\no ${name.replace(/\s+/g, '_')}\n`);
  for (let v = 0; v < P.length / 3; v++) {
    T.add(`v ${num(P[v * 3])} ${num(P[v * 3 + 1])} ${num(P[v * 3 + 2])}`);
    T.add(C ? ` ${(byte(C[v * 3]) / 255).toFixed(4)} ${(byte(C[v * 3 + 1]) / 255).toFixed(4)} ${(byte(C[v * 3 + 2]) / 255).toFixed(4)}\n` : '\n');
  }
  for (let i = 0; i < idx.length; i += 3) T.add(`f ${idx[i] + 1} ${idx[i + 1] + 1} ${idx[i + 2] + 1}\n`);
  return T.blob('model/obj');
}

export function writePly(g, ascii = false) {
  const P = g.attributes.position.array, C = g.attributes.color ? g.attributes.color.array : null, idx = g.index.array;
  const nv = P.length / 3, nt = idx.length / 3;
  const head = `ply\nformat ${ascii ? 'ascii' : 'binary_little_endian'} 1.0\ncomment Foto3D\nelement vertex ${nv}\nproperty float x\nproperty float y\nproperty float z\n` +
    (C ? 'property uchar red\nproperty uchar green\nproperty uchar blue\n' : '') +
    `element face ${nt}\nproperty list uchar int vertex_indices\nend_header\n`;
  if (ascii) {
    const T = new Txt(); T.add(head);
    for (let v = 0; v < nv; v++) T.add(`${num(P[v * 3])} ${num(P[v * 3 + 1])} ${num(P[v * 3 + 2])}${C ? ` ${byte(C[v * 3])} ${byte(C[v * 3 + 1])} ${byte(C[v * 3 + 2])}` : ''}\n`);
    for (let t = 0; t < nt; t++) T.add(`3 ${idx[t * 3]} ${idx[t * 3 + 1]} ${idx[t * 3 + 2]}\n`);
    return T.blob('application/octet-stream');
  }
  const vs = 12 + (C ? 3 : 0), body = new ArrayBuffer(nv * vs + nt * 13), dv = new DataView(body);
  let o = 0;
  for (let v = 0; v < nv; v++) {
    for (let k = 0; k < 3; k++) { dv.setFloat32(o, P[v * 3 + k], true); o += 4 }
    if (C) for (let k = 0; k < 3; k++) dv.setUint8(o++, byte(C[v * 3 + k]));
  }
  for (let t = 0; t < nt; t++) { dv.setUint8(o++, 3); for (let k = 0; k < 3; k++) { dv.setInt32(o, idx[t * 3 + k], true); o += 4 } }
  return new Blob([head, body], {type: 'application/octet-stream'});
}

export function writeOff(g) {
  const P = g.attributes.position.array, C = g.attributes.color ? g.attributes.color.array : null, idx = g.index.array, T = new Txt();
  const nv = P.length / 3, nt = idx.length / 3;
  T.add(`${C ? 'COFF' : 'OFF'}\n${nv} ${nt} 0\n`);
  for (let v = 0; v < nv; v++) T.add(`${num(P[v * 3])} ${num(P[v * 3 + 1])} ${num(P[v * 3 + 2])}${C ? ` ${byte(C[v * 3])} ${byte(C[v * 3 + 1])} ${byte(C[v * 3 + 2])} 255` : ''}\n`);
  for (let t = 0; t < nt; t++) T.add(`3 ${idx[t * 3]} ${idx[t * 3 + 1]} ${idx[t * 3 + 2]}\n`);
  return T.blob('application/octet-stream');
}

export function writeAmf(g, unit = 'mm', name = 'modello') {
  const P = g.attributes.position.array, C = g.attributes.color ? g.attributes.color.array : null, idx = g.index.array, T = new Txt();
  const esc = s => s.replace(/[<>&"']/g, '');
  T.add(`<?xml version="1.0" encoding="UTF-8"?>\n<amf unit="${UNITS[unit].name}" version="1.1">\n<metadata type="name">${esc(name)}</metadata>\n<object id="1">\n<mesh>\n<vertices>\n`);
  for (let v = 0; v < P.length / 3; v++) {
    T.add(`<vertex><coordinates><x>${num(P[v * 3])}</x><y>${num(P[v * 3 + 1])}</y><z>${num(P[v * 3 + 2])}</z></coordinates>`);
    T.add(C ? `<color><r>${(byte(C[v * 3]) / 255).toFixed(3)}</r><g>${(byte(C[v * 3 + 1]) / 255).toFixed(3)}</g><b>${(byte(C[v * 3 + 2]) / 255).toFixed(3)}</b></color></vertex>\n` : '</vertex>\n');
  }
  T.add('</vertices>\n<volume>\n');
  for (let i = 0; i < idx.length; i += 3) T.add(`<triangle><v1>${idx[i]}</v1><v2>${idx[i + 1]}</v2><v3>${idx[i + 2]}</v3></triangle>\n`);
  T.add('</volume>\n</mesh>\n</object>\n</amf>\n');
  return T.blob('application/x-amf');
}

export function writeWrl(g, name = 'modello') {
  const P = g.attributes.position.array, C = g.attributes.color ? g.attributes.color.array : null, idx = g.index.array, T = new Txt();
  T.add(`#VRML V2.0 utf8\n# Foto3D: ${name.replace(/[\r\n]/g, ' ')}\nShape {\n appearance Appearance { material Material { diffuseColor 0.8 0.8 0.8 } }\n geometry IndexedFaceSet {\n  solid FALSE\n  coord Coordinate { point [\n`);
  for (let v = 0; v < P.length / 3; v++) T.add(`${num(P[v * 3])} ${num(P[v * 3 + 1])} ${num(P[v * 3 + 2])},\n`);
  T.add('  ] }\n');
  if (C) {
    T.add('  colorPerVertex TRUE\n  color Color { color [\n');
    for (let v = 0; v < P.length / 3; v++) T.add(`${(byte(C[v * 3]) / 255).toFixed(3)} ${(byte(C[v * 3 + 1]) / 255).toFixed(3)} ${(byte(C[v * 3 + 2]) / 255).toFixed(3)},\n`);
    T.add('  ] }\n');
  }
  T.add('  coordIndex [\n');
  for (let i = 0; i < idx.length; i += 3) T.add(`${idx[i]} ${idx[i + 1]} ${idx[i + 2]} -1,\n`);
  T.add('  ]\n }\n}\n');
  return T.blob('model/vrml');
}

/** 3MF (core + colori per vertice con m:colorgroup). zipSync viene da fflate (già dentro l'app). */
export function write3mf(g, unit, name, zipSync) {
  const P = g.attributes.position.array, C = g.attributes.color ? g.attributes.color.array : null, idx = g.index.array, T = new Txt();
  const esc = s => s.replace(/[<>&"']/g, '');
  T.add(`<?xml version="1.0" encoding="UTF-8"?>\n<model unit="${UNITS[unit].name}" xml:lang="it-IT" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"` +
    (C ? ' xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"' : '') + `>\n<metadata name="Title">${esc(name)}</metadata>\n<metadata name="Application">Foto3D</metadata>\n<resources>\n`);
  if (C) {
    T.add('<m:colorgroup id="2">\n');
    const hex = x => byte(x).toString(16).padStart(2, '0').toUpperCase();
    for (let v = 0; v < P.length / 3; v++) T.add(`<m:color color="#${hex(C[v * 3])}${hex(C[v * 3 + 1])}${hex(C[v * 3 + 2])}"/>\n`);
    T.add('</m:colorgroup>\n');
  }
  T.add(`<object id="1" type="model" name="${esc(name)}"${C ? ' pid="2" pindex="0"' : ''}>\n<mesh>\n<vertices>\n`);
  for (let v = 0; v < P.length / 3; v++) T.add(`<vertex x="${num(P[v * 3])}" y="${num(P[v * 3 + 1])}" z="${num(P[v * 3 + 2])}"/>\n`);
  T.add('</vertices>\n<triangles>\n');
  for (let i = 0; i < idx.length; i += 3)
    T.add(C ? `<triangle v1="${idx[i]}" v2="${idx[i + 1]}" v3="${idx[i + 2]}" pid="2" p1="${idx[i]}" p2="${idx[i + 1]}" p3="${idx[i + 2]}"/>\n`
      : `<triangle v1="${idx[i]}" v2="${idx[i + 1]}" v3="${idx[i + 2]}"/>\n`);
  T.add('</triangles>\n</mesh>\n</object>\n</resources>\n<build>\n<item objectid="1"/>\n</build>\n</model>\n');
  const enc = new TextEncoder();
  const zip = zipSync({
    '[Content_Types].xml': enc.encode('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' +
      '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'),
    '_rels/.rels': enc.encode('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
      '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'),
    '3D/3dmodel.model': [T.bytes(), {level: 6}],
  }, {level: 6});
  return new Blob([zip], {type: 'model/3mf'});
}

/** Formati di uscita: etichetta, estensione, mime, se porta i colori, sistema (stampa: Z su; grafica: Y su, metri). */
export const FORMATS = {
  stl: {label: 'STL (binario)', ext: 'stl', mime: 'model/stl', colors: false, space: 'print', hint: 'Il formato di tutti gli slicer. Solo forma, niente colori.'},
  stla: {label: 'STL (testo)', ext: 'stl', mime: 'model/stl', colors: false, space: 'print', hint: 'Come l\'STL ma leggibile: file 4–5 volte più grande. Per programmi vecchi o CNC.'},
  '3mf': {label: '3MF', ext: '3mf', mime: 'model/3mf', colors: true, space: 'print', hint: 'Il formato moderno di Bambu Studio, PrusaSlicer, Cura: unità dentro il file, compresso, con i colori.'},
  obj: {label: 'OBJ', ext: 'obj', mime: 'model/obj', colors: true, space: 'print', hint: 'Blender, ZBrush, Meshmixer, giochi. Colori sui vertici (Blender e MeshLab li leggono).'},
  ply: {label: 'PLY (binario)', ext: 'ply', mime: 'application/octet-stream', colors: true, space: 'print', hint: 'Scansioni e mesh con colori: MeshLab, CloudCompare, Blender.'},
  plya: {label: 'PLY (testo)', ext: 'ply', mime: 'application/octet-stream', colors: true, space: 'print', hint: 'Come il PLY ma leggibile, più grande.'},
  glb: {label: 'GLB', ext: 'glb', mime: 'model/gltf-binary', colors: true, space: 'gfx', hint: 'Web, realtà aumentata Android, Unreal, Unity, Windows 3D. Tiene texture e materiali se il modello non è stato modificato.'},
  gltf: {label: 'GLTF (file unico)', ext: 'gltf', mime: 'model/gltf+json', colors: true, space: 'gfx', hint: 'Come il GLB ma in testo (JSON), con tutto dentro.'},
  usdz: {label: 'USDZ', ext: 'usdz', mime: 'model/vnd.usdz+zip', colors: true, space: 'gfx', hint: 'iPhone e iPad (Quick Look, realtà aumentata). Porta le texture; i colori sui vertici no.'},
  off: {label: 'OFF', ext: 'off', mime: 'application/octet-stream', colors: true, space: 'print', hint: 'Formato semplice per programmi di geometria e università (MeshLab, CGAL).'},
  amf: {label: 'AMF', ext: 'amf', mime: 'application/x-amf', colors: true, space: 'print', hint: 'Il «vecchio 3MF»: alcuni slicer e stampanti lo vogliono ancora.'},
  wrl: {label: 'VRML / WRL', ext: 'wrl', mime: 'model/vrml', colors: true, space: 'print', hint: 'Stampanti a colori a gesso (Z Corp, 3D Systems) e vecchi programmi CAD.'},
};
