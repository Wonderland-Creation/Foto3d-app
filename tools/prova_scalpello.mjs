// Prove del motore dello scalpello, senza telefono e senza schermo:  node tools/prova_scalpello.mjs
// La mesh deve restare chiusa, annulla/ripeti devono tornare ESATTI, dividere non deve spostare la superficie.
import {Scalpello} from '../app/src/main/assets/scalpello.js';
import assert from 'node:assert/strict';

/* ---- forme di prova (saldate) */
function cubo(l = 50) {   // 12 triangoli in tutto: il caso peggiore per uno scalpello senza dettaglio dinamico
  const h = l / 2, pos = []; for (let i = 0; i < 8; i++) pos.push(i & 1 ? h : -h, i & 2 ? h : -h, i & 4 ? h : -h);
  return {pos: new Float32Array(pos), idx: new Uint32Array([0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5])};
}
function sfera(liv, r = 50, sch = 1) {   // icosfera, schiacciata in Z di sch (0,02 = lamina sottile)
  const f = (1 + Math.sqrt(5)) / 2;
  let P = [[-1, f, 0], [1, f, 0], [-1, -f, 0], [1, -f, 0], [0, -1, f], [0, 1, f], [0, -1, -f], [0, 1, -f], [f, 0, -1], [f, 0, 1], [-f, 0, -1], [-f, 0, 1]].map(v => { const l = Math.hypot(...v); return v.map(x => x / l) });
  let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let i = 0; i < liv; i++) {
    const M = new Map(), mid = (a, b) => { const k = a < b ? a * 1e7 + b : b * 1e7 + a; let m = M.get(k); if (m === undefined) { const v = [0, 1, 2].map(j => P[a][j] + P[b][j]), l = Math.hypot(...v); m = P.length; P.push(v.map(x => x / l)); M.set(k, m) } return m };
    F = F.flatMap(([a, b, c]) => { const x = mid(a, b), y = mid(b, c), z = mid(c, a); return [[a, x, z], [b, y, x], [c, z, y], [x, y, z]] });
  }
  return {pos: Float32Array.from(P.flatMap(([x, y, z]) => [x * r, y * r, z * r * sch])), idx: Uint32Array.from(F.flat())};
}
function moneta(n = 48, r = 20, h = 2) {   // disco sottile: facce piane grandi, bordo tondo, spigolo vivo
  const pos = [], idx = []; for (const z of [0, h]) for (let i = 0; i < n; i++) pos.push(r * Math.cos(i / n * 2 * Math.PI), r * Math.sin(i / n * 2 * Math.PI), z);
  for (let i = 0; i < n; i++) { const j = (i + 1) % n; idx.push(i, j, n + j, i, n + j, n + i); if (i > 0 && i < n - 1) idx.push(0, i + 1, i, n, n + i, n + i + 1) }
  return {pos: Float32Array.from(pos), idx: Uint32Array.from(idx)};
}
const caso = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 };

/* ---- controlli */
function chiusa(S) {   // ogni lato usato esattamente due volte, una per verso
  const E = new Set();
  for (let t = 0; t < S.nt; t++) for (let j = 0; j < 3; j++) {
    const a = S.idx[t * 3 + j], b = S.idx[t * 3 + (j + 1) % 3]; assert(a !== b && a < S.nv && b < S.nv, 'triangolo degenere');
    const k = a * 2 ** 26 + b; assert(!E.has(k), 'lato doppio'); E.add(k);
  }
  for (const k of E) { const a = Math.floor(k / 2 ** 26), b = k % 2 ** 26; assert(E.has(b * 2 ** 26 + a), 'lato aperto') }
}
function volume(S) { let v = 0; const p = S.pos; for (let t = 0; t < S.nt; t++) { const [a, b, c] = [0, 1, 2].map(j => S.idx[t * 3 + j] * 3); v += p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c]) } return v / 6 }
function strutture(S) {   // vicinanze e octree uguali a quelli rifatti da zero
  const deg = new Int32Array(S.nv); for (let c = 0; c < S.nt * 3; c++) deg[S.idx[c]]++;
  for (let v = 0; v < S.nv; v++) { let n = 0; for (let q = S.head[v]; q >= 0; q = S.nxt[q]) { assert.equal(S.idx[q], v); assert(q < S.nt * 3); n++ } assert.equal(n, deg[v], 'vicinanze') }
  let n = 0; for (let k = 0; k < S.nn; k++) for (let t = S.nhd[k]; t >= 0; t = S.tx[t]) { assert.equal(S.tn[t], k); assert(t < S.nt); n++; if (k) { S._ball(t); assert(S._inCube(k) && S.c[3] <= S.nb[k * 4 + 3], 'fuori dal nodo') } }
  assert.equal(n, S.nt, 'octree');
  // normali: quelle dei punti nuovi vengono dalla superficie liscia, quindi vicine (non identiche) a quelle delle facce
  const n0 = S.nrm.slice(0, S.nv * 3); let storte = 0; S._normals(null);
  for (let v = 0; v < S.nv; v++) { const o = v * 3, d = n0[o] * S.nrm[o] + n0[o + 1] * S.nrm[o + 1] + n0[o + 2] * S.nrm[o + 2]; if (!(d > 0.9)) storte++ }
  S.nrm.set(n0); assert(storte <= S.nv * 0.01, `normali vecchie: ${storte} su ${S.nv}`);
}
const foto = S => ({p: S.pos.slice(0, S.nv * 3), i: S.idx.slice(0, S.nt * 3), m: S.mask && S.mask.slice(0, S.nv), l: S.layers.map(l => [l.a, l.d.slice(0, S.nv * 3)])});
const uguali = (a, b, msg) => { assert.deepEqual(a.p, b.p, msg); assert.deepEqual(a.i, b.i, msg); a.l.forEach((l, i) => assert.deepEqual(l, b.l[i], msg)) };
const prove = [], prova = (n, f) => prove.push([n, f]);
const sopra = (S, x, y) => S.ray(x, y, 1000, 0, 0, -1);

prova('un cubo di 12 triangoli si scolpisce davvero', () => {
  const S = new Scalpello(cubo());
  S.begin('gonfia'); let h = sopra(S, 7, 4); S.dab('gonfia', h.x, h.y, h.z, h.nx, h.ny, h.nz, 6, 0.8, 0); S.end();
  assert.equal(S.nt, 12); assert.equal(S.undoList.length, 0, 'senza dettaglio dinamico il colpo cade nel vuoto');
  const v0 = volume(S);
  S.begin('gonfia'); for (let i = 0; i < 6; i++) { h = sopra(S, 7, 4); S.dab('gonfia', h.x, h.y, h.z, h.nx, h.ny, h.nz, 6, 0.8, 0.5) } S.end();
  assert(S.nt > 400, 'triangoli ' + S.nt); assert(sopra(S, 7, 4).z > 25.8); assert(volume(S) > v0); chiusa(S); strutture(S);
  assert(Math.abs(sopra(S, 20, 20).z - 25) < 1e-4, 'lontano non si muove');
});

prova('dividere: piani e spigoli intatti, superfici curve senza sfaccettature, niente schegge', () => {
  for (const [nome, g] of [['cubo', cubo()], ['moneta', moneta()], ['sfera', sfera(2)]]) {
    const S = new Scalpello(g), v0 = volume(S), h = nome === 'moneta' ? sopra(S, 17, 2) : sopra(S, 5, 5), curvo = h => Math.abs(Math.hypot(h.x, h.y, h.z) - 50);
    let prima = 0, dopo = 0; const giro = f => { for (let i = 0; i < 60; i++) f(sopra(S, h.x + Math.cos(i) * i / 10, h.y + Math.sin(i) * i / 10)) };
    if (nome === 'sfera') giro(q => prima = Math.max(prima, curvo(q)));
    S._refineAt(h.x, h.y, h.z, 9, 0.6); chiusa(S); strutture(S);
    if (nome === 'sfera') { giro(q => dopo = Math.max(dopo, curvo(q))); assert(dopo < prima / 8, `sfaccettature ${prima.toFixed(3)} → ${dopo.toFixed(3)} mm`) }
    if (nome === 'cubo') assert(Math.abs(volume(S) / v0 - 1) < 1e-6, 'volume');
    if (nome === 'moneta') for (let v = 0; v < S.nv; v++) { const z = S.pos[v * 3 + 2]; if (S.pos[v * 3] ** 2 + S.pos[v * 3 + 1] ** 2 < 19.5 ** 2) assert(z === 0 || z === 2, 'la faccia piana si è gonfiata: ' + z) }
    let peggio = 180;
    for (const t of S._sphere(h.x, h.y, h.z, 9)) {
      S._longest(t); assert(Math.sqrt(S.l2) <= 0.6 * 1.35 + 1e-6, 'lato lungo');
      const P = [0, 1, 2].map(j => S.pos.subarray(S.idx[t * 3 + j] * 3, S.idx[t * 3 + j] * 3 + 3));
      for (let j = 0; j < 3; j++) { const a = P[j], u = P[(j + 1) % 3].map((x, i) => x - a[i]), w = P[(j + 2) % 3].map((x, i) => x - a[i]); peggio = Math.min(peggio, Math.acos((u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / Math.hypot(...u) / Math.hypot(...w)) * 180 / Math.PI) }
    }
    if (nome !== 'moneta') assert(peggio > 20, 'angolo minimo ' + peggio.toFixed(1));   // la moneta parte da triangoli sottilissimi
  }
});

prova('raggi e sfere trovano le stesse cose della ricerca a tappeto', () => {
  const S = new Scalpello(sfera(4)), R = caso(7); lavora(S, R, 25);
  for (let i = 0; i < 300; i++) {
    const o = [0, 0, 0].map(() => (R() - 0.5) * 260), q = [0, 0, 0].map(() => (R() - 0.5) * 90), d = q.map((x, j) => x - o[j]), h = S.ray(...o, ...d);
    let best = Infinity;
    for (let t = 0; t < S.nt; t++) {
      const [a, b, c] = [0, 1, 2].map(j => Array.from(S.pos.subarray(S.idx[t * 3 + j] * 3, S.idx[t * 3 + j] * 3 + 3))), sub = (x, y) => x.map((v, k) => v - y[k]), cr = (x, y) => [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]], dt = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
      const e1 = sub(b, a), e2 = sub(c, a), pv = cr(d, e2), det = dt(e1, pv); if (!det) continue; const tv = sub(o, a), u = dt(tv, pv) / det; if (u < 0 || u > 1) continue; const qv = cr(tv, e1), v = dt(d, qv) / det; if (v < 0 || u + v > 1) continue; const k = dt(e2, qv) / det; if (k > 0 && k < best) best = k;
    }
    if (best === Infinity) assert.equal(h, null); else assert(h && Math.abs(Math.hypot(h.x - o[0], h.y - o[1], h.z - o[2]) - best * Math.hypot(...d)) < 1e-3, 'raggio');
  }
  for (let i = 0; i < 100; i++) {
    const c = [0, 0, 0].map(() => (R() - 0.5) * 110), r = 2 + R() * 20, A = new Set(S._sphere(...c, r));
    for (let t = 0; t < S.nt; t++) assert.equal(A.has(t), S._touch(t, ...c, r * r));
  }
});

const TUTTI = ['leviga', 'spiana', 'definisci', 'pizzica', 'gonfia', 'scava', 'incidi', 'argilla', 'sposta', 'proteggi', 'libera', 'gomma'];
/** Tratti a caso con tutti gli attrezzi; ogni tanto un livello nuovo, una dose, una protezione rovesciata. */
function lavora(S, R, quanti, ogni) {
  for (let i = 0; i < quanti; i++) {
    const c = R();
    if (c < 0.06 && S.layers.length < 5) S.addLayer('L' + i);
    else if (c < 0.12 && S.layers.length) { const l = S.layers[Math.floor(R() * S.layers.length)]; for (let k = 0; k < 4; k++) S.dose(l, 0.1 + R() * 1.4); S.doseEnd(l) }
    else if (c < 0.14 && S.layers.length) S.mergeLayer(S.layers[Math.floor(R() * S.layers.length)]);
    else if (c < 0.16 && S.layers.length) S.removeLayer(S.layers[Math.floor(R() * S.layers.length)]);
    else if (c < 0.18) S.maskInvert(); else if (c < 0.22) S.maskClear();
    else {
      const tool = TUTTI[Math.floor(R() * TUTTI.length)], r = 3 + R() * 14, k = 0.2 + R() * 0.8, det = R() < 0.8 ? r / (4 + R() * 12) : 0, a = R() * 6.28, z = (R() - 0.5) * 60;
      const h0 = S.ray(Math.cos(a) * 200, Math.sin(a) * 200, z, -Math.cos(a), -Math.sin(a), 0); if (!h0 || !S.begin(tool)) continue;
      if (tool === 'sposta') { if (S.grab(h0.x, h0.y, h0.z, r, det, R() < 0.5 ? 0 : null)) for (let j = 1; j < 5; j++) S.grabTo(h0.nx * r * 0.15 * j, h0.ny * r * 0.15 * j, 0) }
      else for (let j = 0; j < 5; j++) { const b = a + j * 0.05, h = S.ray(Math.cos(b) * 200, Math.sin(b) * 200, z, -Math.cos(b), -Math.sin(b), 0); if (h) { S.dab(tool, h.x, h.y, h.z, h.nx, h.ny, h.nz, r, k, det); if (i % 3 === 0) S.dab(tool, -h.x, h.y, h.z, -h.nx, h.ny, h.nz, r, k, det) } }
      if (R() < 0.1) S.cancel(); else S.end();
    }
    if (ogni) ogni();
  }
}

prova('300 lavori a caso: sempre chiusa, annulla e ripeti fino in fondo', () => {
  for (const [seme, g] of [[1, sfera(3)], [2, cubo()], [3, sfera(4)]]) {
    const S = new Scalpello(g), R = caso(seme), F = [foto(S)]; let n = 0;
    lavora(S, R, 100, () => { if (S.undoList.length !== n || S.undoList.at(-1) !== S.u) { n = S.undoList.length; S.u = S.undoList.at(-1); F.push(foto(S)) } });
    chiusa(S); strutture(S);
    for (const x of S.pos.subarray(0, S.nv * 3)) assert(Number.isFinite(x));
    const fine = foto(S), passi = S.undoList.length;
    // i livelli cambiano dose sommando differenze: lì si accetta l'arrotondamento, sugli altri passi dev'essere identico
    const vicine = (a, b) => { assert.deepEqual(a.i, b.i); assert.equal(a.p.length, b.p.length); let m = 0; for (let i = 0; i < a.p.length; i++) m = Math.max(m, Math.abs(a.p[i] - b.p[i])); assert(m < 2e-4, 'scarto ' + m) };
    let j = F.length - 1; while (S.undo()) vicine(foto(S), F[--j]);
    chiusa(S); strutture(S); if (passi < 60) assert.equal(S.nt, g.idx.length / 3);
    while (S.redo()); vicine(foto(S), fine); chiusa(S); strutture(S);
  }
});

prova('annulla esatto al bit senza livelli; secondo dito = nessuna traccia', () => {
  const S = new Scalpello(sfera(3)); const a = foto(S);
  S.begin('scava'); let h = sopra(S, 3, 3); S.dab('scava', h.x, h.y, h.z, h.nx, h.ny, h.nz, 8, 1, 0.5); S.cancel();
  uguali(foto(S), a); assert.equal(S.undoList.length, 0); strutture(S);
  S.begin('incidi'); for (let i = 0; i < 8; i++) { h = sopra(S, i * 2 - 8, 3); S.dab('incidi', h.x, h.y, h.z, h.nx, h.ny, h.nz, 4, 0.7, 0.3) } S.end(); const b = foto(S);
  S.undo(); uguali(foto(S), a); S.redo(); uguali(foto(S), b); S.undo(); S.redo(); uguali(foto(S), b); chiusa(S);
});

prova('livelli: intensità 0 = com\'era, 100 = scolpito, gomma, unisci, elimina', () => {
  const S = new Scalpello(sfera(4)), z = () => sopra(S, 0, 0).z, tratto = (t, k = 0.8) => { assert(S.begin(t)); for (let i = 0; i < 6; i++) { const h = sopra(S, 0, 0); S.dab(t, h.x, h.y, h.z, h.nx, h.ny, h.nz, 12, k, 1) } S.end() };
  const z0 = z(), L = S.addLayer('Livello 1'); tratto('gonfia'); const z1 = z(); assert(z1 > z0 + 1);
  S.dose(L, 0); assert(Math.abs(z() - z0) < 1e-3); assert.equal(S.begin('gonfia'), false, 'livello spento: non si scolpisce alla cieca');
  S.dose(L, 0.5); assert(Math.abs(z() - (z0 + z1) / 2) < 1e-3); S.dose(L, 1); S.doseEnd(L); assert.equal(S.undoList.at(-1).k, 'tratto');
  S.dose(L, 0.5); S.doseEnd(L); S.undo(); assert(Math.abs(z() - z1) < 1e-3); assert.equal(L.a, 1);
  for (let i = 0; i < 6; i++) tratto('gomma', 1); assert(Math.abs(z() - z0) < 0.05, 'gomma ' + (z() - z0)); for (let i = 0; i < 6; i++) S.undo();
  S.mergeLayer(L); assert(Math.abs(z() - z1) < 1e-3); assert.equal(S.layers.length, 0); assert.equal(S.begin('gomma'), false); S.undo(); assert.equal(S.layers[0], L);
  S.removeLayer(L); assert(Math.abs(z() - z0) < 1e-3); S.undo(); assert(Math.abs(z() - z1) < 1e-3); chiusa(S); strutture(S);
});

prova('protezione: la zona arancione non si muove, neanche con «Sposta»', () => {
  const S = new Scalpello(sfera(5)); S.begin('proteggi'); for (let i = 0; i < 5; i++) { const h = sopra(S, 8, 0); S.dab('proteggi', h.x, h.y, h.z, h.nx, h.ny, h.nz, 8, 1) } S.end();
  const fermi = []; for (let v = 0; v < S.nv; v++) if (S.mask[v] === 1) fermi.push(v); assert(fermi.length > 20); const p = S.pos.slice();
  for (const t of ['gonfia', 'argilla', 'leviga']) { S.begin(t); const h = sopra(S, 2, 0); S.dab(t, h.x, h.y, h.z, h.nx, h.ny, h.nz, 15, 1, 1) ; S.end() }
  S.begin('sposta'); const h = sopra(S, 2, 0); S.grab(h.x, h.y, h.z, 15, 1); S.grabTo(0, 0, 9); S.end();
  for (const v of fermi) for (let j = 0; j < 3; j++) assert.equal(S.pos[v * 3 + j], p[v * 3 + j]);
  assert(sopra(S, -4, 0).z > 52); S.maskInvert(); S.undo(); assert.equal(S.mask[fermi[0]], 1); S.maskClear(); assert(!S.maskAny()); S.undo(); assert(S.maskAny());
});

prova('lembo sottile: il pennello davanti non sposta il retro', () => {
  const S = new Scalpello(sfera(5, 50, 0.02)), dietro = () => S.ray(5, 5, -1000, 0, 0, 1).z, d0 = dietro(), a0 = sopra(S, 5, 5).z;   // spessore 2 mm, raggio 8
  for (const t of ['gonfia', 'argilla', 'incidi', 'spiana']) { S.begin(t); for (let i = 0; i < 4; i++) { const h = sopra(S, 5, 5); S.dab(t, h.x, h.y, h.z, h.nx, h.ny, h.nz, 8, 0.6, 0.8) } S.end(); if (t === 'gonfia') assert(sopra(S, 5, 5).z > a0 + 0.5) }
  assert(Math.abs(dietro() - d0) < 1e-3, 'retro spostato di ' + (dietro() - d0));
});

prova('sposta: dove si stira si infittisce, e resta simmetrico', () => {
  const S = new Scalpello(sfera(3)); S.begin('sposta'); const h = sopra(S, 15, 0); assert(S.grab(h.x, h.y, h.z, 12, 1.5, 0)); const n = S.nt; S.grabTo(4, 0, 25); S.end();
  assert(S.nt > n * 1.2, `${n} → ${S.nt}`); const a = sopra(S, 19, 0), b = sopra(S, -19, 0); assert(a.z > 60 && Math.abs(a.z - b.z) < 0.6, `${a.z} ${b.z}`); chiusa(S); strutture(S);
  let m = 0; for (const t of S._sphere(a.x, a.y, a.z, 4)) { S._longest(t); m = Math.max(m, Math.sqrt(S.l2)) } assert(m < 1.5 * 1.35 + 1e-6, 'lato ' + m);
});

prova('facce rovesciate nel file: gonfia gonfia lo stesso', () => {
  const g = sfera(4), r = g.idx.map((_, i) => g.idx[i % 3 ? i - i % 3 + 3 - i % 3 : i]), S = new Scalpello({pos: g.pos, idx: r}); assert(volume(S) > 0);
  S.begin('gonfia'); const h = sopra(S, 0, 0); S.dab('gonfia', h.x, h.y, h.z, h.nx, h.ny, h.nz, 10, 1, 1); S.end(); assert(sopra(S, 0, 0).z > h.z + 0.3);
});

prova('tetto dei triangoli: si ferma e lo dice', () => {
  const S = new Scalpello({...sfera(3), maxTri: 3000}); S.begin('gonfia'); const h = sopra(S, 0, 0); S.dab('gonfia', h.x, h.y, h.z, h.nx, h.ny, h.nz, 20, 0.5, 0.3); S.end();
  assert(S.full && S.nt <= 3000 && S.nt > 2900); chiusa(S); strutture(S);
});

prova('torna all\'originale e colori sui vertici nuovi', () => {
  const g = sfera(3), col = new Float32Array(g.pos.length).fill(0.25), S = new Scalpello({...g, col}); lavora(S, caso(5), 20); assert(S.nv > g.pos.length / 3);
  for (const x of S.compact().col) assert(Math.abs(x - 0.25) < 1e-6); S.reset(); const c = S.compact(); assert.deepEqual(c.pos, g.pos); assert.deepEqual(c.idx, g.idx); strutture(S);
});

let male = 0;
for (const [n, f] of prove) { const t = performance.now(); try { f(); console.log(`ok     ${n}  (${(performance.now() - t).toFixed(0)} ms)`) } catch (e) { male++; console.log(`ERRORE ${n}\n       ${e.stack.split('\n').slice(0, 4).join('\n       ')}`) } }
if (male) { console.error(`PROVA FALLITA: ${male} su ${prove.length}`); process.exit(1) }
console.log(`PROVA SUPERATA: ${prove.length}`);
export {sfera, cubo, volume, chiusa};
