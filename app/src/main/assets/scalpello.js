/* Foto3D · motore dello scalpello (offline, solo JavaScript, niente three.js: si prova anche in Node).
   Lo usano visore.html nell'app Android e in Wonderland Studio: il file è lo stesso, va cambiato in Foto3d-app e ricopiato.

   - DETTAGLIO DINAMICO: sotto il pennello i lati lunghi si dividono a metà (sempre il più lungo per primo, passando dal
     vicino se il suo è più lungo). Il lato si divide in tutti i triangoli che lo usano: la mesh chiusa resta chiusa.
     Il punto nuovo segue la curvatura (sennò riaffiorano le sfaccettature della mesh grossa); facce piane e spigoli vivi
     restano com'erano. Non si toglie mai dettaglio: si aggiungono solo vertici in coda agli array.
   - ANNULLA: siccome si aggiunge solo in coda, tornare indietro = accorciare gli array e rimettere i valori di prima.
   - LIVELLI: posizione = base + somma(intensità × spostamento del livello). I vertici nuovi prendono la media dei due estremi.
   - RICERCA: un octree «largo» tiene i triangoli e si aggiorna solo dove la superficie si muove (raggi e sfere). */

const LEAF = 48, MAXD = 16, PAGE = 1024, CREASE = Math.cos(35 * Math.PI / 180);   // oltre 35° è uno spigolo vivo (come in modifica.js)

/** Pennelli che hanno bisogno di triangoli nuovi per lasciare un segno. */
const REFINES = new Set(['argilla', 'gonfia', 'scava', 'incidi', 'pizzica', 'sposta']);
export const MASK_TOOLS = new Set(['proteggi', 'libera']);
/** Pennelli che lavorano solo sul lato toccato: su un orecchio o un lembo sottile non devono muovere anche il retro. */
const ONE_SIDE = new Set(['argilla', 'spiana', 'gonfia', 'scava', 'incidi', 'pizzica', 'definisci']);

const grown = (a, n, fill) => { const b = new a.constructor(n); if (fill !== undefined) b.fill(fill, a.length); b.set(a); return b };

export class Scalpello {
  /** pos, idx: mesh saldata (vertici condivisi). col: colori per vertice (facoltativi). maxTri: tetto del dettaglio dinamico. */
  constructor({pos, idx, col = null, maxTri = 1.5e6}) {
    this.maxTri = maxTri;
    const I = Uint32Array.from(idx), p = pos; let vol = 0;
    for (let i = 0; i < I.length; i += 3) {
      const a = I[i] * 3, b = I[i + 1] * 3, c = I[i + 2] * 3;
      vol += p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c]);
    }
    // file con le facce rovesciate (volume negativo): si raddrizzano, sennò «Gonfia» scaverebbe
    if (vol < 0) for (let i = 0; i < I.length; i += 3) { const t = I[i + 1]; I[i + 1] = I[i + 2]; I[i + 2] = t }
    this.orig = {pos: pos.slice(), idx: I, col: col ? col.slice() : null};
    this._init();
  }

  _init() {
    const {pos, idx, col} = this.orig, nv = pos.length / 3, nt = idx.length / 3;
    const cv = Math.ceil(nv * 1.25) + 8192, ct = Math.ceil(nt * 1.25) + 16384;
    this.nv = nv; this.nt = nt; this.capV = cv; this.capT = ct;
    this.pos = new Float32Array(cv * 3); this.pos.set(pos);
    this.nrm = new Float32Array(cv * 3);
    this.col = col ? new Float32Array(cv * 3) : null; if (col) this.col.set(col);
    this.mask = null;
    this.idx = new Uint32Array(ct * 3); this.idx.set(idx);
    this.layers = []; this.act = null;          // act = livello su cui si scolpisce (null = base)
    this.undoList = []; this.redoList = []; this.stroke = null; this.full = false;
    // triangoli attorno a ogni vertice: lista concatenata degli angoli (angolo = triangolo × 3 + posizione)
    this.head = new Int32Array(cv).fill(-1); this.nxt = new Int32Array(ct * 3).fill(-1);
    for (let c = nt * 3 - 1; c >= 0; c--) this._link(c);
    this.vm = new Int32Array(cv); this.tm = new Int32Array(ct); this.tok = 0;      // segni «già visto»
    this.vs = new Int32Array(cv); this.ts = new Int32Array(ct); this.stTok = 0;    // segni «già ricordato in questo tratto»
    this.vg = new Int32Array(cv); this.gTok = 0;                                   // vertici afferrati da «Sposta»
    this._treeInit();
    for (let t = 0; t < nt; t++) this._ins(t);
    this._normals(null);
    this.version = (this.version || 0) + 1;     // cambia quando gli array sono nuovi: la vista li deve ricaricare tutti
    this._dirtyInit();
  }

  /** Torna alla mesh di partenza (via anche livelli, protezione e cronologia). */
  reset() { this._init() }

  /** Mesh finita, senza spazio di riserva. */
  compact() {
    return {pos: this.pos.slice(0, this.nv * 3), nrm: this.nrm.slice(0, this.nv * 3), idx: this.idx.slice(0, this.nt * 3),
      col: this.col ? this.col.slice(0, this.nv * 3) : null};
  }

  /* ================================================================ parti cambiate, da mandare alla scheda video */
  _dirtyInit() { this.dV = new Uint8Array(Math.ceil(this.capV / PAGE)); this.dT = new Uint8Array(Math.ceil(this.capT / PAGE)); this.dM = new Uint8Array(this.dV.length) }
  _take(pages, n) {
    const out = [];
    for (let i = 0; i < pages.length; i++) if (pages[i]) {
      let j = i; while (j < pages.length && pages[j]) pages[j++] = 0;
      const a = i * PAGE, b = Math.min(j * PAGE, n); if (b > a) out.push([a, b - a]);
      i = j;
    }
    return out;
  }
  /** Intervalli [inizio, quanti] di vertici, triangoli e protezione cambiati dall'ultima volta. */
  takeDirty() { return {verts: this._take(this.dV, this.nv), tris: this._take(this.dT, this.nt), mask: this._take(this.dM, this.nv)} }

  _grow(needV, needT) {
    if (needV > this.capV) {
      const c = this.capV = Math.ceil(Math.max(needV, this.capV * 1.5));
      this.pos = grown(this.pos, c * 3); this.nrm = grown(this.nrm, c * 3);
      if (this.col) this.col = grown(this.col, c * 3);
      if (this.mask) this.mask = grown(this.mask, c);
      for (const l of this.layers) l.d = grown(l.d, c * 3);
      this.head = grown(this.head, c, -1); this.vm = grown(this.vm, c); this.vs = grown(this.vs, c); this.vg = grown(this.vg, c);
      this.dV = grown(this.dV, Math.ceil(c / PAGE)); this.dM = grown(this.dM, Math.ceil(c / PAGE));
      this.version++;
    }
    if (needT > this.capT) {
      const c = this.capT = Math.ceil(Math.max(needT, this.capT * 1.5));
      this.idx = grown(this.idx, c * 3); this.nxt = grown(this.nxt, c * 3, -1);
      this.tm = grown(this.tm, c); this.ts = grown(this.ts, c);
      this.tn = grown(this.tn, c, -1); this.tx = grown(this.tx, c, -1); this.tp = grown(this.tp, c, -1);
      this.dT = grown(this.dT, Math.ceil(c / PAGE));
      this.version++;
    }
  }

  /* ================================================================ vicinanze */
  _link(c) { const v = this.idx[c]; this.nxt[c] = this.head[v]; this.head[v] = c }
  _unlink(c) {
    const v = this.idx[c]; let q = this.head[v];
    if (q === c) { this.head[v] = this.nxt[c]; return }
    while (this.nxt[q] !== c) q = this.nxt[q];
    this.nxt[q] = this.nxt[c];
  }

  /** Normali dei vertici in lista (null = tutti), pesate con l'area. */
  _normals(list) {
    const {pos: p, nrm: n, idx, head, nxt} = this, m = list ? list.length : this.nv;
    for (let i = 0; i < m; i++) {
      const v = list ? list[i] : i;
      let sx = 0, sy = 0, sz = 0;
      for (let q = head[v]; q >= 0; q = nxt[q]) {
        const t = q - q % 3, a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
        const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
        const wx = p[c] - p[a], wy = p[c + 1] - p[a + 1], wz = p[c + 2] - p[a + 2];
        sx += uy * wz - uz * wy; sy += uz * wx - ux * wz; sz += ux * wy - uy * wx;
      }
      const l = Math.sqrt(sx * sx + sy * sy + sz * sz) || 1;
      n[v * 3] = sx / l; n[v * 3 + 1] = sy / l; n[v * 3 + 2] = sz / l;
    }
  }

  /** Dopo uno spostamento dei vertici V: octree, normali (anche dei vicini) e parti da rimandare alla scheda video. */
  _after(V, tree = true) {
    const {idx, head, nxt, vm, tm, dV} = this, k = ++this.tok, N = [];
    for (const v of V) for (let q = head[v]; q >= 0; q = nxt[q]) {
      const t = (q / 3) | 0; if (tm[t] === k) continue; tm[t] = k;
      if (tree) this._upd(t);
      for (let j = t * 3; j < t * 3 + 3; j++) { const u = idx[j]; if (vm[u] !== k) { vm[u] = k; N.push(u); dV[(u / PAGE) | 0] = 1 } }
    }
    this._normals(N);
  }

  /* ================================================================ octree largo: ogni nodo copre il doppio del suo cubo */
  _treeInit() {
    const p = this.pos, n = this.nv * 3, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < n; i++) { const a = i % 3, x = p[i]; if (x < lo[a]) lo[a] = x; if (x > hi[a]) hi[a] = x }
    this.nCap = 1 + 8 * 1024; this.nn = 1;
    this.nch = new Int32Array(this.nCap).fill(-1); this.nhd = new Int32Array(this.nCap).fill(-1); this.nct = new Int32Array(this.nCap);
    this.nb = new Float64Array(this.nCap * 4); this.ndp = new Uint8Array(this.nCap);
    this.nb.set([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2, Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-9)]);
    this.tn = new Int32Array(this.capT).fill(-1); this.tx = new Int32Array(this.capT).fill(-1); this.tp = new Int32Array(this.capT).fill(-1);
    this.c = new Float64Array(4);
  }
  /** Centro e raggio del triangolo in this.c. */
  _ball(t) {
    const {idx, pos: p, c} = this, a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, d = idx[t * 3 + 2] * 3;
    const x = (p[a] + p[b] + p[d]) / 3, y = (p[a + 1] + p[b + 1] + p[d + 1]) / 3, z = (p[a + 2] + p[b + 2] + p[d + 2]) / 3;
    let r = 0;
    for (const q of [a, b, d]) { const s = (p[q] - x) ** 2 + (p[q + 1] - y) ** 2 + (p[q + 2] - z) ** 2; if (s > r) r = s }
    c[0] = x; c[1] = y; c[2] = z; c[3] = Math.sqrt(r);
  }
  _put(t, n) { const h = this.nhd[n]; this.tn[t] = n; this.tx[t] = h; this.tp[t] = -1; if (h >= 0) this.tp[h] = t; this.nhd[n] = t; this.nct[n]++ }
  _rem(t) {
    const n = this.tn[t], a = this.tp[t], b = this.tx[t];
    if (a >= 0) this.tx[a] = b; else this.nhd[n] = b;
    if (b >= 0) this.tp[b] = a;
    this.nct[n]--; this.tn[t] = -1;
  }
  _inCube(n) { const {nb, c} = this, o = n * 4, h = nb[o + 3]; return Math.abs(c[0] - nb[o]) <= h && Math.abs(c[1] - nb[o + 1]) <= h && Math.abs(c[2] - nb[o + 2]) <= h }
  _childOf(n) { const {nb, c} = this, o = n * 4; return this.nch[n] + (c[0] > nb[o] ? 1 : 0) + (c[1] > nb[o + 1] ? 2 : 0) + (c[2] > nb[o + 2] ? 4 : 0) }
  _ins(t) {
    this._ball(t);
    const r = this.c[3]; let n = 0;
    if (this._inCube(0)) for (;;) {
      if (this.nch[n] < 0) {
        if (this.nct[n] < LEAF || this.ndp[n] >= MAXD) break;
        this._splitNode(n); this._ball(t);
      }
      if (r > this.nb[n * 4 + 3] / 2) break;
      n = this._childOf(n);
    }
    this._put(t, n);
  }
  _splitNode(n) {
    if (this.nn + 8 > this.nCap) {
      const c = this.nCap = this.nCap * 2;
      this.nch = grown(this.nch, c, -1); this.nhd = grown(this.nhd, c, -1); this.nct = grown(this.nct, c); this.nb = grown(this.nb, c * 4); this.ndp = grown(this.ndp, c);
    }
    const f = this.nn, o = n * 4, nb = this.nb, h = nb[o + 3] / 2; this.nn += 8; this.nch[n] = f;
    for (let i = 0; i < 8; i++) {
      const q = (f + i) * 4;
      nb[q] = nb[o] + (i & 1 ? h : -h); nb[q + 1] = nb[o + 1] + (i & 2 ? h : -h); nb[q + 2] = nb[o + 2] + (i & 4 ? h : -h); nb[q + 3] = h;
      this.ndp[f + i] = this.ndp[n] + 1;
    }
    for (let t = this.nhd[n]; t >= 0;) {
      const next = this.tx[t]; this._ball(t);
      if (this.c[3] <= h && (n || this._inCube(0))) { this._rem(t); this._put(t, this._childOf(n)) }
      t = next;
    }
  }
  /** Il triangolo si è mosso: se sta ancora bene nel suo nodo non si tocca niente. */
  _upd(t) {
    const n = this.tn[t]; this._ball(t);
    if (n > 0 && this.c[3] <= this.nb[n * 4 + 3] && this._inCube(n)) return;
    this._rem(t); this._ins(t);
  }

  /** Primo triangolo colpito dal raggio (da tutti e due i lati). Torna {x, y, z, nx, ny, nz, tri} oppure null. */
  ray(ox, oy, oz, dx, dy, dz) {
    const {nb, nch, nhd, tx, idx, pos: p} = this, st = [0];
    let best = Infinity, tri = -1;
    const ix = 1 / dx, iy = 1 / dy, iz = 1 / dz;
    while (st.length) {
      const n = st.pop();
      if (n) {
        const o = n * 4, h = nb[o + 3] * 2;
        const x1 = (nb[o] - h - ox) * ix, x2 = (nb[o] + h - ox) * ix, y1 = (nb[o + 1] - h - oy) * iy, y2 = (nb[o + 1] + h - oy) * iy, z1 = (nb[o + 2] - h - oz) * iz, z2 = (nb[o + 2] + h - oz) * iz;
        const a = Math.max(Math.min(x1, x2), Math.min(y1, y2), Math.min(z1, z2)), b = Math.min(Math.max(x1, x2), Math.max(y1, y2), Math.max(z1, z2));
        if (b < 0 || a > b || a > best) continue;   // NaN (raggio parallelo sul bordo) = si controlla lo stesso
      }
      for (let t = nhd[n]; t >= 0; t = tx[t]) {
        const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
        const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], wx = p[c] - p[a], wy = p[c + 1] - p[a + 1], wz = p[c + 2] - p[a + 2];
        const px = dy * wz - dz * wy, py = dz * wx - dx * wz, pz = dx * wy - dy * wx, det = ux * px + uy * py + uz * pz;
        if (det === 0) continue;
        const sx = ox - p[a], sy = oy - p[a + 1], sz = oz - p[a + 2], u = (sx * px + sy * py + sz * pz) / det;
        if (u < -1e-9 || u > 1 + 1e-9) continue;
        const qx = sy * uz - sz * uy, qy = sz * ux - sx * uz, qz = sx * uy - sy * ux, v = (dx * qx + dy * qy + dz * qz) / det;
        if (v < -1e-9 || u + v > 1 + 1e-9) continue;
        const d = (wx * qx + wy * qy + wz * qz) / det;
        if (d > 0 && d < best) { best = d; tri = t }
      }
      if (nch[n] >= 0) for (let i = 0; i < 8; i++) st.push(nch[n] + i);
    }
    if (tri < 0) return null;
    const a = idx[tri * 3] * 3, b = idx[tri * 3 + 1] * 3, c = idx[tri * 3 + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], wx = p[c] - p[a], wy = p[c + 1] - p[a + 1], wz = p[c + 2] - p[a + 2];
    const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx, l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    return {x: ox + dx * best, y: oy + dy * best, z: oz + dz * best, nx: nx / l, ny: ny / l, nz: nz / l, tri};
  }

  /** Il triangolo tocca la sfera? (distanza esatta punto–triangolo) */
  _touch(t, x, y, z, r2) {
    const {idx, pos: p} = this, a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const ax = x - p[a], ay = y - p[a + 1], az = z - p[a + 2]; if (ax * ax + ay * ay + az * az < r2) return true;
    const bx = x - p[b], by = y - p[b + 1], bz = z - p[b + 2]; if (bx * bx + by * by + bz * bz < r2) return true;
    const cx = x - p[c], cy = y - p[c + 1], cz = z - p[c + 2]; if (cx * cx + cy * cy + cz * cz < r2) return true;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], wx = p[c] - p[a], wy = p[c + 1] - p[a + 1], wz = p[c + 2] - p[a + 2];
    const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx, nn = nx * nx + ny * ny + nz * nz;
    const dn = ax * nx + ay * ny + az * nz;
    if (nn > 0 && dn * dn >= r2 * nn) return false;                       // il piano è già troppo lontano
    const seg = (px, py, pz, ex, ey, ez) => { const l = ex * ex + ey * ey + ez * ez, s = l ? Math.max(0, Math.min(1, (px * ex + py * ey + pz * ez) / l)) : 0; return (px - s * ex) ** 2 + (py - s * ey) ** 2 + (pz - s * ez) ** 2 < r2 };
    if (seg(ax, ay, az, ux, uy, uz) || seg(ax, ay, az, wx, wy, wz) || seg(bx, by, bz, wx - ux, wy - uy, wz - uz)) return true;
    if (!nn) return false;
    // la proiezione del centro cade dentro il triangolo?
    const e = (vx, vy, vz, ex, ey, ez) => (ey * vz - ez * vy) * nx + (ez * vx - ex * vz) * ny + (ex * vy - ey * vx) * nz >= 0;
    return e(ax, ay, az, ux, uy, uz) && e(bx, by, bz, wx - ux, wy - uy, wz - uz) && e(cx, cy, cz, -wx, -wy, -wz);
  }

  /** Triangoli che toccano la sfera. */
  _sphere(x, y, z, r) {
    const {nb, nch, nhd, tx} = this, out = [], st = [0], r2 = r * r;
    while (st.length) {
      const n = st.pop();
      if (n) { const o = n * 4, h = nb[o + 3] * 2 + r; if (Math.abs(x - nb[o]) > h || Math.abs(y - nb[o + 1]) > h || Math.abs(z - nb[o + 2]) > h) continue }
      for (let t = nhd[n]; t >= 0; t = tx[t]) if (this._touch(t, x, y, z, r2)) out.push(t);
      if (nch[n] >= 0) for (let i = 0; i < 8; i++) st.push(nch[n] + i);
    }
    return out;
  }

  /** Vertici entro r, con il peso morbido (1 − d²/r²)²: pieno al centro, zero al bordo, senza scalino. */
  _gather(x, y, z, r) {
    const {idx, pos: p, vm} = this, T = this._sphere(x, y, z, r), k = ++this.tok, V = [], W = [], r2 = r * r;
    for (const t of T) for (let j = t * 3; j < t * 3 + 3; j++) {
      const v = idx[j]; if (vm[v] === k) continue; vm[v] = k;
      const s = 1 - ((p[v * 3] - x) ** 2 + (p[v * 3 + 1] - y) ** 2 + (p[v * 3 + 2] - z) ** 2) / r2;
      if (s > 0) { V.push(v); W.push(s * s) }
    }
    return {V, W};
  }

  /* ================================================================ dettaglio dinamico */
  /** Lato più lungo del triangolo: torna la posizione, la lunghezza² sta in this.l2. */
  _longest(t) {
    const {idx, pos: p} = this; let k = 0, m = -1;
    for (let j = 0; j < 3; j++) {
      const a = idx[t * 3 + j] * 3, b = idx[t * 3 + (j + 1) % 3] * 3, l = (p[a] - p[b]) ** 2 + (p[a + 1] - p[b + 1]) ** 2 + (p[a + 2] - p[b + 2]) ** 2;
      if (l > m) { m = l; k = j }
    }
    this.l2 = m; return k;
  }
  /** Normale unitaria del triangolo t, in o. */
  _face(t, o) {
    const {idx, pos: p} = this, a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], wx = p[c] - p[a], wy = p[c + 1] - p[a + 1], wz = p[c + 2] - p[a + 2];
    const x = uy * wz - uz * wy, y = uz * wx - ux * wz, z = ux * wy - uy * wx, l = Math.sqrt(x * x + y * y + z * z) || 1;
    o[0] = x / l; o[1] = y / l; o[2] = z / l; return o;
  }
  /**
   * Normale liscia in v, vista da una faccia con normale ref. Di solito è quella già pronta (la superficie che si vede);
   * se in v passa uno spigolo vivo si rifà solo con le facce dalla parte di ref, pesate con l'angolo.
   */
  _smooth(v, ref, o) {
    const {idx, pos: p, nrm: n, head, nxt} = this, f = this.f3 || (this.f3 = [0, 0, 0]); let x = 0, y = 0, z = 0, edge = false;
    for (let q = head[v]; q >= 0 && !edge; q = nxt[q]) { this._face((q / 3) | 0, f); edge = f[0] * ref[0] + f[1] * ref[1] + f[2] * ref[2] < CREASE }
    if (!edge) { o[0] = n[v * 3]; o[1] = n[v * 3 + 1]; o[2] = n[v * 3 + 2]; return true }
    for (let q = head[v]; q >= 0; q = nxt[q]) {
      const t = (q / 3) | 0; this._face(t, f);
      if (f[0] * ref[0] + f[1] * ref[1] + f[2] * ref[2] < CREASE) continue;
      const i = t * 3, a = idx[q === i + 2 ? i : q + 1] * 3, b = idx[q === i ? i + 2 : q - 1] * 3, c = v * 3;
      const ux = p[a] - p[c], uy = p[a + 1] - p[c + 1], uz = p[a + 2] - p[c + 2], wx = p[b] - p[c], wy = p[b + 1] - p[c + 1], wz = p[b + 2] - p[c + 2];
      const w = Math.acos(Math.max(-1, Math.min(1, (ux * wx + uy * wy + uz * wz) / (Math.sqrt((ux * ux + uy * uy + uz * uz) * (wx * wx + wy * wy + wz * wz)) || 1))));
      x += f[0] * w; y += f[1] * w; z += f[2] * w;
    }
    const l = Math.sqrt(x * x + y * y + z * z); if (!l) return false;
    o[0] = x / l; o[1] = y / l; o[2] = z / l; return true;
  }
  /** Punto di mezzo di a–b sulla superficie curva (triangoli PN): scostamento dalla corda e normale. Zero sul piano; null sugli spigoli. */
  _bulge(a, b, T) {
    const r = [0, 0, 0], f = [0, 0, 0], na = [0, 0, 0], nb = [0, 0, 0], p = this.pos;
    for (const t of T) { this._face(t, f); if (r[0] || r[1] || r[2]) { if (f[0] * r[0] + f[1] * r[1] + f[2] * r[2] < CREASE) return null } r[0] += f[0]; r[1] += f[1]; r[2] += f[2] }
    const l = Math.hypot(...r); if (!l) return null; r[0] /= l; r[1] /= l; r[2] /= l;
    if (!this._smooth(a, r, na) || !this._smooth(b, r, nb)) return null;
    const dx = p[b * 3] - p[a * 3], dy = p[b * 3 + 1] - p[a * 3 + 1], dz = p[b * 3 + 2] - p[a * 3 + 2];
    const wa = (dx * na[0] + dy * na[1] + dz * na[2]) / 8, wb = -(dx * nb[0] + dy * nb[1] + dz * nb[2]) / 8;
    return [-(wa * na[0] + wb * nb[0]), -(wa * na[1] + wb * nb[1]), -(wa * na[2] + wb * nb[2]), na[0] + nb[0], na[1] + nb[1], na[2] + nb[2]];
  }
  /** Divide a metà il lato a–b in tutti i triangoli che lo usano. I triangoli toccati finiscono in out. */
  _split(a, b, out) {
    const T = [];
    for (let q = this.head[a]; q >= 0; q = this.nxt[q]) { const t = (q / 3) | 0, i = t * 3; if (this.idx[i] === b || this.idx[i + 1] === b || this.idx[i + 2] === b) T.push(t) }
    const s = this._bulge(a, b, T);
    this._grow(this.nv + 1, this.nt + T.length);
    const {idx} = this, m = this.nv++; 
    const mid = A => { for (let j = 0; j < 3; j++) A[m * 3 + j] = (A[a * 3 + j] + A[b * 3 + j]) / 2 };
    mid(this.pos); if (s) for (let j = 0; j < 3; j++) this.pos[m * 3 + j] += s[j];
    mid(this.nrm); if (s) for (let j = 0; j < 3; j++) this.nrm[m * 3 + j] = s[3 + j];
    const w = Math.hypot(this.nrm[m * 3], this.nrm[m * 3 + 1], this.nrm[m * 3 + 2]) || 1; for (let j = 0; j < 3; j++) this.nrm[m * 3 + j] /= w;
    this.dV[(m / PAGE) | 0] = 1; if (this.col) mid(this.col); for (const l of this.layers) mid(l.d);
    if (this.mask) { this.mask[m] = (this.mask[a] + this.mask[b]) / 2; this.dM[(m / PAGE) | 0] = 1 }
    this.head[m] = -1; this.vm[m] = 0; this.vs[m] = 0; this.vg[m] = this.vg[a] === this.vg[b] ? this.vg[a] : 0;
    for (const t of T) {
      this._keepTri(t);
      const n = this.nt++, i = t * 3, o = n * 3;
      for (let j = 0; j < 3; j++) idx[o + j] = idx[i + j] === a ? m : idx[i + j];        // copia con a → m
      const kb = idx[i] === b ? i : idx[i + 1] === b ? i + 1 : i + 2;
      this._unlink(kb); idx[kb] = m; this._link(kb);                                     // l'originale con b → m
      for (let j = 0; j < 3; j++) this._link(o + j);
      this._rem(t); this._ins(t); this._ins(n);
      this.tm[n] = 0; this.ts[n] = 0;
      this.dT[(t / PAGE) | 0] = 1; this.dT[(n / PAGE) | 0] = 1;
      out.push(t, n);
    }
  }
  /** Divide partendo da t: se il vicino oltre il lato più lungo ne ha uno ancora più lungo si divide prima quello (niente schegge). */
  _lepp(t, out) {
    for (let g = 0; ; g++) {
      const k = this._longest(t), L = this.l2 * (1 + 1e-5), a = this.idx[t * 3 + k], b = this.idx[t * 3 + (k + 1) % 3];
      let next = -1;
      if (g < 200) for (let q = this.head[a]; q >= 0; q = this.nxt[q]) {
        const u = (q / 3) | 0, i = u * 3;
        if (u !== t && (this.idx[i] === b || this.idx[i + 1] === b || this.idx[i + 2] === b)) { this._longest(u); if (this.l2 > L) { next = u; break } }
      }
      if (next < 0) { this._split(a, b, out); return }
      t = next;
    }
  }
  /** Infittisce i triangoli della lista finché il lato più lungo sta sotto det × 1,35; ok(t) dice chi conta. */
  _refine(T, det, ok) {
    const lim = (det * 1.35) ** 2, st = T.slice();
    while (st.length) {
      const t = st.pop(); this._longest(t);
      if (this.l2 <= lim || !ok(t)) continue;
      const m = this.mask;   // riletta ogni volta: crescendo, l'array cambia
      if (m && m[this.idx[t * 3]] > 0.99 && m[this.idx[t * 3 + 1]] > 0.99 && m[this.idx[t * 3 + 2]] > 0.99) continue;   // protetto: non serve
      if (this.nt + 4 > this.maxTri) { this.full = true; break }
      st.push(t); this._lepp(t, st);
    }
  }

  /** Infittisce sotto il pennello e appena oltre: così i vertici che si muovono hanno attorno solo triangoli già fini. */
  _refineAt(x, y, z, r, det) { const R = r + det; this._refine(this._sphere(x, y, z, R), det, t => this._touch(t, x, y, z, R * R)) }

  /* ================================================================ tratti e cronologia */
  /** Inizio di un tratto (dito giù). Torna false se qui quel pennello non può lavorare (livello quasi spento, gomma sulla base). */
  begin(tool) {
    const L = MASK_TOOLS.has(tool) ? null : this.act;
    if ((L && L.a < 0.1) || (tool === 'gomma' && !L)) return false;
    this.stTok++;
    this.stroke = {nv0: this.nv, nt0: this.nt, L, v: [], p: [], m: [], d: [], t: [], ti: []};
    this.full = false;
    return true;
  }
  _keep(V) {
    const s = this.stroke, k = this.stTok, {pos: p, mask: m, vs} = this, d = s.L && s.L.d;
    for (const v of V) if (v < s.nv0 && vs[v] !== k) {
      vs[v] = k; s.v.push(v); s.p.push(p[v * 3], p[v * 3 + 1], p[v * 3 + 2]);
      if (m) s.m.push(m[v]); if (d) s.d.push(d[v * 3], d[v * 3 + 1], d[v * 3 + 2]);
    }
  }
  _keepTri(t) {
    const s = this.stroke, i = t * 3;
    if (s && t < s.nt0 && this.ts[t] !== this.stTok) { this.ts[t] = this.stTok; s.t.push(t); s.ti.push(this.idx[i], this.idx[i + 1], this.idx[i + 2]) }
  }
  /** Fine del tratto. Torna true se è cambiato qualcosa. */
  end() {
    const s = this.stroke; if (!s) return false;
    if (s.grab) this._grabEnd(s.grab);
    this.stroke = null;
    if (!s.v.length && this.nt === s.nt0) return false;
    this._push({k: 'tratto', nv0: s.nv0, nt0: s.nt0, L: s.L, v: Int32Array.from(s.v), t: Int32Array.from(s.t),
      pre: {p: Float32Array.from(s.p), m: s.m.length ? Float32Array.from(s.m) : null, d: s.d.length ? Float32Array.from(s.d) : null, ti: Uint32Array.from(s.ti)}});
    return true;
  }
  /** Tratto non voluto (secondo dito): si torna a prima, senza lasciare traccia nella cronologia. */
  cancel() {
    const s = this.stroke; this.stroke = null; if (!s) return;
    this._back({nv0: s.nv0, nt0: s.nt0, L: s.L, v: s.v, t: s.t, pre: {p: s.p, m: s.m.length ? s.m : null, d: s.d.length ? s.d : null, ti: s.ti}}, false);
  }
  _push(e) {
    this.redoList = []; this.undoList.push(e);
    const size = u => u.v ? u.v.length * 28 + u.t.length * 16 : u.m ? u.m.byteLength : 64;
    let tot = 0; for (const u of this.undoList) tot += size(u);
    while (this.undoList.length > 60 || (tot > 120e6 && this.undoList.length > 1)) tot -= size(this.undoList.shift());
  }
  _put3(e, s) {   // rimette posizioni, protezione e livello dei vertici ricordati
    const {pos: p, mask: m} = this, d = e.L && s.d ? e.L.d : null;
    for (let i = 0; i < e.v.length; i++) {
      const v = e.v[i];
      for (let j = 0; j < 3; j++) { p[v * 3 + j] = s.p[i * 3 + j]; if (d) d[v * 3 + j] = s.d[i * 3 + j] }
      if (s.m && m) { m[v] = s.m[i]; this.dM[(v / PAGE) | 0] = 1 }
    }
  }
  _tris(list, ti, on) {   // stacca (on = false) o rimette con altri vertici i triangoli della lista
    for (let i = 0; i < list.length; i++) {
      const t = list[i], c = t * 3;
      for (let j = 0; j < 3; j++) { if (on) this.idx[c + j] = ti[i * 3 + j]; on ? this._link(c + j) : this._unlink(c + j) }
      if (!on) this._rem(t);
      this.dT[(t / PAGE) | 0] = 1;
    }
  }
  _back(e, keep) {
    const {nv0, nt0} = e, tail = []; for (let t = nt0; t < this.nt; t++) tail.push(t);
    if (keep && !e.post) {
      const n = e.v.length, q = {nv: this.nv, nt: this.nt, p: new Float32Array(n * 3), m: e.pre.m ? new Float32Array(n) : null, d: e.pre.d ? new Float32Array(n * 3) : null,
        ti: new Uint32Array(e.t.length * 3), idx: this.idx.slice(nt0 * 3, this.nt * 3), pos: this.pos.slice(nv0 * 3, this.nv * 3), col: this.col && this.col.slice(nv0 * 3, this.nv * 3),
        mask: this.mask && this.mask.slice(nv0, this.nv), lay: this.layers.map(l => l.d.slice(nv0 * 3, this.nv * 3))};
      for (let i = 0; i < n; i++) { const v = e.v[i]; if (q.m) q.m[i] = this.mask[v]; for (let j = 0; j < 3; j++) { q.p[i * 3 + j] = this.pos[v * 3 + j]; if (q.d) q.d[i * 3 + j] = e.L.d[v * 3 + j] } }
      for (let i = 0; i < e.t.length; i++) for (let j = 0; j < 3; j++) q.ti[i * 3 + j] = this.idx[e.t[i] * 3 + j];
      e.post = q;
    }
    this._tris(tail, null, false); this._tris(e.t, null, false);
    this.nt = nt0; this.nv = nv0;
    this._put3(e, e.pre); this._tris(e.t, e.pre.ti, true);
    this._settle(e.v, e.t);
  }
  _forth(e) {
    const q = e.post, tail = [];
    this._tris(e.t, null, false);
    this._grow(q.nv, q.nt);
    this.pos.set(q.pos, e.nv0 * 3); if (this.col && q.col) this.col.set(q.col, e.nv0 * 3);
    if (this.mask) { if (q.mask) this.mask.set(q.mask, e.nv0); else this.mask.fill(0, e.nv0, q.nv); for (let v = e.nv0; v < q.nv; v += 1) this.dM[(v / PAGE) | 0] = 1 }
    this.layers.forEach((l, i) => l.d.set(q.lay[i], e.nv0 * 3));
    for (let v = e.nv0; v < q.nv; v++) { this.head[v] = -1; this.dV[(v / PAGE) | 0] = 1 }
    for (let t = e.nt0; t < q.nt; t++) tail.push(t);
    this.nv = q.nv; this.nt = q.nt;
    this._put3(e, q); this._tris(e.t, q.ti, true); this._tris(tail, q.idx, true);
    this._settle(e.v, e.t.length ? [...e.t, ...tail] : tail);
  }
  _settle(v, t) {   // octree dei triangoli rimessi, poi normali di tutto quello che si è mosso
    for (const x of t) this._ins(x);
    const V = Array.from(v); for (const x of t) V.push(this.idx[x * 3], this.idx[x * 3 + 1], this.idx[x * 3 + 2]);
    this._after(V);
  }
  undo() {
    const e = this.undoList.pop(); if (!e) return null;
    if (e.k === 'tratto') this._back(e, true);
    else if (e.k === 'dose') this._dose(e.L, e.a);
    else if (e.k === 'velo') this._maskSwap(e);
    else if (e.k === 'nuovo') this._drop(e.L);
    else { this.layers.splice(e.i, 0, this._fit(e.L)); if (e.k === 'via') this._dose(e.L, e.a); this.act = e.L }   // «via», «unito»
    this.redoList.push(e); return e;
  }
  redo() {
    const e = this.redoList.pop(); if (!e) return null;
    if (e.k === 'tratto') this._forth(e);
    else if (e.k === 'dose') this._dose(e.L, e.b);
    else if (e.k === 'velo') this._maskSwap(e);
    else if (e.k === 'nuovo') { this.layers.push(this._fit(e.L)); this.act = e.L }
    else { if (e.k === 'via') this._dose(e.L, 0); this._drop(e.L) }
    this.undoList.push(e); return e;
  }

  /* ================================================================ livelli */
  _fit(l) { if (l.d.length < this.capV * 3) l.d = grown(l.d, this.capV * 3); return l }
  _drop(l) { this.layers.splice(this.layers.indexOf(l), 1); if (this.act === l) this.act = null }
  /** Cambia l'intensità di un livello e sposta i vertici di conseguenza. */
  _dose(l, a) {
    const {pos: p} = this, d = l.d, k = a - l.a, V = []; l.a = a;
    if (!k) return;
    for (let v = 0; v < this.nv; v++) { const i = v * 3; if (d[i] || d[i + 1] || d[i + 2]) { p[i] += k * d[i]; p[i + 1] += k * d[i + 1]; p[i + 2] += k * d[i + 2]; V.push(v) } }
    this._after(V);
  }
  addLayer(name) {
    const L = {name, a: 1, d: new Float32Array(this.capV * 3)};
    this.layers.push(L); this.act = L; this._push({k: 'nuovo', L}); return L;
  }
  /** Mentre il cursore scorre: solo anteprima. doseEnd() la scrive nella cronologia. */
  dose(l, a) { if (l.a0 === undefined) l.a0 = l.a; this._dose(l, a) }
  doseEnd(l) { const a = l.a0; delete l.a0; if (a !== undefined && a !== l.a) this._push({k: 'dose', L: l, a, b: l.a}) }
  /** Toglie il livello e quello che contiene. */
  removeLayer(l) { const i = this.layers.indexOf(l), a = l.a; this._dose(l, 0); this._drop(l); this._push({k: 'via', L: l, i, a}) }
  /** Il livello diventa parte della base, con l'intensità che ha adesso. */
  mergeLayer(l) { const i = this.layers.indexOf(l); this._drop(l); this._push({k: 'unito', L: l, i}) }

  /* ================================================================ protezione */
  maskEnsure() { if (!this.mask) this.mask = new Float32Array(this.capV) }
  maskAny() { const m = this.mask; if (m) for (let v = 0; v < this.nv; v++) if (m[v] > 0) return true; return false }
  _maskAll(f) {
    this.maskEnsure(); this._push({k: 'velo', m: this.mask.slice(0, this.nv)});
    for (let v = 0; v < this.nv; v++) this.mask[v] = f(this.mask[v]);
    this.dM.fill(1);
  }
  _maskSwap(e) { const m = this.mask.slice(0, this.nv); this.mask.set(e.m); e.m = m; this.dM.fill(1) }
  maskInvert() { this._maskAll(x => 1 - x) }
  maskClear() { this._maskAll(() => 0) }

  /* ================================================================ pennelli */
  /** Spostamenti D (3 per vertice) applicati ai vertici V, anche sul livello attivo. */
  _apply(V, D) {
    const p = this.pos, L = this.stroke.L, d = L && L.d, k = L ? 1 / L.a : 0;
    for (let i = 0; i < V.length; i++) for (let j = 0; j < 3; j++) { const x = D[i * 3 + j], o = V[i] * 3 + j; p[o] += x; if (d) d[o] += x * k }
  }

  /**
   * Un colpo nel punto (x, y, z) con la normale (nx, ny, nz). r raggio, k forza 0..1, det lato dei triangoli
   * voluto sotto il pennello (0 = dettaglio dinamico spento).
   */
  dab(tool, x, y, z, nx, ny, nz, r, k, det = 0) {
    if (det > 0 && REFINES.has(tool)) this._refineAt(x, y, z, r, det);
    if (MASK_TOOLS.has(tool)) this.maskEnsure();
    let {V, W} = this._gather(x, y, z, r);
    const {pos: p, nrm: n, mask: m} = this;
    if (MASK_TOOLS.has(tool)) {
      this._keep(V);
      const s = (tool === 'proteggi' ? 1.5 : -1.5) * k;
      for (let i = 0; i < V.length; i++) { const v = V[i]; m[v] = Math.max(0, Math.min(1, m[v] + s * W[i])); this.dM[(v / PAGE) | 0] = 1 }
      return;
    }
    if (m || ONE_SIDE.has(tool)) {   // zone protette e, sui lembi sottili, il lato opposto: fuori
      const V2 = [], W2 = [], one = ONE_SIDE.has(tool);
      for (let i = 0; i < V.length; i++) {
        const v = V[i]; let w = W[i]; if (m) w *= 1 - m[v];
        if (one) w *= Math.max(0, Math.min(1, (n[v * 3] * nx + n[v * 3 + 1] * ny + n[v * 3 + 2] * nz + 0.5) * 2.5));
        if (w > 1e-6) { V2.push(v); W2.push(w) }
      }
      V = V2; W = W2;
    }
    if (!V.length) return;
    this._keep(V);
    const N = V.length, D = new Float64Array(N * 3);
    // piano medio della zona: centro e normale pesati
    let cx = 0, cy = 0, cz = 0, ax = 0, ay = 0, az = 0, sw = 0;
    if (tool === 'spiana' || tool === 'argilla' || tool === 'incidi') {
      for (let i = 0; i < N; i++) {
        const v = V[i] * 3, w = W[i];
        cx += p[v] * w; cy += p[v + 1] * w; cz += p[v + 2] * w; ax += n[v] * w; ay += n[v + 1] * w; az += n[v + 2] * w; sw += w;
      }
      cx /= sw; cy /= sw; cz /= sw;
      const l = Math.hypot(ax, ay, az) || 1; ax /= l; ay /= l; az /= l;
    }
    if (tool === 'spiana' || tool === 'argilla') {
      // argilla: il piano sta un po' sopra la superficie e spinge su solo ciò che c'è sotto (strato piatto di creta)
      const lift = tool === 'argilla' ? r * 0.1 : 0;
      for (let i = 0; i < N; i++) {
        const v = V[i] * 3, d = (p[v] - cx) * ax + (p[v + 1] - cy) * ay + (p[v + 2] - cz) * az - lift;
        if (lift && d > 0) continue;
        const f = -k * W[i] * 0.5 * d; D[i * 3] = ax * f; D[i * 3 + 1] = ay * f; D[i * 3 + 2] = az * f;
      }
    } else if (tool === 'gonfia' || tool === 'scava') {
      const s = (tool === 'gonfia' ? 1 : -1) * k * r * 0.06;
      for (let i = 0; i < N; i++) { const v = V[i] * 3, f = s * W[i]; D[i * 3] = n[v] * f; D[i * 3 + 1] = n[v + 1] * f; D[i * 3 + 2] = n[v + 2] * f }
    } else if (tool === 'pizzica' || tool === 'incidi') {
      // pizzica stringe verso il tratto; incidi in più affonda, con un peso più appuntito: un solco netto
      const g = tool === 'incidi', qx = g ? ax : nx, qy = g ? ay : ny, qz = g ? az : nz;
      for (let i = 0; i < N; i++) {
        const v = V[i] * 3, w = W[i]; let dx = x - p[v], dy = y - p[v + 1], dz = z - p[v + 2];
        const dn = dx * qx + dy * qy + dz * qz, f = k * w * 0.25, s = g ? -k * r * 0.12 * w * w : 0;   // solo la parte lungo la superficie
        D[i * 3] = (dx - qx * dn) * f + qx * s; D[i * 3 + 1] = (dy - qy * dn) * f + qy * s; D[i * 3 + 2] = (dz - qz * dn) * f + qz * s;
      }
    } else if (tool === 'gomma') {
      const L = this.stroke.L;
      for (let i = 0; i < N; i++) { const f = -L.a * Math.min(1, k * W[i]); for (let j = 0; j < 3; j++) D[i * 3 + j] = L.d[V[i] * 3 + j] * f }
    } else {
      // leviga e definisci: differenza dalla media dei vicini. Sulle mesh fitte leviga ripassa, sennò non si vedrebbe
      const {idx, head, nxt} = this, times = tool === 'leviga' ? Math.max(1, Math.min(5, Math.round(Math.sqrt(N) / 26))) : 1;
      for (let it = 0; it < times; it++) {
        for (let i = 0; i < N; i++) {
          const v = V[i], o = v * 3; let mx = 0, my = 0, mz = 0, c = 0;
          for (let q = head[v]; q >= 0; q = nxt[q]) {
            const t = q - q % 3, a = idx[q === t + 2 ? t : q + 1] * 3, b = idx[q === t ? t + 2 : q - 1] * 3;
            mx += p[a] + p[b]; my += p[a + 1] + p[b + 1]; mz += p[a + 2] + p[b + 2]; c += 2;
          }
          if (!c) continue;
          const lx = mx / c - p[o], ly = my / c - p[o + 1], lz = mz / c - p[o + 2];
          if (tool === 'leviga') { const f = k * W[i] * 0.8; D[i * 3] = lx * f; D[i * 3 + 1] = ly * f; D[i * 3 + 2] = lz * f }
          else {
            // definisci: allontana dalla media SOLO lungo la normale (accentua il rilievo senza far scorrere i punti)
            const f = -k * W[i] * 0.35 * (lx * n[o] + ly * n[o + 1] + lz * n[o + 2]);
            D[i * 3] = n[o] * f; D[i * 3 + 1] = n[o + 1] * f; D[i * 3 + 2] = n[o + 2] * f;
          }
        }
        if (it < times - 1) this._apply(V, D);
      }
    }
    this._apply(V, D);
    this._after(V);
  }

  /** Sposta: afferra la zona attorno a (x, y, z); sx = piano di simmetria (null = senza). Torna false se non c'è niente da prendere. */
  grab(x, y, z, r, det = 0, sx = null) {
    const at = [[x, y, z]]; if (sx !== null) at.push([2 * sx - x, y, z]);
    if (det > 0) for (const c of at) this._refineAt(...c, r, det);
    const where = new Map(), V = [], A = [], B = [], m = this.mask;
    at.forEach((c, s) => {
      const g = this._gather(...c, r);
      g.V.forEach((v, i) => {
        let j = where.get(v); if (j === undefined) { j = V.length; where.set(v, j); V.push(v); A.push(0); B.push(0) }
        (s ? B : A)[j] = g.W[i] * (m ? 1 - m[v] : 1);
      });
    });
    if (!V.length) return false;
    this._keep(V);
    const L = this.stroke.L, P0 = new Float32Array(V.length * 3), D0 = L ? new Float32Array(V.length * 3) : null;
    for (let i = 0; i < V.length; i++) for (let j = 0; j < 3; j++) { P0[i * 3 + j] = this.pos[V[i] * 3 + j]; if (L) D0[i * 3 + j] = L.d[V[i] * 3 + j] }
    this.stroke.grab = {V, A, B, P0, D0, det};
    return true;
  }
  /** Spostamento totale dall'inizio della presa: si riparte sempre dalle posizioni iniziali, quindi niente deriva. */
  grabTo(dx, dy, dz) {
    const g = this.stroke && this.stroke.grab; if (!g) return;
    const {V, A, B, P0, D0} = g, p = this.pos, L = this.stroke.L, k = L ? 1 / L.a : 0, d = [dx, dy, dz];
    for (let i = 0; i < V.length; i++) for (let j = 0; j < 3; j++) {
      const s = d[j] * (j ? A[i] + B[i] : A[i] - B[i]), o = V[i] * 3 + j;
      p[o] = P0[i * 3 + j] + s; if (L) L.d[o] = D0[i * 3 + j] + s * k;
    }
    this._after(V, false);   // l'octree si sistema alla fine: durante la presa non si cerca niente
  }
  _grabEnd(g) {
    this._after(g.V);
    if (!(g.det > 0)) return;
    // dove la superficie si è stirata i triangoli si sono allungati: si infittiscono (solo la parte afferrata)
    const k = ++this.gTok, vg = this.vg, tm = this.tm, T = []; for (const v of g.V) vg[v] = k;
    const q = ++this.tok;
    for (const v of g.V) for (let c = this.head[v]; c >= 0; c = this.nxt[c]) { const t = (c / 3) | 0; if (tm[t] !== q) { tm[t] = q; T.push(t) } }
    this._refine(T, g.det, t => { const i = t * 3; return (this.vg[this.idx[i]] === k) + (this.vg[this.idx[i + 1]] === k) + (this.vg[this.idx[i + 2]] === k) > 1 });
  }
}
