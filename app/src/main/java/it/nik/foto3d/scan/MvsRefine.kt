package it.nik.foto3d.scan

import it.nik.foto3d.mesh.Mesh
import java.util.Random
import java.util.stream.IntStream
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Rifinitura multivista per coerenza fra le foto (Kotlin puro: si prova anche sul PC).
 *
 * Idea presa dalla fotogrammetria densa vera (il passo «RefineMesh» di OpenMVS, che l'app Android
 * «Photos to 3D Model Offline» di yeicor porta sul telefono), rifatta qui da zero e adattata allo scanner:
 * le pose delle foto chiave le dà già ARCore, quindi non serve ricostruire le camere, basta usarle.
 *
 * Per ogni vertice della superficie si prova a spostarlo lungo la sua normale (avanti e indietro, al massimo
 * 1,5 voxel) e si guarda un quadratino di superficie 5×5 attorno a lui: proiettato nella foto che lo vede meglio
 * e in altre 4 foto prese da angolazioni diverse, deve mostrare la stessa trama. La posizione dove le foto
 * «combaciano» di più (correlazione normalizzata, NCC: indifferente a esposizione e bilanciamento) è quella
 * vera. È geometria misurata dal confronto fra foto, non stimata da una rete: niente forme inventate.
 *
 * Protezioni:
 *  - le pose di ARCore hanno qualche millimetro di errore, che sposterebbe la superficie nel verso sbagliato:
 *    prima di tutto ogni foto si riallinea al modello con un piccolo spostamento dell'immagine (al massimo
 *    4 pixel), cercato confrontandola con la media delle altre foto;
 *  - si tiene uno spostamento solo dove la trama c'è (superfici lisce e uniformi restano come sono), le foto
 *    sono d'accordo (NCC ≥ 0,5) e il massimo è dentro l'intervallo provato;
 *  - gli spostamenti si raccordano fra vertici vicini, pesati dalla fiducia: niente punte isolate;
 *  - alla fine la coerenza fra le foto si misura di nuovo: se non è migliorata, la mesh torna com'era.
 * Visibilità vera: ogni foto ha la sua mappa di profondità della mesh (z-buffer), così una parte nascosta
 * non viene «vista» attraverso l'oggetto.
 */
object MvsRefine {
    /**
     * Una foto chiave in scala di grigi (0..255, riga per riga). Intrinseci riferiti a [w] × [h]. [pose] =
     * camera → mondo, 4×4 per colonne, convenzione OpenGL (la camera guarda verso -Z, Y in alto), metri.
     */
    class View(val gray: ByteArray, val w: Int, val h: Int, val fx: Float, val fy: Float, val cx: Float, val cy: Float,
               val pose: FloatArray) {
        /** Correzione della posa come spostamento dell'immagine, in pixel (trovata da [align]). */
        var du = 0f; var dv = 0f
        internal var zb = FloatArray(0); internal var zw = 0; internal var zh = 0

        /** Pixel (u, v) e profondità lungo -Z del punto (x, y, z); profondità ≤ 0 = dietro la camera. */
        internal fun project(x: Float, y: Float, z: Float, out: FloatArray) {
            val p = pose
            val dx = x - p[12]; val dy = y - p[13]; val dz = z - p[14]
            val xc = p[0] * dx + p[1] * dy + p[2] * dz
            val yc = p[4] * dx + p[5] * dy + p[6] * dz
            val d = -(p[8] * dx + p[9] * dy + p[10] * dz)
            out[2] = d
            if (d <= 1e-6f) { out[0] = -1e9f; out[1] = -1e9f; return }
            out[0] = cx + fx * xc / d + du
            out[1] = cy - fy * yc / d + dv
        }

        /** Grigio bilineare; il pixel (i, j) ha il centro in (i + 0,5; j + 0,5). NaN fuori dall'immagine. */
        internal fun sample(u: Float, v: Float): Float {
            val x = u - 0.5f; val y = v - 0.5f
            if (!(x >= 0f && y >= 0f && x < w - 1.001f && y < h - 1.001f)) return Float.NaN
            val i = x.toInt(); val j = y.toInt(); val a = x - i; val b = y - j
            val o = j * w + i
            val g00 = (gray[o].toInt() and 0xFF).toFloat(); val g10 = (gray[o + 1].toInt() and 0xFF).toFloat()
            val g01 = (gray[o + w].toInt() and 0xFF).toFloat(); val g11 = (gray[o + w + 1].toInt() and 0xFF).toFloat()
            return (g00 * (1 - a) + g10 * a) * (1 - b) + (g01 * (1 - a) + g11 * a) * b
        }

        /** Il punto (proiettato in u, v con profondità d) è il primo visto dalla camera in quella direzione? */
        internal fun visible(u: Float, v: Float, d: Float, tol: Float): Boolean {
            if (zw == 0) return true
            val i = ((u - du) / ZB_SCALE).toInt(); val j = ((v - dv) / ZB_SCALE).toInt()
            if (i < 0 || j < 0 || i >= zw || j >= zh) return false
            var zmin = Float.MAX_VALUE
            // minimo su 2×2: i triangoli sottili non lasciano buchi che farebbero vedere attraverso
            for (jj in j..min(zh - 1, j + 1)) for (ii in i..min(zw - 1, i + 1)) zmin = min(zmin, zb[jj * zw + ii])
            return zmin == Float.MAX_VALUE || d <= zmin + tol
        }
    }

    class Out(
        /** Quota dei vertici in cui le foto hanno dato una misura affidabile (0..1). */
        val accepted: Float,
        /** Spostamento medio dei vertici, in mm. */
        val meanShiftMm: Float,
        /** Correzione media delle pose, in pixel. */
        val viewShiftPx: Float,
        /** Coerenza fra le foto prima e dopo (NCC medio, -1..1). */
        val scoreBefore: Float, val scoreAfter: Float,
        /** false = non migliorava: mesh lasciata com'era. */
        val applied: Boolean,
    )

    private const val ZB_SCALE = 2f      // z-buffer a metà risoluzione: basta per la visibilità
    private const val PATCH = 2          // quadratino (2·PATCH+1)² = 5×5
    private const val STEPS = 6          // spostamenti provati per lato: 2·STEPS+1
    private const val MAX_NB = 4         // foto di confronto per vertice
    private const val MIN_ANGLE_COS = 0.9945f   // almeno ~6° fra i raggi: senza parallasse il confronto non misura la profondità
    private const val MIN_NCC = 0.5f
    private const val MIN_TEXTURE = 2.5f // deviazione standard minima del grigio nel quadratino (0..255)

    /**
     * Rifinisce [m] in loco (posizioni in metri, stesso mondo delle pose). [step] = voxel del volume da cui viene
     * la mesh: decide quanto si può spostare un vertice (1,5 voxel al primo giro, metà al secondo).
     */
    fun run(m: Mesh, views: List<View>, step: Float, passes: Int = 2, progress: (Float) -> Unit = {}): Out {
        if (views.size < 3 || m.vCount < 10) return Out(0f, 0f, 0f, 0f, 0f, false)
        val orig = m.pos.copyOf()
        val adj = adjacency(m)
        val total = 1 + passes * 2
        var done = 0
        fun tick(f: Float) = progress(((done + f) / total).coerceIn(0f, 1f))

        zbuffers(m, views)
        align(m, views, step, 3) { tick(it) }
        done++
        val before = consistency(m, views, step)
        var acc = 0f
        var range = 1.5f * step
        for (pass in 0 until passes) {
            zbuffers(m, views)
            acc = sweep(m, views, adj, range, step) { tick(it) }
            done++
            zbuffers(m, views)
            align(m, views, step, 2) { tick(it) }
            done++
            range *= 0.5f
        }
        val after = consistency(m, views, step)
        val applied = after > before + 0.002f
        var sum = 0.0
        for (v in 0 until m.vCount) {
            val dx = m.pos[v * 3] - orig[v * 3]; val dy = m.pos[v * 3 + 1] - orig[v * 3 + 1]; val dz = m.pos[v * 3 + 2] - orig[v * 3 + 2]
            sum += sqrt(dx * dx + dy * dy + dz * dz)
        }
        if (!applied) System.arraycopy(orig, 0, m.pos, 0, orig.size)
        views.forEach { it.zb = FloatArray(0); it.zw = 0; it.zh = 0 }
        val shiftPx = views.map { sqrt(it.du * it.du + it.dv * it.dv) }.average().toFloat()
        progress(1f)
        return Out(acc, (sum / m.vCount * 1000.0).toFloat(), shiftPx, before, after, applied)
    }

    // ------------------------------------------------------------------ visibilità

    /** Mappa di profondità della mesh per ogni foto (rasterizzazione a metà risoluzione, minimo per pixel). */
    internal fun zbuffers(m: Mesh, views: List<View>) {
        IntStream.range(0, views.size).parallel().forEach { q ->
            val vw = views[q]
            val zw = max(1, (vw.w / ZB_SCALE).toInt()); val zh = max(1, (vw.h / ZB_SCALE).toInt())
            val zb = if (vw.zb.size == zw * zh) vw.zb.also { java.util.Arrays.fill(it, Float.MAX_VALUE) }
                     else FloatArray(zw * zh) { Float.MAX_VALUE }
            // proiezione senza la correzione d'immagine: il z-buffer si legge togliendola (vedi visible)
            val sdu = vw.du; val sdv = vw.dv
            vw.du = 0f; vw.dv = 0f
            val pu = FloatArray(m.vCount); val pv = FloatArray(m.vCount); val pd = FloatArray(m.vCount)
            val t = FloatArray(3)
            for (v in 0 until m.vCount) {
                vw.project(m.pos[v * 3], m.pos[v * 3 + 1], m.pos[v * 3 + 2], t)
                pu[v] = t[0] / ZB_SCALE; pv[v] = t[1] / ZB_SCALE; pd[v] = t[2]
            }
            vw.du = sdu; vw.dv = sdv
            for (tr in 0 until m.tCount) {
                val a = m.idx[tr * 3]; val b = m.idx[tr * 3 + 1]; val c = m.idx[tr * 3 + 2]
                if (pd[a] <= 1e-3f || pd[b] <= 1e-3f || pd[c] <= 1e-3f) continue
                val x0 = pu[a]; val y0 = pv[a]; val x1 = pu[b]; val y1 = pv[b]; val x2 = pu[c]; val y2 = pv[c]
                val area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
                if (abs(area) < 1e-9f) continue
                val ix0 = max(0, floor(min(x0, min(x1, x2))).toInt()); val ix1 = min(zw - 1, floor(max(x0, max(x1, x2))).toInt())
                val iy0 = max(0, floor(min(y0, min(y1, y2))).toInt()); val iy1 = min(zh - 1, floor(max(y0, max(y1, y2))).toInt())
                if (ix0 > ix1 || iy0 > iy1) continue
                val inv = 1f / area
                for (y in iy0..iy1) {
                    val py = y + 0.5f
                    for (x in ix0..ix1) {
                        val px = x + 0.5f
                        val w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv
                        val w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv
                        val w2 = 1f - w0 - w1
                        if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue
                        val d = w0 * pd[a] + w1 * pd[b] + w2 * pd[c]
                        val o = y * zw + x
                        if (d < zb[o]) zb[o] = d
                    }
                }
            }
            vw.zb = zb; vw.zw = zw; vw.zh = zh
        }
    }

    // ------------------------------------------------------------------ scelta delle foto per un vertice

    /** Foto di riferimento (la più di fronte e vicina) e fino a [MAX_NB] foto con parallasse sufficiente. */
    private class Pick { var ref = -1; val nb = IntArray(MAX_NB); var nNb = 0 }

    private fun pick(views: List<View>, px: Float, py: Float, pz: Float, nx: Float, ny: Float, nz: Float, tol: Float,
                     minFacing: Float, t: FloatArray, score: FloatArray, order: Array<Int>, out: Pick) {
        out.ref = -1; out.nNb = 0
        var cnt = 0
        for (q in views.indices) {
            score[q] = 0f
            val vw = views[q]
            vw.project(px, py, pz, t)
            val d = t[2]
            if (d <= 0.02f) continue
            val u = t[0]; val v = t[1]
            if (u < 4f || v < 4f || u > vw.w - 5f || v > vw.h - 5f) continue
            val rx = px - vw.pose[12]; val ry = py - vw.pose[13]; val rz = pz - vw.pose[14]
            val l = sqrt(rx * rx + ry * ry + rz * rz)
            val facing = -(nx * rx + ny * ry + nz * rz) / l
            if (facing < minFacing) continue
            if (!vw.visible(u, v, d, tol)) continue
            score[q] = facing / d; cnt++
        }
        if (cnt < 2) return
        for (q in views.indices) order[q] = q
        order.sortWith(Comparator { a, b -> score[b].compareTo(score[a]) })
        val ref = order[0]
        if (score[ref] <= 0f) return
        out.ref = ref
        val rv = views[ref]
        var ax = px - rv.pose[12]; var ay = py - rv.pose[13]; var az = pz - rv.pose[14]
        val la = sqrt(ax * ax + ay * ay + az * az); ax /= la; ay /= la; az /= la
        for (k in 1 until views.size) {
            val q = order[k]
            if (score[q] <= 0f) break
            val qv = views[q]
            var bx = px - qv.pose[12]; var by = py - qv.pose[13]; var bz = pz - qv.pose[14]
            val lb = sqrt(bx * bx + by * by + bz * bz); bx /= lb; by /= lb; bz /= lb
            if (ax * bx + ay * by + az * bz > MIN_ANGLE_COS) continue
            out.nb[out.nNb++] = q
            if (out.nNb == MAX_NB) break
        }
    }

    // ------------------------------------------------------------------ ricerca lungo la normale

    private class Scratch(nViews: Int) {
        val t = FloatArray(3)
        val score = FloatArray(nViews)
        val order = Array(nViews) { it }
        val pick = Pick()
        val a = FloatArray((2 * PATCH + 1) * (2 * PATCH + 1))
        val b = FloatArray(a.size)
        val px = FloatArray(a.size); val py = FloatArray(a.size); val pz = FloatArray(a.size)
        val sc = FloatArray(2 * STEPS + 1)
    }

    /** Base tangente (t1, t2) per la normale n. */
    private fun tangent(nx: Float, ny: Float, nz: Float, out: FloatArray) {
        // asse di appoggio lontano dalla normale
        val ux: Float; val uy: Float; val uz: Float
        if (abs(ny) < 0.9f) { ux = 0f; uy = 1f; uz = 0f } else { ux = 1f; uy = 0f; uz = 0f }
        var ax = ny * uz - nz * uy; var ay = nz * ux - nx * uz; var az = nx * uy - ny * ux
        val l = sqrt(ax * ax + ay * ay + az * az); ax /= l; ay /= l; az /= l
        out[0] = ax; out[1] = ay; out[2] = az
        out[3] = ny * az - nz * ay; out[4] = nz * ax - nx * az; out[5] = nx * ay - ny * ax
    }

    /**
     * Coerenza del quadratino centrato in (cx, cy, cz): NCC medio fra la foto di riferimento e le altre.
     * NaN se la trama manca o il quadratino esce da una foto.
     */
    private fun patchScore(views: List<View>, pk: Pick, s: Scratch, cx: Float, cy: Float, cz: Float, tb: FloatArray, sp: Float): Float {
        var k = 0
        for (j in -PATCH..PATCH) for (i in -PATCH..PATCH) {
            s.px[k] = cx + (tb[0] * i + tb[3] * j) * sp
            s.py[k] = cy + (tb[1] * i + tb[4] * j) * sp
            s.pz[k] = cz + (tb[2] * i + tb[5] * j) * sp
            k++
        }
        val n = k
        val rv = views[pk.ref]
        var ma = 0f
        for (q in 0 until n) {
            rv.project(s.px[q], s.py[q], s.pz[q], s.t)
            val g = rv.sample(s.t[0], s.t[1]); if (g.isNaN()) return Float.NaN
            s.a[q] = g; ma += g
        }
        ma /= n
        var va = 0f
        for (q in 0 until n) { s.a[q] -= ma; va += s.a[q] * s.a[q] }
        if (va < MIN_TEXTURE * MIN_TEXTURE * n) return Float.NaN
        var tot = 0f; var used = 0
        for (e in 0 until pk.nNb) {
            val qv = views[pk.nb[e]]
            var mb = 0f; var ok = true
            for (q in 0 until n) {
                qv.project(s.px[q], s.py[q], s.pz[q], s.t)
                val g = qv.sample(s.t[0], s.t[1]); if (g.isNaN()) { ok = false; break }
                s.b[q] = g; mb += g
            }
            if (!ok) continue
            mb /= n
            var vb = 0f; var ab = 0f
            for (q in 0 until n) { val bb = s.b[q] - mb; vb += bb * bb; ab += s.a[q] * bb }
            tot += ab / sqrt(va * vb + 1e-6f); used++
        }
        return if (used == 0) Float.NaN else tot / used
    }

    /**
     * Un giro: per ogni vertice lo spostamento lungo la normale che fa combaciare meglio le foto, poi raccordo
     * pesato fra vicini e applicazione. Ritorna la quota di vertici con una misura affidabile.
     */
    private fun sweep(m: Mesh, views: List<View>, adj: Adj, range: Float, step: Float, progress: (Float) -> Unit): Float {
        val nv = m.vCount
        val nrm = m.normals()
        val disp = FloatArray(nv); val conf = FloatArray(nv)
        val tls = ThreadLocal.withInitial { Scratch(views.size) }
        val tbs = ThreadLocal.withInitial { FloatArray(6) }
        val tol = 2f * step
        val chunk = 4096
        val nChunks = (nv + chunk - 1) / chunk
        val doneChunks = java.util.concurrent.atomic.AtomicInteger()
        IntStream.range(0, nChunks).parallel().forEach { c ->
            val s = tls.get(); val tb = tbs.get()
            for (v in c * chunk until min(nv, (c + 1) * chunk)) {
                val px = m.pos[v * 3]; val py = m.pos[v * 3 + 1]; val pz = m.pos[v * 3 + 2]
                val nx = nrm[v * 3]; val ny = nrm[v * 3 + 1]; val nz = nrm[v * 3 + 2]
                if (nx * nx + ny * ny + nz * nz < 0.5f) continue
                pick(views, px, py, pz, nx, ny, nz, tol, 0.3f, s.t, s.score, s.order, s.pick)
                val pk = s.pick
                if (pk.ref < 0 || pk.nNb == 0) continue
                tangent(nx, ny, nz, tb)
                val rv = views[pk.ref]
                rv.project(px, py, pz, s.t)
                val sp = s.t[2] / rv.fx   // un pixel della foto di riferimento, sulla superficie
                var best = -2f; var kb = -1; var bad = false
                for (k in -STEPS..STEPS) {
                    val o = range * k / STEPS
                    val sc = patchScore(views, pk, s, px + nx * o, py + ny * o, pz + nz * o, tb, sp)
                    if (sc.isNaN()) { bad = true; break }
                    s.sc[k + STEPS] = sc
                    if (sc > best) { best = sc; kb = k + STEPS }
                }
                if (bad || best < MIN_NCC || kb <= 0 || kb >= 2 * STEPS) continue
                // vertice della parabola per lo spostamento sotto il passo
                val y0 = s.sc[kb - 1]; val y1 = s.sc[kb]; val y2 = s.sc[kb + 1]
                val den = y0 - 2 * y1 + y2
                val dk = if (den < -1e-6f) (0.5f * (y0 - y2) / den).coerceIn(-0.5f, 0.5f) else 0f
                disp[v] = range * ((kb - STEPS) + dk) / STEPS
                conf[v] = (best - MIN_NCC) / (1f - MIN_NCC)
            }
            progress(doneChunks.incrementAndGet().toFloat() / nChunks)
        }
        var accepted = 0
        for (v in 0 until nv) if (conf[v] > 0f) accepted++
        // raccordo: media pesata (fiducia) fra la misura del vertice e i vicini, 10 giri di Jacobi
        val lam = 0.5f
        var d = disp.copyOf(); var dn = FloatArray(nv)
        repeat(10) {
            for (v in 0 until nv) {
                var sum = 0f; val a0 = adj.start[v]; val a1 = adj.start[v + 1]
                for (e in a0 until a1) sum += d[adj.nb[e]]
                val deg = (a1 - a0).toFloat()
                val den = conf[v] + lam * deg
                dn[v] = if (den > 0f) (conf[v] * disp[v] + lam * sum) / den else 0f
            }
            val tmp = d; d = dn; dn = tmp
        }
        for (v in 0 until nv) {
            val o = d[v].coerceIn(-range, range)
            m.pos[v * 3] += nrm[v * 3] * o; m.pos[v * 3 + 1] += nrm[v * 3 + 1] * o; m.pos[v * 3 + 2] += nrm[v * 3 + 2] * o
        }
        return accepted.toFloat() / nv
    }

    // ------------------------------------------------------------------ allineamento delle foto

    /**
     * Ogni foto si sposta (du, dv) di al massimo 4 pixel per combaciare con le altre sul modello attuale: per un
     * campione di punti della superficie si confronta la foto con la media delle altre foto che li vedono
     * (esclusa lei stessa). Corregge gli errori di posa di ARCore, che altrimenti la ricerca lungo la normale
     * scambierebbe per rilievo. La media delle correzioni resta zero: il modello non scivola.
     */
    internal fun align(m: Mesh, views: List<View>, step: Float, rounds: Int, progress: (Float) -> Unit = {}) {
        val nv = m.vCount
        val rnd = Random(7)
        val ns = min(4000, nv)
        val sel = IntArray(ns) { if (nv <= 4000) it else rnd.nextInt(nv) }
        val nrm = m.normals()
        val g = 3   // quadratino 3×3
        val per = g * g
        val pts = FloatArray(ns * per * 3)
        val tb = FloatArray(6)
        val sp = 0.75f * step
        for ((si, v) in sel.withIndex()) {
            val nx = nrm[v * 3]; val ny = nrm[v * 3 + 1]; val nz = nrm[v * 3 + 2]
            if (nx * nx + ny * ny + nz * nz < 0.5f) { tb.fill(0f) } else tangent(nx, ny, nz, tb)
            var k = 0
            for (j in -1..1) for (i in -1..1) {
                val o = (si * per + k) * 3
                pts[o] = m.pos[v * 3] + (tb[0] * i + tb[3] * j) * sp
                pts[o + 1] = m.pos[v * 3 + 1] + (tb[1] * i + tb[4] * j) * sp
                pts[o + 2] = m.pos[v * 3 + 2] + (tb[2] * i + tb[5] * j) * sp
                k++
            }
        }
        // chi vede cosa (senza correzione: la visibilità cambia poco con qualche pixel)
        val nq = views.size
        val vis = Array(nq) { BooleanArray(ns) }
        val t = FloatArray(3)
        for (q in 0 until nq) {
            val vw = views[q]
            for ((si, v) in sel.withIndex()) {
                val px = m.pos[v * 3]; val py = m.pos[v * 3 + 1]; val pz = m.pos[v * 3 + 2]
                vw.project(px, py, pz, t)
                if (t[2] <= 0.02f || t[0] < 9f || t[1] < 9f || t[0] > vw.w - 10f || t[1] > vw.h - 10f) continue
                val rx = px - vw.pose[12]; val ry = py - vw.pose[13]; val rz = pz - vw.pose[14]
                val l = sqrt(rx * rx + ry * ry + rz * rz)
                val facing = -(nrm[v * 3] * rx + nrm[v * 3 + 1] * ry + nrm[v * 3 + 2] * rz) / l
                if (facing < 0.4f) continue
                if (!vw.visible(t[0], t[1], t[2], 2f * step)) continue
                vis[q][si] = true
            }
        }
        val smp = Array(nq) { FloatArray(ns * per) }
        for (r in 0 until rounds) {
            // campioni di ogni foto con la sua correzione attuale, e somma per punto
            val acc = FloatArray(ns * per); val cnt = IntArray(ns)
            IntStream.range(0, nq).parallel().forEach { q ->
                val vw = views[q]; val tt = FloatArray(3); val out = smp[q]
                for (si in 0 until ns) {
                    if (!vis[q][si]) continue
                    for (k in 0 until per) {
                        val o = (si * per + k) * 3
                        vw.project(pts[o], pts[o + 1], pts[o + 2], tt)
                        out[si * per + k] = vw.sample(tt[0], tt[1])
                    }
                }
            }
            for (q in 0 until nq) for (si in 0 until ns) if (vis[q][si]) {
                var ok = true
                for (k in 0 until per) if (smp[q][si * per + k].isNaN()) { ok = false; break }
                if (!ok) { vis[q][si] = false; continue }
                cnt[si]++
                for (k in 0 until per) acc[si * per + k] += smp[q][si * per + k]
            }
            val newDu = FloatArray(nq); val newDv = FloatArray(nq)
            val doneQ = java.util.concurrent.atomic.AtomicInteger()
            IntStream.range(0, nq).parallel().forEach { q ->
                val vw = views[q]
                // riferimento per ogni punto: media delle ALTRE foto (almeno 2), già centrata
                val use = ArrayList<Int>()
                for (si in 0 until ns) if (vis[q][si] && cnt[si] >= 3) use.add(si)
                newDu[q] = vw.du; newDv[q] = vw.dv
                if (use.size < 50) { progress(doneQ.incrementAndGet().toFloat() / nq / rounds + r.toFloat() / rounds); return@forEach }
                val ref = FloatArray(use.size * per); val refN = FloatArray(use.size)
                for ((ui, si) in use.withIndex()) {
                    var mean = 0f
                    for (k in 0 until per) {
                        val x = (acc[si * per + k] - smp[q][si * per + k]) / (cnt[si] - 1)
                        ref[ui * per + k] = x; mean += x
                    }
                    mean /= per
                    var vv = 0f
                    for (k in 0 until per) { ref[ui * per + k] -= mean; vv += ref[ui * per + k] * ref[ui * per + k] }
                    refN[ui] = sqrt(vv)
                }
                // proiezioni senza correzione, una volta sola
                val uu = FloatArray(use.size * per); val vvv = FloatArray(use.size * per)
                val sdu = vw.du; val sdv = vw.dv
                vw.du = 0f; vw.dv = 0f
                val tt = FloatArray(3)
                for ((ui, si) in use.withIndex()) for (k in 0 until per) {
                    val o = (si * per + k) * 3
                    vw.project(pts[o], pts[o + 1], pts[o + 2], tt)
                    uu[ui * per + k] = tt[0]; vvv[ui * per + k] = tt[1]
                }
                vw.du = sdu; vw.dv = sdv
                val bb = FloatArray(per)
                fun score(du: Float, dv: Float): Float {
                    var tot = 0f
                    for (ui in use.indices) {
                        if (refN[ui] < 1e-3f) continue
                        var mb = 0f; var ok = true
                        for (k in 0 until per) {
                            val g2 = vw.sample(uu[ui * per + k] + du, vvv[ui * per + k] + dv)
                            if (g2.isNaN()) { ok = false; break }
                            bb[k] = g2; mb += g2
                        }
                        if (!ok) continue
                        mb /= per
                        var ab = 0f; var vb = 0f
                        for (k in 0 until per) { val x = bb[k] - mb; ab += x * ref[ui * per + k]; vb += x * x }
                        tot += ab / (refN[ui] * sqrt(vb) + 1e-6f)
                    }
                    return tot
                }
                var bu = sdu; var bv = sdv; var bs = score(bu, bv)
                for ((stp, span) in listOf(1f to 4, 0.25f to 4)) {
                    val cu = bu; val cv = bv
                    for (j in -span..span) for (i in -span..span) {
                        if (i == 0 && j == 0) continue
                        val du = (cu + i * stp).coerceIn(-4f, 4f); val dv = (cv + j * stp).coerceIn(-4f, 4f)
                        val sc = score(du, dv)
                        if (sc > bs) { bs = sc; bu = du; bv = dv }
                    }
                }
                newDu[q] = bu; newDv[q] = bv
                progress(doneQ.incrementAndGet().toFloat() / nq / rounds + r.toFloat() / rounds)
            }
            // niente scivolamento d'insieme: la media delle correzioni è zero
            val mu = newDu.average().toFloat(); val mv = newDv.average().toFloat()
            for (q in 0 until nq) { views[q].du = newDu[q] - mu; views[q].dv = newDv[q] - mv }
        }
    }

    // ------------------------------------------------------------------ misura d'insieme

    /** Coerenza fra le foto della superficie com'è ora (NCC medio su un campione di vertici, spostamento zero). */
    internal fun consistency(m: Mesh, views: List<View>, step: Float): Float {
        val nv = m.vCount
        val rnd = Random(11)
        val ns = min(5000, nv)
        val nrm = m.normals()
        val s = Scratch(views.size); val tb = FloatArray(6)
        var tot = 0.0; var c = 0
        for (i in 0 until ns) {
            val v = if (nv <= 5000) i else rnd.nextInt(nv)
            val nx = nrm[v * 3]; val ny = nrm[v * 3 + 1]; val nz = nrm[v * 3 + 2]
            if (nx * nx + ny * ny + nz * nz < 0.5f) continue
            val px = m.pos[v * 3]; val py = m.pos[v * 3 + 1]; val pz = m.pos[v * 3 + 2]
            pick(views, px, py, pz, nx, ny, nz, 2f * step, 0.3f, s.t, s.score, s.order, s.pick)
            if (s.pick.ref < 0 || s.pick.nNb == 0) continue
            tangent(nx, ny, nz, tb)
            val rv = views[s.pick.ref]
            rv.project(px, py, pz, s.t)
            val sc = patchScore(views, s.pick, s, px, py, pz, tb, s.t[2] / rv.fx)
            if (sc.isNaN()) continue
            tot += sc; c++
        }
        return if (c == 0) 0f else (tot / c).toFloat()
    }

    // ------------------------------------------------------------------ vicini sulla mesh

    internal class Adj(val start: IntArray, val nb: IntArray)

    internal fun adjacency(m: Mesh): Adj {
        val nv = m.vCount
        val deg = IntArray(nv + 1)
        for (t in 0 until m.tCount) for (e in 0..2) deg[m.idx[t * 3 + e]] += 2
        val start = IntArray(nv + 1)
        for (v in 0 until nv) start[v + 1] = start[v] + deg[v]
        val fill = start.copyOf()
        val nb = IntArray(start[nv])
        for (t in 0 until m.tCount) for (e in 0..2) {
            val a = m.idx[t * 3 + e]; val b = m.idx[t * 3 + (e + 1) % 3]; val c = m.idx[t * 3 + (e + 2) % 3]
            nb[fill[a]++] = b; nb[fill[a]++] = c
        }
        // ogni vicino compare due volte (due triangoli per spigolo): va bene per una media, il peso è uniforme
        return Adj(start, nb)
    }
}
