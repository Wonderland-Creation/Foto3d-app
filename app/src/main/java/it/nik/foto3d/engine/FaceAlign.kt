package it.nik.foto3d.engine

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Ritratti (viso già grande nella foto): i lineamenti tornano dove sono nella foto (Kotlin puro, provato sul PC con tools/bench/cli/BancoViso.kt).
 *
 * TripoSG vede la foto a 224 px: la testa gli viene bene, ma occhi, naso e bocca finiscono qualche centesimo di viso fuori posto, e la bocca
 * cambia espressione. Si rende la superficie in creta dalla stessa fotocamera della foto, MediaPipe ci ritrova i suoi punti e la differenza la
 * corregge ([HeadPatch.warp]), a giri, finché migliora. I vertici scorrono solo di lato rispetto a chi guarda, e solo sul davanti della testa:
 * nuca, orecchie e corpo non si muovono, e la mesh resta chiusa.
 */
object FaceAlign {
    /**
     * La fotocamera della foto principale con inclinazione e prospettiva: pixel della foto + profondità ↔ punto del modello.
     * L'immagine preparata sta nella foto così: x = ox + u·s, y = oy + v·s.
     */
    class Cam(val view: ShapeGuide.View, val ox: Float, val oy: Float, val s: Float) {
        private val c = cos(view.pitch); private val n = sin(view.pitch)
        /** assi della fotocamera nel modello: destra della foto, alto, verso chi guarda */
        val right = (if (view.au >= 0f) 1f else -1f).let { floatArrayOf(view.hx * it, view.hy * it, 0f) }
        val up = floatArrayOf(-n * view.dx, -n * view.dy, c)
        val eye = floatArrayOf(c * view.dx, c * view.dy, n)

        private fun near(d: Float) = 1f / max(0.2f, 1f - view.persp * d)

        fun point(px: Float, py: Float, d: Float, o: FloatArray) {
            val k = near(d); val h = ((px - ox) / s - view.bu) / view.au / k; val z = ((py - oy) / s - view.bv) / view.av / k; val d0 = d * c - z * n
            o[0] = d0 * view.dx + h * view.hx; o[1] = d0 * view.dy + h * view.hy; o[2] = d * n + z * c
        }

        /** (x, y, z) del modello → pixel della foto e profondità. */
        fun project(x: Float, y: Float, z: Float, o: FloatArray, q: Int = 0) {
            val d0 = x * view.dx + y * view.dy; val h = x * view.hx + y * view.hy; val d = d0 * c + z * n; val k = near(d)
            o[q] = ox + (view.au * h * k + view.bu) * s; o[q + 1] = oy + (view.av * (z * c - d0 * n) * k + view.bv) * s; o[q + 2] = d
        }

        /** unità del modello per pixel della foto */
        val unit get() = view.unit / s
    }

    /** Immagine in creta (ARGB) e, per pixel, la profondità della superficie (NaN = niente). */
    class Clay(val px: IntArray, val depth: FloatArray, val size: Int)

    /**
     * La mesh ([w] xyz piatti, [idx] triangoli, [nor] normali dei vertici) in creta vista dalla foto, luce dall'alto: riquadro [win] della foto (angolo e
     * lato) in [size]×[size] pixel. [back] = da dietro, specchiata, così un viso sulla nuca si vede come un viso.
     */
    fun clay(cam: Cam, w: FloatArray, idx: IntArray, nor: FloatArray, win: FloatArray, size: Int = 512, back: Boolean = false): Clay {
        val f = if (back) -1f else 1f; val nv = w.size / 3; val p = FloatArray(w.size); val lum = FloatArray(nv); val k = size / win[2]
        for (v in 0 until nv) {
            cam.project(w[v * 3], w[v * 3 + 1], w[v * 3 + 2], p, v * 3)
            p[v * 3] = (p[v * 3] - win[0]) * k; if (back) p[v * 3] = size - p[v * 3]; p[v * 3 + 1] = (p[v * 3 + 1] - win[1]) * k; p[v * 3 + 2] *= f
            var a = 0f; for (c in 0..2) a += nor[v * 3 + c] * (cam.right[c] * -0.35f + cam.up[c] * 0.5f + cam.eye[c] * 0.8f * f)
            lum[v] = 0.2f + 0.8f * (a / 1.006f).coerceIn(0f, 1f)
        }
        val z = FloatArray(size * size) { -Float.MAX_VALUE }; val l = FloatArray(size * size)
        for (t in 0 until idx.size / 3) {
            val a = idx[t * 3]; val b = idx[t * 3 + 1]; val c = idx[t * 3 + 2]
            val ax = p[a * 3]; val ay = p[a * 3 + 1]; val bx = p[b * 3] - ax; val by = p[b * 3 + 1] - ay; val cx = p[c * 3] - ax; val cy = p[c * 3 + 1] - ay
            val d = bx * cy - cx * by; if (abs(d) < 1e-9f) continue
            val x0 = max(0, ceil(ax + min(0f, min(bx, cx)) - 0.5f).toInt()); val x1 = min(size - 1, floor(ax + max(0f, max(bx, cx)) - 0.5f).toInt())
            val y0 = max(0, ceil(ay + min(0f, min(by, cy)) - 0.5f).toInt()); val y1 = min(size - 1, floor(ay + max(0f, max(by, cy)) - 0.5f).toInt())
            for (y in y0..y1) for (x in x0..x1) {
                val qx = x + 0.5f - ax; val qy = y + 0.5f - ay; val wb = (qx * cy - cx * qy) / d; val wc = (bx * qy - qx * by) / d; val wa = 1f - wb - wc
                if (wa < -1e-5f || wb < -1e-5f || wc < -1e-5f) continue
                val i = y * size + x; val e = wa * p[a * 3 + 2] + wb * p[b * 3 + 2] + wc * p[c * 3 + 2]
                if (e > z[i]) { z[i] = e; l[i] = wa * lum[a] + wb * lum[b] + wc * lum[c] }
            }
        }
        val out = IntArray(size * size) { i -> if (z[i] == -Float.MAX_VALUE) -0x1000000 or 0x282828 else
            -0x1000000 or ((235 * l[i]).toInt() shl 16) or ((200 * l[i]).toInt() shl 8) or (180 * l[i]).toInt() }
        for (i in z.indices) z[i] = if (z[i] == -Float.MAX_VALUE) Float.NaN else z[i] * f
        return Clay(out, z, size)
    }

    /** [before], [after] = quanto sono fuori posto i lineamenti tolta la fotocamera (media dei punti, in larghezze di viso). [pos] = i vertici corretti. */
    class Result(val pos: FloatArray, val before: Float, val after: Float, val rounds: Int)

    /**
     * Dove dovrebbero stare i punti [made] (xy in pixel, con la profondità [d] in pixel) perché il viso sia quello della foto [pts]. La vista stimata
     * sbaglia sempre un po' (un grado di inclinazione sposta il naso di un centesimo di viso): giro, inclinazione, scala, spostamento e prospettiva
     * che spiegano la differenza si tolgono (minimi quadrati, 7 numeri), e resta solo quello che è sbagliato nella forma.
     */
    fun targets(pts: FloatArray, made: FloatArray, d: FloatArray): FloatArray? {
        val m = 468; val ok = (0 until m).filter { !d[it].isNaN() }; if (ok.size < 300) return null
        val cx = ok.sumOf { made[it * 3].toDouble() } / ok.size; val cy = ok.sumOf { made[it * 3 + 1].toDouble() } / ok.size; val cd = ok.map { d[it] }.sorted()[ok.size / 2].toDouble()
        val wide = ok.maxOf { made[it * 3] } - ok.minOf { made[it * 3] }.toDouble()
        val wt = DoubleArray(m) { 1.0 }; var a = DoubleArray(7)
        fun rows(q: Int): Array<DoubleArray> { val x = (made[q * 3] - cx) / wide; val y = (made[q * 3 + 1] - cy) / wide; val z = (d[q] - cd) / wide
            return arrayOf(doubleArrayOf(1.0, 0.0, x, -y, z, 0.0, x * z), doubleArrayOf(0.0, 1.0, y, x, 0.0, z, y * z)) }
        repeat(6) {
            val n = Array(7) { DoubleArray(8) }
            for (q in ok) { val r = rows(q); for (c in 0..1) { val b = (pts[q * 3 + c] - (if (c == 0) cx else cy)) / wide; for (i in 0..6) { for (k in 0..6) n[i][k] += wt[q] * r[c][i] * r[c][k]; n[i][7] += wt[q] * r[c][i] * b } } }
            for (i in 0..6) { n[i][i] += 1e-6 * ok.size; val pv = (i..6).maxByOrNull { abs(n[it][i]) }!!; val t = n[i]; n[i] = n[pv]; n[pv] = t
                for (k in 0..6) if (k != i) { val f = n[k][i] / n[i][i]; for (l in i..7) n[k][l] -= f * n[i][l] } }
            a = DoubleArray(7) { n[it][7] / n[it][it] }
            // i punti sbagliati per davvero (la bocca) non devono trascinare la vista
            for (q in ok) { val r = rows(q); val e = hypot((0..6).sumOf { r[0][it] * a[it] } - (pts[q * 3] - cx) / wide, (0..6).sumOf { r[1][it] * a[it] } - (pts[q * 3 + 1] - cy) / wide); wt[q] = 1 / max(0.01, e) }
        }
        val o = made.copyOf()
        for (q in 0 until m) { if (d[q].isNaN()) continue; val r = rows(q)
            for (c in 0..1) o[q * 3 + c] = (made[q * 3 + c] + (pts[q * 3 + c] - (if (c == 0) cx else cy) - wide * (0..6).sumOf { r[c][it] * a[it] }) / a[2]).toFloat() }
        return o
    }

    /**
     * [w], [idx] = la mesh in coordinate del modello, [pts] = i 478 punti del viso nella foto (pixel), [detect] = MediaPipe su un'immagine ARGB
     * quadrata (punti in pixel di quell'immagine, null se non trova un viso). null = niente da correggere, viso non ritrovato, o non migliora.
     */
    fun align(cam: Cam, w: FloatArray, idx: IntArray, normals: (FloatArray) -> FloatArray, pts: FloatArray, detect: (IntArray, Int) -> FloatArray?,
              log: (String) -> Unit = {}): Result? {
        val wide = HeadPatch.width(pts) ?: return null
        val win = HeadPatch.window(pts); val size = 512; val z = win[2] / size
        class Seen(val made: FloatArray, val d: FloatArray, val goal: FloatArray) { val off = (0 until 468).map { hypot(made[it * 3] - goal[it * 3], made[it * 3 + 1] - goal[it * 3 + 1]) }.average().toFloat() / wide }
        fun look(g: FloatArray): Seen? {
            val c = clay(cam, g, idx, normals(g), win, size); val m = detect(c.px, size) ?: return null
            // profondità in pixel della foto, sulla superficie sotto ogni punto (mediana di 3×3: sul bordo del viso un pixel solo cade fuori)
            val d = FloatArray(468) { q -> val l = ArrayList<Float>(); val a = m[q * 3].toInt(); val b = m[q * 3 + 1].toInt()
                for (y in b - 1..b + 1) for (x in a - 1..a + 1) if (x in 0 until size && y in 0 until size) c.depth[y * size + x].let { if (!it.isNaN()) l.add(it) }
                if (l.isEmpty()) Float.NaN else { l.sort(); l[l.size / 2] / cam.unit } }
            val made = FloatArray(m.size) { i -> when (i % 3) { 0 -> win[0] + m[i] * z; 1 -> win[1] + m[i] * z; else -> m[i] * z } }
            return targets(pts, made, d)?.let { Seen(made, d, it) }
        }
        val s0 = look(w) ?: return null
        log("fuori posto con la vista com'è %.4f, tolta la fotocamera %.4f".format((0 until 468).map { hypot(s0.made[it * 3] - pts[it * 3], s0.made[it * 3 + 1] - pts[it * 3 + 1]) }.average() / wide, s0.off))
        // quanto è profondo il viso: davanti si corregge, dalle tempie in là no
        val ds = s0.d.filter { !it.isNaN() }.sorted(); val mid = ds[ds.size / 2] * cam.unit; val u = wide * cam.unit; val full = mid - 0.45f * u; val none = mid - 0.95f * u
        var best = s0; var cur = w; var done = 0
        while (done < ROUNDS && best.off > ENOUGH) {
            val wp = HeadPatch.warp(best.goal, best.made, wide, SMOOTH) ?: break
            val g = slide(cam, cur, wp, full, none); val s = look(g) ?: break
            log("giro ${done + 1}: %.4f".format(s.off))
            if (s.off > best.off - 0.001f) break
            best = s; cur = g; done++
        }
        return if (done == 0) null else Result(cur, s0.off, best.off, done)
    }

    /** I vertici scorrono di lato: pieno sopra la profondità [full], niente sotto [none]. [HeadPatch.Warp] dice «qui nella foto ↔ lì sul modello»: si inverte. */
    private fun slide(cam: Cam, w: FloatArray, warp: HeadPatch.Warp, full: Float, none: Float): FloatArray {
        val o = w.copyOf(); val a = FloatArray(3); val v = FloatArray(2)
        for (q in 0 until w.size / 3) {
            cam.project(w[q * 3], w[q * 3 + 1], w[q * 3 + 2], a)
            val t = ((a[2] - none) / (full - none)).coerceIn(0f, 1f); if (t <= 0f) continue
            val e = t * t * (3 - 2 * t); var x = a[0]; var y = a[1]
            repeat(8) { warp.at(x, y, v); x = a[0] - v[0] * e; y = a[1] - v[1] * e }
            if (x == a[0] && y == a[1]) continue
            cam.point(x, y, a[2], a); o[q * 3] = a[0]; o[q * 3 + 1] = a[1]; o[q * 3 + 2] = a[2]
        }
        return o
    }

    private const val ROUNDS = 3
    private const val ENOUGH = 0.012f     // sotto è il rumore di MediaPipe: sulla mesh vera in creta sbaglia già dello 0,9–1,2%
    private const val SMOOTH = 0.05f      // liscio dentro il viso, in larghezze di viso: più stretto di HeadPatch, qui la bocca è fatta di molti pixel
}
