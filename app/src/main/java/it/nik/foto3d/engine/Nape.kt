package it.nik.foto3d.engine

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Un secondo viso sulla nuca (Kotlin puro, provato sul PC con tools/bench/bench_nuca.py).
 *
 * Della parte dietro TripoSG non vede niente e a volte ci rifà il davanti: occhi, montatura degli occhiali, una fronte. La foto non può
 * accorgersene, e nemmeno il voto. Qui la testa si guarda da dietro in creta: se MediaPipe ci trova un viso, e lì le orbite sono davvero
 * incavate, quella zona si spiana sulla curva della nuca. Colletto, orecchie e capelli attorno non si toccano.
 */
object Nape {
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

    /**
     * [eyes] = quanto sono incavate le orbite del viso trovato dietro, in larghezze di viso (meno di [SOCKET]: è una nuca vera, non si tocca niente);
     * [pos] = i vertici corretti, null se non serviva; [moved] = spostamento medio nella zona, in larghezze di viso.
     */
    class Result(val eyes: Float, val pos: FloatArray?, val vertices: Int, val moved: Float)

    /**
     * [pts] = punti del viso nella foto (pixel), [detect] = MediaPipe con soglia bassa ([CONFIDENCE]). null = dietro non c'è nessun viso.
     * Si guarda da vicino, da più lontano e un po' sfocato: col colletto che copre la bocca un'inquadratura sola non basta. Vince il viso
     * con le orbite più incavate.
     */
    fun clean(cam: Cam, w: FloatArray, idx: IntArray, nor: FloatArray, vStart: IntArray, vNb: IntArray, pts: FloatArray,
              detect: (IntArray, Int) -> FloatArray?): Result? {
        val all = HeadPatch.window(pts); val size = 512; var best: Result? = null
        for ((grow, blur) in LOOKS) {
            val side = all[2] * grow; val win = floatArrayOf(all[0] + (all[2] - side) / 2, all[1] + (all[2] - side) / 2, side)
            val back = clay(cam, w, idx, nor, win, size, back = true)
            val f = detect(if (blur == 0) back.px else soft(back.px, size, blur), size) ?: continue; if (f.size < 468 * 3) continue
            val r = flatten(cam, w, nor, vStart, vNb, win, back, f) ?: continue
            if (best == null || r.eyes > best.eyes) best = r
        }
        return best
    }

    /** media mobile, due giri: basta per togliere i ricci */
    private fun soft(px: IntArray, n: Int, r: Int): IntArray {
        var a = px
        repeat(2) { for (step in intArrayOf(1, n)) { val o = IntArray(n * n); val from = a
            for (l in 0 until n) { val base = if (step == 1) l * n else l
                for (i in 0 until n) { var x = 0; var y = 0; var z = 0; var c = 0
                    for (e in max(0, i - r)..min(n - 1, i + r)) { val v = from[base + e * step]; x += v shr 16 and 255; y += v shr 8 and 255; z += v and 255; c++ }
                    o[base + i * step] = -0x1000000 or (x / c shl 16) or (y / c shl 8) or z / c } }
            a = o } }
        return a
    }

    /** Il viso [f] trovato nell'immagine da dietro [back] (riquadro [win] della foto): se le orbite sono incavate, spianato. */
    private fun flatten(cam: Cam, w: FloatArray, nor: FloatArray, vStart: IntArray, vNb: IntArray, win: FloatArray, back: Clay, f: FloatArray): Result? {
        val size = back.size; val z = win[2] / size
        val wide = HeadPatch.width(f) ?: return null   // pixel dell'immagine
        val nv = w.size / 3; val p = FloatArray(w.size)
        // coordinate dell'immagine da dietro (specchiata) e altezza verso chi guarda da dietro, tutto in larghezze di viso
        val u = wide * z * cam.unit
        for (v in 0 until nv) { cam.project(w[v * 3], w[v * 3 + 1], w[v * 3 + 2], p, v * 3)
            p[v * 3] = (size - (p[v * 3] - win[0]) / z) / wide; p[v * 3 + 1] = (p[v * 3 + 1] - win[1]) / z / wide; p[v * 3 + 2] = -p[v * 3 + 2] / u }
        fun fx(q: Int) = f[q * 3] / wide
        fun fy(q: Int) = f[q * 3 + 1] / wide
        val oval = OVAL.map { floatArrayOf(fx(it), fy(it)) }
        val cx = oval.map { it[0] }.average().toFloat(); val cy = oval.map { it[1] }.average().toFloat()
        val rx = oval.maxOf { abs(it[0] - cx) }; val ry = oval.maxOf { abs(it[1] - cy) }
        /** 1 = bordo del viso trovato; in basso si stringe: sotto la bocca ci sono il collo o il colletto, che non c'entrano */
        fun ring(v: Int): Float { val y = (p[v * 3 + 1] - cy) / ry; return hypot((p[v * 3] - cx) / rx, if (y > 0f) y * 1.3f else y) }
        // la zona cresce dagli occhi finché la superficie guarda indietro: sul bordo del colletto e alle orecchie si ferma
        val on = BooleanArray(nv); val todo = IntArray(nv); var a = 0; var b = 0
        fun face(v: Int) = -(nor[v * 3] * cam.eye[0] + nor[v * 3 + 1] * cam.eye[1] + nor[v * 3 + 2] * cam.eye[2])
        for (v in 0 until nv) if (face(v) > 0.5f && SEEDS.any { hypot(p[v * 3] - fx(it), p[v * 3 + 1] - fy(it)) < 0.04f }) {
            val i = (p[v * 3] * wide).toInt(); val j = (p[v * 3 + 1] * wide).toInt()
            // solo la superficie davvero in vista da dietro, non quelle interne
            if (i in 0 until size && j in 0 until size && abs(-back.depth[j * size + i] / u - p[v * 3 + 2]) < 0.05f) { on[v] = true; todo[b++] = v }
        }
        while (a < b) { val v = todo[a++]; for (q in vStart[v] until vStart[v + 1]) { val o = vNb[q]; if (!on[o] && face(o) > 0.35f && ring(o) < REACH) { on[o] = true; todo[b++] = o } } }
        if (b < 500) return Result(0f, null, b, 0f)
        // i fianchi ripidi di naso e montatura restano isole dentro la zona: quelle chiuse tutto attorno ne fanno parte
        val seen = on.copyOf(); val isle = IntArray(nv)
        for (k in 0 until b) for (q in vStart[todo[k]] until vStart[todo[k] + 1]) {
            val o = vNb[q]; if (seen[o] || ring(o) > 1f) continue
            var c = 0; var e = 0; var open = false; isle[c++] = o; seen[o] = true
            while (e < c) { val v = isle[e++]; if (ring(v) > 1.1f || c > b / 4) open = true
                for (g in vStart[v] until vStart[v + 1]) { val x = vNb[g]; if (!seen[x] && !open) { seen[x] = true; isle[c++] = x } } }
            if (!open) for (g in 0 until c) { on[isle[g]] = true; todo[b++] = isle[g] }
        }
        // la curva della nuca: un polinomio liscio sull'altezza, i rilievi del viso pesano poco
        val terms = 15; val c = DoubleArray(terms); val t = DoubleArray(terms); val wt = DoubleArray(b) { 1.0 }
        fun basis(v: Int) { val x = ((p[v * 3] - cx) / (rx * REACH)).toDouble(); val y = ((p[v * 3 + 1] - cy) / (ry * REACH)).toDouble(); var k = 0; var px = 1.0
            for (i in 0..4) { var py = px; for (j in 0..4 - i) { t[k++] = py; py *= y }; px *= x } }
        fun fit(v: Int): Double { basis(v); var s = 0.0; for (k in 0 until terms) s += c[k] * t[k]; return s }
        repeat(5) {
            val n = Array(terms) { DoubleArray(terms + 1) }
            for (q in 0 until b) { basis(todo[q]); val h = p[todo[q] * 3 + 2]; for (i in 0 until terms) { for (k in i until terms) n[i][k] += wt[q] * t[i] * t[k]; n[i][terms] += wt[q] * t[i] * h } }
            for (i in 0 until terms) { for (k in 0 until i) n[i][k] = n[k][i]; n[i][i] += 1e-5 * b }
            for (i in 0 until terms) { val pv = (i until terms).maxByOrNull { abs(n[it][i]) }!!; val r = n[i]; n[i] = n[pv]; n[pv] = r
                for (k in 0 until terms) if (k != i) { val m = n[k][i] / n[i][i]; for (l in i..terms) n[k][l] -= m * n[i][l] } }
            for (i in 0 until terms) c[i] = n[i][terms] / n[i][i]
            for (q in 0 until b) wt[q] = 1.0 / max(0.01, abs(p[todo[q] * 3 + 2] - fit(todo[q])))
        }
        // orbite incavate rispetto a sopracciglia e zigomi: è quello che distingue un viso da una nuca o dai capelli
        fun level(l: IntArray): Float { val s = (0 until b).filter { q -> val v = todo[q]; l.any { hypot(p[v * 3] - fx(it), p[v * 3 + 1] - fy(it)) < 0.035f } }
            .map { p[todo[it] * 3 + 2] - fit(todo[it]).toFloat() }; return if (s.size < 5) Float.NaN else s.average().toFloat() }
        val left = level(BROW_L) - level(EYE_L); val right = level(BROW_R) - level(EYE_R)
        val eyes = if (left.isNaN()) right else if (right.isNaN()) left else min(left, right)
        if (eyes.isNaN() || eyes < SOCKET) return Result(if (eyes.isNaN()) 0f else eyes, null, b, 0f)
        // dentro il viso la curva, fuori la superficie di prima; anche dove la zona si è fermata (colletto) si sfuma, per non fare gradini
        val hops = IntArray(nv) { if (on[it]) FAR else 0 }; var h = 1; var edge = (0 until b).map { todo[it] }.filter { v -> (vStart[v] until vStart[v + 1]).any { !on[vNb[it]] } }
        while (edge.isNotEmpty() && h < FAR) { val next = ArrayList<Int>(); for (v in edge) if (hops[v] == FAR) hops[v] = h
            for (v in edge) for (q in vStart[v] until vStart[v + 1]) { val x = vNb[q]; if (hops[x] == FAR) next.add(x) }; edge = next.distinct(); h++ }
        fun ease(x: Float): Float { val y = x.coerceIn(0f, 1f); return y * y * (3 - 2 * y) }
        val s = FloatArray(nv); for (q in 0 until b) { val v = todo[q]; s[v] = ease((REACH - ring(v)) / (REACH - 1.05f)) * ease(hops[v] / FAR.toFloat()) * (fit(v).toFloat() - p[v * 3 + 2]) }
        val o = w.copyOf(); var sum = 0.0
        for (q in 0 until b) { val v = todo[q]; sum += abs(s[v]); for (k in 0..2) o[v * 3 + k] -= s[v] * u * cam.eye[k] }
        return Result(eyes, o, b, (sum / b).toFloat())
    }

    /** soglia di MediaPipe per cercare un viso dietro: il colletto o i capelli ne coprono metà, con la soglia normale non lo vede */
    const val CONFIDENCE = 0.15f
    /** orbite incavate almeno così (larghezze di viso) perché sia un viso davvero */
    const val SOCKET = 0.009f
    /** quanto perde nel voto di «Forme da provare» (0..1) una forma con un viso sulla nuca */
    const val PENALTY = 0.05f
    private const val REACH = 1.35f
    private const val FAR = 8          // archi dal bordo della zona su cui si sfuma
    /** inquadrature da dietro: quanto riquadro (1 = come davanti), sfocatura in pixel */
    private val LOOKS = listOf(1f to 0, 0.68f to 0, 1f to 3)
    private val SEEDS = intArrayOf(9, 151, 105, 334, 159, 386)
    private val OVAL = intArrayOf(10, 297, 284, 389, 454, 361, 397, 379, 400, 152, 176, 150, 172, 132, 234, 162, 54, 67)
    private val EYE_L = intArrayOf(159, 145, 158, 153); private val EYE_R = intArrayOf(386, 374, 385, 380)
    private val BROW_L = intArrayOf(105, 66, 63); private val BROW_R = intArrayOf(334, 296, 293)
}
