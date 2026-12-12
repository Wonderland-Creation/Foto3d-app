package it.nik.foto3d.engine

import android.graphics.Bitmap
import android.graphics.Matrix
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Secondo passaggio sui volti (TripoSG).
 *
 * Il problema: TripoSG legge la foto a 224×224 pixel. In una foto di gruppo ogni viso occupa ~30 pixel, quindi il
 * modello non ha informazione da cui ricostruirlo: escono volti sfocati. Qui ogni viso si ritaglia dalla foto a
 * piena risoluzione (testa con un po' di collo), si genera a parte (il viso riempie quasi tutti i 224 pixel) e il
 * campo della testa si fonde con quello della forma intera, con un peso morbido attorno alla testa. La superficie
 * finale si estrae una volta sola dal campo fuso: nessuna cucitura fra mesh.
 *
 * Sistema dell'app (come TripoSgEngine): X = verso chi scatta, Y = destra della foto, Z = su.
 */
object FaceGraft {

    /** Un viso nella foto: riquadro in pixel. */
    class Face(val x0: Float, val y0: Float, val x1: Float, val y1: Float) {
        val cx get() = (x0 + x1) / 2
        val cy get() = (y0 + y1) / 2
        val size get() = max(x1 - x0, y1 - y0)
    }

    /**
     * Volti nella foto. MediaPipe perde i visi inclinati (un neonato sdraiato in braccio): si cerca anche sulla
     * foto ruotata di ±30° e si uniscono i riquadri (stesso viso = centri vicini).
     */
    fun detect(lm: Landmarks, photo: Bitmap, max: Int = 6): List<Face> {
        val all = ArrayList<Face>()
        for (deg in intArrayOf(0, 30, -30)) {
            val m = Matrix().apply { setRotate(deg.toFloat(), photo.width / 2f, photo.height / 2f) }
            val rot = if (deg == 0) photo else Bitmap.createBitmap(photo, 0, 0, photo.width, photo.height, m, true)
            // la rotazione con «filter» allarga il bitmap: centro del ruotato = centro della foto
            val dx = (rot.width - photo.width) / 2f; val dy = (rot.height - photo.height) / 2f
            val inv = Matrix().apply { setRotate(-deg.toFloat(), photo.width / 2f, photo.height / 2f) }
            val found = runCatching { lm.faces(rot, max) }.getOrDefault(emptyList())
            for (p in found) {
                val n = p.size / 3
                val pts = FloatArray(n * 2)
                for (k in 0 until n) { pts[k * 2] = p[k * 3] - dx; pts[k * 2 + 1] = p[k * 3 + 1] - dy }
                if (deg != 0) inv.mapPoints(pts)
                var x0 = Float.MAX_VALUE; var y0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var y1 = -Float.MAX_VALUE
                for (k in 0 until n) {
                    x0 = min(x0, pts[k * 2]); x1 = max(x1, pts[k * 2]); y0 = min(y0, pts[k * 2 + 1]); y1 = max(y1, pts[k * 2 + 1])
                }
                val f = Face(x0, y0, x1, y1)
                if (all.none { hypot(it.cx - f.cx, it.cy - f.cy) < 0.5f * max(it.size, f.size) }) all.add(f)
            }
            if (rot !== photo) rot.recycle()
        }
        return all.take(max)
    }

    /**
     * I volti che vale la pena rifare: troppo piccoli rispetto al soggetto per avere dettaglio a 224 pixel
     * (un ritratto, dove il viso è già grande, resta com'è).
     */
    fun worthIt(faces: List<Face>, subjectSide: Float): List<Int> =
        faces.indices.filter { faces[it].size < 0.3f * subjectSide && faces[it].size > 0.04f * subjectSide }

    /**
     * Ritaglio quadrato della testa i dal soggetto scontornato (fg, coordinate della foto): solo i pixel più vicini a
     * quel viso che agli altri e non oltre ~1,1 misure di viso dal centro. Restituisce il ritaglio e il suo angolo.
     */
    fun crop(fg: Bitmap, faces: List<Face>, i: Int): Pair<Bitmap, IntArray> {
        val f = faces[i]
        val s = f.size
        val side = (1.9f * s).roundToInt()
        val x0 = (f.cx - side / 2f).roundToInt(); val y0 = (f.cy - 0.12f * s - side / 2f).roundToInt()
        val w = fg.width; val h = fg.height
        val out = IntArray(side * side)
        val src = IntArray(w * h); fg.getPixels(src, 0, w, 0, 0, w, h)
        for (y in 0 until side) for (x in 0 until side) {
            val px = x0 + x; val py = y0 + y
            if (px !in 0 until w || py !in 0 until h) continue
            val d = hypot(px - f.cx, py - f.cy) / s
            if (d > 1.1f) continue
            var mine = true
            for (j in faces.indices) if (j != i && hypot(px - faces[j].cx, py - faces[j].cy) / faces[j].size < d) { mine = false; break }
            if (mine) out[y * side + x] = src[py * w + px]
        }
        return Bitmap.createBitmap(out, side, side, Bitmap.Config.ARGB_8888) to intArrayOf(x0, y0)
    }

    // ------------------------------------------------------------------ geometria

    /** Punti di superficie (coordinate dell'app) da una griglia n³ di occupazione, indice i + n·(j + n·k). */
    fun surfacePoints(occ: FloatArray, n: Int, b: Float): FloatArray {
        val st = 2f * b / (n - 1)
        val out = FloatArrayList()
        fun id(i: Int, j: Int, k: Int) = i + n * (j + n * k)
        for (k in 0 until n - 1) for (j in 0 until n - 1) for (i in 0 until n - 1) {
            val v = occ[id(i, j, k)] > 0
            if ((occ[id(i + 1, j, k)] > 0) != v) out.add(-b + (i + 0.5f) * st, -b + j * st, -b + k * st)
            if ((occ[id(i, j + 1, k)] > 0) != v) out.add(-b + i * st, -b + (j + 0.5f) * st, -b + k * st)
            if ((occ[id(i, j, k + 1)] > 0) != v) out.add(-b + i * st, -b + j * st, -b + (k + 0.5f) * st)
        }
        return out.toArray()
    }

    /**
     * Corrispondenza pixel ↔ forma: il riquadro del soggetto nella foto (bx, by, bw, bh) e quello della forma vista
     * da davanti (Y, Z) si sovrappongono con una scala sola (lato lungo su lato lungo), allineati in alto a sinistra.
     */
    class Frame(val loY: Float, val topZ: Float, val spx: Float, val bx: Float, val by: Float) {
        fun toY(px: Float) = loY + (px - bx) / spx
        fun toZ(py: Float) = topZ - (py - by) / spx
        fun toPx(y: Float) = bx + (y - loY) * spx
        fun toPy(z: Float) = by + (topZ - z) * spx
    }

    fun frame(pts: FloatArray, bx: Float, by: Float, bw: Float, bh: Float): Frame {
        var y0 = Float.MAX_VALUE; var y1 = -Float.MAX_VALUE; var z0 = Float.MAX_VALUE; var z1 = -Float.MAX_VALUE
        for (q in 0 until pts.size / 3) {
            y0 = min(y0, pts[q * 3 + 1]); y1 = max(y1, pts[q * 3 + 1]); z0 = min(z0, pts[q * 3 + 2]); z1 = max(z1, pts[q * 3 + 2])
        }
        val spx = max(bw, bh) / max(y1 - y0, z1 - z0)
        return Frame(y0, z1, spx, bx, by)
    }

    /** Una testa pronta per la fusione: dove sta, che scala ha, come si passa dal gruppo a lei. */
    class Head(
        val q: TripoSgEngine.Query, val g: Frame, val h: Frame, val cropX: Int, val cropY: Int,
        /** unità della testa → unità del gruppo */ val s: Float,
        /** rifinitura (gruppo): p' = (p − cen)·sc + cen + t */ val sc: Float, val t: FloatArray, val cen: FloatArray,
        val depth: Float, val fsz: Float, val note: String,
    )

    /**
     * Mette la testa al suo posto: in pianta (Y, Z) la dice la foto; la profondità X si cerca facendo combaciare la
     * testa con la forma intera nella finestra del viso, poi qualche giro di ICP (solo traslazione e scala).
     * Null se le due forme non combaciano (testa sbagliata o viso non trovato nella forma).
     */
    fun place(q: TripoSgEngine.Query, groupPts: FloatArray, g: Frame, headPts: FloatArray, h: Frame,
              face: Face, cropX: Int, cropY: Int): Head? {
        val s = h.spx / g.spx
        val fsz = face.size / g.spx
        val cY = g.toY(face.cx); val cZ = g.toZ(face.cy - 0.12f * face.size)
        val half = 0.5f * fsz
        val G = window(groupPts, cY, cZ, half)
        // testa nel sistema del gruppo (profondità ancora da trovare)
        val n = headPts.size / 3
        val P = FloatArrayList()
        for (k in 0 until n) {
            val y = g.toY(h.toPx(headPts[k * 3 + 1]) + cropX)
            val z = g.toZ(h.toPy(headPts[k * 3 + 2]) + cropY)
            if (abs(y - cY) < half && abs(z - cZ) < half) P.add(s * headPts[k * 3], y, z)
        }
        val H0 = P.toArray()
        if (G.size < 300 || H0.size < 300) return null
        val H = subsample(H0, 1500)
        val grid = NearGrid(G, fsz / 12f)
        fun cost(dx: Float): Float {
            var sum = 0.0
            for (k in 0 until H.size / 3) sum += grid.nearest(H[k * 3] + dx, H[k * 3 + 1], H[k * 3 + 2])
            return (sum / (H.size / 3)).toFloat()
        }
        var gx0 = Float.MAX_VALUE; var gx1 = -Float.MAX_VALUE; var hx0 = Float.MAX_VALUE; var hx1 = -Float.MAX_VALUE
        for (k in 0 until G.size / 3) { gx0 = min(gx0, G[k * 3]); gx1 = max(gx1, G[k * 3]) }
        for (k in 0 until H.size / 3) { hx0 = min(hx0, H[k * 3]); hx1 = max(hx1, H[k * 3]) }
        val lo = gx0 - hx1; val hi = gx1 - hx0
        var best = 0f; var bc = Float.MAX_VALUE
        for (k in 0..80) { val dx = lo + (hi - lo) * k / 80f; val c = cost(dx); if (c < bc) { bc = c; best = dx } }
        val stp = (hi - lo) / 80f
        for (k in -10..10) { val dx = best + stp * k / 10f; val c = cost(dx); if (c < bc) { bc = c; best = dx } }
        // ICP: traslazione e scala, coppie più vicine (80% migliori)
        val t = floatArrayOf(best, 0f, 0f); var sc = 1f
        val cen = floatArrayOf(0f, cY, cZ)
        val m = H.size / 3
        val Q = FloatArray(H.size); val Bm = FloatArray(H.size); val d = FloatArray(m)
        repeat(15) {
            for (k in 0 until m) for (c in 0..2) Q[k * 3 + c] = (H[k * 3 + c] - cen[c]) * sc + cen[c] + t[c]
            for (k in 0 until m) d[k] = grid.nearestInto(Q[k * 3], Q[k * 3 + 1], Q[k * 3 + 2], Bm, k * 3)
            val thr = d.copyOf().also { it.sort() }[(0.8f * (m - 1)).toInt()]
            val ma = FloatArray(3); val mb = FloatArray(3); var cnt = 0
            for (k in 0 until m) if (d[k] <= thr) { cnt++; for (c in 0..2) { ma[c] += Q[k * 3 + c]; mb[c] += Bm[k * 3 + c] } }
            if (cnt == 0) return@repeat
            for (c in 0..2) { ma[c] /= cnt; mb[c] /= cnt; t[c] += mb[c] - ma[c] }
            var ab = 0.0; var aa = 0.0
            for (k in 0 until m) if (d[k] <= thr) for (c in 0..2) {
                val a = Q[k * 3 + c] - ma[c]; val b = Bm[k * 3 + c] - mb[c]; ab += a * b; aa += a * a
            }
            if (aa > 1e-9) sc *= (ab / aa).toFloat().coerceIn(0.9f, 1.1f)
        }
        // scarto finale in % del viso: oltre il 12% la testa non è stata messa bene, meglio rinunciare
        var sum = 0.0
        for (k in 0 until m) {
            sum += grid.nearest((H[k * 3] - cen[0]) * sc + cen[0] + t[0], (H[k * 3 + 1] - cen[1]) * sc + cen[1] + t[1],
                (H[k * 3 + 2] - cen[2]) * sc + cen[2] + t[2])
        }
        val err = (sum / m / fsz * 100).toFloat()
        var gd = 0.0; for (k in 0 until G.size / 3) gd += G[k * 3]
        val depth = (gd / (G.size / 3)).toFloat()
        val note = "scala ${"%.2f".format(s * sc)}, scarto ${"%.1f".format(err)}% del viso"
        if (err > 12f) return null
        return Head(q, g, h, cropX, cropY, s, sc, t, cen, depth, fsz, note)
    }

    /** Peso della testa nel punto (1 dentro, 0 fuori, morbido sul bordo): ellissoide attorno alla testa. */
    private fun weight(hd: Head, x: Float, y: Float, z: Float): Float {
        val r = sqrt(((y - hd.cen[1]) / (0.62f * hd.fsz)).let { it * it } +
            ((z - hd.cen[2]) / (0.75f * hd.fsz)).let { it * it } + ((x - hd.depth) / (0.75f * hd.fsz)).let { it * it })
        return ((1f - r) / 0.3f).coerceIn(0f, 1f)
    }

    /** Campo fuso: forma intera, e dentro ogni testa il campo della testa generata dal ritaglio. */
    class Fused(private val base: TripoSgEngine.Query, private val heads: List<Head>, private val b: Float) : TripoSgEngine.Field {
        override fun values(pts: FloatArray, progress: (Float) -> Unit): FloatArray {
            val out = base.values(pts, progress)
            val n = pts.size / 3
            for (hd in heads) {
                val idx = IntArrayList(); val qp = FloatArrayList(); val ws = FloatArrayList()
                for (k in 0 until n) {
                    val x = pts[k * 3]; val y = pts[k * 3 + 1]; val z = pts[k * 3 + 2]
                    val w = weight(hd, x, y, z)
                    if (w <= 0f) continue
                    // gruppo → testa
                    val qx = (x - hd.t[0] - hd.cen[0]) / hd.sc + hd.cen[0]
                    val qy = (y - hd.t[1] - hd.cen[1]) / hd.sc + hd.cen[1]
                    val qz = (z - hd.t[2] - hd.cen[2]) / hd.sc + hd.cen[2]
                    val hy = hd.h.toY(hd.g.toPx(qy) - hd.cropX)
                    val hz = hd.h.toZ(hd.g.toPy(qz) - hd.cropY)
                    val hx = qx / hd.s
                    if (abs(hx) >= b || abs(hy) >= b || abs(hz) >= b) continue
                    idx.add(k); qp.add(hx, hy, hz); ws.add(w)
                }
                if (idx.size == 0) continue
                val hv = hd.q.values(qp.toArray())
                for (m in 0 until idx.size) { val k = idx[m]; val w = ws[m]; out[k] = (1 - w) * out[k] + w * hv[m] }
            }
            return out
        }
    }

    // ------------------------------------------------------------------ appoggi

    private fun window(p: FloatArray, cy: Float, cz: Float, half: Float): FloatArray {
        val o = FloatArrayList()
        for (k in 0 until p.size / 3) if (abs(p[k * 3 + 1] - cy) < half && abs(p[k * 3 + 2] - cz) < half) o.add(p[k * 3], p[k * 3 + 1], p[k * 3 + 2])
        return o.toArray()
    }

    private fun subsample(p: FloatArray, max: Int): FloatArray {
        val n = p.size / 3
        if (n <= max) return p
        val o = FloatArray(max * 3)
        for (k in 0 until max) { val s = (k.toLong() * n / max).toInt(); for (c in 0..2) o[k * 3 + c] = p[s * 3 + c] }
        return o
    }

    /** Punto più vicino con una griglia a celle (cerca nelle celle vicine, allarga se vuote). */
    private class NearGrid(private val p: FloatArray, private val cell: Float) {
        private val map = HashMap<Long, IntArrayList>()
        private fun key(i: Int, j: Int, k: Int) = (i.toLong() and 0x1FFFFF) or ((j.toLong() and 0x1FFFFF) shl 21) or ((k.toLong() and 0x1FFFFF) shl 42)
        private fun c(v: Float) = kotlin.math.floor(v / cell).toInt()
        init { for (q in 0 until p.size / 3) map.getOrPut(key(c(p[q * 3]), c(p[q * 3 + 1]), c(p[q * 3 + 2]))) { IntArrayList() }.add(q) }
        fun nearest(x: Float, y: Float, z: Float): Float = nearestInto(x, y, z, null, 0)
        fun nearestInto(x: Float, y: Float, z: Float, out: FloatArray?, at: Int): Float {
            val ci = c(x); val cj = c(y); val ck = c(z)
            var best = Float.MAX_VALUE; var bq = -1
            var r = 1
            while (r <= 8) {
                for (i in ci - r..ci + r) for (j in cj - r..cj + r) for (k in ck - r..ck + r) {
                    val l = map[key(i, j, k)] ?: continue
                    for (m in 0 until l.size) {
                        val q = l[m]
                        val dx = p[q * 3] - x; val dy = p[q * 3 + 1] - y; val dz = p[q * 3 + 2] - z
                        val d = dx * dx + dy * dy + dz * dz
                        if (d < best) { best = d; bq = q }
                    }
                }
                if (bq >= 0 && sqrt(best) <= r * cell) break
                r *= 2
            }
            if (bq < 0) return Float.MAX_VALUE / 4
            if (out != null) { out[at] = p[bq * 3]; out[at + 1] = p[bq * 3 + 1]; out[at + 2] = p[bq * 3 + 2] }
            return sqrt(best)
        }
    }

    class FloatArrayList {
        private var a = FloatArray(1024); var size = 0; private set
        fun add(vararg v: Float) { if (size + v.size > a.size) a = a.copyOf(max(a.size * 2, size + v.size)); for (x in v) a[size++] = x }
        operator fun get(i: Int) = a[i]
        fun toArray() = a.copyOf(size)
    }

    class IntArrayList {
        private var a = IntArray(16); var size = 0; private set
        fun add(v: Int) { if (size == a.size) a = a.copyOf(a.size * 2); a[size++] = v }
        operator fun get(i: Int) = a[i]
    }
}
