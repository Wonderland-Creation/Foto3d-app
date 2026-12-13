package it.nik.foto3d.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Teste a parte (foto di gruppo, TripoSG). TripoSG legge la foto a 224 pixel: in una foto di gruppo ogni viso ha
 * poche decine di pixel e la forma del viso esce impastata. Qui ogni persona piccola nella foto:
 *  1. si trova anche se piccola (MediaPipe sulla foto intera perde i visi piccoli: si cerca anche a riquadri);
 *  2. la sua testa si ritaglia dalla foto a piena risoluzione (dal contorno del viso: sopra i capelli, sotto il mento)
 *     e TripoSG la genera da sola, come un ritratto;
 *  3. la testa si rimette nella forma di gruppo: scala e posizione dalla foto (il ritaglio lega i pixel a entrambe le
 *     forme, ciascuna legata ai pixel dal riquadro della sua sagoma), profondità dal davanti delle due forme;
 *  4. i due campi si fondono: dentro il ritaglio vale la testa, ai lati e in basso si sfuma sul gruppo (collo, spalle,
 *     vicini).
 * Banco (tools/bench/innesto.py, bench_innesto.py): errore del viso 2.8 → 1.5 % della larghezza del viso.
 *
 * Griglia dell'app: indice i + n·(j + n·k), (i, j, k) = (X verso chi scatta, Y destra della foto, Z su), positivo dentro.
 */
object HeadGraft {
    /** contorno del viso di MediaPipe (FACE_OVAL) */
    val OVAL = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)

    /** ritaglio della testa: sopra 0.9 larghezze di viso (capelli), sotto 0.6 (mento e collo), quadrato */
    const val ABOVE = 0.9f
    const val BELOW = 0.6f
    /** sfumatura ai lati e in basso, frazione del lato del ritaglio */
    const val FADE = 0.12f
    /** solo i visi piccoli: un ritratto TripoSG lo vede già bene (frazione del lato del soggetto) */
    const val MIN_FACE = 0.03f
    const val MAX_FACE = 0.3f
    const val MAX_HEADS = 4

    class Face(val cx: Float, val cy: Float, val size: Float)

    // ------------------------------------------------------------------ visi nella foto
    /** Visi nella foto: foto intera più riquadri sovrapposti di 1/2 e 1/3 del lato (i visi piccoli si trovano lì). */
    fun find(detect: (Bitmap) -> List<FloatArray>, photo: Bitmap, maxFaces: Int = 8): List<Face> {
        val W = photo.width; val H = photo.height
        val tiles = ArrayList<IntArray>()
        tiles.add(intArrayOf(0, 0, W, H))
        for (div in intArrayOf(2, 3)) {
            val T = max(W, H) / div
            val stride = max(1, T / 2)
            var y = 0
            while (y <= max(0, H - T)) {
                var x = 0
                while (x <= max(0, W - T)) { tiles.add(intArrayOf(x, y, min(T, W - x), min(T, H - y))); x += stride }
                y += stride
            }
        }
        val out = ArrayList<Face>()
        for (t in tiles) {
            Stop.check()
            val sub = if (t[2] == W && t[3] == H) photo else Bitmap.createBitmap(photo, t[0], t[1], t[2], t[3])
            val found = runCatching { detect(sub) }.getOrDefault(emptyList())
            if (sub !== photo) sub.recycle()
            for (p in found) {
                var x0 = Float.MAX_VALUE; var y0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var y1 = -Float.MAX_VALUE
                for (q in 0 until p.size / 3) { x0 = min(x0, p[q * 3]); x1 = max(x1, p[q * 3]); y0 = min(y0, p[q * 3 + 1]); y1 = max(y1, p[q * 3 + 1]) }
                val f = Face((x0 + x1) / 2 + t[0], (y0 + y1) / 2 + t[1], max(x1 - x0, y1 - y0))
                if (out.all { hypot(it.cx - f.cx, it.cy - f.cy) > 0.5f * max(it.size, f.size) }) out.add(f)
            }
        }
        return out.take(maxFaces)
    }

    /** 478 punti del viso dal ritaglio ingrandito (fondo bianco fuori dalla foto), in pixel della foto intera. */
    fun points(detect: (Bitmap) -> List<FloatArray>, photo: Bitmap, f: Face, sidePx: Int = 512): FloatArray? {
        val side = (2f * f.size).roundToInt().coerceAtLeast(16)
        val x0 = (f.cx - side / 2f).roundToInt(); val y0 = (f.cy - 0.05f * f.size - side / 2f).roundToInt()
        val crop = Bitmap.createBitmap(sidePx, sidePx, Bitmap.Config.ARGB_8888)
        Canvas(crop).apply {
            drawColor(Color.WHITE)
            drawBitmap(photo, Rect(x0, y0, x0 + side, y0 + side), Rect(0, 0, sidePx, sidePx), Paint(Paint.FILTER_BITMAP_FLAG))
        }
        val found = runCatching { detect(crop) }.getOrDefault(emptyList())
        crop.recycle()
        val p = found.minByOrNull { q ->
            var sx = 0f; var sy = 0f; val m = q.size / 3
            for (k in 0 until m) { sx += q[k * 3]; sy += q[k * 3 + 1] }
            hypot(sx / m - sidePx / 2f, sy / m - sidePx / 2f)
        } ?: return null
        val k = side.toFloat() / sidePx
        return FloatArray(p.size) { q -> when (q % 3) { 0 -> x0 + p[q] * k; 1 -> y0 + p[q] * k; else -> p[q] * k } }
    }

    /** riquadro della testa (x0, y0, x1, y1) in pixel della foto, dai punti del viso: come tools/bench/ritaglio_viso.py */
    fun headBox(pts: FloatArray, W: Int, H: Int): IntArray {
        var x0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var y0 = Float.MAX_VALUE; var y1 = -Float.MAX_VALUE
        for (q in OVAL) { val x = pts[q * 3]; val y = pts[q * 3 + 1]; x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y) }
        val w = x1 - x0
        val cx = (x0 + x1) / 2
        val top = y0 - ABOVE * w
        val bot = y1 + BELOW * w
        val s = bot - top
        val bx = cx - s / 2
        return intArrayOf(max(0, bx.roundToInt()), max(0, top.roundToInt()), min(W, (bx + s).roundToInt()), min(H, bot.roundToInt()))
    }

    // ------------------------------------------------------------------ dalla foto alla forma
    /**
     * Pixel (u, v) → (Y, Z) della forma: il riquadro della sagoma (vista da davanti) corrisponde al riquadro del
     * soggetto nella foto; scala unica, media dei due lati. Y = cy + (u − cu)·s, Z = cz − (v − cv)·s.
     */
    class PixelMap(val s: Float, val cy: Float, val cz: Float, val cu: Float, val cv: Float) {
        fun y(u: Float) = cy + (u - cu) * s
        fun z(v: Float) = cz - (v - cv) * s
        fun u(y: Float) = cu + (y - cy) / s
        fun v(z: Float) = cv - (z - cz) / s
        fun toFloats() = floatArrayOf(s, cy, cz, cu, cv)
        companion object { fun of(a: FloatArray, o: Int = 0) = PixelMap(a[o], a[o + 1], a[o + 2], a[o + 3], a[o + 4]) }
    }

    /** riquadro della sagoma vista da davanti: (yMin, yMax, zMin, zMax), o null se la griglia è vuota */
    fun silhouette(g: FloatArray, n: Int, b: Float): FloatArray? {
        val step = 2f * b / (n - 1)
        var j0 = n; var j1 = -1; var k0 = n; var k1 = -1
        for (k in 0 until n) for (j in 0 until n) {
            val base = n * (j + n * k)
            var hit = false
            for (i in 0 until n) if (g[base + i] > 0f) { hit = true; break }
            if (hit) { j0 = min(j0, j); j1 = max(j1, j); k0 = min(k0, k); k1 = max(k1, k) }
        }
        if (j1 < 0) return null
        return floatArrayOf(-b + j0 * step, -b + j1 * step, -b + k0 * step, -b + k1 * step)
    }

    /** u0..u1, v0..v1: riquadro del soggetto in pixel (u1, v1 esclusi) */
    fun pixelMap(g: FloatArray, n: Int, b: Float, u0: Float, u1: Float, v0: Float, v1: Float): PixelMap? {
        val sb = silhouette(g, n, b) ?: return null
        val s = 0.5f * ((sb[1] - sb[0]) / (u1 - u0) + (sb[3] - sb[2]) / (v1 - v0))
        return PixelMap(s, (sb[0] + sb[1]) / 2, (sb[2] + sb[3]) / 2, (u0 + u1) / 2, (v0 + v1) / 2)
    }

    /** davanti della forma: X massimo dentro per ogni colonna (j, k); NaN dove la colonna è vuota */
    fun front(g: FloatArray, n: Int, b: Float): FloatArray {
        val step = 2f * b / (n - 1)
        val out = FloatArray(n * n) { Float.NaN }
        for (k in 0 until n) for (j in 0 until n) {
            val base = n * (j + n * k)
            for (i in n - 1 downTo 0) if (g[base + i] > 0f) { out[j + n * k] = -b + i * step; break }
        }
        return out
    }

    /**
     * Profondità tipica del «velo»: il campo di TripoSG su queste forme è spesso una buccia (dentro la testa torna
     * «fuori», positivo solo in un velo sottile sulla superficie). Mediana del massimo per colonna lungo X, dove il
     * velo è sottile (fra −0.5 e 3).
     */
    fun core(g: FloatArray, n: Int): Float {
        val vals = ArrayList<Float>()
        for (k in 0 until n) for (j in 0 until n) {
            val base = n * (j + n * k)
            var m = -Float.MAX_VALUE
            for (i in 0 until n) m = max(m, g[base + i])
            if (m > -0.5f && m < 3f) vals.add(m)
        }
        if (vals.isEmpty()) return 1f
        vals.sort()
        return vals[vals.size / 2]
    }

    private fun median(a: List<Float>): Float? { if (a.isEmpty()) return null; val s = a.sorted(); return s[s.size / 2] }

    /**
     * Una testa messa nella forma di gruppo: p_gruppo = k·p_testa + t (stessa vista, nessuna rotazione).
     * [crop] = ritaglio (x0, y0, x1, y1) in pixel della foto; [map] = pixel → forma di gruppo; [core] = velo del gruppo.
     */
    class Placement(val k: Float, val tx: Float, val ty: Float, val tz: Float, val crop: IntArray, val map: PixelMap, val core: Float) {
        fun toFloats(): FloatArray = floatArrayOf(k, tx, ty, tz, crop[0].toFloat(), crop[1].toFloat(), crop[2].toFloat(), crop[3].toFloat(), core) + map.toFloats()
        companion object {
            fun of(a: FloatArray) = Placement(a[0], a[1], a[2], a[3], intArrayOf(a[4].toInt(), a[5].toInt(), a[6].toInt(), a[7].toInt()),
                PixelMap.of(a, 9), a[8])
        }

        /** peso della testa nel punto (Y, Z) della forma di gruppo: 1 dentro il ritaglio, sfuma ai lati e in basso */
        fun weight(y: Float, z: Float): Float {
            val u = map.u(y); val v = map.v(z)
            val m = FADE * (crop[2] - crop[0])
            if (v <= crop[1] - m) return 0f
            return smooth((u - crop[0]) / m) * smooth((crop[2] - u) / m) * smooth((crop[3] - v) / m)
        }
    }

    fun smooth(x: Float): Float { val c = x.coerceIn(0f, 1f); return c * c * (3 - 2 * c) }

    /**
     * Posa della testa dalla foto. [gg]/[n]: griglia di gruppo; [gMap]: pixel → gruppo (riquadro del soggetto);
     * [hg]/[nh]: griglia della testa; [hu0]..[hv1]: riquadro del soggetto nel ritaglio, in pixel della foto intera.
     */
    fun place(gg: FloatArray, n: Int, gMap: PixelMap, hg: FloatArray, nh: Int, b: Float, crop: IntArray,
              hu0: Float, hu1: Float, hv0: Float, hv1: Float, core: Float): Placement? {
        val hMap = pixelMap(hg, nh, b, hu0, hu1, hv0, hv1) ?: return null
        val k = gMap.s / hMap.s
        // Y_g = gMap.y(u), u = hMap.u(Y_h)  →  Y_g = k·Y_h + ty
        val ty = gMap.y(hMap.cu) - k * hMap.cy
        val tz = gMap.z(hMap.cv) - k * hMap.cz
        // profondità: davanti della testa contro davanti del gruppo, nella parte centrale del ritaglio
        val fg = front(gg, n, b); val fh = front(hg, nh, b)
        val stepG = 2f * b / (n - 1); val stepH = 2f * b / (nh - 1)
        val dz = ArrayList<Float>()
        for (a in 8 until 32) for (c in 6 until 28) {
            val u = crop[0] + (crop[2] - crop[0]) * a / 39f
            val v = crop[1] + (crop[3] - crop[1]) * c / 39f
            val yg = gMap.y(u); val zg = gMap.z(v)
            val jg = ((yg + b) / stepG).roundToInt().coerceIn(0, n - 1); val kg = ((zg + b) / stepG).roundToInt().coerceIn(0, n - 1)
            val yh = (yg - ty) / k; val zh = (zg - tz) / k
            val jh = ((yh + b) / stepH).roundToInt().coerceIn(0, nh - 1); val kh = ((zh + b) / stepH).roundToInt().coerceIn(0, nh - 1)
            val a1 = fg[jg + n * kg]; val a2 = fh[jh + nh * kh]
            if (!a1.isNaN() && !a2.isNaN()) dz.add(a1 - k * a2)
        }
        val tx = median(dz) ?: return null
        return Placement(k, tx, ty, tz, crop, gMap, core)
    }

    /**
     * Campo innestato: [group] dà i valori della forma di gruppo, [heads] le teste (posa + valori nella loro forma).
     * Dentro il ritaglio la testa, riportata in unità di gruppo: k·v + core·(1 − k) (pendenza e velo come alla scala
     * del gruppo, altrimenti il velo rimpicciolito sparirebbe fra un punto della griglia e l'altro).
     */
    class Field(private val b: Float, private val group: (FloatArray) -> FloatArray,
                private val heads: List<Pair<Placement, (FloatArray) -> FloatArray>>) {
        fun values(pts: FloatArray): FloatArray {
            val out = group(pts)
            val m = pts.size / 3
            for ((pl, hv) in heads) {
                val idx = ArrayList<Int>(); val wts = ArrayList<Float>()
                for (q in 0 until m) {
                    val w = pl.weight(pts[q * 3 + 1], pts[q * 3 + 2])
                    if (w <= 0f) continue
                    val hx = (pts[q * 3] - pl.tx) / pl.k; val hy = (pts[q * 3 + 1] - pl.ty) / pl.k; val hz = (pts[q * 3 + 2] - pl.tz) / pl.k
                    if (abs(hx) > b || abs(hy) > b || abs(hz) > b) continue
                    idx.add(q); wts.add(w)
                }
                if (idx.isEmpty()) continue
                val hp = FloatArray(idx.size * 3)
                for ((c, q) in idx.withIndex()) {
                    hp[c * 3] = (pts[q * 3] - pl.tx) / pl.k; hp[c * 3 + 1] = (pts[q * 3 + 1] - pl.ty) / pl.k; hp[c * 3 + 2] = (pts[q * 3 + 2] - pl.tz) / pl.k
                }
                val v = hv(hp)
                for ((c, q) in idx.withIndex()) {
                    val w = wts[c]
                    out[q] = (1 - w) * out[q] + w * (pl.k * v[c] + pl.core * (1 - pl.k))
                }
            }
            return out
        }
    }

    /** valori della griglia di gruppo già calcolata, per i punti della griglia stessa (al punto più vicino) */
    fun gridLookup(g: FloatArray, n: Int, b: Float): (FloatArray) -> FloatArray = { pts ->
        val step = 2f * b / (n - 1)
        FloatArray(pts.size / 3) { q ->
            val i = ((pts[q * 3] + b) / step).roundToInt().coerceIn(0, n - 1)
            val j = ((pts[q * 3 + 1] + b) / step).roundToInt().coerceIn(0, n - 1)
            val k = ((pts[q * 3 + 2] + b) / step).roundToInt().coerceIn(0, n - 1)
            g[i + n * (j + n * k)]
        }
    }
}
