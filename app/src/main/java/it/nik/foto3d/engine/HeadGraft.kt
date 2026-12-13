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
 * Banco (tools/bench/innesto.py, bench_innesto.py, ritaglio come qui): errore del viso Planck 2.8 → 1.3, Lee 3.9 → 2.9,
 * Igea 3.4 → 2.1 (% della larghezza del viso).
 *
 * Griglia dell'app: indice i + n·(j + n·k), (i, j, k) = (X verso chi scatta, Y destra della foto, Z su), positivo dentro.
 */
object HeadGraft {
    /** contorno del viso di MediaPipe (FACE_OVAL) */
    val OVAL = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)

    /**
     * Ritaglio della testa, in larghezze di viso: sopra 0.9 (capelli), sotto 1.4 (collo e attacco delle spalle: con
     * il collo tagliato subito sotto il mento TripoSG fa una testa vuota, «a buccia»), largo 2.6 (più largo entrerebbero
     * pezzi dei vicini e TripoSG li prende per la persona).
     */
    const val ABOVE = 0.9f
    const val BELOW = 1.4f
    const val WIDTH = 2.6f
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

    /** riquadro della testa (x0, y0, x1, y1) in pixel della foto, dai punti del viso: come tools/bench/ritaglio_viso.py (viso14l26) */
    fun headBox(pts: FloatArray, W: Int, H: Int): IntArray {
        var x0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var y0 = Float.MAX_VALUE; var y1 = -Float.MAX_VALUE
        for (q in OVAL) { val x = pts[q * 3]; val y = pts[q * 3 + 1]; x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y) }
        val w = x1 - x0
        val cx = (x0 + x1) / 2
        val top = y0 - ABOVE * w
        val bot = y1 + BELOW * w
        val wd = WIDTH * w
        val bx = cx - wd / 2
        return intArrayOf(max(0, bx.roundToInt()), max(0, top.roundToInt()), min(W, (bx + wd).roundToInt()), min(H, bot.roundToInt()))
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
     * Velo allargato: il campo di TripoSG su certe forme è una buccia (positivo anche dentro la testa, dentro solo un
     * velo sottile sulla superficie). Rimpicciolita di k, la testa avrebbe un velo k volte più sottile e la griglia di
     * gruppo lo perderebbe fra un punto e l'altro: massimo sui 3×3×3 vicini (positivo = dentro), così si allargano solo le superfici vere
     * (quelle col loro velo dentro); le valli deboli del campo restano fuori. In posto, tre passate separabili.
     */
    fun widenVeil(g: FloatArray, n: Int) {
        val line = FloatArray(n)
        for (axis in 0 until 3) {
            val st = when (axis) { 0 -> 1; 1 -> n; else -> n * n }
            for (a in 0 until n) for (c in 0 until n) {
                val base = when (axis) { 0 -> n * (a + n * c); 1 -> a + n * n * c; else -> a + n * c }
                for (i in 0 until n) line[i] = g[base + i * st]
                for (i in 0 until n) {
                    var m = line[i]
                    if (i > 0 && line[i - 1] > m) m = line[i - 1]
                    if (i < n - 1 && line[i + 1] > m) m = line[i + 1]
                    g[base + i * st] = m
                }
            }
        }
    }

    /** valori di una griglia della testa in punti qualsiasi (trilineare; fuori dal cubo: −1, cioè fuori) */
    fun sampler(g: FloatArray, n: Int, b: Float): (FloatArray) -> FloatArray = { pts ->
        val sc = (n - 1) / (2f * b)
        FloatArray(pts.size / 3) { q ->
            val x = (pts[q * 3] + b) * sc; val y = (pts[q * 3 + 1] + b) * sc; val z = (pts[q * 3 + 2] + b) * sc
            if (x < 0 || y < 0 || z < 0 || x > n - 1 || y > n - 1 || z > n - 1) -1f else {
                val i = min(x.toInt(), n - 2); val j = min(y.toInt(), n - 2); val k = min(z.toInt(), n - 2)
                val fx = x - i; val fy = y - j; val fz = z - k
                fun v(a: Int, bb: Int, c: Int) = g[(i + a) + n * ((j + bb) + n * (k + c))]
                val c00 = v(0, 0, 0) * (1 - fx) + v(1, 0, 0) * fx; val c10 = v(0, 1, 0) * (1 - fx) + v(1, 1, 0) * fx
                val c01 = v(0, 0, 1) * (1 - fx) + v(1, 0, 1) * fx; val c11 = v(0, 1, 1) * (1 - fx) + v(1, 1, 1) * fx
                val c0 = c00 * (1 - fy) + c10 * fy; val c1 = c01 * (1 - fy) + c11 * fy
                c0 * (1 - fz) + c1 * fz
            }
        }
    }

    private fun median(a: List<Float>): Float? { if (a.isEmpty()) return null; val s = a.sorted(); return s[s.size / 2] }

    /**
     * Una testa messa nella forma di gruppo: p_gruppo = k·p_testa + t (stessa vista, nessuna rotazione).
     * [crop] = ritaglio (x0, y0, x1, y1) in pixel della foto; [map] = pixel → forma di gruppo.
     */
    class Placement(val k: Float, val tx: Float, val ty: Float, val tz: Float, val crop: IntArray, val map: PixelMap) {
        fun toFloats(): FloatArray = floatArrayOf(k, tx, ty, tz, crop[0].toFloat(), crop[1].toFloat(), crop[2].toFloat(), crop[3].toFloat()) + map.toFloats()
        companion object {
            const val SIZE = 13
            fun of(a: FloatArray) = Placement(a[0], a[1], a[2], a[3], intArrayOf(a[4].toInt(), a[5].toInt(), a[6].toInt(), a[7].toInt()), PixelMap.of(a, 8))
        }

        fun copyWith(k: Float, tx: Float, ty: Float, tz: Float) = Placement(k, tx, ty, tz, crop, map)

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
              hu0: Float, hu1: Float, hv0: Float, hv1: Float): Placement? {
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
        return Placement(k, tx, ty, tz, crop, gMap)
    }

    /**
     * Rifinitura della posa: ICP con sola scala e spostamento (stessa vista, la testa non ruota), dalla superficie della
     * testa a quella del gruppo dentro il ritaglio; si tengono le coppie più vicine (80%). [hs]: punti della superficie
     * della testa (coordinate della testa), [gs]: punti della superficie del gruppo.
     */
    fun refine(pl: Placement, hs: FloatArray, gs: FloatArray, cell: Float, iters: Int = 25, keep: Float = 0.8f): Placement {
        val m = pl.map
        val y0 = m.y(pl.crop[0].toFloat()); val y1 = m.y(pl.crop[2].toFloat())
        val zTop = m.z(pl.crop[1].toFloat()); val zBot = m.z(pl.crop[3].toFloat())
        val zLow = zBot + 0.15f * (zTop - zBot)
        fun inCrop(y: Float, z: Float, low: Float) = y > y0 && y < y1 && z > low && z < zTop
        // gruppo: punti dentro il ritaglio, in una griglia a secchi per la ricerca del più vicino
        val gp = ArrayList<Int>()
        for (q in 0 until gs.size / 3) if (inCrop(gs[q * 3 + 1], gs[q * 3 + 2], zBot)) gp.add(q)
        if (gp.size < 200) return pl
        val h = 3f * cell
        val buckets = HashMap<Long, MutableList<Int>>()
        fun key(x: Float, y: Float, z: Float): Long {
            val a = kotlin.math.floor(x / h).toLong(); val bb = kotlin.math.floor(y / h).toLong(); val c = kotlin.math.floor(z / h).toLong()
            return ((a + 100000) * 200003L + (bb + 100000)) * 200003L + (c + 100000)
        }
        for (q in gp) buckets.getOrPut(key(gs[q * 3], gs[q * 3 + 1], gs[q * 3 + 2])) { ArrayList() }.add(q)
        fun nearest(x: Float, y: Float, z: Float): Int {
            val a = kotlin.math.floor(x / h).toLong(); val bb = kotlin.math.floor(y / h).toLong(); val c = kotlin.math.floor(z / h).toLong()
            var best = -1; var bd = Float.MAX_VALUE
            for (da in -1..1) for (db in -1..1) for (dc in -1..1) {
                val l = buckets[((a + da + 100000) * 200003L + (bb + db + 100000)) * 200003L + (c + dc + 100000)] ?: continue
                for (q in l) {
                    val dx = gs[q * 3] - x; val dy = gs[q * 3 + 1] - y; val dz = gs[q * 3 + 2] - z
                    val d = dx * dx + dy * dy + dz * dz
                    if (d < bd) { bd = d; best = q }
                }
            }
            return best
        }
        var k = pl.k; var tx = pl.tx; var ty = pl.ty; var tz = pl.tz
        val n = hs.size / 3
        val dist = FloatArray(n); val match = IntArray(n)
        repeat(iters) {
            var cnt = 0
            for (q in 0 until n) {
                val x = k * hs[q * 3] + tx; val y = k * hs[q * 3 + 1] + ty; val z = k * hs[q * 3 + 2] + tz
                match[q] = -1; dist[q] = Float.MAX_VALUE
                if (!inCrop(y, z, zLow)) continue
                val j = nearest(x, y, z); if (j < 0) continue
                val dx = gs[j * 3] - x; val dy = gs[j * 3 + 1] - y; val dz = gs[j * 3 + 2] - z
                match[q] = j; dist[q] = dx * dx + dy * dy + dz * dz; cnt++
            }
            if (cnt < 100) return pl.copyWith(k, tx, ty, tz)
            val sorted = dist.filter { it < Float.MAX_VALUE }.sorted()
            val lim = sorted[((sorted.size - 1) * keep).toInt()]
            var ax = 0.0; var ay = 0.0; var az = 0.0; var bx = 0.0; var by = 0.0; var bz = 0.0; var c = 0
            for (q in 0 until n) if (match[q] >= 0 && dist[q] <= lim) {
                ax += hs[q * 3]; ay += hs[q * 3 + 1]; az += hs[q * 3 + 2]
                val j = match[q]; bx += gs[j * 3]; by += gs[j * 3 + 1]; bz += gs[j * 3 + 2]; c++
            }
            ax /= c; ay /= c; az /= c; bx /= c; by /= c; bz /= c
            var num = 0.0; var den = 0.0
            for (q in 0 until n) if (match[q] >= 0 && dist[q] <= lim) {
                val a0 = hs[q * 3] - ax; val a1 = hs[q * 3 + 1] - ay; val a2 = hs[q * 3 + 2] - az
                val j = match[q]
                num += a0 * (gs[j * 3] - bx) + a1 * (gs[j * 3 + 1] - by) + a2 * (gs[j * 3 + 2] - bz)
                den += a0 * a0 + a1 * a1 + a2 * a2
            }
            if (den <= 0) return pl.copyWith(k, tx, ty, tz)
            // la scala non si sposta più di ±25% dalla foto: oltre, l'ICP ha agganciato altro
            k = (num / den).toFloat().coerceIn(pl.k * 0.75f, pl.k * 1.25f)
            tx = (bx - k * ax).toFloat(); ty = (by - k * ay).toFloat(); tz = (bz - k * az).toFloat()
        }
        return pl.copyWith(k, tx, ty, tz)
    }

    /**
     * Campo innestato: [group] dà i valori della forma di gruppo, [heads] le teste (posa + valori nella loro forma, col
     * velo già allargato). Dentro il ritaglio la testa, con la pendenza riportata in unità di gruppo (k·v).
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
                    out[q] = (1 - w) * out[q] + w * (pl.k * v[c])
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
