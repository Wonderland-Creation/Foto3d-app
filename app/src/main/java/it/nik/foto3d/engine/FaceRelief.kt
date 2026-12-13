package it.nik.foto3d.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Rilievo dei volti (TripoSG). TripoSG legge la foto a 224 pixel: in una foto di gruppo ogni viso è largo ~30 pixel
 * e il viso della forma esce impastato. Qui ogni viso:
 *  1. si trova anche se piccolo (MediaPipe sulla foto intera perde i visi piccoli: si cerca anche a riquadri);
 *  2. si ritaglia dalla foto a piena risoluzione e si ingrandisce, così MediaPipe dà 478 punti 3D precisi;
 *  3. i punti vanno nello spazio della forma (scala dalla sagoma, profondità agganciata al davanti della forma);
 *  4. il campo della forma si sposta lungo la profondità fino al rilievo dei punti, con un peso morbido che va a zero
 *     sul contorno del viso e dietro la superficie: niente cuciture, il resto della forma non si tocca.
 * Misurato sul banco dei volti (tools/bench/bench_volti.py, stesso calcolo in volti.relief_grid).
 *
 * Griglia dell'app: indice i + n·(j + n·k), (i, j, k) = (X verso chi scatta, Y destra della foto, Z su), positivo dentro.
 */
object FaceRelief {
    /** contorno del viso di MediaPipe (FACE_OVAL), in ordine */
    val OVAL = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)

    /** Triangoli dei 468 punti del viso (MediaPipe canonical_face_model, Apache 2.0): file viso_triangoli.txt. */
    fun parseTriangles(text: String): IntArray = text.split(',', '\n', ' ').filter { it.isNotBlank() }.map { it.trim().toInt() }.toIntArray()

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

    // ------------------------------------------------------------------ rilievo sul campo (Kotlin puro)
    /**
     * Spostamento in profondità del campo: d (per colonna (j, k), già pesato) e davanti lisciato della forma.
     * disp(x, y, z) = d(y, z) · caduta, con caduta = 1 sul davanti e 0 a «back» dietro di esso.
     */
    class Plan(val n: Int, val b: Float, val d: FloatArray, val front: FloatArray, val back: Float, val notes: List<String>) {
        private val st = 2f * b / (n - 1)
        private fun bil(a: FloatArray, y: Float, z: Float): Float {
            val fy = ((y + b) / st).coerceIn(0f, n - 1f); val fz = ((z + b) / st).coerceIn(0f, n - 1f)
            val j0 = min(floor(fy).toInt(), n - 2); val k0 = min(floor(fz).toInt(), n - 2)
            val ty = fy - j0; val tz = fz - k0
            val a00 = a[j0 + n * k0]; val a10 = a[j0 + 1 + n * k0]; val a01 = a[j0 + n * (k0 + 1)]; val a11 = a[j0 + 1 + n * (k0 + 1)]
            return (a00 * (1 - ty) + a10 * ty) * (1 - tz) + (a01 * (1 - ty) + a11 * ty) * tz
        }
        fun disp(x: Float, y: Float, z: Float): Float {
            val dd = bil(d, y, z)
            if (dd == 0f) return 0f
            val below = ((bil(front, y, z) - x) / back).coerceIn(0f, 1f)
            return dd * (1 - below * below * (3 - 2 * below))
        }
        /** Da salvare con la griglia: chi riprende il lavoro deve leggere il campo con lo stesso rilievo. */
        fun toFloats(): FloatArray = floatArrayOf(n.toFloat(), b, back) + d + front

        /** Punti spostati: dove leggere il campo originale per avere il campo col rilievo. */
        fun source(pts: FloatArray): FloatArray {
            val o = pts.copyOf()
            for (q in 0 until pts.size / 3) o[q * 3] = pts[q * 3] - disp(pts[q * 3], pts[q * 3 + 1], pts[q * 3 + 2])
            return o
        }
    }

    fun fromFloats(a: FloatArray): Plan? = runCatching {
        val n = a[0].toInt()
        if (a.size != 3 + 2 * n * n) return null
        Plan(n, a[1], a.copyOfRange(3, 3 + n * n), a.copyOfRange(3 + n * n, 3 + 2 * n * n), a[2], emptyList())
    }.getOrNull()

    /**
     * Prepara il rilievo. grid: campo n³ dell'app; lms: punti dei visi in pixel della foto; (u0, v0, u1, v1): riquadro
     * del soggetto nella stessa foto (quello che TripoSG ha visto). null se non c'è niente da fare.
     */
    fun plan(grid: FloatArray, n: Int, b: Float, lms: List<FloatArray>, u0: Float, v0: Float, u1: Float, v1: Float,
             tri: IntArray, inner: Float = 0.55f, back: Float = 0.35f): Plan? {
        if (lms.isEmpty()) return null
        val st = 2f * b / (n - 1)
        // davanti: per ogni colonna (j, k) la X più grande dentro, col passaggio per zero
        val D = FloatArray(n * n) { Float.NaN }
        var jMin = n; var jMax = -1; var kMin = n; var kMax = -1
        for (k in 0 until n) for (j in 0 until n) {
            var i = n - 1
            val base = n * (j + n * k)
            while (i >= 0 && grid[i + base] <= 0f) i--
            if (i < 0) continue
            val f0 = grid[i + base]
            val t = if (i + 1 < n) { val f1 = grid[i + 1 + base]; if (f1 != f0) (f0 / (f0 - f1)).coerceIn(0f, 1f) else 0f } else 0f
            D[j + n * k] = -b + (i + t) * st
            jMin = min(jMin, j); jMax = max(jMax, j); kMin = min(kMin, k); kMax = max(kMax, k)
        }
        if (jMax < 0) return null
        val Y0 = -b + jMin * st; val Y1 = -b + jMax * st; val Z0 = -b + kMin * st; val Z1 = -b + kMax * st
        val a = 0.5f * ((Y1 - Y0) / (u1 - u0) + (Z1 - Z0) / (v1 - v0))
        val bu = (Y0 + Y1) / 2 - a * (u0 + u1) / 2
        val bv = (Z0 + Z1) / 2 + a * (v0 + v1) / 2
        val Ds = gaussian(fillNearest(D, n), n, 0.7f)
        fun bilD(y: Float, z: Float): Float {
            val fy = ((y + b) / st).coerceIn(0f, n - 1f); val fz = ((z + b) / st).coerceIn(0f, n - 1f)
            val j0 = min(floor(fy).toInt(), n - 2); val k0 = min(floor(fz).toInt(), n - 2)
            val ty = fy - j0; val tz = fz - k0
            return (Ds[j0 + n * k0] * (1 - ty) + Ds[j0 + 1 + n * k0] * ty) * (1 - tz) + (Ds[j0 + n * (k0 + 1)] * (1 - ty) + Ds[j0 + 1 + n * (k0 + 1)] * ty) * tz
        }
        val sum = DoubleArray(n * n); val cnt = IntArray(n * n)
        val notes = ArrayList<String>()
        var widthMax = 0f
        for ((li, L) in lms.withIndex()) {
            val m = L.size / 3
            if (m < 468) continue
            val Y = FloatArray(m) { a * L[it * 3] + bu }; val Z = FloatArray(m) { -a * L[it * 3 + 1] + bv }; val R = FloatArray(m) { -a * L[it * 3 + 2] }
            val oy = FloatArray(OVAL.size) { Y[OVAL[it]] }; val oz = FloatArray(OVAL.size) { Z[OVAL[it]] }
            val width = oy.max() - oy.min()
            if (width < 2 * st) { notes.add("viso ${li + 1}: troppo piccolo"); continue }
            widthMax = max(widthMax, width)
            // griglia fine locale: rilievo dei punti sui triangoli del viso
            val fs = width / 160
            val ly = oy.min() - 0.1f * width; val lz = oz.min() - 0.1f * width
            val nx = ceil((oy.max() - oy.min() + 0.2f * width) / fs).toInt() + 1
            val ny = ceil((oz.max() - oz.min() + 0.2f * width) / fs).toInt() + 1
            val Zf = raster(Y, Z, R, ly, lz, fs, nx, ny, tri)
            val inside = BooleanArray(nx * ny); val dist = FloatArray(nx * ny); val D0 = FloatArray(nx * ny)
            val offs = ArrayList<Float>()
            var okCount = 0
            for (q in 0 until ny) for (p in 0 until nx) {
                val y = ly + (p + 0.5f) * fs; val z = lz + (q + 0.5f) * fs; val c = p + nx * q
                inside[c] = inPoly(y, z, oy, oz)
                if (!inside[c] || Zf[c].isNaN()) continue
                okCount++
                dist[c] = polyDist(y, z, oy, oz)
                D0[c] = bilD(y, z)
                if (dist[c] > 0.25f * width) offs.add(D0[c] - Zf[c])
            }
            if (okCount < 200 || offs.size < 50) { notes.add("viso ${li + 1}: punti insufficienti, lasciato com'era"); continue }
            offs.sort()
            val off = if (offs.size % 2 == 1) offs[offs.size / 2] else 0.5f * (offs[offs.size / 2 - 1] + offs[offs.size / 2])
            var acc = 0.0
            for (q in 0 until ny) for (p in 0 until nx) {
                val c = p + nx * q
                if (!inside[c] || Zf[c].isNaN()) continue
                val t = (dist[c] / (inner * 0.5f * width)).coerceIn(0f, 1f)
                val w = t * t * (3 - 2 * t)
                val dl = (Zf[c] + off - D0[c]) * w
                val y = ly + (p + 0.5f) * fs; val z = lz + (q + 0.5f) * fs
                val j = ((y + b) / st).roundToInt().coerceIn(0, n - 1); val k = ((z + b) / st).roundToInt().coerceIn(0, n - 1)
                sum[j + n * k] += dl; cnt[j + n * k]++
                acc += abs(dl)
            }
            notes.add("viso ${li + 1}: largo ${(width / st).roundToInt()} celle, spostamento medio ${"%.1f".format(1000 * acc / okCount / width)}‰ della larghezza")
        }
        if (widthMax == 0f) return null
        val d = FloatArray(n * n) { if (cnt[it] > 0) (sum[it] / cnt[it]).toFloat() else 0f }
        val ds = gaussian(d, n, 0.6f)
        for (c in ds.indices) if (abs(ds[c]) <= 1e-6f) ds[c] = 0f
        return Plan(n, b, ds, Ds, back * widthMax, notes)
    }

    /** Campo col rilievo, dalla griglia: F'(x, y, z) = F(x − disp, y, z), interpolato lungo X. */
    fun applyGrid(grid: FloatArray, n: Int, plan: Plan): FloatArray {
        val b = plan.b; val st = 2f * b / (n - 1)
        val out = grid.copyOf()
        for (k in 0 until n) for (j in 0 until n) {
            val dd = plan.d[j + n * k]
            if (dd == 0f) continue
            val base = n * (j + n * k)
            val fr = plan.front[j + n * k]
            for (i in 0 until n) {
                val x = -b + i * st
                val below = ((fr - x) / plan.back).coerceIn(0f, 1f)
                val src = x - dd * (1 - below * below * (3 - 2 * below))
                val fi = ((src + b) / st).coerceIn(0f, n - 1f)
                val i0 = min(floor(fi).toInt(), n - 2); val t = fi - i0
                out[i + base] = grid[i0 + base] * (1 - t) + grid[i0 + 1 + base] * t
            }
        }
        return out
    }

    // ------------------------------------------------------------------ aiuti
    private fun raster(Y: FloatArray, Z: FloatArray, R: FloatArray, ly: Float, lz: Float, fs: Float, nx: Int, ny: Int, tri: IntArray): FloatArray {
        val out = FloatArray(nx * ny) { Float.NaN }
        for (t in 0 until tri.size / 3) {
            val a = tri[t * 3]; val bb = tri[t * 3 + 1]; val c = tri[t * 3 + 2]
            val xs = floatArrayOf(Y[a], Y[bb], Y[c]); val ys = floatArrayOf(Z[a], Z[bb], Z[c])
            val p0 = max(floor((xs.min() - ly) / fs - 0.5f).toInt(), 0); val p1 = min(ceil((xs.max() - ly) / fs - 0.5f).toInt(), nx - 1)
            val q0 = max(floor((ys.min() - lz) / fs - 0.5f).toInt(), 0); val q1 = min(ceil((ys.max() - lz) / fs - 0.5f).toInt(), ny - 1)
            if (p1 < p0 || q1 < q0) continue
            val den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if (abs(den) < 1e-15f) continue
            for (q in q0..q1) for (p in p0..p1) {
                val gx = ly + (p + 0.5f) * fs; val gy = lz + (q + 0.5f) * fs
                val w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
                val w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
                val w2 = 1 - w0 - w1
                if (w0 >= -1e-6f && w1 >= -1e-6f && w2 >= -1e-6f) out[p + nx * q] = w0 * R[a] + w1 * R[bb] + w2 * R[c]
            }
        }
        return out
    }

    fun inPoly(x: Float, y: Float, px: FloatArray, py: FloatArray): Boolean {
        var inside = false
        val n = px.size
        for (k in 0 until n) {
            val xa = px[k]; val ya = py[k]; val xb = px[(k + 1) % n]; val yb = py[(k + 1) % n]
            if ((ya > y) != (yb > y) && x < (xb - xa) * (y - ya) / (if (yb == ya) 1e-12f else yb - ya) + xa) inside = !inside
        }
        return inside
    }

    fun polyDist(x: Float, y: Float, px: FloatArray, py: FloatArray): Float {
        var d = Float.MAX_VALUE
        val n = px.size
        for (k in 0 until n) {
            val xa = px[k]; val ya = py[k]; val ex = px[(k + 1) % n] - xa; val ey = py[(k + 1) % n] - ya
            val t = (((x - xa) * ex + (y - ya) * ey) / max(ex * ex + ey * ey, 1e-18f)).coerceIn(0f, 1f)
            d = min(d, hypot(x - xa - t * ex, y - ya - t * ey))
        }
        return d
    }

    /** Celle vuote (NaN) col valore della cella piena più vicina (a onde, in passi di griglia). */
    private fun fillNearest(D: FloatArray, n: Int): FloatArray {
        val out = D.copyOf()
        var front = ArrayDeque<Int>()
        for (c in out.indices) if (!out[c].isNaN()) front.add(c)
        if (front.isEmpty()) return FloatArray(n * n)
        while (front.isNotEmpty()) {
            val next = ArrayDeque<Int>()
            for (c in front) {
                val j = c % n; val k = c / n
                for ((dj, dk) in arrayOf(1 to 0, -1 to 0, 0 to 1, 0 to -1)) {
                    val jj = j + dj; val kk = k + dk
                    if (jj !in 0 until n || kk !in 0 until n) continue
                    val q = jj + n * kk
                    if (out[q].isNaN()) { out[q] = out[c]; next.add(q) }
                }
            }
            front = next
        }
        return out
    }

    /** Sfocatura gaussiana separabile su una griglia n×n, come scipy.ndimage.gaussian_filter (bordi a specchio). */
    fun gaussian(a: FloatArray, n: Int, sigma: Float): FloatArray {
        val r = max(1, (4 * sigma + 0.5f).toInt())
        fun m(i: Int): Int { var q = i; while (q < 0 || q >= n) q = if (q < 0) -q - 1 else 2 * n - q - 1; return q }
        val w = FloatArray(2 * r + 1) { exp(-((it - r) * (it - r)) / (2 * sigma * sigma)) }
        val s = w.sum(); for (q in w.indices) w[q] /= s
        val tmp = FloatArray(n * n); val out = FloatArray(n * n)
        for (k in 0 until n) for (j in 0 until n) { var acc = 0f; for (q in -r..r) acc += w[q + r] * a[m(j + q) + n * k]; tmp[j + n * k] = acc }
        for (k in 0 until n) for (j in 0 until n) { var acc = 0f; for (q in -r..r) acc += w[q + r] * tmp[j + n * m(k + q)]; out[j + n * k] = acc }
        return out
    }
}
