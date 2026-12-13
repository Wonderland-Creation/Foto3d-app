package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Confronto fra un modello 3D e la sua foto. Il modello si «fotografa» da tante direzioni (rasterizzatore software,
 * proiezione ortografica) e si cerca la posa in cui la sua sagoma combacia meglio con quella del soggetto nella foto
 * (sovrapposizione IoU, dopo aver portato tutte e due le sagome alla stessa grandezza e allo stesso centro).
 * Poi si disegnano, nello stesso riquadro della foto: il modello ombreggiato (da sovrapporre) e la mappa delle
 * differenze (arancio = c'è nella foto ma manca nel modello, azzurro = c'è nel modello ma non nella foto).
 * Puro Kotlin (immagini come IntArray ARGB): si prova nei test.
 */
object PhotoMatch {
    /** Sagoma: on[y*w+x]. */
    class Mask(val w: Int, val h: Int, val on: BooleanArray) {
        fun area() = on.count { it }
        /** x0, y0, x1, y1 inclusi, o null se vuota */
        fun box(): IntArray? {
            var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
            for (y in 0 until h) for (x in 0 until w) if (on[y * w + x]) {
                if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
            }
            return if (x1 < 0) null else intArrayOf(x0, y0, x1, y1)
        }
    }

    /**
     * Posa: [up] = quale asse del modello sta in alto (0 = +Z, i modelli dell'app e gli STL; 1 = +Y, glTF/OBJ;
     * 2 = −Z, 3 = −Y, 4 = +X, 5 = −X); [yaw] giro attorno alla verticale, [pitch] inclinazione (positivo = visto dall'alto).
     */
    data class Pose(val up: Int, val yaw: Float, val pitch: Float)

    class Fit(val pose: Pose, val iou: Float)

    // ------------------------------------------------------------------ rotazioni
    /** Matrice 3×3 (righe) modello → vista: x a destra, y in alto, z verso chi guarda. Yaw 0 = davanti. */
    fun rotation(p: Pose): FloatArray {
        // base: asse «su» → y della vista, davanti → verso chi guarda (per +Z: il davanti dei modelli dell'app è −Y)
        val b = when (p.up) {
            0 -> floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, -1f, 0f)
            1 -> floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
            2 -> floatArrayOf(1f, 0f, 0f, 0f, 0f, -1f, 0f, 1f, 0f)
            3 -> floatArrayOf(1f, 0f, 0f, 0f, -1f, 0f, 0f, 0f, -1f)
            4 -> floatArrayOf(0f, 1f, 0f, 1f, 0f, 0f, 0f, 0f, -1f)
            else -> floatArrayOf(0f, 1f, 0f, -1f, 0f, 0f, 0f, 0f, 1f)
        }
        val cy = cos(Math.toRadians(p.yaw.toDouble())).toFloat(); val sy = sin(Math.toRadians(p.yaw.toDouble())).toFloat()
        val ry = floatArrayOf(cy, 0f, sy, 0f, 1f, 0f, -sy, 0f, cy)
        val cp = cos(Math.toRadians(p.pitch.toDouble())).toFloat(); val sp = sin(Math.toRadians(p.pitch.toDouble())).toFloat()
        val rx = floatArrayOf(1f, 0f, 0f, 0f, cp, -sp, 0f, sp, cp)
        return mul(rx, mul(ry, b))
    }

    private fun mul(a: FloatArray, b: FloatArray) = FloatArray(9) { i ->
        val r = i / 3; val c = i % 3
        a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
    }

    // ------------------------------------------------------------------ rasterizzatore
    /** Dove va il modello sull'immagine: pixel = (centro + (x − cx)·s, centro − (y − cy)·s). */
    class Frame(val cx: Float, val cy: Float, val s: Float, val px: Float, val py: Float)

    class Render(val w: Int, val h: Int, val rgb: IntArray?, val mask: Mask)

    /** Vertici ruotati (vista). */
    fun project(m: Mesh, rot: FloatArray): FloatArray {
        val p = m.pos; val o = FloatArray(p.size)
        for (v in 0 until m.vCount) {
            val x = p[v * 3]; val y = p[v * 3 + 1]; val z = p[v * 3 + 2]
            o[v * 3] = rot[0] * x + rot[1] * y + rot[2] * z
            o[v * 3 + 1] = rot[3] * x + rot[4] * y + rot[5] * z
            o[v * 3 + 2] = rot[6] * x + rot[7] * y + rot[8] * z
        }
        return o
    }

    /** Riquadro: il lato più lungo della sagoma proiettata occupa [fill] del lato dell'immagine, al centro. */
    fun normFrame(v: FloatArray, size: Int, fill: Float = 0.9f): Frame {
        var x0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var y0 = Float.MAX_VALUE; var y1 = -Float.MAX_VALUE
        for (i in 0 until v.size / 3) {
            val x = v[i * 3]; val y = v[i * 3 + 1]
            if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
        }
        val l = max(x1 - x0, y1 - y0).coerceAtLeast(1e-9f)
        return Frame((x0 + x1) / 2, (y0 + y1) / 2, size * fill / l, size / 2f, size / 2f)
    }

    /**
     * Disegna il modello (vertici già ruotati [v]) su w×h. Con [shade] ombreggiatura e colori (z-buffer),
     * altrimenti solo la sagoma.
     */
    fun render(m: Mesh, v: FloatArray, fr: Frame, w: Int, h: Int, shade: Boolean): Render {
        val on = BooleanArray(w * h)
        val rgb = if (shade) IntArray(w * h) else null
        val zb = if (shade) FloatArray(w * h) { -Float.MAX_VALUE } else null
        val col = m.col
        val lx = -0.35f; val ly = 0.55f; val lz = 0.76f
        val sx = FloatArray(3); val sy = FloatArray(3); val sz = FloatArray(3)
        for (t in 0 until m.tCount) {
            for (k in 0..2) {
                val q = m.idx[t * 3 + k] * 3
                sx[k] = fr.px + (v[q] - fr.cx) * fr.s; sy[k] = fr.py - (v[q + 1] - fr.cy) * fr.s; sz[k] = v[q + 2]
            }
            val area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0])
            if (abs(area) < 1e-9f) {
                // triangolo più piccolo di un pixel o visto di taglio: basta il pixel del primo vertice
                val x = sx[0].toInt(); val y = sy[0].toInt()
                if (!shade && x in 0 until w && y in 0 until h) on[y * w + x] = true
                continue
            }
            val bx0 = max(0, floor(min(sx[0], min(sx[1], sx[2]))).toInt()); val bx1 = min(w - 1, floor(max(sx[0], max(sx[1], sx[2]))).toInt())
            val by0 = max(0, floor(min(sy[0], min(sy[1], sy[2]))).toInt()); val by1 = min(h - 1, floor(max(sy[0], max(sy[1], sy[2]))).toInt())
            if (bx0 > bx1 || by0 > by1) continue
            var shadeK = 1f; var cr = 0.78f; var cg = 0.78f; var cb = 0.80f
            if (shade) {
                val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val c = m.idx[t * 3 + 2] * 3
                val ux = v[b] - v[a]; val uy = v[b + 1] - v[a + 1]; val uz = v[b + 2] - v[a + 2]
                val wx = v[c] - v[a]; val wy = v[c + 1] - v[a + 1]; val wz = v[c + 2] - v[a + 2]
                var nx = uy * wz - uz * wy; var ny = uz * wx - ux * wz; var nz = ux * wy - uy * wx
                val nl = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-20f)
                nx /= nl; ny /= nl; nz /= nl
                if (nz < 0f) { nx = -nx; ny = -ny; nz = -nz }
                shadeK = 0.30f + 0.62f * max(0f, nx * lx + ny * ly + nz * lz) + 0.12f * nz
                if (col != null) {
                    cr = (col[a] + col[b] + col[c]) / 3f; cg = (col[a + 1] + col[b + 1] + col[c + 1]) / 3f; cb = (col[a + 2] + col[b + 2] + col[c + 2]) / 3f
                }
            }
            val inv = 1f / area
            for (y in by0..by1) {
                val py = y + 0.5f
                for (x in bx0..bx1) {
                    val px = x + 0.5f
                    val w0 = ((sx[1] - px) * (sy[2] - py) - (sx[2] - px) * (sy[1] - py)) * inv
                    val w1 = ((sx[2] - px) * (sy[0] - py) - (sx[0] - px) * (sy[2] - py)) * inv
                    val w2 = 1f - w0 - w1
                    if (w0 < 0f || w1 < 0f || w2 < 0f) continue
                    val q = y * w + x
                    on[q] = true
                    if (zb != null && rgb != null) {
                        val z = w0 * sz[0] + w1 * sz[1] + w2 * sz[2]
                        if (z > zb[q]) {
                            zb[q] = z
                            val r = (cr * shadeK * 255f).toInt().coerceIn(0, 255)
                            val g = (cg * shadeK * 255f).toInt().coerceIn(0, 255)
                            val bb = (cb * shadeK * 255f).toInt().coerceIn(0, 255)
                            rgb[q] = (0xFF shl 24) or (r shl 16) or (g shl 8) or bb
                        }
                    }
                }
            }
        }
        return Render(w, h, rgb, Mask(w, h, on))
    }

    // ------------------------------------------------------------------ sagoma della foto, normalizzata
    /** Sagoma della foto portata su size×size con il lato più lungo al 90%, al centro (come [normFrame]). */
    fun normalize(src: Mask, size: Int, fill: Float = 0.9f): Mask {
        val b = src.box() ?: return Mask(size, size, BooleanArray(size * size))
        val l = max(b[2] - b[0] + 1, b[3] - b[1] + 1).toFloat()
        val s = size * fill / l
        val cx = (b[0] + b[2] + 1) / 2f; val cy = (b[1] + b[3] + 1) / 2f
        val out = BooleanArray(size * size)
        for (y in 0 until size) for (x in 0 until size) {
            val sx = ((x + 0.5f - size / 2f) / s + cx).toInt(); val sy = ((y + 0.5f - size / 2f) / s + cy).toInt()
            if (sx in 0 until src.w && sy in 0 until src.h) out[y * size + x] = src.on[sy * src.w + sx]
        }
        return Mask(size, size, out)
    }

    fun iou(a: Mask, b: Mask): Float {
        var i = 0; var u = 0
        for (q in a.on.indices) { val x = a.on[q]; val y = b.on[q]; if (x && y) i++; if (x || y) u++ }
        return if (u == 0) 0f else i.toFloat() / u
    }

    // ------------------------------------------------------------------ ricerca della posa
    /**
     * Prova tutte le direzioni (6 assi «su» × 24 giri × 5 inclinazioni) su sagome piccole, poi rifinisce le migliori.
     * A parità quasi perfetta preferisce la posa «di fronte» dei modelli dell'app (Z in alto, yaw 0): le sagome
     * davanti e dietro sono speculari e un oggetto simmetrico le ha uguali.
     */
    fun fit(m: Mesh, photo: Mask, progress: (Float) -> Unit = {}): Fit {
        val small = if (m.tCount > 20_000) Light.decimate(m, 20_000) else m
        val s1 = 64
        val ref1 = normalize(photo, s1)
        data class C(val p: Pose, val s: Float)
        val all = ArrayList<C>()
        val pitches = floatArrayOf(-30f, -15f, 0f, 15f, 30f)
        var done = 0; val tot = 6 * 24 * pitches.size
        for (up in 0..5) for (yi in 0 until 24) for (pt in pitches) {
            val p = Pose(up, yi * 15f, pt)
            all.add(C(p, score(small, p, ref1, s1) + prior(p)))
            if (++done % 48 == 0) progress(0.8f * done / tot)
        }
        all.sortByDescending { it.s }
        val s2 = 128
        val ref2 = normalize(photo, s2)
        var best = all[0].p; var bestS = -1f
        for ((n, c) in all.take(4).withIndex()) {
            var p = c.p; var sc = score(small, p, ref2, s2) + prior(p)
            for (step in floatArrayOf(6f, 3f, 1.5f)) {
                var improved = true
                while (improved) {
                    improved = false
                    for ((dy, dp) in listOf(step to 0f, -step to 0f, 0f to step, 0f to -step)) {
                        val q = Pose(p.up, (p.yaw + dy + 360f) % 360f, (p.pitch + dp).coerceIn(-80f, 80f))
                        val s = score(small, q, ref2, s2) + prior(q)
                        if (s > sc + 1e-4f) { sc = s; p = q; improved = true }
                    }
                }
            }
            if (sc > bestS) { bestS = sc; best = p }
            progress(0.8f + 0.2f * (n + 1) / 4)
        }
        return Fit(best, score(m, best, normalize(photo, 192), 192))
    }

    private fun prior(p: Pose): Float {
        val dy = min(p.yaw, 360f - p.yaw)
        return (if (p.up == 0) 0.004f else 0f) + (if (dy <= 30f) 0.004f * (1f - dy / 30f) else 0f)
    }

    /** IoU fra la sagoma del modello nella posa e la sagoma della foto (normalizzate a size×size). */
    fun score(m: Mesh, p: Pose, ref: Mask, size: Int): Float {
        val v = project(m, rotation(p))
        return iou(render(m, v, normFrame(v, size), size, size, false).mask, ref)
    }

    // ------------------------------------------------------------------ immagini del confronto, nel riquadro della foto
    class Compare(
        val w: Int, val h: Int,
        /** modello ombreggiato, trasparente fuori dalla sagoma */
        val model: IntArray,
        /** foto in grigio + arancio (manca nel modello) + azzurro (in più nel modello) + contorno del modello */
        val diff: IntArray,
        val iou: Float,
        /** frazione della sagoma della foto che il modello non copre */
        val missing: Float,
        /** parte del modello fuori dalla sagoma della foto, rispetto all'area della foto */
        val extra: Float,
    )

    /**
     * [photo] = soggetto ritagliato (ARGB, trasparente fuori) w×h. Il modello si mette sopra alla stessa grandezza
     * e allo stesso centro della sagoma della foto.
     */
    fun compare(m: Mesh, pose: Pose, photo: IntArray, w: Int, h: Int): Compare {
        val on = BooleanArray(w * h) { (photo[it] ushr 24) > 127 }
        val pm = Mask(w, h, on)
        val b = pm.box() ?: throw IllegalArgumentException("Nella foto non trovo il soggetto")
        val v = project(m, rotation(pose))
        val nf = normFrame(v, 1000)
        val l = max(b[2] - b[0] + 1, b[3] - b[1] + 1).toFloat()
        // stesso criterio di normalize(): lato lungo del modello = lato lungo della sagoma della foto
        val fr = Frame(nf.cx, nf.cy, nf.s / 900f * l, (b[0] + b[2] + 1) / 2f, (b[1] + b[3] + 1) / 2f)
        val r = render(m, v, fr, w, h, true)
        val mm = r.mask.on
        var inter = 0; var uni = 0; var miss = 0; var extra = 0; var pa = 0
        val diff = IntArray(w * h)
        for (q in 0 until w * h) {
            val a = on[q]; val c = mm[q]
            if (a) pa++
            if (a && c) inter++
            if (a || c) uni++
            if (a && !c) miss++
            if (c && !a) extra++
            val px = photo[q]
            val alpha = (px ushr 24) / 255f
            val lum = (((px shr 16) and 255) * 0.3f + ((px shr 8) and 255) * 0.59f + (px and 255) * 0.11f) * alpha
            var rr = 30f + lum * 0.55f; var gg = 32f + lum * 0.55f; var bb = 36f + lum * 0.55f
            if (a && !c) { rr = rr * 0.35f + 255f * 0.65f; gg = gg * 0.35f + 140f * 0.65f; bb = bb * 0.35f }
            else if (c && !a) { rr *= 0.35f; gg = gg * 0.35f + 170f * 0.65f; bb = bb * 0.35f + 255f * 0.65f }
            diff[q] = (0xFF shl 24) or (rr.toInt().coerceIn(0, 255) shl 16) or (gg.toInt().coerceIn(0, 255) shl 8) or bb.toInt().coerceIn(0, 255)
        }
        // contorno del modello in bianco
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            val q = y * w + x
            if (mm[q] && (!mm[q - 1] || !mm[q + 1] || !mm[q - w] || !mm[q + w])) diff[q] = 0xFFFFFFFF.toInt()
        }
        val model = IntArray(w * h) { if (mm[it]) r.rgb!![it] else 0 }
        return Compare(w, h, model, diff, if (uni == 0) 0f else inter.toFloat() / uni,
            if (pa == 0) 0f else miss.toFloat() / pa, if (pa == 0) 0f else extra.toFloat() / pa)
    }
}
