package it.nik.foto3d.engine

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Mani ricostruite dai 21 punti 3D di MediaPipe (Kotlin puro). Il motore fa spesso le mani a «moffola»: dita
 * fuse, a volte di numero sbagliato. Qui la mano diventa una parte vera: ogni falange è un cilindro arrotondato
 * fra due punti, il palmo è riempito, il polso prosegue nell'avambraccio. Vicino alla mano il volume del motore
 * si sostituisce con questa forma (raccordata ai bordi), lontano resta com'era.
 * Proporzioni (raggi in frazioni della larghezza del palmo, dalle nocche dell'indice a quelle del mignolo):
 * medie antropometriche di una mano adulta.
 */
object HandParts {
    /** Ossa: coppie di punti MediaPipe e raggio (frazione della larghezza del palmo). */
    private val BONES = arrayOf(
        // pollice
        intArrayOf(1, 2, 150), intArrayOf(2, 3, 135), intArrayOf(3, 4, 120),
        // indice, medio, anulare, mignolo: falange prossimale, media, distale
        intArrayOf(5, 6, 125), intArrayOf(6, 7, 112), intArrayOf(7, 8, 100),
        intArrayOf(9, 10, 128), intArrayOf(10, 11, 115), intArrayOf(11, 12, 102),
        intArrayOf(13, 14, 120), intArrayOf(14, 15, 108), intArrayOf(15, 16, 96),
        intArrayOf(17, 18, 108), intArrayOf(18, 19, 96), intArrayOf(19, 20, 86),
        // palmo: raggi grandi, riempiono lo spazio fra i metacarpi
        intArrayOf(0, 1, 230), intArrayOf(0, 5, 200), intArrayOf(0, 9, 200), intArrayOf(0, 13, 200), intArrayOf(0, 17, 190),
        intArrayOf(5, 9, 165), intArrayOf(9, 13, 165), intArrayOf(13, 17, 160), intArrayOf(1, 5, 170),
    )

    /** Mano nello spazio del volume: punti (21 × 3), ossa (a, b, raggio), larghezza del palmo, avambraccio. */
    class Hand(val p: FloatArray, val palm: Float) {
        val segs = ArrayList<FloatArray>()  // ax, ay, az, bx, by, bz, raggio
        init {
            for (b in BONES) segs.add(floatArrayOf(p[b[0] * 3], p[b[0] * 3 + 1], p[b[0] * 3 + 2], p[b[1] * 3], p[b[1] * 3 + 1], p[b[1] * 3 + 2], palm * b[2] / 1000f))
            // avambraccio: dal polso, nella direzione opposta al dito medio, lungo un palmo
            val dx = p[0] - p[27]; val dy = p[1] - p[28]; val dz = p[2] - p[29]
            val l = sqrt(dx * dx + dy * dy + dz * dz).coerceAtLeast(1e-6f)
            segs.add(floatArrayOf(p[0], p[1], p[2], p[0] + dx / l * palm * 1.2f, p[1] + dy / l * palm * 1.2f, p[2] + dz / l * palm * 1.2f, palm * 0.26f))
        }
        /** Zona sostituita: fino a «reach» dalla superficie della mano. */
        val reach get() = palm * 0.35f
        val blendIn get() = palm * 0.22f

        /** Distanza con segno dalla mano (negativa dentro). */
        fun sdf(x: Float, y: Float, z: Float): Float {
            var best = Float.MAX_VALUE
            for (s in segs) {
                val abx = s[3] - s[0]; val aby = s[4] - s[1]; val abz = s[5] - s[2]
                val apx = x - s[0]; val apy = y - s[1]; val apz = z - s[2]
                val t = ((apx * abx + apy * aby + apz * abz) / max(1e-12f, abx * abx + aby * aby + abz * abz)).coerceIn(0f, 1f)
                val qx = apx - abx * t; val qy = apy - aby * t; val qz = apz - abz * t
                best = min(best, sqrt(qx * qx + qy * qy + qz * qz) - s[6])
            }
            return best
        }

        /** Riquadro (x0, y0, z0, x1, y1, z1) della zona. */
        fun bounds(): FloatArray {
            val b = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
            for (s in segs) for (e in 0..1) for (k in 0..2) {
                b[k] = min(b[k], s[e * 3 + k] - s[6] - reach); b[k + 3] = max(b[k + 3], s[e * 3 + k] + s[6] + reach)
            }
            return b
        }
    }

    /**
     * Dai punti nella foto ai punti nel volume. pts = 21 × (u, v nell'immagine preparata, z in pixel dell'immagine
     * preparata, piccolo = vicino). La profondità del polso si prende dal volume: il davanti del motore lungo il
     * raggio del polso, meno mezzo spessore della mano. null se il raggio non incontra il volume.
     */
    fun place(pts: FloatArray, view: ShapeGuide.View, field: FloatArray, n: Int, thr: Float, r: Float): Hand? {
        if (pts.size < 63) return null
        val len = sqrt(view.dx * view.dx + view.dy * view.dy)
        val dx = view.dx / len; val dy = view.dy / len
        fun hOf(u: Float) = (u - view.bu) / view.au
        fun zOf(v: Float) = (v - view.bv) / view.av
        // larghezza del palmo in unità del volume (dalla foto: nocche 5 e 17, z compresa)
        fun d3(a: Int, b: Int): Float {
            val du = (pts[a * 3] - pts[b * 3]) * view.unit; val dv = (pts[a * 3 + 1] - pts[b * 3 + 1]) * view.unit
            val dz = (pts[a * 3 + 2] - pts[b * 3 + 2]) * view.unit
            return sqrt(du * du + dv * dv + dz * dz)
        }
        val palm = max(d3(5, 17), d3(0, 9) * 0.8f)
        if (palm <= 0f) return null
        // davanti del volume sul raggio del polso e su quello del centro del palmo (il più vicino dei due)
        val cell = 2f * r / (n - 1)
        fun frontAt(u: Float, v: Float): Float? {
            val h = hOf(u); val z = zOf(v)
            var d = r * 1.8f
            while (d > -r * 1.8f) {
                val x = d * dx + h * view.hx; val y = d * dy + h * view.hy
                val ix = (x + r) / cell; val iy = (y + r) / cell; val iz = (z + r) / cell
                if (ix in 0f..(n - 1f) && iy in 0f..(n - 1f) && iz in 0f..(n - 1f) && ShapeGuide.trilinear(field, n, ix, iy, iz) > thr) return d
                d -= cell * 0.5f
            }
            return null
        }
        val f0 = frontAt(pts[0], pts[1]); val f9 = frontAt(pts[27], pts[28])
        val (k, f) = when {
            f9 != null -> 9 to f9
            f0 != null -> 0 to f0
            else -> return null
        }
        val dRef = f - palm * 0.2f  // il centro dell'osso sta sotto la pelle
        val zRef = pts[k * 3 + 2]
        val out = FloatArray(63)
        for (j in 0 until 21) {
            val d = dRef - (pts[j * 3 + 2] - zRef) * view.unit
            val h = hOf(pts[j * 3])
            out[j * 3] = d * dx + h * view.hx; out[j * 3 + 1] = d * dy + h * view.hy; out[j * 3 + 2] = zOf(pts[j * 3 + 1])
        }
        return Hand(out, palm)
    }

    /**
     * Pendenza tipica del volume vicino alla superficie (valore per unità di lunghezza): serve a scrivere la mano
     * nello stesso «linguaggio» del motore, così il raccordo è liscio.
     */
    fun slope(field: FloatArray, n: Int, thr: Float, r: Float): Float {
        val cell = 2f * r / (n - 1)
        val g = ArrayList<Float>()
        var q = 0
        val step = max(1, n * n * n / 400_000)
        while (q < field.size - 1 && g.size < 20000) {
            val a = field[q] - thr; val b = field[q + 1] - thr
            if (q % n != n - 1 && (a > 0) != (b > 0)) g.add(abs(field[q + 1] - field[q]) / cell)
            q += step
        }
        if (g.size < 20) return 10f / cell
        g.sort(); return g[g.size / 2]
    }

    /** Valore della mano nella cella (o nel punto), raccordato col valore del motore. */
    fun blend(hand: Hand, x: Float, y: Float, z: Float, orig: Float, thr: Float, k: Float): Float {
        val s = hand.sdf(x, y, z)
        if (s >= hand.reach) return orig
        val handVal = thr - s * k
        val t = ((s - hand.blendIn) / (hand.reach - hand.blendIn)).coerceIn(0f, 1f)
        val w = t * t * (3 - 2 * t)
        return handVal * (1 - w) + orig * w
    }

    /**
     * Controllo prima di toccare il volume: la mano messa nel volume, vista dalla foto, deve cadere dentro il
     * soggetto (maschera) quasi tutta. Torna la frazione dentro.
     */
    fun agreement(hand: Hand, view: ShapeGuide.View, mask: FloatArray): Float {
        var inside = 0; var tot = 0
        val size = view.size
        for (s in hand.segs) for (t in 0..8) {
            val f = t / 8f
            val x = s[0] + (s[3] - s[0]) * f; val y = s[1] + (s[4] - s[1]) * f; val z = s[2] + (s[5] - s[2]) * f
            val u = view.u(x, y).toInt(); val v = view.v(z).toInt()
            tot++
            if (u in 0 until size && v in 0 until size && mask[v * size + u] > 0.5f) inside++
        }
        return if (tot == 0) 0f else inside.toFloat() / tot
    }

    /** Scrive la mano nel volume (sul posto). Torna le celle cambiate. */
    fun apply(field: FloatArray, n: Int, thr: Float, r: Float, hand: Hand, k: Float): Int {
        val cell = 2f * r / (n - 1)
        val b = hand.bounds()
        fun idx(v: Float) = ((v + r) / cell)
        val i0 = idx(b[0]).toInt().coerceIn(0, n - 1); val i1 = (idx(b[3]) + 1).toInt().coerceIn(0, n - 1)
        val j0 = idx(b[1]).toInt().coerceIn(0, n - 1); val j1 = (idx(b[4]) + 1).toInt().coerceIn(0, n - 1)
        val k0 = idx(b[2]).toInt().coerceIn(0, n - 1); val k1 = (idx(b[5]) + 1).toInt().coerceIn(0, n - 1)
        var changed = 0
        for (kk in k0..k1) for (j in j0..j1) for (i in i0..i1) {
            val q = i + n * (j + n * kk)
            val x = -r + i * cell; val y = -r + j * cell; val z = -r + kk * cell
            val v = blend(hand, x, y, z, field[q], thr, k)
            if (v != field[q]) { field[q] = v; changed++ }
        }
        return changed
    }
}
