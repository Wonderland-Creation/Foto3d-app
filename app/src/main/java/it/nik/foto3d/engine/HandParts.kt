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
        /** Quanto si è oltre il polso, verso il gomito: 0 al polso, 1 dopo mezzo palmo. */
        fun pastWrist(x: Float, y: Float, z: Float): Float {
            val s = segs.last(); val dx = s[3] - s[0]; val dy = s[4] - s[1]; val dz = s[5] - s[2]; val l = sqrt(dx * dx + dy * dy + dz * dz).coerceAtLeast(1e-6f)
            return ((x - s[0]) * dx + (y - s[1]) * dy + (z - s[2]) * dz) / l / (palm * 0.5f)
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
        val v = handVal * (1 - w) + orig * w
        // dal polso in su verso il gomito il braccio del motore resta e si unisce: prima si svuotava anche lì, e la mano restava staccata
        val a = hand.pastWrist(x, y, z).coerceIn(0f, 1f)
        return v + a * a * (3 - 2 * a) * (max(orig, handVal) - v)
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

    /** Quanto volume si può togliere attorno alla mano, rispetto alla mano stessa: di più vuol dire che è appoggiata a qualcosa (testa, viso, corpo). */
    const val MAX_LOST = 0.9f

    /**
     * Scrive la mano nel volume (sul posto) e torna le celle cambiate, o −1 lasciando tutto com'era se farebbe danni: la mano nuova
     * resterebbe staccata dal braccio, o per farle posto si scaverebbe in quello che ha dietro (una mano nei capelli: spariva la mano
     * e restava un buco nella testa).
     */
    fun apply(field: FloatArray, n: Int, thr: Float, r: Float, hand: Hand, k: Float): Int {
        val cell = 2f * r / (n - 1)
        val b = hand.bounds()
        fun lo(v: Float) = ((v + r) / cell).toInt().coerceIn(0, n - 1)
        fun hi(v: Float) = ((v + r) / cell + 1).toInt().coerceIn(0, n - 1)
        val i0 = lo(b[0]); val i1 = hi(b[3]); val j0 = lo(b[1]); val j1 = hi(b[4]); val k0 = lo(b[2]); val k1 = hi(b[5])
        val a = i1 - i0 + 1; val c = j1 - j0 + 1; val e = k1 - k0 + 1
        val new = FloatArray(a * c * e); val zone = ByteArray(new.size)   // 1 = mano, 2 = volume del motore che non si tocca
        var changed = 0; var lost = 0; var own = 0
        for (z in 0 until e) for (y in 0 until c) for (x in 0 until a) {
            val q = i0 + x + n * (j0 + y + n * (k0 + z)); val m = x + a * (y + c * z)
            val px = -r + (i0 + x) * cell; val py = -r + (j0 + y) * cell; val pz = -r + (k0 + z) * cell
            val v = blend(hand, px, py, pz, field[q], thr, k); new[m] = v
            val s = hand.sdf(px, py, pz)
            if (s < 0f) { own++; zone[m] = 1 } else if (s >= hand.reach && field[q] > thr) zone[m] = 2
            if (v != field[q]) changed++
            if (field[q] > thr && v <= thr) lost++
        }
        if (own == 0 || lost > own * MAX_LOST || !attached(new, zone, a, c, e, thr)) return -1
        for (z in 0 until e) for (y in 0 until c) for (x in 0 until a) field[i0 + x + n * (j0 + y + n * (k0 + z))] = new[x + a * (y + c * z)]
        return changed
    }

    /** Dalla mano si arriva, sempre nel pieno, al volume del motore? */
    private fun attached(v: FloatArray, zone: ByteArray, a: Int, c: Int, e: Int, thr: Float): Boolean {
        val seen = BooleanArray(v.size); val st = IntArray(v.size); var sp = 0
        for (m in v.indices) if (zone[m].toInt() == 1 && v[m] > thr) { seen[m] = true; st[sp++] = m }
        while (sp > 0) {
            val m = st[--sp]; if (zone[m].toInt() == 2) return true
            val x = m % a; val y = m / a % c; val z = m / (a * c)
            fun go(t: Int) { if (!seen[t] && v[t] > thr) { seen[t] = true; st[sp++] = t } }
            if (x > 0) go(m - 1); if (x < a - 1) go(m + 1); if (y > 0) go(m - a); if (y < c - 1) go(m + a); if (z > 0) go(m - a * c); if (z < e - 1) go(m + a * c)
        }
        return false
    }
}
