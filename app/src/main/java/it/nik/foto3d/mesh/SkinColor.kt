package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** La «pelle» di un GLB: coordinate della texture per vertice, texture usata da ogni triangolo (-1 = nessuna), immagini. */
class Skin {
    class Tex(val w: Int, val h: Int, val px: IntArray, val fac: FloatArray)
    val uv = FloatList(1 shl 12)
    val tri = IntList(1 shl 12)
    val tex = ArrayList<Tex>()
}

/**
 * Colori da un modello «vestito» (il modello_colori.glb del PC) a quello da stampare (Kotlin puro).
 * I due file sono la stessa figura ma non combaciano: quello a colori è nelle unità del motore, quello da stampare è girato, in mm,
 * appoggiato a terra e col fondo tagliato. Qui si ritrova la posizione e ogni vertice prende il colore del punto più vicino.
 */
object SkinColor {
    /** Punti colorati sulla superficie: posizione, normale, colore 0xRRGGBB. */
    class Points(val pos: FloatArray, val nor: FloatArray, val rgb: IntArray) { val n get() = rgb.size }

    /** [col] = colori per vertice (null se i modelli non combaciano); [off] = scarto fra i due, in parti del lato lungo. */
    class Result(val col: FloatArray?, val off: Float)

    /** Oltre questo scarto non è la stessa figura (o è girata in un modo che non si conosce): meglio niente colori che colori a caso. */
    const val MAX_OFF = 0.015f

    /**
     * Punti DENTRO i triangoli: i vertici stanno sui tagli della texture e lì si pescava il pezzo accanto (macchie).
     * Più fitti sui triangoli grandi, circa [target] in tutto.
     */
    fun sample(m: Mesh, skin: Skin?, target: Int = 1_000_000): Points {
        val area = FloatArray(m.tCount); var tot = 0.0
        val fn = FloatArray(m.tCount * 3)
        for (t in 0 until m.tCount) {
            val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val c = m.idx[t * 3 + 2] * 3
            val ux = m.pos[b] - m.pos[a]; val uy = m.pos[b + 1] - m.pos[a + 1]; val uz = m.pos[b + 2] - m.pos[a + 2]
            val vx = m.pos[c] - m.pos[a]; val vy = m.pos[c + 1] - m.pos[a + 1]; val vz = m.pos[c + 2] - m.pos[a + 2]
            val nx = uy * vz - uz * vy; val ny = uz * vx - ux * vz; val nz = ux * vy - uy * vx
            val l = sqrt(nx * nx + ny * ny + nz * nz)
            if (!(l > 0f)) continue
            area[t] = l; tot += l
            fn[t * 3] = nx / l; fn[t * 3 + 1] = ny / l; fn[t * 3 + 2] = nz / l
        }
        require(tot > 0) { "modello a colori vuoto" }
        val each = tot / target
        fun parts(t: Int) = if (area[t] <= 0f) 0 else ceil(sqrt(area[t] / each)).toInt().coerceIn(1, 60)
        var n = 0
        for (t in 0 until m.tCount) { val k = parts(t); n += k * k }
        val pos = FloatArray(n * 3); val nor = FloatArray(n * 3); val rgb = IntArray(n)
        val vc = m.col
        var q = 0
        for (t in 0 until m.tCount) {
            val k = parts(t); if (k == 0) continue
            val a = m.idx[t * 3]; val b = m.idx[t * 3 + 1]; val c = m.idx[t * 3 + 2]
            val tx = skin?.tri?.let { if (t < it.size) it[t] else -1 }?.takeIf { it >= 0 }?.let { skin.tex[it] }
            // k² triangolini uguali: il centro di ognuno
            for (i in 0 until k) for (j in 0 until k - i) for (up in 0..(if (j < k - i - 1) 1 else 0)) {
                val w1 = (i + (1 + up) / 3f) / k; val w2 = (j + (1 + up) / 3f) / k; val w0 = 1f - w1 - w2
                for (d in 0..2) {
                    pos[q * 3 + d] = w0 * m.pos[a * 3 + d] + w1 * m.pos[b * 3 + d] + w2 * m.pos[c * 3 + d]
                    nor[q * 3 + d] = fn[t * 3 + d]
                }
                rgb[q] = if (tx != null) {
                    val s = skin.uv
                    val u = w0 * s[a * 2] + w1 * s[b * 2] + w2 * s[c * 2]; val v = w0 * s[a * 2 + 1] + w1 * s[b * 2 + 1] + w2 * s[c * 2 + 1]
                    val p = tx.px[((v - floor(v)) * tx.h).toInt().coerceIn(0, tx.h - 1) * tx.w + ((u - floor(u)) * tx.w).toInt().coerceIn(0, tx.w - 1)]
                    pack(((p shr 16) and 255) / 255f * tx.fac[0], ((p shr 8) and 255) / 255f * tx.fac[1], (p and 255) / 255f * tx.fac[2])
                } else if (vc != null) pack(w0 * vc[a * 3] + w1 * vc[b * 3] + w2 * vc[c * 3],
                    w0 * vc[a * 3 + 1] + w1 * vc[b * 3 + 1] + w2 * vc[c * 3 + 1], w0 * vc[a * 3 + 2] + w1 * vc[b * 3 + 2] + w2 * vc[c * 3 + 2])
                else 0xC7C7C7
                q++
            }
        }
        return Points(pos, nor, rgb)
    }

    private fun pack(r: Float, g: Float, b: Float) = (b8(r) shl 16) or (b8(g) shl 8) or b8(b)
    private fun b8(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()

    /** Griglia di ricerca dei punti (celle in fila, niente mappe: con due milioni di punti la HashMap riempiva la memoria). */
    private class Grid(val p: Points) {
        val mn = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE); val mx = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
        val cell: Float; val d = IntArray(3); val start: IntArray; val item: IntArray
        init {
            for (i in 0 until p.n) for (a in 0..2) { val v = p.pos[i * 3 + a]; if (v < mn[a]) mn[a] = v; if (v > mx[a]) mx[a] = v }
            val ext = max(mx[0] - mn[0], max(mx[1] - mn[1], mx[2] - mn[2])).coerceAtLeast(1e-9f)
            cell = ext / sqrt(p.n / 24f).coerceIn(4f, 150f)
            for (a in 0..2) d[a] = ((mx[a] - mn[a]) / cell).toInt() + 1
            start = IntArray(d[0] * d[1] * d[2] + 1)
            val of = IntArray(p.n) { val c = at(p.pos[it * 3], 0) + d[0] * (at(p.pos[it * 3 + 1], 1) + d[1] * at(p.pos[it * 3 + 2], 2)); start[c + 1]++; c }
            for (c in 1 until start.size) start[c] += start[c - 1]
            val fill = start.copyOf(); item = IntArray(p.n)
            for (i in 0 until p.n) item[fill[of[i]]++] = i
        }
        fun at(v: Float, a: Int) = ((v - mn[a]) / cell).toInt().coerceIn(0, d[a] - 1)

        /**
         * I [K] punti più vicini a (x, y, z), dal più vicino, in [bi] e [bd] (distanza al quadrato). Un punto che guarda dalla parte
         * opposta conta tre volte più lontano: su una parete sottile il fuori non prende il colore del dentro.
         */
        fun near(x: Float, y: Float, z: Float, nx: Float, ny: Float, nz: Float, bi: IntArray, bd: FloatArray, rings: Int = Int.MAX_VALUE) {
            bi.fill(-1); bd.fill(Float.MAX_VALUE)
            val ci = at(x, 0); val cj = at(y, 1); val ck = at(z, 2); val last = bi.size - 1
            var r = 0
            while (true) {
                for (k in max(0, ck - r)..min(d[2] - 1, ck + r)) for (j in max(0, cj - r)..min(d[1] - 1, cj + r)) {
                    val edge = abs(k - ck) == r || abs(j - cj) == r
                    var i = ci - r
                    while (i <= ci + r) {   // solo il guscio: le celle più interne sono già state viste
                        if (i >= 0 && i < d[0]) {
                            val c = i + d[0] * (j + d[1] * k)
                            for (e in start[c] until start[c + 1]) {
                                val o = item[e]
                                val dx = p.pos[o * 3] - x; val dy = p.pos[o * 3 + 1] - y; val dz = p.pos[o * 3 + 2] - z
                                var s = dx * dx + dy * dy + dz * dz
                                if (p.nor[o * 3] * nx + p.nor[o * 3 + 1] * ny + p.nor[o * 3 + 2] * nz < 0f) s *= 9f
                                if (s >= bd[last]) continue
                                var w = last
                                while (w > 0 && bd[w - 1] > s) { bd[w] = bd[w - 1]; bi[w] = bi[w - 1]; w-- }
                                bd[w] = s; bi[w] = o
                            }
                        }
                        i += if (edge || r == 0) 1 else 2 * r
                    }
                }
                if (bi[last] >= 0 && bd[last] <= (r * cell) * (r * cell)) return
                if (++r > min(rings, d[0] + d[1] + d[2])) return
            }
        }
    }

    /** Rotazione scelta sul server (post.ROT), qui al contrario: dal pezzo da stampare al modello a colori con Z su. */
    private fun unrotate(rotate: String, v: FloatArray) {
        val x = v[0]; val y = v[1]; val z = v[2]
        when (rotate) {
            "x+90" -> { v[1] = z; v[2] = -y }
            "x-90" -> { v[1] = -z; v[2] = y }
            "x180" -> { v[1] = -y; v[2] = -z }
            "y+90" -> { v[0] = -z; v[2] = x }
            "y-90" -> { v[0] = z; v[2] = -x }
        }
    }

    /** Sistema 4×4 (quinta colonna = termini noti), Gauss con pivot; null se è degenere (per esempio una superficie tutta piana). */
    private fun solve4(h: Array<DoubleArray>): DoubleArray? {
        val big = h.maxOf { r -> (0..3).maxOf { abs(r[it]) } }
        for (c in 0..3) {
            val p = (c..3).maxByOrNull { abs(h[it][c]) }!!
            if (abs(h[p][c]) <= big * 1e-9) return null
            val r = h[p]; h[p] = h[c]; h[c] = r
            for (i in 0..3) if (i != c) { val f = h[i][c] / h[c][c]; for (k in c..4) h[i][k] -= f * h[c][k] }
        }
        return DoubleArray(4) { h[it][4] / h[it][it] }
    }

    /**
     * Colori per i vertici di [m] (mm, Z su, già saldata) dai punti [p] del modello a colori (unità sue, Z su).
     * [rotate] = rotazione chiesta al server; [cut] = mm tolti dal fondo (0 = nessuna base piana).
     */
    fun paint(m: Mesh, p: Points, rotate: String = "nessuna", cut: Float = 0f, progress: (Float) -> Unit = {}): Result {
        val g = Grid(p)
        val nor = m.normals()
        val (mn, mx) = m.bounds()
        val ext = max(mx[0] - mn[0], max(mx[1] - mn[1], mx[2] - mn[2])).coerceAtLeast(1e-6f)
        // il modello a colori girato come il pezzo: i suoi bordi (gli angoli dell'ingombro girano con lui)
        val lo = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE); val hi = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
        val back = when (rotate) { "x+90" -> "x-90"; "x-90" -> "x+90"; "y+90" -> "y-90"; "y-90" -> "y+90"; else -> rotate }
        for (k in 0..7) {
            val c = floatArrayOf(if (k and 1 == 0) g.mn[0] else g.mx[0], if (k and 2 == 0) g.mn[1] else g.mx[1], if (k and 4 == 0) g.mn[2] else g.mx[2])
            unrotate(back, c)
            for (a in 0..2) { lo[a] = min(lo[a], c[a]); hi[a] = max(hi[a], c[a]) }
        }
        val bi = IntArray(1); val bd = FloatArray(1); val q = FloatArray(3); val nq = FloatArray(3)
        val step = max(1, m.vCount / 1500); val probe = IntArray(m.vCount / step) { it * step }
        val dist = FloatArray(probe.size); val hit = IntArray(probe.size)
        val far = ceil(0.3f * max(g.mx[0] - g.mn[0], max(g.mx[1] - g.mn[1], g.mx[2] - g.mn[2])) / g.cell).toInt()   // più in là non serve sapere quanto

        /** Scarto dei punti di prova con scala [s] e spostamento [t]: quello che il 75% dei punti non supera (il fondo tagliato resta fuori). */
        fun fit(s: Float, t: FloatArray): Float {
            for ((i, v) in probe.withIndex()) {
                for (a in 0..2) { q[a] = (m.pos[v * 3 + a] - t[a]) / s; nq[a] = nor[v * 3 + a] }
                unrotate(rotate, q); unrotate(rotate, nq)
                g.near(q[0], q[1], q[2], nq[0], nq[1], nq[2], bi, bd, far)
                hit[i] = bi[0]; dist[i] = if (bi[0] < 0) 1f else sqrt(bd[0]) * s / ext
            }
            return dist.sortedArray()[(dist.size * 3) / 4]
        }

        // partenza: centro in pianta e cima coincidono; la scala da ognuno dei tre lati, vince quella che combacia meglio
        var bestS = 0f; var bestT = FloatArray(3); var best = Float.MAX_VALUE
        for (a in 0..2) {
            val side = hi[a] - lo[a]; if (side <= 0f) continue
            val s = (mx[a] - mn[a] + if (a == 2) cut else 0f) / side
            if (!(s > 0f) || !s.isFinite()) continue
            val t = floatArrayOf((mn[0] + mx[0]) / 2 - s * (lo[0] + hi[0]) / 2, (mn[1] + mx[1]) / 2 - s * (lo[1] + hi[1]) / 2, mx[2] - s * hi[2])
            val e = fit(s, t)
            if (e < best) { best = e; bestS = s; bestT = t }
        }
        if (bestS <= 0f) return Result(null, 1f)
        // le briciole tolte dal server spostano i bordi: si ritoccano scala e posizione coi punti che combaciano. Conta lo scarto lungo la
        // normale (minimi quadrati punto-piano): di traverso la superficie può scorrere, e in pochi giri si arriva
        var s = bestS; var t = bestT.copyOf(); var last = best
        for (round in 0 until 20) {
            if (round > 0 || best > 0.0015f) fit(s, t) else break
            val lim = max(dist.sortedArray()[(dist.size * 3) / 4], 1e-6f)
            val h = Array(4) { DoubleArray(5) }; val j = DoubleArray(4); var n = 0
            for (i in probe.indices) if (dist[i] <= lim && hit[i] >= 0) {
                for (a in 0..2) { q[a] = p.pos[hit[i] * 3 + a]; nq[a] = p.nor[hit[i] * 3 + a] }
                unrotate(back, q); unrotate(back, nq)
                j[0] = 0.0; var e = 0.0
                for (a in 0..2) {
                    j[0] += nq[a].toDouble() * q[a]; j[a + 1] = nq[a].toDouble()
                    e += nq[a].toDouble() * (m.pos[probe[i] * 3 + a] - s * q[a] - t[a])
                }
                for (r in 0..3) { for (c in 0..3) h[r][c] += j[r] * j[c]; h[r][4] += j[r] * e }
                n++
            }
            val x = if (n < 50) null else solve4(h)
            if (x == null || s + x[0].toFloat() !in bestS * 0.85f..bestS * 1.15f) break
            s += x[0].toFloat(); for (a in 0..2) t[a] += x[a + 1].toFloat()
            val e = fit(s, t)
            if (e < best) { best = e; bestS = s; bestT = t.copyOf() }
            if (abs(last - e) < 2e-5f) break
            last = e
        }
        if (best > MAX_OFF) return Result(null, best)

        val col = FloatArray(m.pos.size)
        val ki = IntArray(4); val kd = FloatArray(4)
        val soft = g.cell * 0.08f   // non si divide mai per zero, e i vicini attaccati pesano quasi uguale: niente puntini
        for (v in 0 until m.vCount) {
            if (v and 0x3FFF == 0) progress(v.toFloat() / m.vCount)
            for (a in 0..2) { q[a] = (m.pos[v * 3 + a] - bestT[a]) / bestS; nq[a] = nor[v * 3 + a] }
            unrotate(rotate, q); unrotate(rotate, nq)
            g.near(q[0], q[1], q[2], nq[0], nq[1], nq[2], ki, kd)
            var sw = 0f; var r = 0f; var gr = 0f; var b = 0f
            for (k in 0..3) {
                if (ki[k] < 0) continue
                val w = 1f / (sqrt(kd[k]) + soft).let { it * it }; val c = p.rgb[ki[k]]
                sw += w; r += w * ((c shr 16) and 255); gr += w * ((c shr 8) and 255); b += w * (c and 255)
            }
            if (sw > 0f) { col[v * 3] = r / sw / 255f; col[v * 3 + 1] = gr / sw / 255f; col[v * 3 + 2] = b / sw / 255f }
        }
        progress(1f)
        return Result(col, best)
    }
}
