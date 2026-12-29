package it.nik.foto3d.mesh

import it.nik.foto3d.mesh.EyeFaces.DOWN
import it.nik.foto3d.mesh.EyeFaces.UP
import it.nik.foto3d.mesh.Fields.smooth
import it.nik.foto3d.mesh.NoseFit.BASE
import it.nik.foto3d.mesh.NoseFit.TIP
import it.nik.foto3d.mesh.NoseFit.WINGS
import java.util.Random
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Il naso vero su un modello a colori, tutto sul telefono: il motore fa la punta tonda e dipinge le narici di scuro, qui si rifà con la forma di un naso vero
 * ([NoseMold]), le narici cave e aperte come nella foto, e i colori della foto. Sul PC lo stesso lavoro lo fa server/naso.py: chi cambia una misura qui la cambia
 * anche là. Va fatto prima della bocca, che si ferma dove comincia lui. Misure in larghezze di naso [L], da un'ala all'altra: un naso vero è largo 3,9 cm.
 */
internal object RealNose {
    private const val COVER = .26           // quanto può stare più avanti del viso la pelle di fianco: oltre è una mano o una mascherina
    private const val OTHER = -.13          // quanto il naso può essere meno rosso del resto della pelle nella foto: sotto, c'è altro
    private const val STRANGE = .16         // quanto lo stampo può restare lontano dai punti: oltre non è un naso di persona (cartoni, maschere)
    private const val END = 1.10            // fin dove arriva la toppa: passa sotto la pelle vecchia, che comincia un po' prima
    private const val WIDE = 1024           // pixel della texture
    private val LIP = intArrayOf(185, 40, 39, 37, 0, 267, 269, 270, 409)
    private val SIDES = intArrayOf(129, 358, 203, 423, 142, 371, 126, 355, 36, 266, 209, 429)       // una mascherina o una mano le portano avanti
    private val HIGH = intArrayOf(151, 9, 108, 337, 8, 168, 6, 193, 417, 122, 351); private val ON = intArrayOf(4, 5, 195, 45, 275, 51, 281, 1, 220, 440)

    /** Dove finisce la pelle del naso rifatto, visto di fronte: la bocca si ferma un filo prima, e il palato sta sotto a [floor]. */
    class Zone(val rim: DoubleArray, val inside: BooleanArray, val high: FloatArray, val n: Int, val x0: Double, val y0: Double, val step: Double, val floor: Double) {
        private fun at(x: Double, y: Double): Int { val i = ((x - x0) / step).roundToInt(); val j = ((y - y0) / step).roundToInt(); return if (i in 0 until n && j in 0 until n) j * n + i else -1 }
        /** Quanto un punto è lontano dal bordo del naso (sotto zero = dentro). */
        fun far(x: Double, y: Double): Double {
            var d = 1e300; for (k in 0 until rim.size / 2) { val a = rim[k * 2] - x; val b = rim[k * 2 + 1] - y; d = min(d, a * a + b * b) }; val k = at(x, y); return if (k >= 0 && inside[k]) -sqrt(d) else sqrt(d)
        }
        /** La quota della pelle nuova, NaN dove non c'è. */
        fun high(x: Double, y: Double): Float { val k = at(x, y); return if (k >= 0) high[k] else Float.NaN }
    }
    class Made(val piece: EyePiece, val gone: List<Int>, val zone: Zone, val cut: LayeredEyes.Cut, val seen: Boolean, val note: String, val patch: Patch)

    /**
     * Da dove è stata scattata la foto, rispetto al modello. Il naso sporge: se nella foto il viso è appena inclinato, o preso da vicino, punta e narici finiscono un
     * paio di millimetri più su o di lato di dove sono. Si ricava dai punti del viso, che si conoscono in tutti e due: pixel = centro + (A·X + t) / (1 − ζ·inv), con
     * ζ = quanto il punto sta verso la macchina e inv = 1 / distanza.
     */
    class Camera(p: DoubleArray, f: FloatArray, L: Double) {
        private val c: DoubleArray; private val fx: Double; private val fy: Double; private var S = DoubleArray(8); private var inv = 0.0
        var look = doubleArrayOf(0.0, 0.0, 1.0); private set

        init {
            val k = (0 until 468).filter { it !in EDGE && EyeFaces.finite(p, it) }.toIntArray(); val n = k.size
            c = DoubleArray(3) { q -> Fields.median(DoubleArray(n) { p[k[it] * 3 + q] }) }; fx = Fields.median(DoubleArray(n) { f[k[it] * 3].toDouble() }); fy = Fields.median(DoubleArray(n) { f[k[it] * 3 + 1].toDouble() })
            val X = Array(n) { i -> DoubleArray(3) { p[k[i] * 3 + it] - c[it] } }; val y = Array(n) { i -> doubleArrayOf(f[k[i] * 3] - fx, f[k[i] * 3 + 1] - fy) }
            val base = DoubleArray(n) { if (k[it] in MouthFit.ALL) .2 else if (hypot(p[k[it] * 3] - p[TIP * 3], p[k[it] * 3 + 1] - p[TIP * 3 + 1]) < L) .5 else 1.0 }; val all = base.sum(); var best = 1e300
            for (step in 0..8) {                      // da lontanissimo a 14 cm
                val v0 = if (step == 0) 0.0 else (.035 + (.28 - .035) * (step - 1) / 7) / L; val z = DoubleArray(n); val r = DoubleArray(n); var w = base; var s = DoubleArray(8); var v = look
                repeat(6) {
                    val A = Array(4) { DoubleArray(4) }; val B = Array(2) { DoubleArray(4) }; val m = DoubleArray(4)
                    for (i in 0 until n) { val q = 1 - z[i] * v0; for (a in 0..3) m[a] = (if (a < 3) X[i][a] else L) / q; val e = w[i] * w[i]
                        for (a in 0..3) { for (b in 0..3) A[a][b] += e * m[a] * m[b]; for (d in 0..1) B[d][a] += e * m[a] * y[i][d] } }
                    s = DoubleArray(8); for (d in 0..1) { val x = Fields.solve(Array(4) { A[it].copyOf() }, B[d].copyOf()); for (a in 0..3) s[d * 4 + a] = if (a < 3) x[a] else x[a] * L }
                    val t = EyeFaces.cross(doubleArrayOf(s[0], s[1], s[2]), doubleArrayOf(s[4], s[5], s[6])); val l = max(sqrt(t.sumOf { it * it }), 1e-12); v = DoubleArray(3) { -t[it] / l }          // y dei pixel va in giù: la macchina sta dalla parte opposta
                    for (i in 0 until n) { val q = 1 - z[i] * v0; var e = 0.0; for (d in 0..1) { val g = (s[d * 4] * X[i][0] + s[d * 4 + 1] * X[i][1] + s[d * 4 + 2] * X[i][2] + s[d * 4 + 3]) / q - y[i][d]; e += g * g }; r[i] = sqrt(e) }
                    for (i in 0 until n) z[i] = X[i][0] * v[0] + X[i][1] * v[1] + X[i][2] * v[2]
                    val lim = max(1.5 * Fields.median(r), 1e-9); w = DoubleArray(n) { base[it] / max(1.0, r[it] / lim) }
                }
                val lim = 3 * Fields.median(r); val near = v0 * L
                val e = (0 until n).sumOf { base[it] * min(r[it], lim).pow(2) } / all * (1 + .10 * (if (near > .10) (near / .10).pow(2) else 0.0) + 1e-3)
                if (e < best) { best = e; S = s; inv = v0; look = v }
            }
        }

        fun pixel(X: Double, Y: Double, Z: Double, d: Int): Double {
            val a = X - c[0]; val b = Y - c[1]; val e = Z - c[2]
            return (if (d == 0) fx else fy) + (a * S[d * 4] + b * S[d * 4 + 1] + e * S[d * 4 + 2] + S[d * 4 + 3]) / (1 - (a * look[0] + b * look[1] + e * look[2]) * inv)
        }

        /** Il punto del modello (x, y) che sta a quota [z] e nella foto cade in (u, v). */
        fun model(u: Double, v: Double, z: Double): DoubleArray {
            if (!z.isFinite() || !u.isFinite() || !v.isFinite()) return doubleArrayOf(Double.NaN, Double.NaN)
            val y = doubleArrayOf(u - fx, v - fy); val e = z - c[2]          // (A·xy + b·z + t) = y·(1 − (v·X)·inv), lineare in xy
            val x = Fields.solve(Array(2) { d -> DoubleArray(2) { S[d * 4 + it] + inv * y[d] * look[it] } }, DoubleArray(2) { d -> y[d] * (1 - e * look[2] * inv) - S[d * 4 + 2] * e - S[d * 4 + 3] })
            return doubleArrayOf(x[0] + c[0], x[1] + c[1])
        }
        private companion object {      // il bordo del viso scivola quando la testa gira
            val EDGE = hashSetOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
        }
    }

    /** Il viso del modello attorno al naso su una griglia: quota, colore, normale, e dove non si può andare ([no]: occhi, occhiali e labbra); [joined] = 1 dove la pelle continua in quella della bocca. */
    private class Around(val n: Int, val x0: Double, val y0: Double, val step: Double, val z: FloatArray, val col: Array<FloatArray>, val nor: Array<FloatArray>, val clean: FloatArray, val no: FloatArray, val joined: FloatArray, val cx: Double, val cy: Double) {
        fun at(a: FloatArray, x: Double, y: Double) = Fields.at(a, n, n, (x - x0) / step, (y - y0) / step).toDouble()
    }

    private val UNDER = intArrayOf(98, 97, 2, 326, 327)          // la riga dove il naso finisce sul labbro

    /**
     * I motori del telefono a volte fanno una rampa che dal labbro sale in avanti fino alla punta del naso. Fra naso e labbro la pelle non può stare molto più
     * avanti dell'orlo del labbro ([lip], da sinistra a destra): quello che avanza si toglie dalla quota [z] della griglia. Torna quanto si è tolto.
     */
    fun straighten(z: FloatArray, n: Int, x0: Double, y0: Double, st: Double, lip: DoubleArray, qm: DoubleArray): FloatArray {
        val off = FloatArray(n * n)
        val line = UNDER.filter { qm[it * 3].isFinite() && qm[it * 3 + 1].isFinite() }.sortedBy { qm[it * 3] }; val m = lip.size / 2; if (line.size < 5 || m < 5 || !qm[WINGS[0] * 3].isFinite() || !qm[WINGS[1] * 3].isFinite()) return off
        val L = abs(qm[WINGS[1] * 3] - qm[WINGS[0] * 3]); val cx = (qm[WINGS[0] * 3] + qm[WINGS[1] * 3]) / 2; val lx = DoubleArray(5) { qm[line[it] * 3] }; val ly = DoubleArray(5) { qm[line[it] * 3 + 1] }
        val sx = DoubleArray(m) { lip[it * 2] }; val sy = DoubleArray(m) { lip[it * 2 + 1] }; val raw = DoubleArray(m) { Fields.at(z, n, n, (sx[it] - x0) / st, (sy[it] - y0) / st).toDouble() }
        val r = max(1, m / 8); val sz = DoubleArray(m) { i -> Fields.median(DoubleArray(2 * r + 1) { raw[(i + it - r).coerceIn(0, m - 1)] }) }; val from = z.copyOf()
        for (j in 0 until n) for (i in 0 until n) {
            val x = x0 + st * i; val y = y0 + st * j; if (x <= sx[0] || x >= sx[m - 1] || y <= Fields.interp(x, sx, sy)) continue
            val over = from[j * n + i] - Fields.interp(x, sx, sz) - .12 * L; if (over <= 0) continue
            off[j * n + i] = (over * smooth((Fields.interp(x, lx, ly) + .06 * L - y) / (.08 * L)) * smooth((.60 * L - abs(x - cx)) / (.24 * L))).toFloat(); z[j * n + i] -= off[j * n + i]
        }
        return off
    }

    private fun around(b: Body, w: FloatArray, tri: IntArray, L: Double, p: DoubleArray, qm: DoubleArray, worn: BooleanArray, sharp: ((FloatArray, FloatArray) -> FloatArray)?, R: DoubleArray, lips: DoubleArray?, flat: Boolean): Around? {
        val st = L / 130; val cx = (qm[WINGS[0] * 3] + qm[WINGS[1] * 3]) / 2; val cy = qm[BASE * 3 + 1] + .42 * L; val n = (1.76 * L / st).toInt() + 1; val x0 = cx - .88 * L; val y0 = cy - .88 * L; val nn = n * n; val fr = b.front(w, tri, x0, y0, st, n)
        val c0 = Fields.median((WINGS + intArrayOf(BASE, 97, 326)).map { p[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray())
        val good = BooleanArray(nn) { fr.seen(it) && fr.z[it] - c0 < 1.6 * L && fr.z[it] - c0 > -L }; if (good.count { it } < .70 * nn) return null
        var z = Fields.membrane(FloatArray(nn) { if (good[it]) fr.z[it] else c0.toFloat() }, good, n, n); val med = Fields.median(z, n, n, 9)
        val spike = BooleanArray(nn) { abs(z[it] - med[it]) > .035 * L }; z = FloatArray(nn) { if (spike[it]) med[it] else z[it] }
        val clean = BooleanArray(nn) { k -> val x = k % n; good[k] && !spike[k] && !(x > 0 && spike[k - 1]) && !(x < n - 1 && spike[k + 1]) && !(k >= n && spike[k - n]) && !(k < nn - n && spike[k + n]) }
        val col = Array(3) { c -> FloatArray(nn) { if (fr.seen(it)) b.read(b.col, fr, it, c).coerceIn(0f, 1f) else 0f } }; val nor = Array(3) { c -> FloatArray(nn) { if (fr.seen(it)) b.read(b.nor, fr, it, c) else 0f } }
        if (sharp != null) {            // i colori della foto a piena risoluzione, se ci sono
            val on = (0 until nn).filter { clean[it] }; val q = FloatArray(on.size * 3)
            for ((i, k) in on.withIndex()) EyeFaces.back(R, x0 + st * (k % n), y0 + st * (k / n), z[k].toDouble()).forEachIndexed { c, v -> q[i * 3 + c] = v.toFloat() }
            val s = sharp(q, FloatArray(q.size) { col[it % 3][on[it / 3]] }); for ((i, k) in on.withIndex()) for (c in 0..2) col[c][k] = s[i * 3 + c].coerceIn(0f, 1f)
        }
        for (c in 0..2) for (k in 0 until nn) if (!clean[k]) col[c][k] = 0f
        // la zona degli occhi e quella delle labbra: lì la pelle resta quella che c'è
        class Eye(val C: DoubleArray, val air: Double)
        val eyes = (0..1).mapNotNull { l -> if ((UP[l] + DOWN[l]).any { !qm[it * 3].isFinite() || !qm[it * 3 + 1].isFinite() }) null else { fun pick(t: IntArray) = DoubleArray(t.size * 2) { qm[t[it / 2] * 3 + it % 2] }
            val s = EyeParts.Shape(pick(UP[l]), pick(DOWN[l]), DoubleArray(0)); Eye(EyeParts.outline(s), (if (worn[l]) .82 else EyeParts.AREA + .06) * s.L) } }
        val lip: DoubleArray? = if (lips != null) {              // il bordo di sopra, da un angolo all'altro
            val k = 0 until lips.size / 2; val a = k.minByOrNull { lips[it * 2] }!! * 2; val b = k.maxByOrNull { lips[it * 2] }!! * 2
            k.filter { lips[it * 2 + 1] >= lips[a + 1] + (lips[b + 1] - lips[a + 1]) * (lips[it * 2] - lips[a]) / max(lips[b] - lips[a], 1e-9) - 1e-9 }.sortedBy { lips[it * 2] }.let { s -> DoubleArray(s.size * 2) { lips[s[it / 2] * 2 + it % 2] } }
        } else if (LIP.all { qm[it * 3].isFinite() && qm[it * 3 + 1].isFinite() }) DoubleArray(LIP.size * 2) { qm[LIP[it / 2] * 3 + it % 2] } else null
        if (flat && lips != null && lip != null) straighten(z, n, x0, y0, st, lip, qm)          // solo se si rifà anche la bocca: da sola la toppa deve combaciare con quello che c'è
        val gap = if (lip == null) 0.0 else max(qm[BASE * 3 + 1] - (0 until lip.size / 2).maxOf { lip[it * 2 + 1] }, .02 * L); val no = FloatArray(nn); val joined = FloatArray(nn)
        val seg = DoubleArray(180) { if (lip == null) 0.0 else { val m = lip.size / 2 - 1; val t = it / 2 * m / 89.0; val i = min(t.toInt(), m - 1); val a = lip[i * 2 + it % 2]; a + (lip[i * 2 + 2 + it % 2] - a) * (t - i) } }
        val sx = DoubleArray(90) { seg[it * 2] }; val sy = DoubleArray(90) { seg[it * 2 + 1] }
        fun near(C: DoubleArray, x: Double, y: Double): Double { var d = 1e300; for (k in 0 until C.size / 2) { val a = C[k * 2] - x; val e = C[k * 2 + 1] - y; d = min(d, a * a + e * e) }; return sqrt(d) }
        Fields.par(n) { j -> val y = y0 + st * j; for (i in 0 until n) { val x = x0 + st * i; var v = 0.0
            for (e in eyes) v = max(v, 1 - ((if (EyeParts.inside(e.C, x, y)) 0.0 else near(e.C, x, y)) - e.air) / (.16 * L))
            if (lip != null) { val u = 1 - ((if (y < Fields.interp(x, sx, sy)) 0.0 else near(seg, x, y)) - .45 * gap) / max(.35 * gap, .02 * L); v = max(v, u); if (lips != null) joined[j * n + i] = smooth((u - .4) / .3).toFloat() }            // il resto serve alla bocca, per raccordarsi
            no[j * n + i] = v.toFloat() } }
        return Around(n, x0, y0, st, z, Fields.membrane(col, clean, n, n), nor, FloatArray(nn) { if (clean[it]) 1f else 0f }, no, joined, cx, cy)
    }

    // ------------------------------------------------------------------ le narici, lette nella foto
    /** Autovalori e primo autovettore di una matrice 2×2 simmetrica [a b; b c]. */
    private fun eig(a: Double, b: Double, c: Double): DoubleArray { val t = .5 * atan2(2 * b, a - c); val x = kotlin.math.cos(t); val y = kotlin.math.sin(t); return doubleArrayOf(a * x * x + 2 * b * x * y + c * y * y, a * y * y - 2 * b * x * y + c * x * x, x, y) }
    private inline fun on(e: DoubleArray, f: (Double) -> Double): DoubleArray { val p = f(e[0]); val q = f(e[1]); return doubleArrayOf(p * e[2] * e[2] + q * e[3] * e[3], (p - q) * e[2] * e[3], p * e[3] * e[3] + q * e[2] * e[2]) }

    /** Come si è letta una narice ([how]: «foto», «coperta» dalla punta, «stampo» = non si capisce) e di quanto spostare ogni punto dell'orlo. */
    private class Hole(val how: String, val d: DoubleArray?)
    const val SHUT = .08            // (poi [evenRim] la riapre un po') quanto resta alta l'apertura di una narice che nella foto la punta copre

    /** L'apertura di ogni narice com'è nella foto. */
    private fun nostrils(m: NoseMold, V: DoubleArray, photo: Pixels, f: FloatArray, cam: Camera, shut: Double): List<Hole> {
        val none = Hole("stampo", null); val Lp = MouthPhoto.far(f, WINGS[0], WINGS[1]); if (Lp < 40) return listOf(none, none)
        val S = 420; val half = m.rim.size / 2; val px = DoubleArray(m.rim.size * 2) { val i = m.rim[it / 2] * 3; cam.pixel(V[i], V[i + 1], V[i + 2], it % 2) }; val cen = DoubleArray(2) { c -> (0 until m.rim.size).sumOf { px[it * 2 + c] } / m.rim.size }; val k = S / (1.25 * Lp)
        val im = MouthPhoto.tile(photo, cen[0] - S / 2 / k, cen[1] - S / 2 / k, 1 / k, S, S); val c3 = Array(3) { Fields.gauss(im.c[it], S, S, max(1f, .008f * S)) }
        val light = FloatArray(S * S) { .3f * toLight(c3[0][it].coerceIn(0f, 1f)) + .55f * toLight(c3[1][it].coerceIn(0f, 1f)) + .15f * toLight(c3[2][it].coerceIn(0f, 1f)) }
        fun measure(q: BooleanArray): DoubleArray { var n = 0; var x = 0.0; var y = 0.0; for (i in q.indices) if (q[i]) { n++; x += i % S; y += i / S }; x /= n; y /= n; var xx = 0.0; var xy = 0.0; var yy = 0.0; for (i in q.indices) if (q[i]) { val u = i % S - x; val v = i / S - y; xx += u * u; xy += u * v; yy += v * v }
            return doubleArrayOf(x, y, xx / (n - 1), xy / (n - 1), yy / (n - 1)) }
        val out = MutableList(2) { side -> run {
            val P = DoubleArray(half * 2) { (px[(side * half + it / 2) * 2 + it % 2] - cen[it % 2]) * k + S / 2 }; val o = DoubleArray(2) { c -> (0 until half).sumOf { P[it * 2 + c] } / half }
            val turn = (0 until half).sortedBy { atan2(P[it * 2 + 1] - o[1], P[it * 2] - o[0]) }; val C = DoubleArray(half * 2) { P[turn[it / 2] * 2 + it % 2] }
            val mask = BooleanArray(S * S) { EyeParts.inside(C, (it % S).toDouble(), (it / S).toDouble()) }; val area = mask.count { it }
            fun carry(at: (Int, Int) -> Double) = DoubleArray(half * 2).also { d -> for (i in 0 until half) { val r = m.rim[side * half + i] * 3; val t = cam.model((at(i, 0) - S / 2) / k + cen[0], (at(i, 1) - S / 2) / k + cen[1], V[r + 2]); d[i * 2] = t[0] - V[r]; d[i * 2 + 1] = t[1] - V[r + 1] } }
            if (area < .004 * S * S) return@run none                       // la punta scende: di fronte la narice non si vede
            val near = Fields.nearest(mask, S, S); val far = FloatArray(S * S) { hypot((it % S - near[it] % S).toFloat(), (it / S - near[it] / S).toFloat()) }; val r1 = .0375 * S; val r2 = .08 * S
            val ring = far.indices.filter { far[it] > r1 && far[it] <= r2 }; if (ring.isEmpty()) return@run none
            val skin = Fields.median(DoubleArray(ring.size) { light[ring[it]].toDouble() }); val hole = Fields.percentile(mask.indices.filter { mask[it] }.map { light[it].toDouble() }.toDoubleArray(), 8.0)
            if (hole > .55 * skin) {                           // dove dovrebbe esserci il buco si vede pelle: la punta o l'ala lo coprono, quindi l'orlo di sopra scende verso quello di sotto
                val c = measure(mask); val e = eig(c[2], c[3], c[4]); var ux = if (e[0] < e[1]) e[2] else -e[3]; var uy = if (e[0] < e[1]) e[3] else e[2]; if (uy < 0) { ux = -ux; uy = -uy }          // il lato corto dell'apertura, verso il basso della foto
                val q = DoubleArray(half) { (P[it * 2] - c[0]) * ux + (P[it * 2 + 1] - c[1]) * uy }; val low = Fields.percentile(q, 85.0)
                return@run Hole("coperta", carry { i, a -> P[i * 2 + a] + (if (q[i] < low) (low - q[i]) * (1 - shut) else 0.0) * (if (a == 0) ux else uy) })
            }
            val lab = Fields.label(BooleanArray(S * S) { far[it] <= r1 && light[it] < hole + .40 * (skin - hole) }, S, S); val many = IntArray((lab.maxOrNull() ?: 0) + 1); for (i in lab.indices) if (mask[i]) many[lab[i]]++; many[0] = 0
            val pick = many.indices.maxByOrNull { many[it] }!!; if (pick == 0) return@run none
            val back = Fields.label(BooleanArray(S * S) { lab[it] != pick }, S, S); val edge = back[0]; val dark = BooleanArray(S * S) { back[it] != edge }; val a = dark.count { it }          // coi buchi riempiti: il riflesso in fondo alla narice
            if (a < .25 * area || a > 2.6 * area || dark.indices.count { dark[it] && far[it] > r1 - 2 } > .12 * a) return@run none      // si perde nell'ombra di fianco: non è l'apertura
            // l'orlo dello stampo prende il posto, la grandezza e l'inclinazione dell'ombra, ma resta un orlo liscio: il contorno esatto di un'ombra non è l'orlo
            fun size(q: BooleanArray): DoubleArray { val c = measure(q); val s = on(eig(c[2], c[3], c[4])) { sqrt(max(it, 1e-6)) }; return doubleArrayOf(c[0], c[1], s[0], s[1], s[2]) }
            val d1 = size(dark); if (hypot(d1[0] - o[0], d1[1] - o[1]) > .10 * S) return@run none
            val d0 = size(mask); val det = d0[2] * d0[4] - d0[3] * d0[3]; val i0 = d0[4] / det; val i1 = -d0[3] / det; val i2 = d0[2] / det
            val A = on(eig(d1[2] * i0 + d1[3] * i1, ((d1[2] * i1 + d1[3] * i2) + (d1[3] * i0 + d1[4] * i1)) / 2, d1[3] * i1 + d1[4] * i2)) { 1 + (it.coerceIn(.70, 1.35) - 1) * .8 }
            var mx = d1[0] - d0[0]; var my = d1[1] - d0[1]; val q = min(1.0, .06 * S / max(hypot(mx, my), 1e-9)); mx *= q; my *= q
            Hole("foto", carry { i, a -> val u = P[i * 2] - d0[0]; val v = P[i * 2 + 1] - d0[1]; if (a == 0) d0[0] + mx + A[0] * u + A[1] * v else d0[1] + my + A[1] * u + A[2] * v })
        } }
        for ((a, b) in listOf(0 to 1, 1 to 0)) if (out[a].how == "coperta" && out[b].how == "stampo") {          // quella che non si capisce segue l'altra
            val d = out[a].d!!; fun X(side: Int, i: Int, c: Int) = m.P[m.rim[side * half + i] * 3 + c]
            out[b] = Hole("coperta", DoubleArray(half * 2) { q -> val i = q / 2; val j = (0 until half).minByOrNull { val x = X(b, i, 0) + X(a, it, 0); val y = X(b, i, 1) - X(a, it, 1); val z = X(b, i, 2) - X(a, it, 2); x * x + y * y + z * z }!!; d[j * 2 + q % 2] * (if (q % 2 == 0) -1 else 1) })
        }
        return out
    }

    /** Porta l'orlo della narice [side] dove dice [d], e la pelle attorno con lui. */
    private fun open(m: NoseMold, V: DoubleArray, side: Int, d: DoubleArray) {
        val half = m.rim.size / 2; val move = DoubleArray(m.n * 2); val e = DoubleArray(half)
        for (i in 0 until m.n) { if (m.within[i]) continue; var least = 1e300
            for (k in 0 until half) { val r = m.rim[side * half + k] * 3; e[k] = 0.0; for (c in 0..2) { val x = m.P[i * 3 + c].toDouble() - m.P[r + c]; e[k] += x * x }; least = min(least, e[k]) }
            if (least > .75 * .75) continue; var s = 0.0
            for (k in 0 until half) { val w = exp(-(e[k] - least) / (2 * .10 * .10)); s += w; for (c in 0..1) move[i * 2 + c] += w * d[k * 2 + c] }
            val f = exp(-least / (2 * .24 * .24)) / s; for (c in 0..1) move[i * 2 + c] *= f }
        NoseFit.shift(m, V, move)
    }

    /** Attorno alle narici lo spostamento dallo stampo passa liscio da un punto al vicino: ogni aggiustamento ha tirato per conto suo, e l'orlo usciva a spigoli. */
    private fun evenRim(m: NoseMold, V: DoubleArray, k3: Double) {
        var D = DoubleArray(V.size) { V[it] - m.P[it] * k3 }; val near = IntArray(m.n); for (i in m.pairs) near[i]++; val k = DoubleArray(m.n) { .7 * smooth((m.deep[it] + .45) / .25) }
        repeat(12) {
            val s = DoubleArray(V.size); for (e in 0 until m.pairs.size / 2) { val a = m.pairs[e * 2] * 3; val b = m.pairs[e * 2 + 1] * 3; for (c in 0..2) { s[a + c] += D[b + c]; s[b + c] += D[a + c] } }
            D = DoubleArray(V.size) { val i = it / 3; D[it] * (1 - k[i]) + s[it] / max(near[i], 1) * k[i] }
        }
        for (i in V.indices) V[i] = m.P[i] * k3 + D[i]
    }

    // ------------------------------------------------------------------ sul viso del modello
    /** Il naso posato: punti fitti [P], normali [N], quanto si è lontani dal naso [e], le normali del modello lì [own]. */
    private class Laid(val P: DoubleArray, val N: FloatArray, val e: FloatArray, val own: FloatArray)

    private fun bell(x: Double, y: Double, x0: Double, y0: Double, lx: Double, ly: Double) = exp(-((x - x0) / lx).pow(2) - ((y - y0) / ly).pow(2))

    /** Le forme che nella media di tante scansioni si spianano, in centimetri lungo la normale. (x, y, z) = il punto sullo stampo di partenza. */
    private fun sculpt(x0: Double, y: Double, z: Double, deep: Double, crease: Double): Double {
        val x = abs(x0); val front = smooth((z - 11.6) / .8)
        var h = -.050 * max(crease, 0.0).pow(1.2)                                                                    // la piega attorno all'ala
        h += front * (.018 * bell(x, y, .46, .30, .30, .34) - .012 * bell(x, y, 0.0, .28, .16, .42))                   // le due cupole della punta, e l'incavo fra loro
        h -= front * .014 * bell(x, y, 0.0, 1.25, .60, .30)                                                           // sopra la punta la linea rientra appena
        h -= .016 * bell(x, y, .98, .52, .22, .40) * smooth((z - 11) / .6)                                            // fra punta e ala
        h -= .010 * bell(x, y, .60, -.28, .20, .22) * front                                                          // il triangolo morbido, sopra la narice
        return h * smooth((-deep - .05) / .20)
    }

    private fun normals(P: DoubleArray, T: IntArray) = Body.normals(FloatArray(P.size) { P[it].toFloat() }, T)

    private fun lay(m: NoseMold, V0: DoubleArray, g: Around, L: Double, k3: Double): Laid {
        val V = V0.copyOf(); val n = m.n; val N0 = normals(V, m.coarse); val w = DoubleArray(n); val known = DoubleArray(n)
        // la quota: quella del modello dove si vede bene, lontano dalle narici e dalle pieghe (che il motore impasta), distesa sul resto
        for (i in 0 until n) { val x = V[i * 3]; val y = V[i * 3 + 1]; known[i] = g.at(g.z, x, y) - V[i * 3 + 2]; if (m.within[i]) continue
            val join = max(m.join[i].toDouble(), g.at(g.no, x, y)); val nz = N0[i * 3 + 2].toDouble(); val clean = g.at(g.clean, x, y); val X = m.P[i * 3].toDouble(); val Y = m.P[i * 3 + 1].toDouble()
            var q = ((nz - .28) / .45).coerceIn(0.0, 1.0).pow(2) * clean * smooth((-m.deep[i] - .20) / .25) * (1 - .8 * m.crease[i])
            q *= 1 - .9 * smooth((-.75 - Y) / .25) * smooth((Y + 1.95) / .35) * smooth((2.1 - abs(X)) / .4)          // sotto al naso il motore riempie l'angolo col labbro: lì vale la forma dello stampo
            w[i] = max(q, smooth((join - .30) / .45) * clean * ((nz - .10) / .35).coerceIn(0.0, 1.0)) }                 // verso il bordo comanda la pelle del modello
        var d = DoubleArray(n); repeat(3) { val a = d; d = NoseFit.spread(known, DoubleArray(n) { w[it] / max(1.0, abs(known[it] - a[it]) / (.05 * L)) }, m.pairs, 2.5) }         // chi è molto diverso dai vicini conta meno: è l'ala del motore, un po' spostata
        for (i in 0 until n) if (!m.within[i]) V[i * 3 + 2] += d[i]
        for ((k, i) in m.sac.withIndex()) for (q in 0..3) V[i * 3 + 2] += m.sacW[k * 4 + q] * d[m.sacI[k * 4 + q]]
        val T = m.face.tris; val P = m.face.fine(V, 3); val np = P.size / 3; val deep = m.deepF
        val e = FloatArray(np) { max(m.joinF[it], if (deep[it] < .05) g.at(g.no, P[it * 3], P[it * 3 + 1]) else 0.0).toFloat() }; var N = normals(P, T)
        for (i in 0 until np) { val h = sculpt(m.X[i * 3], m.X[i * 3 + 1], m.X[i * 3 + 2], deep[i], m.creaseF[i]) * k3 * (1 - smooth((e[i] - .35) / .45)); for (c in 0..2) P[i * 3 + c] += N[i * 3 + c] * h }
        // vicino al bordo della toppa la pelle è quella del modello, e l'orlo le passa sotto
        val xs = doubleArrayOf(.72, .90, .97, 1.10); val ys = doubleArrayOf(.0, .0010, .0, -.012)
        for (i in 0 until np) if (deep[i] < .05) { val k = smooth((e[i] - .50) / .35); P[i * 3 + 2] = P[i * 3 + 2] * (1 - k) + g.at(g.z, P[i * 3], P[i * 3 + 1]) * k + L * Fields.interp(e[i].toDouble(), xs, ys) * (if (e[i] > .97f) 1 - g.at(g.joined, P[i * 3], P[i * 3 + 1]) else 1.0) }           // verso il labbro non scende: lì è la pelle della bocca che passa sotto a questa
        N = normals(P, T); keepIn(m, P, N, k3)
        return Laid(P, normals(P, T), e, FloatArray(np * 3) { g.at(g.nor[it % 3], P[it / 3 * 3], P[it / 3 * 3 + 1]).toFloat() })
    }

    /** La narice non deve bucare la pelle: dove la parete verrebbe molto più sottile di com'è nello stampo il canale rientra, trascinando chi ha attorno. */
    private fun keepIn(m: NoseMold, P: DoubleArray, N: FloatArray, k3: Double) {
        val near = m.near; val q = near.points; val out = m.outside(); val some = q.indices.filter { m.wall[q[it]] > .20 }.toIntArray(); val at = IntArray(some.size) { q[some[it]] }; val free = DoubleArray(q.size) { smooth((m.deepF[q[it]] - .04) / .25) }          // all'orlo resta l'apertura che si è letta nella foto
        repeat(12) {
            val s = m.walls(P, N, out, at); val u = DoubleArray(q.size * 3); var worst = 0.0
            for (i in some.indices) { val miss = (.10 * m.wall[at[i]] * k3 - s[i * 4]).coerceIn(0.0, .4 * k3); if (miss <= 0) continue; worst = max(worst, miss * free[some[i]]); for (c in 0..2) u[some[i] * 3 + c] = -s[i * 4 + 1 + c] * miss }
            if (worst < .012 * k3) return
            Fields.par(q.size) { i -> for (c in 0..2) { var v = 0.0; for (k in 0 until near.k) v += near.w[i * near.k + k] * u[near.i[i * near.k + k] * 3 + c]; P[q[i] * 3 + c] += v * free[i] } }
        }
    }

    // ------------------------------------------------------------------ i colori e le mappe
    private fun gauss(a: FloatArray, w: Int, h: Int, s: Double) = Fields.gauss(a, w, h, max(s, .3).toFloat())
    /** Il minimo nel quadrato di lato 2r+1. */
    private fun lowest(a: FloatArray, w: Int, h: Int, r: Int): FloatArray {
        val t = FloatArray(a.size); val o = FloatArray(a.size)
        Fields.par(h) { j -> for (i in 0 until w) { var v = Float.MAX_VALUE; for (k in max(0, i - r)..min(w - 1, i + r)) v = min(v, a[j * w + k]); t[j * w + i] = v } }
        Fields.par(h) { j -> for (i in 0 until w) { var v = Float.MAX_VALUE; for (k in max(0, j - r)..min(h - 1, j + r)) v = min(v, t[k * w + i]); o[j * w + i] = v } }
        return o
    }
    /** La maschera allargata di [r] pixel. */
    private fun grow(a: BooleanArray, w: Int, h: Int, r: Double): BooleanArray { val n = Fields.nearest(a, w, h); return BooleanArray(a.size) { n[it] >= 0 && hypot((it % w - n[it] % w).toDouble(), (it / w - n[it] / w).toDouble()) <= r } }

    /** [Fields.membrane] su una texture: si fa su un'immagine più piccola, e i punti fissi restano i loro. */
    private fun membrane(a: Array<FloatArray>, fixed: BooleanArray, W: Int, H: Int, px: Double): Array<FloatArray> {
        val r = max(1, (6 * px).roundToInt()); val w = W / r; val h = H / r; val on = BooleanArray(w * h); val s = Array(3) { FloatArray(w * h) }
        for (k in on.indices) { var n = 0; for (j in 0 until r) for (i in 0 until r) { val q = (k / w * r + j) * W + k % w * r + i; if (fixed[q]) { n++; for (c in 0..2) s[c][k] += a[c][q] } }; on[k] = n * 2 > r * r; for (c in 0..2) if (n > 0) s[c][k] /= n.toFloat() }
        if (on.none { it }) return a
        val m = Fields.membrane(s, on, w, h); val soft = gauss(lowest(FloatArray(W * H) { if (fixed[it]) 1f else 0f }, W, H, max(1, (2 * px).roundToInt())), W, H, 3 * px); val o = Array(3) { FloatArray(W * H) }
        Fields.par(H) { j -> for (i in 0 until W) { val k = j * W + i; val t = if (fixed[k]) (soft[k] * 1.6f).coerceIn(0f, 1f) else 0f; for (c in 0..2) o[c][k] = Fields.at(m[c], w, h, (i + .5) / r - .5, (j + .5) / r - .5) * (1 - t) + a[c][k] * t } }
        return o
    }

    /** Una pelle a pori: buchini sparsi, uno per quadretto di [step] pixel ma mai in fila, ognuno con la sua misura. 0 = pelle, 1 = fondo del poro. */
    private fun pores(rnd: Random, W: Int, H: Int, step: Double): FloatArray {
        val o = FloatArray(W * H)
        for (j in 0..(H / step).toInt() + 1) for (i in 0..(W / step).toInt() + 1) {
            val y = (j + rnd.nextDouble() * .9 - .45) * step; val x = (i + rnd.nextDouble() * .9 - .45) * step; val r = (.17 + .15 * rnd.nextDouble()) * step; val f = (.35 + .65 * rnd.nextDouble()).toFloat()
            for (b in max(0, floor(y - r - 1).toInt())..min(H - 1, ceil(y + r + 1).toInt())) for (a in max(0, floor(x - r - 1).toInt())..min(W - 1, ceil(x + r + 1).toInt())) { val c = (r - hypot(a - x, b - y) + .5).coerceIn(0.0, 1.0).toFloat(); if (c > 0) o[b * W + a] = o[b * W + a] * (1 - c) + f * c }
        }
        return gauss(o, W, H, .13 * step)
    }

    /** I punti che dalla macchina fotografica non si vedono perché il naso stesso li copre. */
    private fun hidden(P: DoubleArray, T: IntArray, look: DoubleArray): BooleanArray {
        val x = EyeFaces.cross(doubleArrayOf(0.0, 1.0, 0.0), look).let { a -> val l = sqrt(a.sumOf { it * it }); DoubleArray(3) { a[it] / l } }; val y = EyeFaces.cross(look, x); val np = P.size / 3
        val q = DoubleArray(P.size) { val a = if (it % 3 == 0) x else if (it % 3 == 1) y else look; val i = it / 3 * 3; P[i] * a[0] + P[i + 1] * a[1] + P[i + 2] * a[2] }
        val x0 = (0 until np).minOf { q[it * 3] }; val y0 = (0 until np).minOf { q[it * 3 + 1] }; val n = 261; val st = max((0 until np).maxOf { q[it * 3] } - x0, (0 until np).maxOf { q[it * 3 + 1] } - y0) / (n - 1); val s = RealMouth.raster(q, T, x0, y0, st, n); val z = lowest(s.z, n, n, 1)
        return BooleanArray(np) { val i = ((q[it * 3] - x0) / st + .5).toInt().coerceIn(0, n - 1); val j = ((q[it * 3 + 1] - y0) / st + .5).toInt().coerceIn(0, n - 1); q[it * 3 + 2] < z[j * n + i] - 3.5 * st }
    }

    private class Skin(val col: Pixels, val bump: Pixels, val wet: Pixels, val from: Boolean)

    /** Le tre texture della pelle nuova: colore, rilievo fine, umido (e nel rosso quanta luce arriva). null se il modello lì non si legge. */
    private fun paint(m: NoseMold, a: Laid, g: Around, L: Double, photo: Pixels?, ph: EyeFaces.InPhoto?, cam: Camera?, qm: DoubleArray, change: DoubleArray?, seed: Long): Skin? {
        val W = WIDE; val H = (WIDE * m.tall).roundToInt(); val nn = W * H; val px = W / 1536.0; val T = m.face.tris; val rnd = Random(seed * 7919 + 29); val cm = m.wide / L; val pc = W * .56 / m.wide          // centimetri per unità; pixel per centimetro
        val flat = DoubleArray(m.uv.size / 2 * 3) { when (it % 3) { 0 -> m.uv[it / 3 * 2] * W.toDouble(); 1 -> m.uv[it / 3 * 2 + 1] * H.toDouble(); else -> 0.0 } }
        val s = RealMouth.raster(flat, T, .5, .5, 1.0, W); val on = BooleanArray(nn) { s.seen(it) }
        fun pix(k: Int, f: (Int) -> Double): Double { val t = s.tri[k] * 3; val u = s.w1[k]; val v = s.w2[k]; return u * f(T[t]) + v * f(T[t + 1]) + (1 - u - v) * f(T[t + 2]) }
        fun map(empty: Float, f: (Int) -> Float): FloatArray { val o = FloatArray(nn); Fields.par(H) { j -> for (i in j * W until (j + 1) * W) o[i] = if (on[i]) f(i) else empty }; return o }
        val deep = map(0f) { k -> pix(k) { m.deepF[it] }.toFloat() }; val e = map(2f) { k -> pix(k) { a.e[it].toDouble() }.toFloat() }; val crease = map(0f) { k -> pix(k) { m.creaseF[it] }.toFloat() }; val oil = map(0f) { k -> pix(k) { m.oilF[it] }.toFloat().coerceIn(0f, 1f) }
        val X = map(0f) { k -> pix(k) { a.P[it * 3] }.toFloat() }; val Y = map(0f) { k -> pix(k) { a.P[it * 3 + 1] }.toFloat() }; val Z = map(0f) { k -> pix(k) { a.P[it * 3 + 2] }.toFloat() }
        val mod = Array(3) { c -> map(0f) { toLight(g.at(g.col[c], X[it].toDouble(), Y[it].toDouble()).toFloat().coerceIn(0f, 1f)) } }
        fun mean(q: Array<FloatArray>, k: Int) = (q[0][k] + q[1][k] + q[2][k]) / 3
        // ---- la pelle del modello, dove si vede di fronte e non è narice dipinta: è la base, e a lei si pareggia la luce della foto
        val plain = BooleanArray(nn) { k -> on[k] && deep[k] < -.30f && e[k] < 1f && pix(k) { a.N[it * 3 + 2].toDouble() } > .35 }; if (plain.count { it } < 3000 * px * px) return null
        val some = RealMouth.few(nn) { plain[it] }; val tint = DoubleArray(3) { c -> RealMouth.med(some) { mod[c][it].toDouble() } }; val tm = tint.average().toFloat()
        val wide = gauss(FloatArray(nn) { if (plain[it]) mean(mod, it) else tm }, W, H, 40 * px); val stain = BooleanArray(nn) { mean(mod, it) < .45f * wide[it] }          // ombre dipinte dal motore
        val grown = grow(stain, W, H, 5 * px); val base = membrane(mod, BooleanArray(nn) { plain[it] && !grown[it] }, W, H, px); val col = Array(3) { base[it].copyOf() }; var from = false
        // ---- dalla foto
        val lens = if (photo != null && ph != null && cam != null) { val k = intArrayOf(WINGS[0], WINGS[1], TIP, BASE, 195); MouthPhoto.lens(ph.px, qm, a.P, a.N, L, k.sumOf { qm[it * 3] } / k.size, k.sumOf { qm[it * 3 + 1] } / k.size, 1.15,
            .35 * hypot(ph.flat[WINGS[0] * 3] - ph.flat[WINGS[1] * 3], ph.flat[WINGS[0] * 3 + 1] - ph.flat[WINGS[1] * 3 + 1]), cam.look, cam::pixel) } else null
        val span = if (ph == null) 0.0 else MouthPhoto.far(ph.px, WINGS[0], WINGS[1])
        val shot = if (lens == null) null else MouthPhoto.read(photo!!, on, W, H, span / (W * .56)) { k, c -> if (c == 0) lens.x(X[k].toDouble(), Y[k].toDouble(), Z[k].toDouble()) else lens.y(X[k].toDouble(), Y[k].toDouble(), Z[k].toDouble()) }
        if (lens != null && shot != null) {
            val f0 = shot.c; val v = lens.look; val over = hidden(a.P, T, v); val veil = gauss(map(0f) { k -> pix(k) { if (over[it]) 1.0 else 0.0 }.toFloat() }, W, H, 3 * px); val pic = m.wide / max(span, 1.0)          // centimetri per pixel della foto
            var fid = map(0f) { k -> if (!shot.ok[k]) 0f else (smooth((pix(k) { a.N[it * 3] * v[0] + a.N[it * 3 + 1] * v[1] + a.N[it * 3 + 2] * v[2] } - .12) / .38) * (1 - (veil[k] * 1.6).coerceIn(0.0, 1.0))).toFloat() }
            // vicino all'orlo della narice la foto prende il buio di dentro, che può cadere un po' fuori: quello che è attaccato al nero non è pelle
            val rim = (1.9 * pic).coerceIn(.045, .16).toFloat(); val z0 = RealMouth.few(nn) { on[it] && deep[it] < -.5f && fid[it] > .6f && e[it] < .8f }; val z1 = if (z0.isEmpty()) RealMouth.few(nn) { on[it] } else z0; val bright = RealMouth.med(z1) { mean(f0, it).toDouble() }
            val dark = Fields.label(BooleanArray(nn) { on[it] && deep[it] > -1f && mean(f0, it) < .52 * bright }, W, H).let { l -> val seed1 = HashSet<Int>(); for (k in 0 until nn) if (l[k] > 0 && mean(f0, k) < .28 * bright) seed1.add(l[k]); BooleanArray(nn) { l[it] in seed1 && l[it] > 0 } }
            val black = grow(dark, W, H, max(1.0, (1.2 * pic + .03) * pc)); for (k in 0 until nn) if (deep[k] >= -rim || black[k]) fid[k] = 0f
            // la parte che la foto non vede bene la presta l'altra metà del naso (la texture è simmetrica); da una all'altra si passa in un paio di millimetri, sennò si vede la riga
            val r = max(1, (.045 * pc).toInt()); val lo = gauss(lowest(FloatArray(nn) { if (on[it]) fid[it] else 1f }, W, H, r), W, H, .9 * (2 * r + 1)); for (k in 0 until nn) fid[k] = if (on[k]) min(fid[k], lo[k]) else 0f
            val ff = Array(3) { FloatArray(nn) }; val fd = FloatArray(nn)
            Fields.par(H) { j -> for (i in 0 until W) { val k = j * W + i; val o = j * W + W - 1 - i; val fs = fid[o] * .92; val q = (fs - fid[k]).coerceIn(0.0, 1.0) * smooth((.55 - fid[k]) / .35); val t = (fid[k] / max(fid[k] + q, 1e-6)).toFloat(); for (c in 0..2) ff[c][k] = f0[c][k] * t + f0[c][o] * (1 - t); fd[k] = max(fid[k].toDouble(), fs).toFloat() } }
            fid = fd
            val skin = BooleanArray(nn) { plain[it] && fid[it] > .6f && !stain[it] && e[it] < .97f && max(ff[0][it], max(ff[1][it], ff[2][it])) > .004f && max(mod[0][it], max(mod[1][it], mod[2][it])) > .004f }; val few = RealMouth.few(nn) { skin[it] }
            if (skin.count { it } > 2500 * px * px) {
                // la luce della foto si pareggia alla parte più grande che ha una luce sola: mezzo naso può essere al sole e mezzo in ombra, e la media non è di nessuno
                val dif = Array(3) { c -> val p1 = gauss(mod[c], W, H, 6 * px); val p2 = gauss(ff[c], W, H, 6 * px); FloatArray(nn) { ln(max(p1[it], 2e-3f)) - ln(max(p2[it], 2e-3f)) } }
                var mid = DoubleArray(3) { c -> RealMouth.med(few) { dif[c][it].toDouble() } }
                repeat(8) { val near = few.filter { k -> (0..2).all { abs(dif[it][k] - mid[it]) < .30 } }.toIntArray(); if (near.size > .1 * few.size) mid = DoubleArray(3) { c -> RealMouth.med(near) { dif[c][it].toDouble() } } }
                if (change != null && (0..2).all { abs(change[it] - mid[it]) < .30 }) mid = DoubleArray(3) { (mid[it] + change[it]) / 2 }
                for (c in 0..2) { val g1 = exp(mid[c].coerceIn(-1.6, 1.6)).toFloat(); for (k in 0 until nn) ff[c][k] *= g1 }
                val b1 = Array(3) { gauss(ff[it], W, H, 20 * px) }; val b2 = Array(3) { gauss(mod[it], W, H, 20 * px) }
                if (RealMouth.med(few) { k -> (0..2).sumOf { abs(toScreen(b1[it][k]) - toScreen(b2[it][k])).toDouble() } / 3 } <= .17) {        // se non è la stessa pelle restano i colori del modello
                    from = true; val ok = BooleanArray(nn) { on[it] && fid[it] > .45f }; val sure = gauss(lowest(FloatArray(nn) { if (on[it]) fid[it] else 1f }, W, H, max(1, (4 * px).roundToInt())), W, H, 5 * px); val fill = membrane(ff, ok, W, H, px)
                    Fields.par(H) { j -> for (k in j * W until (j + 1) * W) { val t = smooth((sure[k] - .40) / .35).toFloat(); for (c in 0..2) ff[c][k] = fill[c][k] * (1 - t) + ff[c][k] * t } }
                    // dalla foto si prende il disegno della pelle (lentiggini, rossori, macchie), non la sua luce: dove è molto diversa dal modello è un'ombra o un
                    // riflesso, e quelli li fa la forma. Il bordo di un'ombra è netto: lo sfumato lo segue (filtro guidato), sennò lascia una riga
                    val d = Array(3) { c -> FloatArray(nn) { ln(max(ff[c][it], 2e-3f)) - ln(max(base[c][it], 2e-3f)) } }; val lead = FloatArray(nn) { .3f * d[0][it] + .55f * d[1][it] + .15f * d[2][it] }; val sg = .012 * W
                    fun soft(f: (Int) -> Float) = gauss(FloatArray(nn, f), W, H, sg)
                    val mg = soft { lead[it] }; val vg = soft { lead[it] * lead[it] }; for (k in 0 until nn) vg[k] = max(vg[k] - mg[k] * mg[k], 0f); val sharpEdge = soft { vg[it] }
                    val wide1 = Array(3) { c -> val mq = soft { d[c][it] }; val cov = soft { lead[it] * d[c][it] }; val a1 = FloatArray(nn) { (cov[it] - mg[it] * mq[it]) / (vg[it] + .01f) }; val a2 = soft { a1[it] }; val b2 = soft { mq[it] - a1[it] * mg[it] }; FloatArray(nn) { a2[it] * lead[it] + b2[it] } }
                    val keep = FloatArray(nn) { val x = max(abs(wide1[0][it]), max(abs(wide1[1][it]), abs(wide1[2][it]))) / .18f; exp(-x * x) }
                    for (c in 0..2) { val w1 = soft { wide1[c][it] * keep[it] }; Fields.par(H) { j -> for (k in j * W until (j + 1) * W) if (on[k]) { val fine = (d[c][k] - wide1[c][k]).coerceIn(-.30f, .20f) * (.0016f / (sharpEdge[k] + .0016f)); col[c][k] = base[c][k] * exp((fine + w1[k]) * (1 - smooth((e[k] - .45) / .45)).toFloat()) } } }
                }
            }
        }
        for (k in 0 until nn) if (on[k] && deep[k] < -.05f) { val t = smooth((e[k] - .55) / .38).toFloat(); for (c in 0..2) col[c][k] = col[c][k] * (1 - t) + mod[c][k] * t }
        // ---- i baffi: sotto alla base del naso, se verso l'orlo della toppa è scuro, non è un'ombra dipinta dal motore: sono peli, e salgono fino al naso
        val line = UNDER.filter { qm[it * 3].isFinite() && qm[it * 3 + 1].isFinite() }.sortedBy { qm[it * 3] }
        if (line.size == 5) {
            val lx = DoubleArray(5) { qm[line[it] * 3] }; val ly = DoubleArray(5) { qm[line[it] * 3 + 1] }
            val low = map(0f) { k -> (smooth((Fields.interp(X[k].toDouble(), lx, ly) - Y[k] + .02 * L) / (.08 * L)) * smooth((-deep[k] - .05) / .12)).toFloat() }
            val rim = BooleanArray(nn) { low[it] > .5f && e[it] > .62f && e[it] < .98f }
            if (rim.count { it } > 300 * px * px) {
                val up = membrane(mod, rim, W, H, px)           // il colore dell'orlo steso in su: lì vicino il modello ha le narici dipinte
                for (k in 0 until nn) if (low[k] > 0f) { val t = smooth((e[k] - .35) / .25).toFloat(); for (c in 0..2) up[c][k] = up[c][k] * (1 - t) + mod[c][k] * t
                    val r = (low[k] * smooth((.80 - mean(up, k) / max(tm, 1e-4f)) / .30)).toFloat(); for (c in 0..2) col[c][k] = col[c][k] * (1 - r) + up[c][k] * r }
            }
        }
        // ---- il rilievo: pori larghi su punta e ali, fini altrove, e la grana della pelle; dentro la narice la pelle gira nell'orlo, si fa rossa e poi scura, ma si legge ancora
        val own = RealMouth.few(nn) { plain[it] && e[it] < .6f }; val pel = DoubleArray(3) { c -> if (own.isEmpty()) tint[c] else RealMouth.med(own) { col[c][it].toDouble() } }; val red = doubleArrayOf(pel[0] * .82, pel[1] * .52, pel[2] * .50)
        val big = pores(rnd, W, H, .085 * pc); val small = pores(rnd, W, H, .050 * pc); val n1 = RealMouth.Noise(rnd, 14, 14); val n2 = RealMouth.Noise(rnd, 60, 60); val n3 = RealMouth.Noise(rnd, 30, 30)
        val grain = FloatArray(nn) { rnd.nextFloat() }.let { q -> val a1 = gauss(q, W, H, max(.6, 1.6 * px)); val a2 = gauss(q, W, H, 4.0 * px); val d = FloatArray(nn) { a1[it] - a2[it] }; var v = 0.0; for (x in d) v += x * x; val sd = max(sqrt(v / nn), 1e-9).toFloat(); FloatArray(nn) { d[it] / sd } }
        val h = FloatArray(nn); val rough = FloatArray(nn) { LayeredEyes.SKIN_ROUGH }; val shade = FloatArray(nn) { 1f }
        Fields.par(H) { j -> for (k in j * W until (j + 1) * W) if (on[k]) {
            val d = deep[k].toDouble(); val u = (X[k] - g.cx) / (2 * L) + .5; val v = (Y[k] - g.cy) / (2 * L) + .5; val vary = .55 + .9 * n1.at(u, v); val sk = smooth(-d / .06) * (1 - smooth((e[k] - .40) / .45)); val o = oil[k].toDouble(); val cr = crease[k].toDouble()
            h[k] = ((-.0052 * big[k] * o.pow(.8) * vary - .0016 * small[k] * (1 - .6 * o) + .00042 * grain[k]) * sk / cm).toFloat()
            val r1 = 1 - smooth((d + .10) / .16) * .12; val r2 = smooth((d - .02) / .30); val dim = if (d > 0) .035 + .965 * exp(-max(d - .03, 0.0) / .27) else 1.0
            val t = (1 - .20 * cr * (if (d < 0) 1 else 0)) * (1 - (.13 * big[k] * o + .04 * small[k] * (1 - o)) * vary * sk) * (1 + .05 * (n2.at(u, v) - .5) * sk) * dim
            for (c in 0..2) col[c][k] = ((col[c][k] * r1 * (1 - r2) + red[c] * r2) * t).toFloat()
            // l'umido: punta e ali un po' più lucide, i pori opachi, dentro bagnato. E la luce della stanza: dentro poca, sennò il fondo prende riflessi che lì non possono esserci
            val w = smooth((d - .10) / .30); rough[k] = ((LayeredEyes.SKIN_ROUGH - (.17 * o - .10 * big[k] * o + .06 * (n3.at(u, v) - .5)) * sk + .06 * cr) * (1 - w) + .72 * w).coerceIn(.18, 1.0).toFloat()
            shade[k] = ((1 - .35 * cr - .15 * smooth((d + .15) / .15)) * (.05 + .95 * exp(-max(d, 0.0) / .22))).toFloat()
        } }
        val bump = RealMouth.slopes(h, X, Y, Z, on, W, H, .15 * L / W, 6 * L / W, .8); val near = Fields.nearest(on, W, H); val cc = IntArray(nn); val ww = IntArray(nn)
        fun byte(v: Float) = (v.coerceIn(0f, 1f) * 255 + .5f).toInt()
        Fields.par(H) { j -> for (k in j * W until (j + 1) * W) { val q = near[k]; var c = 255; for (x in 0..2) c = (c shl 8) or byte(toScreen(col[x][q].coerceIn(0f, 1f))); cc[k] = c; ww[k] = (255 shl 24) or (byte(shade[q]) shl 16) or (byte(rough[q]) shl 8) } }
        return Skin(Pixels(W, H, cc), bump, Pixels(W, H, ww), from)
    }

    // ------------------------------------------------------------------ tutto insieme
    /** Quanto il naso nella foto è più rosso del resto della pelle (logaritmo): molto meno rosso è una mascherina, un cerotto, un fiore. */
    fun redder(f: FloatArray, im: Pixels): Double {
        val r = max(1, (MouthPhoto.far(f, WINGS[0], WINGS[1]) * .03).toInt()); val a = ON.toList().mapNotNull { MouthPhoto.red(im, f[it * 3], f[it * 3 + 1], r) }; val b = HIGH.toList().mapNotNull { MouthPhoto.red(im, f[it * 3], f[it * 3 + 1], r) }
        return if (a.size > 4 && b.size > 4) Fields.median(a.toDoubleArray()) - Fields.median(b.toDoubleArray()) else 0.0
    }

    /** Quanto la pelle di fianco al naso sta più avanti di dove dovrebbe, in larghezze di naso. */
    private fun ahead(q: DoubleArray, expect: DoubleArray): Double {
        val e = DoubleArray(468) { q[it * 3 + 2] - expect[it * 3 + 2] }; val m = Fields.median(e.filter { it.isFinite() }.toDoubleArray()); val k = SIDES.map { e[it] - m }.filter { it.isFinite() }
        val w = hypot(q[WINGS[0] * 3] - q[WINGS[1] * 3], q[WINGS[0] * 3 + 1] - q[WINGS[1] * 3 + 1]); return if (k.isEmpty() || !w.isFinite()) 0.0 else Fields.median(k.toDoubleArray()) / w
    }

    /** Il naso di un viso: il pezzo nuovo e i triangoli vecchi da togliere, oppure perché no. [w] = i punti del modello girati come il viso; [worn] = gli occhi con davanti un occhiale;
     *  [lips] = il bordo del rosso come lo farà la bocca, se si rifà anche lei; [shut] = quanto resta aperta una narice che nella foto la punta copre; [flat] = se spianare la rampa sotto al naso (non quando la pelle nuova si cuce alla vecchia: lì devono combaciare). */
    fun build(m: NoseMold, b: Body, w: FloatArray, fc: EyeFaces.Face, photo: Pixels?, ph: EyeFaces.InPhoto?, sharp: ((FloatArray, FloatArray) -> FloatArray)?, worn: BooleanArray, tag: String, seed: Long, lips: DoubleArray? = null, shut: Double = SHUT, flat: Boolean = true): Pair<Made?, String> {
        val p = fc.p; val R = fc.R; if (ph != null && photo != null && redder(ph.px, photo) < OTHER) return null to "coperto nella foto"
        if (ahead(p, fc.expect) > COVER) return null to "coperto"
        val qm = p.copyOf(); var cam: Camera? = null
        if (ph != null && EyeFaces.finite(p, WINGS[0], WINGS[1], TIP)) { cam = Camera(p, ph.px, hypot(p[WINGS[0] * 3] - p[WINGS[1] * 3], p[WINGS[0] * 3 + 1] - p[WINGS[1] * 3 + 1])); for (k in 0 until 468) cam.model(ph.px[k * 3].toDouble(), ph.px[k * 3 + 1].toDouble(), p[k * 3 + 2]).copyInto(qm, k * 3) }
        // dove devono andare i punti: la foto se il viso guarda avanti, il modello se nella foto è girato (lì la punta del naso copre un lato)
        val view = cam?.look?.get(2) ?: 1.0; val fid = ((view - .80) / .14).coerceIn(0.0, 1.0) * .75; val nl = m.lm.size
        val T = DoubleArray(nl * 2) { val i = m.lm[it / 2] * 3 + it % 2; if (p[i].isFinite()) qm[i] * fid + p[i] * (1 - fid) else qm[i] }; val seen = (0 until nl).filter { T[it * 2].isFinite() && T[it * 2 + 1].isFinite() }
        val a0 = m.lm.indexOf(WINGS[0]); val a1 = m.lm.indexOf(WINGS[1]); val L = hypot(T[a0 * 2] - T[a1 * 2], T[a0 * 2 + 1] - T[a1 * 2 + 1])
        if (seen.size <= .9 * nl || !L.isFinite()) return null to "non si vede"
        if (L < .10 * abs(p[454 * 3] - p[234 * 3])) return null to "troppo di lato"
        val zm = Fields.median(listOf(WINGS[0], WINGS[1], BASE).map { p[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray()); if (zm.isNaN()) return null to "non si vede"
        val none = BooleanArray(b.tris); val air = .45 * L; val tri = LayeredEyes.around(b, w, none, seen.minOf { T[it * 2] } - air, seen.minOf { T[it * 2 + 1] } - air, seen.maxOf { T[it * 2] } + air, seen.maxOf { T[it * 2 + 1] } + air, zm - 2 * L)
        // triangoli grandi un quinto di naso: il viso è troppo piccolo per rifarlo senza buchi attorno
        val big = Fields.median(RealMouth.few(tri.size, 4000) { true }.let { k -> DoubleArray(k.size) { i -> val s = tri[k[i]] * 3; val x = b.f[s] * 3; val y = b.f[s + 1] * 3; hypot((w[x] - w[y]).toDouble(), (w[x + 1] - w[y + 1]).toDouble()) } }); if (tri.size < 200 || big > .20 * L) return null to "viso troppo piccolo"
        val g = around(b, w, tri, L, p, qm, worn, sharp, R, lips, flat) ?: return null to "superficie mancante"
        val fit = NoseFit.fit(m, T, L, Fields.median(DoubleArray(g.z.size) { g.z[it].toDouble() })) { x, y -> doubleArrayOf(g.at(g.z, x, y), g.at(g.clean, x, y)) }; if (fit.rest > STRANGE) return null to "forma troppo diversa (%.2f)".format(java.util.Locale.ROOT, fit.rest)
        val holes = if (cam != null && photo != null && view > .86) nostrils(m, fit.v, photo, ph!!.px, cam, shut) else List(2) { Hole("stampo", null) }; for ((side, h) in holes.withIndex()) if (h.d != null) open(m, fit.v, side, h.d)
        evenRim(m, fit.v, fit.cm); val a = lay(m, fit.v, g, L, fit.cm); val sk = intArrayOf(50, 280, 101, 330, 4)
        val change = if (ph == null || photo == null || !EyeFaces.finite(p, *sk)) null else MouthPhoto.skinChange(b, w, LayeredEyes.around(b, w, none, sk.minOf { p[it * 3] } - .2 * L, sk.minOf { p[it * 3 + 1] } - .2 * L, sk.maxOf { p[it * 3] } + .2 * L, sk.maxOf { p[it * 3 + 1] } + .2 * L, zm - 2 * L), p, ph.px, photo)
        val tex = paint(m, a, g, L, photo, ph, cam, qm, change, seed) ?: return null to "pelle non leggibile"
        // ---- la pelle nuova
        val np = a.P.size / 3; val keep = RealMouth.some(m.face.tris, { a.e[it] < END || m.deepF[it] > 0 }) { a.e[it] < END }; val id = IntArray(np) { -1 }; var nv = 0; for (i in keep) if (id[i] < 0) id[i] = nv++
        val v = FloatArray(nv * 3); val nor = FloatArray(nv * 3); val uv = FloatArray(nv * 2)
        for (i in 0 until np) if (id[i] >= 0) { val k = id[i]; val q = EyeFaces.back(R, a.P[i * 3], a.P[i * 3 + 1], a.P[i * 3 + 2]); for (c in 0..2) v[k * 3 + c] = q[c].toFloat(); for (c in 0..1) uv[k * 2 + c] = m.uv[i * 2 + c]
            val x = EyeFaces.back(R, a.N[i * 3].toDouble(), a.N[i * 3 + 1].toDouble(), a.N[i * 3 + 2].toDouble()); var dot = 0.0; var l = 0.0; for (c in 0..2) { val s = a.own[i * 3 + c]; dot += s * x[c]; l += s * s }
            val s = if (m.deepF[i] < 0 && l > .25 && dot > .2) smooth((a.e[i] - .55) / .30) else 0.0; for (c in 0..2) nor[k * 3 + c] = (x[c] * (1 - s) + a.own[i * 3 + c] * s).toFloat() }       // vicino al bordo la luce la prende come la pelle di prima
        val piece = EyePiece("Naso$tag", v, IntArray(keep.size) { id[keep[it]] }, nor, EyeMaterial("Naso", rough = 1f, tex = tex.col, twoSided = true, bump = tex.bump, wet = tex.wet, shady = true), uv)
        // ---- la pelle vecchia che sta sotto quella nuova
        val cover = cover(m, a, g)
        val cut = LayeredEyes.Cut(b, w, tri, .03 * L, { x, y -> g.at(cover, x, y) }) { x, y, z -> z - g.at(g.z, x, y) > -.75 * L && z > zm - .28 * L && abs(x - g.cx) < .87 * L && abs(y - g.cy) < .87 * L }
        val n = g.n; val inn = BooleanArray(n * n) { cover[it] < END }; val rim = inn.indices.filter { k -> val i = k % n; val j = k / n; inn[k] && (i == 0 || j == 0 || i == n - 1 || j == n - 1 || !inn[k - 1] || !inn[k + 1] || !inn[k - n] || !inn[k + n]) }
        val zone = Zone(DoubleArray(rim.size * 2) { if (it % 2 == 0) g.x0 + rim[it / 2] % n * g.step else g.y0 + rim[it / 2] / n * g.step }, inn, high(m, a, g), n, g.x0, g.y0, g.step, (0 until np).filter { m.deepF[it] > .15 }.minOf { a.P[it * 3 + 1] })
        return Made(piece, cut.gone, zone, cut, holes.any { it.how == "foto" }, "largo %.2f mm, a %.3f dai punti, narici %s, %s".format(java.util.Locale.ROOT, L, fit.rest, holes.joinToString("/") { it.how }, if (tex.from) "colori della foto" else "colori del modello"),
            Patch(a.P, m.face.tris, m.deepF, m.uv, tex.col, L, { x, y -> g.at(cover, x, y) }, { x, y -> g.at(g.z, x, y) }, doubleArrayOf(g.x0, g.y0, (g.n - 1) * g.step))) to "fatto"
    }

    /** La quota della pelle nuova sulla griglia, prima che passi sotto a quella vecchia; NaN dove non c'è. */
    private fun high(m: NoseMold, a: Laid, g: Around): FloatArray { val s = RealMouth.raster(a.P, RealMouth.keep(m.face.tris) { m.deepF[it] < 0 && a.e[it] < .97f }, g.x0, g.y0, g.step, g.n); return FloatArray(g.n * g.n) { if (s.seen(it)) s.z[it] else Float.NaN } }

    /** Quanto si è lontani dal naso su ogni punto della griglia, visto di fronte; 2 dove la toppa non arriva. */
    private fun cover(m: NoseMold, a: Laid, g: Around): FloatArray {
        val n = g.n; val s = RealMouth.raster(DoubleArray(a.P.size) { if (it % 3 == 2) -a.e[it / 3].toDouble() else a.P[it] }, RealMouth.keep(m.face.tris) { m.deepF[it] < 0 }, g.x0, g.y0, g.step, n); val o = FloatArray(n * n) { if (s.seen(it)) -s.z[it] else 2f }
        val out = Fields.label(BooleanArray(n * n) { o[it] >= 1f }, n, n); val edge = HashSet<Int>(); for (i in 0 until n) for (k in intArrayOf(i, n * n - 1 - i, i * n, i * n + n - 1)) edge.add(out[k])
        for (k in o.indices) if (out[k] > 0 && out[k] !in edge) o[k] = 0f           // le narici viste di fronte
        return o
    }
}
