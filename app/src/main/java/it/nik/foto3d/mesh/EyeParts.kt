package it.nik.foto3d.mesh

import it.nik.foto3d.mesh.EyeFaces.BROW
import it.nik.foto3d.mesh.EyeFaces.BROW_LOW
import it.nik.foto3d.mesh.EyeFaces.DOWN
import it.nik.foto3d.mesh.EyeFaces.IRIS
import it.nik.foto3d.mesh.EyeFaces.UP
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/** Come prende la luce un pezzo. [r], [g], [b] sono luce (lineari). */
class EyeMaterial(val name: String, val r: Float = 1f, val g: Float = 1f, val b: Float = 1f, val alpha: Float = 1f, val rough: Float = .5f, val tex: Pixels? = null,
                  val twoSided: Boolean = false, val glass: Float = 0f, val shine: Float = 1f, val dark: Boolean = false, val bump: Pixels? = null, val wet: Pixels? = null,
                  /** Nel rosso di [wet] c'è quanta luce della stanza arriva: dentro una narice poca. */
                  val shady: Boolean = false)

/** Un pezzo nuovo, in mm con Y in su. [col] = luce per vertice. [center] = attorno a che punto gira; [on] = il pezzo di cui segue i movimenti. */
class EyePiece(val name: String, val v: FloatArray, val f: IntArray, val nor: FloatArray, val mat: EyeMaterial, val uv: FloatArray? = null, val col: FloatArray? = null,
               val center: FloatArray? = null, val on: EyePiece? = null)

/** Dal colore dello schermo alla luce, come la vuole un GLB, e ritorno. */
internal fun toScreen(c: Float): Float = if (c >= 1f) 1f else if (c <= .0031308f) c * 12.92f else 1.055f * c.pow(1 / 2.4f) - .055f
internal fun toLight(c: Float): Float = if (c <= .04045f) c / 12.92f else ((c + .055f) / 1.055f).pow(2.4f)

/** Una forma nel sistema della testa raddrizzata. */
internal class Solid(val v: DoubleArray, val f: IntArray, val uv: FloatArray? = null, val shade: FloatArray? = null)

/** La pelle nuova attorno a un occhio, e le misure per i pezzi che ci vanno dentro. */
internal class Lid(val L: Double, val open: Double, val n: Int, val x0: Double, val y0: Double, val step: Double, val H: FloatArray, val z: FloatArray, val s: FloatArray,
                   val upper: FloatArray, val skin: FloatArray, val nor: Array<FloatArray>, val col: Array<FloatArray>, val C: DoubleArray, val o: DoubleArray, val R: Double,
                   val ri: Double, var look: DoubleArray, val cx: Double) {
    fun at(a: FloatArray, x: Double, y: Double) = Fields.at(a, n, n, (x - x0) / step, (y - y0) / step).toDouble()
}

/**
 * I pezzi di un occhio vero: pelle attorno con palpebre e piega, bulbo con l'iride incassata, pupilla, cornea, lacrima, ciglia e sopracciglia.
 * È lo stesso lavoro che sul PC fa server/occhi.py: chi cambia una misura qui la cambia anche là. Misure in larghezze d'occhio (L): un occhio
 * vero è largo 30 mm, col bulbo da 12 mm di raggio, l'iride da 5,85 e la cornea da 7,8.
 */
internal object EyeParts {
    const val CLOSED = .11        // apertura / larghezza: sotto, l'occhio è chiuso
    const val AREA = .42          // quanto si estende attorno all'occhio la pelle rifatta
    const val PUPIL = .36         // raggio della pupilla / raggio dell'iride
    private const val N = 400     // punti del contorno per palpebra
    private fun smooth(x: Double) = Fields.smooth(x)

    /** Palpebra di sopra e di sotto (9 punti x,y l'una, dall'angolo esterno a quello interno) e iride (centro + 4 punti del bordo). */
    class Shape(val up: DoubleArray, val down: DoubleArray, val iris: DoubleArray) {
        val L get() = hypot(up[0] - up[16], up[1] - up[17])
        val cx get() = ((0..8).sumOf { up[it * 2] } + (0..8).sumOf { down[it * 2] }) / 18
        val cy get() = ((0..8).sumOf { up[it * 2 + 1] } + (0..8).sumOf { down[it * 2 + 1] }) / 18
        val ok get() = up.all { it.isFinite() } && down.all { it.isFinite() }
    }

    /** La forma è quella della foto, sugli angoli dell'occhio del modello. */
    fun shape(p: DoubleArray, photo: EyeFaces.InPhoto?, l: Int): Shape {
        fun pick(a: DoubleArray, k: IntArray) = DoubleArray(k.size * 2) { a[k[it / 2] * 3 + it % 2] }
        val ir = IntArray(5) { IRIS[l] + it }
        val s = Shape(pick(p, UP[l]), pick(p, DOWN[l]), pick(p, ir))
        val q = photo?.flat ?: return s
        val a = pick(q, UP[l]); val dx = a[16] - a[0]; val dy = a[17] - a[1]; val ex = s.up[16] - s.up[0]; val ey = s.up[17] - s.up[1]
        val m = dx * dx + dy * dy; val zr = (ex * dx + ey * dy) / m; val zi = (ey * dx - ex * dy) / m       // giro e scala, come numero complesso
        if (abs(atan2(zi, zr)) >= .35) return s
        fun carry(t: DoubleArray) = DoubleArray(t.size) { k -> val u = t[k / 2 * 2] - a[0]; val w = t[k / 2 * 2 + 1] - a[1]
            if (k % 2 == 0) u * zr - w * zi + s.up[0] else u * zi + w * zr + s.up[1] }
        return Shape(carry(a), carry(pick(q, DOWN[l])), carry(pick(q, ir)))
    }

    /** Curva liscia per i punti [p]: può scostarsene di [tol] in media. Spline che pesa vicinanza e curvatura. */
    private fun curve(p: DoubleArray, tol: Double, out: Int): DoubleArray {
        val n = p.size / 2; val t = DoubleArray(n)
        for (i in 1 until n) t[i] = t[i - 1] + hypot(p[i * 2] - p[i * 2 - 2], p[i * 2 + 1] - p[i * 2 - 1])
        for (i in 1 until n) t[i] /= t[n - 1]
        val h = DoubleArray(n - 1) { max(t[it + 1] - t[it], 1e-6) }; val m = n - 2
        // Q (n×m) e R (m×m) della spline cubica naturale
        val Q = Array(n) { DoubleArray(m) }; val R = Array(m) { DoubleArray(m) }
        for (j in 0 until m) {
            Q[j][j] = 1 / h[j]; Q[j + 1][j] = -1 / h[j] - 1 / h[j + 1]; Q[j + 2][j] = 1 / h[j + 1]
            R[j][j] = (h[j] + h[j + 1]) / 3; if (j + 1 < m) { R[j][j + 1] = h[j + 1] / 6; R[j + 1][j] = h[j + 1] / 6 }
        }
        val g = Array(2) { DoubleArray(n) }; val c = Array(2) { DoubleArray(n) }
        fun run(lam: Double): Double {
            var e = 0.0
            for (d in 0..1) {
                val A = Array(m) { i -> DoubleArray(m) { j -> R[i][j] + lam * (0 until n).sumOf { Q[it][i] * Q[it][j] } } }
                val b = DoubleArray(m) { j -> (0 until n).sumOf { Q[it][j] * p[it * 2 + d] } }
                val y = Fields.solve(A, b)
                for (i in 0 until n) { val r = lam * (0 until m).sumOf { Q[i][it] * y[it] }; g[d][i] = p[i * 2 + d] - r; e += r * r }
                for (j in 0 until m) c[d][j + 1] = y[j]
            }
            return e
        }
        var lo = ln(1e-10); var hi = ln(10.0); val goal = n * tol * tol
        repeat(40) { val k = (lo + hi) / 2; if (run(exp(k)) > goal) hi = k else lo = k }
        run(exp(lo))
        return DoubleArray(out * 2) { k ->
            val u = (k / 2).toDouble() / (out - 1); val d = k % 2
            var i = 0; while (i < n - 2 && u > t[i + 1]) i++
            val a = (t[i + 1] - u) / h[i]; val b = 1 - a
            a * g[d][i] + b * g[d][i + 1] + ((a * a * a - a) * c[d][i] + (b * b * b - b) * c[d][i + 1]) * h[i] * h[i] / 6
        }
    }

    /** L'apertura: due curve lisce dagli angoli. I primi [N] punti sono la palpebra di sopra, dall'angolo esterno. */
    fun outline(e: Shape): DoubleArray {
        val a = curve(e.up, .010 * e.L, N); val b = curve(e.down, .010 * e.L, N)
        return DoubleArray((2 * N - 2) * 2) { k -> if (k < N * 2) a[k] else b[(2 * N - 2 - k / 2) * 2 + k % 2] }
    }

    fun inside(C: DoubleArray, x: Double, y: Double): Boolean {
        var o = false; val n = C.size / 2; var j = n - 1
        for (i in 0 until n) {
            val yi = C[i * 2 + 1]; val yj = C[j * 2 + 1]
            if ((yi > y) != (yj > y) && x < (C[j * 2] - C[i * 2]) * (y - yi) / (yj - yi) + C[i * 2]) o = !o
            j = i
        }
        return o
    }

    /** La pelle nuova attorno all'occhio, o perché non si può. [w] = vertici girati, [tri] = i triangoli lì davanti. */
    fun lid(b: Body, w: FloatArray, tri: IntArray, l: Int, e: Shape, faceZ: DoubleArray, sharp: ((FloatArray, FloatArray) -> FloatArray)?, R0: DoubleArray): Pair<Lid?, String?> {
        val L = e.L
        val open = (2..6).maxOf { hypot(e.up[it * 2] - e.down[it * 2], e.up[it * 2 + 1] - e.down[it * 2 + 1]) } / L
        if (open < CLOSED) return null to "chiuso"
        val st = L / 100; val cx = e.cx; val cy = e.cy; val semi = (.5 + AREA + .06) * L
        val n = (2 * semi / st).toInt() + 1; val x0 = cx - semi; val y0 = cy - semi; val nn = n * n
        val fr = b.front(w, tri, x0, y0, st, n)
        val C = outline(e); val m = C.size / 2
        val s = FloatArray(nn); val upper = FloatArray(nn); val near = IntArray(nn)
        Fields.par(n) { j ->
            val y = y0 + st * j
            for (i in 0 until n) {
                val x = x0 + st * i; var du = 1e30; var dg = 1e30; var iu = 0; var ig = 0
                for (k in 0 until m) {
                    val dx = C[k * 2] - x; val dy = C[k * 2 + 1] - y; val d = dx * dx + dy * dy
                    if (k < N && d < du) { du = d; iu = k }
                    if ((k >= N || k == 0) && d < dg) { dg = d; ig = k }
                }
                du = sqrt(du); dg = sqrt(dg); val k = j * n + i
                near[k] = if (du <= dg) iu else ig
                s[k] = (min(du, dg) / L * if (inside(C, x, y)) -1 else 1).toFloat()       // < 0 dentro l'apertura
                upper[k] = (.5 + .5 * tanh((dg - du) / (.06 * L))).toFloat()                // 1 palpebra di sopra, 0 di sotto
            }
        }
        val c0 = Fields.median(faceZ)
        // buchi, punte e pareti interne: dove la quota salta si prende quella dei vicini
        val good = BooleanArray(nn) { fr.seen(it) && abs(fr.z[it] - c0) < 2.5 * L }
        if ((0 until nn).count { s[it] < AREA && good[it] } < .6 * (0 until nn).count { s[it] < AREA }) return null to "superficie mancante"
        var z = Fields.membrane(FloatArray(nn) { if (good[it]) fr.z[it] else c0.toFloat() }, good, n, n)
        val med = Fields.median(z, n, n, 11)
        val spike = BooleanArray(nn) { abs(z[it] - med[it]) > .035 * L }
        z = FloatArray(nn) { if (spike[it]) med[it] else z[it] }
        val clean = BooleanArray(nn) { k -> val x = k % n
            good[k] && !spike[k] && !(x > 0 && spike[k - 1]) && !(x < n - 1 && spike[k + 1]) && !(k >= n && spike[k - n]) && !(k < nn - n && spike[k + n]) }
        // la pelle senza i resti dell'occhio impastato
        var pal = Fields.closing(Fields.gauss(z, n, n, 1f), n, n, 10.5f)
        pal = Fields.membrane(pal, BooleanArray(nn) { s[it] > .075f }, n, n)
        for (k in 0 until nn) { val q = smooth((s[k] - .075) / .17).toFloat(); pal[k] = pal[k] * (1 - q) + z[k] * q }
        // il bulbo: 12 mm su 30; negli occhi grandi dei cartoni segue l'altezza
        val R = max(.46, .62 * open) * L
        val r2 = FloatArray(nn) { (((x0 + st * (it % n) - cx).pow(2) + (y0 + st * (it / n) - cy).pow(2)) / (R * R)).toFloat() }
        val ball = FloatArray(nn) { (sqrt(max(1.0 - r2[it], 0.0)) * R).toFloat() }
        val sp = FloatArray(nn) { ((.034 + .020 * upper[it]) * L).toFloat() }
        fun off(k: Int) = abs(x0 + st * (k % n) - cx) / L
        val z0 = Fields.median((0 until nn).filter { abs(s[it]) < .014f && off(it) < .33 }.map { (pal[it] - ball[it]).toDouble() }.toDoubleArray()) - .02 * L
        val bulb = FloatArray(nn) { (z0 + ball[it]).toFloat() }
        // palpebre: seguono il bulbo con uno spessore vero, e più in là tornano la pelle che c'era
        val bsp = FloatArray(nn) { bulb[it] + sp[it] }
        val step = Fields.gauss1(DoubleArray(m) { k ->
            val gx = (C[k * 2] - x0) / st; val gy = (C[k * 2 + 1] - y0) / st
            val pz = Fields.at(pal, n, n, gx, gy).toDouble()
            val t = if (k < N) k / (N - 1.0) else 1 - (k - N) / (m - N - 1.0)
            (max(Fields.at(bsp, n, n, gx, gy).toDouble(), pz - .03 * L) - pz) * (.30 + .70 * max(sin(PI * t), 0.0).pow(.6))
        }, 16f, true)
        val skin = FloatArray(nn)
        Fields.par(n) { j ->
            for (i in 0 until n) {
                val k = j * n + i; val x = x0 + st * i; val y = y0 + st * j
                val rr = .05 * L + .6 * abs(s[k]) * L; var a = 0.0; var t = 0.0
                for (q in -24..23) { val c = (near[k] + q + m) % m; val d = hypot(C[c * 2] - x, C[c * 2 + 1] - y) / rr; val e2 = exp(-d * d); a += e2; t += e2 * step[c] }
                val u = (s[k] / .30).coerceIn(0.0, 1.0)
                var v = pal[k] + (if (a > 0) t / a else 0.0) * (1 - u) * (1 - u) * (1 + 2 * u)
                if (r2[k] < .97f) v = max(v, bulb[k] + .55 * sp[k] - 1.5 * L * max(s[k] - .04, 0.0))          // vicino al bordo la palpebra segue il bulbo
                skin[k] = (v - .016 * L * exp(-((s[k] - .125) / .028).pow(2)) * upper[k] * smooth((.46 - off(k)) / .22)).toFloat()      // la piega di sopra
            }
        }
        val irOk = e.iris.all { it.isFinite() }
        var ri = if (irOk) (1..4).map { hypot(e.iris[it * 2] - e.iris[0], e.iris[it * 2 + 1] - e.iris[1]) }.average() else .195 * L
        ri = ri.coerceIn(.165 * L, if (open > .45) max(.215, .52 * open) * L else .225 * L)
        val look = if (irOk) doubleArrayOf(e.iris[0].coerceIn(cx - .30 * L, cx + .30 * L), e.iris[1].coerceIn(cy - .30 * L, cy + .30 * L)) else doubleArrayOf(cx, cy)
        // agli angoli la pelle rientra appena (la caruncola); sotto al bulbo c'è posto
        val veil = Fields.membrane(skin, BooleanArray(nn) { s[it] > 0f }, n, n)
        val low = z0 + min(.45, cos(asin(min(.75, ri / R))) - .36) * R; val kk = .012 * L
        var H = FloatArray(nn) { k ->
            val dx = off(k)
            val v = (veil[k] - (1.3 * sp[k] + .10 * L * smooth((.47 - dx) / .13) + .60 * L * smooth((.40 - dx) / .12))) / kk; val u = min(bulb[k] - .12 * L, low) / kk
            val bottom = (max(u, v) + ln(1 + exp(-abs(u - v)))) * kk
            val q = smooth((s[k] + .010) / .022)
            (bottom * (1 - q) + skin[k] * q).toFloat()
        }
        H = Fields.gauss(H, n, n, .6f)
        val xs = doubleArrayOf(-.1, .20, .32, .38, AREA); val ys = doubleArrayOf(.0, .0, .0020, .0, -.012)
        for (k in 0 until nn) H[k] = (z[k] + (H[k] - z[k]) * (1 - smooth((s[k] - .25) / .08)) + L * Fields.interp(s[k].toDouble(), xs, ys)).toFloat()    // si incrocia con la pelle dove le due coincidono

        // i colori che c'erano; l'occhio dipinto dal motore va via, il bordo della palpebra è più rosa
        val col = Array(3) { c -> FloatArray(nn) { if (fr.seen(it)) b.read(b.col, fr, it, c) else 0f } }
        if (sharp != null) sharper(b, fr, col, sharp)
        val nor = Array(3) { c -> FloatArray(nn) { if (fr.seen(it)) (0..2).sumOf { q -> (R0[c * 3 + q] * b.read(b.nor, fr, it, q)) }.toFloat() else 0f } }
        val out = BooleanArray(nn) { clean[it] && s[it] > .055f + .02f * upper[it] }
        val ring = (0 until nn).filter { clean[it] && s[it] > .10f && s[it] < .30f }
        val tone = FloatArray(3) { c -> Fields.median(DoubleArray(ring.size) { col[c][ring[it]].toDouble() }).toFloat() }
        var live = Fields.membrane(Array(3) { c -> FloatArray(nn) { if (out[it]) col[c][it] else 0f } }, out, n, n)
        val pink = floatArrayOf(1.03f, .86f, .83f); val inA = floatArrayOf(.86f, .74f, .72f); val inB = floatArrayOf(.90f, .70f, .67f)
        for (k in 0 until nn) {
            val odd = smooth((sqrt((0..2).sumOf { (live[it][k] - tone[it]).toDouble().pow(2) }) - .07) / .14)        // il bianco, le ciglia e i contorni dipinti dal motore non si allargano sulla palpebra
            val q1 = max(smooth((.16 - s[k]) / .09) * (.35 + .65 * odd), smooth((.20 - s[k]) / .05) * odd).toFloat()      // il contorno nero del motore sta anche più in là
            val q2 = (smooth((.030 - abs(s[k] - .004)) / .026) * .55).toFloat()
            val nose = smooth(((x0 + st * (k % n) - cx) * (if (l == 0) 1 else -1) / L - .30) / .10).toFloat()               // la caruncola è solo verso il naso
            val q3 = smooth(-s[k] / .03).toFloat()
            for (c in 0..2) {
                var v = live[c][k]
                v = v * (1 - q1) + tone[c] * q1
                v = v * (1 - q2) + (tone[c] * pink[c]).coerceIn(0f, 1f) * q2
                live[c][k] = v * (1 - q3) + (tone[c] * (inA[c] * (1 - nose) + inB[c] * nose)).coerceIn(0f, 1f) * q3
            }
        }
        live = Array(3) { Fields.gauss(live[it], n, n, .9f) }
        for (k in 0 until nn) {
            val fold = (1 - .16 * exp(-((s[k] - .125) / .022).pow(2)) * upper[k] * smooth((.46 - off(k)) / .22)).toFloat()
            for (c in 0..2) live[c][k] *= fold
        }
        return Lid(L, open, n, x0, y0, st, H, z, s, upper, skin, nor, live, C, doubleArrayOf(cx, cy, z0), R, ri, look, cx) to null
    }

    /** Guardano tutti e due dalla stessa parte: misurati uno alla volta uscivano un po' divergenti. */
    fun together(g0: Lid?, g1: Lid?) {
        if (g0 == null || g1 == null) return
        val d = arrayOf(g0, g1).map { g -> DoubleArray(2) { (g.look[it] - g.o[it]) / g.R } }
        for ((g, k) in listOf(g0 to 0, g1 to 1)) g.look = DoubleArray(2) { g.o[it] + g.R * (d[k][it] * .15 + (d[0][it] + d[1][it]) / 2 * .85) }
    }

    /** I colori della pelle dalla foto, pixel per pixel, dove la foto li vede ([sharp]: punti del modello e colore di base → colore). */
    private fun sharper(b: Body, fr: Body.Front, col: Array<FloatArray>, sharp: (FloatArray, FloatArray) -> FloatArray) {
        val k = (0 until fr.n * fr.n).filter { fr.seen(it) }
        val pts = FloatArray(k.size * 3) { b.read(b.v, fr, k[it / 3], it % 3) }; val base = FloatArray(k.size * 3) { col[it % 3][k[it / 3]] }
        val got = runCatching { sharp(pts, base) }.getOrNull() ?: return
        if (got.size == base.size) for (i in got.indices) if (got[i].isFinite()) col[i % 3][k[i / 3]] = got[i]
    }

    /** La pelle nuova come superficie, coi colori come immagine. Le normali tornano nel modello con [R0]. */
    fun lidMesh(g: Lid): Triple<Solid, FloatArray, Pixels> {
        val n = g.n; val area = Fields.label(BooleanArray(n * n) { g.s[it] < AREA }, n, n); val mine = area[(n / 2) * n + n / 2]
        val cell = { j: Int, i: Int -> val k = j * n + i; area[k] == mine && area[k + 1] == mine && area[k + n] == mine && area[k + n + 1] == mine }
        val num = IntArray(n * n) { -1 }; val f = IntList(1 shl 16); var c = 0
        for (j in 0 until n - 1) for (i in 0 until n - 1) if (cell(j, i)) for (k in intArrayOf(j * n + i, j * n + i + 1, j * n + n + i, j * n + n + i + 1)) if (num[k] < 0) num[k] = 0
        for (k in num.indices) if (num[k] == 0) num[k] = c++
        for (j in 0 until n - 1) for (i in 0 until n - 1) if (cell(j, i)) {
            val a = j * n + i; val b = a + 1; val e = a + n; val d = e + 1
            for (x in if (abs(g.H[a] - g.H[d]) <= abs(g.H[b] - g.H[e])) intArrayOf(a, b, d, a, d, e) else intArrayOf(a, b, e, b, d, e)) f.add(num[x])
        }
        val v = DoubleArray(c * 3); val uv = FloatArray(c * 2); val was = IntArray(c)
        for (k in num.indices) if (num[k] >= 0) {
            val q = num[k]; was[q] = k
            v[q * 3] = g.x0 + g.step * (k % n); v[q * 3 + 1] = g.y0 + g.step * (k / n); v[q * 3 + 2] = g.H[k].toDouble()
            uv[q * 2] = (k % n + .5f) / n; uv[q * 2 + 1] = 1 - (k / n + .5f) / n
        }
        val fa = f.toArray()
        // lontano dall'occhio la luce la prende come la pelle di prima (le sue normali), sennò si vedrebbero gli scalini della forma e il bordo della toppa
        val nn = Body.normals(FloatArray(v.size) { v[it].toFloat() }, fa)
        for (q in 0 until c) {
            val k = was[q]; val o = FloatArray(3) { g.nor[it][k] }
            val ok = sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]) > .5f && nn[q * 3] * o[0] + nn[q * 3 + 1] * o[1] + nn[q * 3 + 2] * o[2] > .2f
            if (!ok) continue
            val t = smooth((g.s[k] - .13) / .12).toFloat(); var l = 0f
            for (x in 0..2) { nn[q * 3 + x] = nn[q * 3 + x] * (1 - t) + o[x] * t; l += nn[q * 3 + x] * nn[q * 3 + x] }
            l = sqrt(l); for (x in 0..2) nn[q * 3 + x] /= l
        }
        val px = IntArray(n * n) { k -> val r = (n - 1 - k / n) * n + k % n; var o = 255; for (x in 0..2) o = (o shl 8) or (g.col[x][r].coerceIn(0f, 1f) * 255 + .5f).toInt(); o }
        return Triple(Solid(v, fa, uv), nn, Pixels(n, n, px))
    }

    // ------------------------------------------------------------------ i pezzi dell'occhio
    /** Solido di rotazione attorno a z dal profilo (r, z). [ru] = raggio nella texture, che lo guarda di fronte. */
    private fun lathe(p: List<DoubleArray>, ru: DoubleArray?, n: Int = 96): Solid {
        val v = DoubleArray(p.size * (n + 1) * 3); val uv = FloatArray(p.size * (n + 1) * 2); val f = IntList(p.size * n * 6)
        for (i in p.indices) for (j in 0..n) {
            val a = 2 * PI * j / n; val k = i * (n + 1) + j
            v[k * 3] = p[i][0] * cos(a); v[k * 3 + 1] = p[i][0] * sin(a); v[k * 3 + 2] = p[i][1]
            if (ru != null) { uv[k * 2] = (.5 + ru[i] * cos(a)).toFloat(); uv[k * 2 + 1] = (.5 - ru[i] * sin(a)).toFloat() }
            if (i < p.size - 1 && j < n) { val q = k + n + 1; for (x in intArrayOf(k, k + 1, q, k + 1, q + 1, q)) f.add(x) }
        }
        return Solid(v, f.toArray(), if (ru != null) uv else null)
    }

    private fun lin(a: Double, b: Double, n: Int) = DoubleArray(n) { a + (b - a) * it / (n - 1) }

    /** Bulbo, pupilla, cornea e lacrima (l'ultima può mancare). */
    fun ball(g: Lid): List<Solid?> {
        val R = g.R; val L = g.L; val o = g.o
        val th = asin(min(.75, g.ri / R)); val ri = R * sin(th); val zi = R * cos(th)
        var dx = (g.look[0] - o[0]) / R; var dy = (g.look[1] - o[1]) / R; var dz = sqrt(max(.2, 1 - dx * dx - dy * dy))
        val dl = sqrt(dx * dx + dy * dy + dz * dz); dx /= dl; dy /= dl; dz /= dl
        val xl = hypot(dz, dx); val x = doubleArrayOf(dz / xl, 0.0, -dx / xl); val d = doubleArrayOf(dx, dy, dz); val y = EyeFaces.cross(d, x)
        fun carry(s: Solid): Solid {
            for (k in 0 until s.v.size / 3) { val a = s.v[k * 3]; val b = s.v[k * 3 + 1]; val c = s.v[k * 3 + 2]; for (q in 0..2) s.v[k * 3 + q] = a * x[q] + b * y[q] + c * d[q] + o[q] }
            return s
        }
        // bulbo: il bianco fino al limbo, poi giù al piano dell'iride, che è appena bombata
        val fz = zi - .055 * R; val turn = PI * .62
        val prof = ArrayList<DoubleArray>(); val ru = ArrayList<Double>()
        for (t in lin(turn, th, 48)) { prof.add(doubleArrayOf(R * sin(t), R * cos(t))); ru.add(.30 + .20 * min(1.0, (t - th) / (turn - th))) }
        for (q in lin(.985, PUPIL, 32)) {
            prof.add(doubleArrayOf(q * ri, zi + (fz + .030 * R * (1 - ((q - PUPIL) / (1 - PUPIL)).pow(2)) - zi) * smooth((1 - q) / .10))); ru.add(.30 * q)
        }
        val b = lathe(prof, ru.toDoubleArray())
        // la pupilla è un foro: pezzo a parte, nero e senza riflessi suoi (li fa la cornea che ha davanti)
        val p = lathe(lin(0.0, 1.0, 10).map { doubleArrayOf(PUPIL * ri * (1.004 - .10 * it), fz + .032 * R - .25 * R * it) } + listOf(doubleArrayOf(1e-4 * R, fz - .24 * R)), null, 48)
        // cornea: calotta più curva del bulbo, che sul bianco continua come pellicola di lacrima
        val rc = max(.65 * R, 1.33 * ri); val zc = sqrt(rc * rc - ri * ri); val ac = asin(ri / rc)
        val pe = lin(PI * .55, th, 50).map { doubleArrayOf(R * 1.006 * sin(it), R * 1.006 * cos(it)) } + lin(ac, .0005, 50).drop(1).map { doubleArrayOf(rc * sin(it), rc * cos(it) - zc + zi * 1.006) }
        val sm = Array(2) { c -> Fields.gauss1(DoubleArray(pe.size) { pe[it][c] }, 4f, false) }
        val c = lathe(pe.indices.map { i -> val q = exp(-((i - 49) / 5.0).pow(2)); DoubleArray(2) { pe[i][it] * (1 - q) + sm[it][i] * q } }, null)
        // lacrima: un filo tondo dove la palpebra di sotto tocca il bulbo
        val m = g.C.size / 2; val nl = m - N; val mx = (0 until m).sumOf { g.C[it * 2] } / m; val my = (0 until m).sumOf { g.C[it * 2 + 1] } / m
        val path = ArrayList<DoubleArray>(); var cnt = 0
        for (i in (nl * .06).toInt() until (nl * .94).toInt()) {
            val px = g.C[(N + i) * 2]; val py = g.C[(N + i) * 2 + 1]
            if (hypot(px - o[0], py - o[1]) >= .93 * R) continue
            if (cnt++ % 4 != 0) continue
            val vl = hypot(px - mx, py - my)
            path.add(doubleArrayOf(px - (px - mx) / vl * .006 * L, py - (py - my) / vl * .006 * L,
                o[2] + sqrt(max(R * R * 1.012 - (px - o[0]).pow(2) - (py - o[1]).pow(2), .02 * R * R)) + .002 * L))
        }
        val tear = if (path.size > 3) thread(path, DoubleArray(path.size) { .0100 * L * sqrt(sin(PI * (.04 + .92 * it / (path.size - 1)))) }, 8) else null
        carry(b); carry(p); carry(c)
        // quello che sta sotto le palpebre non deve mai bucarle, nemmeno su un viso piatto
        for ((q, air) in listOf(b to .012, c to .006)) for (k in 0 until q.v.size / 3)
            if (g.at(g.s, q.v[k * 3], q.v[k * 3 + 1]) > .012) q.v[k * 3 + 2] = min(q.v[k * 3 + 2], g.at(g.skin, q.v[k * 3], q.v[k * 3 + 1]) - air * L)
        // l'ombra delle palpebre sul bulbo: senza, l'occhio sembra appiccicato
        val shade = FloatArray(b.v.size / 3) { k -> val s = g.at(g.s, b.v[k * 3], b.v[k * 3 + 1])
            if (s > 0) .30f else (1 - .62 * exp(s / .045) * (.35 + .65 * g.at(g.upper, b.v[k * 3], b.v[k * 3 + 1]))).toFloat() }
        return listOf(Solid(b.v, b.f, b.uv, shade), p, c, tear)
    }

    /** Un tubo lungo i punti [p] coi raggi [r]. */
    fun thread(p: List<DoubleArray>, r: DoubleArray, n: Int, closed: Boolean = false, flat: Double = 1.0): Solid {
        val m = p.size
        val T = Array(m) { i ->
            val a = if (closed) p[(i + m - 1) % m] else p[max(0, i - 1)]; val b = if (closed) p[(i + 1) % m] else p[min(m - 1, i + 1)]
            val t = DoubleArray(3) { b[it] - a[it] }; val l = max(sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]), 1e-20); DoubleArray(3) { t[it] / l }
        }
        val up = if (closed || T.maxOf { abs(it[2]) } < .9) doubleArrayOf(0.0, 0.0, 1.0) else doubleArrayOf(1.0, 0.0, 0.0)
        val v = DoubleArray(m * n * 3); val f = IntList(m * n * 6)
        for (i in 0 until m) {
            var a = EyeFaces.cross(T[i], up); val l = max(sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), 1e-20); a = DoubleArray(3) { a[it] / l }
            val b = EyeFaces.cross(T[i], a)
            for (j in 0 until n) { val t = 2 * PI * j / n; for (c in 0..2) v[(i * n + j) * 3 + c] = p[i][c] + r[i] * (cos(t) * a[c] + flat * sin(t) * b[c]) }
            if (i < m - 1 || closed) for (j in 0 until n) {
                val q = i * n + j; val q1 = i * n + (j + 1) % n; val u = (i + 1) % m * n + j; val u1 = (i + 1) % m * n + (j + 1) % n
                for (x in intArrayOf(q, q1, u, q1, u1, u)) f.add(x)
            }
        }
        return Solid(v, f.toArray())
    }

    private fun join(a: List<Solid>, tone: FloatArray? = null): Solid {
        val v = DoubleArray(a.sumOf { it.v.size }); val f = IntArray(a.sumOf { it.f.size }); val s = if (tone != null) FloatArray(v.size / 3) else null
        var i = 0; var j = 0
        for ((k, x) in a.withIndex()) {
            x.v.copyInto(v, i); for (q in x.f) f[j++] = q + i / 3
            if (s != null) for (q in i / 3 until (i + x.v.size) / 3) s[q] = tone!![k]
            i += x.v.size
        }
        return Solid(v, f, null, s)
    }

    /**
     * Le ciglia: partono dal bordo della palpebra, vanno in avanti e si arcuano (in su quelle di sopra, in giù quelle di sotto), a ciuffetti e tutte
     * un po' diverse. Sopra sono più lunghe e più fitte verso l'angolo esterno.
     */
    fun lashes(g: Lid, seed: Long): Solid {
        val G = Random(seed); val L = g.L; val all = ArrayList<Solid>(); val m = g.C.size / 2
        val cx = (0 until m).sumOf { g.C[it * 2] } / m; val cy = (0 until m).sumOf { g.C[it * 2 + 1] } / m
        for (top in booleanArrayOf(true, false)) {
            val n = if (top) 84 else 42; val nc = if (top) N else m - N
            val X = Array(2) { c -> DoubleArray(nc) { if (top) g.C[it * 2 + c] else g.C[(m - 1 - it) * 2 + c] } }
            val D = Array(2) { c -> Fields.gauss1(DoubleArray(nc) { X[c][min(nc - 1, it + 1)] - X[c][max(0, it - 1)] }, 9f, false) }
            val ts = DoubleArray(n) { (.07 + .90 * it / (n - 1) + G.nextGaussian() * .35 / n).coerceIn(.05, .98) }.sortedArray()       // 0 = angolo esterno
            var bend = G.nextGaussian() * .20
            for (t in ts) {
                if (G.nextDouble() < .38) bend = G.nextGaussian() * .20
                val k = t * (nc - 1); val i = k.toInt().coerceAtMost(nc - 2); val u = k - i
                fun of(a: DoubleArray) = a[i] * (1 - u) + a[i + 1] * u
                var x = of(X[0]); var y = of(X[1]); val tx = of(D[0]); val ty = of(D[1]); val tl = max(hypot(tx, ty), 1e-20)
                var nx = -ty / tl; var ny = tx / tl
                if ((x - cx) * nx + (y - cy) * ny < 0) { nx = -nx; ny = -ny }
                ny = if (top) max(abs(ny), .25) else -max(abs(ny), .25)
                val nl = hypot(nx, ny); nx /= nl; ny /= nl
                val up = (if (top) .016 else .012) * L; x += nx * up; y += ny * up
                val z = g.at(g.H, x, y) - .004 * L; val side = (x - cx) / (.5 * L)                                                       // si aprono a ventaglio
                val form = if (top) Fields.interp(t, doubleArrayOf(.0, .12, .35, .7, 1.0), doubleArrayOf(.72, 1.0, .95, .72, .42))
                    else Fields.interp(t, doubleArrayOf(.0, .2, .6, 1.0), doubleArrayOf(.8, 1.0, .75, .45))
                val len = (if (top) .190 else .100) * L * form * (.82 + .30 * G.nextDouble())
                var vx = nx * .8 + side * .75 + bend; var vy = ny * .8; val vl = hypot(vx, vy); vx /= vl; vy /= vl
                val ab = if (top) doubleArrayOf(.36, .04, .70, .30, .80, .74) else doubleArrayOf(.40, .10, .66, .42, .70, .80)
                val c = Array(4) { q -> if (q == 0) doubleArrayOf(x, y, z) else doubleArrayOf(x + len * ab[q * 2 - 1] * vx, y + len * ab[q * 2 - 1] * vy, z + len * ab[q * 2 - 2]) }
                val path = (0..7).map { q -> val s = q / 7.0; val r = 1 - s; DoubleArray(3) { r * r * r * c[0][it] + 3 * s * r * r * c[1][it] + 3 * s * s * r * c[2][it] + s * s * s * c[3][it] } }
                all.add(thread(path, DoubleArray(8) { (if (top) .0042 else .0032) * L * (1 - .88 * (it / 7.0).pow(1.4)) }, 4))
            }
        }
        return join(all)
    }

    /**
     * I peli delle sopracciglia, dove il motore le ha dipinte: più scuro è il segno, più sono fitti, quindi forma, buchi e coda sono i suoi. Seguono la
     * pelle e il verso vero: in su vicino al naso, poi verso la tempia, in giù alla coda; quelli di sopra e di sotto si incontrano al centro.
     */
    fun brow(b: Body, w: FloatArray, tri: IntArray, p: DoubleArray, l: Int, L: Double, C: DoubleArray, seed: Long): Pair<Solid?, String?> {
        val A = Array(5) { doubleArrayOf(p[BROW[l][it] * 3], p[BROW[l][it] * 3 + 1]) }; val B = Array(5) { doubleArrayOf(p[BROW_LOW[l][it] * 3], p[BROW_LOW[l][it] * 3 + 1]) }
        if ((A + B).any { !it[0].isFinite() || !it[1].isFinite() }) return null to "non si vedono"
        val tall = (0..4).maxOf { hypot(A[it][0] - B[it][0], A[it][1] - B[it][1]) }
        val x0 = (A + B).minOf { it[0] } - .45 * L; val y0 = (A + B).minOf { it[1] } - .45 * L
        val n = 260; val nn = n * n; val st = max((A + B).maxOf { it[0] } + .45 * L - x0, (A + B).maxOf { it[1] } + .45 * L - y0) / (n - 1)
        val fr = b.front(w, tri, x0, y0, st, n)
        val seen = BooleanArray(nn) { fr.seen(it) }
        if (seen.count { it } < .4 * nn) return null to "non si vedono"
        val mz = Fields.median((0 until nn).filter { seen[it] }.map { fr.z[it].toDouble() }.toDoubleArray()).toFloat()
        val z = Fields.gauss(Fields.median(FloatArray(nn) { if (seen[it]) fr.z[it] else mz }, n, n, 7), n, n, 1.2f)
        val raw = FloatArray(nn) { k -> if (seen[k]) (b.read(b.col, fr, k, 0) + b.read(b.col, fr, k, 1) + b.read(b.col, fr, k, 2)) / 3 else -1f }
        val ml = Fields.median((0 until nn).filter { seen[it] }.map { raw[it].toDouble() }.toDoubleArray()).toFloat()
        val lum = Fields.gauss(FloatArray(nn) { if (seen[it]) raw[it] else ml }, n, n, 1.5f)
        // lungo il sopracciglio (0 coda, 1 naso) e di traverso (−1 sotto, 1 sopra)
        val line = Array(2) { c -> Fields.gauss1(DoubleArray(81) { val k = it / 20.0; val i = min(3, k.toInt()); val u = k - i
            (A[i][c] + B[i][c]) / 2 * (1 - u) + (A[i + 1][c] + B[i + 1][c]) / 2 * u }, 5f, false) }
        val tg = Array(81) { val a = max(0, it - 1); val e = min(80, it + 1); val x = line[0][e] - line[0][a]; val y = line[1][e] - line[1][a]; val h = max(hypot(x, y), 1e-20); doubleArrayOf(x / h, y / h) }
        val dist = FloatArray(nn); val t = FloatArray(nn); val v = FloatArray(nn); val eye = FloatArray(nn); val covered = BooleanArray(nn)
        Fields.par(n) { j ->
            for (i in 0 until n) {
                val x = x0 + st * i; val y = y0 + st * j; var d = 1e30; var q = 0; val k = j * n + i
                for (a in 0..80) { val e = (line[0][a] - x).pow(2) + (line[1][a] - y).pow(2); if (e < d) { d = e; q = a } }
                dist[k] = sqrt(d).toFloat(); t[k] = q / 80f
                val sg = if (tg[q][0] >= 0) 1 else -1
                v[k] = (((x - line[0][q]) * -tg[q][1] + (y - line[1][q]) * tg[q][0]) * sg / (.75 * tall)).toFloat()
                d = 1e30
                for (a in 0 until C.size / 2) { val e = (C[a * 2] - x).pow(2) + (C[a * 2 + 1] - y).pow(2); if (e < d) d = e }
                eye[k] = (sqrt(d) / L).toFloat(); covered[k] = eye[k] < .6f && inside(C, x, y)
            }
        }
        // la pelle è quella della fronte appena sopra; se è scura anche lì sono capelli o un cappello
        fun lums(f: (Int) -> Boolean) = (0 until nn).filter { seen[it] && f(it) }.map { lum[it].toDouble() }.toDoubleArray()
        val above = lums { v[it] > 1.6f && v[it] < 3.2f && t[it] > .15f && t[it] < .95f && dist[it] < 2.6 * tall }; val on = lums { dist[it] < 1.25 * tall }
        if (above.size < 50 || on.size < 50) return null to "non si vedono"
        val skin = Fields.percentile(above, 60.0); val black = Fields.percentile(on, 6.0)
        if (Fields.percentile(above, 25.0) < skin - .6 * (skin - black) || skin - black < .07) return null to "coperte o troppo chiare"
        // più in basso della striscia che MediaPipe riconosce è l'ombra dell'orbita, e sulla palpebra non ne crescono
        val dense = FloatArray(nn) { k ->
            if (!seen[k] || dist[k] >= 1.25 * tall || covered[k]) 0f
            else (smooth(((skin - lum[k]) / (skin - black) - .38) / .40) * smooth(((if (v[k] < 0) .85 else 1.15) - dist[k] / tall) / .40) * smooth((eye[k] - .20) / .10)).toFloat()
        }
        // le ombre dell'orbita sono scure anche loro: conta la macchia che passa per il sopracciglio
        val spots = Fields.label(BooleanArray(nn) { dense[it] > .12f }, n, n); val mine = HashSet<Int>()
        for (q in 0 until 30) {
            val k = 8 + 66.0 * q / 29; val i = k.toInt(); val u = k - i
            val a = (((line[0][i] * (1 - u) + line[0][i + 1] * u) - x0) / st + .5).toInt().coerceIn(0, n - 1); val e = (((line[1][i] * (1 - u) + line[1][i + 1] * u) - y0) / st + .5).toInt().coerceIn(0, n - 1)
            if (spots[e * n + a] > 0) mine.add(spots[e * n + a])
        }
        var sum = 0.0; val cum = DoubleArray(nn) { if (spots[it] !in mine) dense[it] = 0f; sum += dense[it]; sum }
        if (sum * st * st < .04 * L * L) return null to "troppo rade"
        val G = Random(100 + seed); val many = (1500 * sum * st * st / (.32 * L * L)).toInt().coerceIn(200, 900)
        // sparsi senza ammucchiarsi: fra più posti possibili si tiene quello più lontano dagli altri
        val at = IntArray(many * 4) { val r = G.nextDouble() * sum; val i = java.util.Arrays.binarySearch(cum, r); (if (i < 0) -i - 1 else i).coerceIn(0, nn - 1) }
        val px = DoubleArray(at.size) { x0 + st * (at[it] % n + G.nextDouble() - .5) }; val py = DoubleArray(at.size) { y0 + st * (at[it] / n + G.nextDouble() - .5) }
        val far = DoubleArray(at.size)
        Fields.par(at.size) { i ->
            var a = 1e30; var c = 1e30; var d = 1e30
            for (j in at.indices) if (j != i) { val e = (px[i] - px[j]).pow(2) + (py[i] - py[j]).pow(2); if (e < a) { d = c; c = a; a = e } else if (e < c) { d = c; c = e } else if (e < d) d = e }
            far[i] = (sqrt(a) + sqrt(c) + sqrt(d)) / 4
        }
        val rank = DoubleArray(at.size) { far[it] * (.6 + .8 * G.nextDouble()) }
        val all = ArrayList<Solid>(many); val tone = FloatArray(many)
        val lift = DoubleArray(7) { val u = it / 6.0; if (it == 0) -.012 * L else L * (.016 * sin(PI * (u * .92 + .02)).pow(.8) * (1 - .35 * u) + .004) }      // la radice sta dentro la pelle
        val thick = DoubleArray(7) { .0034 * L * (1 - .82 * (it / 6.0).pow(1.6)) }
        for (i in at.indices.sortedByDescending { rank[it] }.take(many)) {
            val k = at[i]; val tt = t[k].toDouble(); val q = (tt * 80 + .5).toInt(); val fx = -tg[q][0]; val fy = -tg[q][1]; val sx = if (fx >= 0) 1.0 else -1.0       // verso la tempia
            var ang = atan2(fy, abs(fx)) + Fields.interp(tt, doubleArrayOf(.0, .25, .55, .82, 1.0), doubleArrayOf(-.10, .08, .34, .85, 1.45)) - .45 * v[k].coerceIn(-1.2f, 1.2f) + G.nextGaussian() * .13
            val d0x = cos(ang) * sx; val d0y = sin(ang)
            ang -= .35 * (1 - .6 * tt)                                                       // poi si piegano verso la tempia
            val d1x = cos(ang) * sx; val d1y = sin(ang)
            val len = L * Fields.interp(tt, doubleArrayOf(.0, .3, .75, 1.0), doubleArrayOf(.14, .205, .20, .135)) * (.7 + .45 * G.nextDouble()) * (.7 + .3 * dense[k])
            val hi = .75 + .5 * G.nextDouble()
            val path = (0..6).map { a -> val u = a / 6.0
                val x = px[i] + len * (u * d0x + u * u * .5 * (d1x - d0x)); val y = py[i] + len * (u * d0y + u * u * .5 * (d1y - d0y))
                doubleArrayOf(x, y, Fields.at(z, n, n, (x - x0) / st, (y - y0) / st) + lift[a] * hi) }
            tone[all.size] = ((.72 + .46 * G.nextDouble()) / 1.18).toFloat()
            all.add(thread(path, thick, 4))
        }
        return join(all, tone) to null
    }

    // ------------------------------------------------------------------ i colori dell'occhio
    /** Dalla foto: colore dell'iride, quanto è chiaro il bianco, colore dei peli. null dove non si vede abbastanza. */
    class Tones(val iris: DoubleArray?, val white: Double?, val hair: DoubleArray?)

    private val WHITE = doubleArrayOf(.86, .835, .80)          // il bianco dell'occhio, in una luce neutra

    fun tones(im: Pixels, f: FloatArray, l: Int): Tones {
        val u = DoubleArray(18) { f[UP[l][it / 2] * 3 + it % 2].toDouble() }; val d = DoubleArray(18) { f[DOWN[l][it / 2] * 3 + it % 2].toDouble() }
        val ix = f[IRIS[l] * 3].toDouble(); val iy = f[IRIS[l] * 3 + 1].toDouble()
        val r = (1..4).map { hypot(f[(IRIS[l] + it) * 3] - ix, f[(IRIS[l] + it) * 3 + 1] - iy) }.average()
        var iris: DoubleArray? = null; var white: Double? = null
        fun rgb(k: Int) = doubleArrayOf(im.r(k) / 255.0, im.g(k) / 255.0, im.b(k) / 255.0)
        if (r >= 2.5) {
            val poly = DoubleArray(32) { if (it < 18) u[it] else d[(16 - it / 2) * 2 + it % 2] }
            val ring = ArrayList<DoubleArray>(); val hole = ArrayList<DoubleArray>(); val side = ArrayList<DoubleArray>()
            for (y in max(0, (min(u.filterIndexed { i, _ -> i % 2 == 1 }.min(), d.filterIndexed { i, _ -> i % 2 == 1 }.min()) - 2).toInt())..min(im.h - 1, (max(u.filterIndexed { i, _ -> i % 2 == 1 }.max(), d.filterIndexed { i, _ -> i % 2 == 1 }.max()) + 2).toInt()))
                for (x in max(0, (min(u.filterIndexed { i, _ -> i % 2 == 0 }.min(), d.filterIndexed { i, _ -> i % 2 == 0 }.min()) - 2).toInt())..min(im.w - 1, (max(u.filterIndexed { i, _ -> i % 2 == 0 }.max(), d.filterIndexed { i, _ -> i % 2 == 0 }.max()) + 2).toInt())) {
                    if (!inside(poly, x + .5, y + .5)) continue
                    val q = hypot(x + .5 - ix, y + .5 - iy) / r; val c = rgb(y * im.w + x)
                    if (q < .30) hole.add(c) else if (q > .45 && q < .92) ring.add(c) else if (q > 1.25) side.add(c)
                }
            val tint = doubleArrayOf(1.0, 1.0, 1.0)
            if (side.size >= 8) {                // che luce c'è lo dice il bianco lì accanto: sotto una lampadina un occhio grigio-verde sembra marrone
                val s = DoubleArray(side.size) { side[it].average() }; white = Fields.percentile(s, 70.0)
                val lim = Fields.percentile(s, 50.0); val k = side.indices.filter { s[it] >= lim }; val b = DoubleArray(3) { c -> Fields.median(DoubleArray(k.size) { side[k[it]][c] }) }
                for (c in 0..2) tint[c] = (b.average() / max(b[c], .02) * WHITE[c] / WHITE.average()).coerceIn(.75, 1.4).pow(.8)
            }
            if (ring.size >= 8) {
                val s = ring.map { it.average() }.toDoubleArray(); val a = Fields.percentile(s, 12.0); val b = Fields.percentile(s, 88.0)       // via i riflessi e l'ombra delle ciglia
                val k = ring.filter { it.average() > a && it.average() < b }
                if (k.size >= 5) {
                    // la pupilla è nera: quello che si vede lì è luce sulla lente o sulla cornea
                    val veil = DoubleArray(3) { c -> if (hole.size > 3) Fields.percentile(DoubleArray(hole.size) { hole[it][c] }, 10.0) else 0.0 }
                    if (veil.average() <= .35) { val grey = max((0..2).sumOf { veil[it] * tint[it] } / 3 - .035, 0.0); iris = DoubleArray(3) { c -> (Fields.median(DoubleArray(k.size) { k[it][c] }) * tint[c] - grey).coerceIn(.02, 1.0) } }           // tolta la tinta della lampada, quella luce è bianca
                }
            }
        }
        // il colore dei peli, non della pelle che si vede fra uno e l'altro
        val e = max(1, (r / 3).toInt()); val h = ArrayList<DoubleArray>()
        for (k in BROW[l]) {
            val x = f[k * 3].toInt(); val y = f[k * 3 + 1].toInt()
            if (x <= 0 || y <= 0 || x >= im.w - 1 || y >= im.h - 1) continue
            for (j in max(0, y - e)..min(im.h - 1, y + e)) for (i in max(0, x - e)..min(im.w - 1, x + e)) h.add(rgb(j * im.w + i))
        }
        val hair = if (h.isEmpty()) null else { val lim = Fields.percentile(DoubleArray(h.size) { h[it].average() }, 15.0); val k = h.filter { it.average() <= lim }; DoubleArray(3) { c -> k.sumOf { it[c] } / k.size } }
        return Tones(iris, white, hair)
    }

    /** La texture del bulbo, visto di fronte: fino a 0,30 l'iride, poi il bianco. Il colore è quello della foto, le fibre e le vene si disegnano. */
    fun ballSkin(color: DoubleArray, light: Double, seed: Long, S: Int = 1024): Pixels {
        val G = Random(seed)
        // righe a raggiera: griglia di numeri a caso, larga quanto il giro
        class Noise(val fx: Int, val fy: Int) {
            val a = FloatArray(fx * fy) { G.nextFloat() }
            fun at(t: Double, q: Double): Double {
                val x = t * fx; val y = q.coerceIn(0.0, 1.0) * (fy - 1); val i = x.toInt() % fx; val j = min(y.toInt(), fy - 2); val u = x - x.toInt(); val v = y - j; val k = (i + 1) % fx
                return (a[j * fx + i] * (1 - u) + a[j * fx + k] * u) * (1 - v) + (a[(j + 1) * fx + i] * (1 - u) + a[(j + 1) * fx + k] * u) * v
            }
        }
        val n1 = Noise(420, 7); val n2 = Noise(900, 12); val n3 = Noise(170, 5); val wave = Noise(38, 6)
        val veins = FloatArray(S * S)
        repeat(90) {
            val a = (if (G.nextBoolean()) 0.0 else PI) + G.nextGaussian() * .62; var d = a + PI + G.nextGaussian() * .25
            var x = .5 + .5 * cos(a); var y = .5 + .5 * sin(a); val sp = (.8 + 1.8 * G.nextDouble()) * S / 1536
            for (n in 0 until 70) {
                d += G.nextGaussian() * .20 + .05 * sin(a + PI - d)
                val xx = x + .0052 * cos(d); val yy = y + .0052 * sin(d); val ra = hypot(xx - .5, yy - .5)
                if (ra < .33 + .03 * G.nextDouble()) break
                stroke(veins, S, x * S, y * S, xx * S, yy * S, max(.7, sp * (1 - n / 95.0)), min(1.0, .30 + .7 * (ra - .30) / .2).toFloat())
                x = xx; y = yy
            }
        }
        val v1 = Fields.gauss(veins, S, S, .7f); val v2 = Fields.gauss(veins, S, S, 2.4f)
        val mean = color.average()
        var c = DoubleArray(3) { (mean + (color[it] - mean) * 1.35).coerceIn(.02, 1.0) }                     // i riflessi nella foto la sbiadiscono
        val top = c.max(); c = DoubleArray(3) { c[it] * min(1.0, .62 / top) }
        val warm = doubleArrayOf(1.35, 1.02, .62); val warmer = doubleArrayOf(.10, .05, .0)
        val sclera = doubleArrayOf(.86, .835, .80); val edge = doubleArrayOf(.03, -.035, -.045); val red = doubleArrayOf(.22, .72, .70)
        val o = IntArray(S * S); val lit = light.coerceIn(.62, 1.0)
        Fields.par(S) { j ->
            for (i in 0 until S) {
                val x = (i + .5) / S - .5; val y = (j + .5) / S - .5; val r = hypot(x, y); val q = r / .30
                val t = (atan2(y, x) / (2 * PI)).let { if (it < 0) it + 1 else it }.coerceIn(0.0, .9999999)
                val f = ((.5 * n1.at(t, q) + .3 * n2.at(t, q) + .2 * n3.at(t, q) - .5) * 2.6 + .5).coerceIn(0.0, 1.0); val on = wave.at(t, q)
                val k = smooth((.50 + .05 * (on - .5) - q) / .10)      // più calda attorno alla pupilla
                val dim = (1 - .72 * smooth((q - .80 - .05 * (on - .5)) / .20)) * (.45 + .55 * smooth((q - PUPIL) / .10))         // l'anello scuro
                val e = ((r - .30) / .20).coerceIn(0.0, 1.0); val lat = abs(cos(2 * PI * t)); val vein = (.65 * v1[j * S + i] + .6 * v2[j * S + i]).coerceIn(0.0, 1.0)
                val m = smooth((q - .965) / .075); val p = smooth((q - PUPIL * .93) / (PUPIL * .10)); var w = 255
                for (z in 0..2) {
                    var ir = c[z] * .30 + ((c[z] * 1.32 + .05).coerceIn(0.0, 1.0) - c[z] * .30) * f
                    ir = (ir * (1 - .55 * k) + (c[z] * warm[z] + warmer[z]).coerceIn(0.0, 1.0) * (.55 + .75 * f) * .55 * k) * dim
                    val sc = (sclera[z] * (1 - .10 * e) + edge[z] * e * lat) * (1 - .42 * vein * red[z])
                    w = (w shl 8) or ((((ir * (1 - m) + sc * m) * lit * p + .010 * (1 - p)).coerceIn(0.0, 1.0)) * 255 + .5).toInt()
                }
                o[j * S + i] = w
            }
        }
        return Pixels(S, S, o)
    }

    private fun stroke(a: FloatArray, S: Int, x0: Double, y0: Double, x1: Double, y1: Double, w: Double, k: Float) {
        val r = w / 2 + 1; val dx = x1 - x0; val dy = y1 - y0; val l = max(dx * dx + dy * dy, 1e-12)
        for (j in max(0, (min(y0, y1) - r).toInt())..min(S - 1, (max(y0, y1) + r).toInt())) for (i in max(0, (min(x0, x1) - r).toInt())..min(S - 1, (max(x0, x1) + r).toInt())) {
            val t = (((i + .5 - x0) * dx + (j + .5 - y0) * dy) / l).coerceIn(0.0, 1.0)
            val c = (w / 2 + .5 - hypot(i + .5 - x0 - t * dx, j + .5 - y0 - t * dy)).coerceIn(0.0, 1.0).toFloat() * k
            if (c > a[j * S + i]) a[j * S + i] = c
        }
    }
}
