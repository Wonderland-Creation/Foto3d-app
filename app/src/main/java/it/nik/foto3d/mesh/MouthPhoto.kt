package it.nik.foto3d.mesh

import it.nik.foto3d.mesh.MouthFit.ALL
import it.nik.foto3d.mesh.MouthFit.EDGE
import it.nik.foto3d.mesh.MouthFit.LINE
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sign

/** Quello che la foto dice della bocca: dov'è il contorno vero, di che colore sono labbra, denti e pelle. Stessi conti di server/bocca.py. */
internal object MouthPhoto {
    /** Un pezzo di foto in tre piani 0-1: il pixel (i, j) è il punto (x0 + i·step, y0 + j·step) della foto. */
    class Tile(val w: Int, val h: Int, val x0: Double, val y0: Double, val step: Double, val c: Array<FloatArray>)

    private fun cubic(t: Float, k: FloatArray) {           // stessi pesi di OpenCV (a = −0,75)
        val a = -.75f; val x = t + 1; val y = 1 - t
        k[0] = ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; k[1] = ((a + 2) * t - (a + 3)) * t * t + 1; k[2] = ((a + 2) * y - (a + 3)) * y * y + 1; k[3] = 1 - k[0] - k[1] - k[2]
    }

    fun tile(im: Pixels, x0: Double, y0: Double, step: Double, w: Int, h: Int): Tile {
        val o = Array(3) { FloatArray(w * h) }; val n = ceil(step - 1e-6).toInt().coerceIn(1, 8)
        Fields.par(h) { j ->
            val kx = FloatArray(4); val ky = FloatArray(4); val s = FloatArray(3)
            for (i in 0 until w) {
                s.fill(0f)
                for (b in 0 until n) for (a in 0 until n) {
                    val x = x0 + (i + (a + .5) / n - .5) * step; val y = y0 + (j + (b + .5) / n - .5) * step; val u = floor(x).toInt(); val v = floor(y).toInt()
                    cubic((x - u).toFloat(), kx); cubic((y - v).toFloat(), ky)
                    for (q in 0..3) { val r = (v - 1 + q).coerceIn(0, im.h - 1) * im.w; for (p in 0..3) { val e = im.argb[r + (u - 1 + p).coerceIn(0, im.w - 1)]; val z = kx[p] * ky[q]
                        s[0] += z * ((e shr 16) and 255); s[1] += z * ((e shr 8) and 255); s[2] += z * (e and 255) } }
                }
                for (q in 0..2) o[q][j * w + i] = (s[q] / (n * n) / 255f).coerceIn(0f, 1f)
            }
        }
        return Tile(w, h, x0, y0, step, o)
    }

    fun shape(p: FloatArray) = DoubleArray(p.size) { if (it % 3 == 0) p[it].toDouble() else -p[it].toDouble() }
    fun far(p: FloatArray, a: Int, b: Int) = hypot((p[a * 3] - p[b * 3]).toDouble(), (p[a * 3 + 1] - p[b * 3 + 1]).toDouble())

    /** La strada migliore attraverso [votes] (punti × spostamenti): vicini gli spostamenti dei vicini. */
    private fun follow(votes: Array<DoubleArray>, stiff: Double): IntArray {
        val n = votes.size; val m = votes[0].size; var s = votes[0].copyOf(); val from = Array(n) { IntArray(m) }
        for (i in 1 until n) {
            val t = DoubleArray(m)
            for (k in 0 until m) { var b = -1e300; for (j in 0 until m) { val v = s[j] - stiff * (k - j) * (k - j); if (v > b) { b = v; from[i][k] = j } }; t[k] = b + votes[i][k] }
            s = t
        }
        val o = IntArray(n); o[n - 1] = s.indices.maxByOrNull { s[it] }!!
        for (i in n - 1 downTo 1) o[i - 1] = from[i][o[i]]
        return o
    }

    /**
     * MediaPipe sbaglia il contorno delle labbra di qualche centesimo di bocca. Qui si appoggia a quello che si vede: il bordo del rosso dove il colore cambia
     * di più, la rima dov'è più scuro (bocca chiusa) o dove finisce il labbro (aperta). Dove non si vede niente restano i suoi punti.
     */
    fun refine(ph: EyeFaces.InPhoto, photo: Pixels): EyeFaces.InPhoto {
        val f = ph.px.copyOf(); val Wp = far(f, 61, 291); if (Wp < 45) return ph
        val R = EyeFaces.upright(shape(f)); val trust = ((R[8] - .5) / .3).coerceIn(0.0, 1.0); if (trust <= 0) return ph        // di profilo il contorno lontano è quello della guancia
        val S = 640; val k = S / (1.9 * Wp); val cx = ALL.sumOf { f[it * 3].toDouble() } / ALL.size; val cy = ALL.sumOf { f[it * 3 + 1].toDouble() } / ALL.size
        val im = tile(photo, cx - S / 2 / k, cy - S / 2 / k, 1 / k, S, S); val W = Wp * k
        val soft = Array(2) { Fields.gauss(im.c[it], S, S, max(1.2, .010 * W).toFloat()) }
        // quanto è rosso, senza la luce: il rapporto fra rosso e verde è lo stesso al sole e all'ombra, più alto sulle labbra che su pelle, peli e denti
        val red = FloatArray(S * S) { ln((toLight(soft[0][it]) + .012f) / (toLight(soft[1][it]) + .012f)) }
        val p = DoubleArray(f.size / 3 * 2) { if (it % 2 == 0) (f[it / 2 * 3] - cx) * k + S / 2 else (f[it / 2 * 3 + 1] - cy) * k + S / 2 }
        fun pts(t: IntArray) = DoubleArray(t.size * 2) { p[t[it / 2] * 2 + it % 2] }
        val mx = ALL.sumOf { p[it * 2] } / ALL.size; val my = ALL.sumOf { p[it * 2 + 1] } / ALL.size
        val open = (3..7).maxOf { hypot(p[LINE[0][it] * 2] - p[LINE[1][it] * 2], p[LINE[0][it] * 2 + 1] - p[LINE[1][it] * 2 + 1]) } / W >= MouthFit.SHUT
        val nu = 61; val ns = 29; val u = FloatArray(nu) { it / (nu - 1f) }; val shift = DoubleArray(ns) { (it - 14) * .0050 * W }
        fun read(a: FloatArray, x: Double, y: Double) = Fields.at(a, S, S, x, y).toDouble()
        /** La curva per i punti [q] e la sua normale; [out] = girata verso fuori. */
        fun line(q: DoubleArray, out: Boolean): Pair<DoubleArray, DoubleArray> {
            val c = MouthFit.curve(q, u); val n = DoubleArray(nu * 2); var s = 0.0
            for (i in 0 until nu) { val a = max(i - 1, 0); val b = min(i + 1, nu - 1); val dx = (c[b * 2] - c[a * 2]) / (b - a); val dy = (c[b * 2 + 1] - c[a * 2 + 1]) / (b - a); val l = max(hypot(dx, dy), 1e-9)
                n[i * 2] = dy / l; n[i * 2 + 1] = -dx / l; s += (c[i * 2] - mx) * n[i * 2] + (c[i * 2 + 1] - my) * n[i * 2 + 1] }
            if (out && s < 0) for (i in n.indices) n[i] = -n[i]
            return c to n
        }
        /** Quanto è più rosso appena dentro che appena fuori, per ogni punto e ogni spostamento. */
        fun jump(c: DoubleArray, n: DoubleArray, many: Int) = Array(nu) { i -> DoubleArray(ns) { s -> var v = 0.0
            for (a in 1..many) for (g in intArrayOf(-1, 1)) { val d = shift[s] + g * a * .008 * W; v -= g * read(red, c[i * 2] + n[i * 2] * d, c[i * 2 + 1] + n[i * 2 + 1] * d) }
            v / many } }
        fun flat(v: Array<DoubleArray>) = DoubleArray(nu * ns) { v[it / ns][it % ns] }
        val move = HashMap<Int, DoubleArray>()
        fun apply(t: IntArray, q: DoubleArray, c: DoubleArray, n: DoubleArray, votes: Array<DoubleArray>, stiff: Double): Map<Int, DoubleArray> {
            for (i in 0 until nu) { val corner = .06 * (1 - min(i, nu - 1 - i) / 8.0).coerceIn(0.0, 1.0); for (s in 0 until ns) votes[i][s] -= (.008 + corner) * (s - 14) * (s - 14) }     // agli angoli si va piano
            val o = follow(votes, stiff); val d = Fields.gauss1(DoubleArray(nu) { shift[o[it]] }, 1.6f, false)
            return (1..9).associate { j -> val i = (0 until nu).minByOrNull { hypot(c[it * 2] - q[j * 2], c[it * 2 + 1] - q[j * 2 + 1]) }!!; t[j] to doubleArrayOf(d[i] * trust * n[i * 2], d[i] * trust * n[i * 2 + 1]) }
        }
        fun norm(v: Array<DoubleArray>, s: Double): Array<DoubleArray> { val m = max(Fields.percentile(flat(v).also { a -> if (s < 0) for (i in a.indices) a[i] = -a[i] }, 92.0), .05); for (r in v) for (i in r.indices) r[i] *= s * 3 / m; return v }
        for (t in EDGE) { val q = pts(t); val (c, n) = line(q, true); move.putAll(apply(t, q, c, n, norm(jump(c, n, 6), 1.0), .30)) }
        if (open) for (t in LINE) { val q = pts(t); val (c, n) = line(q, true); move.putAll(apply(t, q, c, n, norm(jump(c, n, 4), -1.0), .45)) }        // verso fuori c'è il labbro
        else {
            val a = pts(LINE[0]); val b = pts(LINE[1]); val q = DoubleArray(a.size) { (a[it] + b[it]) / 2 }; val (c, n) = line(q, false)
            val gray = Fields.gauss(FloatArray(S * S) { 255 * (.299f * im.c[0][it] + .587f * im.c[1][it] + .114f * im.c[2][it]) }, S, S, max(1.0, .006 * W).toFloat())
            val v = Array(nu) { i -> val r = DoubleArray(ns) { s -> read(gray, c[i * 2] + n[i * 2] * shift[s], c[i * 2 + 1] + n[i * 2 + 1] * shift[s]) }; val m = Fields.median(r); DoubleArray(ns) { r[it] - m } }
            val m = max(-Fields.percentile(flat(v), 4.0), 4.0); for (r in v) for (i in r.indices) r[i] *= -3 / m
            val mu = apply(LINE[0], q, c, n, v, .30)
            for (j in 0..10) for ((t, o) in listOf(LINE[0] to a, LINE[1] to b)) { val d = mu[LINE[0][j]]; move[t[j]] = DoubleArray(2) { q[j * 2 + it] + (d?.get(it) ?: 0.0) - o[j * 2 + it] } }
        }
        // il bordo resta sempre fuori dalla rima, anche vicino agli angoli dove le due linee si confondono
        val zero = DoubleArray(2)
        for (l in 0..1) for (j in 1..9) {
            val a = EDGE[l][j]; val b = LINE[l][j]; val ma = move[a] ?: zero; val mb = move[b] ?: zero
            val gx = p[a * 2] - p[b * 2]; val gy = p[a * 2 + 1] - p[b * 2 + 1]; val g = hypot(gx, gy); val nx = p[b * 2] + mb[0]; val ny = p[b * 2 + 1] + mb[1]
            if (g > 1e-6 && ((p[a * 2] + ma[0] - nx) * gx + (p[a * 2 + 1] + ma[1] - ny) * gy) / g < .45 * g) move[a] = doubleArrayOf(nx + gx * .45 - p[a * 2], ny + gy * .45 - p[a * 2 + 1])
        }
        val flat = ph.flat.copyOf()
        for ((x, d) in move) { val dx = d[0] / k; val dy = d[1] / k; f[x * 3] += dx.toFloat(); f[x * 3 + 1] += dy.toFloat(); for (r in 0..2) flat[x * 3 + r] += R[r * 3] * dx - R[r * 3 + 1] * dy }
        return EyeFaces.InPhoto(flat, f)
    }

    /** Scala, rotazione e spostamento nel piano. */
    class Plane(val s: Double, val c: Double, val n: Double, val tx: Double, val ty: Double)

    /**
     * I punti della foto [q] portati sul modello, dove quelli trovati sono [p]: la bocca del motore è sbavata, quindi il posto lo dicono tutti i punti attorno
     * e la forma è quella della foto. null se non si riesce.
     */
    fun onModel(p: DoubleArray, q: DoubleArray): Pair<DoubleArray, Plane>? {
        val cx = ALL.sumOf { q[it * 3] } / ALL.size; val cy = ALL.sumOf { q[it * 3 + 1] } / ALL.size; val W = hypot(q[61 * 3] - q[291 * 3], q[61 * 3 + 1] - q[291 * 3 + 1])
        val near = (0 until 468).filter { hypot(q[it * 3] - cx, q[it * 3 + 1] - cy) < 1.5 * W && p[it * 3].isFinite() && p[it * 3 + 1].isFinite() }
        if (near.size < 40) return null
        var use = near; var o = Plane(1.0, 1.0, 0.0, 0.0, 0.0)
        repeat(4) {
            val m = DoubleArray(4); for (k in use) for (c in 0..1) { m[c] += q[k * 3 + c] / use.size; m[2 + c] += p[k * 3 + c] / use.size }
            var a = 0.0; var b = 0.0; var v = 0.0
            for (k in use) { val x = q[k * 3] - m[0]; val y = q[k * 3 + 1] - m[1]; val u = p[k * 3] - m[2]; val w = p[k * 3 + 1] - m[3]; a += x * u + y * w; b += x * w - y * u; v += x * x + y * y }
            val s = hypot(a, b) / v; val c = a / v / s; val n = b / v / s
            o = Plane(s, c, n, m[2] - s * (c * m[0] - n * m[1]), m[3] - s * (n * m[0] + c * m[1]))
            val e = near.map { k -> hypot(s * (c * q[k * 3] - n * q[k * 3 + 1]) + o.tx - p[k * 3], s * (n * q[k * 3] + c * q[k * 3 + 1]) + o.ty - p[k * 3 + 1]) }
            val lim = Fields.percentile(e.toDoubleArray(), 90.0); use = near.filterIndexed { i, _ -> e[i] <= lim }
        }
        if (abs(o.c) !in .2..1.001) return null
        val r = DoubleArray(q.size) { val k = it / 3 * 3; when (it % 3) { 0 -> o.s * (o.c * q[k] - o.n * q[k + 1]) + o.tx; 1 -> o.s * (o.n * q[k] + o.c * q[k + 1]) + o.ty; else -> o.s * q[k + 2] } }
        val dz = Fields.median(near.map { p[it * 3 + 2] - r[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray()); if (dz.isNaN()) return null
        for (k in 2 until r.size step 3) r[k] += dz
        return r to o
    }

    /** Il colore dei denti (luce), quanta parte dell'apertura riempiono, dove finiscono quelli di sopra e dove cominciano (0 rima di sopra, 1 di sotto). */
    class Teeth(val tone: DoubleArray?, val full: Double, val cut: Double?, val top: Double?)

    fun teeth(f: FloatArray, im: Pixels): Teeth {
        val poly = DoubleArray(40); for (i in 0..10) for (c in 0..1) poly[i * 2 + c] = f[LINE[0][i] * 3 + c].toDouble(); for (i in 0..8) for (c in 0..1) poly[22 + i * 2 + c] = f[LINE[1][9 - i] * 3 + c].toDouble()
        val none = Teeth(null, 0.0, null, null)
        val x0 = max(0, floor((0 until 20).minOf { poly[it * 2] }).toInt()); val y0 = max(0, floor((0 until 20).minOf { poly[it * 2 + 1] }).toInt())
        val x1 = min(im.w, ceil((0 until 20).maxOf { poly[it * 2] }).toInt() + 1); val y1 = min(im.h, ceil((0 until 20).maxOf { poly[it * 2 + 1] }).toInt() + 1); val w = x1 - x0; val h = y1 - y0
        if (h < 4 || w < 10) return none
        fun rgb(k: Int) = DoubleArray(3) { ((im.argb[k] shr (16 - 8 * it)) and 255) / 255.0 }
        val inside = BooleanArray(w * h) { EyeParts.inside(poly, x0 + it % w + 0.0, y0 + it / w + 0.0) }; val area = inside.count { it }; if (area < 30) return none
        val lips = listOf(37, 267, 84, 314, 17, 0).mapNotNull { k -> val x = f[k * 3].toInt(); val y = f[k * 3 + 1].toInt(); if (x in 0 until im.w && y in 0 until im.h) rgb(y * im.w + x) else null }
        if (lips.isEmpty()) return none
        val lip = DoubleArray(3) { c -> Fields.median(DoubleArray(lips.size) { lips[it][c] }) }; val ls = (lip.max() - lip.min()) / max(lip.max(), .02)
        val lum = DoubleArray(w * h); val on = BooleanArray(w * h)
        for (k in on.indices) if (inside[k]) { val c = rgb((y0 + k / w) * im.w + x0 + k % w); lum[k] = c.average(); on[k] = lum[k] > max(.30, .85 * lip.average()) && (c.max() - c.min()) / max(c.max(), .02) < max(.14, .72 * ls) }
        val many = on.count { it }; if (many < .06 * area) return Teeth(null, many.toDouble() / area, null, null)
        // fin dove arrivano i denti di sopra, al centro
        val cut = ArrayList<Double>(); val top = ArrayList<Double>(); val a = f[78 * 3].toDouble(); val b = f[308 * 3].toDouble()
        for (i in 0 until 15) {
            val x = (a + (b - a) * (.36 + .28 * i / 14) - x0).toInt().coerceIn(0, w - 1); val r = (0 until h).filter { inside[it * w + x] }; val k = (0 until h).filter { on[it * w + x] }
            if (r.size > 3 && k.isNotEmpty()) {           // la prima fila chiara: sotto a un buio ci sono quelli di sotto
                val q = (0 until k.size - 1).firstOrNull { k[it + 1] - k[it] > max(2.0, .08 * r.size) }
                top.add((k[0] - r[0]).toDouble() / r.size); cut.add((k[q ?: (k.size - 1)] + 1.0 - r[0]) / r.size)
            }
        }
        var c = if (cut.size >= 5) Fields.median(cut.toDoubleArray()) else null; var t = if (top.size >= 5) Fields.median(top.toDoubleArray()) else null
        if (t == null || t > .40) { c = 0.0; t = null }             // sotto alla rima c'è buio: quelli chiari più in basso sono i denti di sotto, e quelli di sopra non si vedono
        val lim = Fields.percentile(on.indices.filter { on[it] }.map { lum[it] }.toDoubleArray(), 45.0)
        val good = on.indices.filter { on[it] && lum[it] >= lim }.map { rgb((y0 + it / w) * im.w + x0 + it % w) }
        return Teeth(DoubleArray(3) { q -> toLight(Fields.median(DoubleArray(good.size) { good[it][q] }).toFloat()).toDouble() }, many.toDouble() / area, c, t)
    }

    private val HIGH = intArrayOf(151, 9, 108, 337, 6, 197, 195, 118, 347, 101, 330, 50, 280)       // fronte, naso e zigomi: quello che copre la bocca non ci arriva

    const val HIDDEN = -.13; const val PLAIN = .15

    /** Il rapporto fra rosso e verde (logaritmo) nel quadrato di [r] pixel attorno a un punto della foto. */
    fun red(im: Pixels, x: Float, y: Float, r: Int): Double? {
        val cx = x.toInt(); val cy = y.toInt(); if (cx !in r until im.w - r || cy !in r until im.h - r) return null; var a = 0f; var b = 0f; var n = 0
        for (j in cy - r..cy + r) for (i in cx - r..cx + r) { val c = im.argb[j * im.w + i]; a += toLight(((c shr 16) and 255) / 255f); b += toLight(((c shr 8) and 255) / 255f); n++ }
        return ln((a / n + .012) / (b / n + .012))
    }

    /**
     * Quanto le labbra nella foto sono più rosse della pelle. Misurato il 29/12/2026: da −0,05 (controsole) a +0,53 su cinque bocche vere, −0,22 su un mazzo di
     * fiori. Sotto [HIDDEN] al posto della bocca c'è altro (fiori, una mascherina, un bicchiere); sopra [PLAIN] le labbra si vedono di sicuro. In mezzo può
     * esserci una mano, che ha il colore della pelle: quella la dice quanto sporge.
     */
    fun redder(f: FloatArray, im: Pixels): Double {
        val r = max(1, (far(f, 61, 291) * .02).toInt()); val lips = ArrayList<Double>(); val skin = HIGH.toList().mapNotNull { red(im, f[it * 3], f[it * 3 + 1], r) }
        for (l in 0..1) for (j in 2..8) for (t in floatArrayOf(.3f, .5f, .7f)) { val a = EDGE[l][j]; val b = LINE[l][j]; red(im, f[a * 3] * (1 - t) + f[b * 3] * t, f[a * 3 + 1] * (1 - t) + f[b * 3 + 1] * t, r)?.let { lips.add(it) } }
        return if (lips.size > 20 && skin.size > 5) Fields.median(lips.toDoubleArray()) - Fields.median(skin.toDoubleArray()) else 0.0
    }

    val SKIN = intArrayOf(50, 280, 205, 425, 101, 330, 118, 347, 36, 266, 117, 346, 4, 5, 195, 45, 275)      // guance e naso: dove la barba non cresce

    /** Di quanto cambia, colore per colore (logaritmo), la pelle dalla foto al modello. [w] = vertici girati, [tri] = i triangoli lì davanti. null se non si vede. */
    fun skinChange(b: Body, w: FloatArray, tri: IntArray, p: DoubleArray, f: FloatArray, im: Pixels): DoubleArray? {
        val r = max(2, (far(f, 61, 291) * .04).toInt()); val side = EyeFaces.upright(shape(f))[2]
        val zm = Fields.median(SKIN.map { p[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray()); val back = zm - .5 * abs(p[454 * 3] - p[234 * 3])
        fun mid(t: Int, c: Int) = (w[b.f[t * 3] * 3 + c] + w[b.f[t * 3 + 1] * 3 + c] + w[b.f[t * 3 + 2] * 3 + c]) / 3
        val q = tri.filter { mid(it, 2) > back }.toIntArray(); if (q.size < 50) return null
        val m = FloatArray(q.size * 3) { mid(q[it / 3], it % 3) }; val d = ArrayList<DoubleArray>()
        for (x in SKIN) {
            if (!EyeFaces.finite(p, x) || (side * sign(p[x * 3] - p[4 * 3]) < -.55 && x != 4 && x != 5 && x != 195)) continue       // di fianco, nella foto quella guancia non si vede
            val cx = f[x * 3].toInt(); val cy = f[x * 3 + 1].toInt(); val px = ArrayList<Int>()
            for (j in max(0, cy - r)..min(im.h - 1, cy + r)) for (i in max(0, cx - r)..min(im.w - 1, cx + r)) px.add(im.argb[j * im.w + i])
            if (px.size < 9) continue
            val e = DoubleArray(q.size) { i -> val a = m[i * 3] - p[x * 3]; val c = m[i * 3 + 1] - p[x * 3 + 1]; val z = m[i * 3 + 2] - p[x * 3 + 2]; a * a + c * c + z * z }
            val lim = e.sortedArray()[min(23, e.size - 1)]; val near = q.indices.filter { e[it] <= lim }
            d.add(DoubleArray(3) { c ->
                val a = Fields.median(DoubleArray(near.size) { i -> val t = q[near[i]]; (b.col[b.f[t * 3] * 3 + c] + b.col[b.f[t * 3 + 1] * 3 + c] + b.col[b.f[t * 3 + 2] * 3 + c]) / 3.0 })
                val g = Fields.median(DoubleArray(px.size) { ((px[it] shr (16 - 8 * c)) and 255) / 255.0 })
                ln(max(toLight(a.toFloat()), 2e-3f)) - ln(max(toLight(g.toFloat()), 2e-3f)).toDouble() })
        }
        return if (d.size < 5) null else DoubleArray(3) { c -> Fields.median(DoubleArray(d.size) { d[it][c] }) }
    }

    /**
     * Dove cade nella foto ogni punto della bocca (o del naso) posata [P] (testa raddrizzata). Il modello non ha la profondità della foto, quindi il posto si corregge coi
     * punti del viso che si conoscono in tutti e due.
     */
    class Lens(val look: DoubleArray, private val cx: Double, private val cy: Double, private val W: Double, private val fix: Array<FloatArray>, private val plain: (Double, Double, Double, Int) -> Double) {
        fun x(X: Double, Y: Double, Z: Double) = at(X, Y, Z, 0)
        fun y(X: Double, Y: Double, Z: Double) = at(X, Y, Z, 1)
        private fun at(X: Double, Y: Double, Z: Double, c: Int) = plain(X, Y, Z, c) + Fields.at(fix[c], N, N, ((X - cx) / W + 1.1) / 2.2 * (N - 1), ((Y - cy) / W + 1.1) / 2.2 * (N - 1))
        companion object { const val N = 48 }
    }

    fun lens(ph: EyeFaces.InPhoto, m: Plane, qm: DoubleArray, P: DoubleArray, nor: FloatArray, W: Double): Lens? {
        val R = EyeFaces.upright(shape(ph.px)); val cx = ALL.sumOf { qm[it * 3] } / ALL.size; val cy = ALL.sumOf { qm[it * 3 + 1] } / ALL.size
        return lens(ph.px, qm, P, nor, W, cx, cy, 1.05, .35 * hypot(ph.flat[61 * 3] - ph.flat[291 * 3], ph.flat[61 * 3 + 1] - ph.flat[291 * 3 + 1]), doubleArrayOf(R[2], R[5], R[8])) { X, Y, Z, c ->
            val a = X - m.tx; val b = Y - m.ty; val u = (m.c * a + m.n * b) / m.s; val v = (-m.n * a + m.c * b) / m.s; val z = Z / m.s
            if (c == 0) u * R[0] + v * R[3] + z * R[6] else -(u * R[1] + v * R[4] + z * R[7])
        }
    }

    /** [plain] = dove cadrebbe un punto senza correzioni; [reach] = fin dove si guardano i punti noti, [lim] = quanto possono mancare in pixel; [look] = verso la macchina. */
    fun lens(f: FloatArray, qm: DoubleArray, P: DoubleArray, nor: FloatArray, W: Double, cx: Double, cy: Double, reach: Double, lim: Double, look: DoubleArray, plain: (Double, Double, Double, Int) -> Double): Lens? {
        val X = ArrayList<DoubleArray>()        // x, y, quanto manca in x e in y
        for (k in 0 until 468) {
            val x = qm[k * 3]; val y = qm[k * 3 + 1]; if (!(hypot(x - cx, y - cy) < reach * W)) continue
            var d = 1e30; var z = 0.0           // la quota di ogni punto noto è quella della bocca posata lì accanto
            for (i in 0 until P.size / 3) if (nor[i * 3 + 2] > .05f) { val a = P[i * 3] - x; val b = P[i * 3 + 1] - y; val e = a * a + b * b; if (e < d) { d = e; z = P[i * 3 + 2] } }
            if (d < (.04 * W) * (.04 * W)) X.add(doubleArrayOf(x, y, f[k * 3] - plain(x, y, z, 0), f[k * 3 + 1] - plain(x, y, z, 1)))
        }
        if (X.size < 25) return null
        val ax = Fields.median(DoubleArray(X.size) { X[it][2] }); val ay = Fields.median(DoubleArray(X.size) { X[it][3] })
        val g = X.filter { hypot(it[2] - ax, it[3] - ay) < lim }; val n = g.size
        if (n < 12) return null
        // lamina sottile (thin plate) con un filo di levigatura
        fun u(a: Double, b: Double): Double { val r2 = a * a + b * b; return if (r2 < 1e-18) 0.0 else .5 * r2 * ln(r2) }
        val px = DoubleArray(n) { (g[it][0] - cx) / W }; val py = DoubleArray(n) { (g[it][1] - cy) / W }
        val fix = Array(2) { c ->
            val A = Array(n + 3) { i -> DoubleArray(n + 3) { j -> if (i < n && j < n) u(px[i] - px[j], py[i] - py[j]) + (if (i == j) .02 else 0.0) else if (i >= n && j >= n) 0.0 else { val q = min(i, j); when (max(i, j) - n) { 0 -> 1.0; 1 -> px[q]; else -> py[q] } } } }
            val w = Fields.solve(A, DoubleArray(n + 3) { if (it < n) g[it][2 + c] else 0.0 }); val N = Lens.N
            FloatArray(N * N) { val x = -1.1 + 2.2 * (it % N) / (N - 1); val y = -1.1 + 2.2 * (it / N) / (N - 1); var v = w[n] + w[n + 1] * x + w[n + 2] * y; for (i in 0 until n) v += w[i] * u(x - px[i], y - py[i]); v.toFloat() }
        }
        return Lens(look, cx, cy, W, fix, plain)
    }

    /** I colori della foto (luce) sui pixel [on] di una texture [w]×[h], e se cadono dentro. */
    class Shot(val c: Array<FloatArray>, val ok: BooleanArray)

    /** [at] = dove cade nella foto un pixel della texture (x, y); [dens] = pixel della foto per pixel della texture. */
    fun read(photo: Pixels, on: BooleanArray, w: Int, h: Int, dens: Double, at: (Int, Int) -> Double): Shot? {
        val nn = w * h; val u = FloatArray(nn) { -1e6f }; val v = FloatArray(nn) { -1e6f }; Fields.par(h) { j -> for (k in j * w until (j + 1) * w) if (on[k]) { u[k] = at(k, 0).toFloat(); v[k] = at(k, 1).toFloat() } }
        var x0 = 1e9f; var x1 = -1e9f; var y0 = 1e9f; var y1 = -1e9f; for (k in 0 until nn) if (on[k]) { x0 = min(x0, u[k]); x1 = max(x1, u[k]); y0 = min(y0, v[k]); y1 = max(y1, v[k]) }
        val i0 = max(0, floor(x0).toInt() - 4); val j0 = max(0, floor(y0).toInt() - 4); val i1 = min(photo.w, ceil(x1).toInt() + 5); val j1 = min(photo.h, ceil(y1).toInt() + 5); if (i1 - i0 < 16 || j1 - j0 < 12) return null
        // con la foto molto più fitta della texture si legge già media; ogni pixel del pezzo vale [q] pixel della foto
        val q = max(1.0, dens / 1.6); val t = tile(photo, i0.toDouble(), j0.toDouble(), q, max(2, ((i1 - i0) / q).toInt()), max(2, ((j1 - j0) / q).toInt())); val lin = Array(3) { c -> FloatArray(t.c[c].size) { toLight(t.c[c][it].coerceIn(0f, 1f)) } }
        val o = Array(3) { FloatArray(nn) }; Fields.par(h) { j -> for (k in j * w until (j + 1) * w) if (on[k]) for (c in 0..2) o[c][k] = Fields.at(lin[c], t.w, t.h, (u[k] - t.x0) / q, (v[k] - t.y0) / q) }
        return Shot(o, BooleanArray(nn) { on[it] && u[it] > i0 + 1 && v[it] > j0 + 1 && u[it] < i1 - 2 && v[it] < j1 - 2 })
    }
}
