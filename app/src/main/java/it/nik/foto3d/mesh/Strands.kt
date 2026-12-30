package it.nik.foto3d.mesh

import java.util.Random
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Capelli, barba e baffi a ciocche sul modello a colori: tre pezzi sopra alla massa del motore, che resta (taglio e volume sono i suoi). La testa si guarda da sette lati; dove
 * sono i capelli lo dice la rete di MediaPipe, la barba è dove il colore del viso non è pelle; il verso si legge nelle righe del colore e del rilievo, e dove non se ne vedono
 * vale quello di natura. Se la barba c'è davvero lo dice la foto. Sul PC lo stesso lavoro lo fa server/peli.py: chi cambia una misura qui la cambia anche là.
 * Misure in larghezze di viso (W), da zygion a zygion.
 */
internal object Strands {
    private const val S = 720; private const val SIDE = 3.2
    private val TURNS = arrayOf(0 to 0, 60 to 0, 120 to 0, 180 to 0, -120 to 0, -60 to 0, 180 to 70)
    private const val SHAVED = 2.0          // quanto mento e baffi sono più ruvidi delle guance: sotto, nella foto non c'è barba
    private const val LOCK = .017; private const val LOCK_MM = .85          // le ciocche da stampare: larghezza sulla testa, e mai sotto a due passate di ugello
    private const val COVER = 1.7                                       // quante volte si copre la pelle: di più, e fra una ciocca e l'altra non resta il solco
    private const val HAIR = .011; private const val HAIR_MM = .60          // quelle della barba
    private val LIPS = intArrayOf(61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
    private val CHEEKS = intArrayOf(50, 280, 101, 330, 118, 347, 151, 9, 108, 337)
    private val JAW = intArrayOf(234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454)
    private val CHIN = intArrayOf(199, 208, 428, 200, 18, 83, 313, 175, 171, 396, 140, 369, 170, 395, 169, 394, 135, 364, 210, 430, 214, 434, 138, 367, 201, 421)
    private val LIP = intArrayOf(164, 167, 393, 165, 391, 92, 322, 186, 410)
    private fun sm(x: Double) = Fields.smooth(x)

    /** I 468 punti di un viso medio e quelli in più ([extra], nel suo sistema) portati sul viso [p]. */
    private fun laid(head: FaceMold, p: DoubleArray, extra: DoubleArray): DoubleArray {
        val a = DoubleArray(1404 + extra.size) { if (it < 1404) head.mean[it].toDouble() else extra[it - 1404] }; val b = DoubleArray(1404) { Double.NaN }
        for (k in head.firm) for (c in 0..2) b[k * 3 + c] = p[k * 3 + c]
        return EyeFaces.fit(a, b, 1)
    }
    fun place(head: FaceMold, p: DoubleArray, extra: DoubleArray) = laid(head, p, extra).copyOfRange(1404, 1404 + extra.size)
    /** I 468 punti, coi mancanti messi dove li vuole un viso medio. Null se se ne vedono troppo pochi. */
    fun whole(head: FaceMold, p: DoubleArray): DoubleArray? {
        if (head.firm.count { EyeFaces.finite(p, it) } < 200) return null
        val q = laid(head, p, DoubleArray(0)); return DoubleArray(1404) { val k = it / 3; if (EyeFaces.finite(p, k)) p[it] else q[it] }
    }

    /** La testa da un lato, su una griglia con la Y in su: quota, quanto guarda di qui, colore (luce), quanto è capelli. */
    private class Look(val Q: DoubleArray, val x0: Double, val y0: Double, val step: Double) {
        lateinit var z: FloatArray; lateinit var full: BooleanArray; lateinit var nz: FloatArray; lateinit var hair: FloatArray; lateinit var mine: BooleanArray; lateinit var skull: BooleanArray; lateinit var im: IntArray
        fun slope(): Array<FloatArray> { val s = Fields.gauss(z, S, S, 1.5f); val gx = FloatArray(S * S); val gy = FloatArray(S * S); val k = (.5 / step).toFloat()
            Fields.par(S) { j -> for (i in 0 until S) { val q = j * S + i; gx[q] = (s[j * S + min(i + 1, S - 1)] - s[j * S + max(i - 1, 0)]) * k; gy[q] = (s[min(j + 1, S - 1) * S + i] - s[max(j - 1, 0) * S + i]) * k } }; return arrayOf(gx, gy) }
        fun px(x: Double, y: Double, z1: Double) = (((Q[0] * x + Q[1] * y + Q[2] * z1) - x0) / step + .5).let { floor(it).toInt() }
        fun py(x: Double, y: Double, z1: Double) = (((Q[3] * x + Q[4] * y + Q[5] * z1) - y0) / step + .5).let { floor(it).toInt() }
        fun pz(x: Double, y: Double, z1: Double) = Q[6] * x + Q[7] * y + Q[8] * z1
        /** Un punto (in passi di griglia, e quota) nella testa raddrizzata. */
        fun head(i: Double, j: Double, h: Double, o: DoubleArray) { val a = x0 + i * step; val b = y0 + j * step; for (c in 0..2) o[c] = Q[c] * a + Q[3 + c] * b + Q[6 + c] * h }
        fun light(blur: Float): Array<FloatArray> = Array(3) { c -> val s = 16 - 8 * c; val g = Fields.gauss(FloatArray(S * S) { ((im[it] shr s) and 255) / 255f }, S, S, blur); FloatArray(S * S) { toLight(g[it].coerceIn(0f, 1f)) } }
    }

    private fun spin(side: Int, up: Int): DoubleArray { val a = Math.toRadians(side.toDouble()); val b = Math.toRadians(up.toDouble()); val A = doubleArrayOf(cos(a), 0.0, -sin(a), 0.0, 1.0, 0.0, sin(a), 0.0, cos(a))
        val B = doubleArrayOf(1.0, 0.0, 0.0, 0.0, cos(b), -sin(b), 0.0, sin(b), cos(b)); return DoubleArray(9) { val r = it / 3; val c = it % 3; B[r * 3] * A[c] + B[r * 3 + 1] * A[3 + c] + B[r * 3 + 2] * A[6 + c] } }

    /** 0 dove il colore non è di capelli: il rosso di un cappello, il verde, il blu. */
    fun natural(r0: Float, g0: Float, b0: Float): Double { val r = r0 + .01; val g = g0 + .01; val b = b0 + .01; return sm((6.5 - r / g) / 1.5) * sm((1.45 - g / r) / .25) * sm((1.6 - b / r) / .25) }

    /** Quanto un colore è lontano da quello della pelle: più scuro, più grigio, più chiaro. Un'ombra è più scura ma della stessa tinta, e conta meno. */
    private fun odd(r: Double, g: Double, b: Double, skin: DoubleArray): Double {
        val l = DoubleArray(3) { ln(doubleArrayOf(r, g, b)[it] + .02) }; val p = DoubleArray(3) { ln(skin[it] + .02) }; val d = (l[0] - p[0]) * .3 + (l[1] - p[1]) * .55 + (l[2] - p[2]) * .15; val t = (l[0] - l[2]) - (p[0] - p[2])
        return sqrt((t / .42).pow(2) + (min(d + .30, 0.0) / .55).pow(2) + (max(d - .20, 0.0) / .40).pow(2))
    }

    /** Quanto mento e labbro di sopra sono più ruvidi delle guance nella foto: 1 = rasati, 3 corta, 6 folta. Il colore non basta: i motori fanno grigio anche un mento rasato. */
    fun rough(px: FloatArray, im: Pixels): DoubleArray? {
        val n = 640; val k = 400 / max(hypot((px[454 * 3] - px[234 * 3]).toDouble(), (px[454 * 3 + 1] - px[234 * 3 + 1]).toDouble()), 1.0); if (k > 5) return null
        val ox = px[6] - n / 2 / k; val oy = px[7] - n / 2 / k; val q = im.zoom(ox, oy, n / k, n)
        val l = FloatArray(n * n) { ln(toLight(q.r(it) / 255f) * .3f + toLight(q.g(it) / 255f) * .55f + toLight(q.b(it) / 255f) * .15f + .02f) }
        val a = Fields.gauss(l, n, n, 1.2f); val b = Fields.gauss(l, n, n, 4f); val e = Fields.gauss(FloatArray(n * n) { (a[it] - b[it]) * (a[it] - b[it]) }, n, n, 7f)
        fun mid(x: IntArray) = Fields.median(DoubleArray(x.size) { val i = ((px[x[it] * 3] - ox) * k).toInt().coerceIn(0, n - 1); val j = ((px[x[it] * 3 + 1] - oy) * k).toInt().coerceIn(0, n - 1); sqrt(e[j * n + i].toDouble()) })
        val g = max(mid(CHEEKS), .02); return doubleArrayOf(mid(CHIN) / g, mid(LIP) / g)
    }

    /** La testa vista dai lati, coi capelli riconosciuti. [find] = quanto ogni pixel è capelli (0-1), o null se la rete non c'è. */
    class Head(b: Body, w: FloatArray, p0: DoubleArray, find: (Pixels) -> FloatArray?, val photo: DoubleArray?) {
        val p = p0; val W = sqrt((0..2).sumOf { (p[454 * 3 + it] - p[234 * 3 + it]).pow(2) }); private val ear = DoubleArray(3) { (p[234 * 3 + it] + p[454 * 3 + it]) / 2 }
        private val c = doubleArrayOf(ear[0], ear[1] - .10 * W, ear[2] - .30 * W); private val looks = ArrayList<Look>(); val skin: DoubleArray; val ready: Boolean

        init {
            val step = SIDE * W / S; val turned = Body(w, b.f, b.col, b.nor, b.from); var found = true
            for ((a, u) in TURNS) {
                val Q = spin(a, u); val cx = Q[0] * c[0] + Q[1] * c[1] + Q[2] * c[2]; val cy = Q[3] * c[0] + Q[4] * c[1] + Q[5] * c[2]
                val v = turned.view(Q, cx, cy, SIDE * W, S); val s = v.s; val k = Look(Q, s.x0, s.y0, step); val full = BooleanArray(S * S) { s.seen(it) }
                k.full = full; k.im = IntArray(S * S) { v.im.argb[(S - 1 - it / S) * S + it % S] }
                val near = Fields.nearest(full, S, S); val z = Fields.median(FloatArray(S * S) { if (near[it] >= 0) s.z[near[it]] else 0f }, S, S, 5)
                val m = Fields.gauss(FloatArray(S * S) { if (full[it]) 1f else 0f }, S, S, 1.6f); val g = Fields.gauss(FloatArray(S * S) { if (full[it]) z[it] else 0f }, S, S, 1.6f)
                k.z = FloatArray(S * S) { if (full[it]) g[it] / max(m[it], 1e-3f) else z[it] }
                val (gx, gy) = k.slope(); k.nz = FloatArray(S * S) { 1 / sqrt(1 + gx[it] * gx[it] + gy[it] * gy[it]) }
                val h = if (found) find(v.im) else null; if (h == null) found = false
                k.hair = FloatArray(S * S) { if (h != null && full[it]) h[(S - 1 - it / S) * S + it % S] else 0f }
                looks.add(k)
            }
            // ogni pezzo di testa lo pettina il lato che lo vede meglio, ma solo se lo vede davvero: davanti può esserci una mano, un tablet
            for ((me, k) in looks.withIndex()) { val (gx, gy) = k.slope(); val Q = k.Q; k.mine = BooleanArray(S * S)
                Fields.par(S * S) { i -> if (k.full[i] && k.nz[i] > .3f) { val n = DoubleArray(3) { r -> ((-gx[i] * Q[r] - gy[i] * Q[3 + r] + Q[6 + r]) * k.nz[i]).toDouble() }; val o = DoubleArray(3); k.head((i % S).toDouble(), (i / S).toDouble(), k.z[i].toDouble(), o)
                    fun dot(q: DoubleArray) = n[0] * q[6] + n[1] * q[7] + n[2] * q[8]
                    val own = dot(Q); k.mine[i] = looks.indices.none { t -> val u = looks[t]; if (t == me || dot(u.Q) <= own + (if (t > me) 1e-9 else -1e-9)) false else { val x = u.px(o[0], o[1], o[2]); val y = u.py(o[0], o[1], o[2])
                        x in 0 until S && y in 0 until S && (y * S + x).let { a -> u.full[a] && u.nz[a] > .3f && abs(u.z[a] - u.pz(o[0], o[1], o[2])) < .05 * W } } } } } }
            ready = found
            val f = looks[0]; val o = Array(3) { ArrayList<Double>() }
            for (q in CHEEKS) { val i = f.px(p[q * 3], p[q * 3 + 1], p[q * 3 + 2]).coerceIn(3, S - 4); val j = f.py(p[q * 3], p[q * 3 + 1], p[q * 3 + 2]).coerceIn(3, S - 4); for (y in j - 3..j + 3) for (x in i - 3..i + 3) for (a in 0..2) o[a].add(toLight(((f.im[y * S + x] shr (16 - 8 * a)) and 255) / 255f).toDouble()) }
            skin = DoubleArray(3) { Fields.median(o[it].toDoubleArray()) }
            if (found) agree()
        }

        /** I lati si mettono d'accordo, e i pezzi che la rete ha perso si ritrovano dal colore. */
        private fun agree() {
            val top = doubleArrayOf(ear[0], ear[1] + .30 * W, ear[2] - .35 * W); val fused = ArrayList<FloatArray>()
            for (k in looks) {
                val li = k.light(1f); val q = FloatArray(S * S * 3); val r = FloatArray(S * S)
                Fields.par(S * S) { i -> if (k.full[i]) { val o = DoubleArray(3); k.head((i % S).toDouble(), (i / S).toDouble(), k.z[i].toDouble(), o); for (a in 0..2) q[i * 3 + a] = o[a].toFloat(); r[i] = (sqrt(((o[0] - top[0]) / .80).pow(2) + ((o[1] - top[1]) / .95).pow(2) + (o[2] - top[2]).pow(2)) / W).toFloat() } }
                val h = hair(q); val H = FloatArray(S * S) { if (k.full[it]) (h[it] * natural(li[0][it], li[1][it], li[2][it])).toFloat() else 0f }; k.skull = BooleanArray(S * S) { k.full[it] && r[it] < .92f }
                // quello che non parte dalla testa (un trono, una sciarpa) non sono capelli
                val l = Fields.label(BooleanArray(S * S) { H[it] > .3f }, S, S); val m = (l.maxOrNull() ?: 0) + 1; val n = IntArray(m); val on = IntArray(m); for (i in l.indices) { n[l[i]]++; if (k.skull[i]) on[l[i]]++ }
                for (i in l.indices) if (l[i] > 0 && on[l[i]] < .25 * n[l[i]]) H[i] = 0f
                fused.add(H)
            }
            for ((k, h) in looks.zip(fused)) k.hair = h
            val sure = Array(3) { ArrayList<Double>() }; for (k in looks) for (i in 0 until S * S step 2) if (k.hair[i] > .8f) for (a in 0..2) sure[a].add(ln(toLight(((k.im[i] shr (16 - 8 * a)) and 255) / 255f) + .02))
            if (sure[0].size < 2000) return
            val m = DoubleArray(3) { Fields.median(sure[it].toDoubleArray()) }; val s = DoubleArray(3) { a -> max(Fields.median(DoubleArray(sure[a].size) { abs(sure[a][it] - m[a]) }) * 1.5, .16) }
            for (k in looks) {
                val li = k.light(1f); val same = FloatArray(S * S)
                Fields.par(S * S) { i -> if (k.full[i]) { val l = DoubleArray(3) { ln(li[it][i] + .02) }; val own = 1 - sm(((l[0] - l[1]) - (m[0] - m[1]) - .28) / .25)            // molto più rosso dei capelli: è un orecchio
                    k.hair[i] = (k.hair[i] * own).toFloat(); if (k.skull[i]) { val d = (0..2).maxOf { abs(l[it] - m[it]) / s[it] }; same[i] = (own * sm((3.4 - d) / 1.2) * sm((odd(li[0][i].toDouble(), li[1][i].toDouble(), li[2][i].toDouble(), skin) - .45) / .3)).toFloat() } } }
                val u = Fields.gauss(same, S, S, 2f)
                repeat(9) { val g = Fields.gauss(k.hair, S, S, 9f); for (i in u.indices) if (k.skull[i]) k.hair[i] = max(k.hair[i], (u[i] * sm((g[i] - .12) / .25)).toFloat()) }      // si allarga a macchia d'olio
            }
        }

        /** Quanto sono capelli i punti [q] della testa raddrizzata, secondo tutti i lati che li vedono. */
        fun hair(q: FloatArray): FloatArray = FloatArray(q.size / 3).also { o -> Fields.par(o.size) { n ->
            val x = q[n * 3].toDouble(); val y = q[n * 3 + 1].toDouble(); val z = q[n * 3 + 2].toDouble(); var up = 0.0; var dn = 1e-6
            for (k in looks) { val i = k.px(x, y, z); val j = k.py(x, y, z); if (i !in 0 until S || j !in 0 until S) continue; val a = j * S + i; if (!k.full[a] || abs(k.z[a] - k.pz(x, y, z)) >= .05 * W) continue; val e = max(k.nz[a], .05f).toDouble().pow(2); up += e * k.hair[a]; dn += e }
            o[n] = (up / dn).toFloat() } }

        /** La pelle nuova di naso e bocca ([v] nella testa raddrizzata) sta un filo sopra a quella del motore: i peli nascono da lei. */
        fun over(v: FloatArray, f: IntArray) { for (k in looks) if (k.Q[8] >= .3) { val b = Body(v, f, v, v, f); val s = b.front(b.turned(k.Q), null, k.x0, k.y0, k.step, S); for (i in k.z.indices) if (k.full[i] && s.seen(i) && s.z[i] > k.z[i] && s.z[i] < k.z[i] + .06 * W) k.z[i] = s.z[i] } }

        /** La forma è cambiata dopo che si è guardato il colore (naso e bocca cuciti nel modello da stampare): i peli nascono dalla superficie di adesso. */
        fun follow(v: FloatArray, f: IntArray) { val b = Body(v, f, v, v, f); for (k in looks) { val s = b.front(b.turned(k.Q), null, k.x0, k.y0, k.step, S); for (i in k.z.indices) if (k.full[i] && s.seen(i) && abs(s.z[i] - k.z[i]) < .06 * W) k.z[i] = s.z[i] } }

        private val pts = (0 until 468).filter { EyeFaces.finite(p, it) }.toIntArray()
        private val nose = p[7]; private val mouth = (p[61 * 3 + 1] + p[291 * 3 + 1]) / 2; private val lipTop = max(p[37 * 3 + 1], max(p[1], p[267 * 3 + 1])); private val tragus = ear[1] - .02 * W
        private val lineX = doubleArrayOf(.0, .10, .20, .33, .46, .60); private val lineY = doubleArrayOf(nose, nose + .01 * W, nose - .03 * W, mouth + .05 * W, tragus - .02 * W, tragus)
        private val moX = doubleArrayOf(.0, .12, .20, .26); private val moY = doubleArrayOf(lipTop - .02 * W, lipTop - .03 * W, mouth - .03 * W, mouth - .09 * W)

        /** Quanto un punto è nella zona della barba (primo) e in quella dei baffi (secondo). */
        private fun low(x: Double, y: Double, z: Double, o: DoubleArray) {
            o[0] = 0.0; o[1] = 0.0; val ax = abs(x - p[6]) / W; val under = sm((Fields.interp(ax, lineX, lineY) - y) / (.05 * W)); if (under <= 0) return
            var d = 1e18; for (k in pts) { val a = p[k * 3] - x; val b = p[k * 3 + 1] - y; val c = p[k * 3 + 2] - z; val e = a * a + b * b + c * c; if (e < d) d = e }
            var dj = 1e18; var jy = 0.0; for (k in JAW) { val a = p[k * 3] - x; val b = p[k * 3 + 1] - y; val c = p[k * 3 + 2] - z; val e = a * a + b * b + c * c; if (e < dj) { dj = e; jy = p[k * 3 + 1] } }
            val neck = if (y < jy && ax < .47 && z > c[2] + .22 * W) sm((.30 - sqrt(dj) / W) / .10) else 0.0
            o[0] = max(sm((.085 - sqrt(d) / W) / .03), neck) * under
            o[1] = o[0] * sm((y - Fields.interp(ax, moX, moY)) / (.02 * W)) * sm((.25 - ax) / .03)
        }

        private val lx = DoubleArray(LIPS.size) { p[LIPS[it] * 3] }; private val ly = DoubleArray(LIPS.size) { p[LIPS[it] * 3 + 1] }; private val mx = lx.average(); private val my = ly.average()
        /** 1 fuori dalle labbra, 0 sopra. */
        fun offLips(x: Double, y: Double, z: Double): Double {
            if (abs(x - mx) >= .33 * W || abs(y - my) >= .33 * W || z <= c[2] + .3 * W) return 1.0
            var d = 1e18; var ins = false; for (i in lx.indices) { val j = (i + 1) % lx.size; val ux = lx[j] - lx[i]; val uy = ly[j] - ly[i]; val t = (((x - lx[i]) * ux + (y - ly[i]) * uy) / max(ux * ux + uy * uy, 1e-18)).coerceIn(0.0, 1.0); d = min(d, hypot(x - lx[i] - t * ux, y - ly[i] - t * uy))
                if ((ly[i] > y) != (ly[j] > y) && x < ux * (y - ly[i]) / uy + lx[i]) ins = !ins }
            return (((if (ins) -d else d) / W * 1000 - 4) / 10).coerceIn(0.0, 1.0)
        }

        /** Il verso dei peli dove non se ne vedono. [kind] = 0 capelli, 1 barba, 2 baffi. */
        private fun nature(kind: Int, x: Double, y: Double, z: Double, o: DoubleArray) {
            if (kind == 0) { o[0] = x - ear[0] - .03 * W; o[1] = y - ear[1] - .92 * W; o[2] = z - ear[2] + .62 * W; val l = max(sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]), 1e-9 * W); for (a in 0..2) o[a] /= l; o[1] -= .35 + sm((p[234 * 3 + 1] - y) / (.5 * W) + .3); return }
            val u = (x - p[6]) / W
            if (kind == 2) { o[0] = (u / .035).coerceIn(-1.0, 1.0) * .95; o[1] = -.35 - 1.2 * (abs(u) - .12).coerceIn(0.0, .2) / .1; o[2] = .1 } else { val l = (abs(u) - .10).coerceIn(0.0, .3) / .3; o[0] = -(if (u > 0) 1 else -1) * .22 * l; o[1] = -1.0; o[2] = .45 - .35 * l }
        }

        private class Heap { val v = FloatList(1 shl 16); val n = FloatList(1 shl 16); val c = FloatList(1 shl 16); val f = IntList(1 shl 16); var many = 0 }

        /** Le stesse ciocche per la stampa: solo dove passano ([line], [steps] punti per una, sulla pelle della testa raddrizzata), quanto sono larghe (mm) e quale sta sopra (0-1). */
        class Carve(val steps: Int) { val line = DoubleList(1 shl 14); val wide = DoubleList(1024); val level = DoubleList(1024); val many get() = wide.size }

        /** Capelli, barba e baffi. [carve] = si vogliono per la stampa: poche ciocche larghe, da scolpire, e si riempiono quelle (capelli, poi barba e baffi) al posto dei nastri. [ears] = quanto un punto è lontano da ogni orecchio rifatto; [share] = quanti peli, 0-1. */
        fun grow(R: DoubleArray, tag: String, ears: List<(Double, Double, Double) -> Double>, seed: Long, share: Double, carve: List<Carve>? = null): Pair<List<EyePiece>, String> {
            if (!ready) return emptyList<EyePiece>() to "manca la rete dei capelli"
            // ---- le maschere: capelli, barba, baffi, vista per vista
            val zone = ArrayList<FloatArray>(); val lipZone = ArrayList<FloatArray>(); val away = ArrayList<FloatArray>(); val strange = ArrayList<FloatArray>(); val strong = ArrayList<Double>()
            for (k in looks) {
                val a = FloatArray(S * S); val b = FloatArray(S * S); val d = FloatArray(S * S) { 9f }; val s = FloatArray(S * S); val li = k.light(1f)
                Fields.par(S) { j -> val o = DoubleArray(3); val t = DoubleArray(2); for (i in 0 until S) { val q = j * S + i; if (!k.full[q]) continue
                    k.head(i.toDouble(), j.toDouble(), k.z[q].toDouble(), o); low(o[0], o[1], o[2], t); a[q] = t[0].toFloat(); b[q] = t[1].toFloat()
                    if (abs(o[1] - p[234 * 3 + 1]) < .5 * W) for (e in ears) d[q] = min(d[q], e(o[0], o[1], o[2]).toFloat())
                    if (t[0] > 0) s[q] = odd(li[0][q].toDouble(), li[1][q].toDouble(), li[2][q].toDouble(), skin).toFloat() } }
                for (i in 0 until S * S) if (k.mine[i] && a[i] > .6f && b[i] < .3f) strong.add(s[i].toDouble())
                zone.add(a); lipZone.add(b); away.add(d); strange.add(s)
            }
            val force = if (strong.size > 200) Fields.percentile(strong.toDoubleArray(), 75.0) else 0.0          // conta chi somiglia alla barba di qui, non l'ombra sulla guancia
            val sure = if (photo == null) 0.0 else sm((photo[1] - 2.5) / 1.5)            // se nella foto i baffi ci sono di sicuro, valgono anche dove il motore li ha fatti grigi
            val masks = Array(3) { ArrayList<FloatArray>() }; val area = DoubleArray(6)
            for ((n, k) in looks.withIndex()) {
                val m = Array(3) { FloatArray(S * S) }; val part = Array(S) { DoubleArray(6) }; val unit = (k.step / W).pow(2)
                Fields.par(S) { j -> val o = DoubleArray(3); for (i in 0 until S) { val q = j * S + i; if (!k.full[q]) continue
                    val z = zone[n][q].toDouble(); val l = lipZone[n][q].toDouble(); val h = k.hair[q] * (1 - sm(z * 1.6)) * sm((away[n][q] - .10) / .25); m[0][q] = sm((h - .35) / .35).toFloat(); var f = 0.0; k.head(i.toDouble(), j.toDouble(), k.z[q].toDouble(), o)
                    if (z > 0 && away[n][q] > .25f) { val b = l * sure; f = sm((strange[n][q] - max(.60, .42 * force) * (1 - b) - max(.45, .22 * force) * b) / (max(.50, .30 * force) * (1 - b) + max(.40, .18 * force) * b)) * z * offLips(o[0], o[1], o[2]) }
                    m[1][q] = (f * (1 - l)).toFloat(); m[2][q] = (f * l).toFloat()
                    if (k.mine[q]) { val e = unit / max(k.nz[q], .3f); val r = part[j]; if (h > .5) { r[0] += e; if (o[1] < mouth) r[1] += e }; if (f * (1 - l) > .4) r[2] += e; if (z * (1 - l) > .5) r[3] += e; if (f * l > .4) r[4] += e; if (l > .5) r[5] += e } } }
                for (r in part) for (c in 0..5) area[c] += r[c]
                if (carve != null) for ((r, x) in m.withIndex()) { for (i in x.indices) x[i] = sm((x[i] - .12) / .30).toFloat()          // poche ciocche: dove i peli sono radi ci vogliono lo stesso, ma i ciuffetti isolati no
                    val on = BooleanArray(S * S) { x[it] > .1f }; val l = Fields.label(on, S, S); val c = IntArray((l.maxOrNull() ?: 0) + 1); for (i in l.indices) if (on[i]) c[l[i]]++; for (i in l.indices) if (on[i] && c[l[i]] * unit < (if (r == 2) .004 else .035)) x[i] = 0f }
                masks[0].add(Fields.gauss(m[0], S, S, 1.5f)); masks[1].add(Fields.gauss(m[1], S, S, 1.5f)); masks[2].add(Fields.gauss(m[2], S, S, 1.2f))
            }
            zone.clear(); lipZone.clear(); away.clear(); strange.clear()
            // ---- quanti, quanto lunghi, quanto larghi
            class Plan(val name: String, val kind: Int, val n: Int, val long: Double, val wide: Double, val steps: Int, val rough: Float, val lift: (Double) -> Double)
            val plans = ArrayList<Plan>(); val say = ArrayList<String>(); val part = max(.25, share)
            if (area[0] > (if (carve != null) .35 else .12)) { val long = area[1] > .07 * area[0] + .05; val w = if (carve != null) max(LOCK, LOCK_MM / W) else if (long) .0075 else .0062; val L = max(if (long) .62 else .21, if (carve != null) 7 * w else 0.0)
                plans.add(Plan("Capelli", 0, (part * (3.2 * area[0] / (L * .72 * w * .70)).coerceIn(900.0, 11000.0)).toInt(), L, w, if (long) 13 else 8, .52f) { u -> -.002 + .0105 * sin(Math.PI * (u * .80 + .06).coerceIn(0.0, 1.0)) }) }
            if (photo != null) say.add("nella foto mento %.1f e baffi %.1f volte più ruvidi delle guance".format(java.util.Locale.ROOT, photo[0], photo[1]))
            val short = Fields.interp(force, doubleArrayOf(.8, 1.3, 2.2), doubleArrayOf(.30, .75, 1.0))
            for (t in 0..1) { val a = area[2 + t * 2]; val cover = a / max(area[3 + t * 2], 1e-6); val r = photo?.get(t); if (cover < (if (t == 0) .12 else .25) || r != null && r < SHAVED) continue
                val w = if (carve != null) max(HAIR, HAIR_MM / W) else .0032; val L = max((if (t == 0) .062 else .070) * (if (r == null) short else Fields.interp(r, doubleArrayOf(SHAVED, 3.5, 6.0), doubleArrayOf(.30, .50, 1.0))), if (carve != null) 4 * w else 0.0); val tilt = if (t == 0) .30 else .20
                plans.add(Plan(if (t == 0) "Barba" else "Baffi", 1 + t, (part * (3.2 * a / (L * .8 * w * .7)).coerceIn(200.0, if (t == 0) 8000.0 else 1800.0)).toInt(), L, w, carve?.get(1)?.steps ?: 6, .6f) { u -> -.003 + L * tilt * u.pow(1.25) }) }
            if (plans.isEmpty()) return emptyList<EyePiece>() to (say + "niente da fare").joinToString(", ")
            // ---- si pettina una vista alla volta, poi si lascia andare la memoria
            val out = plans.map { Heap() }; val rnd = Random(300 + seed)
            val sums = plans.map { pl -> looks.indices.map { n -> val k = looks[n]; val m = masks[pl.kind][n]; var s = 0.0; for (i in m.indices) if (k.mine[i] && m[i] > .08f) s += m[i] / max(k.nz[i], .3f); s } }
            for ((n, k) in looks.withIndex()) {
                if (plans.indices.none { sums[it][n] > 0 }) continue
                val (gx, gy) = k.slope(); val rows = lines(k); val li = k.light(1f)
                val hue = Array(2) { g -> val w = if (g == 0) masks[0][n] else FloatArray(S * S) { max(masks[1][n][it], masks[2][n][it]) }; if (plans.none { (it.kind > 0) == (g == 1) }) li else spread(li, w) }
                for ((x, pl) in plans.withIndex()) { val all = if (carve == null) pl.n.toDouble() else min(COVER * sums[x].sum() * (k.step / W).pow(2) / (pl.long * .76 * pl.wide * .7), 9000.0); val many = (all * sums[x][n] / max(sums[x].sum(), 1e-9)).toInt(); if (many >= 3) comb(k, masks[pl.kind][n], hue[if (pl.kind == 0) 0 else 1], rows, gx, gy, pl.kind, many, pl.long, pl.wide, carve?.get(min(pl.kind, 1))?.steps ?: pl.steps, pl.lift, rnd, out[x], R, carve?.get(min(pl.kind, 1))) }
            }
            val pieces = ArrayList<EyePiece>()
            if (carve != null) { for ((x, pl) in plans.withIndex()) if (out[x].many > 0) { pieces.add(EyePiece(pl.name, FloatArray(0), IntArray(0), FloatArray(0), EyeMaterial(pl.name))); say.add("${pl.name.lowercase()} ${out[x].many} ciocche larghe %.1f mm".format(java.util.Locale.ROOT, pl.wide * W)) }
                return pieces to say.joinToString(", ") }
            for ((x, pl) in plans.withIndex()) { val h = out[x]; if (h.many == 0) continue; pieces.add(EyePiece(pl.name + tag, h.v.toArray(), h.f.toArray(), h.n.toArray(), EyeMaterial(pl.name, rough = pl.rough, twoSided = true), col = h.c.toArray()))
                say.add("${pl.name.lowercase()} ${h.many}" + if (pl.kind == 0) "" else " da %.0f mm".format(java.util.Locale.ROOT, pl.long * 135)) }
            return pieces to say.joinToString(", ")
        }

        /** Il verso delle righe (senza punta) e quanto si vede, dal colore e dal rilievo. */
        private fun lines(k: Look): Array<FloatArray> {
            val lum = FloatArray(S * S) { val c = k.im[it]; ln((toLight(((c shr 16) and 255) / 255f) + toLight(((c shr 8) and 255) / 255f) + toLight((c and 255) / 255f)) / 3 + .02f) }
            val m = Fields.median(DoubleArray(S * S / 7) { if (k.full[it * 7]) lum[it * 7].toDouble() else Double.NaN }.filter { it.isFinite() }.toDoubleArray()).toFloat(); for (i in lum.indices) if (!k.full[i]) lum[i] = m
            val zb = Fields.gauss(k.z, S, S, 7f); val rel = FloatArray(S * S) { if (k.full[it]) ((k.z[it] - zb[it]) / W * 60).toFloat().coerceIn(-1f, 1f) else 0f }
            val deep = Fields.depth(k.full, S, S); val xx = FloatArray(S * S); val xy = FloatArray(S * S); val yy = FloatArray(S * S)
            for (a in arrayOf(lum, rel)) { val g = Fields.gauss(a, S, S, 1.1f); val u = FloatArray(S * S); val v = FloatArray(S * S)
                for (j in 1 until S - 1) for (i in 1 until S - 1) { val q = j * S + i; if (deep[q] > 5) { u[q] = (g[q + 1] - g[q - 1]) / 2; v[q] = (g[q + S] - g[q - S]) / 2 } }
                val b = Fields.gauss(FloatArray(S * S) { u[it] * u[it] }, S, S, 5f); val c = Fields.gauss(FloatArray(S * S) { u[it] * v[it] }, S, S, 5f); val d = Fields.gauss(FloatArray(S * S) { v[it] * v[it] }, S, S, 5f); for (i in xx.indices) { xx[i] += b[i]; xy[i] += c[i]; yy[i] += d[i] } }
            val X = FloatArray(S * S); val Y = FloatArray(S * S); val C = FloatArray(S * S)
            Fields.par(S * S) { i -> val a = .5 * atan2(2.0 * xy[i], (xx[i] - yy[i]).toDouble()) + Math.PI / 2; X[i] = cos(a).toFloat(); Y[i] = sin(a).toFloat(); C[i] = sqrt((xx[i] - yy[i]).pow(2) + 4 * xy[i] * xy[i]) / (xx[i] + yy[i] + 2e-5f) }
            return arrayOf(X, Y, C)
        }

        /** Il colore dei peli certi ([w]) steso anche dove si vede la pelle: un pelo al bordo non è color pelle. */
        private fun spread(li: Array<FloatArray>, w: FloatArray): Array<FloatArray> { val g = Fields.gauss(w, S, S, 7f); return Array(3) { c -> val b = Fields.gauss(FloatArray(S * S) { li[c][it] * w[it] }, S, S, 7f)
            FloatArray(S * S) { val k = (sm(w[it] * 1.3) + 1 - sm(g[it] / .02)).coerceIn(0.0, 1.0).toFloat(); li[c][it] * k + b[it] / max(g[it], 1e-4f) * (1 - k) } } }

        private fun comb(k: Look, m: FloatArray, hue: Array<FloatArray>, rows: Array<FloatArray>, gx: FloatArray, gy: FloatArray, kind: Int, many: Int, long: Double, wide: Double, steps: Int, lift: (Double) -> Double, rnd: Random, out: Heap, R: DoubleArray, carve: Carve? = null) {
            // ---- il verso in ogni pixel
            var X = FloatArray(S * S); var Y = FloatArray(S * S); val on = FloatArray(S * S)
            Fields.par(S) { j -> val o = DoubleArray(3); val d = DoubleArray(3); for (i in 0 until S) { val q = j * S + i; if (m[q] <= .02f) continue; on[q] = 1f
                k.head(i.toDouble(), j.toDouble(), k.z[q].toDouble(), o); nature(kind, o[0], o[1], o[2], d); val e = DoubleArray(3) { k.Q[it * 3] * d[0] + k.Q[it * 3 + 1] * d[1] + k.Q[it * 3 + 2] * d[2] }; val nz = k.nz[q].toDouble(); val nx = -gx[q] * nz; val ny = -gy[q] * nz; val dot = e[0] * nx + e[1] * ny + e[2] * nz
                var dx = e[0] - nx * dot; var dy = e[1] - ny * dot; val l = max(hypot(dx, dy), 1e-6); dx /= l; dy /= l
                val s = rows[0][q] * dx + rows[1][q] * dy; val f = sm((rows[2][q] - .22) / .30) * sm((abs(s) - .10) / .30) * (if (kind == 0) 1.0 else .55); val g = if (s < 0) -1 else 1
                X[q] = (dx * (1 - f) + rows[0][q] * g * f).toFloat(); Y[q] = (dy * (1 - f) + rows[1][q] * g * f).toFloat() } }
            val mm = Fields.gauss(on, S, S, 4f); X = Fields.gauss(X, S, S, 4f); Y = Fields.gauss(Y, S, S, 4f); for (i in X.indices) { val l = max(hypot(X[i], Y[i]), 1e-6f * max(mm[i], 1e-3f)); X[i] /= l; Y[i] /= l }
            // ---- le radici, sparse sulla superficie
            val sum = DoubleArray(S * S + 1); for (i in 0 until S * S) sum[i + 1] = sum[i] + if (k.mine[i] && m[i] > .08f) m[i] / max(k.nz[i], .3f).toDouble() else 0.0
            fun patches(r: Float) = Fields.gauss(FloatArray(S * S) { rnd.nextGaussian().toFloat() }, S, S, r).also { a -> for (i in a.indices) a[i] *= r * 3.5f }
            val bend = patches(9f); val tone = patches(5f)            // le ciocche vicine vanno insieme
            fun at(a: FloatArray, x: Double, y: Double) = Fields.at(a, S, S, x, y).toDouble()
            val P = DoubleArray(steps * 2); val pt = DoubleArray(steps * 3); val nr = DoubleArray(steps * 3); val o = DoubleArray(3)
            for (n in 0 until many) {
                var i = java.util.Arrays.binarySearch(sum, (n + rnd.nextDouble()) / many * sum[S * S]); if (i < 0) i = -i - 2; i = i.coerceIn(0, S * S - 1)
                var x = i % S + rnd.nextDouble() - .5; var y = i / S + rnd.nextDouble() - .5; val curl = at(bend, x, y) * .22 + rnd.nextGaussian() * .10; val shade = exp(at(tone, x, y) * .16 + rnd.nextGaussian() * .15)
                val st = long * W * (.55 + .60 * rnd.nextDouble()) / k.step / (steps - 1); var end = 0; P[0] = x; P[1] = y
                for (s in 1 until steps) {
                    val dx = at(X, x, y); val dy = at(Y, x, y); val t = -curl * (.3 + s / steps.toDouble()); val nx = x + st * (dx * cos(t) - dy * sin(t)); val ny = y + st * (dx * sin(t) + dy * cos(t))
                    if (nx <= 2 || ny <= 2 || nx >= S - 3 || ny >= S - 3 || abs(at(k.z, nx, ny) - at(k.z, x, y)) >= 2.2 * st * k.step + .004 * W || at(m, nx, ny) <= .10 || at(k.nz, nx, ny) <= .15) break
                    x = nx; y = ny; end = s; P[s * 2] = x; P[s * 2 + 1] = y
                }
                if (end < max(2, steps / 3)) continue
                if (carve != null) { for (s in 0 until steps) { val q = s / (steps - 1.0) * end; val a = floor(q).toInt().coerceIn(0, steps - 2); val e = q - a; val b = min(a + 1, end); val px = P[a * 2] * (1 - e) + P[b * 2] * e; val py = P[a * 2 + 1] * (1 - e) + P[b * 2 + 1] * e
                    k.head(px, py, at(k.z, px, py), o); for (c in 0..2) carve.line.add(o[c]) }; carve.wide.add(wide * W * (.75 + .5 * rnd.nextDouble())); carve.level.add(rnd.nextDouble()); out.many++; continue }
                // chi si è fermato prima si ridistribuisce sui suoi passi, così la punta è sempre una punta
                val free = if (rnd.nextDouble() < .05) 1.8 + 1.4 * rnd.nextDouble() else .45 + .80 * rnd.nextDouble(); val root = sqrt(end / (steps - 1.0)); val col = FloatArray(steps * 3)
                for (s in 0 until steps) {
                    val u = s / (steps - 1.0); val q = u * end; val a = floor(q).toInt().coerceIn(0, steps - 2); val e = q - a; val b = min(a + 1, end); val px = P[a * 2] * (1 - e) + P[b * 2] * e; val py = P[a * 2 + 1] * (1 - e) + P[b * 2 + 1] * e
                    val u1 = -at(gx, px, py); val v1 = -at(gy, px, py); val l = sqrt(u1 * u1 + v1 * v1 + 1); val h = lift(u) * free * W * root
                    k.head(px + u1 / l * h / k.step, py + v1 / l * h / k.step, at(k.z, px, py) + h / l, o); for (c in 0..2) { pt[s * 3 + c] = o[c]; nr[s * 3 + c] = (k.Q[c] * u1 + k.Q[3 + c] * v1 + k.Q[6 + c]) / l }
                    for (c in 0..2) col[s * 3 + c] = at(hue[c], px, py).toFloat().coerceIn(0f, 1f)
                }
                val first = (col[0] + col[1] + col[2]) / 3; val spin = (rnd.nextDouble() * 1.4 - .7); val broad = wide * W * (.6 + .7 * rnd.nextDouble()); val base = out.v.size / 3
                for (s in 0 until steps) {
                    val u = s / (steps - 1.0); val a = max(s - 1, 0) * 3; val b = min(s + 1, steps - 1) * 3; var d = DoubleArray(3) { pt[b + it] - pt[a + it] }; val l = max(sqrt(d.sumOf { it * it }), 1e-12); d = DoubleArray(3) { d[it] / l }
                    val nn = DoubleArray(3) { nr[s * 3 + it] }; var f = EyeFaces.cross(d, nn); val fl = max(sqrt(f.sumOf { it * it }), 1e-9); f = DoubleArray(3) { f[it] / fl }; val g = EyeFaces.cross(f, d)          // ogni ciocca prende la luce a modo suo
                    val w = broad * (.55 + .45 * min(u * 5, 1.0)) * (1 - u.pow(2.2) * .93); val fx = DoubleArray(3) { f[it] * cos(spin) + g[it] * sin(spin) }; val up = DoubleArray(3) { g[it] * cos(spin) - f[it] * sin(spin) }
                    val mean = (col[s * 3] + col[s * 3 + 1] + col[s * 3 + 2]) / 3; val same = (.55 + .45 * first / max(mean, 1e-3f)).coerceIn(.6, 1.5) * shade * (.74 + .42 * u)                  // più scure alla radice
                    for (e in intArrayOf(-1, 1)) {
                        val v = EyeFaces.back(R, pt[s * 3] + e * fx[0] * w / 2, pt[s * 3 + 1] + e * fx[1] * w / 2, pt[s * 3 + 2] + e * fx[2] * w / 2); val q = DoubleArray(3) { up[it] + e * .45 * fx[it] }; val ql = sqrt(q.sumOf { it * it }); val t = EyeFaces.back(R, q[0] / ql, q[1] / ql, q[2] / ql)
                        for (c in 0..2) { out.v.add(v[c].toFloat()); out.n.add(t[c].toFloat()); out.c.add((col[s * 3 + c] * same).coerceIn(0.0, 1.0).toFloat()) }
                    }
                    if (s < steps - 1) { val t = base + s * 2; for (q in intArrayOf(t, t + 1, t + 2, t + 1, t + 3, t + 2)) out.f.add(q) }
                }
                out.many++
            }
        }
    }
}
