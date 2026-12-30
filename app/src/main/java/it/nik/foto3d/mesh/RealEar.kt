package it.nik.foto3d.mesh

import kotlin.math.abs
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

/** Lo stampo dell'orecchio (assets/orecchio/orecchio.bin, lo stesso file del PC): padiglione medio di scansioni vere, da ICT-FaceKit (USC ICT, licenza MIT).
 *  Centimetri; x = verso la nuca, y = in alto, z = quanto sporge. Vale per tutti e due i lati. */
internal class EarMold private constructor(t: MoldFile) {
    val cx = t.head.getDouble("dietro"); val cy = t.head.getDouble("alto"); val out = t.head.getDouble("fuori"); private val join = t.head.getDouble("racc")
    val P = t.s("P").let { a -> val k = t.head.getDouble("scala"); DoubleArray(a.size) { a[it] * k - when (it % 3) { 0 -> cx; 1 -> cy; else -> 0.0 } } }; val n = P.size / 3
    val T = t.s("T"); val light = t.u("ao").let { a -> DoubleArray(a.size) { a[it] / 255.0 } }
    private val ring = t.head.getJSONArray("giro").let { a -> DoubleArray(a.length() * 2) { a.getJSONArray(it / 2).getDouble(it % 2) - if (it % 2 == 0) cx else cy } }
    private val turn = run { var s = 0.0; val m = ring.size / 2; for (i in 0 until m) { val j = (i + 1) % m; s += ring[i * 2] * ring[j * 2 + 1] - ring[i * 2 + 1] * ring[j * 2] }; if (s > 0) 1.0 else -1.0 }

    /** Quanto si è lontani dall'orecchio visto di fianco: 0 dentro al suo contorno (è convesso), 1 dove finisce il raccordo dello stampo. */
    fun far(x: Double, y: Double): Double {
        var d = 1e300; var off = false; val m = ring.size / 2
        for (i in 0 until m) {
            val j = (i + 1) % m; val ux = ring[j * 2] - ring[i * 2]; val uy = ring[j * 2 + 1] - ring[i * 2 + 1]; val wx = x - ring[i * 2]; val wy = y - ring[i * 2 + 1]
            val t = ((wx * ux + wy * uy) / max(ux * ux + uy * uy, 1e-12)).coerceIn(0.0, 1.0); d = min(d, hypot(wx - t * ux, wy - t * uy)); if (turn * (ux * wy - uy * wx) < 0) off = true
        }
        return if (off) d / join else 0.0
    }

    val inner = BooleanArray(n) { far(P[it * 3], P[it * 3 + 1]) <= 0 }
    /** Quanto è alto, visto di fianco (x, y, altezza): serve a riconoscere la gobba del modello. */
    val bump: DoubleArray = run {
        val o = ArrayList<Double>(); for (j in 0..28) for (i in 0..28) { val x = -4.2 + i * .3; val y = -4.2 + j * .3; if (far(x, y) >= .75) continue
            var h = 0.0; for (k in 0 until n) if (hypot(P[k * 3] - x, P[k * 3 + 1] - y) < .2) h = max(h, P[k * 3 + 2]); o.add(x); o.add(y); o.add(h) }
        o.toDoubleArray()
    }

    companion object { fun read(d: ByteArray) = EarMold(MoldFile(d)) }
}

/**
 * Le orecchie vere sul modello a colori. I motori ne fanno una gobba con le pieghe dipinte: di fianco la gobba dice posto, altezza, larghezza, inclinazione e sporgenza, uno per
 * lato; le pieghe sono di un orecchio medio, perché dal modello non si leggono. Se la gobba non somiglia a un orecchio, o lì ci sono capelli o un cappello, resta com'era.
 * Sul PC lo stesso lavoro lo fa server/orecchie.py: chi cambia una misura qui la cambia anche là. Misure in centimetri di un viso medio.
 */
internal object RealEar {
    private const val HALF = 5.6; private const val STEP = .07         // la griglia di fianco: metà lato, passo
    private const val ALIKE = .55; private const val SURE = .78        // quanto la gobba deve somigliare a un orecchio; oltre [SURE] è lui anche se il colore è strano
    private const val TIGHT = 1.6                                      // la toppa sulla pelle è più stretta di quella dello stampo
    private const val FRONT = 1.6                                      // la testa di fianco non arriva qui: più in fuori è un pompon, una mano
    private const val SKIN = .50
    private const val N = (2 * HALF / STEP).toInt() + 1
    private val CHEEKS = intArrayOf(50, 280, 101, 330, 36, 266, 205, 425)
    private fun sm(x: Double) = Fields.smooth(x)

    /** Dove sta l'orecchio di fianco: centro, scala (nuca, alto), inclinazione. */
    class Pose(val x: Double, val y: Double, val sx: Double, val sy: Double, val a: Double) {
        private val c = cos(a); private val s = sin(a)
        fun tx(u: Double, v: Double) = c * u * sx - s * v * sy + x
        fun ty(u: Double, v: Double) = s * u * sx + c * v * sy + y
        fun bx(u: Double, v: Double) = (c * (u - x) + s * (v - y)) / sx
        fun by(u: Double, v: Double) = (-s * (u - x) + c * (v - y)) / sy
    }

    /** [far] = quanto un punto della testa raddrizzata è lontano dall'orecchio; [side] = i vertici visti di fianco, per il taglio. */
    class Made(val piece: EyePiece, val gone: List<Int>, val cut: LayeredEyes.Cut, val side: FloatArray, val far: (Double, Double, Double) -> Double, val note: String, val ahead: Double, val alike: Double, val graft: Graft)

    /** L'orecchio com'è visto di fianco, per cucirlo nel modello da stampare: [skin] = la pelle nuova, [edge] = quanto un punto ne è lontano (1 = dove finisce), [high] = la quota della testa lì. [L] = quanto è alto. */
    class Graft(val skin: Sheet, val edge: (Double, Double) -> Double, val high: (Double, Double) -> Double, val L: Double, val k: Double, private val sign: Double, private val ex: Double, private val ey: Double, private val ez: Double) {
        /** Il modello (testa raddrizzata) girato di fianco; il lato destro è specchiato, e i triangoli con lui. */
        fun aside(s: Sheet) = turn(s) { x, y, z, o -> o[0] = (-z - ex) / k; o[1] = (y - ey) / k; o[2] = (sign * x - ez) / k }
        fun back(s: Sheet) = turn(s) { x, y, z, o -> o[0] = sign * (z * k + ez); o[1] = y * k + ey; o[2] = -(x * k + ex) }
        private fun turn(s: Sheet, f: (Double, Double, Double, DoubleArray) -> Unit): Sheet { val v = DoubleArray(s.v.size); val o = DoubleArray(3); for (i in 0 until s.n) { f(s.v[i * 3], s.v[i * 3 + 1], s.v[i * 3 + 2], o); o.copyInto(v, i * 3) }
            return Sheet(v, if (sign > 0) s.f else IntArray(s.f.size) { s.f[it / 3 * 3 + 2 - it % 3] }, s.col) }
        /** L'orecchio pieno dietro, senza sottosquadra: su una testa piccola il padiglione sarebbe un foglietto che si spezza. */
        fun full(): Sheet {
            val st = 2 * HALF / 230; val n = 231; val v = FloatArray(skin.v.size) { skin.v[it].toFloat() }; val b = Body(v, skin.f, skin.col, skin.col, skin.f); val s = b.front(v, null, -HALF, -HALF, st, n); val drop = (2.2 * st).toFloat()
            val h = FloatArray(n * n) { if (s.seen(it)) s.z[it] else -1e9f }; val on = BooleanArray(n * n) { s.seen(it) && s.seen(max(it - 1, 0)) && s.seen(min(it + 1, n * n - 1)) }
            for (j in 1 until n - 1) for (i in 1 until n - 1) { val q = j * n + i; h[q] = max(h[q], max(h[q - 1], h[q - n]) - drop) }; for (j in n - 2 downTo 1) for (i in n - 2 downTo 1) { val q = j * n + i; h[q] = max(h[q], max(h[q + 1], h[q + n]) - drop) }
            val c = FloatArray(n * n * 3) { if (s.seen(it / 3)) b.read(b.col, s, it / 3, it % 3) else .5f }
            return PrintFace.grid(n, -HALF, -HALF, st, h, c) { on[it] }
        }
    }

    private fun at(a: FloatArray, x: Double, y: Double) = Fields.at(a, N, N, (x + HALF) / STEP, (y + HALF) / STEP).toDouble()

    private fun search(m: EarMold, bump: FloatArray, a0: Double, was: Pose?): Pair<Pose, Double> {
        val S = m.bump; val k = S.size / 3; var mh = 0.0; for (i in 0 until k) mh += S[i * 3 + 2] / k; var lh = 0.0; for (i in 0 until k) lh += (S[i * 3 + 2] - mh).pow(2); lh = sqrt(lh)
        fun vote(q: DoubleArray): Double {
            val p = Pose(q[0], q[1], q[2], q[3], q[4]); val z = DoubleArray(k) { at(bump, p.tx(S[it * 3], S[it * 3 + 1]), p.ty(S[it * 3], S[it * 3 + 1])) }; val mz = z.average(); var n = 0.0; var d = 0.0
            for (i in 0 until k) { val e = z[i] - mz; n += e * e; d += e * (S[i * 3 + 2] - mh) / lh }; n = sqrt(n)
            return if (n > .10 * sqrt(k.toDouble())) d / n else 0.0
        }
        fun cost(q: DoubleArray) = vote(q) - .030 * (q[0] * q[0] + q[1] * q[1]) - .35 * (ln(q[2]).pow(2) + ln(q[3]).pow(2)) - .5 * ln(q[2] / q[3]).pow(2) - .35 * (q[4] - a0).pow(2)
        val tries = ArrayList<DoubleArray>(); for (x in -4..4) for (y in -3..3) for (s in doubleArrayOf(.82, 1.0, 1.2)) for (a in doubleArrayOf(-.2, 0.0, .2)) tries.add(doubleArrayOf(x * .5, y * .5, s, s, a0 + a))
        if (was != null) tries.add(doubleArrayOf(was.x, was.y, was.sx, was.sy, was.a))
        val c = DoubleArray(tries.size); Fields.par(tries.size) { c[it] = cost(tries[it]) }
        var q = tries[c.indices.maxByOrNull { c[it] }!!]; var v = c.max(); val st = doubleArrayOf(.3, .3, .1, .1, .12)
        while (st[0] > .02) {
            var moved = false
            for (i in 0..4) for (d in intArrayOf(-1, 1)) { val r = q.copyOf(); r[i] += d * st[i]; if (r[2] <= .65 || r[2] >= 1.5 || r[3] <= .65 || r[3] >= 1.5) continue; val x = cost(r); if (x > v + 1e-6) { q = r; v = x; moved = true } }
            if (!moved) for (i in st.indices) st[i] /= 2.0
        }
        return Pose(q[0], q[1], q[2], q[3], q[4]) to vote(q)
    }

    /** Le due orecchie (destra, sinistra). Una che non si trova si cerca dove sta l'altra: più avanti o più indietro uguale, o al contrario. */
    fun both(m: EarMold, head: FaceMold, b: Body, w: FloatArray, fc: EyeFaces.Face, tag: String, hair: ((FloatArray) -> FloatArray)?): List<Pair<Made?, String>> {
        val o = (0..1).map { build(m, head, b, w, fc, it, tag, hair, 0.0) }.toMutableList()
        for (l in 0..1) { val r = o[1 - l].first; if (o[l].first != null || r == null || r.alike <= SURE || abs(r.ahead) <= .8) continue
            for (s in intArrayOf(1, -1)) { val x = build(m, head, b, w, fc, l, tag, hair, s * r.ahead); if (x.first != null) { o[l] = x; break } } }
        return o
    }

    private fun build(m: EarMold, head: FaceMold, b: Body, w: FloatArray, fc: EyeFaces.Face, l: Int, tag: String, hair: ((FloatArray) -> FloatArray)?, help: Double): Pair<Made?, String> {
        val sign = if (l == 0) -1.0 else 1.0; val p = Strands.whole(head, fc.p) ?: return null to "il viso non si vede abbastanza"
        // di fianco: nuca, alto, fuori (il destro è specchiato). Il centro dove dovrebbe stare, e quanto è lungo un centimetro
        val e0 = Strands.place(head, fc.p, doubleArrayOf(sign * m.out, m.cy, -m.cx, sign * m.out, m.cy + 1, -m.cx)); val ux = e0[3] - e0[0]; val uy = e0[4] - e0[1]; val uz = e0[5] - e0[2]; val k = sqrt(ux * ux + uy * uy + uz * uz)
        val ex = -e0[2] + help * k; val ey = e0[1]; val ez = sign * e0[0]; val a0 = atan2(uz / k, uy / k)
        val side = FloatArray(w.size); Fields.par(w.size / 3) { i -> side[i * 3] = ((-w[i * 3 + 2] - ex) / k).toFloat(); side[i * 3 + 1] = ((w[i * 3 + 1] - ey) / k).toFloat(); side[i * 3 + 2] = ((sign * w[i * 3] - ez) / k).toFloat() }
        val tl = IntList(1 shl 13)
        for (t in 0 until b.tris) { var x = 1e9f; var y = 1e9f; var zt = -1e9f; var zb = 1e9f; for (c in 0..2) { val q = b.f[t * 3 + c] * 3; x = min(x, abs(side[q])); y = min(y, abs(side[q + 1])); zt = max(zt, side[q + 2]); zb = min(zb, side[q + 2]) }
            if (x < HALF && y < HALF && zt > -3.5f && zb < 6f) tl.add(t) }
        if (tl.size < 30) return null to "superficie mancante"
        val tri = tl.toArray(); val s = b.front(side, tri, -HALF, -HALF, STEP, N); val seen = BooleanArray(N * N) { s.seen(it) && s.z[it] > -3.5f && s.z[it] < 6f }
        if (seen.count { it } < .45 * N * N) return null to "superficie mancante"
        val z = FloatArray(N * N) { if (seen[it]) s.z[it] else 0f }
        val col = Array(3) { c -> FloatArray(N * N) { if (seen[it]) toLight(b.read(b.col, s, it, c).coerceIn(0f, 1f)) else 0f } }
        fun gx(i: Int): Double = -HALF + (i % N) * STEP
        fun gy(i: Int): Double = -HALF + (i / N) * STEP
        // ---- che cos'è pelle: il colore delle guance
        val near = Array(3) { ArrayList<Double>() }
        for (i in 0 until w.size / 3) { val x = w[i * 3]; val y = w[i * 3 + 1]; val q = w[i * 3 + 2]; if (CHEEKS.any { c -> (x - p[c * 3]).pow(2) + (y - p[c * 3 + 1]).pow(2) + (q - p[c * 3 + 2]).pow(2) < (.55 * k).pow(2) }) for (c in 0..2) near[c].add(toLight(b.col[i * 3 + c].coerceIn(0f, 1f)).toDouble()) }
        if (near[0].size < 3) return null to "il viso non si vede abbastanza"
        val lg = DoubleArray(3) { ln(Fields.median(near[it].toDoubleArray()) + .02) }; val lgm = lg.average()
        val skin = FloatArray(N * N) { i -> if (!seen[i]) 0f else { val r = ln(col[0][i] + .02); val g = ln(col[1][i] + .02); val c = ln(col[2][i] + .02); val d = (r + g + c) / 3 - lgm; val u = (r - g) - (lg[0] - lg[1])
            ((1 - sm((abs(d) - .95) / .6)) * (1 - sm(((if (u > 0) u / 2.4 else -u) - .38) / .3))).toFloat() } }      // un orecchio è spesso più rosso e più scuro
        if (hair != null) { val q = FloatArray(N * N * 3); for (i in 0 until N * N) { q[i * 3] = (sign * (z[i] * k + ez)).toFloat(); q[i * 3 + 1] = (gy(i) * k + ey).toFloat(); q[i * 3 + 2] = (-(gx(i) * k + ex)).toFloat() }
            val h = hair(q); for (i in skin.indices) skin[i] *= (1 - sm((h[i] - .45) / .3)).toFloat() }
        // ---- la gobba sopra alla testa, e dove sta
        val soft = Fields.gauss(skin, N, N, 2f); var pose = Pose(0.0, 0.0, 1.0, 1.0, a0); var alike = 0.0
        fun zone(q: Pose) = FloatArray(N * N).also { o -> Fields.par(N * N) { i -> o[i] = m.far(q.bx(gx(i), gy(i)), q.by(gx(i), gy(i))).toFloat() } }
        var zn = zone(pose); var base = z; var bump = z
        for (r in 0..2) {
            val known = BooleanArray(N * N) { seen[it] && z[it] < FRONT && zn[it] > (if (r == 0) 1.0f else .55f) }; if (known.none { it }) return null to "superficie mancante"
            base = Fields.membrane(z, known, N, N); bump = FloatArray(N * N) { val d = z[it] - base[it]; if (seen[it] && d < 2.9f) d.coerceIn(-.3f, 3f) else 0f }
            var (q, v) = search(m, FloatArray(N * N) { (bump[it] * sm(soft[it] / .5)).toFloat() }, a0, if (alike > 0) pose else null)       // un pompon o i capelli lì accanto non sono orecchio
            if (v < SURE) { val (q2, v2) = search(m, bump, a0, if (alike > 0) pose else null); if (v2 > max(v, SURE)) { q = q2; v = v2 } }            // ma un orecchio in ombra può non sembrare pelle
            if (v > ALIKE) { pose = q; alike = v }
            zn = zone(pose)
        }
        if (alike == 0.0) return null to "non si riconosce"                    // niente orecchie inventate: potrebbero finire accanto a quella vera
        val inside = BooleanArray(N * N) { zn[it] <= 0 }; var sk = 0.0; var cnt = 0; for (i in inside.indices) if (inside[i]) { sk += skin[i]; cnt++ }
        if (cnt == 0 || sk / cnt < (if (alike < SURE) SKIN else .20)) return null to "coperto"
        val known = BooleanArray(N * N) { seen[it] && z[it] < FRONT && zn[it] > .55f && bump[it] < 1f }; if (known.none { it }) return null to "superficie mancante"
        base = Fields.membrane(z, known, N, N); bump = FloatArray(N * N) { if (seen[it]) z[it] - base[it] else 0f }
        // l'orecchio di prima, dove sborda da quello nuovo: lì la toppa si allarga fino a coprirlo tutto
        val was = BooleanArray(N * N) { seen[it] && bump[it] > .28f && bump[it] < 3.2f && skin[it] > .3f && zn[it] < .75f }
        val lab = Fields.label(BooleanArray(N * N) { was[it] || inside[it] }, N, N); val good = HashSet<Int>(); for (i in inside.indices) if (inside[i]) good.add(lab[i])
        val wide = Fields.boxMax(FloatArray(N * N) { if (was[it] && lab[it] in good) 1f else 0f }, N, N, 2); val old = BooleanArray(N * N) { wide[it] > .5f }
        val ok = BooleanArray(N * N) { seen[it] && (if (inside[it]) bump[it] < 3.2f else bump[it] < .9f && !old[it]) }                                // quello che gli sta davanti non è suo
        val b2 = FloatArray(N * N) { if (ok[it]) bump[it] else 0f }
        val ow = Fields.gauss(FloatArray(N * N) { if (old[it] && !inside[it]) 1f else 0f }, N, N, 3f)
        val tight = FloatArray(N * N) { (zn[it] * (TIGHT + (.95 - TIGHT) * (ow[it] * 2.0).coerceIn(0.0, 1.0))).toFloat() }
        val hs = ArrayList<Double>(); val hm = ArrayList<Double>(); for (i in 0 until m.bump.size / 3) if (m.bump[i * 3 + 2] > .6) { hs.add(m.bump[i * 3 + 2]); hm.add(at(b2, pose.tx(m.bump[i * 3], m.bump[i * 3 + 1]), pose.ty(m.bump[i * 3], m.bump[i * 3 + 1]))) }
        val high = (Fields.percentile(hm.toDoubleArray(), 75.0) / Fields.percentile(hs.toDoubleArray(), 75.0)).coerceIn(.65, 1.45); val size = (pose.sx + pose.sy) / 2
        val top = min(3.2, 1.75 * high * size + .6).toFloat(); val roof = FloatArray(N * N) { if (inside[it] || old[it]) top else .9f }           // più in fuori dell'orecchio nuovo c'è altro
        // ---- la forma, posata, e i colori: quelli dell'orecchio che c'era, senza le pieghe dipinte; in fondo la pelle è più rossa e in ombra
        val ground = FloatArray(N * N) { if (ok[it] && !inside[it]) z[it] else base[it] }
        val nice = BooleanArray(N * N) { inside[it] && ok[it] && skin[it] > .5f }.let { a -> if (a.any { it }) a else BooleanArray(N * N) { inside[it] && ok[it] } }; if (nice.none { it }) return null to "coperto"
        val mid = DoubleArray(3) { c -> Fields.median(nice.indices.filter { nice[it] }.map { col[c][it].toDouble() }.toDoubleArray()) }
        val broad = Fields.membrane(col, nice, N, N).let { a -> Array(3) { c -> Fields.gauss(FloatArray(N * N) { ln(a[c][it] + 1e-3f) }, N, N, 9f) } }
        val about = Fields.membrane(col, BooleanArray(N * N) { ok[it] && zn[it] > .04f && b2[it] < .45f }.let { a -> if (a.any { it }) a else ok }, N, N)
        val n = m.n; val v = DoubleArray(n * 3); val e = DoubleArray(n); val c = FloatArray(n * 3)
        for (i in 0 until n) {
            val x = pose.tx(m.P[i * 3], m.P[i * 3 + 1]); val y = pose.ty(m.P[i * 3], m.P[i * 3 + 1]); e[i] = if (m.inner[i]) 0.0 else at(tight, x, y)
            val h = at(base, x, y) + m.P[i * 3 + 2] * high * size; val q = sm((e[i] - .30) / .45)
            v[i * 3] = x; v[i * 3 + 1] = y; v[i * 3 + 2] = h * (1 - q) + at(ground, x, y) * q + Fields.interp(e[i], doubleArrayOf(.72, .90, .97, 1.10), doubleArrayOf(.0, .004, .0, -.05))
            val li = .30 + .70 * (m.light[i] / .85).coerceIn(0.0, 1.0); val r = sm(e[i] / .25)
            for (a in 0..2) { val own = (.5 * exp(at(broad[a], x, y)).coerceIn(0.0, 1.0) + .5 * mid[a]) * doubleArrayOf(1.03, .97, .96)[a] * li.pow(doubleArrayOf(.70, 1.05, 1.10)[a]); c[i * 3 + a] = (own * (1 - r) + at(about[a], x, y) * r).coerceIn(0.0, 1.0).toFloat() }
        }
        val keep = (0 until m.T.size / 3).filter { t -> min(e[m.T[t * 3]], min(e[m.T[t * 3 + 1]], e[m.T[t * 3 + 2]])) < 1.06 }
        val id = IntArray(n) { -1 }; var cn = 0; val f = IntArray(keep.size * 3); for ((q, t) in keep.withIndex()) for (a in 0..2) { val i = m.T[t * 3 + if (sign > 0) a else 2 - a]; if (id[i] < 0) id[i] = cn++; f[q * 3 + a] = id[i] }
        val V = FloatArray(cn * 3); val C = FloatArray(cn * 3); val from = IntArray(cn)
        for (i in 0 until n) if (id[i] >= 0) { val g = EyeFaces.back(fc.R, sign * (v[i * 3 + 2] * k + ez), v[i * 3 + 1] * k + ey, -(v[i * 3] * k + ex)); val o = id[i]; from[o] = i; for (a in 0..2) { V[o * 3 + a] = g[a].toFloat(); C[o * 3 + a] = c[i * 3 + a] } }
        val nor = Body.normals(V, f)
        for (o in 0 until cn) {        // vicino al bordo la luce la prende come la pelle di prima
            val i = from[o]; val r = sm((e[i] - .55) / .35); if (r <= 0) continue
            val g = ((v[i * 3 + 1] + HALF) / STEP + .5).toInt().coerceIn(0, N - 1) * N + ((v[i * 3] + HALF) / STEP + .5).toInt().coerceIn(0, N - 1); if (!s.seen(g)) continue
            val h = DoubleArray(3) { b.read(b.nor, s, g, it).toDouble() }; val dot = (0..2).sumOf { h[it] * nor[o * 3 + it] }; if (dot <= .2 || sqrt(h.sumOf { it * it }) <= .5) continue
            val x = DoubleArray(3) { nor[o * 3 + it] * (1 - r) + h[it] * r }; val len = max(sqrt(x.sumOf { it * it }), 1e-9); for (a in 0..2) nor[o * 3 + a] = (x[a] / len).toFloat()
        }
        fun edge(x: Double, y: Double) = if (abs(x) < HALF && abs(y) < HALF) at(tight, x, y) else 9.0
        val skinT = IntArray(keep.size * 3) { m.T[keep[it / 3] * 3 + it % 3] }
        val graft = Graft(Sheet(v, skinT, FloatArray(c.size) { toScreen(c[it]) }).only { true }, ::edge, { x, y -> at(ground, x, y) }, 5.6 * pose.sy, k, sign, ex, ey, ez)
        val cut = LayeredEyes.Cut(b, side, tri, .06, ::edge) { x, y, h -> val g = at(base, x, y); h > g - 1.1 && h - g < at(roof, x, y) }
        val name = if (l == 0) "destro" else "sinistro"
        return Made(EyePiece("Orecchio $name$tag", V, f, nor, EyeMaterial("Orecchio", rough = .72f, twoSided = true), col = C), cut.gone, cut, side, { x, y, h -> if (sign * x - ez < -3.5 * k) 9.0 else edge((-h - ex) / k, (y - ey) / k) },
            "alto %.1f cm, largo %.1f, sporge %.1f, somiglia %.2f".format(java.util.Locale.ROOT, 5.6 * pose.sy, 3.1 * pose.sx, 1.75 * high * size, alike), pose.x + help, alike, graft) to ""
    }
}
