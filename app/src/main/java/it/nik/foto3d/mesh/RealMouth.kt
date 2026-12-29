package it.nik.foto3d.mesh

import it.nik.foto3d.mesh.Fields.smooth
import it.nik.foto3d.mesh.MouthFit.ALL
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * La bocca vera su un modello a colori, tutta sul telefono: il motore la dipinge su una superficie impastata, qui si rifà con la forma di una bocca vera
 * ([MouthMold]) nella posa e coi colori della foto. Labbra con solchi e umido, e se è aperta denti, gengive, lingua e fondo, pezzi separati. Sul PC lo stesso
 * lavoro lo fa server/bocca.py: chi cambia una misura qui la cambia anche là. Misure in larghezze di bocca [W]: una bocca vera è larga 5 cm.
 */
internal object RealMouth {
    private const val COVER = .16           // quanto può stare più avanti del viso quello che c'è al posto della bocca: oltre è una mano, un fiore, una mascherina
    private const val SWOLLEN = .40         // lo stesso, se nella foto le labbra si vedono bene: è il motore che l'ha fatta gonfia
    private const val WIDE = 1024           // pixel della texture

    class Made(val pieces: List<EyePiece>, val gone: List<Int>, val cut: LayeredEyes.Cut, val open: Double, val note: String, val patch: Patch, val inner: List<Inner>)

    private fun bell(x: Double, c: Double, l: Double) = exp(-((x - c) / l) * ((x - c) / l))
    private fun lerp(x: Double, xs: DoubleArray, ys: DoubleArray) = Fields.interp(x, xs, ys)

    /** Il viso del modello attorno alla bocca su una griglia: quota, colore, normale e quanto si è lontani dalle labbra ([e]: 0 bordo del rosso, 1 fine zona). */
    private class Around(val n: Int, val x0: Double, val y0: Double, val step: Double, val z: FloatArray, var e: FloatArray, val col: Array<FloatArray>, val nor: Array<FloatArray>,
                         val clean: BooleanArray, val C: DoubleArray, val cx: Double, val cy: Double, val end: Double, val tight: BooleanArray?, val flat: FloatArray?) {
        /** Come [e], per togliere la pelle vecchia: fra naso e labbro va via tutta. */
        var off = e
        /** Dove il naso rifatto ha già messo la pelle nuova: lì la rampa del motore ([flat]) si toglie anche se la bocca non ci arriva. */
        var done: BooleanArray? = null

        fun at(a: FloatArray, x: Double, y: Double) = Fields.at(a, n, n, (x - x0) / step, (y - y0) / step).toDouble()
    }

    /** [nose] = dove finisce la pelle del naso rifatto: la bocca si ferma un filo prima. */
    private fun around(b: Body, w: FloatArray, tri: IntArray, C: DoubleArray, W: Double, p: DoubleArray, sharp: ((FloatArray, FloatArray) -> FloatArray)?, R: DoubleArray, nose: RealNose.Zone?): Around? {
        val cx = (0 until 74).sumOf { C[it * 2] } / 74; val cy = (0 until 74).sumOf { C[it * 2 + 1] } / 74; val st = W / 115; val semi = 1.02 * W
        val n = (2 * semi / st).toInt() + 1; val x0 = cx - semi; val y0 = cy - semi; val nn = n * n; val fr = b.front(w, tri, x0, y0, st, n)
        val top = (0 until 74).maxOf { C[it * 2 + 1] }; val low = (0 until 74).minOf { C[it * 2 + 1] }; val ny = p[MouthFit.NOSE * 3 + 1]; val my = p[MouthFit.CHIN * 3 + 1]
        // fin dove si può arrivare: sotto al naso e sopra al mento
        val su0 = if (ny.isFinite()) (.86 * (ny - top) / W).coerceIn(.10, .36) else .25; val giu = if (my.isFinite()) (.70 * (low - my) / W).coerceIn(.12, .40) else .30
        val inside = BooleanArray(nn); val far = FloatArray(nn)
        Fields.par(n) { j -> val y = y0 + st * j
            for (i in 0 until n) {
                val x = x0 + st * i; var d = 1e30; var c = 0
                for (k in 0 until 74) { val a = C[k * 2] - x; val e = C[k * 2 + 1] - y; val q = a * a + e * e; if (q < d) { d = q; c = k } }
                d = sqrt(d); val v = (y - C[c * 2 + 1]) / max(d, 1e-9 * W)
                val nose = smooth((.62 - abs(x - cx) / W) / .25); val su = su0 * nose + max(su0, .30) * (1 - nose)            // di fianco al naso si può salire di più
                val r = .36 + v.coerceIn(0.0, 1.0).pow(1.5) * (su - .36) + (-v).coerceIn(0.0, 1.0).pow(1.5) * (giu - .36)
                val k = j * n + i; inside[k] = EyeParts.inside(C, x, y); far[k] = (d / W / r).toFloat()
            } }
        val g = Fields.gauss(FloatArray(nn) { if (inside[it]) 0f else far[it] }, n, n, 2f); val e = FloatArray(nn) { if (inside[it]) -far[it] else g[it] }
        var end = 1.0; var tight: BooleanArray? = null
        if (nose != null) {            // la toppa arriva fino al naso alla stessa quota (.96: lì finisce di stare sopra), e scende solo quando gli è sotto: sennò fra i due resta un solco
            val wide = (0 until 74).minOf { abs(nose.far(C[it * 2], C[it * 2 + 1])) }.coerceIn(.05 * W, .30 * W); end = 1.14; val t = BooleanArray(nn)
            Fields.par(n) { j -> for (i in 0 until n) { val k = j * n + i; if (inside[k]) continue; val x = x0 + st * i; val y = y0 + st * j; val d = nose.far(x, y)
                e[k] = max(e[k], (if (d < 0) .96 + .18 * min(-d / (.03 * W), 9.0) else .96 - d / wide).toFloat())
                var c = 1e30; for (q in 0 until 74) { val a = C[q * 2] - x; val b1 = C[q * 2 + 1] - y; c = min(c, a * a + b1 * b1) }; t[k] = abs(d) + sqrt(c) < .20 * W || (d < 0 && d > -.04 * W) } }
            tight = t
        }
        val c0 = Fields.median(ALL.map { p[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray())
        val good = BooleanArray(nn) { fr.seen(it) && abs(fr.z[it] - c0) < 1.1 * W }; var all = 0; var ok = 0
        for (k in 0 until nn) if (e[k] > 0 && e[k] < 1) { all++; if (good[k]) ok++ }
        if (ok < .75 * all) return null
        var z = Fields.membrane(FloatArray(nn) { if (good[it]) fr.z[it] else c0.toFloat() }, good, n, n); val med = Fields.median(z, n, n, 9)
        val spike = BooleanArray(nn) { abs(z[it] - med[it]) > .03 * W }; z = FloatArray(nn) { if (spike[it]) med[it] else z[it] }
        val flat = if (nose == null) null else RealNose.straighten(z, n, x0, y0, st, (0 until 74).filter { C[it * 2 + 1] >= cy - 1e-9 }.sortedBy { C[it * 2] }.let { s -> DoubleArray(s.size * 2) { C[s[it / 2] * 2 + it % 2] } }, p)
        if (flat != null) for (k in 0 until nn) if (flat[k] > .02 * W) tight!![k] = true          // la rampa del motore va via tutta
        if (nose != null) {            // fra naso e labbro c'è poco posto, e la pelle del motore lì ha le labbra impastate: si va dritti dall'uno all'altro
            val h = FloatArray(nn) { nose.high(x0 + st * (it % n), y0 + st * (it / n)) }; val broad = Fields.gauss(z, n, n, 5f)           // la forma larga resta quella del motore: tirando dritto fra gli orli il labbro si sgonfierebbe
            val m = Fields.membrane(FloatArray(nn) { (if (h[it].isNaN()) z[it] else h[it]) - broad[it] }, BooleanArray(nn) { !h[it].isNaN() || !(tight!![it] || inside[it]) }, n, n); z = FloatArray(nn) { broad[it] + m[it] }
        }
        val clean = BooleanArray(nn) { k -> val x = k % n; good[k] && !spike[k] && !(x > 0 && spike[k - 1]) && !(x < n - 1 && spike[k + 1]) && !(k >= n && spike[k - n]) && !(k < nn - n && spike[k + n]) }
        val col = Array(3) { c -> FloatArray(nn) { if (fr.seen(it)) b.read(b.col, fr, it, c).coerceIn(0f, 1f) else 0f } }
        val nor = Array(3) { c -> FloatArray(nn) { if (fr.seen(it)) b.read(b.nor, fr, it, c) else 0f } }
        if (sharp != null) {            // i colori della foto a piena risoluzione, se ci sono
            val on = (0 until nn).filter { clean[it] }; val q = FloatArray(on.size * 3)
            for ((i, k) in on.withIndex()) EyeFaces.back(R, x0 + st * (k % n), y0 + st * (k / n), z[k].toDouble()).forEachIndexed { c, v -> q[i * 3 + c] = v.toFloat() }
            val s = sharp(q, FloatArray(q.size) { col[it % 3][on[it / 3]] }); for ((i, k) in on.withIndex()) for (c in 0..2) col[c][k] = s[i * 3 + c].coerceIn(0f, 1f)
        }
        for (c in 0..2) for (k in 0 until nn) if (!clean[k]) col[c][k] = 0f
        return Around(n, x0, y0, st, z, e, Fields.membrane(col, clean, n, n), nor, clean, C, cx, cy, end, tight, flat).also { a -> if (nose != null) a.done = BooleanArray(nn) { !nose.high(x0 + st * (it % n), y0 + st * (it / n)).isNaN() } }
    }

    /** Le labbra posate: punti fitti [P], normali [N], quanto sono dentro [lab], e la differenza di quota [D] fra viso e stampo. */
    private class Laid(val P: DoubleArray, val N: FloatArray, val lab: DoubleArray, val up: DoubleArray, val turn: DoubleArray, val e: FloatArray, val own: FloatArray, val D: FloatArray)

    private fun normals(P: DoubleArray, T: IntArray) = Body.normals(FloatArray(P.size) { P[it].toFloat() }, T)
    private val NOTHING = FloatArray(0)
    /** La superficie davanti di una forma qualsiasi, su una griglia. */
    fun raster(P: DoubleArray, T: IntArray, x0: Double, y0: Double, st: Double, n: Int): Body.Front { val v = FloatArray(P.size) { P[it].toFloat() }; return Body(v, T, NOTHING, NOTHING, NOTHING_I).front(v, null, x0, y0, st, n) }
    private val NOTHING_I = IntArray(0)
    inline fun keep(T: IntArray, ok: (Int) -> Boolean): IntArray { val o = IntList(T.size); for (t in 0 until T.size / 3) if (ok(T[t * 3]) && ok(T[t * 3 + 1]) && ok(T[t * 3 + 2])) { o.add(T[t * 3]); o.add(T[t * 3 + 1]); o.add(T[t * 3 + 2]) }; return o.toArray() }

    /** I triangoli coi tre punti [ok], e quelli con almeno uno [near]: a cavallo del bordo finiscono sotto alla pelle vecchia. */
    inline fun some(T: IntArray, ok: (Int) -> Boolean, near: (Int) -> Boolean): IntArray { val o = IntList(T.size); for (t in 0 until T.size / 3) { val a = T[t * 3]; val b = T[t * 3 + 1]; val c = T[t * 3 + 2]; if ((ok(a) && ok(b) && ok(c)) || near(a) || near(b) || near(c)) { o.add(a); o.add(b); o.add(c) } }; return o.toArray() }

    /** Le forme che nella media di tante scansioni si spianano, dalla tavola dei piani: quanto spostare un punto lungo la sua normale. */
    private fun sculpt(x: Double, y: Double, lab: Double, up: Double, turn: Double, W: Double, nx: Double, ny: Double, cx: Double, cy: Double): Double {
        val su = up.coerceIn(0.0, 1.0); val giu = (-up).coerceIn(0.0, 1.0); val out = max(-lab, 0.0); val side = (min(turn, 1 - turn) / .10).coerceIn(0.0, 1.0)        // agli angoli si spegne tutto
        fun full(a: Double, b: Double) = smooth((lab - a) / .22) * smooth((b - lab) / .22)
        var h = (.0058 * su + .0016 * giu) * bell(out, .012, .024) * side * (if (lab > 0) exp(-(lab / .10) * (lab / .10)) else 1.0)              // l'orlo chiaro attorno al rosso
        h += su * full(.25, 1.05) * (.0150 * bell(turn, .5, .055) - .0050 * (bell(turn, .385, .05) + bell(turn, .615, .05)))                         // il tubercolo
        h += giu * full(.05, 1.0) * (.0140 * (bell(turn, .365, .085) + bell(turn, .635, .085)) - .0060 * bell(turn, .5, .030))                      // i due cuscinetti
        if (nx.isFinite() && lab < 0) {        // il filtro: un solco fra due colonne, dai picchi dell'arco di Cupido alla base del naso
            val t = ((y - cy) / max(ny - cy, 1e-9)).coerceIn(0.0, 1.0); val u = (x - (cx + (nx - cx) * t)) / W; val col = .098 - .030 * t
            h += su * smooth(out / .03) * smooth((.98 - t) / .25) * (.0065 * (bell(u, col, .026) + bell(u, -col, .026)) - .0110 * bell(u, 0.0, .045))
        }
        return h * W
    }

    /** La bocca adattata [V] posata sul viso. */
    private fun lay(m: MouthMold, V: DoubleArray, g: Around, W: Double, nx: Double, ny: Double): Laid {
        val T = m.face.tris; val P = m.face.fine(V, 3); val np = P.size / 3; val n = g.n; val nn = n * n
        fun one(a: FloatArray) = m.face.fine(DoubleArray(a.size) { a[it].toDouble() }, 1)
        val lab = one(m.lip); val up = one(m.up); val turn = one(m.turn)
        // fin dove arriva la toppa: dove lo stampo finisce prima della zona (labbro tirato su fin sotto al naso) conta il suo orlo
        val seen = raster(P, keep(T) { lab[it] < .5 }, g.x0, g.y0, g.step, n); val hole = Fields.label(BooleanArray(nn) { !seen.seen(it) }, n, n); val out = java.util.TreeSet<Int>()
        for (i in 0 until n) for (k in intArrayOf(i, nn - 1 - i, i * n, i * n + n - 1)) if (hole[k] > 0) out.add(hole[k])
        val outer = BooleanArray((hole.maxOrNull() ?: 0) + 1).also { a -> out.forEach { a[it] = true } }; val full = BooleanArray(nn) { hole[it] == 0 || !outer[hole[it]] }; val rim = Fields.depth(full, n, n)
        g.e = FloatArray(nn) { max(g.e[it], if (full[it]) (1 - max(rim[it] * g.step / W - .012, 0.0) / .30).toFloat() else 1.2f) }
        g.off = g.tight.let { t -> if (t == null) g.e else FloatArray(nn) { if (t[it] && full[it] && g.e[it] < 1.10f) .5f else g.e[it] } }
        val zt = raster(P, keep(T) { lab[it] < 0 }, g.x0, g.y0, g.step, n); val known = BooleanArray(nn) { zt.seen(it) && g.e[it] > .42f && g.e[it] < 1.12f && g.clean[it] }
        var D = Fields.membrane(FloatArray(nn) { if (known[it]) g.z[it] - zt.z[it] else 0f }, known, n, n); val soft = Fields.gauss(D, n, n, 3f)
        D = FloatArray(nn) { D[it] + (soft[it] - D[it]) * (1 - smooth((g.e[it] - .55) / .30)).toFloat() }
        for (i in 0 until np) P[i * 3 + 2] += g.at(D, P[i * 3], P[i * 3 + 1])
        // le forme, dove è labbra e poco attorno
        var N = normals(P, T); var e = FloatArray(np) { g.at(g.e, P[it * 3], P[it * 3 + 1]).toFloat() }
        for (i in 0 until np) { val h = sculpt(P[i * 3], P[i * 3 + 1], lab[i], up[i], turn[i], W, nx, ny, g.C[0], g.C[1]) * (1 - smooth((e[i] - .45) / .40)); for (c in 0..2) P[i * 3 + c] += N[i * 3 + c] * h }
        // vicino al bordo della toppa la pelle è quella del modello, e l'orlo le passa sotto
        val xs = doubleArrayOf(.70, .90, .96, 1.02); val ys = doubleArrayOf(.0, .0016, .0, -.007)
        e = FloatArray(np) { g.at(g.e, P[it * 3], P[it * 3 + 1]).toFloat() }
        for (i in 0 until np) if (lab[i] < 0 && e[i] > .5f) { val k = smooth((e[i] - .55) / .30); P[i * 3 + 2] = P[i * 3 + 2] * (1 - k) + g.at(g.z, P[i * 3], P[i * 3 + 1]) * k + W * lerp(e[i].toDouble(), xs, ys) }
        N = normals(P, T); val own = FloatArray(np * 3) { g.at(g.nor[it % 3], P[it / 3 * 3], P[it / 3 * 3 + 1]).toFloat() }
        val used = BooleanArray(np); for (i in T) used[i] = true; for (i in 0 until np) if (!used[i]) lab[i] = 9.0        // denti, gengive e lingua stanno nello stesso elenco di punti ma non sono labbra
        return Laid(P, N, lab, up, turn, e, own, D)
    }

    // ------------------------------------------------------------------ i colori e le mappe
    /** Rumore liscio 0-1 con [fx]×[fy] celle. */
    class Noise(r: Random, val fx: Int, val fy: Int) {
        private val w = fx + 4; private val h = fy + 4; private val a = FloatArray(w * h) { r.nextFloat() }
        fun at(u: Double, v: Double) = Fields.at(a, w, h, 1 + u.coerceIn(0.0, 1.0) * fx, 1 + v.coerceIn(0.0, 1.0) * fy).toDouble()
    }
    private fun light(c: Float) = toLight(c.coerceIn(0f, 1f))
    fun few(n: Int, most: Int = 40000, ok: (Int) -> Boolean): IntArray { val o = IntList(1024); var c = 0; for (i in 0 until n) if (ok(i)) c++; val st = max(1, c / most); var q = 0; for (i in 0 until n) if (ok(i) && q++ % st == 0) o.add(i); return o.toArray() }
    fun med(k: IntArray, f: (Int) -> Double) = Fields.median(DoubleArray(k.size) { f(k[it]) })

    private class Skin(val col: Pixels, val bump: Pixels, val wet: Pixels, val gain: DoubleArray, val from: Boolean)

    /** Le tre texture della pelle nuova: colore, rilievo fine, umido; e quanto cambia la luce dalla foto al modello. */
    private fun paint(m: MouthMold, a: Laid, g: Around, W: Double, open: Boolean, photo: Pixels?, ph: EyeFaces.InPhoto?, plane: MouthPhoto.Plane?, qm: DoubleArray, change: DoubleArray?, seed: Long): Skin {
        val L = WIDE; val H = (WIDE * m.tall).roundToInt(); val nn = L * H; val px = L / 1536.0; val T = m.face.tris; val rnd = Random(seed * 7919 + 11)
        // quale triangolo sta sotto ogni pixel, e in che punto
        val flat = DoubleArray(m.uv.size / 2 * 3) { when (it % 3) { 0 -> m.uv[it / 3 * 2] * L.toDouble(); 1 -> m.uv[it / 3 * 2 + 1] * H.toDouble(); else -> 0.0 } }
        val s = raster(flat, T, .5, .5, 1.0, L); val on = BooleanArray(nn) { s.seen(it) }
        fun pix(k: Int, f: (Int) -> Double): Double { val t = s.tri[k] * 3; val u = s.w1[k]; val v = s.w2[k]; return u * f(T[t]) + v * f(T[t + 1]) + (1 - u - v) * f(T[t + 2]) }
        fun map(empty: Float, f: (Int) -> Float): FloatArray { val o = FloatArray(nn); Fields.par(H) { j -> for (i in j * L until (j + 1) * L) o[i] = if (on[i]) f(i) else empty }; return o }
        val lab = map(0f) { k -> pix(k) { a.lab[it] }.toFloat() }; val turn = map(0f) { k -> pix(k) { a.turn[it] }.toFloat() }; val up = map(0f) { k -> pix(k) { a.up[it] }.toFloat() }
        val X = map(0f) { k -> pix(k) { a.P[it * 3] }.toFloat() }; val Y = map(0f) { k -> pix(k) { a.P[it * 3 + 1] }.toFloat() }; val Z = map(0f) { k -> pix(k) { a.P[it * 3 + 2] }.toFloat() }
        val e = map(2f) { g.at(g.e, X[it].toDouble(), Y[it].toDouble()).toFloat() }
        val mod = Array(3) { c -> map(0f) { light(g.at(g.col[c], X[it].toDouble(), Y[it].toDouble()).toFloat()) } }
        fun corner(k: Int) = min(turn[k], 1 - turn[k]).toDouble()
        // ---- dalla foto
        var fot: Array<FloatArray>? = null; var fid = FloatArray(0); var gain = doubleArrayOf(1.0, 1.0, 1.0); var base0: DoubleArray? = null
        val lens = if (photo != null && ph != null && plane != null) MouthPhoto.lens(ph, plane, qm, a.P, a.N, W) else null
        if (lens != null) {
            val shot = MouthPhoto.read(photo!!, on, L, H, MouthPhoto.far(ph!!.px, 61, 291) / (L * .47)) { k, c -> if (c == 0) lens.x(X[k].toDouble(), Y[k].toDouble(), Z[k].toDouble()) else lens.y(X[k].toDouble(), Y[k].toDouble(), Z[k].toDouble()) }
            if (shot != null) {
                val f0 = shot.c; val (vx, vy, vz) = lens.look
                val d0 = map(0f) { k -> val cs = pix(k) { a.N[it * 3] * vx + a.N[it * 3 + 1] * vy + a.N[it * 3 + 2] * vz }; if (shot.ok[k]) smooth((cs - .12) / .38).toFloat() else 0f }
                // la parte che la foto non vede bene la presta l'altra metà della bocca (la texture è simmetrica)
                fid = FloatArray(nn); val ff = Array(3) { FloatArray(nn) }
                Fields.par(H) { j -> for (i in 0 until L) { val k = j * L + i; val o = j * L + L - 1 - i; val fs = d0[o] * .92; val w = (fs - d0[k]).coerceIn(0.0, 1.0) * smooth((.55 - d0[k]) / .35); val r = (d0[k] / max(d0[k] + w, 1e-6)).toFloat()
                    for (c in 0..2) ff[c][k] = f0[c][k] * r + f0[c][o] * (1 - r); fid[k] = max(d0[k].toDouble(), fs).toFloat() } }
                // la luce: la pelle attorno deve venire come quella del modello
                val skin = BooleanArray(nn) { on[it] && e[it] > .30f && e[it] < .97f && fid[it] > .6f && max(ff[0][it], max(ff[1][it], ff[2][it])) > .004f && max(mod[0][it], max(mod[1][it], mod[2][it])) > .004f }; val some = few(nn) { skin[it] }
                if (skin.count { it } > 2000 * px * px) {
                    // il pareggio è locale ma largo (un quinto di bocca): segue la luce della stanza, non le pieghe e i peli
                    val dif = Array(3) { c -> val p1 = Fields.gauss(mod[c], L, H, (6 * px).toFloat()); val p2 = Fields.gauss(ff[c], L, H, (6 * px).toFloat()); FloatArray(nn) { ln(max(p1[it], 2e-3f)) - ln(max(p2[it], 2e-3f)) } }
                    val mid = change ?: DoubleArray(3) { c -> med(some) { dif[c][it].toDouble() } }; val r8 = 8; val w8 = (L + r8 - 1) / r8; val h8 = (H + r8 - 1) / r8
                    val wide = a.P.let { P -> var lo = 1e30; var hi = -1e30; for (i in T) { lo = min(lo, P[i * 3]); hi = max(hi, P[i * 3]) }; hi - lo }; val sg = (.30 * W / (wide / L) / r8).toFloat()
                    fun at8(k: Int) = (k / w8 * r8) * L + k % w8 * r8
                    val den = Fields.gauss(FloatArray(w8 * h8) { if (skin[at8(it)]) 1f else 0f }, w8, h8, sg)
                    val k8 = Array(3) { c -> val t8 = Fields.gauss(FloatArray(w8 * h8) { val k = at8(it); if (skin[k]) (mid[c] + (dif[c][k] - mid[c]).coerceIn(-.40, .40)).toFloat() else 0f }, w8, h8, sg); FloatArray(t8.size) { ((t8[it] + 1e-3 * mid[c]) / (den[it] + 1e-3)).toFloat() } }
                    // sulle labbra il pareggio è uno solo: una piega scura di fianco alla bocca non deve schiarirne metà
                    for (c in 0..2) Fields.par(H) { j -> for (i in 0 until L) { val k = j * L + i; val o = smooth((e[k] + .02) / .30); val b = Fields.at(k8[c], w8, h8, (i + .5) / r8 - .5, (j + .5) / r8 - .5)
                        ff[c][k] *= exp((mid[c] * (1 - o) + b * o).coerceIn(-1.6, 1.6)).toFloat() } }
                    gain = DoubleArray(3) { exp(mid[it].coerceIn(-1.6, 1.6)) }; base0 = mid
                    val b1 = Array(3) { Fields.gauss(ff[it], L, H, (20 * px).toFloat()) }; val b2 = Array(3) { Fields.gauss(mod[it], L, H, (20 * px).toFloat()) }
                    // se non è la stessa pelle, nella foto la bocca è coperta
                    if (med(some) { k -> (0..2).sumOf { abs(toScreen(b1[it][k]) - toScreen(b2[it][k])).toDouble() } / 3 } <= .17) fot = ff
                }
            }
        }
        // ---- quello che si sa anche senza foto: pelle del modello, labbra della tinta giusta
        val pure = few(nn) { on[it] && e[it] > .42f && e[it] < 1f }; val gq = BooleanArray(g.n * g.n) { g.e[it] > .42f && g.clean[it] }
        // la pelle del modello stesa anche dove aveva dipinto la bocca (sulla griglia del viso, che è piccola)
        val spread = Array(3) { c -> FloatArray(g.n * g.n) { light(g.col[c][it]) } }.let { q -> if (gq.any { it }) Fields.membrane(q, gq, g.n, g.n) else q }
        val base = Array(3) { c -> map(0f) { g.at(spread[c], X[it].toDouble(), Y[it].toDouble()).toFloat() } }
        val tint = if (pure.isEmpty()) doubleArrayOf(.45, .25, .18) else DoubleArray(3) { c -> med(pure) { mod[c][it].toDouble() } }
        var red = doubleArrayOf(tint[0] * .80, tint[1] * .42, tint[2] * .60)
        val lips = BooleanArray(nn) { on[it] && lab[it] > 0f && lab[it] < .86f }
        val ff = fot
        if (ff != null && (0 until nn).count { lips[it] && fid[it] > .5f } > 500 * px * px) {
            val q = few(nn) { lips[it] && fid[it] > .5f && lab[it] > .12f && lab[it] < .72f }; if (q.isNotEmpty()) red = DoubleArray(3) { c -> med(q) { ff[c][it].toDouble() } }
            // le labbra sono sempre un po' più rosse della pelle: se la luce della foto dice il contrario sbaglia la luce
            val skin = if (change == null) DoubleArray(3) { c -> toLight(med(pure) { toScreen(mod[c][it]).toDouble() }.toFloat()).toDouble() } else { val f = ph!!.px
                val z = MouthPhoto.SKIN.toList().mapNotNull { x -> val i = f[x * 3].toInt(); val j = f[x * 3 + 1].toInt(); if (i in 0 until photo!!.w && j in 0 until photo.h) photo.argb[j * photo.w + i] else null }
                DoubleArray(3) { c -> exp(change[c]) * toLight(Fields.median(DoubleArray(z.size) { ((z[it] shr (16 - 8 * c)) and 255) / 255.0 }).toFloat()) } }
            // guance bruciate dal sole sono bianche: conta anche la pelle attorno alla bocca
            for ((c, k) in listOf(1 to 1.16, 2 to .80)) red[c] = min(red[c], red[0] * min(skin[c] / max(skin[0], 1e-4), tint[c] / max(tint[0], 1e-4)) / k)
            // il modello ha spesso la pelle più rossa o più gialla della foto: le labbra la seguono solo a metà
            val raw = DoubleArray(3) { red[it] / exp(base0!![it]) }; val r1 = red.average(); val r2 = raw.average(); val one = DoubleArray(3) { sqrt(max(red[it] / r1, 1e-4) * max(raw[it] / r2, 1e-4)) }
            one[2] = one[2].coerceIn(.82 * one[1], 1.25 * one[1]); val m1 = one.average(); red = DoubleArray(3) { one[it] / m1 * r1 }             // né arancio né viola
            // chiaro e scuro, solchi e macchie restano quelli della foto; la tinta è una sola, più un quarto della sua: la finestra a sinistra non la fa viola
            Fields.par(H) { j -> for (k in j * L until (j + 1) * L) if (on[k]) { val l = (ff[0][k] + ff[1][k] + ff[2][k]) / 3.0; val bl = max((base[0][k] + base[1][k] + base[2][k]) / 3.0, 1e-5); val o = smooth((lab[k] + .05) / .13)      // il rosso sfuma nella pelle, non ha un contorno netto
                for (c in 0..2) { val own = ff[c][k] / max(l, 1e-5); ff[c][k] = (l * (red[c] / r1 * .78 + own * .22) * o + l * (base[c][k] / bl * .75 + own * .25) * (1 - o)).toFloat() } } }
        }
        val n1 = Noise(rnd, 9, 3)
        val col = Array(3) { c -> map(0f) { k -> val o = smooth((lab[k] + .012) / .035); (base[c][k] * (1 - o) + red[c] * (1 + .16 * (n1.at(turn[k].toDouble(), lab[k].toDouble()) - .5)) * o).toFloat() } }
        if (ff != null) {
            // riflessi: la lucentezza la fa la luce della scena, non la texture
            for (red1 in booleanArrayOf(true, false)) { val z = few(nn) { on[it] && (if (red1) lips[it] else lab[it] <= 0f) }; if (z.isEmpty()) continue
                val lim = Fields.percentile(DoubleArray(z.size) { (ff[0][z[it]] + ff[1][z[it]] + ff[2][z[it]]) / 3.0 }, 88.0)
                for (k in 0 until nn) if (on[k] && (if (red1) lips[k] else lab[k] <= 0f)) { val l = (ff[0][k] + ff[1][k] + ff[2][k]) / 3.0; if (l > lim) { val r = ((lim + (l - lim) * .30) / max(l, 1e-6)).toFloat(); for (c in 0..2) ff[c][k] *= r } } }
            // vicino alla rima la foto prende i denti o il buio: si ripete il colore di poco prima. Su un labbro sottile un paio di pixel d'errore sono tanti
            val f = ph!!.px; val t0 = max(MouthPhoto.far(f, 0, 13), 1.0); val t1 = max(MouthPhoto.far(f, 17, 14), 1.0)
            val ok = BooleanArray(nn) { k -> if (!on[k]) false else {
                val lim = if (!open) .93 else 1 - ((2.6 / t0 * up[k].coerceIn(0f, 1f) + 2.6 / t1 * (-up[k]).coerceIn(0f, 1f)) / (corner(k) / .28).coerceIn(.35, 1.0)).coerceIn(.14, .60)           // verso gli angoli il labbro si assottiglia
                lab[k] < lim && !(open && corner(k) < .055 && lab[k] > -.02f) } }
            val i = Fields.nearest(ok, L, H)
            Fields.par(H) { j -> for (k in j * L until (j + 1) * L) if (on[k] && i[k] >= 0) { val r = (fid[i[k]] * (1 - smooth((e[k] - .06) / .34))).toFloat(); for (c in 0..2) col[c][k] = col[c][k] * (1 - r) + ff[c][i[k]] * r } }
        }
        // ---- il rilievo: solchi delle labbra, irregolari e in fila coi muscoli; pori attorno
        val wave = Noise(rnd, 14, 5); val folds = listOf(Noise(rnd, 58, 3) to .50, Noise(rnd, 104, 4) to .34, Noise(rnd, 190, 5) to .16); val strong = Noise(rnd, 11, 3); val dry = Noise(rnd, 23, 6); val fine = Noise(rnd, 150, 150)
        val grain = FloatArray(nn) { rnd.nextFloat() }.let { q -> val a1 = Fields.gauss(q, L, H, max(.6, 2.0 * px).toFloat()); val a2 = Fields.gauss(q, L, H, (4.0 * px).toFloat()); val d = FloatArray(nn) { a1[it] - a2[it] }; var v = 0.0; for (x in d) v += x * x; val sd = max(sqrt(v / nn), 1e-9).toFloat(); FloatArray(nn) { d[it] / sd } }
        val h = FloatArray(nn); val rough = FloatArray(nn) { LayeredEyes.SKIN_ROUGH }
        Fields.par(H) { j -> for (k in j * L until (j + 1) * L) if (on[k]) {
            val la = lab[k].toDouble(); val tu = turn[k].toDouble(); val vv = (la / 1.2).coerceIn(0.0, 1.0); val on1 = (wave.at(tu, vv) - .5) * .020; var so = 0.0; val su = up[k].coerceIn(0f, 1f); val giu = (-up[k]).coerceIn(0f, 1f)
            for ((q, w) in folds) so += w * (1 - abs(2 * q.at(tu + on1, vv) - 1)).pow(3.2)
            val zone = smooth(la / .16) * smooth((1.25 - la) / .30) * (corner(k) / .07).coerceIn(0.0, 1.0) * (.75 * su + 1.0 * giu)
            val hl = -.0054 * so * (.55 + .9 * strong.at(tu, vv)) * zone; val pe = fine.at((X[k] - g.cx) / (2.2 * W) + .5, (Y[k] - g.cy) / (2.2 * W) + .5) - .5
            val hs = (-.00030 * grain[k].coerceIn(0f, 2.5f) + .0009 * pe) * smooth(-la / .02) * (1 - smooth((e[k] - .40) / .45)); h[k] = ((hl + hs) * W).toFloat()
            // il colore: pelle del modello verso l'orlo, mucosa dentro, ombra dove i due labbri si toccano, solchi un filo più scuri
            val far = smooth((e[k] - .55) / .38).toFloat(); val deep = smooth((la - 1.0) / .5); val dark = exp(-max(la - 1.2, 0.0) / 1.4); val shade = 1 - (if (open) .25 else .45) * smooth((la - .84) / .16) * (corner(k) / .08).coerceIn(.25, 1.0)
            val cr = (1 + (hl / .0054) * .16).coerceIn(.6, 1.0)
            for (c in 0..2) { val x = col[c][k] * (1 - far) + mod[c][k] * far; val mu = red[c] * (if (c == 0) .72 else if (c == 1) .42 else .44) * dark; col[c][k] = ((x * (1 - deep) + mu * deep) * shade * cr).toFloat() }
            // l'umido: labbra più lucide verso la rima, bagnate dentro; asciutte nei solchi e sull'orlo
            val o = smooth((la + .01) / .08); var lr = .50 - .20 * smooth((la - .35) / .55) + .10 * so * zone + .07 * (dry.at(tu, vv) - .5); if (la > .96) lr = min(lr, .32 - .06 * smooth((la - .96) / .2))
            rough[k] = (rough[k] * (1 - o) + lr * o).coerceIn(.10, 1.0).toFloat()
        } }
        // la pendenza dei solchi nel piano della texture
        val bump = slopes(h, X, Y, Z, on, L, H, .15 * W / L, 6 * W / L, 1.2)
        fun byte(v: Double) = (v.coerceIn(0.0, 1.0) * 255 + .5).toInt()
        // fuori dalla toppa si continua il colore, così i pixel del bordo non pescano nero
        val near = Fields.nearest(on, L, H); val cc = IntArray(nn); val ww = IntArray(nn)
        Fields.par(H) { j -> for (k in j * L until (j + 1) * L) { val q = near[k]; var c = 255; for (x in 0..2) c = (c shl 8) or byte(toScreen(col[x][q].coerceIn(0f, 1f)).toDouble()); cc[k] = c; ww[k] = (255 shl 24) or (255 shl 16) or (byte(rough[q].toDouble()) shl 8) } }
        return Skin(Pixels(L, H, cc), bump, Pixels(L, H, ww), gain, ff != null)
    }

    /** La pendenza di un rilievo [h] nel piano della texture, come mappa delle normali. [lo], [hi] = quanto può essere lungo un pixel sul modello; [most] = la pendenza più forte. */
    fun slopes(h: FloatArray, X: FloatArray, Y: FloatArray, Z: FloatArray, on: BooleanArray, L: Int, H: Int, lo: Double, hi: Double, most: Double): Pixels {
        val deep = Fields.depth(on, L, H); val bump = IntArray(L * H)
        fun slope(f: FloatArray, k: Int, d: Int, a0: Boolean, a1: Boolean): Float { val p = if (a0) k - d else k; val q = if (a1) k + d else k; return (f[q] - f[p]) / (if (a0 && a1) 2 else 1) }
        fun byte(v: Double) = (v.coerceIn(0.0, 1.0) * 255 + .5).toInt()
        Fields.par(H) { j -> for (i in 0 until L) { val k = j * L + i; var nx = 0.0; var ny = 0.0
            if (deep[k] > 3) { val l = i > 0; val r = i < L - 1; val u = j > 0; val d = j < H - 1
                fun len(st: Int, a0: Boolean, a1: Boolean): Double { val x = slope(X, k, st, a0, a1).toDouble(); val y = slope(Y, k, st, a0, a1).toDouble(); val z = slope(Z, k, st, a0, a1).toDouble(); return sqrt(x * x + y * y + z * z).coerceIn(lo, hi) }
                nx = (-slope(h, k, 1, l, r) / len(1, l, r)).coerceIn(-most, most); ny = (slope(h, k, L, u, d) / len(L, u, d)).coerceIn(-most, most) }
            val nz = 1 / sqrt(1 + nx * nx + ny * ny); bump[k] = (255 shl 24) or (byte(nx * nz * .5 + .5) shl 16) or (byte(ny * nz * .5 + .5) shl 8) or byte(nz * .5 + .5) } }
        return Pixels(L, H, bump)
    }

    // ------------------------------------------------------------------ dentro
    class Inner(val name: String, val v: DoubleArray, val f: IntArray, val col: FloatArray)
    private val TONES = arrayOf(doubleArrayOf(1.0, 1.0, 1.0), doubleArrayOf(.975, .965, .94), doubleArrayOf(.945, .90, .82), doubleArrayOf(.97, .945, .89), doubleArrayOf(.96, .935, .88), doubleArrayOf(.93, .90, .85), doubleArrayOf(.90, .87, .82))

    /** Il minimo fra ogni numero e i [r] vicini per parte. */
    private fun lowest(a: DoubleArray, r: Int, wrap: Boolean) = DoubleArray(a.size) { i -> var v = 1e300; for (d in -r..r) { val q = i + d; v = min(v, a[if (wrap) Math.floorMod(q, a.size) else q.coerceIn(0, a.size - 1)]) }; v }

    /** Denti, gengive, lingua e fondo della bocca già adattati, arretrati quel che basta a non bucare le labbra. */
    private fun inside(m: MouthMold, V0: DoubleArray, a: Laid, g: Around, W: Double, hands: DoubleArray, tooth: DoubleArray, seen: MouthPhoto.Teeth, room: Double, nose: RealNose.Zone?): List<Inner> {
        val V = V0.copyOf(); val n = m.n; val T = m.face.tris; val inner = (m.gums.used + m.teeth.used + m.tongue.used).toSortedSet().toIntArray()
        val lx = DoubleArray(74) { hands[(74 + it) * 2] }; val ly = DoubleArray(74) { hands[(74 + it) * 2 + 1] }; val lcx = lx.average(); val lcy = ly.average(); val gap = DoubleArray(148) { hands[148 + it] }
        val dz = Fields.median(DoubleArray(74) { g.at(a.D, lx[it], ly[it]) }); for (i in 0 until n) V[i * 3 + 2] += dz
        // le labbra davanti, su una griglia fitta: i denti stanno dietro a questa
        val N = 2 * g.n - 1; val st = g.step / 2
        fun sheet(ok: (Int) -> Boolean): (Double, Double) -> Double { val s = raster(a.P, keep(T, ok), g.x0, g.y0, st, N)
            return { x, y -> val u = (x - g.x0) / st; val v = (y - g.y0) / st; val i = floor(u).toInt(); val j = floor(v).toInt()
                if (i < 0 || j < 0 || i >= N - 1 || j >= N - 1) Double.NaN else { val k = j * N + i; if (s.seen(k) && s.seen(k + 1) && s.seen(k + N) && s.seen(k + N + 1)) Fields.at(s.z, N, N, u, v).toDouble()
                    else { val q = (v + .5).toInt() * N + (u + .5).toInt(); if (s.seen(q)) s.z[q].toDouble() else Double.NaN } } } }
        val zs = sheet { a.lab[it] > -.25 && a.lab[it] < .95 }; val zg = sheet { a.lab[it] < .95 }
        fun gapAt(i: Int) = EyeParts.inside(gap, V[i * 3], V[i * 3 + 1])
        // i denti di sopra finiscono dove finiscono nella foto
        val su = m.teeth.used.filter { m.part[it] <= 14 && abs(V[it * 3] - lcx) < .10 * W }; val c = (0 until 74).filter { abs(lx[it] - lcx) < .10 * W }; val hi = c.maxOfOrNull { ly[it] } ?: lcy; val low = c.minOfOrNull { ly[it] } ?: lcy
        if (seen.cut != null && su.isNotEmpty()) {
            val d = (hi + (low - hi) * min(seen.cut, 1.04) - su.minOf { V[it * 3 + 1] }).coerceIn(-.12 * W, .08 * W); for (i in inner) V[i * 3 + 1] += d
            // se nella foto la gengiva non si vede, il dente arriva fin sotto al labbro: ognuno ha la sua altezza
            if (seen.top != null && seen.top < .12) { val edge = su.minOf { V[it * 3 + 1] }; val k = ((hi - edge + .035 * W) / (.165 * W)).coerceIn(1.0, 1.32)           // .165 = un incisivo dello stampo, dal taglio alla gengiva
                for (i in inner) if (m.still[i]) { V[i * 3 + 1] = edge + (V[i * 3 + 1] - edge) * k; if (m.part[i] == 0) V[i * 3 + 1] += .022 * W } }
        }
        val each = Array(29) { t -> if (t == 0) IntArray(0) else (0 until n).filter { m.part[it] == t }.toIntArray() }
        for (t in 1..28) for (q in intArrayOf(0, 2)) { val x = each[t]; if (x.isEmpty()) continue; val mid = x.sumOf { V[it * 3 + q] } / x.size; for (i in x) V[i * 3 + q] = mid + (V[i * 3 + q] - mid) * 1.09 }      // i denti si toccano: lo stampo li tiene un filo staccati
        // contano i denti davanti, dove hanno il labbro sopra: nell'apertura non c'è niente da bucare
        val bad = m.teeth.used.filter { abs(V[it * 3] - lcx) < .34 * W && !gapAt(it) }.map { val z = zs(V[it * 3], V[it * 3 + 1]); if (z.isNaN()) -1e9 else V[it * 3 + 2] - (z - .030 * W) }
        val back = if (bad.isEmpty()) 0.0 else Fields.percentile(bad.toDoubleArray(), 99.7).coerceIn(0.0, .14 * W); for (i in 0 until n) V[i * 3 + 2] -= back
        // niente deve uscire dalla guancia
        fun under(x: Double, y: Double, z: Double, air: Double): Double { if (EyeParts.inside(gap, x, y)) return 0.0; val s = zg(x, y).let { if (it.isNaN()) g.at(g.z, x, y) else it }; return min(0.0, s - air * W - z) }
        fun under(i: Int, air: Double) = under(V[i * 3], V[i * 3 + 1], V[i * 3 + 2], air)
        val ton = m.tongue.used.toHashSet(); val gum = m.gums.used.filter { it !in ton }.toIntArray(); val push = DoubleArray(gum.size) { under(gum[it], .045).coerceIn(-.10 * W, 0.0) }; val done = DoubleArray(gum.size)
        Fields.par(gum.size) { i -> val d = DoubleArray(gum.size) { j -> var s = 0.0; for (q in 0..2) { val e = V[gum[i] * 3 + q] - V[gum[j] * 3 + q]; s += e * e }; s }        // insieme ai vicini: un punto spinto da solo diventa una spina
            val lim = d.sortedArray()[min(8, d.size - 1)]; var s = 0.0; var k = 0; for (j in d.indices) if (d[j] <= lim) { s += push[j]; k++ }; done[i] = s / k }
        for (i in gum.indices) V[gum[i] * 3 + 2] += done[i]
        for (r in listOf(1..14, 15..28)) {             // i denti arretrano interi e tutti insieme: un'arcata non ha scalini
            val k = DoubleArray(14) { i -> val x = each[r.first + i]; if (x.isEmpty()) 0.0 else Fields.percentile(DoubleArray(x.size) { under(x[it], .03) }, 1.0).coerceIn(-.12 * W, 0.0) }; val s = Fields.gauss1(lowest(k, 2, false), 2f, false)
            for (i in 0 until 14) for (x in each[r.first + i]) V[x * 3 + 2] += s[i]
        }
        val np = a.P.size / 3; val zr = Fields.median((0 until np).filter { a.lab[it] > .9 && a.lab[it] < 1.1 }.map { a.P[it * 3 + 2] }.toDoubleArray()); val crest = ly.max()
        // una testa sottile (un bassorilievo) non ha posto per la gola: tutto si accorcia
        val short = (.80 * room / max(zr - inner.minOf { V[it * 3 + 2] }, 1e-9)).coerceIn(.15, 1.0); for (i in inner) if (V[i * 3 + 2] < zr) V[i * 3 + 2] = zr - (zr - V[i * 3 + 2]) * short
        // più in fondo c'è meno luce, ma si deve leggere: un foro nero non è una bocca
        fun dim(z: Double, k: Double) = .30 + .70 * exp(-max(zr - .10 * W - z, 0.0) / (k * W))
        val out = ArrayList<Inner>()
        // il palato sta sotto al pavimento del naso: con le narici cave si vedrebbe dentro
        val roof = if (nose == null) Double.MAX_VALUE else nose.floor - .05 * W; val from = max(crest, roof - .14 * W)
        fun flat(y: Double) = if (nose == null || y <= from) y else if (roof > from) from + (roof - from) * tanh((y - from) / max(roof - from, 1e-9)) else min(y, roof)
        for (i in inner) V[i * 3 + 1] = flat(V[i * 3 + 1])
        fun add(name: String, P: DoubleArray, T: IntArray, col: (Int, Int) -> Double) {               // i punti degli altri pezzi non servono
            val id = IntArray(P.size / 3) { -1 }; var k = 0; for (i in T) if (id[i] < 0) id[i] = k++; val v = DoubleArray(k * 3); val cc = FloatArray(k * 3)
            for (i in id.indices) if (id[i] >= 0) for (c1 in 0..2) { v[id[i] * 3 + c1] = P[i * 3 + c1]; cc[id[i] * 3 + c1] = col(i, c1).coerceIn(0.0, 1.0).toFloat() }
            out.add(Inner(name, v, IntArray(T.size) { id[T[it]] }, cc))
        }
        run {
            val X = m.teeth.fine(V, 3); val t = m.teeth.fine(DoubleArray(n) { m.lip[it].toDouble() }, 1); val up = m.teeth.fine(DoubleArray(n) { if (m.part[it] <= 14) 1.0 else 0.0 }, 1); val rnd = Random(abs(tooth[0] * 1e4).toLong()); val own = DoubleArray(29) { 1 + .012 * rnd.nextGaussian() }
            val neck = doubleArrayOf(.0, .5, 1.4); val cut = doubleArrayOf(-.9, -.2, .7)
            add("Denti", X, m.teeth.tris) { i, q -> val k = m.tooth[i]; val pos = (abs(k - (if (k <= 14) 7.5 else 21.5)) - .5).toInt().coerceIn(0, 6)                      // 0 incisivo centrale, 2 canino, 6 secondo molare
                tooth[q] * (1 - .10 * smooth((.55 - t[i]) / .4) * neck[q]) * (1 + .05 * smooth((t[i] - .80) / .2) * cut[q]) *                                                 // più caldi al colletto, vetrosi al taglio
                    dim(X[i * 3 + 2], .55) * (1 - .42 * bell(max(crest - X[i * 3 + 1], 0.0) / W, 0.0, .055) * (if (up[i] > .5) 1 else 0)) * TONES[pos][q] * own[k] }          // e l'ombra del labbro di sopra
        }
        run { val X = m.gums.fine(V, 3); val c1 = doubleArrayOf(.54, .185, .175); add("Gengive", X, m.gums.tris) { i, q -> c1[q] * dim(X[i * 3 + 2], .50) } }
        run {        // papille: piccole, più rade verso il solco di mezzo; la patina chiara sta sul dorso
            val X = m.tongue.fine(V, 3); val T1 = m.tongue.tris; val nor = normals(X, T1); val rnd = Random(7); val a1 = Noise(rnd, 74, 118); val a2 = Noise(rnd, 33, 52); val c1 = doubleArrayOf(.50, .150, .150); val c2 = doubleArrayOf(.2, 1.0, .9); val k = X.size / 3; val pap = DoubleArray(k); val top = DoubleArray(k); val x = DoubleArray(k)
            for (i in 0 until k) { val u = (X[i * 3] - lcx) / W; val v = (zr - X[i * 3 + 2]) / (1.6 * W); x[i] = abs(u); pap[i] = a1.at(u + .5, v) * .6 + a2.at(u + .5, v) * .4 - .5; top[i] = smooth(nor[i * 3 + 1] / .6)
                val h = .011 * W * pap[i] * top[i] * (1 - .7 * bell(x[i], 0.0, .030)); for (q in 0..2) X[i * 3 + q] += nor[i * 3 + q] * h }
            add("Lingua", X, T1) { i, q -> c1[q] * (1 - .22 * bell(x[i], 0.0, .030) + .30 * pap[i] * top[i]) * (1 + .10 * top[i] * c2[q]) * dim(X[i * 3 + 2], .60) }
        }
        // il fondo: parte dal giro più interno delle labbra, si allarga dietro ai denti (è lì che stanno le guance) e si chiude in gola
        val lat = max(.66 * W, inner.maxOf { abs(V[it * 3] - lcx) } + .05 * W); val rise = max(.46 * W, inner.maxOf { V[it * 3 + 1] } - lcy + .06 * W); val fall = max(.46 * W, lcy - inner.minOf { V[it * 3 + 1] } + .06 * W); val throat = (zr - inner.minOf { V[it * 3 + 2] }) / W + .05
        val rows = listOf(doubleArrayOf(.0, .0, 1.0), doubleArrayOf(.03, .25, 1.0), doubleArrayOf(.08, .75, 1.0), doubleArrayOf(.20, 1.0, 1.0), doubleArrayOf(.35 * throat, 1.0, 1.0), doubleArrayOf(.75 * throat, 1.0, .95), doubleArrayOf(.95 * throat, 1.0, .7), doubleArrayOf(throat, 1.0, .02))
        val v = DoubleArray(rows.size * 74 * 3); val cc = FloatArray(v.size); val wall = doubleArrayOf(.17, .040, .038)
        for ((r, q) in rows.withIndex()) { val (av, mix, tight) = q
            for (k in 0 until 74) { val s = m.rings[k] * 3; val f = PI * (1 - m.edgeAt[k]); val o = (r * 74 + k) * 3
                v[o] = a.P[s] * (1 - mix) + (lcx + cos(f) * lat * tight) * mix; v[o + 1] = a.P[s + 1] * (1 - mix) + (lcy + (if (m.upper[k]) rise else -fall) * sin(f) * tight) * mix; v[o + 2] = a.P[s + 2] * (1 - mix) + zr * mix - av * W; if (av > .05) v[o + 1] = flat(v[o + 1])
                for (c1 in 0..2) cc[o + c1] = (wall[c1] * (.16 + .84 * exp(-av / .45))).toFloat() }
            if (av > 0) { val s = Fields.gauss1(lowest(DoubleArray(74) { val o = (r * 74 + it) * 3; under(v[o], v[o + 1], v[o + 2], .10 * min(1.0, av / .08)) }, 3, true), 2.5f, true); for (k in 0 until 74) v[(r * 74 + k) * 3 + 2] += s[k] } }
        val f = IntList(rows.size * 74 * 6); for (r in 0 until rows.size - 1) for (k in 0 until 74) { val p = r * 74 + k; val p1 = r * 74 + (k + 1) % 74; for (x in intArrayOf(p, p1, p + 74, p1, p1 + 74, p + 74)) f.add(x) }
        out.add(Inner("Fondo", v, f.toArray(), cc))
        return out
    }

    // ------------------------------------------------------------------ tutto insieme
    /** Quanto quello che c'è al posto della bocca sta più avanti di dove dovrebbe, in larghezze di bocca. */
    private fun ahead(q: DoubleArray, expect: DoubleArray): Double {
        val e = DoubleArray(468) { q[it * 3 + 2] - expect[it * 3 + 2] }; val m = Fields.median(e.filter { it.isFinite() }.toDoubleArray())
        val k = ALL.map { e[it] - m }.filter { it.isFinite() }; return if (k.isEmpty()) 1e9 else Fields.median(k.toDoubleArray()) / hypot(q[61 * 3] - q[291 * 3], q[61 * 3 + 1] - q[291 * 3 + 1])
    }

    /** Il bordo del rosso come lo farà [build] (x, y), o null: serve al naso, che gli lascia il posto. */
    fun outline(m: MouthMold, p: DoubleArray, photo: Pixels?, seen: EyeFaces.InPhoto?): DoubleArray? {
        val qm = (if (seen != null && photo != null) MouthPhoto.onModel(p, MouthPhoto.refine(seen, photo).flat)?.first else null) ?: p
        return if (ALL.all { qm[it * 3].isFinite() && qm[it * 3 + 1].isFinite() }) MouthFit.trace(m, qm).hands.copyOf(148) else null
    }

    /** La bocca di un viso: i pezzi nuovi e i triangoli vecchi da togliere, oppure perché no. [w] = i punti del modello girati come il viso; [groove] = se il filtro lo deve fare lei. */
    fun build(m: MouthMold, b: Body, w: FloatArray, fc: EyeFaces.Face, photo: Pixels?, seen: EyeFaces.InPhoto?, sharp: ((FloatArray, FloatArray) -> FloatArray)?, tag: String, seed: Long, nose: RealNose.Zone? = null, groove: Boolean = nose == null): Pair<Made?, String> {
        val p = fc.p; val R = fc.R
        val far = ahead(p, fc.expect); val red = if (seen != null && photo != null) MouthPhoto.redder(seen.px, photo) else 0.0
        if (red < MouthPhoto.HIDDEN) return null to "coperta nella foto"
        if (far > (if (red > MouthPhoto.PLAIN) SWOLLEN else COVER)) return null to "coperta (sporge %.2f)".format(java.util.Locale.ROOT, far)
        val ph = if (seen != null && photo != null) MouthPhoto.refine(seen, photo) else null
        val moved = ph?.let { MouthPhoto.onModel(p, it.flat) }; val qm = moved?.first ?: p
        if (ALL.any { !qm[it * 3].isFinite() || !qm[it * 3 + 1].isFinite() } || ALL.none { p[it * 3 + 2].isFinite() }) return null to "non si vede"
        val teeth = if (ph != null) MouthPhoto.teeth(ph.px, photo!!) else MouthPhoto.Teeth(null, 0.0, null, null)
        val t = MouthFit.trace(m, qm); val W = t.W; if (W < .18 * abs(p[454 * 3] - p[234 * 3])) return null to "troppo di lato"
        val fit = MouthFit.fit(m, t, qm, teeth.full > .5 && (teeth.cut ?: 0.0) > .85); val zm = Fields.median(ALL.map { p[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray()); val C = t.hands.copyOf(148)
        fun box(x: DoubleArray, air: Double) = doubleArrayOf((0 until x.size / 2).minOf { x[it * 2] } - air, (0 until x.size / 2).minOf { x[it * 2 + 1] } - air, (0 until x.size / 2).maxOf { x[it * 2] } + air, (0 until x.size / 2).maxOf { x[it * 2 + 1] } + air)
        val none = BooleanArray(b.tris); val q = box(C, 1.1 * W); val tri = LayeredEyes.around(b, w, none, q[0], q[1], q[2], q[3], zm - 1.2 * W)
        // triangoli grandi un sesto di bocca: il viso è troppo piccolo per rifarla senza buchi attorno
        val big = Fields.median(few(tri.size, 4000) { true }.let { k -> DoubleArray(k.size) { i -> val s = tri[k[i]] * 3; val x = b.f[s] * 3; val y = b.f[s + 1] * 3; hypot((w[x] - w[y]).toDouble(), (w[x + 1] - w[y + 1]).toDouble()) } }); if (tri.size < 200 || big > .16 * W) return null to "viso troppo piccolo"
        val g = around(b, w, tri, C, W, qm, sharp, R, nose) ?: return null to "superficie mancante"
        val a = lay(m, fit.v, g, W, if (groove) qm[MouthFit.NOSE * 3] else Double.NaN, qm[MouthFit.NOSE * 3 + 1])           // il filtro lo fa il naso
        val sk = MouthPhoto.SKIN.filter { p[it * 3].isFinite() }.let { k -> DoubleArray(k.size * 2) { p[k[it / 2] * 3 + it % 2] } }
        val change = if (ph == null || sk.isEmpty()) null else { val e = box(sk, .3 * W); val z = Fields.median(MouthPhoto.SKIN.map { p[it * 3 + 2] }.filter { it.isFinite() }.toDoubleArray()); MouthPhoto.skinChange(b, w, LayeredEyes.around(b, w, none, e[0], e[1], e[2], e[3], z - 2 * W), p, ph.px, photo!!) }
        val tex = paint(m, a, g, W, t.open > 0, photo, ph, moved?.second, qm, change, seed)
        fun world(v: DoubleArray) = FloatArray(v.size).also { o -> for (k in 0 until v.size / 3) { val x = EyeFaces.back(R, v[k * 3], v[k * 3 + 1], v[k * 3 + 2]); for (c in 0..2) o[k * 3 + c] = x[c].toFloat() } }
        val out = ArrayList<EyePiece>()
        // ---- la pelle nuova
        val e = FloatArray(a.P.size / 3) { g.at(g.e, a.P[it * 3], a.P[it * 3 + 1]).toFloat() }; val T = some(m.face.tris, { e[it] < g.end || a.lab[it] > 0 }) { e[it] < .97f }; val id = IntArray(e.size) { -1 }; var nv = 0; for (i in T) if (id[i] < 0) id[i] = nv++
        val v = DoubleArray(nv * 3); val nor = FloatArray(nv * 3); val uv = FloatArray(nv * 2)
        for (i in id.indices) if (id[i] >= 0) { val k = id[i]; for (c in 0..2) v[k * 3 + c] = a.P[i * 3 + c]; for (c in 0..1) uv[k * 2 + c] = m.uv[i * 2 + c]
            val x = EyeFaces.back(R, a.N[i * 3].toDouble(), a.N[i * 3 + 1].toDouble(), a.N[i * 3 + 2].toDouble()); var dot = 0.0; var l = 0.0; for (c in 0..2) { val s = a.own[i * 3 + c]; dot += s * x[c]; l += s * s }
            val s = if (a.lab[i] < 0 && l > .25 && dot > .2) smooth((e[i] - .55) / .30) else 0.0; for (c in 0..2) nor[k * 3 + c] = (x[c] * (1 - s) + a.own[i * 3 + c] * s).toFloat() }           // lontano dalle labbra la luce la prende come la pelle di prima
        out.add(EyePiece("Labbra$tag", world(v), IntArray(T.size) { id[T[it]] }, nor, EyeMaterial("Labbra", rough = 1f, tex = tex.col, twoSided = true, bump = tex.bump, wet = tex.wet), uv))
        // ---- dentro, se è aperta
        var inner = emptyList<Inner>()
        if (t.open > 0) {
            var c = teeth.tone?.let { x -> DoubleArray(3) { (x[it] * tex.gain[it]).coerceIn(.02, 1.0) } }
            c = if (c == null) doubleArrayOf(.66, .58, .45) else { val k = max(c.max(), 1e-3); val y = DoubleArray(3) { c!![it] / k * k.coerceIn(.60, .80) }; doubleArrayOf(y[0], y[1].coerceIn(.80 * y[0], .91 * y[0]), y[2].coerceIn(.58 * y[0], .77 * y[0])) }       // avorio: mai azzurri né gialli
            val zz = (0 until w.size / 3).filter { abs(w[it * 3] - g.cx) < .45 * W && abs(w[it * 3 + 1] - g.cy) < .45 * W }; val room = if (zz.isEmpty()) W else zm - Fields.percentile(DoubleArray(zz.size) { w[zz[it] * 3 + 2].toDouble() }, 1.0)
            inner = inside(m, fit.v, a, g, W, t.hands, c, teeth, room, nose)
            for (x in inner) {
                val r = when (x.name) { "Denti" -> .18f; "Gengive" -> .34f; "Lingua" -> .42f; else -> 1f }; val vv = world(x.v)
                out.add(EyePiece(x.name + tag, vv, x.f, Body.normals(vv, x.f), EyeMaterial(x.name, rough = r, twoSided = x.name != "Denti", shine = if (x.name == "Fondo") 0f else 1f), col = x.col))      // nel fondo non arriva luce: senza riflessi suoi, sennò il buio diventa grigio
            }
        }
        // ---- la pelle vecchia che sta sotto quella nuova
        // solo dove c'è davvero pelle nuova (o l'apertura della bocca), sennò resterebbe un buco
        val front = raster(a.P, T, g.x0, g.y0, g.step, g.n); val hole = Fields.label(BooleanArray(g.n * g.n) { !front.seen(it) }, g.n, g.n); val outer = java.util.TreeSet<Int>(); for (i in 0 until g.n) for (k in intArrayOf(i, g.n * g.n - 1 - i, i * g.n, i * g.n + g.n - 1)) outer.add(hole[k])
        val deep = Fields.depth(BooleanArray(hole.size) { hole[it] == 0 || hole[it] !in outer }, g.n, g.n); val off = FloatArray(hole.size) { if (g.flat != null && g.flat[it] > .01 * W && (deep[it] > 1f || g.done!![it])) .5f else if (deep[it] > 1f) g.off[it] else 2f }
        val cut = LayeredEyes.Cut(b, w, tri, .02 * W, { x, y -> g.at(off, x, y) }) { x, y, z -> abs(z - g.at(g.z, x, y)) < .35 * W + (if (g.flat == null) 0.0 else g.at(g.flat, x, y)) && abs(x - g.cx) < W && abs(y - g.cy) < W }
        return Made(out, cut.gone, cut, t.open, "apertura %.3f, larga %.2f mm, sporge %.2f, contorno a %.4f, %s".format(java.util.Locale.ROOT, t.open, W, far, fit.rest, if (tex.from) "colori della foto" else "colori del modello"),
            Patch(a.P, m.face.tris, a.lab, m.uv, tex.col, W, { x, y -> g.at(g.e, x, y) }, { x, y -> g.at(g.z, x, y) }, doubleArrayOf(g.x0, g.y0, (g.n - 1) * g.step)), inner) to "fatta"
    }
}
