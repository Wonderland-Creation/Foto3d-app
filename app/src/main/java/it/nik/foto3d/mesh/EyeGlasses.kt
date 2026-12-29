package it.nik.foto3d.mesh

import it.nik.foto3d.mesh.EyeFaces.DOWN
import it.nik.foto3d.mesh.EyeFaces.UP
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Occhiali: la lente che copre un occhio diventa vetro, la montatura resta. Se dietro il motore ha fatto la pelle si usa quella; se ha fatto occhiali e
 * viso in un pezzo pieno (i motori del telefono) la pelle si rifà dalla forma del viso. Come server/occhi.py, funzione occhiali.
 */
internal object EyeGlasses {
    const val AHEAD = .15         // quanto può stare più avanti quello che c'è al posto dell'occhio: oltre sono occhiali o una ciocca (misurato il 28/12/2026)
    const val SWOLLEN = .40       // lo stesso, se nella foto l'occhio si vede (o c'è il riflesso di una lente) e il modello lì è color pelle: è il motore che l'ha gonfiato
    const val GLARE_LIGHT = .80   // il bianco dell'occhio in una foto sta fra 0,30 e 0,65: così chiaro, e senza iride, è un riflesso (misurato il 29/12/2026: 0,93)
    private const val ROD = .045  // raggio del cerchio della montatura, in larghezze d'occhio
    private const val RAYS = 160

    /** [gone] triangoli della lente da togliere, [all] tutto quello che è occhiali (la pelle si legge senza), [cut] quello che resta dei triangoli tagliati. */
    class Lens(val L: Double, val gone: IntArray, val all: IntArray, val cut: Body.Surface, val rim: Solid, val tone: DoubleArray, val glass: Solid, val glassNor: FloatArray,
               val light: DoubleArray?, val under: Boolean, val skin: Solid, val skinCol: FloatArray)

    /** Quanta luce passa dalla lente nella foto: la pelle sotto l'occhio (dietro la lente) rispetto a quella della guancia. */
    private fun tint(im: Pixels, f: FloatArray, l: Int): DoubleArray? {
        val r = max(1, (.012 * EyeFaces.span(f)).toInt())
        fun read(k: IntArray): DoubleArray? {
            val q = ArrayList<DoubleArray>()
            for (i in k) {
                val x = f[i * 3].toInt(); val y = f[i * 3 + 1].toInt()
                if (x < r || y < r || x >= im.w - r || y >= im.h - r) continue
                val at = ArrayList<Int>(); for (j in -r..r) for (a in -r..r) at.add((y + j) * im.w + x + a)
                q.add(DoubleArray(3) { c -> Fields.median(DoubleArray(at.size) { ((im.argb[at[it]] shr (16 - 8 * c)) and 255).toDouble() }) / 255 })
            }
            return if (q.size < 2) null else DoubleArray(3) { c -> toLight(Fields.median(DoubleArray(q.size) { q[it][c] }).toFloat()).toDouble() }
        }
        val a = read(if (l == 0) intArrayOf(230, 229, 228, 119, 118) else intArrayOf(450, 449, 448, 348, 347)) ?: return null
        val b = read(if (l == 0) intArrayOf(205, 187, 50, 36, 207) else intArrayOf(425, 411, 280, 266, 427)) ?: return null
        return DoubleArray(3) { (a[it] / max(b[it], .01)).coerceIn(.02, 1.0) }
    }

    /** La superficie liscia che passa per i punti del viso: media dei piani tangenti attorno, coi vicini che contano di più. */
    private fun faceShape(p: DoubleArray, x0: Double, y0: Double, st: Double, n: Int, L: Double): FloatArray {
        val far = x0 + st * (n - 1) + L; val top = y0 + st * (n - 1) + L
        val k = (0 until 468).filter { EyeFaces.finite(p, it) && p[it * 3] > x0 - L && p[it * 3] < far && p[it * 3 + 1] > y0 - L && p[it * 3 + 1] < top }
        val m = (n + 7) / 8 + 1; val c = FloatArray(m * m)
        Fields.par(m) { j ->
            for (i in 0 until m) {
                val x = x0 + st * 8 * i; val y = y0 + st * 8 * j
                val A = Array(3) { DoubleArray(3) }; val b = DoubleArray(3); var s = 0.0
                for (q in k) {
                    val dx = (p[q * 3] - x) / L; val dy = (p[q * 3 + 1] - y) / L; val w = exp(-(dx * dx + dy * dy) / (2 * .22 * .22)) + 1e-9; val r = doubleArrayOf(1.0, dx, dy)
                    s += w; for (a in 0..2) { b[a] += w * r[a] * p[q * 3 + 2]; for (e in 0..2) A[a][e] += w * r[a] * r[e] }
                }
                A[1][1] += 1e-3 * s; A[2][2] += 1e-3 * s
                c[j * m + i] = Fields.solve(A, b)[0].toFloat()
            }
        }
        return FloatArray(n * n) { Fields.at(c, m, m, it % n / 8.0, it / n / 8.0) }
    }

    /** Al posto dell'occhio il modello è chiaro quasi come la pelle degli zigomi? Un riflesso sì, una lente nera o una ciocca no. */
    fun bright(b: Body, w: FloatArray, p: DoubleArray, l: Int): Boolean {
        fun light(k: IntArray): Double {
            val on = k.filter { EyeFaces.finite(p, it) }; if (on.isEmpty()) return 0.0
            return Fields.median(DoubleArray(on.size) { i ->
                var d = 1e30; var at = 0; val x = p[on[i] * 3]; val y = p[on[i] * 3 + 1]; val z = p[on[i] * 3 + 2]
                for (v in 0 until w.size / 3) { val a = w[v * 3] - x; val c = w[v * 3 + 1] - y; val e = w[v * 3 + 2] - z; val q = a * a + c * c + e * e; if (q < d) { d = q; at = v } }
                (b.col[at * 3] + b.col[at * 3 + 1] + b.col[at * 3 + 2]) / 3.0
            })
        }
        return light(UP[l] + DOWN[l]) > .6 * light(intArrayOf(50, 280, 101, 330, 205, 425))
    }

    /** null e perché, quando quello che copre l'occhio non è una lente. [w] = vertici girati, [ex] = dove dovrebbe stare la pelle. */
    fun find(b: Body, w: FloatArray, ex: DoubleArray, l: Int, photo: Pixels?, inPhoto: EyeFaces.InPhoto?): Lens? {
        val a0 = UP[l][0] * 3; val a8 = UP[l][8] * 3; val L = hypot(ex[a0] - ex[a8], ex[a0 + 1] - ex[a8 + 1])
        val occ = UP[l] + DOWN[l]; val cx = occ.sumOf { ex[it * 3] } / 18; val cy = occ.sumOf { ex[it * 3 + 1] } / 18
        val n = 280; val nn = n * n; val semi = 1.75 * L; val x0 = cx - semi; val y0 = cy - semi; val st = 2 * semi / (n - 1); val zl = occ.minOf { ex[it * 3 + 2] } - 1.2 * L
        val near = IntList(1 shl 14); val front = IntList(1 shl 14)
        for (t in 0 until b.tris) {
            val a = b.f[t * 3] * 3; val c = b.f[t * 3 + 1] * 3; val d = b.f[t * 3 + 2] * 3
            if (max(w[a], max(w[c], w[d])) <= x0 || min(w[a], min(w[c], w[d])) >= x0 + 2 * semi || max(w[a + 1], max(w[c + 1], w[d + 1])) <= y0 ||
                min(w[a + 1], min(w[c + 1], w[d + 1])) >= y0 + 2 * semi || max(w[a + 2], max(w[c + 2], w[d + 2])) <= zl) continue
            near.add(t)
            if ((w[c] - w[a]) * (w[d + 1] - w[a + 1]) - (w[c + 1] - w[a + 1]) * (w[d] - w[a]) > 0) front.add(t)              // solo la parte che guarda avanti
        }
        val q = near.toArray(); val su = front.toArray()
        val face = faceShape(ex, x0, y0, st, n, L); val zf = b.front(w, su, x0, y0, st, n)
        fun mid(t: Int, c: Int) = (w[b.f[t * 3] * 3 + c] + w[b.f[t * 3 + 1] * 3 + c] + w[b.f[t * 3 + 2] * 3 + c]) / 3
        fun cell(x: Float, y: Float) = ((y - y0) / st + .5).toInt().coerceIn(0, n - 1) * n + ((x - x0) / st + .5).toInt().coerceIn(0, n - 1)
        val hid = su.filter { mid(it, 2) < zf.z[cell(mid(it, 0), mid(it, 1))] - .055 * L }.toIntArray()
        val zs = b.front(w, hid, x0, y0, st, n)
        val there = BooleanArray(nn) { zs.seen(it) && abs(zs.z[it] - face[it]) < .75 * L }
        fun X(k: Int) = x0 + st * (k % n)
        fun Y(k: Int) = y0 + st * (k / n)
        val eye = BooleanArray(nn) { hypot((X(it) - cx) / (.62 * L), (Y(it) - cy) / (.42 * L)) < 1 }; val eyes = eye.count { it }
        // due strati: la lente davanti e la pelle sotto; oppure un pezzo solo, e la lente è quello che sporge dal viso
        val two = BooleanArray(nn) { there[it] && zf.z[it] - zs.z[it] > .055 * L }
        val under = (0 until nn).count { eye[it] && two[it] } > .6 * eyes
        val cover = if (under) two else BooleanArray(nn) { zf.seen(it) && zf.z[it] - face[it] > .10 * L }
        if (!under) {      // in alto la fronte sporge quanto la lente: lì la dice il colore, se è diverso da quello della pelle
            val on = (0 until nn).filter { cover[it] && eye[it] }
            val bare = (0 until nn).filter { zf.seen(it) && abs(zf.z[it] - face[it]) < .08 * L && hypot(X(it) - cx, Y(it) - cy) > 1.1 * L }
            if (on.size > .15 * eyes && bare.size > 200) {
                fun tone(k: List<Int>) = FloatArray(3) { c -> Fields.median(k.map { b.read(b.col, zf, it, c).toDouble() }.toDoubleArray()).toFloat() }
                val a = tone(on); val s = tone(bare)
                if ((0..2).maxOf { abs(a[it] - s[it]) } < .12f) return null             // color pelle e tutta d'un pezzo col viso: è uno zigomo gonfio, non una lente
                if ((0..2).maxOf { abs(a[it] - s[it]) } > .25f) for (k in 0 until nn)
                    if (zf.seen(k) && zf.z[k] - face[k] > -.20 * L && (0..2).all { abs(b.read(b.col, zf, k, it) - a[it]) < .13f }) cover[k] = true
            }
        }
        // la pulizia della mesh lascia forellini nella lente: sono suoi anche quelli
        val holes = Fields.label(BooleanArray(nn) { !cover[it] }, n, n); val size = IntArray((holes.maxOrNull() ?: 0) + 1); for (h in holes) size[h]++
        for (k in 0 until nn) if (holes[k] > 0 && size[holes[k]] < (.08 * L / st) * (.08 * L / st)) cover[k] = true
        // la lente è la parte larga: ponte, cerniere e stanghette sono strisce
        val nose = (ex[133 * 3] + ex[362 * 3]) / 2
        val mine = BooleanArray(nn) { cover[it] && abs(X(it) - nose) > .30 * L && (X(it) > nose) == (cx > nose) }
        val d1 = Fields.depth(mine, n, n)
        for (k in 0 until nn) d1[k] = min(d1[k], min(min(k % n, n - 1 - k % n), min(k / n, n - 1 - k / n)) + 1f)
        val r = min(.42 * L / st, .8 * (0 until nn).maxOf { if (eye[it]) d1[it] else 0f }).toFloat()
        val d2 = Fields.depth(BooleanArray(nn) { d1[it] <= r }, n, n)
        var open = BooleanArray(nn) { d2[it] <= r }
        if ((0 until nn).count { eye[it] && open[it] } < .6 * eyes) return null
        val lab = Fields.label(open, n, n); val best = (0 until nn).filter { eye[it] && open[it] }.groupingBy { lab[it] }.eachCount().maxByOrNull { it.value }?.key ?: return null
        open = BooleanArray(nn) { lab[it] == best }
        if ((0 until n).any { open[it] || open[nn - 1 - it] || open[it * n] || open[it * n + n - 1] }) return null
        val di = Fields.depth(open, n, n); val de = Fields.depth(BooleanArray(nn) { !open[it] }, n, n)
        val s = Fields.gauss(FloatArray(nn) { ((di[it] - de[it]) * st).toFloat() }, n, n, (.05 * L / st).toFloat())
        for (k in 0 until nn) s[k] = (s[k] - ROD * L).toFloat()                      // > 0 dentro il vetro
        val ins = (0 until nn).filter { s[it] > 0 }
        if (ins.size < .02 * nn) return null
        val mx = ins.sumOf { X(it) } / ins.size; val my = ins.sumOf { Y(it) } / ins.size
        // il contorno: dal centro della lente verso fuori, un raggio alla volta; una curva sola, senza bozzi
        val ray = DoubleArray(RAYS)
        for (i in 0 until RAYS) {
            val a = 2 * PI * i / RAYS; var was = Fields.at(s, n, n, (mx - x0) / st, (my - y0) / st).toDouble(); var t = 0.0
            if (was <= 0) return null
            while (true) {
                t += .25 * st
                if (t > 2.4 * L) return null
                val v = Fields.at(s, n, n, (mx + t * cos(a) - x0) / st, (my + t * sin(a) - y0) / st).toDouble()
                if (v <= 0) { ray[i] = t - .25 * st + .25 * st * was / (was - v); break }
                was = v
            }
        }
        val edge = DoubleArray(RAYS)
        for (k in 0..12) {
            var re = 0.0; var im = 0.0
            for (i in 0 until RAYS) { re += ray[i] * cos(2 * PI * k * i / RAYS); im += ray[i] * sin(2 * PI * k * i / RAYS) }
            val g = exp(-(k / 5.0).pow(4)) * (if (k == 0) 1 else 2) / RAYS
            for (i in 0 until RAYS) edge[i] += g * (re * cos(2 * PI * k * i / RAYS) + im * sin(2 * PI * k * i / RAYS))
        }
        // la lente è liscia: il paraboloide che passa per il davanti
        fun base(x: Double, y: Double): DoubleArray { val u = (x - mx) / L; val v = (y - my) / L; return doubleArrayOf(1.0, u, v, u * u, u * v, v * v) }
        var use = ins.filter { zf.seen(it) }; val all = use; var co = DoubleArray(6)
        fun bow(x: Double, y: Double): Double { val e = base(x, y); return (0..5).sumOf { e[it] * co[it] } }
        repeat(4) {
            val A = Array(6) { i -> DoubleArray(6).also { it[i] = 1e-9 } }; val c = DoubleArray(6)
            for (k in use) { val e = base(X(k), Y(k)); for (i in 0..5) { c[i] += e[i] * zf.z[k]; for (j in 0..5) A[i][j] += e[i] * e[j] } }
            co = Fields.solve(A, c)
            val e = all.map { abs(bow(X(it), Y(it)) - zf.z[it]) }.toDoubleArray(); val lim = max(Fields.percentile(e, 85.0), 1e-3 * L)
            use = all.filterIndexed { i, _ -> e[i] <= lim }
        }
        val rim = List(RAYS) { val a = 2 * PI * it / RAYS; val x = mx + edge[it] * cos(a); val y = my + edge[it] * sin(a); doubleArrayOf(x, y, bow(x, y)) }
        val thick = .030 * L
        fun within(x: Float, y: Float): Double {
            val a = (atan2(y - my, x - mx) / (2 * PI)).let { if (it < 0) it + 1 else it } * RAYS; val i = a.toInt() % RAYS; val u = a - a.toInt()
            return edge[i] * (1 - u) + edge[(i + 1) % RAYS] * u - hypot(x - mx, y - my)
        }
        // i triangoli della lente, tagliati di netto sul contorno
        val low = Fields.gauss(FloatArray(nn) { if (under && there[it]) zs.z[it] else face[it] }, n, n, 1f)
        val gone = IntList(1024); val cv = FloatList(4096); val cc = FloatList(4096); val cf = IntList(4096); val d = DoubleArray(3)
        for (t in q) {
            var ahead = 0
            for (k in 0..2) {
                val v = b.f[t * 3 + k] * 3; d[k] = within(w[v], w[v + 1])
                val z = Fields.at(low, n, n, (w[v] - x0) / st, (w[v + 1] - y0) / st).toDouble()
                if (w[v + 2] > if (under) z + .5 * min(bow(w[v].toDouble(), w[v + 1].toDouble()) - z, .30 * L) else z - .5 * L) ahead++
            }
            if (d.none { it > 0 } || ahead < 2) continue
            gone.add(t)
            if (d.all { it > 0 }) continue
            val first = cv.size / 3; var many = 0
            fun put(i: Int, j: Int, u: Double) {
                for (c in 0..2) { val p = b.f[t * 3 + i] * 3 + c; val e = b.f[t * 3 + j] * 3 + c; cv.add((b.v[p] * (1 - u) + b.v[e] * u).toFloat()); cc.add((b.col[p] * (1 - u) + b.col[e] * u).toFloat()) }
                many++
            }
            for (i in 0..2) { val j = (i + 1) % 3; if (d[i] <= 0) put(i, i, 0.0); if ((d[i] <= 0) != (d[j] <= 0)) put(i, j, d[i] / (d[i] - d[j])) }
            for (i in 1 until many - 1) { cf.add(first); cf.add(first + i); cf.add(first + i + 1) }
        }
        // tutto quello che è occhiali, anche ponte e cerniere
        val lift = Fields.boxMax(FloatArray(nn) { if (!cover[it]) -Float.MAX_VALUE else -(if (under) (zs.z[it] + zf.z[it]) / 2 else face[it] + (.05 * L).toFloat()) }, n, n, 2)
        val every = q.filter { val k = cell(mid(it, 0), mid(it, 1)); lift[k] > -Float.MAX_VALUE && mid(it, 2) > -lift[k] }.toIntArray()
        val band = (0 until nn).filter { s[it] <= 0 && s[it] > -1.6 * ROD * L && zf.seen(it) && open[it] }
        val tone = if (band.isEmpty()) doubleArrayOf(.03, .03, .03) else DoubleArray(3) { c -> Fields.median(band.map { b.read(b.col, zf, it, c).toDouble() }.toDoubleArray()) }
        val ring = EyeParts.thread(rim.map { doubleArrayOf(it[0], it[1], it[2] - .5 * thick) }, DoubleArray(RAYS) { ROD * L }, 12, closed = true, flat = 1.1)
        // il vetro: anelli dal centro al bordo
        val K = 14; val gv = DoubleArray((1 + K * RAYS) * 3); val gn = FloatArray(gv.size); val gf = IntList(K * RAYS * 6)
        for (k in 0..K) for (i in 0 until (if (k == 0) 1 else RAYS)) {
            val at = if (k == 0) 0 else 1 + (k - 1) * RAYS + i; val x = mx + (rim[i][0] - mx) * k / K; val y = my + (rim[i][1] - my) * k / K; val u = (x - mx) / L; val v = (y - my) / L
            gv[at * 3] = x; gv[at * 3 + 1] = y; gv[at * 3 + 2] = bow(x, y) - .5 * thick
            val nx = -(co[1] + 2 * co[3] * u + co[4] * v) / L; val ny = -(co[2] + co[4] * u + 2 * co[5] * v) / L; val nl = sqrt(nx * nx + ny * ny + 1)
            gn[at * 3] = (nx / nl).toFloat(); gn[at * 3 + 1] = (ny / nl).toFloat(); gn[at * 3 + 2] = (1 / nl).toFloat()
            if (k == 0) for (j in 0 until RAYS) { gf.add(0); gf.add(1 + j); gf.add(1 + (j + 1) % RAYS) }
            else if (k < K) { val c = 1 + (k - 1) * RAYS + (i + 1) % RAYS; for (e in intArrayOf(at, at + RAYS, c + RAYS, at, c + RAYS, c)) gf.add(e) }
        }
        // la pelle dietro
        val out = FloatArray(nn) { (de[it] * st / L).toFloat() }
        val skin: Pair<Solid, FloatArray> = if (under) {        // quella del motore c'è, ma essendo nascosta è rigata: si rifà uguale e pulita, e la sua si toglie
            val h = Fields.gauss(Fields.median(Fields.membrane(FloatArray(nn) { if (there[it]) zs.z[it] else 0f }, there, n, n), n, n, 7), n, n, 2f)
            val c = Fields.membrane(Array(3) { c -> FloatArray(nn) { if (there[it]) b.read(b.col, zs, it, c) else 0f } }, there, n, n).map { Fields.gauss(Fields.median(it, n, n, 9), n, n, 1.2f) }
            for (t in hid) { val k = cell(mid(t, 0), mid(t, 1)); if (out[k] <= .02f && there[k] && abs(mid(t, 2) - zs.z[k]) < .15 * L) gone.add(t) }
            sheet(x0, y0, st, n, h, c, BooleanArray(nn) { out[it] < .04f })
        } else {
            val around = (0 until nn).filter { zf.seen(it) && out[it] > .16f && out[it] < .60f && abs(zf.z[it] - face[it]) < .30 * L }
            if (around.size < 200) return null
            val c = Array(3) { c -> FloatArray(nn) { if (zf.seen(it)) b.read(b.col, zf, it, c) else 0f } }
            val tn = FloatArray(3) { x -> Fields.median(around.map { c[x][it].toDouble() }.toDoubleArray()).toFloat() }
            val ok = BooleanArray(nn); for (k in around) ok[k] = (0..2).all { abs(c[it][k] - tn[it]) < .16f }                         // via montatura, sopracciglia e capelli
            val dn = Fields.median(around.filter { ok[it] }.map { (zf.z[it] - face[it]).toDouble() }.toDoubleArray()).toFloat()
            val h = Fields.membrane(FloatArray(nn) { if (ok[it]) min(zf.z[it] - face[it], dn + (.05 * L).toFloat()) else dn }, ok, n, n)
            for (k in 0 until nn) h[k] += face[k] - (.03 * L).toFloat()
            val cm = Fields.membrane(Array(3) { x -> FloatArray(nn) { if (ok[it]) c[x][it] else tn[x] } }, ok, n, n).map { Fields.gauss(it, n, n, 3f) }
            sheet(x0, y0, st, n, h, cm, BooleanArray(nn) { out[it] < .24f })
        }
        return Lens(L, gone.toArray(), every, Body.Surface(cv.toArray(), cf.toArray(), cc.toArray()), ring, tone, Solid(gv, gf.toArray()), gn,
            if (photo != null && inPhoto != null) tint(photo, inPhoto.px, l) else null, under, skin.first, skin.second)
    }

    /** Una griglia come superficie: i nodi [on], coi colori. */
    private fun sheet(x0: Double, y0: Double, st: Double, n: Int, h: FloatArray, c: List<FloatArray>, on: BooleanArray): Pair<Solid, FloatArray> {
        val num = IntArray(n * n) { -1 }; var m = 0
        for (k in on.indices) if (on[k]) num[k] = m++
        val v = DoubleArray(m * 3); val col = FloatArray(m * 3); val f = IntList(m * 6)
        for (k in on.indices) if (on[k]) { val q = num[k] * 3; v[q] = x0 + st * (k % n); v[q + 1] = y0 + st * (k / n); v[q + 2] = h[k].toDouble(); for (x in 0..2) col[q + x] = c[x][k].coerceIn(0f, 1f) }
        for (j in 0 until n - 1) for (i in 0 until n - 1) { val a = j * n + i; if (on[a] && on[a + 1] && on[a + n] && on[a + n + 1]) for (x in intArrayOf(a, a + 1, a + n + 1, a, a + n + 1, a + n)) f.add(num[x]) }
        return Solid(v, f.toArray()) to col
    }
}
