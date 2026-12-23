package it.nik.foto3d.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Teste di profilo per TripoSR (Kotlin puro, provato sul PC con tools/bench/cli/BancoSR.kt).
 *
 * Una testa di profilo TripoSR la fa a rovescio (una scodella, vista da dentro) o come un sasso senza lineamenti: [HeadPatch] la scarta.
 * Qui la testa la dà lo stampo, la testa deformabile di [HeadFit], messa sui punti del viso con la sua rotazione vera; il cranio si
 * allarga fino ai capelli che si vedono nella foto e nel volume prende il posto di quella del motore. Occhio, orecchio, capelli e
 * labbra li incide poi il rilievo dalle normali della foto, che così trova sotto una forma giusta.
 */
object HeadMold {
    /** Dove sono i capelli nella foto (pixel): casella [step]×[step] da ([x0], [y0]). */
    class Mask(val x0: Float, val y0: Float, val step: Float, val w: Int, val h: Int, val on: BooleanArray) {
        fun at(x: Float, y: Float): Boolean { val i = ((x - x0) / step).toInt(); val j = ((y - y0) / step).toInt(); return x >= x0 && y >= y0 && i < w && j < h && on[j * w + i] }
    }

    // ------------------------------------------------------------------ trovare i profili
    /** Un riquadro da guardare: centro, lato (pixel della foto) e gradi di rotazione. */
    class Look(val cx: Float, val cy: Float, val side: Float, val deg: Float) {
        /** Punti trovati nel riquadro reso a [px]×[px] → pixel della foto. */
        fun back(p: FloatArray, px: Int): FloatArray {
            val k = side / px; val a = deg * PI / 180; val c = cos(a).toFloat(); val s = sin(a).toFloat()
            return FloatArray(p.size) { i -> val q = i / 3 * 3; val x = (p[q] - px / 2f) * k; val y = (p[q + 1] - px / 2f) * k
                when (i % 3) { 0 -> cx + c * x - s * y; 1 -> cy + s * x + c * y; else -> p[i] * k } }
        }
    }

    /**
     * MediaPipe non vede i visi di profilo nella foto intera, ma li vede ingranditi e girati. Dove cercare lo dicono i capelli [hair]
     * che non sono di un viso già trovato ([known]: x, y, misura). Per ogni chioma, i riquadri da provare.
     */
    fun looks(hair: Mask, known: List<FloatArray>, minSize: Float): List<List<Look>> {
        val lab = IntArray(hair.on.size); val out = ArrayList<Pair<Int, List<Look>>>(); var id = 0; val st = IntArray(hair.on.size)
        for (q0 in hair.on.indices) { if (!hair.on[q0] || lab[q0] != 0) continue
            id++; var sp = 0; st[sp++] = q0; lab[q0] = id; var c = 0; var sx = 0.0; var sy = 0.0; var x0 = hair.w; var x1 = 0; var y0 = hair.h; var y1 = 0
            while (sp > 0) { val q = st[--sp]; val i = q % hair.w; val j = q / hair.w; c++; sx += i; sy += j; x0 = min(x0, i); x1 = max(x1, i); y0 = min(y0, j); y1 = max(y1, j)
                for (b in -1..1) for (a in -1..1) { val x = i + a; val y = j + b; if (x !in 0 until hair.w || y !in 0 until hair.h) continue; val z = y * hair.w + x; if (hair.on[z] && lab[z] == 0) { lab[z] = id; st[sp++] = z } } }
            val l = max(x1 - x0, y1 - y0) * hair.step; if (l < 0.6f * minSize || c * hair.step * hair.step < 0.12f * minSize * minSize) continue
            val cx = hair.x0 + (sx / c).toFloat() * hair.step; val cy = hair.y0 + (sy / c).toFloat() * hair.step
            // i capelli di chi è già stato trovato gli stanno attorno
            if (known.any { hypot(it[0] - cx, it[1] - cy) < 1.1f * it[2] || (it[0] in hair.x0 + x0 * hair.step..hair.x0 + x1 * hair.step && it[1] - cy in 0f..1.5f * it[2]) }) continue
            val r = ArrayList<Look>()
            for (side in floatArrayOf(1.6f, 2.1f, 2.7f)) for (deg in floatArrayOf(-50f, -25f, 0f, 25f, 50f)) for (k in 0 until 5) {
                val a = 2 * PI * k / 4; val d = if (k == 4) 0f else 0.3f * l
                r.add(Look(cx + d * cos(a).toFloat(), cy + d * sin(a).toFloat(), side * l, deg)) }
            out.add(c to r)
        }
        return out.sortedByDescending { it.first }.take(3).map { it.second }
    }

    /**
     * Le prove che hanno trovato un viso ([hits], già in pixel della foto) devono dire la stessa cosa: la mediana di quelle d'accordo.
     * null se sono poche o sparse (un disegno, una piega).
     */
    fun agree(hits: List<FloatArray>): FloatArray? {
        if (hits.size < MIN_HITS) return null
        val m = hits.minOf { it.size }.coerceAtMost(478 * 3)
        fun med(l: List<FloatArray>) = FloatArray(m) { i -> val v = FloatArray(l.size) { l[it][i] }; v.sort(); (v[(v.size - 1) / 2] + v[v.size / 2]) / 2 }
        fun size(p: FloatArray) = hypot(p[30] - p[456], p[31] - p[457]).coerceAtLeast(1f)
        val a = med(hits); val s = size(a)
        val err = hits.map { h -> var e = 0f; for (q in 0 until 468) e += hypot(h[q * 3] - a[q * 3], h[q * 3 + 1] - a[q * 3 + 1]); e / 468 / s }
        val good = hits.filterIndexed { i, _ -> err[i] < 0.12f }
        return if (good.size < MIN_HITS || good.size < hits.size * 0.6f) null else med(good)
    }

    private const val MIN_HITS = 5

    // ------------------------------------------------------------------ lo stampo
    private const val ANG = 120
    private const val SWEEP = 0.35f     // attorno alla testa, in larghezze di viso, si toglie quel che resta della testa del motore
    private const val MAX_GROW = 1.6f
    private const val EAR = 0.012f      // quanto si ispessiscono le orecchie, in altezze di testa
    private const val SLIT = 4          // fessure chiuse a occhi e bocca, in celle della griglia dello stampo

    class Mold(val fit: HeadFit.Fit, private val grid: HeadFit.Grid, val body: HeadPatch.Frame, val w: Float, private val cx: Float, private val cy: Float,
               private val out: FloatArray, private val chin: FloatArray, private val nape: FloatArray, private val up: Float, val grown: Float,
               /** bulbi degli occhi e fondo della bocca (x, y, z, raggio): lo stampo lì è vuoto */
               private val eyes: List<FloatArray>) {
        /** quanto si è sopra la linea mento-nuca, in larghezze di viso */
        private fun above(x: Float, y: Float): Float {
            val dx = nape[0] - chin[0]; val dy = nape[1] - chin[1]; val l = hypot(dx, dy).coerceAtLeast(1e-3f)
            return ((x - chin[0]) * -dy + (y - chin[1]) * dx) / l * up / w
        }
        /** 1 = qui vale lo stampo, 0 = il motore; in mezzo si sfuma (verso il collo). */
        fun weight(x: Float, y: Float): Float {
            val dx = x - cx; val dy = y - cy; val rho = hypot(dx, dy)
            val a = ((atan2(dy, dx) / (2 * PI) + 1.0) * ANG).toFloat(); val i = a.toInt() % ANG; val f = a - a.toInt()
            val ro = out[i] * (1 - f) + out[(i + 1) % ANG] * f
            if (rho > ro + SWEEP * w) return 0f
            val t = above(x, y)
            // fuori dalla testa si pulisce solo più in su: accanto a nuca e mento il volume del motore resta e la testa vi si appoggia
            return if (rho <= ro) ease((t + 0.25f) / 0.2f) else ease((t - 0.3f) / 0.2f)
        }
        fun dist(x: Float, y: Float, z: Float): Float {
            var d = grid.at(x, y, z); if (d >= reach) return d
            for (e in eyes) { val a = x - e[0]; val b = y - e[1]; val c = z - e[2]; d = min(d, sqrt(a * a + b * b + c * c) - e[3]) }
            return d
        }
        val lo get() = grid.lo; val hi get() = grid.hi; val reach get() = grid.sdf.reach
        fun px(x: Float, y: Float) = body.ox + body.view.u(x, y) * body.s
        fun py(z: Float) = body.oy + body.view.v(z) * body.s
    }

    private fun ease(x: Float): Float { val c = x.coerceIn(0f, 1f); return c * c * (3 - 2 * c) }

    /**
     * Lo stampo per il viso [pts] (478 punti, pixel della foto) nel volume [field]. [hair] = capelli nella foto, null se non si sanno.
     * null se la testa non si adatta ai punti.
     */
    fun build(tpl: HeadFit.Template, pts: FloatArray, body: HeadPatch.Frame, field: FloatArray, n: Int, thr: Float, r: Float, hair: Mask?): Mold? {
        val v = body.view; val pp = FloatArray(pts.size) { i -> when (i % 3) { 0 -> (pts[i] - body.ox) / body.s; 1 -> (pts[i] - body.oy) / body.s; else -> pts[i] / body.s } }
        // i punti nel volume, profondità per ora qualsiasi: la si fissa dopo sulla testa intera
        val target = HashMap<Int, FloatArray>()
        for (j in 0 until 468) { val h = (pp[j * 3] - v.bu) / v.au; val d = -pp[j * 3 + 2] * v.unit; target[j] = floatArrayOf(d * body.dx + h * v.hx, d * body.dy + h * v.hy, (pp[j * 3 + 1] - v.bv) / v.av) }
        val f0 = HeadFit.fit(tpl, target) ?: return null
        val f1 = HeadFit.refineDense(tpl, f0, target) ?: f0
        if (f1.err > Thresholds.HEAD_FIT_MAX_ERROR) return null
        val V = f1.v.copyOf(); val nv = V.size / 3; val R = f1.pose?.R ?: return null; val ax = floatArrayOf(R[2], R[5], R[8])
        fun px(i: Int) = body.ox + v.u(V[i * 3], V[i * 3 + 1]) * body.s
        fun py(i: Int) = body.oy + v.v(V[i * 3 + 2]) * body.s
        val al = FloatArray(nv) { V[it * 3] * ax[0] + V[it * 3 + 1] * ax[1] + V[it * 3 + 2] * ax[2] }; val base = al.min()
        val head = BooleanArray(nv) { al[it] > base + f1.height * 0.24f }
        val w = f1.height * 0.62f / body.unit   // larghezza di un viso visto di fronte, in pixel: di profilo quella dei punti non dice niente
        // centro del cranio e contorno della testa, per angolo
        val sk = (0 until nv).filter { al[it] > base + f1.height * 0.45f }; val cx = sk.map { px(it) }.average().toFloat(); val cy = sk.map { py(it) }.average().toFloat()
        fun outline(): FloatArray {
            val o = FloatArray(ANG); val T = f1.tri
            for (t in 0 until T.size / 3) { if (!head[T[t * 3]] || !head[T[t * 3 + 1]] || !head[T[t * 3 + 2]]) continue
                for (e in 0..2) { val a = T[t * 3 + e]; val b = T[t * 3 + (e + 1) % 3]; for (q in 0..3) { val x = px(a) + (px(b) - px(a)) * q / 4 - cx; val y = py(a) + (py(b) - py(a)) * q / 4 - cy
                    val k = (((atan2(y, x) / (2 * PI) + 1.0) * ANG).toInt()) % ANG; o[k] = max(o[k], hypot(x, y)) } } }
            for (k in 0 until ANG) if (o[k] == 0f) { var d = 1; while (d < ANG && o[(k + d) % ANG] == 0f) d++; o[k] = o[(k + d) % ANG] }
            return o
        }
        val o0 = outline(); var grown = 1f
        if (hair != null) {
            // fin dove arrivano i capelli lungo ogni raggio: null dove il raggio non ne trova
            val q = FloatArray(ANG) { k -> val a = 2 * PI * k / ANG; val c = cos(a).toFloat(); val s = sin(a).toFloat(); var last = -1f; var gap = 0f; var rho = o0[k] * 0.55f
                while (rho < o0[k] * MAX_GROW) { if (hair.at(cx + c * rho, cy + s * rho)) { last = rho; gap = 0f } else if (last > 0f) { gap += 1.5f; if (gap > 0.06f * w) break }; rho += 1.5f }
                if (last < 0f) Float.NaN else (last / o0[k]).coerceIn(0.97f, MAX_GROW) }
            val known = q.count { !it.isNaN() }
            if (known >= ANG / 8) {
                grown = q.filter { !it.isNaN() }.average().toFloat()
                // dove i capelli non ci sono (viso) resta 1; il passaggio è liscio
                val g = FloatArray(ANG) { if (q[it].isNaN()) 1f else q[it] }; val s = FloatArray(ANG) { k -> var t = 0f; for (d in -5..5) t += g[(k + d + ANG) % ANG]; t / 11 }
                val dc = sk.map { V[it * 3] * body.dx + V[it * 3 + 1] * body.dy }.average().toFloat()
                val lm = (0 until 468 step 4).map { target[it]!! }
                for (i in 0 until nv) { if (!head[i]) continue
                    var near = Float.MAX_VALUE; for (t in lm) near = min(near, (V[i * 3] - t[0]) * (V[i * 3] - t[0]) + (V[i * 3 + 1] - t[1]) * (V[i * 3 + 1] - t[1]) + (V[i * 3 + 2] - t[2]) * (V[i * 3 + 2] - t[2]))
                    val far = ease((sqrt(near) / f1.height - 0.05f) / 0.3f) * ease((al[i] - base - f1.height * 0.24f) / (0.08f * f1.height)); if (far <= 0f) continue
                    val x = px(i) - cx; val y = py(i) - cy; val a = ((atan2(y, x) / (2 * PI) + 1.0) * ANG).toFloat(); val k = a.toInt() % ANG; val fr = a - a.toInt()
                    val m = 1f + ((s[k] * (1 - fr) + s[(k + 1) % ANG] * fr) - 1f) * far
                    val dh = x * (m - 1f) / (body.s * v.au); V[i * 3] += dh * v.hx; V[i * 3 + 1] += dh * v.hy; V[i * 3 + 2] += y * (m - 1f) / (body.s * v.av)
                    val d = V[i * 3] * body.dx + V[i * 3 + 1] * body.dy; val dd = (d - dc) * (grown - 1f) * 0.8f * far; V[i * 3] += dd * body.dx; V[i * 3 + 1] += dd * body.dy }
            }
        }
        // profondità: il davanti dello stampo sul davanti del motore (mediana sui punti della testa)
        val dp = FloatArray(nv) { V[it * 3] * body.dx + V[it * 3 + 1] * body.dy }; val G = 48; val o1 = outline(); val rm = o1.max(); val fr = FloatArray(G * G) { -Float.MAX_VALUE }
        val T = f1.tri
        for (t in 0 until T.size / 3) { val a = T[t * 3]; val b = T[t * 3 + 1]; val c = T[t * 3 + 2]; if (!head[a] || !head[b] || !head[c]) continue
            val i = (((px(a) + px(b) + px(c)) / 3 - cx) / rm * 0.5f + 0.5f) * G; val j = (((py(a) + py(b) + py(c)) / 3 - cy) / rm * 0.5f + 0.5f) * G
            if (i >= 0f && j >= 0f && i < G && j < G) { val q = j.toInt() * G + i.toInt(); fr[q] = max(fr[q], (dp[a] + dp[b] + dp[c]) / 3) } }
        val sh = ArrayList<Float>()
        for (j in 0 until G) for (i in 0 until G) { val e = fr[j * G + i]; if (e == -Float.MAX_VALUE) continue
            val x = ((i + 0.5f) / G - 0.5f) * 2 * rm; val y = ((j + 0.5f) / G - 0.5f) * 2 * rm; if (hypot(x, y) > 0.7f * rm) continue
            HeadPatch.front(body, field, n, thr, r, cx + x, cy + y)?.let { sh.add(it - e) } }
        if (sh.size < 20) return null
        sh.sort(); val shift = sh[sh.size / 2]
        for (i in 0 until nv) { V[i * 3] += shift * body.dx; V[i * 3 + 1] += shift * body.dy }
        // mento e nuca nella foto: sotto quella linea comanda il corpo
        val chin = floatArrayOf(pts[152 * 3], pts[152 * 3 + 1])

        val ring = (0 until nv).filter { abs(al[it] - base - f1.height * 0.26f) < f1.height * 0.03f }
        val np = ring.maxByOrNull { hypot(px(it) - chin[0], py(it) - chin[1]) } ?: return null; val nape = floatArrayOf(px(np), py(np))
        val dx = nape[0] - chin[0]; val dy = nape[1] - chin[1]; val up = if ((cx - chin[0]) * -dy + (cy - chin[1]) * dx >= 0f) 1f else -1f
        // orecchie più spesse: in una testa piccola sono più sottili di una cella e sparirebbero
        val ear = FloatArray(nv); for (k in tpl.names.indices) if ("ear" in tpl.names[k]) for (i in 0 until nv) { val s = tpl.shapes[k]; ear[i] = max(ear[i], abs(s[i * 3]) + abs(s[i * 3 + 1]) + abs(s[i * 3 + 2])) }
        val em = ear.max().coerceAtLeast(1e-6f); val nor = FaceWarp.normals(V, f1.tri); val sg = if (f1.mirrored) -1f else 1f
        for (i in 0 until nv) { val e = ease((ear[i] / em - 0.15f) / 0.3f) * EAR * f1.height * sg; if (e != 0f) for (c in 0..2) V[i * 3 + c] += nor[i * 3 + c] * e }
        val fit = closed(HeadFit.Fit(V, f1.tri, f1.weights, f1.names, f1.err, f1.height, f1.mirrored, f1.pose, f1.denseErr, f1.densePoints))
        val at = HashMap<Int, Int>(); for (i in tpl.lmMp.indices) at[tpl.lmMp[i]] = tpl.lmV[i]
        val eyes = listOf(Triple(33, 133, 0.46f), Triple(263, 362, 0.46f), Triple(61, 291, 0.44f)).mapNotNull { (a, b, rr) -> val i = at[a] ?: return@mapNotNull null; val j = at[b] ?: return@mapNotNull null
            var e = 0f; for (c in 0..2) e += (V[i * 3 + c] - V[j * 3 + c]) * (V[i * 3 + c] - V[j * 3 + c]); e = sqrt(e)
            // il davanti dello stampo è −Y: il bulbo sta appena dietro gli angoli dell'occhio
            FloatArray(4) { c -> if (c == 3) rr * e else (V[i * 3 + c] + V[j * 3 + c]) / 2 + R[c * 3 + 1] * (rr - 0.1f) * e } }
        val grid = HeadFit.Grid(HeadFit.Sdf(fit, f1.height * 0.12f), 80)
        // occhi e bocca: le fessure dello stampo danno buchi, si chiudono
        val soft = listOf(33, 133, 263, 362, 13, 14, 61, 291).mapNotNull { at[it] }; val g = grid.g; val m = grid.m
        val solid = BooleanArray(g.size) { g[it] < 0f }; val fat = HeadPatch.spread(solid, m, SLIT); val back = HeadPatch.spread(BooleanArray(g.size) { !fat[it] }, m, SLIT)
        for (q in g.indices) if (!solid[q] && !back[q]) { val x = grid.lo[0] + q % m * grid.st[0]; val y = grid.lo[1] + q / m % m * grid.st[1]; val z = grid.lo[2] + q / (m * m) * grid.st[2]
            if (soft.any { (V[it * 3] - x) * (V[it * 3] - x) + (V[it * 3 + 1] - y) * (V[it * 3 + 1] - y) + (V[it * 3 + 2] - z) * (V[it * 3 + 2] - z) < 0.012f * f1.height * f1.height }) g[q] = -grid.st[0] * 0.5f }
        return Mold(fit, grid, body, w, cx, cy, o1, chin, nape, up, grown, eyes)
    }

    /** Chiude i buchi della testa deformabile (collo, occhi): con la testa coricata il conto degli attraversamenti ci passerebbe dentro. */
    fun closed(f: HeadFit.Fit): HeadFit.Fit {
        val T = f.tri; val next = HashMap<Int, Int>(); val all = HashSet<Long>()
        for (t in 0 until T.size / 3) for (e in 0..2) all.add(T[t * 3 + e].toLong() shl 32 or T[t * 3 + (e + 1) % 3].toLong())
        for (e in all) { val a = (e shr 32).toInt(); val b = e.toInt(); if ((b.toLong() shl 32 or a.toLong()) !in all) next[b] = a }
        if (next.isEmpty()) return f
        val V = ArrayList<Float>(f.v.size + 60); for (x in f.v) V.add(x); val tri = ArrayList<Int>(T.size + next.size * 3); for (x in T) tri.add(x)
        while (next.isNotEmpty()) {
            val s = next.keys.first(); val loop = ArrayList<Int>(); var c = s
            while (true) { val nx = next.remove(c) ?: break; loop.add(c); c = nx; if (c == s) break }
            if (loop.size < 3) continue
            val m = V.size / 3; for (k in 0..2) V.add(loop.map { f.v[it * 3 + k] }.average().toFloat())
            for (i in loop.indices) { tri.add(loop[i]); tri.add(loop[(i + 1) % loop.size]); tri.add(m) }
        }
        return HeadFit.Fit(V.toFloatArray(), tri.toIntArray(), f.weights, f.names, f.err, f.height, f.mirrored, f.pose, f.denseErr, f.densePoints)
    }

    /** Mette lo stampo nel volume (sul posto): al posto della testa del motore, unito al corpo sul collo. Torna le celle cambiate. */
    fun apply(field: FloatArray, n: Int, r: Float, thr: Float, m: Mold, k: Float): Int {
        val cell = 2f * r / (n - 1); var c = 0; val seam = ArrayList<Int>(); val nn = n * n
        val hx = FloatArray(nn); for (j in 0 until n) for (i in 0 until n) hx[j * n + i] = m.px(-r + i * cell, -r + j * cell)
        for (kk in 0 until n) { val z = -r + kk * cell; val py = m.py(z)
            for (j in 0 until n) for (i in 0 until n) {
                val q = i + n * (j + n * kk); val w = m.weight(hx[j * n + i], py); val d = m.dist(-r + i * cell, -r + j * cell, z)
                if (w <= 0f && d >= 0f) continue
                val h = (thr - d * k).coerceIn(0f, 2 * thr); val o = field[q].coerceIn(0f, 2 * thr)
                val v = max(h, h * w + o * (1 - w)); if ((v > thr) != (field[q] > thr)) c++
                field[q] = if (w >= 1f) h else v
                if (w < 1f && i in 1 until n - 1 && j in 1 until n - 1 && kk in 1 until n - 1) seam.add(q) } }
        val idx = seam.toIntArray(); val t = FloatArray(idx.size); val st = intArrayOf(1, -1, n, -n, nn, -nn); fun at(q: Int) = field[q].coerceIn(0f, 2 * thr)
        repeat(4) { for (a in idx.indices) { var s = 2 * at(idx[a]); for (e in st) s += at(idx[a] + e); t[a] = s / 8 }; for (a in idx.indices) field[idx[a]] = t[a] }
        return c
    }

    /** Valori nei punti per la rifinitura: dove c'è lo stampo vale il volume [field] già cucito, altrove [orig], il motore. */
    fun values(pts: FloatArray, orig: FloatArray, field: FloatArray, n: Int, r: Float, m: Mold): FloatArray {
        val o = FloatArray(3)
        for (q in 0 until pts.size / 3) { o[0] = pts[q * 3]; o[1] = pts[q * 3 + 1]; o[2] = pts[q * 3 + 2]
            if (m.weight(m.px(o[0], o[1]), m.py(o[2])) > 0f || m.dist(o[0], o[1], o[2]) < 0.5f * m.reach) orig[q] = HeadPatch.sample(field, n, r, o) }
        return orig
    }
}
