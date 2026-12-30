package it.nik.foto3d.mesh

import java.util.BitSet
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Taglia un pezzo di una superficie chiusa e ce ne cuce un altro, senza fessure: i due bordi stanno sulla stessa linea, i punti dell'uno si mettono anche
 * sull'altro e poi si fondono. Serve a [PrintFace]: un modello da stampare dev'essere una superficie sola, chiusa.
 */
internal class Sheet(val v: DoubleArray, val f: IntArray, val col: FloatArray, val tag: DoubleArray? = null) {
    val n get() = v.size / 3; val tris get() = f.size / 3

    /** Una superficie che cresce: punti, colori e un numero per punto ([tag]) che si divide insieme a loro. */
    class Grow(s: Sheet) {
        private var v = s.v.copyOf(s.v.size + 3 * 4096); private var c = s.col.copyOf(s.col.size + 3 * 4096); private var t = s.tag?.copyOf(s.n + 4096); var n = s.n; private set
        fun x(i: Int, q: Int) = v[i * 3 + q]
        fun tag(i: Int) = t!![i]
        /** Il punto a [k] fra [a] e [b]. */
        fun between(a: Int, b: Int, k: Double): Int {
            if (n * 3 + 3 > v.size) { v = v.copyOf(v.size * 2); c = c.copyOf(c.size * 2); t = t?.copyOf(t!!.size * 2) }
            for (q in 0..2) { v[n * 3 + q] = v[a * 3 + q] * (1 - k) + v[b * 3 + q] * k; c[n * 3 + q] = (c[a * 3 + q] * (1 - k) + c[b * 3 + q] * k).toFloat() }
            t?.let { it[n] = it[a] * (1 - k) + it[b] * k }; return n++
        }
        /** Il punto [m] a metà fra [a] e [b] va dove passerebbe una curva con le loro normali. */
        fun curve(m: Int, a: Int, b: Int, nor: FloatArray) {
            var na = 0.0; var nb = 0.0; var ab = 0.0; for (q in 0..2) { val d = v[b * 3 + q] - v[a * 3 + q]; na += d * nor[a * 3 + q]; nb += d * nor[b * 3 + q]; ab += nor[a * 3 + q] * nor[b * 3 + q] }
            if (ab > .7) for (q in 0..2) v[m * 3 + q] += (nb * nor[b * 3 + q] - na * nor[a * 3 + q]) / 8
        }
        fun sheet(f: IntArray) = Sheet(v.copyOf(n * 3), f, c.copyOf(n * 3), t?.copyOf(n))
    }

    companion object {
        private val NIL = DoubleArray(0)
        fun key(a: Int, b: Int) = (min(a, b).toLong() shl 32) or max(a, b).toLong()

        /** Il triangolo (a, b, c) coi lati divisi in [ab], [bc], [ca] (−1 = intero). */
        private fun split(o: IntList, a: Int, b: Int, c: Int, ab: Int, bc: Int, ca: Int) {
            fun t(x: Int, y: Int, z: Int) { o.add(x); o.add(y); o.add(z) }
            val k = (if (ab >= 0) 1 else 0) + (if (bc >= 0) 2 else 0) + (if (ca >= 0) 4 else 0)
            when (k) {
                0 -> t(a, b, c); 1 -> { t(a, ab, c); t(ab, b, c) }; 2 -> { t(b, bc, a); t(bc, c, a) }; 4 -> { t(c, ca, b); t(ca, a, b) }
                3 -> { t(ab, b, bc); t(a, ab, bc); t(a, bc, c) }; 6 -> { t(bc, c, ca); t(b, bc, ca); t(b, ca, a) }; 5 -> { t(ca, a, ab); t(c, ca, ab); t(c, ab, b) }
                else -> { t(a, ab, ca); t(ab, b, bc); t(ca, bc, c); t(ab, bc, ca) }
            }
        }
    }

    /** I triangoli [near] coi lati più corti di [h]: i vicini si dividono insieme, così non si apre niente. I punti nuovi seguono la curva della superficie: in piano, coi triangoli grandi, si vedrebbero le facce. */
    fun refine(h: Double, near: (Sheet, Int) -> Boolean): Sheet {
        var s = this
        repeat(7) {
            val mid = HashMap<Long, Int>(); val g = Grow(s); val nor = Body.normals(FloatArray(s.v.size) { s.v[it].toFloat() }, s.f)
            for (t in 0 until s.tris) { if (!near(s, t)) continue
                for (k in 0..2) { val a = s.f[t * 3 + k]; val b = s.f[t * 3 + (k + 1) % 3]; if (s.dist(a, b) > h) mid.getOrPut(key(a, b)) { g.between(a, b, .5).also { g.curve(it, a, b, nor) } } } }
            if (mid.isEmpty()) return s
            val o = IntList(s.f.size + mid.size * 6)
            for (t in 0 until s.tris) { val a = s.f[t * 3]; val b = s.f[t * 3 + 1]; val c = s.f[t * 3 + 2]; split(o, a, b, c, mid[key(a, b)] ?: -1, mid[key(b, c)] ?: -1, mid[key(c, a)] ?: -1) }
            s = g.sheet(o.toArray())
        }
        return s
    }

    fun dist(a: Int, b: Int): Double { var d = 0.0; for (q in 0..2) { val x = v[a * 3 + q] - v[b * 3 + q]; d += x * x }; return sqrt(d) }

    /** Divisa lungo la linea dove [e] passa per zero. [side] = da che parte sta ogni triangolo (−1 dentro, 1 fuori, 0 = non riguarda). */
    class Split(val s: Sheet, val side: ByteArray)

    /** [e] = il valore in un punto (x, y, z, tag); [mine] = i punti che riguarda: gli altri lati non si toccano. */
    fun split(mine: (Int) -> Boolean, e: (Double, Double, Double, Double) -> Double): Split {
        val val0 = DoubleArray(n) { if (mine(it)) e(v[it * 3], v[it * 3 + 1], v[it * 3 + 2], tag?.get(it) ?: 0.0) else Double.NaN }; val cut = HashMap<Long, Double>(); val zero = BitSet(n)
        for (t in 0 until tris) for (k in 0..2) {
            val a = f[t * 3 + k]; val b = f[t * 3 + (k + 1) % 3]; if (val0[a].isNaN() || val0[b].isNaN() || (val0[a] < 0) == (val0[b] < 0)) continue; val q = key(a, b); if (q in cut) continue
            val i = min(a, b); val j = max(a, b); var lo = 0.0; var hi = 1.0; val neg = val0[i] < 0            // si cerca il punto esatto: la linea dev'essere la stessa per tutti e due i pezzi
            repeat(16) { val m = (lo + hi) / 2
                fun x(c: Int) = v[i * 3 + c] * (1 - m) + v[j * 3 + c] * m
                if ((e(x(0), x(1), x(2), if (tag == null) 0.0 else tag[i] * (1 - m) + tag[j] * m) < 0) == neg) lo = m else hi = m }
            cut[q] = (lo + hi) / 2
        }
        for ((q, k) in cut) { if (k < .04) zero.set((q ushr 32).toInt()) else if (k > .96) zero.set(q.toInt()) }           // un taglio a un pelo da un punto passa per il punto: niente schegge
        val g = Grow(this); val at = HashMap<Long, Int>(); for ((q, k) in cut) { val i = (q ushr 32).toInt(); val j = q.toInt(); if (!zero.get(i) && !zero.get(j)) at[q] = g.between(i, j, k) }
        val o = IntList(f.size + at.size * 6); val side = java.io.ByteArrayOutputStream(tris + at.size * 2); val part = IntList(16)
        fun sign(i: Int) = if (i >= n || zero.get(i)) 0 else if (val0[i].isNaN()) 9 else if (val0[i] < 0) -1 else 1
        for (t in 0 until tris) {
            val a = f[t * 3]; val b = f[t * 3 + 1]; val c = f[t * 3 + 2]; part.clear(); split(part, a, b, c, at[key(a, b)] ?: -1, at[key(b, c)] ?: -1, at[key(c, a)] ?: -1)
            for (k in 0 until part.size step 3) {
                var s = 0; var far = false; for (q in 0..2) { val x = sign(part[k + q]); if (x == 9) far = true else if (s == 0) s = x }
                if (far) s = 0 else if (s == 0) {
                    fun m(q: Int) = (g.x(part[k], q) + g.x(part[k + 1], q) + g.x(part[k + 2], q)) / 3
                    s = if (e(m(0), m(1), m(2), if (tag == null) 0.0 else (g.tag(part[k]) + g.tag(part[k + 1]) + g.tag(part[k + 2])) / 3) < 0) -1 else 1 }
                for (q in 0..2) o.add(part[k + q]); side.write(s)
            }
        }
        return Split(g.sheet(o.toArray()), side.toByteArray())
    }

    /** Tutti i triangoli collegati a uno di [seeds], restando fra quelli [ok]. */
    fun flood(seeds: IntArray, ok: (Int) -> Boolean): BooleanArray {
        val who = HashMap<Long, IntArray>(); for (t in 0 until tris) if (ok(t)) for (k in 0..2) { val q = key(f[t * 3 + k], f[t * 3 + (k + 1) % 3]); val x = who[q]; if (x == null) who[q] = intArrayOf(t, -1) else if (x[1] < 0) x[1] = t }
        val o = BooleanArray(tris); val st = IntList(1024); for (t in seeds) if (ok(t) && !o[t]) { o[t] = true; st.add(t) }; var at = 0
        while (at < st.size) { val t = st[at++]; for (k in 0..2) for (u in who[key(f[t * 3 + k], f[t * 3 + (k + 1) % 3])]!!) if (u >= 0 && !o[u]) { o[u] = true; st.add(u) } }
        return o
    }

    /** Solo i triangoli [keep], coi punti che usano. */
    fun only(keep: (Int) -> Boolean): Sheet {
        val id = IntArray(n) { -1 }; var k = 0; val o = IntList(f.size); for (t in 0 until tris) if (keep(t)) for (q in 0..2) { val i = f[t * 3 + q]; if (id[i] < 0) id[i] = k++; o.add(id[i]) }
        val nv = DoubleArray(k * 3); val nc = FloatArray(k * 3); val nt = tag?.let { DoubleArray(k) }; for (i in 0 until n) if (id[i] >= 0) { for (q in 0..2) { nv[id[i] * 3 + q] = v[i * 3 + q]; nc[id[i] * 3 + q] = col[i * 3 + q] }; nt?.set(id[i], tag!![i]) }
        return Sheet(nv, o.toArray(), nc, nt)
    }

    /** Senza i pezzetti staccati di meno di [few] triangoli: bollicine chiuse che una cucitura può lasciare dentro. */
    fun crumbs(few: Int): Sheet {
        val up = IntArray(n) { it }; fun top(x: Int): Int { var y = x; while (up[y] != y) { up[y] = up[up[y]]; y = up[y] }; return y }
        for (t in 0 until tris) { val a = top(f[t * 3]); up[top(f[t * 3 + 1])] = a; up[top(f[t * 3 + 2])] = a }
        val c = IntArray(n); for (t in 0 until tris) c[top(f[t * 3])]++; return if (c.none { it in 1 until few }) this else only { c[top(f[it * 3])] >= few }
    }

    /** Dove la superficie finisce: giri di punti, nel verso dei triangoli. null se un punto sta su due giri: non si sa come cucirlo. */
    fun rims(): List<IntArray>? {
        val s = HashSet<Long>(f.size * 2); for (t in 0 until tris) for (k in 0..2) s.add((f[t * 3 + k].toLong() shl 32) or f[t * 3 + (k + 1) % 3].toLong())
        val next = HashMap<Int, Int>(); for (q in s) { val a = (q ushr 32).toInt(); val b = q.toInt(); if (((b.toLong() shl 32) or a.toLong()) !in s) { if (next.put(a, b) != null) return null } }
        return loops(next)
    }

    /**
     * La superficie senza i triangoli [off], e i giri di punti dove li toccava, nel verso di quelli che restano, dal più lungo. Un punto dove il bordo passa due
     * volte (due lembi che si toccano lì e basta) diventa un punto per lembo.
     */
    fun without(off: BooleanArray): Pair<Sheet, List<IntArray>> {
        val s = HashSet<Long>(); for (t in 0 until tris) if (off[t]) for (k in 0..2) s.add((f[t * 3 + (k + 1) % 3].toLong() shl 32) or f[t * 3 + k].toLong())
        val o = IntList(f.size); val edge = IntList(1024); val from = HashMap<Int, Int>(); val twice = HashMap<Int, IntList>()
        for (t in 0 until tris) if (!off[t]) for (k in 0..2) { val a = f[t * 3 + k]; val b = f[t * 3 + (k + 1) % 3]; if (((a.toLong() shl 32) or b.toLong()) in s) { edge.add(o.size); if (from.put(a, b) != null) twice[a] = IntList(16) }; o.add(a) }
        val nv = DoubleList(v.size + 64); val nc = FloatList(col.size + 64); for (x in v) nv.add(x); for (x in col) nc.add(x); var many = n
        if (twice.isNotEmpty()) {
            for (h in 0 until o.size) twice[o[h]]?.add(h)
            for ((p, hs) in twice) {          // i triangoli attorno al punto, a gruppi: stanno insieme se hanno un lato in comune che parte da lì
                val h = hs.toArray(); val g = IntArray(h.size) { it }; fun top(x: Int): Int { var y = x; while (g[y] != y) y = g[y]; return y }
                val by = HashMap<Int, Int>(); for (q in h.indices) { val t = h[q] / 3 * 3; for (c in 1..2) { val x = o[t + (h[q] - t + c) % 3]; val was = by.put(x, q); if (was != null) g[top(q)] = top(was) } }
                val id = HashMap<Int, Int>(); for (q in h.indices) { val r = top(q); o[h[q]] = id.getOrPut(r) { if (id.isEmpty()) p else { for (c in 0..2) { nv.add(v[p * 3 + c]); nc.add(col[p * 3 + c]) }; many++ } } }
            }
        }
        val fa = o.toArray(); val next = HashMap<Int, Int>(); for (e in 0 until edge.size) { val h = edge[e]; next[fa[h]] = fa[h / 3 * 3 + (h % 3 + 1) % 3] }
        val r = Sheet(nv.toArray(), fa, nc.toArray()); return r to (r.loops(next) ?: emptyList())
    }

    private fun loops(next: HashMap<Int, Int>): List<IntArray>? {
        val out = ArrayList<IntArray>(); while (next.isNotEmpty()) { val a = next.keys.first(); val r = IntList(256); var i = a; do { r.add(i); i = next.remove(i) ?: return null } while (i != a); out.add(r.toArray()) }
        return out.sortedByDescending { length(it) }
    }
    fun length(rim: IntArray): Double { var l = 0.0; for (k in rim.indices) l += dist(rim[k], rim[(k + 1) % rim.size]); return l }

    /** I triangoli [f] più un ventaglio in ognuno dei buchi [rims], che girano nel verso dei triangoli. */
    fun fill(f: IntList, rims: List<IntArray>): Sheet {
        val nv = DoubleList(v.size + rims.size * 3); val nc = FloatList(col.size + rims.size * 3); for (x in v) nv.add(x); for (x in col) nc.add(x); var k = n
        for (r in rims) { for (q in 0..2) { nv.add(r.sumOf { v[it * 3 + q] } / r.size); nc.add((r.sumOf { col[it * 3 + q].toDouble() } / r.size).toFloat()) }; for (i in r.indices) { f.add(r[(i + 1) % r.size]); f.add(r[i]); f.add(k) }; k++ }
        return Sheet(nv.toArray(), f.toArray(), nc.toArray())
    }

    /** Lati che non hanno esattamente due triangoli, uno per verso: 0 = superficie chiusa. */
    fun open(): Int {
        val a = LongArray(f.size) { val t = it / 3 * 3; val x = f[it]; val y = f[t + (it - t + 1) % 3]; (key(x, y) shl 1) or (if (x < y) 0L else 1L) }; a.sort(); var bad = 0; var i = 0          // i numeri dei punti stanno in 31 bit
        while (i < a.size) { var j = i; while (j < a.size && a[j] ushr 1 == a[i] ushr 1) j++; if (j - i != 2 || a[i] == a[i + 1]) bad++; i = j }
        return bad
    }

    /** I triangoli con due lati sul bordo [rim] si dividono in tre: poi ogni lato del bordo si può dividere da solo. */
    private fun single(rim: IntArray): Sheet {
        val on = HashSet<Long>(); for (k in rim.indices) on.add(key(rim[k], rim[(k + 1) % rim.size])); val g = Grow(this); val o = IntList(f.size + 64)
        for (t in 0 until tris) { val a = f[t * 3]; val b = f[t * 3 + 1]; val c = f[t * 3 + 2]
            if ((0..2).count { key(f[t * 3 + it], f[t * 3 + (it + 1) % 3]) in on } < 2) { o.add(a); o.add(b); o.add(c) } else { val m = g.between(g.between(a, b, .5), c, 1 / 3.0); for (x in intArrayOf(a, b, m, b, c, m, c, a, m)) o.add(x) } }
        return g.sheet(o.toArray())
    }

    /**
     * Cuce [patch] nel buco di questa superficie. [rim] = il bordo del buco qui, [edge] = quello della toppa: girano in versi opposti sulla stessa linea. I punti
     * del bordo sono quelli di tutti e due, e stanno dove dice questa superficie; [soft] = fin dove la toppa si piega per arrivarci (0 = resta com'è), e poi la cucitura si liscia.
     */
    fun sew(rim: IntArray, patch: Sheet, edge: IntArray, soft: Double = 0.0): Sheet? {
        val A = single(rim); val B = patch.single(edge); val back = edge.reversedArray(); val n = rim.size; val m = back.size; if (n < 3 || m < 3) return null
        val at = DoubleArray(n + 1); for (k in 0 until n) at[k + 1] = at[k] + A.dist(rim[k], rim[(k + 1) % n]); val L = at[n]; if (L <= 0) return null
        // dove cade ogni punto della toppa lungo il bordo del buco
        val pos = DoubleArray(m) { j -> var best = 1e300; var p = 0.0
            for (k in 0 until n) { val a = rim[k] * 3; val b = rim[(k + 1) % n] * 3; var dd = 0.0; var ed = 0.0; for (q in 0..2) { val d = A.v[b + q] - A.v[a + q]; dd += d * d; ed += d * (B.v[back[j] * 3 + q] - A.v[a + q]) }
                val t = if (dd > 0) (ed / dd).coerceIn(0.0, 1.0) else 0.0; var e = 0.0; for (q in 0..2) { val x = A.v[a + q] + (A.v[b + q] - A.v[a + q]) * t - B.v[back[j] * 3 + q]; e += x * x }; if (e < best) { best = e; p = at[k] + (at[k + 1] - at[k]) * t } }
            p }
        // in fila, un giro solo: un punto fuori posto per un soffio si rimette dopo il precedente
        val first = pos.indices.minByOrNull { pos[it] }!!; val ord = IntArray(m) { (first + it) % m }; val p = DoubleArray(m) { pos[ord[it]] }; val gap = L * 1e-6; var worst = 0.0
        for (j in 1 until m) if (p[j] < p[j - 1] + gap) { worst = max(worst, p[j - 1] - p[j]); p[j] = p[j - 1] + gap }
        if (p[m - 1] >= L + p[0] || worst > .05 * L) return null
        // i punti del bordo comune: quelli del buco, più quelli della toppa che non ci cadono sopra
        val g = Grow(A); val snap = L / n * .08; class On(val id: Int, val at: Double); val all = ArrayList<On>(); for (k in 0 until n) all.add(On(rim[k], at[k])); val to = IntArray(m); val used = HashSet<Int>()
        for (j in 0 until m) { val x = p[j] % L; var k = at.binarySearch(x, 0, n); if (k < 0) k = -k - 2; k = k.coerceIn(0, n - 1); val kn = (k + 1) % n
            val before = (if (j > 0) p[j - 1] else p[m - 1] - L) - p[j]; val after = (if (j < m - 1) p[j + 1] else p[0] + L) - p[j]          // solo se lì attorno non c'è un altro: sennò la fila si scambia
            val near = if (x - at[k] < snap && before < at[k] - x) rim[k] else if (at[k + 1] - x < snap && after > at[k + 1] - x) rim[kn] else -1
            if (near >= 0 && used.add(near)) { to[j] = near; continue }
            to[j] = g.between(rim[k], rim[kn], ((x - at[k]) / max(at[k + 1] - at[k], 1e-12)).coerceIn(.001, .999)); all.add(On(to[j], x)) }
        all.sortBy { it.at }; val ring = IntArray(all.size) { all[it].id }; val where = HashMap<Int, Int>(); for (i in ring.indices) where[ring[i]] = i
        // da una parte e dall'altra, ogni triangolo sul bordo diventa un ventaglio coi punti in più
        val out = IntList(A.f.size + B.f.size + all.size * 12)
        fun fan(a: Int, b: Int, c: Int, up: Boolean) { val i = where[a]!!; var k = i; val end = where[b]!!; var guard = 0
            while (k != end && guard++ <= ring.size) { val j = Math.floorMod(k + (if (up) 1 else -1), ring.size); out.add(ring[k]); out.add(ring[j]); out.add(c); k = j } }
        val on = HashMap<Long, Boolean>(); for (k in 0 until n) on[(rim[k].toLong() shl 32) or rim[(k + 1) % n].toLong()] = true
        for (t in 0 until A.tris) { val a = A.f[t * 3]; val b = A.f[t * 3 + 1]; val c = A.f[t * 3 + 2]; val k = (0..2).firstOrNull { on.containsKey((A.f[t * 3 + it].toLong() shl 32) or A.f[t * 3 + (it + 1) % 3].toLong()) }
            if (k == null) { out.add(a); out.add(b); out.add(c) } else fan(A.f[t * 3 + k], A.f[t * 3 + (k + 1) % 3], A.f[t * 3 + (k + 2) % 3], true) }
        if (soft > 0) B.bend(IntArray(m) { back[ord[it]] }, DoubleArray(m * 3) { g.x(to[it / 3], it % 3) - B.v[back[ord[it / 3]] * 3 + it % 3] }, soft)
        val base = g.n; val id = IntArray(B.n) { -1 }; for (j in 0 until m) id[back[ord[j]]] = to[j]; val nv = DoubleList(B.v.size); val nc = FloatList(B.col.size); var many = 0
        for (i in 0 until B.n) if (id[i] < 0) { id[i] = base + many++; for (q in 0..2) { nv.add(B.v[i * 3 + q]); nc.add(B.col[i * 3 + q]) } }
        val eb = HashSet<Long>(); for (k in 0 until m) eb.add((edge[k].toLong() shl 32) or edge[(k + 1) % m].toLong())
        for (t in 0 until B.tris) { val k = (0..2).firstOrNull { ((B.f[t * 3 + it].toLong() shl 32) or B.f[t * 3 + (it + 1) % 3].toLong()) in eb }
            if (k == null) for (q in 0..2) out.add(id[B.f[t * 3 + q]]) else fan(id[B.f[t * 3 + k]], id[B.f[t * 3 + (k + 1) % 3]], id[B.f[t * 3 + (k + 2) % 3]], false) }
        val s = g.sheet(IntArray(0)); return Sheet(s.v + nv.toArray(), out.toArray(), s.col + nc.toArray()).also { if (soft > 0) it.smooth(ring) }
    }

    /** Chi sta vicino a chi: per ogni punto da [start], i suoi vicini in [nb]. */
    private class Near(s: Sheet) {
        val start = IntArray(s.n + 1); val nb = IntArray(s.f.size)
        init { for (i in s.f) start[i + 1]++; for (i in 0 until s.n) start[i + 1] += start[i]; val at = start.copyOf(s.n); for (h in s.f.indices) { val t = h / 3 * 3; nb[at[s.f[h]]++] = s.f[t + (h - t + 1) % 3] } }          // sul bordo ne manca uno, e non importa
    }

    /** Sposta i punti [k] di [d] e si porta dietro chi sta attorno, sempre meno, fino a [reach]. */
    private fun bend(k: IntArray, d: DoubleArray, reach: Double) {
        val a = Near(this); val far = DoubleArray(n) { Double.MAX_VALUE }; val list = IntList(4096); val move = HashMap<Int, DoubleArray>(); val fixed = HashSet<Int>()
        for (j in k.indices) { far[k[j]] = 0.0; list.add(k[j]); fixed.add(k[j]); move[k[j]] = doubleArrayOf(d[j * 3], d[j * 3 + 1], d[j * 3 + 2]) }
        var i = 0; while (i < list.size) { val p = list[i++]; for (q in a.start[p] until a.start[p + 1]) { val o = a.nb[q]; val x = far[p] + dist(p, o); if (x < reach && x < far[o]) { if (far[o] == Double.MAX_VALUE) { list.add(o); move[o] = DoubleArray(3) }; far[o] = x } } }
        val mine = list.toArray().filter { it !in fixed }.toIntArray(); val m = Array(n) { NIL }; for ((p, x) in move) m[p] = x
        repeat(80) { for (p in mine) { val x = m[p]; var c = 0; val t = DoubleArray(3); for (q in a.start[p] until a.start[p + 1]) { val o = m[a.nb[q]]; c++; if (o.isNotEmpty()) for (e in 0..2) t[e] += o[e] }; for (e in 0..2) x[e] = t[e] / max(c, 1) } }
        for (p in list.toArray().toSet()) for (e in 0..2) v[p * 3 + e] += m[p][e]
    }

    /** Liscia la striscia attorno ai punti [k]: dove le due pelli non combaciavano a puntino resterebbero grinze. */
    private fun smooth(k: IntArray) {
        val a = Near(this); val w = HashMap<Int, Double>(); var line = k.toList(); for (p in k) w[p] = .6
        for (x in doubleArrayOf(.6, .45, .25)) { val next = ArrayList<Int>(); for (p in line) for (q in a.start[p] until a.start[p + 1]) if (a.nb[q] !in w) { w[a.nb[q]] = x; next.add(a.nb[q]) }; line = next }
        val p = w.keys.toIntArray(); val u = DoubleArray(p.size) { w[p[it]]!! }; val o = DoubleArray(p.size * 3)
        repeat(12) {
            for (i in p.indices) { val c = a.start[p[i] + 1] - a.start[p[i]]; for (e in 0..2) { var t = 0.0; for (q in a.start[p[i]] until a.start[p[i] + 1]) t += v[a.nb[q] * 3 + e]; o[i * 3 + e] = v[p[i] * 3 + e] * (1 - u[i]) + t / max(c, 1) * u[i] } }
            for (i in p.indices) for (e in 0..2) v[p[i] * 3 + e] = o[i * 3 + e]
        }
    }

    /** La superficie con in più i triangoli fra due file di punti che hanno gli stessi capi: [a] e [b] vanno dalla stessa parte, il davanti guarda chi vede [a] sopra e [b] sotto andando a destra. */
    fun zip(o: IntList, a: IntArray, b: IntArray) {
        var i = 0; var j = 0
        while (i < a.size - 1 || j < b.size - 1) {
            val up = if (i >= a.size - 1) false else if (j >= b.size - 1) true else dist(a[i + 1], b[j]) <= dist(a[i], b[j + 1])
            if (up) { if (a[i] != a[i + 1] && a[i] != b[j] && a[i + 1] != b[j]) { o.add(a[i]); o.add(b[j]); o.add(a[i + 1]) }; i++ } else { if (b[j] != b[j + 1] && a[i] != b[j] && a[i] != b[j + 1]) { o.add(a[i]); o.add(b[j]); o.add(b[j + 1]) }; j++ }
        }
    }
}

internal class DoubleList(cap: Int) {
    private var a = DoubleArray(max(cap, 16)); var size = 0; private set
    fun add(v: Double) { if (size == a.size) a = a.copyOf(a.size * 2); a[size++] = v }
    fun toArray() = a.copyOf(size)
}
