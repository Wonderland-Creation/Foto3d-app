package it.nik.foto3d.mesh

import kotlin.math.PI
import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Riparazione mirata, come in MeshLab: si tengono i triangoli originali (dettaglio, colori, nessuna perdita) e si
 * correggono solo i difetti:
 *  1. vertici doppi saldati, triangoli degeneri e doppi tolti;
 *  2. spigoli con più di due triangoli (non-manifold): restano i due che si accordano;
 *  3. briciole staccate tolte;
 *  4. normali coerenti (i triangoli girati al contrario si rigirano) e rivolte verso fuori;
 *  5. buchi chiusi con una toppa: taglio delle «orecchie» a partire dall'angolo più stretto, poi la toppa si
 *     infittisce fino alla lunghezza dei lati attorno, si regolarizza (scambio di diagonali, Delaunay) e si distende
 *     come una membrana tesa sul bordo, senza punte e senza triangoli lunghi.
 * Puro Kotlin: si prova nei test.
 */
object MeshRepair {
    const val HOLES_NONE = 0
    const val HOLES_SMALL = 1
    const val HOLES_ALL = 2

    class Options(
        val minIslandPct: Float = 1f,
        /** [HOLES_NONE], [HOLES_SMALL] (perimetro sotto il 60% della diagonale dell'ingombro: tiene il bordo esterno dei bassorilievi e il fondo aperto delle scansioni), [HOLES_ALL] */
        val holes: Int = HOLES_SMALL,
        val orient: Boolean = true,
        val nonManifold: Boolean = true,
    )

    class Result(val mesh: Mesh, val notes: List<String>, val holesFilled: Int, val holesLeft: Int)

    fun run(input: Mesh, o: Options = Options(), progress: (String, Float) -> Unit = { _, _ -> }): Result {
        val notes = ArrayList<String>()
        progress("Saldo i vertici…", 0.05f)
        var m = MeshImprove.weld(input)
        if (input.vCount - m.vCount > 0 && input.vCount < input.tCount * 3)
            notes.add("Saldati ${"%,d".format(input.vCount - m.vCount)} vertici doppi.")
        m = removeBadFaces(m, notes)
        if (o.nonManifold) { progress("Sistemo gli spigoli non-manifold…", 0.15f); m = fixNonManifold(m, notes) }
        if (o.minIslandPct > 0f) {
            progress("Tolgo le briciole…", 0.25f)
            val (k, removed) = MeshImprove.keepIslands(m, o.minIslandPct)
            if (removed > 0) notes.add("Tolti $removed pezzi staccati.")
            m = k
        }
        m = compact(m)
        if (m.tCount == 0) throw IllegalStateException("Dopo la pulizia non resta niente: la mesh era tutta difettosa.")
        if (o.orient) { progress("Giro le normali nel verso giusto…", 0.35f); orient(m, notes) }
        var filled = 0; var left = 0
        if (o.holes != HOLES_NONE) {
            progress("Chiudo i buchi…", 0.5f)
            val r = fillHoles(m, o.holes, progress)
            m = r.first; filled = r.second; left = r.third
            if (filled > 0) notes.add("Chiusi $filled ${if (filled == 1) "buco" else "buchi"} con toppe raccordate.")
            if (left > 0) notes.add("Lasciati aperti $left bordi grandi (es. il contorno di un bassorilievo): «Buchi: tutti» li chiude.")
        }
        progress("Fatto", 1f)
        return Result(m, notes, filled, left)
    }

    // ------------------------------------------------------------------ triangoli cattivi
    private fun removeBadFaces(m: Mesh, notes: MutableList<String>): Mesh {
        val e = m.extents()
        val eps = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) * 1e-14f
        val p = m.pos
        val keep = BooleanArray(m.tCount)
        var degenerate = 0
        val keys = HashSet<Long>(m.tCount * 2)
        var dup = 0
        val big = m.vCount >= (1 shl 21)
        for (t in 0 until m.tCount) {
            val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val c = m.idx[t * 3 + 2] * 3
            val ux = p[b] - p[a]; val uy = p[b + 1] - p[a + 1]; val uz = p[b + 2] - p[a + 2]
            val vx = p[c] - p[a]; val vy = p[c + 1] - p[a + 1]; val vz = p[c + 2] - p[a + 2]
            val cx = uy * vz - uz * vy; val cy = uz * vx - ux * vz; val cz = ux * vy - uy * vx
            if (cx * cx + cy * cy + cz * cz <= eps * eps) { degenerate++; continue }
            if (!big) {
                val s = intArrayOf(m.idx[t * 3], m.idx[t * 3 + 1], m.idx[t * 3 + 2]).also { it.sort() }
                if (!keys.add((s[0].toLong() shl 42) or (s[1].toLong() shl 21) or s[2].toLong())) { dup++; continue }
            }
            keep[t] = true
        }
        if (degenerate > 0) notes.add("Tolti $degenerate triangoli degeneri.")
        if (dup > 0) notes.add("Tolti $dup triangoli doppi.")
        return if (degenerate + dup == 0) m else filter(m, keep)
    }

    private fun filter(m: Mesh, keep: BooleanArray): Mesh {
        val idx = IntList(m.idx.size)
        for (t in 0 until m.tCount) if (keep[t]) for (q in 0..2) idx.add(m.idx[t * 3 + q])
        return Mesh(m.pos, idx.toArray(), m.col)
    }

    /** Su ogni spigolo con più di due triangoli ne restano due (uno per verso, se ci sono). */
    private fun fixNonManifold(m: Mesh, notes: MutableList<String>): Mesh {
        val he = HalfEdges(m.idx, m.vCount)
        val keep = BooleanArray(m.tCount) { true }
        var edges = 0
        val on = IntList(8)
        for (h in m.idx.indices) {
            val u = he.from(h); val v = he.to(h)
            if (he.faces(u, v) <= 2 || !he.isRep(h)) continue
            edges++
            on.clear()
            for (k in he.start[u] until he.start[u + 1]) { val x = he.out[k]; if (he.to(x) == v) on.add(x) }
            val nFwd = on.size
            for (k in he.start[v] until he.start[v + 1]) { val x = he.out[k]; if (he.to(x) == u) on.add(x) }
            // il primo in un verso e il primo nell'altro; se sono tutti nello stesso verso, i primi due
            val a = 0; val b = if (nFwd in 1 until on.size) nFwd else 1
            for (i in 0 until on.size) if (i != a && i != b) keep[on[i] / 3] = false
        }
        if (edges == 0) return m
        val removed = keep.count { !it }
        notes.add("Sistemati $edges spigoli non-manifold (tolti $removed triangoli di troppo).")
        return filter(m, keep)
    }

    /** Toglie i vertici non usati da nessun triangolo. */
    fun compact(m: Mesh): Mesh {
        val used = IntArray(m.vCount) { -1 }
        var n = 0
        for (v in m.idx) if (used[v] < 0) used[v] = n++
        if (n == m.vCount) return m
        val pos = FloatArray(n * 3); val col = m.col?.let { FloatArray(n * 3) }
        for (v in 0 until m.vCount) {
            val w = used[v]; if (w < 0) continue
            for (a in 0..2) { pos[w * 3 + a] = m.pos[v * 3 + a]; if (col != null) col[w * 3 + a] = m.col!![v * 3 + a] }
        }
        return Mesh(pos, IntArray(m.idx.size) { used[m.idx[it]] }, col)
    }

    // ------------------------------------------------------------------ normali coerenti
    /** Gira i triangoli in modo che i vicini si accordino, poi ogni pezzo con le normali verso fuori. Sul posto. */
    internal fun orient(m: Mesh, notes: MutableList<String>?) {
        val nt = m.tCount
        val he = HalfEdges(m.idx, m.vCount)
        val flip = BooleanArray(nt); val seen = BooleanArray(nt)
        val comp = IntArray(nt)
        val queue = IntArray(nt)
        var comps = 0
        for (s in 0 until nt) {
            if (seen[s]) continue
            var qh = 0; var qt = 0
            queue[qt++] = s; seen[s] = true; comp[s] = comps
            while (qh < qt) {
                val f = queue[qh++]
                for (e in 0..2) {
                    val h = f * 3 + e
                    val u = he.from(h); val v = he.to(h)
                    if (he.faces(u, v) != 2) continue
                    val o = he.other(h); if (o < 0) continue
                    val g = o / 3
                    if (seen[g]) continue
                    val same = he.from(o) == u   // stesso verso = incoerenti
                    flip[g] = flip[f] xor same
                    seen[g] = true; comp[g] = comps; queue[qt++] = g
                }
            }
            comps++
        }
        // verso fuori: volume con segno di ogni pezzo, misurato dal suo centro
        val vol = DoubleArray(comps); val cx = DoubleArray(comps * 3); val cn = IntArray(comps)
        val p = m.pos; val idx = m.idx
        for (t in 0 until nt) { val c = comp[t]; cn[c]++; for (a in 0..2) cx[c * 3 + a] += p[idx[t * 3] * 3 + a].toDouble() }
        for (t in 0 until nt) {
            val c = comp[t]
            val ox = cx[c * 3] / cn[c]; val oy = cx[c * 3 + 1] / cn[c]; val oz = cx[c * 3 + 2] / cn[c]
            var a = idx[t * 3] * 3; var b = idx[t * 3 + 1] * 3; val d = idx[t * 3 + 2] * 3
            if (flip[t]) { val x = a; a = b; b = x }
            val ax = p[a] - ox; val ay = p[a + 1] - oy; val az = p[a + 2] - oz
            val bx = p[b] - ox; val by = p[b + 1] - oy; val bz = p[b + 2] - oz
            val dx = p[d] - ox; val dy = p[d + 1] - oy; val dz = p[d + 2] - oz
            vol[c] += ax * (by * dz - bz * dy) - ay * (bx * dz - bz * dx) + az * (bx * dy - by * dx)
        }
        var flipped = 0
        for (t in 0 until nt) {
            val f = flip[t] xor (vol[comp[t]] < 0)
            if (f) { val x = idx[t * 3 + 1]; idx[t * 3 + 1] = idx[t * 3 + 2]; idx[t * 3 + 2] = x; flipped++ }
        }
        if (flipped > 0 && notes != null) notes.add("Rigirati ${"%,d".format(flipped)} triangoli (normali coerenti e verso fuori).")
    }

    // ------------------------------------------------------------------ buchi
    /** Ritorna mesh nuova, buchi chiusi, bordi lasciati aperti. */
    private fun fillHoles(m: Mesh, mode: Int, progress: (String, Float) -> Unit): Triple<Mesh, Int, Int> {
        val he = HalfEdges(m.idx, m.vCount)
        val loops = he.boundaryLoops()
        if (loops.isEmpty()) return Triple(m, 0, 0)
        val diag = MeshCheck.diag(m)
        val pos = FloatList(m.pos.size + 1024); for (x in m.pos) pos.add(x)
        val col = m.col?.let { c -> FloatList(c.size + 1024).also { l -> for (x in c) l.add(x) } }
        val idx = IntList(m.idx.size + 1024); for (x in m.idx) idx.add(x)
        val nor = m.normals()
        // spigoli già esistenti (per non creare doppioni con la toppa)
        val edgeSet = HashSet<Long>()
        fun ek(a: Int, b: Int) = if (a < b) (a.toLong() shl 32) or b.toLong() else (b.toLong() shl 32) or a.toLong()
        var filled = 0; var left = 0
        for ((li, loop) in loops.withIndex()) {
            progress("Chiudo i buchi…", 0.5f + 0.45f * li / loops.size)
            var per = 0f
            for (i in loop.indices) per += dist(pos, loop[i], loop[(i + 1) % loop.size])
            if (mode == HOLES_SMALL && (per > diag * 0.6f || loop.size > 2000)) { left++; continue }
            if (edgeSet.isEmpty()) for (t in 0 until m.tCount) for (e in 0..2) edgeSet.add(ek(m.idx[t * 3 + e], m.idx[t * 3 + (e + 1) % 3]))
            // normale media del bordo: dà il verso alla toppa e distingue gli angoli concavi
            var nx = 0f; var ny = 0f; var nz = 0f
            for (v in loop) { nx += nor[v * 3]; ny += nor[v * 3 + 1]; nz += nor[v * 3 + 2] }
            val patch = earClip(pos, loop, floatArrayOf(nx, ny, nz), edgeSet, ::ek)
            val target = per / loop.size
            refine(pos, col, patch, loop, target, edgeSet)
            for (i in 0 until patch.size) idx.add(patch[i])
            for (t in 0 until patch.size / 3) for (e in 0..2) edgeSet.add(ek(patch[t * 3 + e], patch[t * 3 + (e + 1) % 3]))
            filled++
        }
        return Triple(Mesh(pos.toArray(), idx.toArray(), col?.toArray()), filled, left)
    }

    private fun dist(p: FloatList, a: Int, b: Int): Float {
        val dx = p[a * 3] - p[b * 3]; val dy = p[a * 3 + 1] - p[b * 3 + 1]; val dz = p[a * 3 + 2] - p[b * 3 + 2]
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    /**
     * Taglio delle orecchie: ogni volta il vertice del bordo con l'angolo interno più stretto diventa un triangolo
     * (v, prima, dopo) — il verso opposto ai triangoli esistenti, quindi normali coerenti.
     */
    private fun earClip(p: FloatList, loop0: IntArray, n: FloatArray, edges: Set<Long>, ek: (Int, Int) -> Long): IntList {
        val out = IntList(loop0.size * 3)
        val cur = loop0.toMutableList()
        while (cur.size > 3) {
            var best = -1; var bestA = Float.MAX_VALUE; var bestDup = -1; var bestDupA = Float.MAX_VALUE
            for (i in cur.indices) {
                val a = interiorAngle(p, cur[(i - 1 + cur.size) % cur.size], cur[i], cur[(i + 1) % cur.size], n)
                val prev = cur[(i - 1 + cur.size) % cur.size]; val next = cur[(i + 1) % cur.size]
                if (edges.contains(ek(prev, next))) { if (a < bestDupA) { bestDupA = a; bestDup = i } }
                else if (a < bestA) { bestA = a; best = i }
            }
            val i = if (best >= 0) best else bestDup
            val prev = cur[(i - 1 + cur.size) % cur.size]; val next = cur[(i + 1) % cur.size]
            out.add(cur[i]); out.add(prev); out.add(next)
            cur.removeAt(i)
        }
        out.add(cur[1]); out.add(cur[0]); out.add(cur[2])
        return out
    }

    /** Angolo interno al vertice v del bordo (0..2π): sopra π è un angolo concavo. */
    private fun interiorAngle(p: FloatList, a: Int, v: Int, b: Int, n: FloatArray): Float {
        val ux = p[a * 3] - p[v * 3]; val uy = p[a * 3 + 1] - p[v * 3 + 1]; val uz = p[a * 3 + 2] - p[v * 3 + 2]
        val wx = p[b * 3] - p[v * 3]; val wy = p[b * 3 + 1] - p[v * 3 + 1]; val wz = p[b * 3 + 2] - p[v * 3 + 2]
        val lu = sqrt(ux * ux + uy * uy + uz * uz); val lw = sqrt(wx * wx + wy * wy + wz * wz)
        if (lu == 0f || lw == 0f) return 0f
        val ang = acos(((ux * wx + uy * wy + uz * wz) / (lu * lw)).coerceIn(-1f, 1f))
        // triangolo (v, a, b): normale (a−v)×(b−v); concorde con la superficie = angolo convesso
        val cx = uy * wz - uz * wy; val cy = uz * wx - ux * wz; val cz = ux * wy - uy * wx
        return if (cx * n[0] + cy * n[1] + cz * n[2] >= 0f) ang else (2 * PI).toFloat() - ang
    }

    /**
     * Toppa più fitta e distesa: i triangoli grandi si dividono nel baricentro, le diagonali si scambiano dove
     * migliora (Delaunay), i punti nuovi si distendono come una membrana sul bordo. Modifica [patch], [p] e [col].
     */
    private fun refine(p: FloatList, col: FloatList?, patch: IntList, loop: IntArray, target: Float, outer: Set<Long>) {
        val fixed = HashSet<Int>(); for (v in loop) fixed.add(v)
        if (loop.size <= 4) return
        val maxArea = target * target * 0.433f * 2.5f
        val tris = ArrayList<IntArray>(); for (t in 0 until patch.size / 3) tris.add(intArrayOf(patch[t * 3], patch[t * 3 + 1], patch[t * 3 + 2]))
        repeat(8) { round ->
            var split = 0
            val next = ArrayList<IntArray>(tris.size * 2)
            for (t in tris) {
                if (area(p, t) <= maxArea || tris.size + next.size > 20_000) { next.add(t); continue }
                val nv = p.size / 3
                for (a in 0..2) p.add((p[t[0] * 3 + a] + p[t[1] * 3 + a] + p[t[2] * 3 + a]) / 3f)
                if (col != null) for (a in 0..2) col.add((col[t[0] * 3 + a] + col[t[1] * 3 + a] + col[t[2] * 3 + a]) / 3f)
                next.add(intArrayOf(t[0], t[1], nv)); next.add(intArrayOf(t[1], t[2], nv)); next.add(intArrayOf(t[2], t[0], nv))
                split++
            }
            tris.clear(); tris.addAll(next)
            flipPass(p, tris, outer); flipPass(p, tris, outer)
            relax(p, col, tris, fixed, 12)
            if (split == 0 && round > 0) return@repeat
        }
        relax(p, col, tris, fixed, 40)
        patch.clear(); for (t in tris) { patch.add(t[0]); patch.add(t[1]); patch.add(t[2]) }
    }

    private fun area(p: FloatList, t: IntArray): Float {
        val a = t[0] * 3; val b = t[1] * 3; val c = t[2] * 3
        val ux = p[b] - p[a]; val uy = p[b + 1] - p[a + 1]; val uz = p[b + 2] - p[a + 2]
        val vx = p[c] - p[a]; val vy = p[c + 1] - p[a + 1]; val vz = p[c + 2] - p[a + 2]
        val cx = uy * vz - uz * vy; val cy = uz * vx - ux * vz; val cz = ux * vy - uy * vx
        return 0.5f * sqrt(cx * cx + cy * cy + cz * cz)
    }

    private fun angle(p: FloatList, at: Int, a: Int, b: Int): Float {
        val ux = p[a * 3] - p[at * 3]; val uy = p[a * 3 + 1] - p[at * 3 + 1]; val uz = p[a * 3 + 2] - p[at * 3 + 2]
        val wx = p[b * 3] - p[at * 3]; val wy = p[b * 3 + 1] - p[at * 3 + 1]; val wz = p[b * 3 + 2] - p[at * 3 + 2]
        val l = sqrt((ux * ux + uy * uy + uz * uz) * (wx * wx + wy * wy + wz * wz))
        return if (l == 0f) 0f else acos(((ux * wx + uy * wy + uz * wz) / l).coerceIn(-1f, 1f))
    }

    /** Scambio delle diagonali dentro la toppa dove la somma degli angoli opposti supera π (Delaunay). */
    private fun flipPass(p: FloatList, tris: MutableList<IntArray>, outer: Set<Long>) {
        val map = HashMap<Long, Int>()
        for ((i, t) in tris.withIndex()) for (e in 0..2) map[(t[e].toLong() shl 32) or t[(e + 1) % 3].toLong()] = i
        val existing = HashSet<Long>()
        fun uk(a: Int, b: Int) = if (a < b) (a.toLong() shl 32) or b.toLong() else (b.toLong() shl 32) or a.toLong()
        for (t in tris) for (e in 0..2) existing.add(uk(t[e], t[(e + 1) % 3]))
        val done = BooleanArray(tris.size)
        for (i in tris.indices) {
            if (done[i]) continue
            val t = tris[i]
            for (e in 0..2) {
                val a = t[e]; val b = t[(e + 1) % 3]; val c = t[(e + 2) % 3]
                val j = map[(b.toLong() shl 32) or a.toLong()] ?: continue
                if (done[j] || j == i) continue
                val s = tris[j]
                val d = s.firstOrNull { it != a && it != b } ?: continue   // due vertici uguali: triangolo senza area, non si gira
                if (angle(p, c, a, b) + angle(p, d, a, b) <= PI.toFloat() + 1e-4f) continue
                if (existing.contains(uk(c, d)) || outer.contains(uk(c, d))) continue
                tris[i] = intArrayOf(c, a, d); tris[j] = intArrayOf(d, b, c)
                existing.add(uk(c, d))
                done[i] = true; done[j] = true
                break
            }
        }
    }

    /** I punti nuovi vanno verso la media dei vicini (bordo fermo): membrana tesa, triangoli regolari. */
    private fun relax(p: FloatList, col: FloatList?, tris: List<IntArray>, fixed: Set<Int>, iters: Int) {
        val nb = HashMap<Int, HashSet<Int>>()
        for (t in tris) for (e in 0..2) {
            val a = t[e]; val b = t[(e + 1) % 3]
            if (a !in fixed) nb.getOrPut(a) { HashSet() }.add(b)
            if (b !in fixed) nb.getOrPut(b) { HashSet() }.add(a)
        }
        if (nb.isEmpty()) return
        val keys = nb.keys.toIntArray()
        val tmp = FloatArray(keys.size * 3)
        repeat(iters) {
            for ((k, v) in keys.withIndex()) {
                val s = nb[v]!!
                var x = 0f; var y = 0f; var z = 0f
                for (w in s) { x += p[w * 3]; y += p[w * 3 + 1]; z += p[w * 3 + 2] }
                tmp[k * 3] = x / s.size; tmp[k * 3 + 1] = y / s.size; tmp[k * 3 + 2] = z / s.size
            }
            for ((k, v) in keys.withIndex()) for (a in 0..2) p[v * 3 + a] = tmp[k * 3 + a]
        }
        if (col != null) for (v in keys) {
            val s = nb[v]!!
            for (a in 0..2) { var c = 0f; for (w in s) c += col[w * 3 + a]; col[v * 3 + a] = c / s.size }
        }
    }
}
