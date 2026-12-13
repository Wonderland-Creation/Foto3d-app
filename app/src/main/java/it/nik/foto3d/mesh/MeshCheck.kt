package it.nik.foto3d.mesh

import java.util.Locale
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Struttura dei mezzi spigoli di una mesh indicizzata, senza mappe di oggetti (regge milioni di triangoli):
 * il mezzo spigolo h = t*3+e va da idx[h] a idx[t*3+(e+1)%3]. Per ogni vertice, l'elenco dei mezzi spigoli che
 * partono da lì (CSR): trovare il gemello costa quanto il grado del vertice (~6).
 */
internal class HalfEdges(val idx: IntArray, nv: Int) {
    val start = IntArray(nv + 1)
    val out = IntArray(idx.size)

    init {
        for (h in idx.indices) start[idx[h] + 1]++
        for (v in 0 until nv) start[v + 1] += start[v]
        val fill = start.copyOf(nv)
        for (h in idx.indices) out[fill[idx[h]]++] = h
    }

    fun from(h: Int) = idx[h]
    fun to(h: Int) = idx[h - h % 3 + (h % 3 + 1) % 3]

    /** Quanti mezzi spigoli vanno da u a v. */
    fun count(u: Int, v: Int): Int {
        var n = 0
        for (k in start[u] until start[u + 1]) if (to(out[k]) == v) n++
        return n
    }

    /** Triangoli sullo spigolo (u, v), in tutti e due i versi. */
    fun faces(u: Int, v: Int) = count(u, v) + count(v, u)

    /** Il mezzo spigolo h è il rappresentante del suo spigolo (indice minimo fra tutti quelli che lo percorrono). */
    fun isRep(h: Int): Boolean {
        val u = from(h); val v = to(h)
        for (k in start[u] until start[u + 1]) { val o = out[k]; if (o < h && to(o) == v) return false }
        for (k in start[v] until start[v + 1]) { val o = out[k]; if (o < h && to(o) == u) return false }
        return true
    }

    /** Un altro mezzo spigolo sullo stesso spigolo (qualsiasi verso), o −1. */
    fun other(h: Int): Int {
        val u = from(h); val v = to(h)
        for (k in start[v] until start[v + 1]) { val o = out[k]; if (to(o) == u) return o }
        for (k in start[u] until start[u + 1]) { val o = out[k]; if (o != h && to(o) == v) return o }
        return -1
    }

    /**
     * Anelli di bordo (i buchi): sequenze di vertici seguendo i mezzi spigoli che hanno un solo triangolo.
     * Il verso è quello dei triangoli esistenti (u→v già usato): una toppa deve percorrere v→u.
     */
    fun boundaryLoops(): List<IntArray> {
        val bnd = BooleanArray(idx.size)
        for (h in idx.indices) bnd[h] = faces(from(h), to(h)) == 1
        val used = BooleanArray(idx.size)
        val loops = ArrayList<IntArray>()
        val cur = IntList(64)
        for (h0 in idx.indices) {
            if (!bnd[h0] || used[h0]) continue
            cur.clear()
            var h = h0
            var closed = false
            while (true) {
                used[h] = true
                cur.add(from(h))
                val v = to(h)
                if (v == from(h0)) { closed = true; break }
                var nx = -1
                for (k in start[v] until start[v + 1]) { val o = out[k]; if (bnd[o] && !used[o]) { nx = o; break } }
                if (nx < 0) break
                h = nx
            }
            if (closed && cur.size >= 3) loops.add(cur.toArray())
        }
        return loops
    }
}

/** Diagnosi di una mesh: cosa c'è che non va, in numeri. Puro Kotlin, si prova nei test. */
object MeshCheck {
    class Report(
        val vertices: Int, val triangles: Int,
        /** vertici nella stessa posizione (negli STL è normale: ogni triangolo ha i suoi) */
        val duplicateVerts: Int,
        val degenerate: Int, val duplicateFaces: Int,
        val boundaryEdges: Int, val holes: Int, val largestHoleEdges: Int,
        val nonManifoldEdges: Int,
        /** spigoli con i due triangoli girati in modo opposto (normali incoerenti) */
        val flippedEdges: Int,
        val islands: Int, val smallIslands: Int,
        val watertight: Boolean, val insideOut: Boolean,
        val size: FloatArray, val soup: Boolean,
    ) {
        val problems: Int get() = degenerate + duplicateFaces + holes + nonManifoldEdges + flippedEdges + smallIslands + (if (insideOut) 1 else 0)

        fun lines(): List<String> {
            val l = ArrayList<String>()
            fun n(x: Int) = "%,d".format(Locale.ITALY, x)
            l.add("${n(triangles)} triangoli, ${n(vertices - duplicateVerts)} vertici · " +
                size.joinToString(" × ") { "%.1f".format(Locale.ITALY, it) } + " (unità del file, di solito mm)")
            l.add(if (watertight) "✓ Chiusa (stampabile così com'è)" else "⚠ Aperta: $holes ${if (holes == 1) "buco" else "buchi"}" +
                (if (holes > 0) " (il più grande ha ${n(largestHoleEdges)} lati)" else "") + ", ${n(boundaryEdges)} spigoli di bordo")
            if (nonManifoldEdges > 0) l.add("⚠ ${n(nonManifoldEdges)} spigoli con più di due triangoli (non-manifold): gli slicer sbagliano")
            if (flippedEdges > 0) l.add("⚠ ${n(flippedEdges)} spigoli con normali incoerenti (triangoli girati al contrario)")
            if (insideOut) l.add("⚠ Rivoltata: le normali guardano dentro")
            if (degenerate > 0) l.add("⚠ ${n(degenerate)} triangoli degeneri (area nulla)")
            if (duplicateFaces > 0) l.add("⚠ ${n(duplicateFaces)} triangoli doppi")
            if (islands > 1) l.add((if (smallIslands > 0) "⚠ " else "") + "${n(islands)} pezzi separati" +
                (if (smallIslands > 0) ", di cui ${n(smallIslands)} briciole (sotto l'1% dei triangoli)" else ""))
            if (duplicateVerts > 0 && !soup) l.add("${n(duplicateVerts)} vertici doppi da saldare")
            if (problems == 0) l.add("✓ Nessun difetto trovato")
            return l
        }
    }

    fun analyze(input: Mesh): Report {
        val (mn, mx) = input.bounds()
        val size = FloatArray(3) { mx[it] - mn[it] }
        val m = MeshImprove.weld(input)
        var degenerate = input.tCount - m.tCount
        val diag2 = size[0] * size[0] + size[1] * size[1] + size[2] * size[2]
        val epsA = diag2 * 1e-14f
        val p = m.pos; val idx = m.idx
        var signed = 0.0
        for (t in 0 until m.tCount) {
            val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
            val ux = p[b] - p[a]; val uy = p[b + 1] - p[a + 1]; val uz = p[b + 2] - p[a + 2]
            val vx = p[c] - p[a]; val vy = p[c + 1] - p[a + 1]; val vz = p[c + 2] - p[a + 2]
            val cx = uy * vz - uz * vy; val cy = uz * vx - ux * vz; val cz = ux * vy - uy * vx
            if (cx * cx + cy * cy + cz * cz <= epsA * epsA) degenerate++
            signed += (p[a] - mn[0]).toDouble() * cx + (p[a + 1] - mn[1]).toDouble() * cy + (p[a + 2] - mn[2]).toDouble() * cz
        }
        val dupFaces = duplicateFaces(m)
        val he = HalfEdges(idx, m.vCount)
        var bnd = 0; var nonMan = 0; var flipped = 0
        for (h in idx.indices) {
            if (!he.isRep(h)) continue
            val u = he.from(h); val v = he.to(h)
            val same = he.count(u, v); val opp = he.count(v, u)
            when {
                same + opp == 1 -> bnd++
                same + opp > 2 -> nonMan++
                same == 2 || opp == 2 -> flipped++
            }
        }
        val loops = he.boundaryLoops()
        val (islands, small) = islands(m)
        val watertight = bnd == 0 && nonMan == 0 && m.tCount > 0
        return Report(
            vertices = input.vCount, triangles = input.tCount, duplicateVerts = input.vCount - m.vCount,
            degenerate = degenerate, duplicateFaces = dupFaces, boundaryEdges = bnd, holes = loops.size,
            largestHoleEdges = loops.maxOfOrNull { it.size } ?: 0, nonManifoldEdges = nonMan, flippedEdges = flipped,
            islands = islands, smallIslands = small, watertight = watertight,
            insideOut = watertight && flipped == 0 && signed < 0, size = size, soup = input.vCount >= input.tCount * 3,
        )
    }

    /** Triangoli con gli stessi tre vertici di un altro (in qualsiasi ordine). */
    internal fun duplicateFaces(m: Mesh): Int {
        if (m.vCount >= (1 shl 21)) return 0
        val keys = LongArray(m.tCount)
        for (t in 0 until m.tCount) {
            var a = m.idx[t * 3]; var b = m.idx[t * 3 + 1]; var c = m.idx[t * 3 + 2]
            if (a > b) { val x = a; a = b; b = x }; if (b > c) { val x = b; b = c; c = x }; if (a > b) { val x = a; a = b; b = x }
            keys[t] = (a.toLong() shl 42) or (b.toLong() shl 21) or c.toLong()
        }
        keys.sort()
        var d = 0
        for (i in 1 until keys.size) if (keys[i] == keys[i - 1]) d++
        return d
    }

    /** Numero di pezzi separati e quanti sono briciole (sotto l'1% dei triangoli). */
    internal fun islands(m: Mesh): Pair<Int, Int> {
        if (m.tCount == 0) return 0 to 0
        val parent = IntArray(m.vCount) { it }
        fun find(a: Int): Int { var x = a; while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x] }; return x }
        for (t in 0 until m.tCount) {
            val a = find(m.idx[t * 3]); val b = find(m.idx[t * 3 + 1])
            if (a != b) parent[b] = a
            val c = find(m.idx[t * 3 + 2]); val a2 = find(a)
            if (c != a2) parent[c] = a2
        }
        val cnt = HashMap<Int, Int>()
        for (t in 0 until m.tCount) { val r = find(m.idx[t * 3]); cnt[r] = (cnt[r] ?: 0) + 1 }
        val lim = max(1f, m.tCount * 0.01f)
        return cnt.size to cnt.values.count { it < lim }
    }

    internal fun diag(m: Mesh): Float { val e = m.extents(); return sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) }
}
