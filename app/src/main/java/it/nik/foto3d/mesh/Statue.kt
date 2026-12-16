package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * «Statua»: dalla forma grezza dell'IA a una figura da statuina, pulita e definita (17/12/2026).
 *
 * Come lavora uno scultore su un abbozzo: si toglie la buccia (scaglie, frange del pile, capelli a scaglie) e si
 * rinforzano le forme di media grandezza che fanno riconoscere il soggetto (pieghe, palpebre, naso, dita).
 *  1. superficie rifatta chiusa e regolare (lo stesso remesh del Clean Studio);
 *  2. «pulizia»: tutto ciò che è più piccolo della scala di pulizia sparisce (Taubin, non fa dimagrire);
 *  3. forma di base: la stessa superficie levigata molto (scala delle forme);
 *  4. forme = pulita − base, lungo la normale, pulite anche loro: si moltiplicano dove sono vere (definizione),
 *     le pieghe si incidono di più (pieghe), le ondulazioni piccole si spianano (piani tesi);
 *  5. superficie nuova = base + forme rinforzate: sotto la scala di pulizia non resta rumore.
 * Provato prima al computer su una figura con pieghe, occhi incavati e rumore forte; tutto puro Kotlin (StatueTest).
 */
object Statue {
    class Options(
        /** punti per lato della griglia del remesh (0 = niente remesh: si lavora sui triangoli del file) */
        val res: Int = 256,
        /** pulizia: dettagli più piccoli di questa frazione della diagonale spariscono (0,012 = 1,2%) */
        val pulizia: Float = 0.012f,
        /** scala delle forme da rinforzare, frazione della diagonale */
        val scala: Float = 0.05f,
        /** quanto si rinforzano le forme vere (0 = solo pulizia) */
        val definizione: Float = 1.0f,
        /** quanto si spianano le ondulazioni piccole (0..1) */
        val piani: Float = 0.7f,
        /** quanto si incidono in più le pieghe (solo le cavità) */
        val pieghe: Float = 0.6f,
        /** triangoli finali (0 = tutti) */
        val targetTris: Int = 0,
    ) {
        companion object {
            val LEGGERA = Options(definizione = 0.5f, piani = 0.5f, pieghe = 0.3f)
            val MEDIA = Options()
            val FORTE = Options(definizione = 1.8f, piani = 0.9f, pieghe = 1.0f)
        }
    }

    fun run(input: Mesh, o: Options, progress: (String, Float) -> Unit = { _, _ -> }): MeshImprove.Result {
        val notes = ArrayList<String>()
        var m = if (o.res > 0) {
            val r = MeshImprove.run(input, MeshImprove.Options(res = o.res, minIslandPct = 1f, remesh = true, smooth = 0, sharpen = false)) { st, p ->
                progress(st, p * 0.35f)
            }
            notes.addAll(r.notes); r.mesh
        } else MeshImprove.weld(input)
        val nv = m.vCount
        if (nv < 10) throw IllegalStateException("La mesh è troppo piccola per la statua.")
        val adj = Sculpt.adjacency(m)
        val e = meanEdge(m)
        val ext = m.extents()
        val diag = sqrt(ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2])
        val itP = iters(o.pulizia * diag, e)
        val itS = iters(o.scala * diag, e)

        progress("Tolgo la buccia (scaglie, frange)…", 0.38f)
        val s1 = m.pos.copyOf()
        taubin(s1, adj, itP)
        progress("Trovo la forma di base…", 0.5f)
        val s2 = s1.copyOf()
        laplace(s2, adj, itS, 3) { progress("Trovo la forma di base…", 0.5f + it * 0.2f) }
        progress("Misuro le forme…", 0.72f)
        val sm = s1.copyOf(); laplace(sm, adj, itP, 3)
        val n = Mesh(sm, m.idx).normals()
        val d = FloatArray(nv) { v ->
            (s1[v * 3] - s2[v * 3]) * n[v * 3] + (s1[v * 3 + 1] - s2[v * 3 + 1]) * n[v * 3 + 1] + (s1[v * 3 + 2] - s2[v * 3 + 2]) * n[v * 3 + 2]
        }
        val bias = median(d)
        laplace(d, adj, itP, 1)
        val med = median(d)
        for (v in 0 until nv) d[v] -= med
        val s = median(FloatArray(nv) { abs(d[it]) }) + 1e-9f

        progress("Rinforzo pieghe e lineamenti…", 0.8f)
        val cap = 0.02f * diag
        val disp = FloatArray(nv) { v ->
            val a = abs(d[v])
            val r = smooth(0.8f * s, 2f * s, a) * (1f - smooth(5f * s, 10f * s, a))
            var g = o.definizione * r - o.piani * (1f - r)
            if (d[v] < 0f) g += o.pieghe * smooth(1.5f * s, 3f * s, a)
            (g * d[v]).coerceIn(-cap, cap)
        }
        laplace(disp, adj, max(1, itP / 2), 1)
        val out = FloatArray(m.pos.size)
        for (v in 0 until nv) {
            val k = d[v] + bias + disp[v]
            for (a in 0..2) out[v * 3 + a] = s2[v * 3 + a] + n[v * 3 + a] * k
        }
        taubin(out, adj, 1)
        m = Mesh(out, m.idx, m.col)
        notes.add("Statua: tolti i dettagli sotto il ${"%.1f".format(o.pulizia * 100)}% della figura (scaglie, frange), " +
            "forme rinforzate ×${"%.1f".format(1 + o.definizione)}, pieghe incise, piani spianati.")
        if (o.targetTris > 0 && m.tCount > o.targetTris) {
            progress("Riduco i triangoli dove non servono…", 0.92f)
            val r = Decimate.run(m, o.targetTris)
            m = r.mesh
            notes.add("Ridotti i triangoli a ${"%,d".format(m.tCount)}.")
        }
        progress("Fatto", 1f)
        return MeshImprove.Result(m, notes, input.tCount, MeshCheck.analyze(m).watertight)
    }

    /** Passate di levigatura per arrivare a una certa distanza: la diffusione cresce con la radice delle passate. */
    internal fun iters(radius: Float, edge: Float): Int {
        if (edge <= 0f) return 2
        val k = (radius / edge) * (radius / edge)
        return k.toInt().coerceIn(2, 500)
    }

    private fun meanEdge(m: Mesh): Float {
        var s = 0.0; var c = 0
        val st = max(1, m.tCount / 20000)
        var t = 0
        while (t < m.tCount) {
            for (k in 0..2) {
                val a = m.idx[t * 3 + k] * 3; val b = m.idx[t * 3 + (k + 1) % 3] * 3
                val dx = m.pos[a] - m.pos[b]; val dy = m.pos[a + 1] - m.pos[b + 1]; val dz = m.pos[a + 2] - m.pos[b + 2]
                s += sqrt(dx * dx + dy * dy + dz * dz); c++
            }
            t += st
        }
        return if (c == 0) 0f else (s / c).toFloat()
    }

    /** Levigatura uniforme (fa dimagrire: si usa solo per la base e per i segnali). dim = 3 per posizioni, 1 per numeri. */
    internal fun laplace(x: FloatArray, adj: Sculpt.Adjacency, it: Int, dim: Int, progress: (Float) -> Unit = {}) {
        val tmp = FloatArray(x.size)
        val nv = adj.vStart.size - 1
        for (i in 0 until it) {
            if (i % 32 == 0) progress(i.toFloat() / it)
            step(x, tmp, adj, nv, dim, 0.5f)
            System.arraycopy(tmp, 0, x, 0, x.size)
        }
    }

    /** Taubin: un passo che leviga e uno che rigonfia, così la figura non dimagrisce. */
    internal fun taubin(x: FloatArray, adj: Sculpt.Adjacency, it: Int) {
        val tmp = FloatArray(x.size)
        val nv = adj.vStart.size - 1
        for (i in 0 until it * 2) {
            step(x, tmp, adj, nv, 3, if (i % 2 == 0) 0.5f else -0.53f)
            System.arraycopy(tmp, 0, x, 0, x.size)
        }
    }

    private fun step(x: FloatArray, out: FloatArray, adj: Sculpt.Adjacency, nv: Int, dim: Int, f: Float) {
        for (v in 0 until nv) {
            val s = adj.vStart[v]; val e = adj.vStart[v + 1]
            if (e == s) { for (a in 0 until dim) out[v * dim + a] = x[v * dim + a]; continue }
            val k = 1f / (e - s)
            for (a in 0 until dim) {
                var acc = 0f
                for (q in s until e) acc += x[adj.vNb[q] * dim + a]
                out[v * dim + a] = x[v * dim + a] + f * (acc * k - x[v * dim + a])
            }
        }
    }

    private fun smooth(a: Float, b: Float, x: Float): Float {
        val t = ((x - a) / (b - a)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun median(a: FloatArray): Float {
        if (a.isEmpty()) return 0f
        val c = a.copyOf(); c.sort()
        return c[c.size / 2]
    }

    @Suppress("unused")
    private fun clamp01(x: Float) = min(1f, max(0f, x))
}
