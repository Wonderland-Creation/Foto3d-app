package it.nik.foto3d.mesh

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Pulizia che tiene gli spigoli (filtro bilaterale delle normali, Zheng et al. 2011, + aggiornamento dei vertici
 * di Sun et al. 2007). È quello che toglie la «buccia d'arancia» dei modelli IA e il rumore delle scansioni senza
 * arrotondare spigoli, pieghe e lineamenti, a differenza di Laplace e Taubin che smussano tutto allo stesso modo.
 *
 * 1. Normali delle facce filtrate: ogni faccia prende la media delle normali vicine, pesata per area, per
 *    distanza (gaussiana sui centri) e per SOMIGLIANZA delle normali (gaussiana sulla differenza). Sullo spigolo
 *    le facce dell'altro lato hanno normale molto diversa e pesano quasi zero: lo spigolo resta vivo.
 * 2. I vertici si spostano finché le facce hanno le normali filtrate (minimi quadrati locali, iterativo).
 *
 * Non dipende dalla scala del modello: la distanza di riferimento è la media fra centri di facce vicine.
 */
object Denoise {
    class Options(
        /** passate sulle normali (più = più pulito) */
        val normalIters: Int = 6,
        /** quanto possono differire due normali per «stare dalla stessa parte» (più basso = spigoli più vivi) */
        val sigmaNormal: Float = 0.35f,
        /** passate di spostamento dei vertici */
        val vertexIters: Int = 12,
    ) {
        companion object {
            val LIGHT = Options(normalIters = 3, sigmaNormal = 0.3f, vertexIters = 8)
            val STRONG = Options(normalIters = 10, sigmaNormal = 0.4f, vertexIters = 20)
        }
    }

    /** Modifica [m] sul posto. I vertici con [fixed] = true non si muovono (es. la base piana). Ritorna lo spostamento medio. */
    fun run(m: Mesh, o: Options = Options(), fixed: BooleanArray? = null): Float {
        val nv = m.vCount; val nt = m.tCount
        if (nt == 0) return 0f
        val p = m.pos; val idx = m.idx
        val start = p.copyOf()

        // ---- facce di ogni vertice (compatto)
        val vfStart = IntArray(nv + 1)
        for (v in idx) vfStart[v + 1]++
        for (i in 0 until nv) vfStart[i + 1] += vfStart[i]
        val vf = IntArray(idx.size)
        val fill = vfStart.copyOf()
        for (t in 0 until nt) for (k in 0..2) { val v = idx[t * 3 + k]; vf[fill[v]++] = t }

        // ---- facce vicine (che condividono almeno un vertice), senza doppioni
        val ffStart = IntArray(nt + 1)
        val ffList = IntList(nt * 12)
        val mark = IntArray(nt) { -1 }
        for (t in 0 until nt) {
            ffStart[t] = ffList.size
            for (k in 0..2) {
                val v = idx[t * 3 + k]
                for (q in vfStart[v] until vfStart[v + 1]) {
                    val f = vf[q]
                    if (mark[f] != t) { mark[f] = t; ffList.add(f) }
                }
            }
        }
        ffStart[nt] = ffList.size
        val ff = ffList.toArray()

        val cen = FloatArray(nt * 3)
        val area = FloatArray(nt)
        val nor = FloatArray(nt * 3)
        fun faceGeometry() {
            for (t in 0 until nt) {
                val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
                for (ax in 0..2) cen[t * 3 + ax] = (p[a + ax] + p[b + ax] + p[c + ax]) / 3f
                val ux = p[b] - p[a]; val uy = p[b + 1] - p[a + 1]; val uz = p[b + 2] - p[a + 2]
                val vx = p[c] - p[a]; val vy = p[c + 1] - p[a + 1]; val vz = p[c + 2] - p[a + 2]
                val nx = uy * vz - uz * vy; val ny = uz * vx - ux * vz; val nz = ux * vy - uy * vx
                val l = sqrt(nx * nx + ny * ny + nz * nz)
                area[t] = l * 0.5f
                if (l > 0f) { nor[t * 3] = nx / l; nor[t * 3 + 1] = ny / l; nor[t * 3 + 2] = nz / l }
                else { nor[t * 3] = 0f; nor[t * 3 + 1] = 0f; nor[t * 3 + 2] = 0f }
            }
        }
        faceGeometry()

        // distanza di riferimento: media fra centri di facce vicine
        var sum = 0.0; var cnt = 0L
        for (t in 0 until nt) for (q in ffStart[t] until ffStart[t + 1]) {
            val f = ff[q]; if (f <= t) continue
            val dx = cen[t * 3] - cen[f * 3]; val dy = cen[t * 3 + 1] - cen[f * 3 + 1]; val dz = cen[t * 3 + 2] - cen[f * 3 + 2]
            sum += sqrt((dx * dx + dy * dy + dz * dz).toDouble()); cnt++
        }
        if (cnt == 0L) return 0f
        val sc = max((sum / cnt).toFloat(), 1e-12f)
        val inv2sc = 1f / (2f * sc * sc)
        val inv2sn = 1f / (2f * o.sigmaNormal * o.sigmaNormal)

        // ---- 1. normali filtrate
        var cur = nor.copyOf()
        var next = FloatArray(nt * 3)
        repeat(o.normalIters) {
            for (t in 0 until nt) {
                var sx = 0f; var sy = 0f; var sz = 0f
                val tx = cur[t * 3]; val ty = cur[t * 3 + 1]; val tz = cur[t * 3 + 2]
                for (q in ffStart[t] until ffStart[t + 1]) {
                    val f = ff[q]
                    val dx = cen[t * 3] - cen[f * 3]; val dy = cen[t * 3 + 1] - cen[f * 3 + 1]; val dz = cen[t * 3 + 2] - cen[f * 3 + 2]
                    val ex = tx - cur[f * 3]; val ey = ty - cur[f * 3 + 1]; val ez = tz - cur[f * 3 + 2]
                    val w = area[f] * exp(-(dx * dx + dy * dy + dz * dz) * inv2sc) * exp(-(ex * ex + ey * ey + ez * ez) * inv2sn)
                    sx += w * cur[f * 3]; sy += w * cur[f * 3 + 1]; sz += w * cur[f * 3 + 2]
                }
                val l = sqrt(sx * sx + sy * sy + sz * sz)
                if (l > 0f) { next[t * 3] = sx / l; next[t * 3 + 1] = sy / l; next[t * 3 + 2] = sz / l }
                else { next[t * 3] = tx; next[t * 3 + 1] = ty; next[t * 3 + 2] = tz }
            }
            val sw = cur; cur = next; next = sw
        }

        // ---- 2. vertici verso le normali filtrate
        repeat(o.vertexIters) {
            for (t in 0 until nt) {
                val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
                for (ax in 0..2) cen[t * 3 + ax] = (p[a + ax] + p[b + ax] + p[c + ax]) / 3f
            }
            for (v in 0 until nv) {
                if (fixed != null && fixed[v]) continue
                val s = vfStart[v]; val e = vfStart[v + 1]
                if (e == s) continue
                var dx = 0f; var dy = 0f; var dz = 0f
                val px = p[v * 3]; val py = p[v * 3 + 1]; val pz = p[v * 3 + 2]
                for (q in s until e) {
                    val f = vf[q]
                    val nx = cur[f * 3]; val ny = cur[f * 3 + 1]; val nz = cur[f * 3 + 2]
                    val d = nx * (cen[f * 3] - px) + ny * (cen[f * 3 + 1] - py) + nz * (cen[f * 3 + 2] - pz)
                    dx += nx * d; dy += ny * d; dz += nz * d
                }
                val k = 1f / (e - s)
                p[v * 3] = px + dx * k; p[v * 3 + 1] = py + dy * k; p[v * 3 + 2] = pz + dz * k
            }
        }

        var moved = 0.0
        for (v in 0 until nv) {
            val dx = p[v * 3] - start[v * 3]; val dy = p[v * 3 + 1] - start[v * 3 + 1]; val dz = p[v * 3 + 2] - start[v * 3 + 2]
            moved += sqrt((dx * dx + dy * dy + dz * dz).toDouble())
        }
        return (moved / nv).toFloat()
    }
}
