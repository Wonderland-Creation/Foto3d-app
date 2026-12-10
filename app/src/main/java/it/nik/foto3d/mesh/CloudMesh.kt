package it.nik.foto3d.mesh

import kotlin.math.max
import kotlin.math.roundToLong

/**
 * Prepara per la stampa una mesh arrivata da un motore cloud (glTF: Y in su, davanti verso +Z, unità libere):
 * Z in su e davanti verso −Y come nel resto dell'app, lato scelto in su, quota reale in mm,
 * centrata sul piatto e appoggiata a z = 0, base piana facoltativa. Niente Android: si prova sulla JVM.
 */
object CloudMesh {
    /** Lato più lungo quando non è data la quota (stesso valore del suggerimento nell'editor dei parametri). */
    const val DEFAULT_MM = 80f

    fun prepare(src: Mesh, up: Up, dimMm: Float?, dimAxis: String, flatBase: Boolean, cutMm: Float): Mesh {
        val pos = src.pos.copyOf()
        val t = FloatArray(3)
        for (v in 0 until src.vCount) {
            // glTF → app: (x, y, z) → (x, −z, y), poi il lato che l'utente vuole in su
            val x = pos[v * 3]; val y = pos[v * 3 + 1]; val z = pos[v * 3 + 2]
            up.map(x, -z, y, t)
            pos[v * 3] = t[0]; pos[v * 3 + 1] = t[1]; pos[v * 3 + 2] = t[2]
        }
        val m = Mesh(pos, src.idx.copyOf(), src.col?.copyOf())
        val ext = m.extents()
        val ref = when (dimAxis) {
            "altezza" -> ext[2]; "larghezza" -> ext[0]; "profondita" -> ext[1]
            else -> max(ext[0], max(ext[1], ext[2]))
        }
        val f = if (dimMm != null && dimMm > 0f && ref > 1e-9f) dimMm / ref
            else max(ext[0], max(ext[1], ext[2])).let { if (it > 1e-9f) DEFAULT_MM / it else 1f }
        val (mn, mx) = m.bounds()
        val cx = (mn[0] + mx[0]) / 2; val cy = (mn[1] + mx[1]) / 2
        for (v in 0 until m.vCount) {
            pos[v * 3] = (pos[v * 3] - cx) * f
            pos[v * 3 + 1] = (pos[v * 3 + 1] - cy) * f
            pos[v * 3 + 2] = (pos[v * 3 + 2] - mn[2]) * f
        }
        // base piana: quello che sta sotto il taglio si schiaccia sul piano (la superficie resta chiusa), poi giù a 0
        if (flatBase && cutMm > 0f) {
            val h = m.extents()[2]
            val c = cutMm.coerceAtMost(h * 0.25f)
            for (v in 0 until m.vCount) pos[v * 3 + 2] = max(pos[v * 3 + 2], c) - c
        }
        return m
    }

    /**
     * La superficie è chiusa? Ogni spigolo condiviso da esattamente due triangoli, dopo aver unito i vertici
     * doppi (i glTF li sdoppiano sulle cuciture della texture). tol: distanza sotto cui due vertici sono uno solo.
     */
    fun isClosed(m: Mesh, tol: Float = 1e-4f): Boolean {
        if (m.tCount == 0) return false
        val ids = HashMap<Triple<Long, Long, Long>, Int>()
        val weld = IntArray(m.vCount) { v ->
            val k = Triple((m.pos[v * 3] / tol).roundToLong(), (m.pos[v * 3 + 1] / tol).roundToLong(), (m.pos[v * 3 + 2] / tol).roundToLong())
            ids.getOrPut(k) { ids.size }
        }
        val edges = HashMap<Long, Int>()
        for (t in 0 until m.tCount) for (e in 0..2) {
            val a = weld[m.idx[t * 3 + e]]; val b = weld[m.idx[t * 3 + (e + 1) % 3]]
            if (a == b) continue
            val key = minOf(a, b).toLong() shl 32 or maxOf(a, b).toLong()
            edges[key] = (edges[key] ?: 0) + 1
        }
        return edges.isNotEmpty() && edges.values.all { it == 2 }
    }
}
