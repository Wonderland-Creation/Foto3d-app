package it.nik.foto3d.mesh

import java.io.BufferedWriter
import java.io.File
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.sqrt

/** Versione leggera e formati per altri programmi (Blender, giochi, ZBrush…). */
object Light {
    /** Area totale della superficie (unità²). */
    fun area(m: Mesh): Double {
        var a = 0.0
        for (t in 0 until m.tCount) {
            val i = m.idx[t * 3] * 3; val j = m.idx[t * 3 + 1] * 3; val k = m.idx[t * 3 + 2] * 3
            val ux = m.pos[j] - m.pos[i]; val uy = m.pos[j + 1] - m.pos[i + 1]; val uz = m.pos[j + 2] - m.pos[i + 2]
            val vx = m.pos[k] - m.pos[i]; val vy = m.pos[k + 1] - m.pos[i + 1]; val vz = m.pos[k + 2] - m.pos[i + 2]
            val cx = uy * vz - uz * vy; val cy = uz * vx - ux * vz; val cz = ux * vy - uy * vx
            a += 0.5 * sqrt((cx * cx + cy * cy + cz * cz).toDouble())
        }
        return a
    }

    /**
     * Semplificazione per raggruppamento dei vertici: i vertici nella stessa cella si fondono (posizione e colore
     * medi), i triangoli degeneri spariscono. La cella si sceglie dall'area per arrivare vicino al numero di facce voluto.
     */
    fun decimate(m: Mesh, targetFaces: Int): Mesh {
        if (m.tCount <= targetFaces) return m
        var cell = sqrt(2.0 * area(m) / targetFaces).toFloat()
        var best = m
        repeat(6) {
            val r = cluster(m, cell)
            best = r
            val ratio = r.tCount.toFloat() / targetFaces
            if (ratio in 0.85f..1.15f) return r
            cell *= sqrt(max(ratio, 0.05f))
        }
        return best
    }

    private fun cluster(m: Mesh, cell: Float): Mesh {
        val map = HashMap<Long, Int>(m.vCount / 2)
        val remap = IntArray(m.vCount)
        val acc = FloatList(m.vCount); val cacc = FloatList(m.vCount); val cnt = IntList(m.vCount / 2)
        for (v in 0 until m.vCount) {
            val x = floor(m.pos[v * 3] / cell).toLong(); val y = floor(m.pos[v * 3 + 1] / cell).toLong(); val z = floor(m.pos[v * 3 + 2] / cell).toLong()
            val key = ((x + 1_000_000) shl 42) or ((y + 1_000_000) shl 21) or (z + 1_000_000)
            val id = map.getOrPut(key) {
                acc.add(0f); acc.add(0f); acc.add(0f); cacc.add(0f); cacc.add(0f); cacc.add(0f); cnt.add(0); map.size
            }
            remap[v] = id
            acc[id * 3] += m.pos[v * 3]; acc[id * 3 + 1] += m.pos[v * 3 + 1]; acc[id * 3 + 2] += m.pos[v * 3 + 2]
            m.col?.let { c -> cacc[id * 3] += c[v * 3]; cacc[id * 3 + 1] += c[v * 3 + 1]; cacc[id * 3 + 2] += c[v * 3 + 2] }
            cnt[id] = cnt[id] + 1
        }
        val nv = map.size
        val pos = FloatArray(nv * 3) { acc[it] / cnt[it / 3] }
        val col = m.col?.let { FloatArray(nv * 3) { cacc[it] / cnt[it / 3] } }
        val idx = IntList(m.tCount * 3)
        val seen = HashSet<Long>()
        for (t in 0 until m.tCount) {
            val a = remap[m.idx[t * 3]]; val b = remap[m.idx[t * 3 + 1]]; val c = remap[m.idx[t * 3 + 2]]
            if (a == b || b == c || a == c) continue
            // stesso triangolo due volte (anche con verso diverso): uno solo
            val s = intArrayOf(a, b, c).sorted()
            if (!seen.add((s[0].toLong() shl 42) or (s[1].toLong() shl 21) or s[2].toLong())) continue
            idx.add(a); idx.add(b); idx.add(c)
        }
        return Mesh(pos, idx.toArray(), col)
    }

    /** OBJ con colori per vertice (estensione «v x y z r g b», letta da Blender, MeshLab, ZBrush). */
    fun writeObj(m: Mesh, f: File, name: String) {
        f.bufferedWriter().use { w: BufferedWriter ->
            w.write("# Foto3D — $name (millimetri, Z in su)\no ${name.replace(' ', '_')}\n")
            val c = m.col
            for (v in 0 until m.vCount) {
                w.write("v ${m.pos[v * 3]} ${m.pos[v * 3 + 1]} ${m.pos[v * 3 + 2]}")
                if (c != null) w.write(" ${"%.4f".format(java.util.Locale.ROOT, c[v * 3])} ${"%.4f".format(java.util.Locale.ROOT, c[v * 3 + 1])} ${"%.4f".format(java.util.Locale.ROOT, c[v * 3 + 2])}")
                w.write("\n")
            }
            for (t in 0 until m.tCount) w.write("f ${m.idx[t * 3] + 1} ${m.idx[t * 3 + 1] + 1} ${m.idx[t * 3 + 2] + 1}\n")
        }
    }

    /** PLY binario con colori: il formato più compatto con i colori, letto quasi ovunque. */
    fun writePly(m: Mesh, f: File) {
        val c = m.col
        val head = buildString {
            append("ply\nformat binary_little_endian 1.0\ncomment Foto3D (millimetri, Z in su)\n")
            append("element vertex ${m.vCount}\nproperty float x\nproperty float y\nproperty float z\n")
            if (c != null) append("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            append("element face ${m.tCount}\nproperty list uchar int vertex_indices\nend_header\n")
        }
        val vb = if (c != null) 15 else 12
        val buf = java.nio.ByteBuffer.allocate(m.vCount * vb + m.tCount * 13).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        for (v in 0 until m.vCount) {
            buf.putFloat(m.pos[v * 3]); buf.putFloat(m.pos[v * 3 + 1]); buf.putFloat(m.pos[v * 3 + 2])
            if (c != null) for (k in 0..2) buf.put((c[v * 3 + k].coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte())
        }
        for (t in 0 until m.tCount) { buf.put(3); buf.putInt(m.idx[t * 3]); buf.putInt(m.idx[t * 3 + 1]); buf.putInt(m.idx[t * 3 + 2]) }
        f.outputStream().use { it.write(head.toByteArray(Charsets.US_ASCII)); it.write(buf.array()) }
    }
}
