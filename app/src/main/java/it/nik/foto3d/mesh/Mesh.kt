package it.nik.foto3d.mesh

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.sqrt

/** Mesh triangolare indicizzata. pos = xyz per vertice, idx = 3 indici per triangolo, col = rgb 0..1 opzionale. */
class Mesh(val pos: FloatArray, val idx: IntArray, var col: FloatArray? = null) {
    val vCount get() = pos.size / 3
    val tCount get() = idx.size / 3

    fun bounds(): Pair<FloatArray, FloatArray> {
        val mn = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE)
        val mx = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
        for (i in 0 until vCount) for (a in 0..2) {
            val v = pos[i * 3 + a]
            if (v < mn[a]) mn[a] = v
            if (v > mx[a]) mx[a] = v
        }
        return mn to mx
    }

    fun extents(): FloatArray {
        val (mn, mx) = bounds()
        return floatArrayOf(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2])
    }

    /** Normali per vertice pesate per area. */
    fun normals(): FloatArray {
        val n = FloatArray(pos.size)
        for (t in 0 until tCount) {
            val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
            val ux = pos[b] - pos[a]; val uy = pos[b + 1] - pos[a + 1]; val uz = pos[b + 2] - pos[a + 2]
            val vx = pos[c] - pos[a]; val vy = pos[c + 1] - pos[a + 1]; val vz = pos[c + 2] - pos[a + 2]
            val nx = uy * vz - uz * vy; val ny = uz * vx - ux * vz; val nz = ux * vy - uy * vx
            for (p in intArrayOf(a, b, c)) { n[p] += nx; n[p + 1] += ny; n[p + 2] += nz }
        }
        for (i in 0 until vCount) {
            val l = sqrt(n[i * 3] * n[i * 3] + n[i * 3 + 1] * n[i * 3 + 1] + n[i * 3 + 2] * n[i * 3 + 2])
            if (l > 0f) { n[i * 3] /= l; n[i * 3 + 1] /= l; n[i * 3 + 2] /= l }
        }
        return n
    }

    /** Volume racchiuso (unità al cubo), valido se la mesh è chiusa. */
    fun volume(): Double {
        var v = 0.0
        for (t in 0 until tCount) {
            val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
            val ax = pos[a].toDouble(); val ay = pos[a + 1].toDouble(); val az = pos[a + 2].toDouble()
            val bx = pos[b].toDouble(); val by = pos[b + 1].toDouble(); val bz = pos[b + 2].toDouble()
            val cx = pos[c].toDouble(); val cy = pos[c + 1].toDouble(); val cz = pos[c + 2].toDouble()
            v += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
        }
        return abs(v / 6.0)
    }

    // ------------------------------------------------ salvataggio veloce per l'anteprima
    fun save(f: File) {
        val c = col
        val bytes = 16 + pos.size * 4 + idx.size * 4 + (c?.size ?: 0) * 4
        RandomAccessFile(f, "rw").use { raf ->
            raf.setLength(bytes.toLong())
            val bb = raf.channel.map(FileChannel.MapMode.READ_WRITE, 0, bytes.toLong()).order(ByteOrder.LITTLE_ENDIAN)
            bb.putInt(0x4D334446).putInt(vCount).putInt(tCount).putInt(if (c != null) 1 else 0)
            bb.asFloatBuffer().put(pos); bb.position(bb.position() + pos.size * 4)
            bb.asIntBuffer().put(idx); bb.position(bb.position() + idx.size * 4)
            if (c != null) bb.asFloatBuffer().put(c)
        }
    }

    companion object {
        fun load(f: File): Mesh {
            RandomAccessFile(f, "r").use { raf ->
                val bb: ByteBuffer = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN)
                require(bb.int == 0x4D334446) { "File anteprima non valido" }
                val nv = bb.int; val nt = bb.int; val hasC = bb.int == 1
                val pos = FloatArray(nv * 3); bb.asFloatBuffer().get(pos); bb.position(bb.position() + pos.size * 4)
                val idx = IntArray(nt * 3); bb.asIntBuffer().get(idx); bb.position(bb.position() + idx.size * 4)
                val col = if (hasC) FloatArray(nv * 3).also { bb.asFloatBuffer().get(it) } else null
                return Mesh(pos, idx, col)
            }
        }
    }
}
