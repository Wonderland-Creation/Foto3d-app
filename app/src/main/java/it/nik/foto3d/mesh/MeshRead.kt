package it.nik.foto3d.mesh

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Lettura di mesh da file qualsiasi, per il miglioratore: STL (binario o testo), OBJ, PLY (testo o binario).
 * Il glTF/GLB lo legge [it.nik.foto3d.engine.Gltf]. Uscita: triangoli indicizzati, colori se il file li ha.
 * Puro Kotlin (niente Android): si prova nei test.
 */
object MeshRead {
    fun read(bytes: ByteArray, name: String): Mesh {
        val ext = name.substringAfterLast('.', "").lowercase()
        return when {
            ext == "obj" -> obj(String(bytes, Charsets.UTF_8))
            ext == "ply" || startsWith(bytes, "ply") -> ply(bytes)
            ext == "stl" -> stl(bytes)
            startsWith(bytes, "solid") && !looksBinaryStl(bytes) -> stlAscii(String(bytes, Charsets.US_ASCII))
            looksBinaryStl(bytes) -> stl(bytes)
            else -> throw IllegalArgumentException("Formato non riconosciuto: usa STL, OBJ, PLY, GLB o 3MF")
        }
    }

    private fun startsWith(b: ByteArray, s: String) = b.size >= s.length && String(b, 0, s.length, Charsets.US_ASCII).equals(s, true)
    private fun looksBinaryStl(b: ByteArray): Boolean {
        if (b.size < 84) return false
        val n = ByteBuffer.wrap(b, 80, 4).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFFFFFFL
        return 84L + n * 50L == b.size.toLong()
    }

    fun stl(b: ByteArray): Mesh {
        if (!looksBinaryStl(b)) return stlAscii(String(b, Charsets.US_ASCII))
        val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        val nt = bb.getInt(80)
        val pos = FloatArray(nt * 9)
        for (t in 0 until nt) for (q in 0 until 9) pos[t * 9 + q] = bb.getFloat(84 + t * 50 + 12 + q * 4)
        return Mesh(pos, IntArray(nt * 3) { it })
    }

    fun stlAscii(s: String): Mesh {
        val p = FloatList(1 shl 14)
        val re = Regex("vertex\\s+(\\S+)\\s+(\\S+)\\s+(\\S+)", RegexOption.IGNORE_CASE)
        for (m in re.findAll(s)) for (g in 1..3) p.add(m.groupValues[g].toFloat())
        val nv = p.size / 3 / 3 * 3
        require(nv > 0) { "STL vuoto" }
        return Mesh(p.toArray().copyOf(nv * 3), IntArray(nv) { it })
    }

    fun obj(s: String): Mesh {
        val pos = FloatList(1 shl 14); val col = FloatList(1 shl 14); var hasCol = false
        val idx = IntList(1 shl 14)
        for (raw in s.lineSequence()) {
            val line = raw.trim()
            if (line.startsWith("v ")) {
                val t = line.split(Regex("\\s+"))
                pos.add(t[1].toFloat()); pos.add(t[2].toFloat()); pos.add(t[3].toFloat())
                if (t.size >= 7) { hasCol = true; for (c in 4..6) col.add(t[c].toFloat().let { if (it > 1f) it / 255f else it }) }
                else { col.add(0.8f); col.add(0.8f); col.add(0.8f) }
            } else if (line.startsWith("f ")) {
                val nv = pos.size / 3
                val vs = line.split(Regex("\\s+")).drop(1).filter { it.isNotEmpty() }.map {
                    val i = it.substringBefore('/').toInt()
                    if (i < 0) nv + i else i - 1
                }
                for (k in 1 until vs.size - 1) { idx.add(vs[0]); idx.add(vs[k]); idx.add(vs[k + 1]) }  // poligoni a ventaglio
            }
        }
        require(idx.size > 0) { "OBJ senza facce" }
        return Mesh(pos.toArray(), idx.toArray(), if (hasCol) col.toArray() else null)
    }

    fun ply(b: ByteArray): Mesh {
        // intestazione
        var hEnd = -1
        val marker = "end_header".toByteArray()
        loop@ for (i in 0 until minOf(b.size - marker.size, 1 shl 16)) {
            for (j in marker.indices) if (b[i + j] != marker[j]) continue@loop
            hEnd = i + marker.size; break
        }
        require(hEnd > 0) { "PLY senza intestazione" }
        while (hEnd < b.size && b[hEnd] != '\n'.code.toByte()) hEnd++
        hEnd++
        val header = String(b, 0, hEnd, Charsets.US_ASCII).lines()
        val format = header.firstOrNull { it.startsWith("format") }?.split(" ")?.getOrNull(1) ?: "ascii"
        class Elem(val name: String, val count: Int) { val props = ArrayList<Triple<String, String, String?>>() } // nome, tipo, tipo indici lista
        val elems = ArrayList<Elem>()
        for (l in header) {
            val t = l.trim().split(Regex("\\s+"))
            when (t.firstOrNull()) {
                "element" -> elems.add(Elem(t[1], t[2].toInt()))
                "property" -> if (t[1] == "list") elems.last().props.add(Triple(t[4], t[3], t[2])) else elems.last().props.add(Triple(t[2], t[1], null))
            }
        }
        val pos = FloatList(1 shl 14); val col = FloatList(1 shl 14); val idx = IntList(1 shl 14)
        var hasCol = false
        val vElem = elems.firstOrNull { it.name == "vertex" } ?: throw IllegalArgumentException("PLY senza vertici")
        val ix = vElem.props.indexOfFirst { it.first == "x" }; val iy = vElem.props.indexOfFirst { it.first == "y" }; val iz = vElem.props.indexOfFirst { it.first == "z" }
        val ir = vElem.props.indexOfFirst { it.first == "red" || it.first == "r" }
        val ig = vElem.props.indexOfFirst { it.first == "green" || it.first == "g" }
        val ib = vElem.props.indexOfFirst { it.first == "blue" || it.first == "b" }
        hasCol = ir >= 0 && ig >= 0 && ib >= 0
        fun scaleCol(v: Double, type: String) = if (type.contains("char") || type.contains("int8")) (v / 255.0).toFloat() else v.toFloat()
        if (format == "ascii") {
            val toks = String(b, hEnd, b.size - hEnd, Charsets.US_ASCII).split(Regex("\\s+")).filter { it.isNotEmpty() }
            var p = 0
            for (e in elems) for (r in 0 until e.count) {
                if (e.name == "vertex") {
                    val vals = DoubleArray(e.props.size)
                    for ((pi, pr) in e.props.withIndex()) {
                        if (pr.third != null) { val n = toks[p++].toInt(); p += n } else vals[pi] = toks[p++].toDouble()
                    }
                    pos.add(vals[ix].toFloat()); pos.add(vals[iy].toFloat()); pos.add(vals[iz].toFloat())
                    if (hasCol) { col.add(scaleCol(vals[ir], e.props[ir].second)); col.add(scaleCol(vals[ig], e.props[ig].second)); col.add(scaleCol(vals[ib], e.props[ib].second)) }
                } else {
                    for (pr in e.props) {
                        if (pr.third != null) {
                            val n = toks[p++].toInt(); val f = IntArray(n) { toks[p + it].toInt() }; p += n
                            if (e.name == "face" && (pr.first == "vertex_indices" || pr.first == "vertex_index"))
                                for (k in 1 until n - 1) { idx.add(f[0]); idx.add(f[k]); idx.add(f[k + 1]) }
                        } else p++
                    }
                }
            }
        } else {
            val bb = ByteBuffer.wrap(b).order(if (format.contains("big")) ByteOrder.BIG_ENDIAN else ByteOrder.LITTLE_ENDIAN)
            var o = hEnd
            fun rd(type: String): Double {
                val v: Double = when (type) {
                    "char", "int8" -> bb.get(o).toDouble()
                    "uchar", "uint8" -> (bb.get(o).toInt() and 0xFF).toDouble()
                    "short", "int16" -> bb.getShort(o).toDouble()
                    "ushort", "uint16" -> (bb.getShort(o).toInt() and 0xFFFF).toDouble()
                    "int", "int32" -> bb.getInt(o).toDouble()
                    "uint", "uint32" -> (bb.getInt(o).toLong() and 0xFFFFFFFFL).toDouble()
                    "float", "float32" -> bb.getFloat(o).toDouble()
                    "double", "float64" -> bb.getDouble(o)
                    else -> throw IllegalArgumentException("Tipo PLY non gestito: $type")
                }
                o += when (type) { "char", "int8", "uchar", "uint8" -> 1; "short", "int16", "ushort", "uint16" -> 2; "double", "float64" -> 8; else -> 4 }
                return v
            }
            for (e in elems) for (r in 0 until e.count) {
                if (e.name == "vertex") {
                    val vals = DoubleArray(e.props.size)
                    for ((pi, pr) in e.props.withIndex()) {
                        if (pr.third != null) { val n = rd(pr.third!!).toInt(); repeat(n) { rd(pr.second) } } else vals[pi] = rd(pr.second)
                    }
                    pos.add(vals[ix].toFloat()); pos.add(vals[iy].toFloat()); pos.add(vals[iz].toFloat())
                    if (hasCol) { col.add(scaleCol(vals[ir], e.props[ir].second)); col.add(scaleCol(vals[ig], e.props[ig].second)); col.add(scaleCol(vals[ib], e.props[ib].second)) }
                } else {
                    for (pr in e.props) {
                        if (pr.third != null) {
                            val n = rd(pr.third!!).toInt(); val f = IntArray(n) { rd(pr.second).toInt() }
                            if (e.name == "face" && (pr.first == "vertex_indices" || pr.first == "vertex_index"))
                                for (k in 1 until n - 1) { idx.add(f[0]); idx.add(f[k]); idx.add(f[k + 1]) }
                        } else rd(pr.second)
                    }
                }
            }
        }
        require(idx.size > 0) { "PLY senza facce (nuvola di punti): serve una mesh" }
        return Mesh(pos.toArray(), idx.toArray(), if (hasCol) col.toArray() else null)
    }
}
