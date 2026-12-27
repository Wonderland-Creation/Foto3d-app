package it.nik.foto3d.engine

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

/**
 * Motori IA con meno memoria, senza riscaricare e senza cambiare i numeri. Accanto al file scaricato si scrive un grafo
 * piccolo (pochi MB) che ONNX Runtime apre al suo posto:
 *  - i pesi grandi non si copiano: il grafo dice dove stanno DENTRO il file originale, e Android li legge da lì e li
 *    lascia andare quando serve posto. Prima ogni motore teneva in memoria una o due copie dei suoi pesi;
 *  - i pesi compatti (16 bit, vecchio 8 bit) si riportano a 32 bit uno alla volta: ONNX Runtime esegue prima gli
 *    ingressi col numero di nodo più alto, quindi con ogni DequantizeLinear scritto subito prima della sua
 *    moltiplicazione ne srotolava ~3 GB tutti insieme. Con i DequantizeLinear in testa al file si fa quando serve.
 * L'originale resta com'è: senza di lui il grafo piccolo non funziona.
 */
object OnnxLight {
    private const val SUFFIX = ".ord.onnx"
    /** Sotto questa misura un peso resta nel grafo. */
    private const val BIG = 65_536

    private class Field(val num: Int, val start: Int, val body: Int, val end: Int)

    /** Il file da aprire al posto di [src]: il grafo piccolo, o [src] stesso se non serve o non si riesce a scriverlo. */
    fun ready(src: File): File {
        val dst = File(src.parentFile, src.nameWithoutExtension + SUFFIX)
        // un motore riscaricato è più nuovo del suo grafo piccolo: si rifà
        if (dst.exists() && dst.lastModified() >= src.lastModified()) return dst
        return runCatching {
            val out = RandomAccessFile(src, "r").use { convert(it.channel.map(FileChannel.MapMode.READ_ONLY, 0, it.length()), src.name) }
            val tmp = File(dst.path + ".tmp")
            if (out != null) tmp.writeBytes(out)
            if (out != null && tmp.renameTo(dst)) dst else src
        }.getOrDefault(src)
    }

    /** Il grafo piccolo del modello [b], che sta nel file [name]; null = non c'è niente da alleggerire. */
    fun convert(b: ByteBuffer, name: String): ByteArray? {
        val top = fields(b, 0, b.limit())
        val graph = top.lastOrNull { it.num == 7 } ?: return null                                // ModelProto.graph
        val all = fields(b, graph.body, graph.end)
        val (dq, rest) = all.partition { it.num == 1 && opType(b, it) == "DequantizeLinear" }    // GraphProto.node
        var changed = dq.isNotEmpty() && all.subList(0, dq.size) != dq
        val g = ByteArrayOutputStream()
        for (f in dq + rest) {
            val t = if (f.num == 5) outside(b, f, name) else null                                // GraphProto.initializer
            if (t != null) { changed = true; g.message(5, t) } else g.copy(b, f.start, f.end)
        }
        if (!changed) return null
        val out = ByteArrayOutputStream(g.size() + 1024)
        for (f in top) if (f === graph) out.message(7, g.toByteArray()) else out.copy(b, f.start, f.end)
        return out.toByteArray()
    }

    /** Il peso [f] con i dati fuori dal grafo (posizione e lunghezza nel file [name]); null se è piccolo o già fuori. */
    private fun outside(b: ByteBuffer, f: Field, name: String): ByteArray? {
        val parts = fields(b, f.body, f.end)
        val raw = parts.firstOrNull { it.num == 9 && it.end - it.body >= BIG } ?: return null    // TensorProto.raw_data
        val o = ByteArrayOutputStream()
        for (p in parts) if (p !== raw) o.copy(b, p.start, p.end)
        for ((k, v) in listOf("location" to name, "offset" to "${raw.body}", "length" to "${raw.end - raw.body}")) {
            val e = ByteArrayOutputStream()
            e.message(1, k.toByteArray()); e.message(2, v.toByteArray())
            o.message(13, e.toByteArray())                                                       // external_data
        }
        o.varint(14 shl 3); o.varint(1)                                                          // data_location = EXTERNAL
        return o.toByteArray()
    }

    private fun opType(b: ByteBuffer, node: Field): String? = fields(b, node.body, node.end).firstOrNull { it.num == 4 }
        ?.let { f -> String(ByteArray(f.end - f.body) { b.get(f.body + it) }, Charsets.UTF_8) }

    private fun ByteArrayOutputStream.varint(n: Int) {
        var v = n
        while (v > 127) { write(v and 127 or 128); v = v ushr 7 }
        write(v)
    }
    private fun ByteArrayOutputStream.message(num: Int, body: ByteArray) { varint(num shl 3 or 2); varint(body.size); write(body, 0, body.size) }
    private fun ByteArrayOutputStream.copy(b: ByteBuffer, from: Int, to: Int) {
        val a = ByteArray(to - from)
        b.duplicate().apply { position(from) }.get(a)
        write(a, 0, a.size)
    }

    /** Campi protobuf fra [from] e [to]; un file troncato o strano dà errore e si tiene l'originale. */
    private fun fields(b: ByteBuffer, from: Int, to: Int): List<Field> {
        val out = ArrayList<Field>()
        var p = from
        fun varint(): Long {
            var r = 0L; var s = 0
            while (true) {
                val x = b.get(p++).toInt()
                r = r or ((x and 127).toLong() shl s); s += 7
                if (x >= 0) return r
            }
        }
        while (p < to) {
            val start = p
            val tag = varint().toInt()
            var body = p
            when (tag and 7) {
                0 -> varint()
                1 -> p += 8
                2 -> { val n = varint(); body = p; require(n in 0..(to - p).toLong()) { "campo oltre la fine" }; p += n.toInt() }
                5 -> p += 4
                else -> throw IllegalArgumentException("tipo protobuf ${tag and 7}")
            }
            require(p <= to) { "campo oltre la fine" }
            out.add(Field(tag ushr 3, start, body, p))
        }
        return out
    }
}
