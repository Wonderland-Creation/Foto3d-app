package it.nik.foto3d.engine

import java.io.File

/**
 * Trasformatori con i pesi compatti (16 bit, vecchio 8 bit): a ogni chiamata ogni matrice si riporta a 32 bit con un
 * nodo DequantizeLinear. ONNX Runtime esegue prima gli ingressi col numero di nodo più alto: con ogni DequantizeLinear
 * scritto subito prima della sua moltiplicazione ne srotolava ~3 GB tutti all'inizio e li teneva fermi. Sul telefono
 * questo buttava fuori dalla memoria i pesi appena letti (riletti dalla flash a ogni passo) o faceva chiudere l'app.
 * Con i DequantizeLinear in testa al file ogni matrice si srotola quando serve e si libera subito.
 * Misurato (ORT 1.32, 2048 gettoni): memoria di lavoro da 4,1 a 1,8 GB, risultato identico al bit.
 *
 * Si riscrive solo il grafo già scaricato (meno di 1 MB): i pesi, in un file a parte, non si toccano e non si riscaricano.
 */
object OnnxOrder {
    private class Field(val num: Int, val start: Int, val body: Int, val end: Int)

    /** Il grafo da aprire al posto di [src]: riordinato accanto all'originale, o [src] se non serve o non si riesce. */
    fun ready(src: File): File = runCatching {
        val dst = File(src.parentFile, src.nameWithoutExtension + ".ord.onnx")
        if (dst.length() == src.length() && dst.lastModified() >= src.lastModified()) return dst
        val out = reorder(src.readBytes()) ?: return src
        val tmp = File(dst.path + ".tmp")
        tmp.writeBytes(out)
        if (tmp.renameTo(dst)) dst else src
    }.getOrDefault(src)

    /** Stesso modello con i DequantizeLinear per primi (stessa lunghezza: è solo un riordino). null = non serve. */
    fun reorder(b: ByteArray): ByteArray? {
        val graph = fields(b, 0, b.size).lastOrNull { it.num == 7 } ?: return null      // ModelProto.graph
        val all = fields(b, graph.body, graph.end)
        val (dq, rest) = all.partition { it.num == 1 && opType(b, it) == "DequantizeLinear" }  // GraphProto.node
        if (dq.isEmpty() || all.subList(0, dq.size) == dq) return null
        val out = b.copyOf()
        var o = graph.body
        for (f in dq + rest) { System.arraycopy(b, f.start, out, o, f.end - f.start); o += f.end - f.start }
        check(o == graph.end)
        return out
    }

    private fun opType(b: ByteArray, node: Field): String? =
        fields(b, node.body, node.end).firstOrNull { it.num == 4 }?.let { String(b, it.body, it.end - it.body, Charsets.UTF_8) }

    /** Campi protobuf fra [from] e [to]; un file troncato o strano dà errore e si tiene l'originale. */
    private fun fields(b: ByteArray, from: Int, to: Int): List<Field> {
        val out = ArrayList<Field>()
        var p = from
        fun varint(): Long {
            var r = 0L; var s = 0
            while (true) {
                val x = b[p++].toInt()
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
