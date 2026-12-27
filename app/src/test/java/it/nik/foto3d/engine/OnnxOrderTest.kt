package it.nik.foto3d.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File

/** I pesi compatti si srotolano uno alla volta solo se i DequantizeLinear stanno in testa al grafo. */
class OnnxOrderTest {
    private fun varint(n: Int): ByteArray {
        var v = n; val o = ArrayList<Byte>()
        while (v > 127) { o.add(((v and 127) or 128).toByte()); v = v ushr 7 }
        o.add(v.toByte()); return o.toByteArray()
    }
    private fun len(num: Int, body: ByteArray) = varint(num shl 3 or 2) + varint(body.size) + body
    private fun node(op: String, name: String) = len(1, len(1, "x".toByteArray()) + len(3, name.toByteArray()) + len(4, op.toByteArray()))
    /** ir_version, grafo (nodi, nome, un peso abbastanza lungo da usare una lunghezza a 2 byte), versione degli operatori. */
    private fun model(vararg nodes: ByteArray): ByteArray = varint(1 shl 3) + varint(8) +
        len(7, nodes.fold(ByteArray(0)) { a, b -> a + b } + len(2, "g".toByteArray()) + len(5, ByteArray(300) { it.toByte() })) +
        len(8, varint(2 shl 3) + varint(17))

    private val d1 = node("DequantizeLinear", "d1"); private val d2 = node("DequantizeLinear", "d2")
    private val m1 = node("MatMul", "m1"); private val m2 = node("MatMul", "m2"); private val add = node("Add", "a")

    @Test
    fun dequantizeGoesFirstAndNothingElseMoves() {
        assertArrayEquals(model(d1, d2, m1, add, m2), OnnxOrder.reorder(model(d1, m1, add, d2, m2)))
    }

    @Test
    fun nothingToDo() {
        assertNull(OnnxOrder.reorder(model(d1, d2, m1, m2)))
        assertNull(OnnxOrder.reorder(model(m1, add, m2)))
    }

    @Test
    fun fileIsRewrittenOnceAndABrokenOneIsLeftAlone() {
        val dir = File.createTempFile("ord", "").let { it.delete(); it.mkdirs(); it }
        try {
            val src = File(dir, "t_q16.onnx").apply { writeBytes(model(m1, d1, m2)) }
            val dst = OnnxOrder.ready(src)
            assertEquals("t_q16.ord.onnx", dst.name)
            assertArrayEquals(model(d1, m1, m2), dst.readBytes())
            val t = dst.lastModified()
            assertEquals(dst, OnnxOrder.ready(src)); assertEquals(t, dst.lastModified())
            val bad = File(dir, "rotto.onnx").apply { writeBytes(model(m1, d1, m2).copyOf(40)) }
            assertEquals(bad, OnnxOrder.ready(bad))
        } finally { dir.deleteRecursively() }
    }
}
