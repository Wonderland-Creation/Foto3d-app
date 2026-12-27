package it.nik.foto3d.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer

/** Il grafo piccolo: pesi compatti srotolati uno alla volta, pesi grandi letti dal file originale. */
class OnnxLightTest {
    private fun varint(n: Int): ByteArray {
        var v = n; val o = ArrayList<Byte>()
        while (v > 127) { o.add(((v and 127) or 128).toByte()); v = v ushr 7 }
        o.add(v.toByte()); return o.toByteArray()
    }
    private fun len(num: Int, body: ByteArray) = varint(num shl 3 or 2) + varint(body.size) + body
    private fun str(num: Int, s: String) = len(num, s.toByteArray())
    private fun node(op: String, name: String) = len(1, str(1, "x") + str(3, name) + str(4, op))
    /** Un peso: forma, tipo, nome e dati dentro il grafo. */
    private fun weight(name: String, data: ByteArray) = len(5, varint(1 shl 3) + varint(data.size / 4) + varint(2 shl 3) + varint(1) + str(8, name) + len(9, data))
    /** ir_version, grafo (nodi, nome, pesi), versione degli operatori. */
    private fun model(vararg parts: ByteArray): ByteArray = varint(1 shl 3) + varint(8) +
        len(7, parts.fold(ByteArray(0)) { a, b -> a + b } + str(2, "g")) + len(8, varint(2 shl 3) + varint(17))
    private fun convert(b: ByteArray) = OnnxLight.convert(ByteBuffer.wrap(b), "m.onnx")

    private val d1 = node("DequantizeLinear", "d1"); private val d2 = node("DequantizeLinear", "d2")
    private val m1 = node("MatMul", "m1"); private val m2 = node("MatMul", "m2"); private val add = node("Add", "a")
    private val small = weight("piccolo", ByteArray(400) { it.toByte() })
    private val bigData = ByteArray(200_000) { (it * 31 + it / 256).toByte() }

    @Test
    fun dequantizeGoesFirstAndNothingElseMoves() {
        assertArrayEquals(model(d1, d2, m1, add, m2, small), convert(model(d1, m1, add, d2, m2, small)))
    }

    @Test
    fun nothingToDo() {
        assertNull(convert(model(d1, d2, m1, m2, small)))
        assertNull(convert(model(m1, add, m2)))
    }

    @Test
    fun bigWeightsPointInsideTheOriginalFile() {
        val whole = model(m1, small, weight("grande", bigData), m2)
        val out = convert(whole)!!
        assertTrue("il grafo deve restare piccolo: ${out.size}", out.size < 2_000)
        val text = String(out, Charsets.ISO_8859_1)
        fun after(k: String) = Regex("$k\\x12.(\\d+)").find(text)!!.groupValues[1].toInt()
        assertTrue("location\u0012\u0006m.onnx" in text)
        val at = after("offset"); val n = after("length")
        assertEquals(bigData.size, n)
        assertArrayEquals(bigData, whole.copyOfRange(at, at + n))
        // il resto non cambia: nodi, peso piccolo e versioni
        for (p in listOf(m1, m2, small)) assertTrue(String(p, Charsets.ISO_8859_1) in text)
    }

    @Test
    fun fileIsWrittenOnceRedoneIfTheEngineChangesAndABrokenOneIsLeftAlone() {
        val dir = File.createTempFile("ord", "").let { it.delete(); it.mkdirs(); it }
        try {
            val src = File(dir, "m.onnx").apply { writeBytes(model(m1, weight("grande", bigData))) }
            val dst = OnnxLight.ready(src)
            assertEquals("m.ord.onnx", dst.name)
            dst.setLastModified(src.lastModified() + 5_000)
            val t = dst.lastModified()
            assertEquals(dst, OnnxLight.ready(src)); assertEquals(t, dst.lastModified())
            src.writeBytes(model(m1, m2, weight("altro", bigData))); src.setLastModified(t + 5_000)
            assertTrue("altro" in String(OnnxLight.ready(src).readBytes(), Charsets.ISO_8859_1))
            val bad = File(dir, "rotto.onnx").apply { writeBytes(model(m1, weight("grande", bigData)).copyOf(90_000)) }
            assertEquals(bad, OnnxLight.ready(bad))
        } finally { dir.deleteRecursively() }
    }
}
