package it.nik.foto3d.data

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.ServerSocket
import kotlin.concurrent.thread

/** Uno scaricamento interrotto riprende da dove era arrivato, ma solo se sul server c'è ancora lo stesso file. */
class DownloadTest {
    /** Server minimo: [cut] = chiude il collegamento dopo tanti byte; [ranges] = sa riprendere. */
    private class Server(var data: ByteArray, var etag: String?, var cut: Int = Int.MAX_VALUE, var ranges: Boolean = true) : AutoCloseable {
        private val s = ServerSocket(0)
        val asked = ArrayList<String>()
        val url = "http://127.0.0.1:${s.localPort}"
        init {
            thread(isDaemon = true) {
                while (!s.isClosed) runCatching {
                    s.accept().use { c ->
                        val head = generateSequence(c.getInputStream().bufferedReader()::readLine).takeWhile { it.isNotEmpty() }.toList()
                        val from = head.firstOrNull { it.startsWith("Range:", true) }?.substringAfter("bytes=")?.substringBefore("-")?.trim()?.toInt()
                        asked.add(from?.toString() ?: "tutto")
                        val out = c.getOutputStream()
                        val tag = etag?.let { "ETag: $it\r\n" }.orEmpty()
                        if (from != null && ranges && from >= data.size) out.write("HTTP/1.1 416 No\r\nContent-Range: bytes */${data.size}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".toByteArray())
                        else {
                            val a = if (from != null && ranges) from else 0
                            out.write(("HTTP/1.1 " + (if (a > 0) "206 Partial\r\nContent-Range: bytes $a-${data.size - 1}/${data.size}" else "200 OK") +
                                "\r\n${tag}Content-Length: ${data.size - a}\r\nConnection: close\r\n\r\n").toByteArray())
                            out.write(data, a, minOf(cut, data.size - a))
                        }
                        out.flush()
                    }
                }
            }
        }
        override fun close() = s.close()
    }

    private fun bytes(n: Int, k: Int) = ByteArray(n) { (it * k + it / 251).toByte() }

    private fun interrupted(etag: String? = "\"a\"", then: (Server, File) -> Unit) {
        val dir = File.createTempFile("scarico", "").let { it.delete(); it.mkdirs(); it }
        try {
            Server(bytes(300_000, 7), etag, cut = 200_000).use { s ->
                val dest = File(dir, "motore.onnx")
                assertTrue("la prima volta deve interrompersi", runCatching { MacClient(s.url).download("/x", dest) }.isFailure)
                assertFalse(dest.exists())
                s.cut = Int.MAX_VALUE; s.asked.clear()
                then(s, dest)
                assertArrayEquals(s.data, dest.readBytes())
                assertEquals("restano file a metà", listOf(dest.name), dir.list()!!.toList())
            }
        } finally { dir.deleteRecursively() }
    }

    @Test fun resumesFromWhereItStopped() = interrupted { s, dest ->
        val have = File(dest.path + ".part").length()
        assertTrue(have > 0)
        MacClient(s.url).download("/x", dest)
        assertEquals(listOf("$have"), s.asked)
    }

    @Test fun newFileOnServerStartsOver() = interrupted { s, dest ->
        s.data = bytes(280_000, 3); s.etag = "\"b\""
        MacClient(s.url).download("/x", dest)
        assertEquals("tutto", s.asked.last())
    }

    @Test fun serverThatCannotResumeStartsOver() = interrupted { s, dest -> s.ranges = false; MacClient(s.url).download("/x", dest) }

    @Test fun withoutVersionStartsOver() = interrupted(etag = null) { s, dest ->
        MacClient(s.url).download("/x", dest)
        assertEquals(listOf("tutto"), s.asked)
    }

    @Test fun everythingAlreadyThere() = interrupted { s, dest ->
        File(dest.path + ".part").writeBytes(s.data)
        MacClient(s.url).download("/x", dest)
        assertEquals(1, s.asked.size)
    }
}
