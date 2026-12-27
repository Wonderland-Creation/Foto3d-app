package it.nik.foto3d.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.IOException
import java.net.ServerSocket
import kotlin.concurrent.thread

/** Un rifiuto del server e una rete che cade sono cose diverse: solo la seconda si aspetta e si riprende. */
class RispostaTest {
    private fun ask(reply: String): Throwable? = ServerSocket(0).use { s ->
        thread(isDaemon = true) {
            runCatching {
                while (true) s.accept().use { c ->
                    generateSequence(c.getInputStream().bufferedReader()::readLine).takeWhile { it.isNotEmpty() }.toList()
                    c.getOutputStream().run { write(reply.toByteArray()); flush() }
                }
            }
        }
        val dest = File.createTempFile("risposta", ".stl")
        try { runCatching { MacClient("http://127.0.0.1:${s.localPort}").download("/x", dest) }.exceptionOrNull() } finally { dest.delete() }
    }

    @Test fun refusalKeepsItsCode() {
        val e = ask("HTTP/1.1 404 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        assertTrue("$e", e is MacClient.Refused)
        assertEquals(404, (e as MacClient.Refused).code)
    }

    @Test fun wrongCodeIsLocked() = assertTrue(ask("HTTP/1.1 401 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") is MacClient.Locked)

    @Test fun droppedConnectionIsNotARefusal() {
        val e = ask("HTTP/1.1 200 OK\r\nContent-Length: 1000\r\nConnection: close\r\n\r\nmetà")
        assertTrue("$e", e is IOException)
        assertFalse("$e", e is MacClient.Refused || e is MacClient.Locked || e is MacClient.Off)
    }
}
