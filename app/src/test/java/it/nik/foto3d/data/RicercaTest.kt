package it.nik.foto3d.data

import it.nik.foto3d.data.Trova.Esito
import it.nik.foto3d.data.Trova.Luogo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.net.InetAddress
import java.net.ServerSocket
import kotlin.concurrent.thread

/** Il PC che ha cambiato indirizzo si ritrova, e il codice non serve agli altri per farsi passare per lui. */
class RicercaTest {
    private val io = Trova("foto3d", "K7QM4RTX", "/api/chi")

    /** Un apparecchio a [ip] che a «?n=…» risponde [say]. */
    private fun device(ip: String, port: Int, say: (String) -> String): ServerSocket = ServerSocket(port, 50, InetAddress.getByName(ip)).also { s ->
        thread(isDaemon = true) {
            while (!s.isClosed) runCatching {
                s.accept().use { c ->
                    val head = generateSequence(c.getInputStream().bufferedReader()::readLine).takeWhile { it.isNotEmpty() }.toList()
                    val body = say(head.first().substringAfter("n=").substringBefore(' '))
                    c.getOutputStream().run { write("HTTP/1.1 200 OK\r\nContent-Length: ${body.toByteArray().size}\r\n\r\n$body".toByteArray()); flush() }
                }
            }
        }
    }
    private fun signed(t: Trova, ip: String, port: Int) = { n: String -> "{\"chi\":\"foto3d\",\"prova\":\"${t.firma(n, ip, port)}\"}" }

    /** Lo stesso numero è in server/prova/prova_server.py: app e server fanno lo stesso calcolo. */
    @Test fun sameSignatureAsTheServer() = assertEquals("2c17ac557e7f731d979487da1959a5c43f32bf24e53c08ac022f716c75c1f7ef",
        io.firma("0123456789abcdef".repeat(2), "192.168.1.30", 8010))

    @Test fun findsThePcAmongOthers() {
        // la porta libera per il primo può essere presa da un altro programma prima degli altri quattro: se capita se ne prova un'altra
        fun apri(): Pair<Int, List<ServerSocket>>? {
            val port = device("127.0.7.93", 0) { "" }.use { it.localPort }
            val open = ArrayList<ServerSocket>()
            return try {
                listOf<Pair<Int, (String) -> String>>(
                    93 to signed(io, "127.0.7.93", port),
                    20 to signed(io, "127.0.7.93", port),              // si fa prestare la firma del PC vero
                    30 to signed(Trova("foto3d", "ALTR0C0D", ""), "127.0.7.30", port),  // un altro PC con Foto3D
                    40 to { _ -> "<html>stampante</html>" },
                    50 to { _ -> "{\"detail\":\"Codice mancante o errato\"}" },
                ).forEach { (n, say) -> open.add(device("127.0.7.$n", port, say)) }
                port to open
            } catch (e: java.net.BindException) { open.forEach { it.close() }; null }
        }
        val (port, open) = generateSequence { Result.success(apri()) }.take(20).firstNotNullOf { it.getOrNull() }
        try {
            assertEquals(listOf(Esito.LUI, Esito.CODICE, Esito.CODICE, Esito.ALTRO, Esito.VECCHIO, Esito.NESSUNO),
                listOf(93, 20, 30, 40, 50, 60).map { io.chiE("127.0.7.$it", port) })
            assertEquals("127.0.7.93", io.cerca(listOf("127.0.7"), port))
            open.first().close()
            assertNull(io.cerca(listOf("127.0.7"), port, listOf(300)))
        } finally { open.forEach { it.close() } }
    }

    @Test fun addresses() {
        assertEquals("192.168.1.30" to 8010, Trova.dove("192.168.1.30", 8010))
        assertEquals("192.168.1.30" to 9000, Trova.dove("http://192.168.1.30:9000/", 8010))
        assertNull(Trova.dove("pc-di-nik.local:8010", 8010)); assertNull(Trova.dove("", 8010)); assertNull(Trova.dove("192.168.1.300", 8010))
        assertEquals("172.20.3", Trova.rete("172.20.3.4"))
        for (fuori in listOf("8.8.8.8", "100.101.1.1", "172.32.0.1", null)) assertNull(Trova.rete(fuori))
    }

    @Test fun looksOnlyWhereItMay() {
        val casa = Luogo(false, "192.168.1.55", "casa"); val lavoro = Luogo(false, "10.20.30.40", "lavoro")
        fun reti(l: Luogo, ultimo: String? = "192.168.1.30", aMano: Boolean = false) = Trova.reti(ultimo, l, "casa", aMano)
        assertEquals(listOf("192.168.1"), reti(casa))
        assertEquals(listOf("192.168.1"), reti(Luogo(true, null, null)))
        assertEquals("da sola non bussa agli apparecchi del lavoro", emptyList<String>(), reti(lavoro))
        assertEquals(listOf("10.20.30", "192.168.1"), reti(lavoro, aMano = true))
        assertEquals("prima volta: basta il codice", listOf("192.168.1"), Trova.reti(null, casa, null, true))
        assertEquals("cellulare senza VPN", emptyList<String>(), reti(Luogo(false, null, null), aMano = true))
    }
}
