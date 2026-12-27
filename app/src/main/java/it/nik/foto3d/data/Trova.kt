package it.nik.foto3d.data

import java.net.InetSocketAddress
import java.net.Socket
import java.net.URI
import java.security.SecureRandom
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorCompletionService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import javax.crypto.Mac
import javax.crypto.SecretKeyFactory
import javax.crypto.spec.PBEKeySpec
import javax.crypto.spec.SecretKeySpec

/**
 * Ritrova il computer di casa quando il router gli ha cambiato indirizzo, senza mandare il codice a nessun altro.
 *
 * A ogni indirizzo si manda un numero a caso; solo chi conosce il codice sa firmarlo, e nella firma c'è anche l'indirizzo a cui si è
 * parlato (un altro apparecchio non può farsi prestare la risposta da quello vero). Stesso calcolo di server/identita.py: se cambia qui
 * cambia là.
 *
 * @param chi il server che si cerca («foto3d», «aliaj»); @param via dove risponde alla domanda
 */
class Trova(private val chi: String, private val code: String, private val via: String) {
    enum class Esito {
        /** è lui */ LUI,
        /** è un server come il nostro, ma con un altro codice */ CODICE,
        /** è un server come il nostro ma di una versione che non sa rispondere */ VECCHIO,
        /** risponde qualcos'altro */ ALTRO,
        /** non risponde nessuno */ NESSUNO,
    }

    fun firma(numero: String, ip: String, porta: Int): String = Mac.getInstance("HmacSHA256").run {
        init(SecretKeySpec(chiave(code), "HmacSHA256"))
        doFinal("$chi|$numero|$ip|$porta".toByteArray()).joinToString("") { "%02x".format(it) }
    }

    /** Chi c'è a [ip]:[porta]? Aspetta al massimo [ms] che la porta si apra. */
    fun chiE(ip: String, porta: Int, ms: Int = 3000): Esito {
        val numero = ByteArray(16).also { SecureRandom().nextBytes(it) }.joinToString("") { "%02x".format(it) }
        val risposta = try {
            Socket().use { s ->
                s.connect(InetSocketAddress(ip, porta), ms)
                s.soTimeout = 5000
                s.getOutputStream().run {
                    write("GET $via?n=$numero HTTP/1.1\r\nHost: $ip:$porta\r\nAccept: application/json\r\nConnection: close\r\n\r\n".toByteArray()); flush()
                }
                val buf = ByteArray(8192); var n = 0
                val inp = s.getInputStream()
                while (n < buf.size) { val k = inp.read(buf, n, buf.size - n); if (k < 0) break; n += k }
                String(buf, 0, n)
            }
        } catch (e: java.net.SocketTimeoutException) { return Esito.NESSUNO } catch (e: java.io.IOException) { return Esito.NESSUNO }
        val firmata = Regex("\"prova\"\\s*:\\s*\"([0-9a-f]{64})\"").find(risposta)?.groupValues?.get(1)
        return when {
            firmata != null && Regex("\"chi\"\\s*:\\s*\"$chi\"").containsMatchIn(risposta) ->
                if (java.security.MessageDigest.isEqual(firmata.toByteArray(), firma(numero, ip, porta).toByteArray())) Esito.LUI else Esito.CODICE
            // Foto3D prima di /api/chi voleva il codice per tutto; ALIAJ diceva «Not Found»
            "Codice mancante" in risposta || "{\"detail\":\"Not Found\"}" in risposta -> Esito.VECCHIO
            else -> Esito.ALTRO
        }
    }

    /**
     * Lo cerca su tutte le [reti] («192.168.1»), 64 indirizzi alla volta. Prima un giro svelto, poi uno più paziente: con la VPN o il Wi-Fi
     * addormentato il primo pacchetto può metterci un secondo. Torna l'indirizzo, o null.
     */
    fun cerca(reti: List<String>, porta: Int, attese: List<Int> = listOf(700, 2500)): String? {
        val tutti = reti.flatMap { r -> (1..254).map { "$r.$it" } }
        if (tutti.isEmpty() || code.isBlank()) return null
        chiave(code)      // una volta sola, prima di partire in tanti
        for (ms in attese) {
            val pool = Executors.newFixedThreadPool(64) { t -> Thread(t, "cerca").apply { isDaemon = true } }
            try {
                val giro = ExecutorCompletionService<String?>(pool)
                tutti.forEach { ip -> giro.submit { if (chiE(ip, porta, ms) == Esito.LUI) ip else null } }
                repeat(tutti.size) { (giro.poll(ms + 12_000L, TimeUnit.MILLISECONDS) ?: return@repeat).get()?.let { return it } }
            } finally { pool.shutdownNow() }
        }
        return null
    }

    companion object {
        private const val GIRI = 200_000
        private val chiavi = ConcurrentHashMap<String, ByteArray>()

        /** Lenta apposta (server/identita.py spiega perché): si calcola una volta per codice. */
        private fun chiave(code: String): ByteArray = chiavi.getOrPut(code) {
            SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256")
                .generateSecret(PBEKeySpec(code.toCharArray(), "wonderland-chi-sei-v1".toByteArray(), GIRI, 256)).encoded
        }

        /** «http://192.168.1.30:8010» → 192.168.1.30 e 8010. Null se è un nome o non è un indirizzo. */
        fun dove(url: String, porta: Int): Pair<String, Int>? = runCatching {
            val u = URI(url.trim().trimEnd('/').let { if (it.startsWith("http")) it else "http://$it" })
            u.host.takeIf { quattro(it) != null }?.let { it to if (u.port > 0) u.port else porta }
        }.getOrNull()

        private fun quattro(ip: String): List<Int>? = ip.split('.').map { it.toIntOrNull() ?: return null }.takeIf { p -> p.size == 4 && p.all { it in 0..255 } }

        /** La rete di casa a cui appartiene un indirizzo («192.168.1»), solo se è un indirizzo privato: fuori da lì non si cerca mai. */
        fun rete(ip: String?): String? = ip?.let(::quattro)?.takeIf { p ->
            p[0] == 10 || (p[0] == 172 && p[1] in 16..31) || (p[0] == 192 && p[1] == 168)
        }?.take(3)?.joinToString(".")

        /**
         * Su quali reti si può cercare. Da soli solo quando si è di casa: con la VPN accesa, o sul Wi-Fi dove il PC è già stato trovato
         * ([casa]). Bussare a tutti gli apparecchi della rete di un altro (lavoro, albergo) no: lì solo se lo si chiede ([aMano]).
         */
        fun reti(ultimo: String?, luogo: Luogo, casa: String?, aMano: Boolean): List<String> {
            val vecchia = rete(ultimo); val qui = rete(luogo.mio)
            return when {
                luogo.vpn -> listOfNotNull(vecchia)
                qui == null -> emptyList()      // rete del cellulare senza VPN: casa non si raggiunge
                aMano -> listOfNotNull(qui, vecchia).distinct()
                luogo.impronta != null && luogo.impronta == casa -> listOf(qui)
                else -> emptyList()
            }
        }
    }

    /** Dov'è collegato il telefono. [mio]: il suo indirizzo sul Wi-Fi (null con la rete del cellulare); [impronta]: riconosce quel Wi-Fi. */
    data class Luogo(val vpn: Boolean, val mio: String?, val impronta: String?)
}
