package it.nik.foto3d.data

import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody
import okhttp3.Response
import okhttp3.RequestBody.Companion.asRequestBody
import okio.Buffer
import okio.BufferedSink
import okio.ForwardingSink
import okio.buffer
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit

/**
 * Parla col server Foto3D sul Mac o sul PC (stessa Wi-Fi, VPN di casa o Tailscale). [code]: il codice mostrato dal server all'avvio.
 * [guard] passa prima di ogni richiesta che porta il codice: lancia un'eccezione se a quell'indirizzo non c'è il computer giusto.
 */
class MacClient(private val baseUrl: String, private val code: String = "", private val guard: () -> Unit = {}) {
    private val base = baseUrl.trim().trimEnd('/').let { if (it.startsWith("http")) it else "http://$it" }

    private val quick = OkHttpClient.Builder().connectTimeout(3, TimeUnit.SECONDS).readTimeout(10, TimeUnit.SECONDS).build()
    private val slow = OkHttpClient.Builder().connectTimeout(10, TimeUnit.SECONDS).readTimeout(5, TimeUnit.MINUTES)
        .writeTimeout(5, TimeUnit.MINUTES).build()

    data class Engine(val id: String, val label: String, val note: String)

    /** Il Mac risponde ma non conosce più il lavoro (server riavviato e lavoro perso): va rimandato. */
    class Gone(msg: String) : IOException(msg)

    /** Il server vuole il codice (o quello scritto è sbagliato): riprovare da soli non serve. */
    class Locked(msg: String) : IOException(msg)

    /** Il server ha risposto, ma con un rifiuto: il collegamento c'è, riprovare uguale non cambia niente. */
    class Refused(val code: Int, msg: String) : IOException(msg)

    /** Il PC è acceso ma il server Foto3D no: al suo posto risponde il guardiano, che può accenderlo ([turnOn]). */
    class Off(msg: String) : IOException(msg)

    /** All'indirizzo salvato risponde qualcun altro: il codice non gli è stato mandato. */
    class NotHim(msg: String) : IOException(msg)

    /** Rete caduta mentre si scaricava: il pezzo già arrivato resta e si riprende da lì. */
    class Dropped(msg: String) : IOException(msg)

    private fun request(url: String) = Request.Builder().url(url).apply { guard() }.apply { if (code.isNotBlank()) header("Authorization", "Bearer ${code.trim()}") }

    private fun failure(r: Response, body: String): IOException {
        val why = detail(body) ?: "Errore ${r.code}"
        return when {
            r.code == 401 -> Locked(why)
            r.code == 503 && runCatching { JSONObject(body).optBoolean("spento") }.getOrDefault(false) -> Off(why)
            else -> Refused(r.code, why)
        }
    }

    private fun get(url: String, client: OkHttpClient = quick): String {
        client.newCall(request(url).build()).execute().use { r ->
            val body = r.body?.string().orEmpty()
            if (r.code == 404 && "/api/jobs/" in url) throw Gone(detail(body) ?: "Lavoro sconosciuto al Mac")
            if (!r.isSuccessful) throw failure(r, body)
            return body
        }
    }

    private fun detail(body: String) = runCatching { JSONObject(body).optString("detail").ifBlank { null } }.getOrNull()

    /** Motori disponibili sul Mac; eccezione se il Mac non risponde. */
    fun engines(): List<Engine> {
        val o = JSONObject(get("$base/api/config"))
        val a: JSONArray = o.getJSONArray("engines")
        return List(a.length()) { a.getJSONObject(it).let { e -> Engine(e.getString("id"), e.getString("label"), e.optString("note")) } }
    }

    private fun form(p: Params) = mapOf(
        "dim_mm" to (p.dimMm?.toString() ?: ""), "dim_axis" to p.dimAxis,
        "flat_base" to p.flatBase.toString(), "base_cut_mm" to p.cutMm.toString(), "rotate" to p.rotate,
    )

    /** Corpo della richiesta che conta i byte inviati: avanzamento vero dell'invio delle foto. */
    private class Counting(private val inner: RequestBody, private val onProgress: (Float) -> Unit) : RequestBody() {
        override fun contentType() = inner.contentType()
        override fun contentLength() = inner.contentLength()
        override fun writeTo(sink: BufferedSink) {
            val total = contentLength()
            var done = 0L; var last = 0L
            val counting = object : ForwardingSink(sink) {
                override fun write(source: Buffer, byteCount: Long) {
                    super.write(source, byteCount)
                    done += byteCount
                    if (total > 0 && (done - last > 64 * 1024 || done == total)) { last = done; onProgress(done.toFloat() / total) }
                }
            }.buffer()
            inner.writeTo(counting)
            counting.flush()
        }
    }

    fun submit(photos: List<File>, main: Int, engine: String, name: String, p: Params,
               extra: Map<String, String> = emptyMap(), mask: File? = null, key: String = "", progress: (Float) -> Unit = {}): String {
        val b = MultipartBody.Builder().setType(MultipartBody.FORM)
        photos.forEach { b.addFormDataPart("files", it.name, it.asRequestBody("image/jpeg".toMediaType())) }
        b.addFormDataPart("main", main.toString()).addFormDataPart("engine", engine).addFormDataPart("name", name)
        form(p).forEach { (k, v) -> b.addFormDataPart(k, v) }
        extra.forEach { (k, v) -> b.addFormDataPart(k, v) }
        // stessa chiave = stesso invio ripetuto: se la rete è caduta prima della risposta il server non fa un doppione
        if (key.isNotEmpty()) b.addFormDataPart("chiave", key)
        // i server vecchi la ignorano
        mask?.let { b.addFormDataPart("maschera", it.name, it.asRequestBody("image/png".toMediaType())) }
        slow.newCall(request("$base/api/jobs").post(Counting(b.build(), progress)).build()).execute().use { r ->
            val body = r.body?.string().orEmpty()
            if (!r.isSuccessful) throw failure(r, body)
            return JSONObject(body).getString("id")
        }
    }

    fun reprocess(remoteId: String, p: Params) {
        val b = MultipartBody.Builder().setType(MultipartBody.FORM)
        form(p).forEach { (k, v) -> b.addFormDataPart(k, v) }
        quick.newCall(request("$base/api/jobs/$remoteId/reprocess").post(b.build()).build()).execute().use { r ->
            if (!r.isSuccessful) throw failure(r, r.body?.string().orEmpty())
        }
    }

    private fun post(path: String, vararg fields: Pair<String, String>): JSONObject {
        val b = MultipartBody.Builder().setType(MultipartBody.FORM).addFormDataPart("da", "dal telefono")
        fields.forEach { (k, v) -> b.addFormDataPart(k, v) }
        quick.newCall(request("$base$path").post(b.build()).build()).execute().use { r ->
            val body = r.body?.string().orEmpty()
            if (!r.isSuccessful) throw failure(r, body)
            return JSONObject(body)
        }
    }

    /** Ferma il lavoro sul computer, in corso o in coda. [Refused] 404 = server vecchio, non lo sa fare (o lavoro sconosciuto). */
    fun stop(remoteId: String) { post("/api/jobs/$remoteId/ferma") }

    /** Accende il server: risponde il guardiano del PC (o il server stesso, se è già acceso). */
    fun turnOn() { post("/api/accendi") }

    /** Spegne il server. [Refused] 409 = sta lavorando; con [anyway] si spegne lo stesso e i lavori ripartono alla prossima accensione. */
    fun turnOff(anyway: Boolean) { post("/api/spegni", "comunque" to if (anyway) "si" else "no") }

    /** Chi risponde: il server acceso, oppure il guardiano (campo «guardiano», con «stato» ed «errore»). */
    fun health(): JSONObject = JSONObject(get("$base/api/salute"))

    fun status(remoteId: String): JSONObject = JSONObject(get("$base/api/jobs/$remoteId"))

    /**
     * Scarica in un file .part, che prende il nome giusto solo alla fine. Se si interrompe, la volta dopo riprende da dove
     * era arrivato; se nel frattempo il file sul server è cambiato, o il server non sa riprendere, ricomincia.
     */
    fun download(path: String, dest: File, progress: (Float) -> Unit = {}) {
        val tmp = File(dest.path + ".part"); val tag = File(dest.path + ".part.etag")
        fun restart() { tmp.delete(); tag.delete(); download(path, dest, progress) }
        // un pezzo già scaricato vale solo se si sa di quale versione del file era (ETag)
        val had = if (tag.exists()) tag.readText() else ""
        val from = if (had.isNotEmpty()) tmp.length() else 0L
        val req = request("$base$path").header("Accept-Encoding", "identity").apply { if (from > 0) header("Range", "bytes=$from-") }.build()
        slow.newCall(req).execute().use { r ->
            // c'era già tutto (chiuso fra l'ultimo byte e il cambio di nome), oppure il pezzo non va più bene
            if (from > 0 && r.code == 416) { if (r.header("Content-Range") != "bytes */$from") return restart() }
            else {
                if (!r.isSuccessful) throw failure(r, r.body?.string().orEmpty())
                val resumed = r.code == 206
                if (resumed && r.header("ETag") != had) return restart()  // sul server c'è un file nuovo
                val etag = r.header("ETag").orEmpty()
                if (!resumed) { tmp.delete(); if (etag.isEmpty()) tag.delete() else tag.writeText(etag) }
                val body = r.body ?: throw IOException("Risposta vuota")
                var done = if (resumed) from else 0L
                val total = body.contentLength().let { if (it < 0) it else it + done }
                body.byteStream().use { inp ->
                    java.io.FileOutputStream(tmp, resumed).use { out ->
                        val buf = ByteArray(1 shl 16); var last = 0L
                        while (true) {
                            val k = inp.read(buf); if (k < 0) break
                            out.write(buf, 0, k); done += k
                            if (total > 0 && done - last > (1 shl 20)) { last = done; progress(done.toFloat() / total) }
                        }
                    }
                }
            }
            if (!tmp.renameTo(dest)) { dest.delete(); tmp.renameTo(dest) }
            tag.delete()
        }
    }

    fun mobileMeta(): JSONObject = JSONObject(get("$base/mobile/meta.json"))
}
