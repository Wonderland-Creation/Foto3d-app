package it.nik.foto3d.data

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit

/**
 * Motori 3D nel cloud tramite fal.ai (coda: invio → stato → risultato). Facoltativo e spento finché non metti
 * la tua chiave: le foto partono SOLO quando scegli un motore «Cloud» per un lavoro.
 * Documentazione: https://fal.ai/docs (Queue API). Prezzi indicativi presi dalle pagine dei modelli, dic 2026.
 */
class CloudClient(private val key: String) {

    data class Model(
        val id: String, val endpoint: String, val label: String, val note: String,
        /** dollari a modello con le impostazioni dell'app (senza l'opzione «geometria dettagliata») */
        val priceUsd: Double, val maxPhotos: Int,
    )

    companion object {
        val MODELS = listOf(
            Model("tripo", "tripo3d/h3.1/image-to-3d", "Tripo H3.1",
                "Forma pulita e texture buone, una foto (la principale)", 0.30, 1),
            Model("rodin", "fal-ai/hyper3d/rodin/v2.5", "Rodin 2.5",
                "Molto dettagliato, usa fino a 5 foto dello stesso oggetto", 0.40, 5),
        )
        fun model(id: String) = MODELS.firstOrNull { it.id == id }
        /** Prezzo in più di Tripo con «geometria dettagliata». */
        const val TRIPO_DETAILED_USD = 0.20

        private const val QUEUE = "https://queue.fal.run"
        private val JSON = "application/json".toMediaType()

        /** Messaggio chiaro dagli errori di fal (401 chiave, 402/403 credito, 422 foto rifiutata…). */
        fun explain(code: Int, body: String): String {
            val detail = runCatching {
                val o = JSONObject(body)
                o.optString("detail").ifBlank { null } ?: o.optJSONArray("detail")?.optJSONObject(0)?.optString("msg")
                    ?: o.optString("error").ifBlank { null }
            }.getOrNull()?.take(300)
            val low = (detail ?: body).lowercase()
            return when {
                code == 401 -> "Chiave fal.ai non valida o revocata: ricopiala da fal.ai/dashboard/keys (Opzioni → Motori cloud)."
                code == 402 || "balance" in low || "credit" in low || "exhausted" in low || "locked" in low ->
                    "Credito fal.ai esaurito: ricarica da fal.ai/dashboard/billing, poi «Rifai»."
                code == 403 -> "fal.ai ha rifiutato la richiesta (403)" + (detail?.let { ": $it" } ?: ".")
                code == 422 -> "fal.ai non accetta questa foto o queste opzioni" + (detail?.let { ": $it" } ?: ".")
                code == 429 -> "Troppe richieste a fal.ai insieme: riprova fra un minuto."
                code >= 500 -> "Errore temporaneo di fal.ai ($code): riprova fra poco."
                else -> "fal.ai: errore $code" + (detail?.let { " · $it" } ?: "")
            }
        }

        /** Foto ridotta a 1536 px sul lato lungo, JPEG 90%, come data URI: niente caricamenti a parte. */
        fun dataUri(f: File, maxSide: Int = 1536): String {
            val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(f.path, o)
            var s = 1; while (maxOf(o.outWidth, o.outHeight) / (s * 2) >= maxSide) s *= 2
            val b0 = BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply { inSampleSize = s })
                ?: throw IOException("Foto illeggibile: ${f.name}")
            val k = maxSide.toFloat() / maxOf(b0.width, b0.height)
            val b = if (k < 1f) Bitmap.createScaledBitmap(b0, (b0.width * k).toInt(), (b0.height * k).toInt(), true) else b0
            val bo = ByteArrayOutputStream()
            b.compress(Bitmap.CompressFormat.JPEG, 90, bo)
            return "data:image/jpeg;base64," + Base64.encodeToString(bo.toByteArray(), Base64.NO_WRAP)
        }
    }

    private val http = OkHttpClient.Builder().connectTimeout(20, TimeUnit.SECONDS)
        .readTimeout(2, TimeUnit.MINUTES).writeTimeout(2, TimeUnit.MINUTES).build()

    private fun req(url: String) = Request.Builder().url(url).header("Authorization", "Key ${key.trim()}")

    private fun call(r: Request): JSONObject = http.newCall(r).execute().use { resp ->
        val body = resp.body?.string().orEmpty()
        if (!resp.isSuccessful) throw IOException(explain(resp.code, body))
        JSONObject(body)
    }

    /**
     * Verifica la chiave senza spendere: chiede lo stato di una richiesta inesistente.
     * 404 = chiave buona (la richiesta non c'è), 401 = chiave sbagliata.
     */
    fun check(): String {
        val r = req("$QUEUE/tripo3d/h3.1/requests/00000000-0000-0000-0000-000000000000/status").get().build()
        http.newCall(r).execute().use { resp ->
            return when (resp.code) {
                401 -> throw IOException(explain(401, ""))
                404, 200, 202, 400, 422 -> "Chiave valida"
                else -> throw IOException(explain(resp.code, resp.body?.string().orEmpty()))
            }
        }
    }

    data class Submitted(val requestId: String, val statusUrl: String, val responseUrl: String, val cancelUrl: String)

    fun submit(m: Model, photos: List<File>, detailedGeometry: Boolean): Submitted {
        val input = JSONObject()
        when (m.id) {
            "tripo" -> input.put("image_url", dataUri(photos.first()))
                .put("texture", true).put("pbr", false).put("texture_quality", "standard")
                .put("geometry_quality", if (detailedGeometry) "detailed" else "standard")
                .put("orientation", "default")
            "rodin" -> input.put("image_urls", JSONArray(photos.take(m.maxPhotos).map { dataUri(it) }))
                .put("geometry_file_format", "glb").put("material", "PBR").put("tier", "Gen-2.5-High")
                .put("quality_mesh_option", "Auto")
            else -> throw IOException("Motore cloud sconosciuto: ${m.id}")
        }
        val r = req("$QUEUE/${m.endpoint}").post(input.toString().toRequestBody(JSON)).build()
        val o = call(r)
        val id = o.getString("request_id")
        // gli indirizzi giusti li dà fal (il percorso dello stato non comprende la parte dopo il nome del modello)
        val app = m.endpoint.split('/').take(2).joinToString("/")
        return Submitted(id,
            o.optString("status_url").ifBlank { "$QUEUE/$app/requests/$id/status" },
            o.optString("response_url").ifBlank { "$QUEUE/$app/requests/$id" },
            o.optString("cancel_url").ifBlank { "$QUEUE/$app/requests/$id/cancel" })
    }

    data class Status(val state: String, val queuePos: Int?, val error: String?, val log: String?)

    fun status(statusUrl: String): Status {
        val url = statusUrl + (if ("?" in statusUrl) "&" else "?") + "logs=1"
        val r = req(url).get().build()
        http.newCall(r).execute().use { resp ->
            val body = resp.body?.string().orEmpty()
            if (resp.code !in setOf(200, 202)) throw IOException(explain(resp.code, body))
            val o = JSONObject(body)
            val logs = o.optJSONArray("logs")
            val last = if (logs != null && logs.length() > 0) logs.optJSONObject(logs.length() - 1)?.optString("message") else null
            return Status(o.optString("status"), if (o.has("queue_position")) o.optInt("queue_position") else null,
                o.optString("error").ifBlank { null }, last?.take(120))
        }
    }

    /** Risultato finito: indirizzo del modello (GLB) e, se c'è, dell'anteprima. */
    fun result(responseUrl: String): Pair<String, String?> {
        val o = call(req(responseUrl).get().build())
        val mesh = o.optJSONObject("model_mesh")?.optString("url")?.ifBlank { null }
            ?: o.optJSONObject("model_glb")?.optString("url")?.ifBlank { null }
            ?: o.optJSONObject("model_urls")?.optJSONObject("glb")?.optString("url")?.ifBlank { null }
            ?: throw IOException("fal.ai ha finito ma non ha restituito un modello")
        val preview = o.optJSONObject("rendered_image")?.optString("url")?.ifBlank { null }
        return mesh to preview
    }

    fun cancel(cancelUrl: String) {
        runCatching { http.newCall(req(cancelUrl).put(ByteArray(0).toRequestBody(null)).build()).execute().close() }
    }

    /** Scarica un file prodotto (i link di fal sono pubblici e temporanei: niente chiave). */
    fun download(url: String, dest: File, progress: (Float) -> Unit) {
        http.newCall(Request.Builder().url(url).build()).execute().use { r ->
            if (!r.isSuccessful) throw IOException("Download del modello non riuscito (${r.code})")
            val body = r.body ?: throw IOException("Risposta vuota")
            val total = body.contentLength()
            val tmp = File(dest.path + ".part")
            body.byteStream().use { inp ->
                tmp.outputStream().use { out ->
                    val buf = ByteArray(1 shl 16); var done = 0L; var last = 0L
                    while (true) {
                        val k = inp.read(buf); if (k < 0) break
                        out.write(buf, 0, k); done += k
                        if (total > 0 && done - last > (1 shl 19)) { last = done; progress(done.toFloat() / total) }
                    }
                }
            }
            if (!tmp.renameTo(dest)) { dest.delete(); tmp.renameTo(dest) }
        }
    }
}
