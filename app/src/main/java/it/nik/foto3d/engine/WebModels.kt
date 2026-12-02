package it.nik.foto3d.engine

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import it.nik.foto3d.mesh.Mesh
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

/**
 * Modelli dalla rete, quando la libreria non basta:
 *  1. cosa c'è nella foto: etichette di ML Kit (offline, in inglese, come vogliono i siti)
 *  2. ricerca su Sketchfab (modelli scaricabili, licenze Creative Commons) e Thingiverse (file da stampare)
 *  3. ordine per somiglianza: impronta TripoSG della foto contro quella dell'anteprima di ogni risultato
 *  4. download del modello scelto → mesh (glTF/GLB per Sketchfab, STL/OBJ/3MF per Thingiverse)
 * Sketchfab cerca senza chiave ma per scaricare vuole il «token API» del tuo account (gratis);
 * Thingiverse vuole un «App token» (gratis, da thingiverse.com/developers).
 */
class WebModels(private val cacheDir: File) {
    data class Hit(val source: String, val id: String, val name: String, val author: String, val license: String,
                   val page: String, val thumbUrl: String?, var thumb: File? = null, var score: Float? = null)

    private val http = OkHttpClient.Builder().connectTimeout(15, TimeUnit.SECONDS).readTimeout(2, TimeUnit.MINUTES)
        .followRedirects(true).build()

    /** Alcuni filtri (Cloudflare, DNS privato, VPN) rispondono «200» ma vuoto agli User-Agent sconosciuti: si presenta da browser. */
    private val browserUa = "Mozilla/5.0 (Linux; Android 15) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36 Foto3D"

    /** GET che deve restituire JSON: corpo vuoto o HTML = errore chiaro (con codice e tipo), un secondo tentativo dopo una pausa. */
    private fun getJson(url: String, auth: String? = null): String {
        var last: IOException? = null
        repeat(2) { attempt ->
            if (attempt > 0) Thread.sleep(1500)
            val (code, type, body) = getRaw(url, auth, json = true)
            val txt = String(body).trim().removePrefix("\uFEFF")
            if (txt.startsWith("{") || txt.startsWith("[")) return txt
            val host = Request.Builder().url(url).build().url.host
            last = IOException(when {
                txt.isEmpty() -> "$host ha risposto vuoto (HTTP $code): di solito un blocco di rete (DNS privato/ad-block, VPN, Wi-Fi con filtro) — riprova con i dati mobili"
                txt.startsWith("<") -> "$host ha risposto con una pagina web invece dei dati (HTTP $code, $type): probabile verifica anti-bot o portale del Wi-Fi"
                else -> "$host ha risposto in un formato inatteso (HTTP $code, $type): ${txt.take(80)}"
            })
        }
        throw last!!
    }

    private fun get(url: String, auth: String? = null): ByteArray = getRaw(url, auth, json = false).third

    private fun getRaw(url: String, auth: String? = null, json: Boolean): Triple<Int, String, ByteArray> {
        val rb = Request.Builder().url(url).header("User-Agent", browserUa)
        if (json) rb.header("Accept", "application/json")
        auth?.let { rb.header("Authorization", it) }
        val call = try { http.newCall(rb.build()).execute() } catch (e: java.net.UnknownHostException) {
            throw IOException("nessuna connessione a ${Request.Builder().url(url).build().url.host} (internet o DNS del telefono)")
        } catch (e: java.net.SocketTimeoutException) {
            throw IOException("il server non risponde (rete lenta): riprova")
        } catch (e: javax.net.ssl.SSLException) {
            throw IOException("connessione sicura rifiutata (${e.message}): controlla data e ora del telefono, VPN o DNS privato")
        }
        call.use { r ->
            val body = r.body?.bytes() ?: ByteArray(0)
            if (!r.isSuccessful) {
                val msg = runCatching { JSONObject(String(body)).let { it.optString("detail").ifBlank { it.optString("error") } } }.getOrNull()
                throw IOException(when (r.code) {
                    401 -> "token non valido (401): ricopialo da sketchfab.com/settings/password, solo la stringa senza spazi"
                    403 -> "accesso negato (403): il modello non si può scaricare con questo account, o il token è sbagliato"
                    404 -> "non trovato (404): il modello è stato tolto o non è più scaricabile"
                    429 -> "troppe richieste, riprova fra un minuto"
                    else -> msg?.ifBlank { null } ?: "errore ${r.code}"
                })
            }
            return Triple(r.code, r.header("Content-Type").orEmpty().substringBefore(';'), body)
        }
    }

    // ------------------------------------------------------------------ 1. cosa c'è nella foto
    fun labels(photo: Bitmap): List<String> {
        val lab = ImageLabeling.getClient(ImageLabelerOptions.Builder().setConfidenceThreshold(0.45f).build())
        return try {
            val res = Tasks.await(lab.process(InputImage.fromBitmap(photo, 0)), 30, TimeUnit.SECONDS)
            // etichette troppo generiche non servono per cercare un oggetto
            val generic = setOf("Room", "Wood", "Pattern", "Material", "Font", "Event", "Fun", "Smile", "Sky", "Darkness",
                "Metal", "Plastic", "Paper", "Textile", "Leisure", "Interior design", "Art", "Hand", "Nail", "Table", "Floor")
            val all = res.sortedByDescending { it.confidence }.map { it.text }
            // ML Kit su un ritratto dice «Selfie», «Beard», «Eyelash»…: su Sketchfab danno risultati a caso
            val faceWords = setOf("Selfie", "Smile", "Beard", "Moustache", "Eyelash", "Skin", "Hair", "Ear", "Mouth", "Lip",
                "Forehead", "Chin", "Nose", "Eyebrow", "Face", "Person", "Head", "Cheek", "Jaw")
            if (all.take(3).any { it in faceWords })
                return listOf("human head bust", "head sculpture", "portrait bust")
            all.filter { it !in generic }.distinct().take(4)
        } finally { lab.close() }
    }

    /** Etichette grezze di ML Kit (offline) con la confidenza, senza filtri: servono a decidere il dominio. */
    fun rawLabels(photo: Bitmap): List<Pair<String, Float>> {
        val lab = ImageLabeling.getClient(ImageLabelerOptions.Builder().setConfidenceThreshold(0.4f).build())
        return try {
            Tasks.await(lab.process(InputImage.fromBitmap(photo, 0)), 30, TimeUnit.SECONDS)
                .sortedByDescending { it.confidence }.map { it.text to it.confidence }
        } finally { lab.close() }
    }

    // ------------------------------------------------------------------ 2. ricerca
    fun sketchfab(q: String, count: Int = 12): List<Hit> {
        val url = "https://api.sketchfab.com/v3/search?type=models&downloadable=true&count=$count&q=" + URLEncoder.encode(q, "UTF-8")
        val res = JSONObject(getJson(url)).optJSONArray("results") ?: JSONArray()
        return (0 until res.length()).map { res.getJSONObject(it) }.map { m ->
            val imgs = m.optJSONObject("thumbnails")?.optJSONArray("images")
            val thumb = imgs?.let { a -> (0 until a.length()).map { a.getJSONObject(it) }
                .filter { it.optInt("width") >= 200 }.minByOrNull { it.optInt("width") }?.optString("url") }
            val lic = m.optJSONObject("license")?.let { it.optString("label").ifBlank { it.optString("slug") } } ?: m.optString("license")
            Hit("Sketchfab", m.getString("uid"), m.optString("name"), m.optJSONObject("user")?.optString("displayName").orEmpty(),
                lic, m.optString("viewerUrl"), thumb)
        }
    }

    fun thingiverse(q: String, token: String, count: Int = 12): List<Hit> {
        val url = "https://api.thingiverse.com/search/" + URLEncoder.encode(q, "UTF-8").replace("+", "%20") +
            "?type=things&per_page=$count&access_token=" + URLEncoder.encode(token, "UTF-8")
        val txt = getJson(url)
        val arr = if (txt.trimStart().startsWith("[")) JSONArray(txt) else JSONObject(txt).optJSONArray("hits") ?: JSONArray()
        return (0 until arr.length()).map { arr.getJSONObject(it) }.map { t ->
            Hit("Thingiverse", t.get("id").toString(), t.optString("name"), t.optJSONObject("creator")?.optString("name").orEmpty(),
                t.optString("license"), t.optString("public_url"), t.optString("thumbnail").ifBlank { t.optString("preview_image") }.ifBlank { null })
        }
    }

    // ------------------------------------------------------------------ 3. somiglianza dalle anteprime
    /** Scarica le anteprime; se c'è l'impronta della foto, ordina per somiglianza di contenuto. */
    fun rank(hits: List<Hit>, qDino: FloatArray?, sg: TripoSgEngine?): List<Hit> {
        val dir = File(cacheDir, "rete").apply { mkdirs() }
        val pxs = ArrayList<Pair<Hit, FloatArray>>()
        for (h in hits) {
            val u = h.thumbUrl ?: continue
            runCatching {
                val f = File(dir, "${h.source}_${h.id}.jpg".replace(Regex("[^A-Za-z0-9_.-]"), "_"))
                if (!f.exists()) f.writeBytes(get(u))
                h.thumb = f
                if (qDino != null && sg != null && sg.ready) pxs.add(h to sg.pixels(squareWhite(BitmapFactory.decodeFile(f.path)), 256))
            }
        }
        if (qDino != null && sg != null && pxs.isNotEmpty()) runCatching {
            val emb = sg.embeddings(pxs.map { it.second })
            pxs.forEachIndexed { i, (h, _) -> var s = 0f; for (k in qDino.indices) s += qDino[k] * emb[i][k]; h.score = s }
        }
        return hits.sortedByDescending { it.score ?: -1f }
    }

    /** Anteprima → quadrato 256 RGB 0..1 (il soggetto delle anteprime è già centrato). */
    private fun squareWhite(b: Bitmap): FloatArray {
        val side = minOf(b.width, b.height)
        val c = Bitmap.createBitmap(b, (b.width - side) / 2, (b.height - side) / 2, side, side)
        val s = Bitmap.createScaledBitmap(c, 256, 256, true)
        val px = IntArray(256 * 256); s.getPixels(px, 0, 256, 0, 0, 256, 256)
        return FloatArray(256 * 256 * 3) { i -> val p = px[i / 3]; ((p shr (16 - 8 * (i % 3))) and 255) / 255f }
    }

    // ------------------------------------------------------------------ 4. download
    fun download(h: Hit, sketchfabToken: String, thingiverseToken: String, progress: (String) -> Unit): Mesh = when (h.source) {
        "Sketchfab" -> {
            if (sketchfabToken.isBlank()) throw IOException("per scaricare da Sketchfab serve il tuo token API (Opzioni della libreria)")
            progress("Chiedo il file a Sketchfab…")
            val tok = sketchfabToken.trim().removePrefix("Token").removePrefix("token").trim().trim('"')
            val d = JSONObject(getJson("https://api.sketchfab.com/v3/models/${h.id}/download", "Token $tok"))
            // il .glb ha le texture non compresse ed è spesso 5-10 volte lo zip glTF: si prende il più piccolo
            val arch = listOfNotNull(d.optJSONObject("gltf"), d.optJSONObject("glb")).filter { it.has("url") }
                .minByOrNull { it.optLong("size", Long.MAX_VALUE) } ?: throw IOException("modello senza file glTF")
            val size = arch.optLong("size")
            if (size > 150_000_000L) throw IOException("file troppo grande per il telefono (${size / 1_000_000} MB): scegli un altro risultato")
            progress("Scarico il modello (${if (size > 0) "${size / 1_000_000} MB" else "…"})…")
            val bytes = get(arch.getString("url"))
            progress("Leggo il modello…")
            Gltf.read(bytes, ::decode)
        }
        "Thingiverse" -> {
            if (thingiverseToken.isBlank()) throw IOException("per Thingiverse serve il tuo App token (Opzioni della libreria)")
            progress("Elenco dei file…")
            val tok = URLEncoder.encode(thingiverseToken.trim(), "UTF-8")
            val files = JSONArray(getJson("https://api.thingiverse.com/things/${h.id}/files?access_token=$tok"))
            val list = (0 until files.length()).map { files.getJSONObject(it) }
                .filter { f -> f.optString("name").lowercase().let { it.endsWith(".stl") || it.endsWith(".obj") || it.endsWith(".3mf") } }
            // il file più grande è di solito il pezzo principale
            val f = list.maxByOrNull { it.optLong("size") } ?: throw IOException("nessun file STL/OBJ/3MF in questo progetto")
            progress("Scarico ${f.optString("name")}…")
            val url = f.optString("download_url").let { if (it.contains("?")) "$it&access_token=$tok" else "$it?access_token=$tok" }
            Library.import(f.optString("name"), get(url).inputStream())
        }
        else -> throw IOException("fonte sconosciuta")
    }

    private fun decode(b: ByteArray): Triple<Int, Int, IntArray>? {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(b, 0, b.size, o)
        var s = 1; while (maxOf(o.outWidth, o.outHeight) / s > 1024) s *= 2  // i colori ai vertici non servono 8K
        val bmp = BitmapFactory.decodeByteArray(b, 0, b.size, BitmapFactory.Options().apply { inSampleSize = s }) ?: return null
        val px = IntArray(bmp.width * bmp.height); bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        return Triple(bmp.width, bmp.height, px)
    }
}
