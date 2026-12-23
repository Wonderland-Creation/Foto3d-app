package it.nik.foto3d.banco

import android.content.ContentProvider
import android.content.ContentValues
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Binder
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.os.Process
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileNotFoundException

/**
 * La porta del Banco per le altre app di Nik (oggi: ALIAJ Kreshnik AI). Si usa con ContentResolver.call():
 *
 *  stato    → versione
 *  esegui   → extras: testo (un comando per riga), doc (id del disegno, facoltativo), nuovo, nome
 *  esporta  → extras: doc, formati («step,stl,pdf…»)
 *  importa  → extras: nome, file (ParcelFileDescriptor), doc, nuovo
 *
 * La risposta è un Bundle con «json», oppure «errore» con il motivo in italiano. Immagine e file esportati non
 * viaggiano nel Bundle (limite di circa 1 MB): nel json c'è «percorso», da aprire con content://it.nik.foto3d.banco/percorso.
 *
 * Entra solo chi ha il nome E la firma giusti: il nome da solo lo può copiare chiunque.
 */
class BancoProvider : ContentProvider() {
    companion object {
        const val VERSIONE = 1
        private const val MAX_IMPORT = 60 * 1024 * 1024
        private const val TIENI_MS = 60 * 60_000L
        /** pacchetto → SHA-256 del certificato con cui è firmato */
        private val AMICI = mapOf(
            "ai.kreshnik.aliaj" to "203ED0DBBB9C91B9C341356E085310955FF999696F13DD6389BD6E7D5E1142DF",
        )

        fun mime(nome: String) = when (nome.substringAfterLast('.').lowercase()) {
            "svg" -> "image/svg+xml"
            "stl" -> "model/stl"
            "obj" -> "model/obj"
            "step", "stp" -> "model/step"
            "dxf" -> "image/vnd.dxf"
            "pdf" -> "application/pdf"
            "json" -> "application/json"
            "png" -> "image/png"
            else -> "text/plain"  // .nc (G-code)
        }

        fun nomePulito(n: String) = n.replace(Regex("[\\\\/:*?\"<>|\\p{Cntrl}]+"), "-").trim().trim('.').take(80).ifBlank { "disegno" }
    }

    private val radice: File get() = File(context!!.cacheDir, "banco")

    override fun onCreate() = true

    private fun controlla() {
        if (Binder.getCallingUid() == Process.myUid()) return
        val p = callingPackage
        val firma = p?.let { AMICI[it] }?.chunked(2)?.map { it.toInt(16).toByte() }?.toByteArray()
        if (p == null || firma == null || !context!!.packageManager.hasSigningCertificate(p, firma, PackageManager.CERT_INPUT_SHA256))
            throw SecurityException("Il Banco di Foto3D è riservato ad ALIAJ Kreshnik AI.")
    }

    override fun call(method: String, arg: String?, extras: Bundle?): Bundle {
        controlla()
        val x = extras ?: Bundle()
        return try {
            val r = when (method) {
                "stato" -> JSONObject().put("versione", VERSIONE)
                "esegui" -> disegna("esegui", opzioni(x).put("testo", x.getString("testo").orEmpty()))
                "importa" -> disegna("importa", opzioni(x).put("testo", leggi(x)))
                "esporta" -> esporta(opzioni(x).put("formati", x.getString("formati").orEmpty()))
                else -> throw BancoException("richiesta sconosciuta: $method")
            }
            Bundle().apply { putString("json", r.toString()) }
        } catch (e: Exception) {
            Bundle().apply { putString("errore", e.message ?: e.javaClass.simpleName) }
        }
    }

    private fun opzioni(x: Bundle) = JSONObject().apply {
        x.getString("doc")?.takeIf { it.isNotBlank() }?.let { put("doc", it) }
        x.getString("nome")?.takeIf { it.isNotBlank() }?.let { put("nome", it) }
        put("nuovo", x.getBoolean("nuovo", false))
    }

    @Suppress("DEPRECATION")
    private fun leggi(x: Bundle): String {
        x.classLoader = ParcelFileDescriptor::class.java.classLoader
        val fd = x.getParcelable<ParcelFileDescriptor>("file") ?: throw BancoException("manca il file da importare")
        return ParcelFileDescriptor.AutoCloseInputStream(fd).use { s ->
            if (fd.statSize > MAX_IMPORT) throw BancoException("file troppo grande: il limite è ${MAX_IMPORT / 1048576} MB")
            String(s.readBytes(), Charsets.UTF_8)
        }
    }

    private fun chiedi(metodo: String, o: JSONObject): JSONObject {
        val r = JSONObject(BancoMotore.chiama(context!!, metodo, o))
        r.optString("errore").takeIf { it.isNotBlank() }?.let { throw BancoException(it) }
        return r
    }

    /** esegui / importa: l'anteprima PNG diventa un file. */
    private fun disegna(metodo: String, o: JSONObject): JSONObject {
        val r = chiedi(metodo, o)
        val png = r.optString("immagine")
        r.remove("immagine")
        if (png.length > 100) r.put("immagine", salva(cartella(), "anteprima.png", Base64.decode(png, Base64.DEFAULT)))
        return r
    }

    private fun esporta(o: JSONObject): JSONObject {
        val r = chiedi("esporta", o)
        val file = r.optJSONArray("file") ?: JSONArray()
        val dir = cartella()
        val out = JSONArray()
        for (i in 0 until file.length()) {
            val f = file.getJSONObject(i)
            val dati = f.optString("testo").toByteArray(Charsets.UTF_8)
            val nome = nomePulito(f.optString("nome"))
            out.put(JSONObject().put("nome", nome).put("mime", mime(nome)).put("byte", dati.size).put("percorso", salva(dir, nome, dati)))
        }
        return r.put("file", out)
    }

    private fun cartella(): File {
        val ora = System.currentTimeMillis()
        radice.listFiles()?.forEach { if (ora - it.lastModified() > TIENI_MS) it.deleteRecursively() }
        return File(radice, "%x-%x".format(ora, (0..0xffffff).random())).apply { mkdirs() }
    }

    private fun salva(dir: File, nome: String, dati: ByteArray): String {
        File(dir, nome).writeBytes(dati)
        return "${dir.name}/$nome"
    }

    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        controlla()
        if (mode != "r") throw SecurityException("sola lettura")
        val base = radice.canonicalFile
        val f = File(base, uri.pathSegments.joinToString("/")).canonicalFile
        if (!f.path.startsWith(base.path + File.separator) || !f.isFile) throw FileNotFoundException(uri.toString())
        return ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY)
    }

    override fun getType(uri: Uri): String = mime(uri.lastPathSegment.orEmpty())
    override fun query(u: Uri, p: Array<out String>?, s: String?, a: Array<out String>?, o: String?) = null
    override fun insert(u: Uri, v: ContentValues?): Uri? = null
    override fun delete(u: Uri, s: String?, a: Array<out String>?) = 0
    override fun update(u: Uri, v: ContentValues?, s: String?, a: Array<out String>?) = 0
}
