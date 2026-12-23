package it.nik.foto3d.ui

import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.provider.MediaStore
import android.util.Base64
import android.webkit.JavascriptInterface
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.webkit.WebViewAssetLoader
import it.nik.foto3d.engine.Rete
import it.nik.foto3d.AppViewModel
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.URLEncoder

private const val HOST = "https://appassets.androidplatform.net"

/**
 * Visore 3D dentro l'app: la stessa pagina del visore (STL, 3MF anche enormi, OBJ, PLY, GLB, FBX…) con le
 * librerie incluse nell'APK, quindi offline. I file da aprire arrivano alla pagina da /condiviso/.
 */
@SuppressLint("SetJavaScriptEnabled")
@Composable
fun ViewerScreen(vm: AppViewModel) {
    val ctx = LocalContext.current
    val src = vm.viewerSource
    // «Apri file» dentro la pagina: selettore di Android
    val pending = remember { arrayOfNulls<ValueCallback<Array<Uri>>>(1) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        pending[0]?.onReceiveValue(uri?.let { arrayOf(it) })
        pending[0] = null
    }
    val url = remember(src?.token) {
        HOST + "/assets/visore.html" + (src?.let { "?condiviso=1&nome=" + URLEncoder.encode(it.name, "UTF-8") } ?: "")
    }
    AndroidView(
        modifier = Modifier.fillMaxSize(),
        factory = { c ->
            WebView(c).apply {
                // senza questo la pagina crede di essere alta quanto il suo contenuto: la vista 3D resta a 0 pixel
                layoutParams = android.view.ViewGroup.LayoutParams(
                    android.view.ViewGroup.LayoutParams.MATCH_PARENT, android.view.ViewGroup.LayoutParams.MATCH_PARENT)
                settings.javaScriptEnabled = true
                settings.domStorageEnabled = true
                settings.allowFileAccess = false
                val loader = WebViewAssetLoader.Builder()
                    .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(c))
                    .addPathHandler("/condiviso/") {
                        val s = vm.viewerSource ?: return@addPathHandler null
                        val input = runCatching {
                            s.file?.let { FileInputStream(it) } ?: s.uri?.let { ctx.contentResolver.openInputStream(it) }
                        }.getOrNull() ?: return@addPathHandler null
                        WebResourceResponse("application/octet-stream", null, input)
                    }
                    .build()
                webViewClient = object : WebViewClient() {
                    override fun shouldInterceptRequest(v: WebView, r: WebResourceRequest): WebResourceResponse? =
                        Rete.soloLocale(loader, r)
                }
                webChromeClient = object : WebChromeClient() {
                    override fun onShowFileChooser(v: WebView, cb: ValueCallback<Array<Uri>>, p: FileChooserParams): Boolean {
                        pending[0]?.onReceiveValue(null)
                        pending[0] = cb
                        picker.launch("*/*")  // i file 3D spesso non hanno un tipo riconosciuto: filtra la pagina
                        return true
                    }
                }
                addJavascriptInterface(ViewerBridge(c.applicationContext), "Foto3D")
                loadUrl(url)
            }
        },
        update = { w -> if (w.url != url) w.loadUrl(url) },
    )
}

/**
 * Ponte del visore: riceve a pezzi il «Video 360°» (salvato in Film/Foto3D) e i modelli scolpiti o convertiti
 * (Download/Foto3D/Scolpite, Download/Foto3D/Convertiti).
 * Gira sul thread del ponte JavaScript (non quello dell'interfaccia), quindi può scrivere su disco.
 */
private class ViewerBridge(private val ctx: Context) {
    private var tmp: File? = null
    private var out: FileOutputStream? = null

    @JavascriptInterface
    fun videoInizio() {
        out?.close(); tmp?.delete()
        tmp = File.createTempFile("video360", ".bin", ctx.cacheDir).also { out = FileOutputStream(it) }
    }

    @JavascriptInterface
    fun videoPezzo(b64: String) { out?.write(Base64.decode(b64, Base64.DEFAULT)) }

    /** Ritorna il messaggio da mostrare nella pagina. */
    @JavascriptInterface
    fun videoFine(nome: String, mime: String): String {
        out?.close(); out = null
        val f = tmp ?: return "Salvataggio non riuscito."
        tmp = null
        val safe = nome.replace(Regex("[\\\\/:*?\"<>|]+"), "-").ifBlank { "modello 360.mp4" }
        return try {
            val cv = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, safe)
                put(MediaStore.Video.Media.MIME_TYPE, mime.ifBlank { "video/mp4" })
                put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/Foto3D")
            }
            val uri = ctx.contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, cv)
                ?: return "Salvataggio non riuscito."
            ctx.contentResolver.openOutputStream(uri)?.use { o -> f.inputStream().use { it.copyTo(o) } }
            "Video salvato in Film/Foto3D: $safe"
        } catch (e: Throwable) {
            "Salvataggio non riuscito: ${e.message ?: e.javaClass.simpleName}"
        } finally { f.delete() }
    }

    // ---- modello scolpito (STL, PLY): stessa consegna a pezzi, va in Download/Foto3D/Scolpite
    private var fTmp: File? = null
    private var fOut: FileOutputStream? = null

    @JavascriptInterface
    fun fileInizio() {
        fOut?.close(); fTmp?.delete()
        fTmp = File.createTempFile("scolpito", ".bin", ctx.cacheDir).also { fOut = FileOutputStream(it) }
    }

    @JavascriptInterface
    fun filePezzo(b64: String) { fOut?.write(Base64.decode(b64, Base64.DEFAULT)) }

    @JavascriptInterface
    fun fileFine(nome: String, mime: String): String = fileFineIn(nome, mime, "Scolpite")

    /** Come fileFine, ma nella sottocartella scelta dalla pagina (solo quelle note: niente percorsi arbitrari). */
    @JavascriptInterface
    fun fileFineIn(nome: String, mime: String, cartella: String): String {
        fOut?.close(); fOut = null
        val f = fTmp ?: return "Salvataggio non riuscito."
        fTmp = null
        val dir = cartella.takeIf { it in CARTELLE } ?: "Scolpite"
        val safe = nome.replace(Regex("[\\\\/:*?\"<>|]+"), "-").ifBlank { "modello.stl" }
        return try {
            val cv = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, safe)
                put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                put(MediaStore.Downloads.RELATIVE_PATH, "Download/Foto3D/$dir")
            }
            val uri = ctx.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv)
                ?: return "Salvataggio non riuscito."
            ctx.contentResolver.openOutputStream(uri)?.use { o -> f.inputStream().use { it.copyTo(o) } }
            "Salvato in Download/Foto3D/$dir: $safe"
        } catch (e: Throwable) {
            "Salvataggio non riuscito: ${e.message ?: e.javaClass.simpleName}"
        } finally { f.delete() }
    }

    private companion object {
        val CARTELLE = setOf("Scolpite", "Convertiti", "Modificati")
    }
}
