package it.nik.foto3d.ui

import android.annotation.SuppressLint
import android.net.Uri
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
 * Componi: il modello scelto più oggetti aggiunti (cappello, borsa, ali, forme, altri modelli o file 3D),
 * messi al loro posto da soli. La pagina (assets/componi.html) lavora offline con three.js e alla fine
 * consegna all'app un'unica mesh, che diventa un nuovo modello nello Storico.
 */
@SuppressLint("SetJavaScriptEnabled", "JavascriptInterface")
@Composable
fun ComposeScreen(vm: AppViewModel, baseId: String) {
    val pending = remember { arrayOfNulls<ValueCallback<Array<Uri>>>(1) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        pending[0]?.onReceiveValue(uri?.let { arrayOf(it) })
        pending[0] = null
    }
    val name = vm.jobs[baseId]?.name ?: "modello"
    val url = remember(baseId) {
        "$HOST/assets/componi.html?base=" + URLEncoder.encode(baseId, "UTF-8") + "&nome=" + URLEncoder.encode(name, "UTF-8")
    }
    AndroidView(
        modifier = Modifier.fillMaxSize(),
        factory = { c ->
            WebView(c).apply {
                layoutParams = android.view.ViewGroup.LayoutParams(
                    android.view.ViewGroup.LayoutParams.MATCH_PARENT, android.view.ViewGroup.LayoutParams.MATCH_PARENT)
                settings.javaScriptEnabled = true
                settings.domStorageEnabled = true
                settings.allowFileAccess = false
                val loader = WebViewAssetLoader.Builder()
                    .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(c))
                    .addPathHandler("/lavoro/") { path ->
                        // /lavoro/<id>.bin → anteprima (posizioni, triangoli, colori) di un modello dell'app
                        val id = path.removeSuffix(".bin").filter { it.isLetterOrDigit() }
                        // «lib…» = pezzo della libreria
                        val f = if (id.startsWith("lib")) vm.library.model(id.removePrefix("lib")) else vm.store.file(id, "preview.bin")
                        if (!f.exists()) null else WebResourceResponse("application/octet-stream", null, FileInputStream(f))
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
                        picker.launch("*/*")
                        return true
                    }
                }
                addJavascriptInterface(Bridge(vm), "Foto3D")
                loadUrl(url)
            }
        },
    )
}

/** Metodi chiamati dalla pagina (thread del ponte JavaScript, non quello dell'interfaccia). */
private class Bridge(private val vm: AppViewModel) {
    private var tmp: File? = null
    private var out: FileOutputStream? = null

    @JavascriptInterface
    fun lavori(): String = vm.composableJobsJson()

    @JavascriptInterface
    fun salvaInizio() {
        out?.close()
        tmp = File.createTempFile("componi", ".bin", vm.cacheDir()).also { out = FileOutputStream(it) }
    }

    @JavascriptInterface
    fun salvaPezzo(b64: String) { out?.write(Base64.decode(b64, Base64.DEFAULT)) }

    /** Ritorna l'id del nuovo modello, o stringa vuota se non è andata. */
    @JavascriptInterface
    fun salvaFine(nome: String): String {
        out?.close(); out = null
        val f = tmp ?: return ""
        tmp = null
        return try { vm.saveComposition(nome, f) } catch (e: Throwable) { "" } finally { f.delete() }
    }

    @JavascriptInterface
    fun apri(id: String) = vm.openDetailLater(id)

    /** Mini generatore 3D da testo: stringa vuota = pronto, altrimenti cosa manca. */
    @JavascriptInterface
    fun testo3dMancante(): String = vm.textTo3dMissing()

    @JavascriptInterface
    fun creaDaTesto(testo: String): String = vm.textTo3d(testo)

    @JavascriptInterface
    fun stato(id: String): String = vm.jobStateJson(id)

    @JavascriptInterface
    fun apriImmagini() = vm.openImagesLater()
}
