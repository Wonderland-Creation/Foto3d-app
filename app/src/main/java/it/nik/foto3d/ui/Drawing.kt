package it.nik.foto3d.ui

import android.annotation.SuppressLint
import android.content.Intent
import android.net.Uri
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
import androidx.core.content.FileProvider
import androidx.webkit.WebViewAssetLoader
import it.nik.foto3d.AppViewModel
import java.io.File

private const val HOST = "https://appassets.androidplatform.net"

/**
 * Banco 2D: disegno tecnico in millimetri (assets/banco2d.html, offline). Dalla pagina:
 * - layer, quote e direzione da tastierino, più disegni salvati (memoria locale della WebView);
 * - spazio 3D stile Fusion con motore CAD OpenCascade (assets/lib/replicad, preparato in fase di build
 *   da tools/prepara_lib_banco.sh): cronologia, schizzo su faccia, fori, raccordi, smussi, guscio;
 * - «Apri nel visore 3D» apre il pezzo nel visore dell'app;
 * - SVG, DXF, STEP, STL, OBJ, G-code e progetto .json si condividono (Drive, Telegram, file manager…).
 */
@SuppressLint("SetJavaScriptEnabled", "JavascriptInterface")
@Composable
fun DrawingScreen(vm: AppViewModel) {
    val pending = remember { arrayOfNulls<ValueCallback<Array<Uri>>>(1) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        pending[0]?.onReceiveValue(uri?.let { arrayOf(it) })
        pending[0] = null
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
                    .build()
                webViewClient = object : WebViewClient() {
                    override fun shouldInterceptRequest(v: WebView, r: WebResourceRequest): WebResourceResponse? =
                        loader.shouldInterceptRequest(r.url)
                }
                webChromeClient = object : WebChromeClient() {
                    override fun onShowFileChooser(v: WebView, cb: ValueCallback<Array<Uri>>, p: FileChooserParams): Boolean {
                        pending[0]?.onReceiveValue(null)
                        pending[0] = cb
                        picker.launch("*/*")  // «Apri .json»: il tipo dei file .json non è sempre riconosciuto
                        return true
                    }
                }
                addJavascriptInterface(DrawingBridge(vm, this), "Foto3D")
                loadUrl("$HOST/assets/banco2d.html")
            }
        },
    )
}

/** Metodi chiamati dalla pagina (thread del ponte JavaScript: tutto ciò che tocca l'interfaccia passa da post). */
private class DrawingBridge(private val vm: AppViewModel, private val view: WebView) {
    private fun file(name: String, data: String): File {
        val safe = name.replace(Regex("[\\\\/:*?\"<>|]+"), "-").ifBlank { "disegno" }
        val dir = File(vm.cacheDir(), "condivisi").apply { mkdirs() }
        return File(dir, safe).also { it.writeText(data) }
    }

    private fun mime(name: String) = when (name.substringAfterLast('.').lowercase()) {
        "svg" -> "image/svg+xml"
        "stl" -> "model/stl"
        "obj" -> "model/obj"
        "step", "stp" -> "model/step"
        "dxf" -> "image/vnd.dxf"
        "json" -> "application/json"
        else -> "text/plain"  // .nc (G-code)
    }

    @JavascriptInterface
    fun share(name: String, data: String) {
        val f = file(name, data)
        view.post {
            val ctx = view.context
            val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", f)
            ctx.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                type = mime(f.name); putExtra(Intent.EXTRA_STREAM, uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }, "Invia ${f.name} a…"))
        }
    }

    @JavascriptInterface
    fun open3d(name: String, stl: String) {
        val f = file(name, stl)
        view.post { vm.openViewerFile(f, f.name) }
    }
}
