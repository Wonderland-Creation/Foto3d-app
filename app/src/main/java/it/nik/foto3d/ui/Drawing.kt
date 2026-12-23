package it.nik.foto3d.ui

import android.annotation.SuppressLint
import android.content.Intent
import android.net.Uri
import android.webkit.JavascriptInterface
import android.webkit.RenderProcessGoneDetail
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
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.FileProvider
import androidx.webkit.WebViewAssetLoader
import it.nik.foto3d.engine.Rete
import it.nik.foto3d.AppViewModel
import it.nik.foto3d.banco.BancoProvider
import org.json.JSONObject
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
    var giro by remember { mutableIntStateOf(0) }  // la pagina si ricrea se Android la chiude per memoria
    var web by remember { mutableStateOf<WebView?>(null) }  // la pagina, quando ha finito di caricarsi
    LaunchedEffect(web, vm.bancoDoc, vm.bancoFile) {
        val w = web ?: return@LaunchedEffect
        vm.bancoDoc?.let { id -> vm.bancoDoc = null; w.evaluateJavascript("window.Banco&&Banco.apri(${JSONObject.quote(id)})", null) }
        if (vm.bancoFile != null) w.evaluateJavascript(
            "window.Banco&&Banco.importa(JSON.parse(Foto3D.daAprire())).then(r=>{r=JSON.parse(r);if(r.errore)throw r.errore;Banco.apri(r.id);}).catch(e=>Foto3D.avviso(String(e&&e.message||e)))", null)
    }
    key(giro) { AndroidView(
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
                        Rete.soloLocale(loader, r)
                    override fun onPageFinished(v: WebView, url: String) { web = v }
                    override fun onRenderProcessGone(v: WebView, d: RenderProcessGoneDetail): Boolean {
                        web = null; giro++  // i disegni sono salvati: si riparte da lì invece di chiudere l'app
                        return true
                    }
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
        onRelease = { if (web === it) web = null; it.destroy() },
    ) }
}

/** Metodi chiamati dalla pagina (thread del ponte JavaScript: tutto ciò che tocca l'interfaccia passa da post). */
private class DrawingBridge(private val vm: AppViewModel, private val view: WebView) {
    @JavascriptInterface
    fun daAprire(): String = (vm.bancoFile ?: "{}").also { vm.bancoFile = null }

    @JavascriptInterface
    fun avviso(testo: String) { view.post { android.widget.Toast.makeText(view.context, testo, android.widget.Toast.LENGTH_LONG).show() } }

    private fun file(name: String, data: String): File {
        val safe = name.replace(Regex("[\\\\/:*?\"<>|]+"), "-").ifBlank { "disegno" }
        val dir = File(vm.cacheDir(), "condivisi").apply { mkdirs() }
        return File(dir, safe).also { it.writeText(data) }
    }

    @JavascriptInterface
    fun share(name: String, data: String) {
        val f = file(name, data)
        view.post {
            val ctx = view.context
            val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", f)
            ctx.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                type = BancoProvider.mime(f.name); putExtra(Intent.EXTRA_STREAM, uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }, "Invia ${f.name} a…"))
        }
    }

    @JavascriptInterface
    fun open3d(name: String, stl: String) {
        val f = file(name, stl)
        view.post { vm.openViewerFile(f, f.name) }
    }
}
