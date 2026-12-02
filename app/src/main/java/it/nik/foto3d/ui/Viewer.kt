package it.nik.foto3d.ui

import android.annotation.SuppressLint
import android.net.Uri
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
import it.nik.foto3d.AppViewModel
import java.io.FileInputStream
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
                        loader.shouldInterceptRequest(r.url)
                }
                webChromeClient = object : WebChromeClient() {
                    override fun onShowFileChooser(v: WebView, cb: ValueCallback<Array<Uri>>, p: FileChooserParams): Boolean {
                        pending[0]?.onReceiveValue(null)
                        pending[0] = cb
                        picker.launch("*/*")  // i file 3D spesso non hanno un tipo riconosciuto: filtra la pagina
                        return true
                    }
                }
                loadUrl(url)
            }
        },
        update = { w -> if (w.url != url) w.loadUrl(url) },
    )
}
