package it.nik.foto3d.engine

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import androidx.webkit.WebViewAssetLoader
import java.io.ByteArrayInputStream

/** Regole di rete dell'app: lavora offline e non manda statistiche a nessuno. */
object Rete {
    @Volatile private var cm: ConnectivityManager? = null

    fun init(ctx: Context) { cm = ctx.getSystemService(ConnectivityManager::class.java) }

    /** C'è internet che risponde davvero (non solo un Wi-Fi collegato). Nel dubbio no: chi chiama usa il ripiego offline. */
    val online: Boolean get() = runCatching {
        cm?.let { it.getNetworkCapabilities(it.activeNetwork) }?.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED) == true
    }.getOrDefault(false)

    /**
     * Spegne le statistiche di ONNX Runtime (dalla 1.29 accese di serie anche su Android, verso Microsoft).
     * Va chiamata prima che si carichi la libreria: in Application.attachBaseContext.
     */
    fun spegniStatistiche() { runCatching { android.system.Os.setenv("ORT_DISABLE_TELEMETRY", "1", true) } }

    /**
     * Pagine dentro l'app (visore, Banco, Componi): solo file dell'app. Una richiesta verso internet (caratteri di
     * Google, CDN) riceve subito «non trovato», così la pagina si apre alla stessa velocità con e senza rete.
     */
    fun soloLocale(loader: WebViewAssetLoader, r: WebResourceRequest): WebResourceResponse? =
        loader.shouldInterceptRequest(r.url) ?: when (r.url.scheme) {
            "http", "https" -> WebResourceResponse("text/plain", "utf-8", 404, "Offline", emptyMap(), ByteArrayInputStream(ByteArray(0)))
            else -> null
        }
}
