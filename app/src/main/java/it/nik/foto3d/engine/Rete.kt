package it.nik.foto3d.engine

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import androidx.webkit.WebViewAssetLoader
import java.io.ByteArrayInputStream
import java.io.IOException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Proxy
import java.net.ProxySelector
import java.net.SocketAddress
import java.net.URI

/** Regole di rete dell'app: lavora offline e non manda statistiche a nessuno. */
object Rete {
    @Volatile private var cm: ConnectivityManager? = null

    fun init(ctx: Context) {
        cm = ctx.getSystemService(ConnectivityManager::class.java)
        sbarra()
    }

    /** Raccoglitori di statistiche dentro le librerie (gli stessi di res/xml/rete.xml, che è la seconda sicura). */
    private val fermati = listOf("events.data.microsoft.com", "firebaselogging.googleapis.com", "firebaselogging-pa.googleapis.com",
        "firebaseinstallations.googleapis.com", "firebaseremoteconfig.googleapis.com", "mobilemlaccelerationcompatibility.googleapis.com")

    /**
     * Le richieste verso i raccoglitori si mandano a una porta chiusa del telefono stesso: falliscono subito, come senza
     * rete, e fuori non esce neanche un pacchetto. Tutto il resto (modelli, Mac, PC) passa come sempre.
     */
    private fun sbarra() {
        val solito = ProxySelector.getDefault()
        val chiusa = listOf(Proxy(Proxy.Type.HTTP, InetSocketAddress(InetAddress.getLoopbackAddress(), 9)))
        ProxySelector.setDefault(object : ProxySelector() {
            override fun select(uri: URI?): List<Proxy> {
                val h = uri?.host
                if (h != null && fermati.any { h == it || h.endsWith(".$it") }) return chiusa
                return solito?.select(uri) ?: listOf(Proxy.NO_PROXY)
            }
            override fun connectFailed(uri: URI?, sa: SocketAddress?, e: IOException?) { solito?.connectFailed(uri, sa, e) }
        })
    }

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
