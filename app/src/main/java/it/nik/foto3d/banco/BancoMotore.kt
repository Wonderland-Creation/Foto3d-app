package it.nik.foto3d.banco

import android.annotation.SuppressLint
import android.content.Context
import android.os.Handler
import android.os.Looper
import android.webkit.JavascriptInterface
import android.webkit.RenderProcessGoneDetail
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.webkit.WebViewAssetLoader
import it.nik.foto3d.engine.Rete
import org.json.JSONObject
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.locks.ReentrantLock

class BancoException(message: String) : Exception(message)

/**
 * Il Banco senza schermo: la stessa pagina (assets/banco2d.html) in una WebView che non si vede, comandata con
 * window.Banco.esegui / esporta / importa. Indirizzo uguale a quello del Banco visibile, quindi i disegni sono gli
 * stessi: quello che ALIAJ disegna si ritrova in «Disegni» e viceversa.
 * Una richiesta per volta; dopo [SPEGNI_DOPO_MS] senza richieste la WebView si chiude e libera la memoria.
 */
object BancoMotore {
    private const val PAGINA = "https://appassets.androidplatform.net/assets/banco2d.html"
    private const val SPEGNI_DOPO_MS = 3 * 60_000L
    private val METODI = setOf("esegui", "esporta", "importa")

    private class Attesa(val id: Int, val opzioni: String) {
        val finita = CountDownLatch(1)
        @Volatile var testo: String? = null
        @Volatile var errore: String? = null
        fun chiudi(t: String?, e: String?) { testo = t; errore = e; finita.countDown() }
    }

    private val main = Handler(Looper.getMainLooper())
    private val turno = ReentrantLock()
    private val numeri = AtomicInteger()
    @Volatile private var attesa: Attesa? = null

    // solo dal thread principale
    private var web: WebView? = null
    private var pronta = false
    private var daLanciare: String? = null
    private val spegni = Runnable { chiudi() }

    /** Chiama window.Banco.[metodo] e aspetta la risposta (testo JSON). Mai dal thread principale. */
    fun chiama(ctx: Context, metodo: String, opzioni: JSONObject, secondi: Long = 180): String {
        require(metodo in METODI) { "metodo sconosciuto: $metodo" }
        check(Looper.myLooper() != Looper.getMainLooper()) { "BancoMotore non va chiamato dal thread principale" }
        if (!turno.tryLock(secondi, TimeUnit.SECONDS)) throw BancoException("Il Banco è occupato con un altro lavoro: riprova.")
        try {
            val a = Attesa(numeri.incrementAndGet(), opzioni.toString())
            attesa = a
            main.removeCallbacks(spegni)
            main.post {
                try { avvia(ctx.applicationContext); lancia(a.id, metodo) }
                catch (e: Throwable) { a.chiudi(null, "Il Banco non parte: ${e.message ?: e.javaClass.simpleName}") }
            }
            if (!a.finita.await(secondi, TimeUnit.SECONDS)) {
                main.post { chiudi() }  // calcolo infinito: si butta la pagina, la prossima richiesta riparte pulita
                throw BancoException("Il Banco non ha finito entro $secondi secondi: prova con un pezzo più semplice.")
            }
            a.errore?.let { throw BancoException(it) }
            return a.testo ?: throw BancoException("Il Banco non ha risposto.")
        } finally {
            attesa = null
            main.postDelayed(spegni, SPEGNI_DOPO_MS)
            turno.unlock()
        }
    }

    @SuppressLint("SetJavaScriptEnabled", "JavascriptInterface")
    private fun avvia(ctx: Context) {
        if (web != null) return
        pronta = false
        val loader = WebViewAssetLoader.Builder().addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(ctx)).build()
        web = WebView(ctx).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = false
            settings.allowContentAccess = false
            layout(0, 0, 1080, 1920)
            addJavascriptInterface(Ponte, "Ponte")
            webViewClient = object : WebViewClient() {
                override fun shouldInterceptRequest(v: WebView, r: WebResourceRequest): WebResourceResponse? = Rete.soloLocale(loader, r)
                override fun shouldOverrideUrlLoading(v: WebView, r: WebResourceRequest) = true  // da qui non si va da nessuna parte
                override fun onPageFinished(v: WebView, url: String) {
                    if (v !== web || url != PAGINA) return
                    pronta = true
                    daLanciare?.let { v.evaluateJavascript(it, null) }
                    daLanciare = null
                }
                override fun onRenderProcessGone(v: WebView, d: RenderProcessGoneDetail): Boolean {
                    if (v === web) {
                        chiudi()
                        attesa?.chiudi(null, "Il Banco si è chiuso, probabilmente per poca memoria. Riprova: i disegni salvati ci sono ancora.")
                    }
                    return true
                }
            }
            onResume()
            loadUrl(PAGINA)
        }
    }

    private fun lancia(id: Int, metodo: String) {
        // le opzioni si leggono dal ponte: un file STEP può essere di parecchi MB
        val js = """(function(){var t=Date.now();(function via(){
            if(window.Banco){Promise.resolve().then(function(){return Banco.$metodo(JSON.parse(Ponte.opzioni($id)));})
              .then(function(r){Ponte.fatto($id,String(r));},function(e){Ponte.errore($id,String(e&&e.message||e));});}
            else if(Date.now()-t>30000)Ponte.errore($id,'La pagina del Banco non si è caricata.');
            else setTimeout(via,50);})();})()"""
        if (pronta) web?.evaluateJavascript(js, null) else daLanciare = js
    }

    private fun chiudi() {
        main.removeCallbacks(spegni)
        daLanciare = null
        pronta = false
        web?.let { w -> web = null; runCatching { w.stopLoading(); w.destroy() } }
    }

    /** Quello che la pagina può chiamare (thread del ponte JavaScript). Risponde solo alla richiesta in corso. */
    private object Ponte {
        private fun di(id: Int) = attesa?.takeIf { it.id == id }
        @JavascriptInterface fun opzioni(id: Int): String = di(id)?.opzioni ?: "{}"
        @JavascriptInterface fun fatto(id: Int, testo: String) { di(id)?.chiudi(testo, null) }
        @JavascriptInterface fun errore(id: Int, testo: String) { di(id)?.chiudi(null, testo) }
    }
}
