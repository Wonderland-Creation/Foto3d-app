package it.nik.foto3d

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.content.ComponentName
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.TrafficStats
import android.os.Process
import android.util.Base64
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.defaults.PoseDetectorOptions
import it.nik.foto3d.data.MacClient
import it.nik.foto3d.engine.HeadFit
import it.nik.foto3d.engine.PromptTranslator
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.FloatBuffer
import java.util.concurrent.TimeUnit

/** Cosa passa dalla rete, su un Android vero: niente statistiche, ma i modelli si scaricano. */
@RunWith(AndroidJUnit4::class)
class ReteTest {
    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private val release = "https://github.com/Wonderland-Creation/foto3d-app/releases/download/modello-v1"

    private fun manca(leggi: PackageManager.() -> Unit) = try { ctx.packageManager.leggi(); false } catch (_: PackageManager.NameNotFoundException) { true }

    @Test fun statistiche_spente_nell_app() {
        assertTrue("ONNX Runtime", manca { getProviderInfo(ComponentName(ctx, "ai.onnxruntime.TelemetryInitializer"), 0) })
        assertTrue("Google datatransport", manca { getServiceInfo(ComponentName(ctx, "com.google.android.datatransport.runtime.backends.TransportBackendDiscovery"), 0) })
        assertEquals("1", android.system.Os.getenv("ORT_DISABLE_TELEMETRY"))
    }

    /** Il motore IA calcola giusto e nel frattempo l'app non manda neanche un byte. */
    @Test fun il_motore_calcola_senza_mandare_niente() {
        val relu = Base64.decode("CAk6MwoMCgF4EgF5IgRSZWx1EgFnWg8KAXgSCgoICAESBAoCCAJiDwoBeRIKCggIARIECgIIAkIECgAQEQ==", Base64.DEFAULT)
        val prima = TrafficStats.getUidTxBytes(Process.myUid())
        val env = OrtEnvironment.getEnvironment()
        env.createSession(relu).use { s ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(-3f, 5f)), longArrayOf(2)).use { x ->
                s.run(mapOf("x" to x)).use { r -> assertArrayEquals(floatArrayOf(0f, 5f), r[0].value as FloatArray, 0f) }
            }
        }
        Thread.sleep(25_000)  // le statistiche partono a blocchi, con qualche secondo di ritardo
        val mandati = TrafficStats.getUidTxBytes(Process.myUid()) - prima
        Log.i("ReteProva", "byte mandati durante il calcolo: $mandati")
        assertEquals("byte mandati", 0L, mandati)
    }

    /** Lo stesso scaricatore dei pulsanti «Scarica…»: file piccolo e file vero del modello, interi. */
    @Test fun i_modelli_si_scaricano() {
        val c = MacClient(release)
        val m = File(ctx.cacheDir, "prova_meta.json"); c.download("/meta.json", m)
        val atteso = JSONObject(m.readText()).getJSONObject("files").getLong("decoder.onnx")
        val d = File(ctx.cacheDir, "prova_decoder.onnx"); c.download("/decoder.onnx", d)
        Log.i("ReteProva", "decoder.onnx: ${d.length()} byte su $atteso")
        assertEquals(atteso, d.length())
        OrtEnvironment.getEnvironment().createSession(d.path).close()  // si apre: è arrivato intero
    }

    @Test fun i_raccoglitori_non_si_raggiungono() {
        for (h in listOf("mobile.events.data.microsoft.com", "firebaselogging.googleapis.com", "firebaseinstallations.googleapis.com",
            "firebaseremoteconfig.googleapis.com", "mobilemlaccelerationcompatibility.googleapis.com")) {
            val e = runCatching { (URL("https://$h/").openConnection() as HttpURLConnection).apply { connectTimeout = 15_000; readTimeout = 15_000 }.responseCode }.exceptionOrNull()
            Log.i("ReteProva", "$h: ${e?.javaClass?.simpleName} ${e?.message?.take(80)}")
            assertTrue("$h deve fallire sul certificato: $e", e is javax.net.ssl.SSLException)
        }
    }

    /** Il traduttore si scarica la prima volta anche con il servizio di configurazione di Google chiuso. */
    @Test fun il_traduttore_si_scarica_e_traduce() {
        val r = PromptTranslator.toEnglish("una nave di legno con le vele rosse")
        Log.i("ReteProva", "traduzione (${r.how}): ${r.text}")
        assertEquals("tradotto", r.how)
        assertTrue(r.text, r.text.contains("ship", true) || r.text.contains("boat", true))
    }

    /** I punti del corpo (testa e mani a parte) usano la stessa libreria di Google: devono rispondere lo stesso. */
    @Test fun i_punti_del_corpo_rispondono() {
        val p = PoseDetection.getClient(PoseDetectorOptions.Builder().setDetectorMode(PoseDetectorOptions.SINGLE_IMAGE_MODE).build())
        val b = Bitmap.createBitmap(320, 320, Bitmap.Config.ARGB_8888).apply { eraseColor(-1) }
        assertNotNull(Tasks.await(p.process(InputImage.fromBitmap(b, 0)), 60, TimeUnit.SECONDS))
        p.close()
    }

    /** La testa deformabile arriva dall'APK, al primo avvio. */
    @Test fun la_testa_deformabile_e_dentro_l_app() {
        val i = InstrumentationRegistry.getInstrumentation()
        val a = i.startActivitySync(Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        val f = File(ctx.filesDir, "testa_v2/testa.bin")
        for (k in 0 until 50) { if (f.exists()) break; Thread.sleep(200) }
        assertNotNull("testa.bin", HeadFit.load(f))
        i.runOnMainSync { a.finish() }
    }
}
