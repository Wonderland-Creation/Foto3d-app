package it.nik.foto3d

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.content.Intent
import android.graphics.Bitmap
import android.net.TrafficStats
import android.os.Process
import android.util.Base64
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.nl.languageid.LanguageIdentification
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.defaults.PoseDetectorOptions
import it.nik.foto3d.engine.WebModels
import org.junit.Assert.assertArrayEquals
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.FloatBuffer
import java.util.concurrent.TimeUnit

/** Da lanciare da sola, in un processo appena nato: le altre prove usano la rete e falserebbero il conto. */
@RunWith(AndroidJUnit4::class)
class SilenzioTest {
    /** Il motore IA calcola giusto, l'app si apre, e in un minuto non parte neanche un byte. */
    @Test fun il_motore_calcola_senza_mandare_niente() {
        val relu = Base64.decode("CAk6MwoMCgF4EgF5IgRSZWx1EgFnWg8KAXgSCgoICAESBAoCCAJiDwoBeRIKCggIARIECgIIAkIECgAQEQ==", Base64.DEFAULT)
        val i = InstrumentationRegistry.getInstrumentation()
        val prima = TrafficStats.getUidTxBytes(Process.myUid())
        fun passo(n: String) { Thread.sleep(3_000); Log.i("ReteProva", "$n: ${TrafficStats.getUidTxBytes(Process.myUid()) - prima} byte mandati") }
        passo("avvio")
        val env = OrtEnvironment.getEnvironment()
        env.createSession(relu).use { s ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(-3f, 5f)), longArrayOf(2)).use { x ->
                s.run(mapOf("x" to x)).use { r -> assertArrayEquals(floatArrayOf(0f, 5f), r[0].value as FloatArray, 0f) }
            }
        }
        passo("ONNX")
        // anche Google: etichette della foto, lingua del testo, punti del corpo
        val b = Bitmap.createBitmap(320, 320, Bitmap.Config.ARGB_8888).apply { eraseColor(-1) }
        WebModels(i.targetContext.cacheDir).rawLabels(b)
        passo("etichette")
        Tasks.await(LanguageIdentification.getClient().identifyLanguage("a red wooden ship"), 30, TimeUnit.SECONDS)
        passo("lingua")
        PoseDetection.getClient(PoseDetectorOptions.Builder().setDetectorMode(PoseDetectorOptions.SINGLE_IMAGE_MODE).build()).use {
            Tasks.await(it.process(InputImage.fromBitmap(b, 0)), 60, TimeUnit.SECONDS) }
        passo("punti del corpo")
        val a = i.startActivitySync(Intent(i.targetContext, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        // le statistiche partono a blocchi, con qualche secondo di ritardo
        for (k in 1..12) { Thread.sleep(5_000); Log.i("ReteProva", "dopo ${k * 5} s: ${TrafficStats.getUidTxBytes(Process.myUid()) - prima} byte mandati, ${TrafficStats.getUidTxPackets(Process.myUid())} pacchetti in tutto") }
        i.runOnMainSync { a.finish() }
        val mandati = TrafficStats.getUidTxBytes(Process.myUid()) - prima
        Log.i("ReteProva", "byte mandati durante il calcolo: $mandati")
        // il giudizio lo dà la registrazione dei pacchetti (tools/prova_banco_emulatore.sh): qui si contano anche quelli interni
    }
}
