package it.nik.foto3d.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.max

/**
 * Scontorno del tutto offline, senza Google Play services: ISNet «general use» (DIS, licenza Apache 2.0),
 * lo stesso modello che usa rembg. Fa da riserva quando lo scontorno di ML Kit non c'è, perché il suo modulo
 * non è ancora scaricato, manca Play services o non c'è rete al primo uso, oppure quando ML Kit non trova il
 * soggetto. L'idea viene dalle app che portano image-to-3D sul telefono (mobai-assist, la demo di Arm):
 * hanno la loro rete di scontorno dentro, così la catena non dipende da un servizio esterno.
 *
 * File: aiuti/isnet_general_use.onnx (circa 170 MB), dalla release «aiuti-v1» insieme agli altri aiuti.
 */
object OfflineSegmenter {
    const val FILE = "isnet_general_use.onnx"
    private const val SIDE = 1024

    @Volatile private var dir: File? = null

    /** Da chiamare all'avvio dell'app: dove stanno gli aiuti. */
    fun init(ctx: Context) { dir = File(ctx.filesDir, "aiuti") }

    private val model: File? get() = dir?.let { File(it, FILE) }
    val available: Boolean get() = model?.let { it.exists() && it.length() > 1_000_000 } == true

    /**
     * Soggetto della foto con lo sfondo trasparente (stesse dimensioni della foto), o null se il modello non
     * c'è o non trova niente. Da chiamare fuori dal main thread.
     */
    @Synchronized
    fun foreground(photo: Bitmap): Bitmap? {
        val f = model ?: return null
        if (!available) return null
        val env = OrtEnvironment.getEnvironment()
        // sessione aperta e chiusa ogni volta: ~200 MB che non devono restare occupati mentre gira TripoSG
        val ses = env.lightSession(f, OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 6))
        }, lean = true)
        try { return infer(ses, env, photo) } finally { ses.close() }
    }

    private fun infer(ses: OrtSession, env: OrtEnvironment, photo: Bitmap): Bitmap? {
        val sc = Bitmap.createScaledBitmap(photo, SIDE, SIDE, true)
        val px = IntArray(SIDE * SIDE); sc.getPixels(px, 0, SIDE, 0, 0, SIDE, SIDE)
        if (sc !== photo) sc.recycle()
        val x = input(px, SIDE)
        val raw = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, SIDE.toLong(), SIDE.toLong())).use { t ->
            // solo l'uscita principale: ISNet ne ha altre 11 (intermedie), che costerebbero ~130 MB in più
            Stop.run(ses, mapOf(ses.inputNames.first() to t), setOf(ses.outputNames.first())).use { r ->
                val o = r[0] as OnnxTensor
                val fb = o.floatBuffer
                FloatArray(fb.remaining()).also { fb.get(it) }
            }
        }
        val w = photo.width; val h = photo.height
        val alpha = alpha(raw, SIDE, w, h) ?: return null
        val out = IntArray(w * h); photo.getPixels(out, 0, w, 0, 0, w, h)
        for (i in out.indices) out[i] = (out[i] and 0x00FFFFFF) or ((alpha[i].toInt() and 0xFF) shl 24)
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    /**
     * Ingresso come rembg: RGB diviso per il massimo dell'immagine, meno 0,5 (deviazione 1), canali separati.
     */
    internal fun input(px: IntArray, side: Int): FloatArray {
        var mx = 1
        for (c in px) mx = max(mx, max((c shr 16) and 255, max((c shr 8) and 255, c and 255)))
        val k = 1f / mx
        val n = side * side
        val x = FloatArray(3 * n)
        for (q in 0 until n) {
            val c = px[q]
            x[q] = ((c shr 16) and 255) * k - 0.5f
            x[n + q] = ((c shr 8) and 255) * k - 0.5f
            x[2 * n + q] = (c and 255) * k - 0.5f
        }
        return x
    }

    /**
     * Uscita del modello (side × side, il primo canale) → alpha 0..255 alla misura della foto: valori portati a
     * 0..1 con minimo e massimo (come rembg), poi ingranditi in modo bilineare. Null se la mappa è piatta
     * (nessun soggetto) o se il soggetto è sotto lo 0,2% della foto.
     */
    internal fun alpha(raw: FloatArray, side: Int, w: Int, h: Int): ByteArray? {
        var mn = Float.MAX_VALUE; var mx = -Float.MAX_VALUE
        for (q in 0 until side * side) { val v = raw[q]; if (v < mn) mn = v; if (v > mx) mx = v }
        if (!(mx - mn > 1e-4f)) return null
        val inv = 1f / (mx - mn)
        val out = ByteArray(w * h)
        var on = 0
        for (y in 0 until h) {
            val sy = ((y + 0.5f) * side / h - 0.5f).coerceIn(0f, side - 1.001f)
            val j = sy.toInt(); val b = sy - j
            for (x in 0 until w) {
                val sx = ((x + 0.5f) * side / w - 0.5f).coerceIn(0f, side - 1.001f)
                val i = sx.toInt(); val a = sx - i
                val o = j * side + i
                val v = ((raw[o] * (1 - a) + raw[o + 1] * a) * (1 - b) + (raw[o + side] * (1 - a) + raw[o + side + 1] * a) * b - mn) * inv
                val al = (v * 255f + 0.5f).toInt().coerceIn(0, 255)
                if (al >= 128) on++
                out[y * w + x] = al.toByte()
            }
        }
        return if (on < max(1, (w * h * 0.002f).toInt())) null else out
    }

    /** Quanto due maschere (alpha ≥ 128) si sovrappongono, per i test. */
    internal fun iou(a: ByteArray, b: BooleanArray): Float {
        var i = 0; var u = 0
        for (q in a.indices) {
            val x = (a[q].toInt() and 0xFF) >= 128; val y = b[q]
            if (x && y) i++
            if (x || y) u++
        }
        return if (u == 0) 0f else i.toFloat() / u
    }
}
