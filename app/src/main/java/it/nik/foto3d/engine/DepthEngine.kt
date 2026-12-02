package it.nik.foto3d.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer

/**
 * «Aiuti per la forma» (release «aiuti-v1», tutti con licenza Apache 2.0):
 *   depth_anything_v2_small.onnx   Depth Anything V2 Small: profondità relativa da una foto (grande = vicino)
 *   face_landmarker.task           MediaPipe: 478 punti 3D del viso
 *   hand_landmarker.task           MediaPipe: 21 punti 3D per mano
 * Tutto sul telefono, offline dopo il download.
 */
class DepthEngine private constructor(ctx: Context) {
    val dir = File(ctx.filesDir, "aiuti")
    val model = File(dir, "depth_anything_v2_small.onnx")
    val faceTask = File(dir, "face_landmarker.task")
    val handTask = File(dir, "hand_landmarker.task")
    val meta: JSONObject? get() = File(dir, "meta.json").takeIf { it.exists() }?.let { runCatching { JSONObject(it.readText()) }.getOrNull() }
    val ready: Boolean get() = meta != null && model.exists()
    val hasLandmarks: Boolean get() = faceTask.exists() && handTask.exists()

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    /** lato dell'immagine per il modello (multiplo di 14, come l'originale) */
    val side: Int get() = meta?.optInt("side", 518) ?: 518

    /** Mappa di profondità side × side (riga per riga), grande = vicino. */
    class Map(val side: Int, val d: FloatArray) {
        /** Valore bilineare in coordinate 0..1 dell'immagine data al modello. */
        fun at(fx: Float, fy: Float): Float {
            if (fx < 0f || fy < 0f || fx > 1f || fy > 1f) return Float.NaN
            val x = (fx * side - 0.5f).coerceIn(0f, side - 1.001f); val y = (fy * side - 0.5f).coerceIn(0f, side - 1.001f)
            val i = x.toInt(); val j = y.toInt(); val ax = x - i; val ay = y - j
            val a = d[j * side + i] * (1 - ax) + d[j * side + i + 1] * ax
            val b = d[(j + 1) * side + i] * (1 - ax) + d[(j + 1) * side + i + 1] * ax
            return a * (1 - ay) + b * ay
        }
    }

    /** Profondità di più immagini (quadrate) con una sola sessione aperta: il modello si carica una volta. */
    fun estimate(images: List<Bitmap>): List<Map> {
        if (images.isEmpty()) return emptyList()
        val s = side
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f); val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 6))
        }
        val ses = env.createSession(model.path, opts)
        try {
            val inName = meta?.optString("input")?.takeIf { it.isNotBlank() } ?: ses.inputNames.first()
            return images.map { bmp ->
                val sc = if (bmp.width == s && bmp.height == s) bmp else Bitmap.createScaledBitmap(bmp, s, s, true)
                val px = IntArray(s * s); sc.getPixels(px, 0, s, 0, 0, s, s)
                val x = FloatArray(3 * s * s)
                for (q in px.indices) {
                    val c = px[q]
                    x[q] = (((c shr 16) and 255) / 255f - mean[0]) / std[0]
                    x[s * s + q] = (((c shr 8) and 255) / 255f - mean[1]) / std[1]
                    x[2 * s * s + q] = ((c and 255) / 255f - mean[2]) / std[2]
                }
                OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, s.toLong(), s.toLong())).use { t ->
                    Stop.run(ses, mapOf(inName to t)).use { r ->
                        val o = r[0] as OnnxTensor
                        val shape = o.info.shape
                        val h = shape[shape.size - 2].toInt(); val w = shape[shape.size - 1].toInt()
                        val fb = o.floatBuffer
                        val raw = FloatArray(fb.remaining()).also { fb.get(it) }
                        // se il modello esce a un'altra risoluzione, si riporta a side × side
                        if (h == s && w == s) Map(s, raw) else Map(s, FloatArray(s * s) { q ->
                            val yy = ((q / s + 0.5f) * h / s).toInt().coerceIn(0, h - 1)
                            val xx = ((q % s + 0.5f) * w / s).toInt().coerceIn(0, w - 1)
                            raw[yy * w + xx]
                        })
                    }
                }
            }
        } finally { ses.close() }
    }

    companion object {
        @Volatile private var inst: DepthEngine? = null
        fun get(ctx: Context): DepthEngine = inst ?: synchronized(this) {
            inst ?: DepthEngine(ctx.applicationContext).also { inst = it }
        }
    }
}
