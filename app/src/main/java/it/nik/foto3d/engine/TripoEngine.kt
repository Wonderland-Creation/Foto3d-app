package it.nik.foto3d.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel

/** TripoSR sul telefono: encoder (immagine -> triplane) + decoder (punti -> densità/colore) con ONNX Runtime. */
class TripoEngine private constructor(ctx: Context) {
    val dir = File(ctx.filesDir, "models")
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var dec: OrtSession? = null

    val meta: JSONObject? get() = File(dir, "meta.json").takeIf { it.exists() }?.let { JSONObject(it.readText()) }
    val ready: Boolean get() = meta != null && File(dir, "encoder.onnx").exists() && File(dir, "decoder.onnx").exists()
    val radius: Float get() = meta?.optDouble("radius", 0.87)?.toFloat() ?: 0.87f
    val threshold: Float get() = meta?.optDouble("threshold", 25.0)?.toFloat() ?: 25f
    val imageSize: Int get() = meta?.optInt("image_size", 512) ?: 512
    val fgRatio: Float get() = meta?.optDouble("foreground_ratio", 0.85)?.toFloat() ?: 0.85f
    val defaultUp: String get() = meta?.optString("up", "PZ") ?: "PZ"

    private fun options() = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 6))
    }

    @Synchronized private fun decoder(): OrtSession =
        dec ?: env.createSession(File(dir, "decoder.onnx").path, options()).also { dec = it }

    /** Ricarica dopo un nuovo download del modello. */
    @Synchronized fun reset() { dec?.close(); dec = null }

    class Codes(val data: FloatArray, val shape: LongArray)

    @Synchronized fun encode(input: FloatArray): Codes {
        val s = imageSize.toLong()
        // l'encoder pesa ~1,7 GB: si apre senza copiarlo in memoria, si usa una volta e si chiude
        val session = env.lightSession(File(dir, "encoder.onnx"), options(), lean = true)
        try {
            OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1, s, s, 3)).use { t ->
                Stop.run(session, mapOf("image" to t)).use { r ->
                    val out = r[0] as OnnxTensor
                    val fb = out.floatBuffer
                    val arr = FloatArray(fb.remaining()); fb.get(arr)
                    return Codes(arr, out.info.shape)
                }
            }
        } finally { session.close() }
    }

    /** Valuta il decoder su punti (xyz piatti, coordinate modello). Ritorna densità e colori. */
    @Synchronized fun query(codes: Codes, pts: FloatArray, wantDensity: Boolean, wantColor: Boolean,
                            progress: (Float) -> Unit = {}): Pair<FloatArray?, FloatArray?> {
        val n = pts.size / 3
        val dens = if (wantDensity) FloatArray(n) else null
        val col = if (wantColor) FloatArray(n * 3) else null
        val chunk = 65536
        OnnxTensor.createTensor(env, FloatBuffer.wrap(codes.data), codes.shape).use { codesT ->
            var start = 0
            while (start < n) {
                val cnt = minOf(chunk, n - start)
                val buf = FloatBuffer.wrap(pts, start * 3, cnt * 3).slice()
                OnnxTensor.createTensor(env, buf, longArrayOf(cnt.toLong(), 3)).use { pt ->
                    Stop.run(decoder(), mapOf("scene_codes" to codesT, "positions" to pt)).use { r ->
                        if (dens != null) (r[0] as OnnxTensor).floatBuffer.get(dens, start, cnt)
                        if (col != null) (r[1] as OnnxTensor).floatBuffer.get(col, start * 3, cnt * 3)
                    }
                }
                start += cnt
                progress(start.toFloat() / n)
            }
        }
        return dens to col
    }

    /** Griglia di densità n³ sul cubo [-r, r]³, indice i + n*(j + n*k). */
    fun densityGrid(codes: Codes, n: Int, progress: (Float) -> Unit): FloatArray {
        val r = radius
        val out = FloatArray(n * n * n)
        val slab = maxOf(1, 65536 * 4 / (n * n)) // fette di k per limitare la memoria
        val step = 2f * r / (n - 1)
        var k0 = 0
        while (k0 < n) {
            val k1 = minOf(n, k0 + slab)
            val cnt = (k1 - k0) * n * n
            val pts = FloatArray(cnt * 3)
            var q = 0
            for (k in k0 until k1) for (j in 0 until n) for (i in 0 until n) {
                pts[q++] = -r + i * step; pts[q++] = -r + j * step; pts[q++] = -r + k * step
            }
            val (d, _) = query(codes, pts, wantDensity = true, wantColor = false)
            System.arraycopy(d!!, 0, out, k0 * n * n, cnt)
            k0 = k1
            progress(k0.toFloat() / n)
        }
        return out
    }

    companion object {
        /** Memoria di lavoro dell'analisi della foto (MB, misurata su ARM): il picco è all'apertura. */
        const val NEED_MB = 2100L

        @Volatile private var inst: TripoEngine? = null
        fun get(ctx: Context): TripoEngine = inst ?: synchronized(this) {
            inst ?: TripoEngine(ctx.applicationContext).also { inst = it }
        }

        /**
         * Salvataggio «tutto o niente»: si scrive in un file a parte e solo alla fine prende il nome giusto.
         * Se Android chiude l'app a metà scrittura resta la versione di prima (o nessuna), mai un file troncato:
         * serve alla ripresa dei lavori interrotti, che si fida di quello che trova.
         */
        fun saveFloats(f: File, a: FloatArray) {
            val tmp = File(f.parentFile, f.name + ".tmp")
            RandomAccessFile(tmp, "rw").use { raf ->
                raf.setLength(a.size * 4L)
                raf.channel.map(FileChannel.MapMode.READ_WRITE, 0, a.size * 4L).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().put(a)
                raf.fd.sync()
            }
            if (!tmp.renameTo(f)) { f.delete(); if (!tmp.renameTo(f)) throw java.io.IOException("Non riesco a salvare ${f.name}") }
        }

        fun loadFloats(f: File): FloatArray = RandomAccessFile(f, "r").use { raf ->
            val fb = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            FloatArray(fb.remaining()).also { fb.get(it) }
        }
    }
}
