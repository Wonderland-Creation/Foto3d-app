package it.nik.foto3d.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Random
import kotlin.math.roundToInt

/**
 * Sei viste della stessa figura da UNA immagine, sul telefono e offline: MV-Adapter (Huang et al., ICCV 2025,
 * Apache-2.0 — https://github.com/huanngzh/MV-Adapter) su Stable Diffusion 2.1-base, convertito da tools/export_mv.py.
 *
 * Viste (camere ortografiche, alzo 0): 0° davanti, 45°, 90° destra, 180° dietro, 270° sinistra, 315° (di chi guarda).
 * Sopra e sotto il modello non li fa: è addestrato solo sul giro attorno.
 *
 * Passi (gli stessi di export_mv.py, che li ha confrontati con la pipeline originale):
 *   rif = unet_ref(latente dell'immagine, testo+)                       una volta
 *   ogni passo: eps = eps− + guida·(eps+ − eps−);  x = a·x + b·eps + c·rumore
 *   eps+ = unet(x, t, testo+, rif) · eps− = unet(x, t, testo−, zeri)    le 6 viste insieme
 */
class MultiViewEngine private constructor(ctx: Context) {
    val dir = File(ctx.filesDir, "sei_viste")
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    val meta: JSONObject? get() = File(dir, "mv.json").takeIf { it.exists() }?.let { runCatching { JSONObject(it.readText()) }.getOrNull() }
    val ready: Boolean get() = meta?.optJSONObject("files")?.let { fs ->
        fs.keys().asSequence().all { File(dir, it).length() == fs.optLong(it) }
    } == true
    val steps: List<Int> get() = meta?.optJSONObject("schedules")?.keys()?.asSequence()
        ?.mapNotNull { it.toIntOrNull() }?.filter { it >= 15 }?.sorted()?.toList().orEmpty()
    /** Memoria che serve per l'UNet principale (file + attivazioni a blocchi), in MB: per aspettare se il telefono è pieno. */
    val needMb: Long get() = File(dir, "unet_mv.onnx").length() / 1_000_000 + 2500

    /**
     * lean = come TripoSG 16 bit: niente seconda copia pre-impacchettata dei pesi int8, niente arena (che tiene i
     * blocchi liberati) e niente schema di memoria (che prealloca il picco). Con le opzioni normali l'UNet a 6 viste
     * saturava la RAM: Android rallentava tutto, anche l'interfaccia, e mostrava «Foto3D non risponde».
     * Thread: due core restano liberi per l'interfaccia e per il sistema.
     */
    private fun options(lean: Boolean = false) = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setIntraOpNumThreads((Runtime.getRuntime().availableProcessors() - 2).coerceIn(2, 6))
        if (lean) {
            runCatching { addConfigEntry("session.disable_prepacking", "1") }
            runCatching { setCPUArenaAllocator(false) }
            runCatching { setMemoryPatternOptimization(false) }
        }
    }

    /**
     * Come preprocess_image di MV-Adapter: riquadro del soggetto (alfa > 0, più 1 px), lato lungo al 90% di 512,
     * centrato, su grigio 0,5. cutout = soggetto con lo sfondo trasparente.
     */
    fun prepare(cutout: Bitmap, size: Int = 512, fit: Float = 0.9f, gray: Float = 0.5f): Bitmap {
        val w = cutout.width; val h = cutout.height
        val px = IntArray(w * h).also { cutout.getPixels(it, 0, w, 0, 0, w, h) }
        var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
        for (y in 0 until h) for (x in 0 until w) if ((px[y * w + x] ushr 24) > 0) {
            if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
        }
        if (x1 < 0) throw IllegalStateException("Nessun soggetto trovato nell'immagine (scontorno vuoto)")
        x0 = maxOf(x0 - 1, 0); y0 = maxOf(y0 - 1, 0); x1 = minOf(x1 + 2, w); y1 = minOf(y1 + 2, h)
        val cw = x1 - x0; val ch = y1 - y0
        val (nw, nh) = if (ch > cw) Pair((cw * (size * fit) / ch).toInt(), (size * fit).toInt())
            else Pair((size * fit).toInt(), (ch * (size * fit) / cw).toInt())
        val crop = Bitmap.createBitmap(cutout, x0, y0, cw, ch)
        val sc = Bitmap.createScaledBitmap(crop, maxOf(1, nw), maxOf(1, nh), true)
        val g = (gray * 255f).roundToInt()
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(out).apply {
            drawColor(Color.rgb(g, g, g))
            drawBitmap(sc, ((size - nw) / 2).toFloat(), ((size - nh) / 2).toFloat(), Paint(Paint.FILTER_BITMAP_FLAG))
        }
        if (crop !== cutout) crop.recycle()
        sc.recycle()
        return out
    }

    private fun readFloats(f: File): FloatArray {
        val bb = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(bb.remaining()).also { bb.get(it) }
    }

    private fun out(r: OrtSession.Result, i: Int): FloatArray =
        (r[i] as OnnxTensor).floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } }

    /**
     * Genera le 6 viste. cutout = soggetto scontornato (fondo trasparente). Torna (immagine preparata, 6 viste 512×512).
     * stop() viene chiesto fra un passo e l'altro: true = interrompi.
     */
    @Synchronized fun generate(cutout: Bitmap, nSteps: Int, seed: Long, progress: (Float, String) -> Unit,
                               stop: () -> Boolean = { false }, between: () -> Unit = {}): Pair<Bitmap, List<Bitmap>> {
        val m = meta ?: throw IllegalStateException("Motore sei viste non installato")
        val size = m.optInt("size", 512); val lat = m.optInt("latent", 64); val nv = m.optInt("views", 6)
        val ctxLen = m.optInt("context_len", 77); val ctxDim = m.optInt("context_dim", 1024)
        val guid = m.optDouble("guidance", 3.0).toFloat()
        val sch = m.getJSONObject("schedules").let { all ->
            all.optJSONObject(nSteps.toString()) ?: all.getJSONObject(m.optInt("default_steps", 20).toString())
        }
        fun arr(k: String) = sch.getJSONArray(k).let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }
        val ts = arr("timesteps"); val ca = arr("a"); val cb = arr("b"); val cc = arr("c")
        val refNames = m.getJSONArray("ref_inputs").let { a -> List(a.length()) { a.getString(it) } }
        val refShapes = m.getJSONArray("ref_shapes").let { a ->
            List(a.length()) { i -> a.getJSONArray(i).let { s -> LongArray(s.length()) { s.getLong(it) } } }
        }

        progress(0.01f, "Preparo l'immagine…")
        val prepared = prepare(cutout, size, m.optDouble("fit", 0.9).toFloat(), m.optDouble("background", 0.5).toFloat())
        val plane = size * size
        val img = FloatArray(3 * plane).also { a ->
            val px = IntArray(plane); prepared.getPixels(px, 0, size, 0, 0, size, size)
            for (i in 0 until plane) {
                val c = px[i]
                a[i] = ((c shr 16) and 0xFF) / 127.5f - 1f
                a[plane + i] = ((c shr 8) and 0xFF) / 127.5f - 1f
                a[2 * plane + i] = (c and 0xFF) / 127.5f - 1f
            }
        }

        val txt = readFloats(File(dir, "mv_testo.bin"))
        val nCtx = ctxLen * ctxDim
        val ctxShape = longArrayOf(1, ctxLen.toLong(), ctxDim.toLong())

        progress(0.02f, "Leggo l'immagine…")
        val refLat = env.createSession(File(dir, "vae_encoder_mv.onnx").path, options()).use { s ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(img), longArrayOf(1, 3, size.toLong(), size.toLong())).use { t ->
                s.run(mapOf("image" to t)).use { out(it, 0) }
            }
        }
        if (stop()) throw InterruptedException()

        progress(0.04f, "Memorizzo la figura…")
        var refs: List<FloatArray> = env.createSession(File(dir, "unet_ref_mv.onnx").path, options(lean = true)).use { s ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(refLat), longArrayOf(1, 4, lat.toLong(), lat.toLong())).use { l ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(txt, 0, nCtx).slice(), ctxShape).use { c ->
                    s.run(mapOf("latent" to l, "context" to c)).use { r ->
                        List(refNames.size) { j ->
                            (r.get(refNames[j]).orElse(r[j]) as OnnxTensor).floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } }
                        }
                    }
                }
            }
        }
        System.gc()
        if (stop()) throw InterruptedException()

        val n = nv * 4 * lat * lat
        val rnd = Random(seed)
        var x = FloatArray(n) { rnd.nextGaussian().toFloat() }
        val xShape = longArrayOf(nv.toLong(), 4, lat.toLong(), lat.toLong())
        progress(0.06f, "Carico il disegnatore delle viste…")
        val tensors = ArrayList<OnnxTensor>()
        try {
            env.createSession(File(dir, "unet_mv.onnx").path, options(lean = true)).use { s ->
                val ctxPos = OnnxTensor.createTensor(env, FloatBuffer.wrap(txt, 0, nCtx).slice(), ctxShape).also { tensors.add(it) }
                val ctxNeg = OnnxTensor.createTensor(env, FloatBuffer.wrap(txt, nCtx, nCtx).slice(), ctxShape).also { tensors.add(it) }
                val refT = refs.mapIndexed { j, r -> OnnxTensor.createTensor(env, FloatBuffer.wrap(r), refShapes[j]).also { tensors.add(it) } }
                refs = emptyList()  // ORT ne ha già una copia sua: la nostra si può liberare
                val zeroT = refShapes.map { sh -> OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(sh.fold(1L) { a, b -> a * b }.toInt())), sh).also { tensors.add(it) } }
                val t0 = System.currentTimeMillis()
                for (i in ts.indices) {
                    val done = System.currentTimeMillis() - t0
                    val eta = if (i > 0) " · mancano ~${((done / i) * (ts.size - i) / 60000) + 1} min" else ""
                    fun unet(ctx: OnnxTensor, rr: List<OnnxTensor>, half: Int): FloatArray {
                        progress(0.07f + 0.83f * (2 * i + half) / (2f * ts.size), "Viste: passo ${i + 1} di ${ts.size}$eta")
                        return OnnxTensor.createTensor(env, FloatBuffer.wrap(x), xShape).use { xs ->
                            OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(ts[i])), longArrayOf(1)).use { tt ->
                                val feed = HashMap<String, OnnxTensor>()
                                feed["sample"] = xs; feed["timestep"] = tt; feed["context"] = ctx
                                refNames.forEachIndexed { j, nm -> feed[nm] = rr[j] }
                                s.run(feed).use { out(it, 0) }
                            }
                        }
                    }
                    val ep = unet(ctxPos, refT, 0)
                    if (stop()) throw InterruptedException()
                    val en = unet(ctxNeg, zeroT, 1)
                    if (stop()) throw InterruptedException()
                    between()  // pausa se la memoria è agli sgoccioli o il telefono scotta
                    val a = ca[i]; val b = cb[i]; val c = cc[i]
                    x = FloatArray(n) { k ->
                        val e = en[k] + guid * (ep[k] - en[k])
                        a * x[k] + b * e + c * rnd.nextGaussian().toFloat()
                    }
                }
            }
        } finally { tensors.forEach { runCatching { it.close() } } }
        System.gc()

        progress(0.92f, "Sviluppo le viste…")
        val per = 4 * lat * lat
        val views = env.createSession(File(dir, "vae_decoder_mv.onnx").path, options()).use { s ->
            List(nv) { v ->
                progress(0.92f + 0.08f * v / nv, "Sviluppo la vista ${v + 1} di $nv…")
                val z = x.copyOfRange(v * per, (v + 1) * per)
                OnnxTensor.createTensor(env, FloatBuffer.wrap(z), longArrayOf(1, 4, lat.toLong(), lat.toLong())).use { t ->
                    s.run(mapOf("latent" to t)).use { r ->
                        val o = r[0] as OnnxTensor
                        val px = o.floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } }
                        val h = o.info.shape[2].toInt(); val w = o.info.shape[3].toInt(); val pl = w * h
                        val argb = IntArray(pl) { i ->
                            fun ch(k: Int) = ((px[k * pl + i] / 2f + 0.5f).coerceIn(0f, 1f) * 255f).roundToInt()
                            (0xFF shl 24) or (ch(0) shl 16) or (ch(1) shl 8) or ch(2)
                        }
                        Bitmap.createBitmap(argb, w, h, Bitmap.Config.ARGB_8888)
                    }
                }
            }
        }
        progress(1f, "Fatto")
        return prepared to views
    }

    companion object {
        @Volatile private var inst: MultiViewEngine? = null
        fun get(ctx: Context): MultiViewEngine = inst ?: synchronized(this) {
            inst ?: MultiViewEngine(ctx.applicationContext).also { inst = it }
        }
        /** Etichette delle viste (destra/sinistra di chi guarda), nello stesso ordine del modello. */
        val LABELS = listOf("Davanti", "Davanti-destra", "Destra", "Dietro", "Sinistra", "Davanti-sinistra")
    }
}
