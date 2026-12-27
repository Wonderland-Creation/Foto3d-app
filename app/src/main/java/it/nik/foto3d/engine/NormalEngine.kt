package it.nik.foto3d.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Normali della superficie stimate da una foto con una rete neurale (aiuti, release «aiuti-v1», sezione «normals»
 * di meta.json, scritta e collaudata da GitHub Actions):
 *   sapiens_normal_0.3b.onnx   Meta Sapiens 0.3B (solo persone), CC-BY-NC 4.0: di riserva, se MoGe-2 non c'è
 *   moge2_vit*_normal.onnx     Microsoft MoGe-2 (oggetti, scene e persone), MIT
 *
 * È il «ponte delle normali» dei generatori migliori (Unique3D, Hi3DGen, PSHuman): le normali dicono la forma fine
 * molto meglio dei colori, e la mesh di TripoSG si «scolpisce» finché le sue normali coincidono con queste.
 * Come in PSHuman, ogni viso si stima anche da solo, ritagliato a piena risoluzione, e si incolla nella mappa:
 * nella foto intera un viso è piccolo e la rete ci vede poco.
 *
 * Le normali escono nel sistema della rete (assi e versi non garantiti): l'allineamento al modello lo fa
 * [PhotoColor.normalTargets] confrontandole con le normali della mesh.
 */
class NormalEngine(private val dir: File) {

    /** Un modello dichiarato in meta.json → normals. */
    class Spec(val key: String, val file: File, val input: String, val output: String, val nchw: Boolean,
               val h: Int, val w: Int, val mean: FloatArray, val std: FloatArray, val scale255: Boolean,
               val extra: Map<String, Long>, val license: String)

    private fun specs(): List<Spec> {
        val meta = File(dir, "meta.json").takeIf { it.exists() }?.let { runCatching { JSONObject(it.readText()) }.getOrNull() } ?: return emptyList()
        val all = meta.optJSONObject("normals") ?: return emptyList()
        val out = ArrayList<Spec>()
        for (key in all.keys()) {
            val o = all.optJSONObject(key) ?: continue
            val f = File(dir, o.optString("file")); if (!f.exists()) continue
            val mean = o.optJSONArray("mean"); val std = o.optJSONArray("std")
            val ex = HashMap<String, Long>()
            o.optJSONObject("extra")?.let { e -> for (k in e.keys()) ex[k] = e.optLong(k) }
            out.add(Spec(key, f, o.optString("input"), o.optString("output"), o.optString("layout", "nchw") == "nchw",
                o.optInt("h", 1024), o.optInt("w", 768),
                FloatArray(3) { mean?.optDouble(it, 0.0)?.toFloat() ?: 0f }, FloatArray(3) { std?.optDouble(it, 1.0)?.toFloat() ?: 1f },
                o.optBoolean("scale255", false), ex, o.optString("license")))
        }
        return out
    }

    /** File da scaricare (nome → byte) per i modelli delle normali, da meta.json. */
    val installed: List<String> get() = specs().map { it.key }

    /**
     * La rete per questo soggetto: la prima installata nell'ordine misurato al banco ([PEOPLE], [OBJECTS]). Sapiens è
     * addestrata solo su persone: per un oggetto non si usa mai, meglio niente rilievo che uno inventato.
     */
    fun pick(human: Boolean): Spec? {
        val s = specs().associateBy { it.key }
        return (if (human) PEOPLE else OBJECTS).firstNotNullOfOrNull { s[it] }
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    /**
     * Normali sulla zona [box] (x0, y0, x1, y1 in pixel di [px] w×h) della foto, più una passata ad alta risoluzione
     * per ogni viso [faces] (x0, y0, x1, y1). La zona si porta al formato della rete aggiungendo bordo (niente
     * deformazioni). Torna la mappa alla risoluzione dell'uscita della rete sulla zona.
     */
    fun estimate(spec: Spec, px: IntArray, pw: Int, ph: Int, box: FloatArray, faces: List<FloatArray>,
                 progress: (String) -> Unit = {}): NormalMap {
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 6))
        }
        // Sapiens (1,4 GB) aperta normalmente arrivava a 5,2 GB, così a 3,2; MoGe-2 coi pesi pre-impacchettati va più svelta
        val ses = env.lightSession(spec.file, opts, lean = spec.file.length() > 1_000_000_000)
        try {
            progress("Normali dalla foto (IA): figura intera…")
            val main = run1(ses, spec, px, pw, ph, box)
            for ((k, fb) in faces.withIndex()) {
                Stop.check()
                progress("Normali dalla foto (IA): viso ${k + 1} di ${faces.size} ad alta risoluzione…")
                val fm = run1(ses, spec, px, pw, ph, fb)
                NormalMap.paste(main, fm, fb)
            }
            return main
        } finally { ses.close() }
    }

    /** Una passata della rete sulla zona b della foto: la zona va centrata nel riquadro h×w della rete col bordo nero. */
    private fun run1(ses: OrtSession, spec: Spec, px: IntArray, pw: Int, ph: Int, b: FloatArray): NormalMap {
        val H = spec.h; val W = spec.w
        val bw = (b[2] - b[0]).coerceAtLeast(4f); val bh = (b[3] - b[1]).coerceAtLeast(4f)
        // pixel della foto per pixel della rete: la zona entra tutta, con proporzioni invariate
        val step = max(bw / W, bh / H)
        val ox = (b[0] + b[2]) / 2 - W * step / 2; val oy = (b[1] + b[3]) / 2 - H * step / 2
        val x = FloatArray(3 * H * W)
        val k = if (spec.scale255) 255f else 1f
        for (j in 0 until H) for (i in 0 until W) {
            // media d'area: con step > 1 si prendono più pixel della foto (niente scalettature)
            val sx = ox + (i + 0.5f) * step; val sy = oy + (j + 0.5f) * step
            var r = 0f; var g = 0f; var bl = 0f; var c = 0
            val rad = (step / 2).toInt().coerceIn(0, 3)
            for (dy in -rad..rad) for (dx in -rad..rad) {
                val xx = (sx + dx * step / (2 * rad + 1)).toInt(); val yy = (sy + dy * step / (2 * rad + 1)).toInt()
                if (xx !in 0 until pw || yy !in 0 until ph) continue
                val p = px[yy * pw + xx]
                r += ((p shr 16) and 255) / 255f; g += ((p shr 8) and 255) / 255f; bl += (p and 255) / 255f; c++
            }
            if (c > 0) { r /= c; g /= c; bl /= c }
            val q = j * W + i
            if (spec.nchw) {
                x[q] = (r * k - spec.mean[0]) / spec.std[0]; x[H * W + q] = (g * k - spec.mean[1]) / spec.std[1]; x[2 * H * W + q] = (bl * k - spec.mean[2]) / spec.std[2]
            } else {
                x[q * 3] = (r * k - spec.mean[0]) / spec.std[0]; x[q * 3 + 1] = (g * k - spec.mean[1]) / spec.std[1]; x[q * 3 + 2] = (bl * k - spec.mean[2]) / spec.std[2]
            }
        }
        val shape = if (spec.nchw) longArrayOf(1, 3, H.toLong(), W.toLong()) else longArrayOf(1, H.toLong(), W.toLong(), 3)
        val feeds = HashMap<String, OnnxTensor>()
        try {
            feeds[spec.input.ifBlank { ses.inputNames.first() }] = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), shape)
            for ((name, v) in spec.extra) feeds[name] = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(v)), longArrayOf())
            Stop.run(ses, feeds).use { res ->
                val o = (spec.output.takeIf { it.isNotBlank() }?.let { res.get(it).orElse(null) } ?: res[0]) as OnnxTensor
                val sh = o.info.shape
                val fb = o.floatBuffer
                val raw = FloatArray(fb.remaining()).also { fb.get(it) }
                // uscita (1,3,h,w) oppure (1,h,w,3)
                val chFirst = sh.size == 4 && sh[1] == 3L
                val oh = (if (chFirst) sh[2] else sh[sh.size - 3]).toInt(); val ow = (if (chFirst) sh[3] else sh[sh.size - 2]).toInt()
                val n = FloatArray(oh * ow * 3)
                for (q in 0 until oh * ow) {
                    val a: Float; val bb: Float; val c: Float
                    if (chFirst) { a = raw[q]; bb = raw[oh * ow + q]; c = raw[2 * oh * ow + q] } else { a = raw[q * 3]; bb = raw[q * 3 + 1]; c = raw[q * 3 + 2] }
                    val l = sqrt(a * a + bb * bb + c * c)
                    if (!l.isFinite() || l < 1e-6f) { n[q * 3] = Float.NaN; n[q * 3 + 1] = Float.NaN; n[q * 3 + 2] = Float.NaN }
                    else { n[q * 3] = a / l; n[q * 3 + 1] = bb / l; n[q * 3 + 2] = c / l }
                }
                // l'uscita copre lo stesso riquadro dell'ingresso, eventualmente a un'altra risoluzione
                val ostep = step * W / ow
                return NormalMap(ox, oy, ostep, ow, oh, n)
            }
        } finally { feeds.values.forEach { it.close() } }
    }

    companion object {
        /** Ordine di preferenza (chiavi di meta.json → normals). */
        // anche per le persone prima MoGe-2: al banco, sulla testa scansionata con la sua pelle vera, il viso le viene uguale a Sapiens
        // (errore 12,3° contro 11,4°, dettaglio 0,57 tutti e due), il resto del corpo meglio, e la licenza è libera
        val PEOPLE = listOf("moge_l", "moge_b", "sapiens", "moge")
        val OBJECTS = listOf("moge_l", "moge_b", "moge")
        fun label(key: String) = when (key) { "sapiens" -> "Sapiens (persone)"; "moge_l" -> "MoGe-2 grande"; "moge_b" -> "MoGe-2 media"; else -> "MoGe-2" }
    }
}
