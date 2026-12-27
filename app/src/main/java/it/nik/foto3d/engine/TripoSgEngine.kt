package it.nik.foto3d.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.util.BitSet
import java.util.Random
import it.nik.foto3d.mesh.FloatList
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * TripoSG (VAST-AI, licenza MIT) sul telefono, file convertiti da GitHub (release «triposg-v1»):
 *   image_encoder.onnx   immagine 224×224 → caratteristiche (DINOv2)
 *   transformer*.onnx    (latente, passo, caratteristiche) → velocità; si fanno N passi (flow matching)
 *   vae_latents.onnx     latente → «memoria» del decoder (una volta sola)
 *   vae_query.onnx       (punti, memoria) → valore dentro/fuori (positivo = dentro)
 * La superficie si cerca a strati: griglia rada ovunque, poi si infittisce SOLO vicino alla superficie
 * (stesso metodo di TripoSG originale): dettaglio a 384–512 senza interrogare decine di milioni di punti.
 */
class TripoSgEngine private constructor(ctx: Context) {
    val dir = File(ctx.filesDir, "triposg")
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    private fun f(n: String) = File(dir, n)
    val meta: JSONObject? get() = f("meta.json").takeIf { it.exists() }?.let { runCatching { JSONObject(it.readText()) }.getOrNull() }
    val hasFull: Boolean get() = f("transformer_fp32.onnx").exists() && f("transformer_fp32.onnx.data").exists()
    val hasFast: Boolean get() = f("transformer.onnx").exists() && f("transformer.onnx.data").exists()
    /** Trasformatore a 8 bit (pesi int8 per canale): fedeltà quasi uguale alla piena precisione con ~1/4 della memoria. */
    val hasQ8: Boolean get() = hasQ8n || (f("transformer_q8.onnx").exists() && f("transformer_q8.onnx.data").exists())
    /**
     * 8 bit «veloce»: stessi pesi int8 ma in MatMulNBits (blocchi da 32, calcolo a 8 bit, accuracy_level 4). ONNX
     * Runtime ≥ 1.2x lo esegue con i nuclei ARM i8mm/SME2 (KleidiAI) senza riportare i pesi a 32 bit a ogni passo,
     * mentre il vecchio 8 bit (DequantizeLinear + MatMul) calcola comunque a 32 bit. Se c'è, il livello Q8 usa questo.
     */
    val hasQ8n: Boolean get() = f("transformer_q8n.onnx").exists() && f("transformer_q8n.onnx.data").exists()
    /** Trasformatore a 16 bit (pesi int16 per canale): forma quasi identica alla piena precisione con ~metà memoria. */
    val hasQ16: Boolean get() = f("transformer_q16.onnx").exists() && f("transformer_q16.onnx.data").exists()
    val ready: Boolean get() = meta != null && f("image_encoder.onnx").exists() && f("vae_latents.onnx").exists() &&
        f("vae_query.onnx").exists() && (hasFull || hasFast || hasQ8 || hasQ16)

    /**
     * Come gira il trasformatore. LEAN = piena precisione «snella»: niente copia pre-impacchettata dei pesi
     * (restano mappati dal file, la memoria la gestisce il sistema come cache), niente arena e niente schema
     * di memoria, guida con/senza immagine in due chiamate da 1 invece di una da 2 (metà delle attivazioni).
     */
    enum class Tier(val file: String, val label: String, val lean: Boolean) {
        FP32("transformer_fp32.onnx", "piena precisione", false),
        FP32_LEAN("transformer_fp32.onnx", "piena precisione, modalità memoria ridotta", true),
        // 16 bit sempre in modalità snella: con arena, schema di memoria e guida in batch 2 il picco al caricamento
        // arrivava a ~1,7× i pesi (4,8 GB su 2,9) e HyperOS chiudeva l'app prima del primo passo
        Q16("transformer_q16.onnx", "16 bit (fedeltà quasi piena)", true),
        Q8("transformer_q8.onnx", "8 bit (alta fedeltà)", false),
        Q4("transformer.onnx", "4 bit (veloce)", false),
    }

    fun has(t: Tier) = when (t) { Tier.FP32, Tier.FP32_LEAN -> hasFull; Tier.Q16 -> hasQ16; Tier.Q8 -> hasQ8; Tier.Q4 -> hasFast }

    /** MB dei pesi di un livello (grafo + dati). */
    fun weightsMb(t: Tier): Long = (f(fileOf(t)).length() + f(fileOf(t) + ".data").length()) / 1_000_000

    /** File da caricare per un livello: per l'8 bit, quello veloce (MatMulNBits) se è stato scaricato. */
    fun fileOf(t: Tier): String = if (t == Tier.Q8 && hasQ8n) "transformer_q8n.onnx" else t.file

    val bounds: Float get() = meta?.optDouble("bounds", 1.005)?.toFloat() ?: 1.005f
    private val stepSign: Float get() = meta?.optDouble("step_sign", 1.0)?.toFloat() ?: 1f
    private val guidance: Float get() = meta?.optDouble("guidance", 7.0)?.toFloat() ?: 7f
    private val channels: Int get() = meta?.optInt("latent_channels", 64) ?: 64
    private val insidePositive: Boolean get() = meta?.optBoolean("inside_positive", true) ?: true
    /**
     * Sistema di riferimento. TripoSG lavora come glTF: Y su, davanti (verso chi ha scattato) +Z, destra della
     * foto +X. L'app lavora come TripoSR: chi scatta guarda da +X, destra della foto = +Y, Z su.
     * Tutto quello che esce da qui (griglia, interrogazioni) è già nel sistema dell'app: così colori dalle foto,
     * sagoma fedele, testa e mani a parte e stampa funzionano uguali per i due motori.
     * App (X, Y, Z) → TripoSG (x, y, z) = (Y, Z, X)  [rotazione, non specchio]
     */
    private fun toSg(p: FloatArray, from: Int, cnt: Int): FloatArray {
        val o = FloatArray(cnt * 3)
        for (q in 0 until cnt) {
            val a = (from + q) * 3
            o[q * 3] = p[a + 1]; o[q * 3 + 1] = p[a + 2]; o[q * 3 + 2] = p[a]
        }
        return o
    }

    private fun options(threads: Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 6), lean: Boolean = false) =
        OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(threads)
            if (lean) {
                // il pre-impacchettamento crea una SECONDA copia dei pesi (6 GB + 6 GB per la piena precisione):
                // è questa copia che faceva chiudere l'app. Senza, i pesi esterni restano mappati dal file.
                runCatching { addConfigEntry("session.disable_prepacking", "1") }
                // niente arena (non trattiene i blocchi liberati) e niente schema di memoria (non prealloca il picco)
                runCatching { setCPUArenaAllocator(false) }
                runCatching { setMemoryPatternOptimization(false) }
            } else if (accel == "xnnpack") {
                // XNNPACK (sperimentale): esegue moltiplicazioni e convoluzioni con codice ARM ottimizzato; quello che non
                // sa fare resta alla CPU normale. Se non parte, si resta sulla CPU senza errori. (Duplica i pesi: mai in LEAN.)
                runCatching { addXnnpack(mapOf("intra_op_num_threads" to threads.toString())) }
            }
        }

    private inline fun <T> session(name: String, lean: Boolean = false, block: (OrtSession) -> T): T {
        val s = env.createSession(f(name).path, options(lean = lean))
        try { return block(s) } finally { s.close() }
    }

    // ------------------------------------------------------------------ immagine
    /**
     * input = immagine 256×256 RGB 0..1 (HWC) col soggetto centrato su fondo bianco, margine 10% per lato
     * (come TripoSG). Il lettore originale porta il lato corto a 256 e ritaglia il centro 224×224.
     */
    fun pixels(input: FloatArray, size: Int): FloatArray {
        val im = meta?.optJSONObject("image")
        val crop = im?.optJSONArray("size")?.optInt(0, 224) ?: 224
        val mean = im?.optJSONArray("mean")?.let { a -> FloatArray(3) { a.optDouble(it, 0.0).toFloat() } } ?: floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = im?.optJSONArray("std")?.let { a -> FloatArray(3) { a.optDouble(it, 1.0).toFloat() } } ?: floatArrayOf(0.229f, 0.224f, 0.225f)
        val off = (size - crop) / 2
        val out = FloatArray(3 * crop * crop)
        for (c in 0 until 3) for (y in 0 until crop) for (x in 0 until crop) {
            val v = input[((y + off) * size + (x + off)) * 3 + c]
            out[c * crop * crop + y * crop + x] = (v - mean[c]) / std[c]
        }
        return out
    }

    class Cond(val data: FloatArray, val shape: LongArray)

    fun encode(px: FloatArray): Cond {
        val s = (meta?.optJSONObject("image")?.optJSONArray("size")?.optInt(0, 224) ?: 224).toLong()
        return session("image_encoder.onnx") { ses ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(px), longArrayOf(1, 3, s, s)).use { t ->
                Stop.run(ses, mapOf("pixel_values" to t)).use { r ->
                    val o = r[0] as OnnxTensor
                    val fb = o.floatBuffer
                    Cond(FloatArray(fb.remaining()).also { fb.get(it) }, o.info.shape)
                }
            }
        }
    }

    /** «Impronta» di più immagini con una sola sessione: primo gettone del lettore, normalizzato (per la libreria). */
    fun embeddings(pxs: List<FloatArray>): List<FloatArray> {
        val sz = (meta?.optJSONObject("image")?.optJSONArray("size")?.optInt(0, 224) ?: 224).toLong()
        return session("image_encoder.onnx") { ses ->
            pxs.map { px ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(px), longArrayOf(1, 3, sz, sz)).use { t ->
                    Stop.run(ses, mapOf("pixel_values" to t)).use { r ->
                        val o = r[0] as OnnxTensor
                        val dim = o.info.shape.last().toInt()
                        val fb = o.floatBuffer
                        val e = FloatArray(dim); fb.get(e, 0, dim)
                        var n = 0f; for (v in e) n += v * v
                        n = kotlin.math.sqrt(n).coerceAtLeast(1e-6f)
                        for (k in e.indices) e[k] /= n
                        e
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ campionamento (la forma)
    /** sigma_i da 1 a 0 (rectified flow, shift 1): stessi valori del campionatore originale. */
    private fun sigmas(steps: Int): FloatArray {
        meta?.optJSONObject("schedule")?.optJSONObject(steps.toString())?.optJSONArray("sigmas")?.let { a ->
            if (a.length() == steps + 1) return FloatArray(a.length()) { a.getDouble(it).toFloat() }
        }
        return FloatArray(steps + 1) { if (it == steps) 0f else 1f - it.toFloat() / steps }
    }

    /**
     * Latente della forma: [tokens × canali]. full = trasformatore a piena precisione (il più fedele),
     * altrimenti la versione ridotta. progress(passo fatto, totale).
     */
    /**
     * cfgFrac: la guida «con/senza immagine» (due valutazioni) si fa solo nella prima parte dei passi, dove
     * si decide la forma; gli ultimi passi rifiniscono e bastano con l'immagine (quasi metà del lavoro in meno).
     * Se il trasformatore accetta batch 2, con e senza immagine vanno in una sola chiamata.
     */
    /**
     * I passi della forma. Ogni passo dipende solo dal latente del passo prima (niente caso dopo il primo):
     * con [start] e [startStep] si riparte esattamente da dove si era arrivati, e [checkpoint] riceve il
     * latente dopo ogni passo per salvarlo (ripresa dopo una chiusura dell'app).
     */
    fun sample(cond: Cond, tokens: Int, steps: Int, seed: Long, tier: Tier, cfgFrac: Float = 1f,
               startStep: Int = 0, start: FloatArray? = null, checkpoint: ((Int, FloatArray) -> Unit)? = null,
               preview: ((Int, FloatArray) -> Unit)? = null, previewEvery: Int = 8,
               progress: (Int, Int) -> Unit): FloatArray {
        val c = channels
        val rnd = Random(seed)
        val x = if (start != null && start.size == tokens * c) start.copyOf() else FloatArray(tokens * c) { rnd.nextGaussian().toFloat() }
        val from = if (start != null && start.size == tokens * c) startStep.coerceIn(0, steps) else 0
        val sig = sigmas(steps)
        withStepper(cond, tokens, steps, tier, cfgFrac) { step ->
            val n = x.size
            val ve = FloatArray(n)  // velocità usata al passo (con la guida già applicata)
            for (i in from until steps) {
                step(x, i, ve)
                checkpoint?.invoke(i + 1, x)
                // anteprima: dove arriverebbe la forma proseguendo dritti fino alla fine (stima del pulito)
                if (preview != null && i + 1 < steps && (i + 1) % previewEvery.coerceAtLeast(1) == 0) {
                    val rest = stepSign * sig[i + 1]
                    preview(i + 1, FloatArray(n) { x[it] + rest * ve[it] })
                }
                progress(i + 1, steps)
            }
        }
        return x
    }

    /** Una variante dopo i primi passi: latente a metà strada (per proseguire) e stima della forma finale. */
    class Partial(val seed: Long, val x: FloatArray, val clean: FloatArray)

    /**
     * «Varianti ×N»: con il trasformatore caricato una volta sola, ogni seme fa i primi [stopAt] passi (dove si decide
     * la forma) e restituisce latente e stima della forma finale. Chi vince riparte con sample(start = x,
     * startStep = stopAt): stessi passi, stesso risultato che avrebbe dato una generazione intera con quel seme.
     */
    fun screen(cond: Cond, tokens: Int, steps: Int, seeds: List<Long>, stopAt: Int, tier: Tier, cfgFrac: Float = 1f,
               progress: (Int, Int) -> Unit): List<Partial> {
        val c = channels
        val sig = sigmas(steps)
        val k = stopAt.coerceIn(1, steps)
        val out = ArrayList<Partial>()
        withStepper(cond, tokens, steps, tier, cfgFrac) { step ->
            seeds.forEachIndexed { v, seed ->
                val rnd = Random(seed)
                val x = FloatArray(tokens * c) { rnd.nextGaussian().toFloat() }
                val ve = FloatArray(x.size)
                for (i in 0 until k) { step(x, i, ve); progress(v * k + i + 1, seeds.size * k) }
                val rest = stepSign * sig[k]
                out.add(Partial(seed, x, FloatArray(x.size) { x[it] + rest * ve[it] }))
            }
        }
        return out
    }

    /**
     * Apre il trasformatore e passa a [block] la funzione «un passo»: step(x, i, ve) aggiorna x sul posto e lascia in
     * ve la velocità usata. cfgFrac: la guida «con/senza immagine» (due valutazioni) si fa solo nella prima parte dei
     * passi, dove si decide la forma. Se il trasformatore accetta batch 2, con e senza immagine vanno in una chiamata.
     */
    private fun withStepper(cond: Cond, tokens: Int, steps: Int, tier: Tier, cfgFrac: Float,
                            block: ((FloatArray, Int, FloatArray) -> Unit) -> Unit) {
        val c = channels
        val sig = sigmas(steps)
        val nCfg = kotlin.math.ceil(steps * cfgFrac.coerceIn(0.05f, 1f)).toInt().coerceIn(1, steps)
        val t0 = if (has(tier)) tier else listOf(Tier.Q16, Tier.Q8, Tier.Q4, Tier.FP32_LEAN).first { has(it) }
        // la versione veloce nuova e la piena precisione nuova accettano batch 2 (meta.json lo dice);
        // in modalità snella due chiamate da 1: le attivazioni del passo si dimezzano
        val batch2 = meta?.optBoolean("batch_dynamic", false) == true && !t0.lean
        val half = cond.data.size
        val cond2 = FloatArray(half * 2).also { System.arraycopy(cond.data, 0, it, half, half) }  // [senza, con]
        val shape2 = cond.shape.copyOf().also { it[0] = 2 }
        val shapeX = longArrayOf(1, tokens.toLong(), c.toLong())
        val shapeX2 = longArrayOf(2, tokens.toLong(), c.toLong())
        val g = guidance
        // pesi compatti (16 bit): il grafo col giusto ordine, così non si rileggono dalla flash a ogni passo
        session(OnnxOrder.ready(f(fileOf(t0))).name, t0.lean) { ses ->
            fun runT(lat: FloatArray, ls: LongArray, ts: FloatArray, cnd: OnnxTensor): FloatArray =
                OnnxTensor.createTensor(env, FloatBuffer.wrap(lat), ls).use { tx ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(ts), longArrayOf(ts.size.toLong())).use { tt ->
                        Stop.run(ses, mapOf("latents" to tx, "timestep" to tt, "cond" to cnd)).use { r -> floats(r[0] as OnnxTensor) }
                    }
                }
            OnnxTensor.createTensor(env, FloatBuffer.wrap(cond.data), cond.shape).use { tc ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(half)), cond.shape).use { tu ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(cond2), shape2).use { tc2 ->
                        block { x, i, ve ->
                            val n = x.size
                            val t = sig[i] * 1000f
                            val dt = stepSign * (sig[i] - sig[i + 1])
                            if (i < nCfg) {
                                if (batch2) {
                                    val xx = FloatArray(n * 2); System.arraycopy(x, 0, xx, 0, n); System.arraycopy(x, 0, xx, n, n)
                                    val v = runT(xx, shapeX2, floatArrayOf(t, t), tc2)
                                    for (k in 0 until n) ve[k] = v[k] + g * (v[n + k] - v[k])
                                } else {
                                    val vc = runT(x, shapeX, floatArrayOf(t), tc)
                                    val vu = runT(x, shapeX, floatArrayOf(t), tu)
                                    for (k in 0 until n) ve[k] = vu[k] + g * (vc[k] - vu[k])
                                }
                            } else {
                                val v = runT(x, shapeX, floatArrayOf(t), tc)
                                System.arraycopy(v, 0, ve, 0, n)
                            }
                            for (k in 0 until n) x[k] += dt * ve[k]
                        }
                    }
                }
            }
        }
    }

    /** Occupazione res³ di un latente (positivo = dentro), coordinate dell'app: serve al confronto delle varianti. */
    fun occupancy(latent: FloatArray, res: Int = 49): FloatArray {
        val b = bounds
        val step = 2f * b / (res - 1)
        val pts = FloatArray(res * res * res * 3)
        var q = 0
        for (k in 0 until res) for (j in 0 until res) for (i in 0 until res) {
            pts[q++] = -b + i * step; pts[q++] = -b + j * step; pts[q++] = -b + k * step
        }
        return Query(memory(latent)).use { it.values(pts) }
    }

    private fun floats(t: OnnxTensor): FloatArray { val fb = t.floatBuffer; return FloatArray(fb.remaining()).also { fb.get(it) } }

    // ------------------------------------------------------------------ decoder
    /** Memoria del decoder per un latente (si calcola una volta, poi si interrogano i punti). */
    class Memory(val data: List<FloatArray>, val shapes: List<LongArray>, val names: List<String>)

    fun memory(latent: FloatArray): Memory {
        val tokens = latent.size / channels
        return session("vae_latents.onnx") { ses ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(latent), longArrayOf(1, tokens.toLong(), channels.toLong())).use { t ->
                Stop.run(ses, mapOf("latents" to t)).use { r ->
                    val names = ArrayList<String>(); val data = ArrayList<FloatArray>(); val shapes = ArrayList<LongArray>()
                    for (e in r) { names.add(e.key); val o = e.value as OnnxTensor; data.add(floats(o)); shapes.add(o.info.shape) }
                    Memory(data, shapes, names)
                }
            }
        }
    }

    /** Interroga molti punti (coordinate dell'app) con una sola sessione aperta. Valori: positivo = dentro. */
    inner class Query(private val mem: Memory) : AutoCloseable {
        private val ses = env.createSession(f("vae_query.onnx").path, options())
        private val memT = mem.data.indices.map { OnnxTensor.createTensor(env, FloatBuffer.wrap(mem.data[it]), mem.shapes[it]) }
        private val sign = if (insidePositive) 1f else -1f
        // l'attenzione su 2048 «gettoni» costa memoria per punto: blocchi moderati
        private val chunk = 8192

        fun values(pts: FloatArray, progress: (Float) -> Unit = {}): FloatArray {
            val n = pts.size / 3
            val out = FloatArray(n)
            var s = 0
            while (s < n) {
                val cnt = min(chunk, n - s)
                OnnxTensor.createTensor(env, FloatBuffer.wrap(toSg(pts, s, cnt)), longArrayOf(1, cnt.toLong(), 3)).use { pt ->
                    val inputs = HashMap<String, OnnxTensor>()
                    inputs["points"] = pt
                    mem.names.forEachIndexed { i, nm -> inputs[nm] = memT[i] }
                    Stop.run(ses, inputs).use { r -> (r[0] as OnnxTensor).floatBuffer.get(out, s, cnt) }
                }
                if (sign < 0) for (k in s until s + cnt) out[k] = -out[k]
                s += cnt
                progress(s.toFloat() / n)
            }
            return out
        }

        override fun close() { memT.forEach { it.close() }; ses.close() }
    }

    /**
     * Griglia n³ (n = 8·m + 1) sul cubo [-bounds, bounds]³, indice i + n·(j + n·k) con (i, j, k) = (X, Y, Z)
     * dell'app, valori positivi dentro.
     * Prima ogni S-esimo punto (S = 4 o 2), poi a metà passo solo nelle celle vicine alla superficie;
     * il resto si riempie per interpolazione (lontano dalla superficie conta solo il segno).
     */
    fun grid(q: Query, n: Int, progress: (String, Float) -> Unit): FloatArray = grid({ p, pr -> q.values(p, pr) }, n, progress)

    /** Come sopra, con una funzione qualsiasi al posto del decoder (per esempio il campo con le teste innestate). */
    fun grid(values: (FloatArray, (Float) -> Unit) -> FloatArray, n: Int, progress: (String, Float) -> Unit): FloatArray {
        require((n - 1) % 8 == 0) { "griglia $n: serve 8·m + 1" }
        val b = bounds
        val step = 2f * b / (n - 1)
        val g = FloatArray(n * n * n)
        val known = BitSet(n * n * n)
        fun id(i: Int, j: Int, k: Int) = i + n * (j + n * k)

        // passo iniziale: griglia densa di circa 65 punti per lato (prima ~129: 8 volte più punti, quasi tutti
        // nel vuoto). Il dettaglio poi si calcola solo vicino alla superficie, livello per livello.
        var s = 1
        while ((n - 1) / (s * 2) >= coarseTarget && (n - 1) % (s * 2) == 0) s *= 2
        val S = s

        fun evaluate(list: IntArray, count: Int, label: String) {
            val pts = FloatArray(count * 3)
            for (q2 in 0 until count) {
                val p = list[q2]; val i = p % n; val j = (p / n) % n; val k = p / (n * n)
                pts[q2 * 3] = -b + i * step; pts[q2 * 3 + 1] = -b + j * step; pts[q2 * 3 + 2] = -b + k * step
            }
            val v = values(pts) { progress(label, it) }
            for (q2 in 0 until count) { g[list[q2]] = v[q2]; known.set(list[q2]) }
        }

        run {
            val m = (n - 1) / S + 1
            val list = IntArray(m * m * m); var c = 0
            for (k in 0 until n step S) for (j in 0 until n step S) for (i in 0 until n step S) list[c++] = id(i, j, k)
            evaluate(list, c, "Forma grezza (${m}³)…")
        }

        while (s > 1) {
            val h = s / 2
            val band = 1.0f + 0.75f * h  // vicino alla superficie (o a parti sottili) si calcola davvero
            val m = (n - 1) / s
            val queued = BitSet(n * n * n)
            var list = IntArray(1 shl 16); var c = 0
            // celle da rifinire: attraversate dalla superficie o vicine
            val hot = BooleanArray(m * m * m)
            for (ck in 0 until m) for (cj in 0 until m) for (ci in 0 until m) {
                val i0 = ci * s; val j0 = cj * s; val k0 = ck * s
                var mn = Float.MAX_VALUE; var pos = false; var neg = false
                for (dz in 0..1) for (dy in 0..1) for (dx in 0..1) {
                    val v = g[id(i0 + dx * s, j0 + dy * s, k0 + dz * s)]
                    if (v > 0) pos = true else neg = true
                    mn = min(mn, abs(v))
                }
                if ((pos && neg) || mn < band) hot[ci + m * (cj + m * ck)] = true
            }
            // al primo livello (il più grossolano) si allarga di una cella in tutte le direzioni: una parte sottile
            // (dito, orecchio, bordo) che cade fra due punti grezzi viene comunque ripresa al livello dopo
            if (s == S) {
                val src = hot.copyOf()
                for (ck in 0 until m) for (cj in 0 until m) for (ci in 0 until m) {
                    if (!src[ci + m * (cj + m * ck)]) continue
                    for (dz in -1..1) for (dy in -1..1) for (dx in -1..1) {
                        val a = ci + dx; val bq = cj + dy; val cq = ck + dz
                        if (a in 0 until m && bq in 0 until m && cq in 0 until m) hot[a + m * (bq + m * cq)] = true
                    }
                }
            }
            for (ck in 0 until m) for (cj in 0 until m) for (ci in 0 until m) {
                if (!hot[ci + m * (cj + m * ck)]) continue
                val i0 = ci * s; val j0 = cj * s; val k0 = ck * s
                for (dz in 0..2) for (dy in 0..2) for (dx in 0..2) {
                    val p = id(i0 + dx * h, j0 + dy * h, k0 + dz * h)
                    if (known.get(p) || queued.get(p)) continue
                    queued.set(p)
                    if (c == list.size) list = list.copyOf(list.size * 2)
                    list[c++] = p
                }
            }
            val res = (n - 1) / h + 1
            evaluate(list, c, "Dettaglio vicino alla superficie (${res}³)…")
            // tutto il resto a passo h: media degli angoli della cella (interpolazione esatta a metà)
            for (k in 0 until n step h) for (j in 0 until n step h) for (i in 0 until n step h) {
                val p = id(i, j, k)
                if (known.get(p)) continue
                val oi = (i / h) % 2 == 1; val oj = (j / h) % 2 == 1; val ok = (k / h) % 2 == 1
                var sum = 0f; var cnt = 0
                for (a in if (oi) intArrayOf(-h, h) else intArrayOf(0))
                    for (bb in if (oj) intArrayOf(-h, h) else intArrayOf(0))
                        for (cc in if (ok) intArrayOf(-h, h) else intArrayOf(0)) { sum += g[id(i + a, j + bb, k + cc)]; cnt++ }
                g[p] = sum / cnt
                known.set(p)
            }
            s = h
        }
        return g
    }

    /**
     * Anteprima leggera: superficie stimata di un latente su una griglia rada (res³, solo il segno), come nuvola di
     * punti in coordinate dell'app. Al massimo maxPts punti.
     */
    fun previewPoints(latent: FloatArray, res: Int = 33, maxPts: Int = 5000): FloatArray {
        val b = bounds
        val step = 2f * b / (res - 1)
        val pts = FloatArray(res * res * res * 3)
        var q = 0
        for (k in 0 until res) for (j in 0 until res) for (i in 0 until res) {
            pts[q++] = -b + i * step; pts[q++] = -b + j * step; pts[q++] = -b + k * step
        }
        val v = Query(memory(latent)).use { it.values(pts) }
        fun id(i: Int, j: Int, k: Int) = i + res * (j + res * k)
        val out = FloatList(4096)
        for (k in 0 until res) for (j in 0 until res) for (i in 0 until res) {
            val a = v[id(i, j, k)]
            if (a <= 0f) continue
            // punto di superficie: dentro con almeno un vicino fuori, spostato verso il confine
            for ((di, dj, dk) in NB) {
                val ii = i + di; val jj = j + dj; val kk = k + dk
                if (ii !in 0 until res || jj !in 0 until res || kk !in 0 until res) continue
                val c = v[id(ii, jj, kk)]
                if (c > 0f) continue
                val t = a / (a - c)
                out.add(-b + (i + t * di) * step); out.add(-b + (j + t * dj) * step); out.add(-b + (k + t * dk) * step)
            }
        }
        val all = out.toArray()
        val cnt = all.size / 3
        if (cnt <= maxPts) return all
        val r = Random(7)
        val o = FloatArray(maxPts * 3)
        for (p in 0 until maxPts) { val s2 = r.nextInt(cnt); System.arraycopy(all, s2 * 3, o, p * 3, 3) }
        return o
    }

    companion object {
        private val NB = listOf(Triple(1, 0, 0), Triple(-1, 0, 0), Triple(0, 1, 0), Triple(0, -1, 0), Triple(0, 0, 1), Triple(0, 0, -1))

        /** "cpu" o "xnnpack" (Opzioni → Velocità). */
        @Volatile var accel: String = "cpu"

        @Volatile private var inst: TripoSgEngine? = null
        fun get(ctx: Context): TripoSgEngine = inst ?: synchronized(this) {
            inst ?: TripoSgEngine(ctx.applicationContext).also { inst = it }
        }

        /** Punti per lato della griglia grezza di partenza (poi solo vicino alla superficie). */
        @Volatile var coarseTarget: Int = 64

        /** Risoluzioni ammesse (8·m + 1). */
        val RESOLUTIONS = listOf(257, 385, 513)
    }
}
