package it.nik.foto3d.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Random
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Generatore di immagini sul telefono, offline: SDXS-512-DreamShaper (un solo passo).
 * testo → tokenizzatore CLIP → text_encoder → UNet (1 passo) → decoder TAESD → immagine 512×512.
 * I numeri del campionatore arrivano da meta.json (calcolati da GitHub sul campionatore originale).
 */
class ImageEngine private constructor(ctx: Context) {
    val dir = File(ctx.filesDir, "immagini_modello")
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var tokenizer: ClipTokenizer? = null

    val meta: JSONObject? get() = File(dir, "meta.json").takeIf { it.exists() }?.let { JSONObject(it.readText()) }
    val ready: Boolean get() = meta?.optJSONObject("files")?.keys()?.asSequence()?.all { File(dir, it).exists() } == true

    /** Decoder di qualità (facoltativo): stesso latente, immagine più nitida. */
    val hqMeta: JSONObject? get() = File(dir, "hq.json").takeIf { it.exists() }?.let { JSONObject(it.readText()) }
    val hqReady: Boolean get() = hqMeta?.let { File(dir, it.optString("file", "vae_decoder_hq.onnx")).exists() } == true

    /** Generatore «qualità» (facoltativo): LCM-DreamShaper, 4–8 passi, stessi decoder. */
    val lcmMeta: JSONObject? get() = File(dir, "lcm.json").takeIf { it.exists() }?.let { JSONObject(it.readText()) }
    val lcmReady: Boolean get() = (ready || hqReady) &&
        lcmMeta?.optJSONObject("files")?.keys()?.asSequence()?.all { File(dir, it).exists() } == true
    /** Numeri di passi disponibili (dalle tabelle calcolate da GitHub). */
    val lcmSteps: List<Int> get() = lcmMeta?.optJSONObject("schedules")?.keys()?.asSequence()
        ?.mapNotNull { it.toIntOrNull() }?.sorted()?.toList().orEmpty()
    private var lcmTokenizer: ClipTokenizer? = null

    private fun options() = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 6))
    }

    @Synchronized fun reset() { tokenizer = null; lcmTokenizer = null }

    @Synchronized private fun tok(m: JSONObject): ClipTokenizer = tokenizer ?: ClipTokenizer(
        File(dir, "vocab.json"), File(dir, "merges.txt"), m.getInt("bos"), m.getInt("eos"), m.getInt("pad"),
        m.optInt("context_len", 77),
    ).also { tokenizer = it }

    /** Controlla che il tokenizzatore dia gli stessi numeri dell'originale. Null se va tutto bene. */
    fun selfTest(): String? {
        val m = meta ?: return "modello non installato"
        val tests = m.optJSONArray("token_tests") ?: return null
        val t = tok(m)
        for (i in 0 until tests.length()) {
            val o = tests.getJSONObject(i)
            val want = o.getJSONArray("token").let { a -> IntArray(a.length()) { a.getInt(it) } }
            val got = t.encode(o.getString("testo"))
            if (!want.contentEquals(got)) return "tokenizzatore diverso su «${o.getString("testo")}»"
        }
        return null
    }

    /**
     * Testo → stati del codificatore, con i pesi alla Automatic1111: ogni token moltiplicato per il suo peso,
     * poi tutto riportato alla media di prima (così il peso cambia l'importanza relativa, non la «forza» totale).
     */
    private fun encodeText(s: OrtSession, t: ClipTokenizer, text: String, ctxLen: Int): FloatArray {
        val (ids, ws) = t.encodeWeighted(PromptParser.weights(text))
        val hidden = OnnxTensor.createTensor(env, LongBuffer.wrap(ids.map { it.toLong() }.toLongArray()), longArrayOf(1, ctxLen.toLong())).use { tt ->
            s.run(mapOf("input_ids" to tt)).use { r -> (r[0] as OnnxTensor).floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } } }
        }
        if (ws.all { it == 1f }) return hidden
        val dim = hidden.size / ctxLen
        val mean0 = hidden.average()
        for (k in 0 until ctxLen) { val w = ws[k]; if (w != 1f) for (d in 0 until dim) hidden[k * dim + d] *= w }
        val mean1 = hidden.average()
        if (mean1 != 0.0 && mean0.isFinite() && mean1.isFinite()) {
            val f = (mean0 / mean1).toFloat()
            for (i in hidden.indices) hidden[i] *= f
        }
        return hidden
    }

    /** Genera un'immagine. progress: 0..1 con il nome della fase.
     *  negative = cose da evitare (vuoto = niente guida negativa); negScale = quanto allontanarsene. */
    @Synchronized fun generate(prompt: String, seed: Long, hq: Boolean = false, negative: String = "", negScale: Float = 0.7f,
                               progress: (Float, String) -> Unit): Bitmap {
        val m = meta ?: throw IllegalStateException("Modello per le immagini non installato")
        val lat = m.optInt("latent", 64)
        val ctxLen = m.optInt("context_len", 77)
        val ctxDim = m.optInt("context_dim", 768)

        // 1. testo → embedding (il text encoder si carica, si usa e si libera: la memoria serve all'UNet)
        progress(0.05f, "Leggo il testo…")
        val useNeg = negative.isNotBlank() && negScale > 0f
        var hiddenNeg: FloatArray? = null
        val hidden = env.lightSession(File(dir, "text_encoder.onnx"), options(), lean = true).use { s ->
            if (useNeg) hiddenNeg = encodeText(s, tok(m), negative, ctxLen)
            encodeText(s, tok(m), prompt, ctxLen)
        }

        // 2. rumore iniziale (ripetibile con lo stesso seme)
        val n = 4 * lat * lat
        val rnd = Random(seed)
        val sigma = m.optDouble("init_noise_sigma", 1.0).toFloat()
        val x = FloatArray(n) { (rnd.nextGaussian() * sigma).toFloat() }

        // 3. un passo di UNet: previsione del rumore, poi x0 = a·x + b·eps
        progress(0.25f, "Disegno…")
        val inScale = m.optDouble("input_scale", 1.0).toFloat()
        val xin = FloatArray(n) { x[it] * inScale }
        val eps = env.lightSession(File(dir, "unet.onnx"), options(), lean = true).use { s ->
            fun unet1(ctx: FloatArray): FloatArray =
                OnnxTensor.createTensor(env, FloatBuffer.wrap(xin), longArrayOf(1, 4, lat.toLong(), lat.toLong())).use { xs ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(m.getDouble("timestep").toFloat())), longArrayOf(1)).use { ts ->
                        OnnxTensor.createTensor(env, FloatBuffer.wrap(ctx), longArrayOf(1, ctxLen.toLong(), ctxDim.toLong())).use { cs ->
                            s.run(mapOf("sample" to xs, "timestep" to ts, "context" to cs)).use { r ->
                                (r[0] as OnnxTensor).floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } }
                            }
                        }
                    }
                }
            val pos = unet1(hidden)
            val hn = hiddenNeg
            if (hn != null) {
                // guida negativa: ci si allontana da ciò che il testo negativo farebbe disegnare
                progress(0.5f, "Tolgo ciò che hai escluso…")
                val neg = unet1(hn)
                FloatArray(pos.size) { pos[it] + negScale * (pos[it] - neg[it]) }
            } else pos
        }
        val a = m.getDouble("x_coef").toFloat()
        val b = m.getDouble("eps_coef").toFloat()
        val x0raw = FloatArray(n) { a * x[it] + b * eps[it] }

        // 4. dal latente all'immagine
        progress(0.8f, if (hq && hqReady) "Sviluppo in alta qualità…" else "Sviluppo l'immagine…")
        val bmp = decodeLatent(x0raw, lat, hq, m.optDouble("vae_scaling", 1.0).toFloat())
        progress(1f, "Fatto")
        return bmp
    }

    /**
     * Latente (spazio dell'UNet, non ancora diviso) → immagine. Decoder di qualità se richiesto e presente
     * (se manca memoria, quello piccolo). tinyScaling = divisore del decoder piccolo (da meta.json).
     */
    private fun decodeLatent(x0raw: FloatArray, lat: Int, hq: Boolean, tinyScaling: Float): Bitmap {
        val n = x0raw.size
        fun decode(file: File, scaling: Float): Pair<FloatArray, LongArray> {
            val x0 = FloatArray(n) { x0raw[it] / scaling }
            return env.lightSession(file, options(), lean = true).use { s ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(x0), longArrayOf(1, 4, lat.toLong(), lat.toLong())).use { t ->
                    s.run(mapOf("latent" to t)).use { r ->
                        val out = r[0] as OnnxTensor
                        Pair(out.floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } }, out.info.shape)
                    }
                }
            }
        }
        val img = if (hq && hqReady) {
            val hm = hqMeta!!
            try { decode(File(dir, hm.optString("file", "vae_decoder_hq.onnx")), hm.optDouble("vae_scaling", 0.18215).toFloat()) }
            catch (e: Throwable) { if (e is OutOfMemoryError) System.gc(); decode(File(dir, "vae_decoder.onnx"), tinyScaling) }
        } else decode(File(dir, "vae_decoder.onnx"), tinyScaling)
        val (px, shape) = img
        val h = shape[2].toInt(); val w = shape[3].toInt()
        val plane = w * h
        val argb = IntArray(plane) { i ->
            fun c(ch: Int) = ((px[ch * plane + i] / 2f + 0.5f).coerceIn(0f, 1f) * 255f).roundToInt()
            (0xFF shl 24) or (c(0) shl 16) or (c(1) shl 8) or c(2)
        }
        return Bitmap.createBitmap(argb, w, h, Bitmap.Config.ARGB_8888)
    }

    /**
     * Generatore qualità (LCM): stessi passi del campionatore originale, coefficienti da lcm.json.
     * Per ogni passo: eps = UNet(x, t, testo, guida); den = a·x + b·eps; x = c·den + d·rumore (all'ultimo x = den).
     */
    @Synchronized fun generateLcm(prompt: String, seed: Long, steps: Int, hq: Boolean, negative: String = "", negScale: Float = 1f,
                                  progress: (Float, String) -> Unit): Bitmap {
        val m = lcmMeta ?: throw IllegalStateException("Generatore qualità non installato")
        val lat = m.optInt("latent", 64)
        val ctxLen = m.optInt("context_len", 77)
        val ctxDim = m.optInt("context_dim", 768)
        val sch = m.getJSONObject("schedules").let { all ->
            all.optJSONObject(steps.toString()) ?: all.getJSONObject(m.optInt("default_steps", 4).toString())
        }
        fun arr(k: String) = sch.getJSONArray(k).let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }
        val ts = arr("timesteps"); val ca = arr("a"); val cb = arr("b"); val cc = arr("c"); val cd = arr("d")
        val nSteps = ts.size
        val w = m.getJSONArray("w_embedding").let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }

        progress(0.03f, "Leggo il testo…")
        val t = lcmTokenizer ?: ClipTokenizer(File(dir, "vocab_lcm.json"), File(dir, "merges_lcm.txt"),
            m.getInt("bos"), m.getInt("eos"), m.getInt("pad"), ctxLen).also { lcmTokenizer = it }
        val useNeg = negative.isNotBlank() && negScale > 0f
        var hiddenNeg: FloatArray? = null
        val hidden = env.lightSession(File(dir, "text_encoder_lcm.onnx"), options(), lean = true).use { s ->
            if (useNeg) hiddenNeg = encodeText(s, t, negative, ctxLen)
            encodeText(s, t, prompt, ctxLen)
        }

        val n = 4 * lat * lat
        val rnd = Random(seed)
        val sigma = m.optDouble("init_noise_sigma", 1.0).toFloat()
        var x = FloatArray(n) { (rnd.nextGaussian() * sigma).toFloat() }
        progress(0.08f, "Carico il disegnatore…")
        env.lightSession(File(dir, "unet_lcm.onnx"), options(), lean = true).use { s ->
            val hn = hiddenNeg
            val csNeg = hn?.let { OnnxTensor.createTensor(env, FloatBuffer.wrap(it), longArrayOf(1, ctxLen.toLong(), ctxDim.toLong())) }
            try {
            OnnxTensor.createTensor(env, FloatBuffer.wrap(hidden), longArrayOf(1, ctxLen.toLong(), ctxDim.toLong())).use { cs ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(w), longArrayOf(1, w.size.toLong())).use { ws ->
                    for (i in 0 until nSteps) {
                        progress(0.1f + 0.7f * i / nSteps, "Disegno: passo ${i + 1} di $nSteps…")
                        fun unet(ctx: OnnxTensor): FloatArray =
                            OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 4, lat.toLong(), lat.toLong())).use { xs ->
                                OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(ts[i])), longArrayOf(1)).use { tsT ->
                                    s.run(mapOf("sample" to xs, "timestep" to tsT, "context" to ctx, "wcond" to ws)).use { r ->
                                        (r[0] as OnnxTensor).floatBuffer.let { fb -> FloatArray(fb.remaining()).also { fb.get(it) } }
                                    }
                                }
                            }
                        val epsPos = unet(cs)
                        // guida negativa sopra quella già «distillata» nel modello: si allontana da ciò che è escluso
                        val eps = if (csNeg != null) {
                            val en = unet(csNeg)
                            FloatArray(n) { epsPos[it] + negScale * (epsPos[it] - en[it]) }
                        } else epsPos
                        val a = ca[i]; val b = cb[i]
                        val den = FloatArray(n) { a * x[it] + b * eps[it] }
                        x = if (i < nSteps - 1) {
                            val c = cc[i]; val d = cd[i]
                            FloatArray(n) { c * den[it] + d * rnd.nextGaussian().toFloat() }
                        } else den
                    }
                }
            }
            } finally { csNeg?.close() }
        }

        progress(0.82f, if (hq && hqReady) "Sviluppo in alta qualità…" else "Sviluppo l'immagine…")
        // il decoder piccolo (TAESD) legge i latenti così come sono; quello di qualità li divide da sé
        val tiny = meta?.optDouble("vae_scaling", 1.0)?.toFloat() ?: 1f
        val bmp = decodeLatent(x, lat, hq || !ready, tiny)
        progress(1f, "Fatto")
        return bmp
    }

    companion object {
        /** Memoria di lavoro per un'immagine (MB, misurata su ARM: generatore di qualità o decoder di qualità). */
        const val NEED_MB = 1000L

        @Volatile private var inst: ImageEngine? = null
        fun get(ctx: Context): ImageEngine = inst ?: synchronized(this) {
            inst ?: ImageEngine(ctx.applicationContext).also { inst = it }
        }

        /** Testo per il 3D: una statuina intera su fondo bianco; gruppo solo se si chiedono più soggetti. */
        /** Un oggetto da aggiungere a un modello (cappello, borsa, ali…): solo lui, intero, su fondo bianco. */
        fun forObject(prompt: String): String =
            prompt.trim().trimEnd('.', ',') + ", a single object alone, isolated, the whole object entirely visible, " +
                "centered, plain white background, soft studio lighting, 3d render"

        /** Traduzione minima italiano → inglese delle parole più usate per gli oggetti (il generatore capisce l'inglese). */
        fun toEnglish(text: String): String {
            var t = " " + text.lowercase() + " "
            IT_EN.forEach { (it_, en) -> t = t.replace(Regex("(?<=[^\\p{L}])" + Regex.escape(it_) + "(?=[^\\p{L}])"), en) }
            return t.trim()
        }

        private val IT_EN = listOf(
            "cappello da cowboy" to "cowboy hat", "cappello a cilindro" to "top hat", "cappello da strega" to "witch hat",
            "cappellino" to "cap", "cappello" to "hat", "berretto" to "beanie", "corona" to "crown", "elmo" to "helmet",
            "occhiali da sole" to "sunglasses", "occhiali" to "glasses", "sciarpa" to "scarf", "collana" to "necklace",
            "cravatta" to "tie", "papillon" to "bow tie", "borsetta" to "handbag", "borsa" to "bag", "zaino" to "backpack",
            "valigia" to "suitcase", "ali di angelo" to "angel wings", "ali di farfalla" to "butterfly wings", "ali" to "wings",
            "mantello" to "cape", "spada" to "sword", "scudo" to "shield", "bastone" to "staff", "bacchetta magica" to "magic wand",
            "bacchetta" to "wand", "ombrello" to "umbrella", "chitarra" to "guitar", "palla" to "ball", "pallone" to "football",
            "fiore" to "flower", "fiori" to "flowers", "mazzo di fiori" to "bouquet of flowers", "tazza" to "mug", "libro" to "book",
            "cuore" to "heart", "stella" to "star", "scarpe" to "shoes", "scarpa" to "shoe", "stivali" to "boots", "cintura" to "belt",
            "orecchini" to "earrings", "lanterna" to "lantern", "torcia" to "torch", "candela" to "candle", "regalo" to "gift box",
            "palloncino" to "balloon", "gelato" to "ice cream", "mela" to "apple", "carota" to "carrot", "osso" to "bone",
            "corna" to "horns", "aureola" to "halo", "fiocco" to "bow", "maschera" to "mask", "pipa" to "pipe",
            "rosso" to "red", "rossa" to "red", "blu" to "blue", "azzurro" to "light blue", "verde" to "green", "giallo" to "yellow",
            "gialla" to "yellow", "nero" to "black", "nera" to "black", "bianco" to "white", "bianca" to "white", "rosa" to "pink",
            "viola" to "purple", "arancione" to "orange", "marrone" to "brown", "dorato" to "golden", "dorata" to "golden",
            "d'oro" to "golden", "d'argento" to "silver", "di legno" to "wooden", "di pelle" to "leather", "piccolo" to "small",
            "piccola" to "small", "grande" to "big", "con" to "with", "uno" to "a", "una" to "a", "un" to "a", "di" to "of",
            "il" to "the", "lo" to "the", "la" to "the", "e" to "and", "senza" to "without", "nave" to "ship", "barca" to "boat",
            "vele" to "sails", "vela" to "sail", "albero" to "tree", "alberi" to "trees", "foglie" to "leaves", "capelli" to "hair",
            "barba" to "beard", "baffi" to "mustache", "persone" to "people", "nuvole" to "clouds", "sfondo" to "background",
            "ruote" to "wheels", "tetto" to "roof", "finestre" to "windows", "scritte" to "text", "coda" to "tail",
        )

        /** Il testo dice già uno stile (cartone, dipinto, render…)? Allora non si impone la foto. */
        private val STYLE = Regex("\\b(cartoon|anime|manga|comic|painting|painted|watercolou?r|oil|sketch|drawing|drawn|" +
            "illustration|illustrated|pixel|vector|3d|render|rendered|low ?poly|clay|claymation|lego|plush|toy|figurine|" +
            "statue|sculpture|chibi|kawaii|pixar|disney|art ?style|digital art|concept art|minimalist|flat)\\b", RegexOption.IGNORE_CASE)
        private val LIVING = Regex("\\b(man|men|woman|women|person|people|boy|girl|child|kid|baby|lady|guy|old|elderly|" +
            "face|portrait|bride|groom|soldier|worker|chef|doctor|nurse|athlete|model)s?\\b", RegexOption.IGNORE_CASE)

        /** Il testo chiede la figura intera? (dopo la traduzione, ma anche le forme italiane se la traduzione manca) */
        val FULL_BODY = Regex("\\b(full[ -]?body|whole[ -]?body|full[ -]?length|full figure|head to toe|from head to toes?|" +
            "standing|walking|corpo intero|figura intera|in piedi)\\b", RegexOption.IGNORE_CASE)
        fun wantsFullBody(prompt: String): Boolean = FULL_BODY.containsMatchIn(prompt)

        /** Cose da evitare per la figura intera: senza, SD a 512×512 su «donna» fa quasi sempre il primo piano. */
        const val FULL_BODY_NEG = "close-up, portrait, headshot, face close-up, cropped, out of frame, cut off feet, upper body only"

        /**
         * Foto realistica: il soggetto resta in testa (CLIP pesa di più le prime parole e taglia dopo 77 pezzi),
         * poi le parole che portano DreamShaper verso la fotografia. Se il testo chiede già uno stile, si rispetta.
         */
        fun forPhoto(prompt: String): String {
            val p = prompt.trim().trimEnd('.', ',')
            if (STYLE.containsMatchIn(p)) return "$p, highly detailed, sharp focus"
            if (wantsFullBody(p)) {
                // l'inquadratura va IN TESTA (CLIP pesa di più le prime parole) e niente «detailed face»:
                // erano quelle parole a trasformare «full body woman» in un ritratto
                val subj = FULL_BODY.replace(p, " ").replace(Regex("\\s*,\\s*,"), ",").replace(Regex("\\s+"), " ").trim(' ', ',').ifBlank { "a person" }
                return "full body photo of $subj standing, wide shot, the whole figure from head to toe, feet and shoes visible, " +
                    "small in the frame, photorealistic, realistic photograph, natural lighting, sharp focus, 35mm"
            }
            val people = if (LIVING.containsMatchIn(p)) ", detailed face, natural skin texture, realistic eyes" else ""
            return "photo of $p$people, photorealistic, realistic photograph, natural lighting, " +
                "highly detailed, sharp focus, 35mm, dslr, high resolution"
        }

        fun for3d(prompt: String): String {
            // gruppo solo se il testo chiede davvero più soggetti: «with», «and», «together» non bastano
            // («a turtle with a hat» è UNA tartaruga, «a knight with sword and shield» è UN cavaliere)
            val many = Regex("\\b(two|three|four|five|six|seven|eight|nine|ten|[2-9]|several|group|family|couple|pair|" +
                "friends|team|crowd|both|twins|army|squad)\\b", RegexOption.IGNORE_CASE).containsMatchIn(prompt)
            val p = prompt.trim().trimEnd('.', ',')
            // «figurina / personaggio / corpo intero» solo se il testo parla davvero di un essere vivente:
            // altrimenti «a sword» diventava un guerriero CON la spada. Per gli oggetti, la stessa frase di forObject.
            val living = Regex("\\b(man|men|woman|women|person|people|boy|girl|child|kid|baby|king|queen|prince|princess|" +
                "knight|warrior|soldier|hero|heroine|wizard|witch|mage|elf|dwarf|orc|goblin|troll|giant|zombie|vampire|ninja|" +
                "samurai|pirate|viking|robot|android|cyborg|alien|monster|creature|character|figure|figurine|statue|doll|" +
                "dragon|dinosaur|animal|dog|puppy|cat|kitten|horse|unicorn|bird|owl|eagle|fish|shark|whale|dolphin|turtle|" +
                "tortoise|frog|bear|teddy|lion|tiger|wolf|fox|rabbit|bunny|mouse|rat|deer|elephant|giraffe|monkey|gorilla|" +
                "cow|pig|sheep|goat|duck|chicken|penguin|snake|lizard|spider|octopus|bee|butterfly|angel|demon|god|goddess|" +
                "fairy|mermaid|skeleton|ghost|clown|astronaut|firefighter|policeman|doctor|nurse|chef|farmer|athlete)s?\\b",
                RegexOption.IGNORE_CASE).containsMatchIn(p)
            return when {
                many && living -> "$p, all the subjects together as one figurine group, touching each other, full body, centered, plain white background, soft studio lighting"
                many -> "$p, all the objects together as one group, touching each other, the whole group entirely visible, centered, plain white background, soft studio lighting, 3d render"
                living -> "$p, one single character alone, solo, a single figurine, full body, centered, entirely visible, plain white background, soft studio lighting"
                else -> forObject(p)
            }
        }
    }
}

/** Tokenizzatore CLIP (BPE a byte), lo stesso di Stable Diffusion. */
class ClipTokenizer(vocabFile: File, mergesFile: File, private val bos: Int, private val eos: Int,
                    private val pad: Int, private val maxLen: Int) {
    private val vocab: Map<String, Int>
    private val ranks: Map<Pair<String, String>, Int>
    private val byteEnc: Array<String>
    private val cache = HashMap<String, List<String>>()
    private val pat = Regex(
        "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+",
        RegexOption.IGNORE_CASE,
    )

    init {
        val v = JSONObject(vocabFile.readText())
        vocab = HashMap<String, Int>(v.length() * 2).also { mp -> v.keys().forEach { k -> mp[k] = v.getInt(k) } }
        val lines = mergesFile.readLines().drop(1).filter { it.isNotBlank() }
        ranks = HashMap<Pair<String, String>, Int>(lines.size * 2).also { mp ->
            lines.forEachIndexed { i, l -> val p = l.split(" "); if (p.size == 2) mp[p[0] to p[1]] = i }
        }
        // stessi caratteri di bytes_to_unicode di CLIP/GPT-2
        val bs = ArrayList<Int>()
        bs.addAll(('!'.code)..('~'.code)); bs.addAll(0xA1..0xAC); bs.addAll(0xAE..0xFF)
        val cs = ArrayList(bs)
        var k = 0
        for (b in 0..255) if (b !in bs) { bs.add(b); cs.add(256 + k); k++ }
        byteEnc = Array(256) { "" }
        for (i in bs.indices) byteEnc[bs[i]] = String(Character.toChars(cs[i]))
    }

    private fun bpe(token: String): List<String> {
        cache[token]?.let { return it }
        var word = token.codePoints().toArray().map { String(Character.toChars(it)) }.toMutableList()
        if (word.isEmpty()) return emptyList()
        word[word.size - 1] = word.last() + "</w>"
        while (word.size > 1) {
            var best: Pair<String, String>? = null
            var bestRank = Int.MAX_VALUE
            for (i in 0 until word.size - 1) {
                val r = ranks[word[i] to word[i + 1]] ?: continue
                if (r < bestRank) { bestRank = r; best = word[i] to word[i + 1] }
            }
            if (best == null) break
            val merged = ArrayList<String>(word.size)
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == best.first && word[i + 1] == best.second) {
                    merged.add(word[i] + word[i + 1]); i += 2
                } else { merged.add(word[i]); i++ }
            }
            word = merged
        }
        cache[token] = word
        return word
    }

    /** Come [encode], con un peso per pezzo di testo: ritorna i token e il peso di ognuno (inizio/fine = 1). */
    fun encodeWeighted(parts: List<PromptParser.Part>): Pair<IntArray, FloatArray> {
        val ids = ArrayList<Int>(); val ws = ArrayList<Float>()
        ids.add(bos); ws.add(1f)
        loop@ for (part in parts) {
            val clean = part.text.replace(Regex("\\s+"), " ").trim().lowercase()
            for (m in pat.findAll(clean)) {
                val bytes = m.value.toByteArray(Charsets.UTF_8)
                val t = buildString { for (b in bytes) append(byteEnc[b.toInt() and 0xFF]) }
                for (piece in bpe(t)) vocab[piece]?.let { ids.add(it); ws.add(part.weight) }
                if (ids.size >= maxLen - 1) break@loop
            }
        }
        while (ids.size > maxLen - 1) { ids.removeAt(ids.size - 1); ws.removeAt(ws.size - 1) }
        ids.add(eos); ws.add(1f)
        while (ids.size < maxLen) { ids.add(pad); ws.add(1f) }
        return ids.toIntArray() to ws.toFloatArray()
    }

    fun encode(text: String): IntArray {
        val clean = text.replace(Regex("\\s+"), " ").trim().lowercase()
        val out = ArrayList<Int>()
        out.add(bos)
        for (m in pat.findAll(clean)) {
            val bytes = m.value.toByteArray(Charsets.UTF_8)
            val t = buildString { for (b in bytes) append(byteEnc[b.toInt() and 0xFF]) }
            for (piece in bpe(t)) vocab[piece]?.let { out.add(it) }
            if (out.size >= maxLen - 1) break
        }
        val ids = out.take(maxLen - 1).toMutableList()
        ids.add(eos)
        while (ids.size < maxLen) ids.add(pad)
        return ids.toIntArray()
    }
}

