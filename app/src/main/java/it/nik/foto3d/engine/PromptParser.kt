package it.nik.foto3d.engine

/**
 * Il testo per il generatore, prima del tokenizzatore.
 *
 * Il codificatore di testo (CLIP) non capisce le negazioni: «a ship without sails» per lui è «ship» + «sails»,
 * e le vele arrivano sempre. Qui:
 *  1. le negazioni («without X», «with no X», «no X», «not X», «free of X»…) si tolgono dal testo positivo e
 *     diventano il testo NEGATIVO (il generatore se ne allontana: guida negativa);
 *  2. per le negazioni più comuni si aggiunge al positivo il loro contrario detto in positivo
 *     («without sails» → «motor ship, bare deck, mastless»), che CLIP invece capisce;
 *  3. i pesi alla maniera di Automatic1111: «(parola:1.4)» pesa di più, «((parola))» = 1,21, «[parola]» = 0,9.
 * Tutto puro Kotlin, senza Android: si prova nei test.
 */
object PromptParser {
    data class Part(val text: String, val weight: Float)
    data class Split(val positive: String, val negatives: List<String>)

    private val STOP = "(?=\\s*(?:,|\\.|;|:|\\)|$|\\band\\b|\\bwith\\b|\\bbut\\b|\\bon\\b|\\bin\\b|\\bat\\b|\\bunder\\b|\\bnear\\b|\\bnext to\\b|\\bwhile\\b))"
    private val NEG = Regex(
        "\\b(?:without|with no|with zero|w/o|free of|lacking|devoid of|no|not|non|zero)\\s+" +
            "(?:any\\s+|a\\s+|an\\s+|the\\s+|its\\s+|his\\s+|her\\s+|their\\s+)?([\\p{L}\\p{N}' -]+?)$STOP",
        RegexOption.IGNORE_CASE,
    )

    /**
     * Contrari in positivo per le negazioni più frequenti (chiave = parola al singolare, senza articolo).
     * Il valore entra nel testo positivo con un po' di peso.
     */
    private val OPPOSITE = mapOf(
        "sail" to "motor ship, bare deck, mastless", "mast" to "mastless, bare deck",
        "hair" to "bald, shaved head", "beard" to "clean-shaven, smooth chin", "mustache" to "clean-shaven",
        "moustache" to "clean-shaven", "leaf" to "bare branches, leafless", "leave" to "bare branches, leafless",
        "people" to "empty, deserted", "person" to "empty, deserted", "human" to "empty, deserted", "crowd" to "empty, deserted",
        "cloud" to "clear blue sky", "background" to "plain white background", "shoe" to "barefoot", "sock" to "barefoot",
        "hat" to "bare head", "roof" to "open-top, roofless", "wheel" to "wheelless", "wing" to "wingless",
        "text" to "blank surface", "word" to "blank surface", "letter" to "blank surface", "writing" to "blank surface",
        "logo" to "plain unbranded", "watermark" to "clean image", "water" to "dry", "snow" to "green grass, snowless",
        "handle" to "handleless", "sleeve" to "sleeveless", "color" to "monochrome, black and white",
        "colour" to "monochrome, black and white", "shadow" to "flat even lighting", "window" to "windowless",
        "tail" to "tailless", "horn" to "hornless", "glass" to "bare eyes", "eyeglass" to "bare eyes",
        "clothes" to "nude statue, classical sculpture", "armor" to "plain clothes", "armour" to "plain clothes",
        "decoration" to "plain, minimalist", "ornament" to "plain, minimalist", "pattern" to "plain solid color",
        "smoke" to "clear air", "fire" to "calm", "light" to "dark", "lid" to "open top, lidless",
    )

    /** Toglie le negazioni dal testo (inglese) e le restituisce a parte; aggiunge i contrari in positivo. */
    fun split(en: String): Split {
        val negs = ArrayList<String>()
        val opps = LinkedHashSet<String>()
        var t = en
        // più passate: «without sails and without masts»
        repeat(4) {
            val m = NEG.find(t) ?: return@repeat
            val what = m.groupValues[1].trim().trim('-', '\'').trim()
            if (what.isNotEmpty() && !what.equals("one", true) && !what.equals("longer", true)) {
                negs.add(what)
                for (w in what.lowercase().split(Regex("[\\s-]+"))) OPPOSITE[singular(w)]?.let { opps.add(it) }
            }
            t = t.removeRange(m.range)
        }
        // il soggetto stesso può contenere la cosa negata: «sailing ship without sails» → «ship»
        if (negs.any { it.contains("sail", true) })
            t = t.replace(Regex("\\b(?:sailing (ship|boat|vessel)|sail ?boat|sailship)\\b", RegexOption.IGNORE_CASE)) {
                it.groupValues[1].ifEmpty { "boat" }
            }
        // pulizia: congiunzioni rimaste sole, virgole doppie, spazi
        var p = t.replace(Regex("\\s+(?:and|with|but)\\s*(?=,|\\.|$)", RegexOption.IGNORE_CASE), "")
            .replace(Regex("(?:,\\s*){2,}"), ", ")
            .replace(Regex("\\s{2,}"), " ")
            .replace(Regex("\\s+,"), ",")
            .trim().trim(',', ' ', '.')
        if (opps.isNotEmpty()) p = (if (p.isEmpty()) "" else "$p, ") + opps.joinToString(", ") { "($it:1.2)" }
        return Split(p, negs)
    }

    private fun singular(w: String): String = when {
        w.endsWith("ves") && w.length > 4 -> w.dropLast(3) + "f"   // leaves → leaf (anche «leave» è nella tabella)
        w.endsWith("ies") && w.length > 4 -> w.dropLast(3) + "y"
        w.endsWith("sses") -> w.dropLast(2)
        w.endsWith("s") && !w.endsWith("ss") && w.length > 3 -> w.dropLast(1)
        else -> w
    }

    /**
     * Pesi: «(testo:1.3)», «(testo)» = ×1,1 per ogni coppia di parentesi, «[testo]» = ×0,9. Le parentesi si
     * possono annidare. Ritorna i pezzi con il loro peso, nell'ordine (il testo senza le parentesi).
     */
    fun weights(text: String): List<Part> {
        val out = ArrayList<Part>()
        val stack = ArrayList<Float>()   // moltiplicatore di ogni livello aperto
        val cur = StringBuilder()
        fun w(): Float = stack.fold(1f) { a, b -> a * b }
        fun flush() { if (cur.isNotBlank()) out.add(Part(cur.toString(), w())); cur.clear() }
        var i = 0
        while (i < text.length) {
            val ch = text[i]
            when {
                ch == '\\' && i + 1 < text.length -> { cur.append(text[i + 1]); i++ }
                ch == '(' -> { flush(); stack.add(1.1f) }
                ch == '[' -> { flush(); stack.add(0.9f) }
                ch == ')' && stack.isNotEmpty() -> {
                    // «(testo:1.4)»: il numero dopo i due punti sostituisce il ×1,1 di questo livello
                    val m = Regex(":\\s*(-?\\d+(?:\\.\\d+)?)\\s*$").find(cur)
                    if (m != null) {
                        val v = m.groupValues[1].toFloatOrNull()
                        cur.setLength(m.range.first)
                        if (v != null) stack[stack.size - 1] = v.coerceIn(0f, 3f)
                    }
                    flush(); stack.removeAt(stack.size - 1)
                }
                ch == ']' && stack.isNotEmpty() -> { flush(); stack.removeAt(stack.size - 1) }
                else -> cur.append(ch)
            }
            i++
        }
        flush()
        // pezzi contigui con lo stesso peso: uno solo
        val merged = ArrayList<Part>()
        for (p in out) {
            val last = merged.lastOrNull()
            if (last != null && last.weight == p.weight) merged[merged.size - 1] = Part(last.text + p.text, p.weight)
            else merged.add(p)
        }
        return merged.map { Part(it.text.replace(Regex("\\s+"), " "), it.weight) }.filter { it.text.isNotBlank() }
    }

    /** Il testo senza la sintassi dei pesi (per mostrarlo o per i controlli sulle parole). */
    fun plain(text: String): String = weights(text).joinToString(" ") { it.text.trim() }
        .replace(Regex("\\s+,"), ",").replace(Regex("\\s{2,}"), " ").trim()

    /** Parole che peggiorano quasi sempre le immagini: si aggiungono al negativo quando la guida negativa è attiva. */
    fun defaultNegative(style: String): String = when (style) {
        "foto" -> "blurry, lowres, deformed, distorted, bad anatomy, extra limbs, cartoon, drawing, text, watermark"
        "3d" -> "blurry, lowres, deformed, cropped, cut off, multiple objects, busy background, text, watermark"
        else -> "blurry, lowres, deformed, watermark"
    }
}
