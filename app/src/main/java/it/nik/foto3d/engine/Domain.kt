package it.nik.foto3d.engine

import org.json.JSONObject

/**
 * Tre domini — umano, oggetti, natura — decisi da due fonti indipendenti che si correggono a vicenda:
 *  1. cosa vede ML Kit nella foto (etichette offline: «Person», «Beard», «Plant», «Dog», «Chair»…);
 *  2. a quali famiglie appartengono i modelli della libreria che somigliano di più alla foto (sagoma e contenuto).
 * Se le due fonti sono d'accordo il dominio è sicuro; se no vince chi è più convinto, con fiducia più bassa.
 * Poi il dominio corregge la libreria: un candidato di un altro dominio perde punteggio (una sagoma simile non
 * basta: un vaso non deve guidare il retro di una testa). Il risultato finisce nel rapporto di prova.
 */
object Domain {
    const val UMANO = "umano"; const val OGGETTI = "oggetti"; const val NATURA = "natura"

    private val human = setOf("Person", "Selfie", "Smile", "Beard", "Moustache", "Eyelash", "Skin", "Hair", "Ear", "Mouth", "Lip",
        "Forehead", "Chin", "Nose", "Eyebrow", "Face", "Head", "Cheek", "Jaw", "Baby", "Child", "Hand", "Bust",
        "Muscle", "Arm", "Leg", "Neck", "Tattoo")
    private val nature = setOf("Plant", "Flower", "Tree", "Leaf", "Petal", "Fruit", "Vegetable", "Mushroom", "Rock", "Stone", "Shell",
        "Animal", "Dog", "Cat", "Bird", "Horse", "Fish", "Insect", "Butterfly", "Bear", "Rabbit", "Reptile", "Turtle", "Cattle", "Pet",
        "Food", "Bread", "Cake", "Coral", "Moss", "Grass", "Cactus", "Succulent", "Bee", "Duck", "Chicken", "Sheep", "Pig")

    /** Famiglia della libreria → dominio. */
    fun ofFamily(f: String): String = when (f) { "Umano" -> UMANO; "Natura" -> NATURA; else -> OGGETTI }

    class Result(val domain: String, val confidence: Float, val fromPhoto: String?, val fromLibrary: String?, val votes: Map<String, Float>)

    /**
     * labels = etichette ML Kit con confidenza (le prime contano di più); lib = (famiglia, punteggio) dei candidati
     * migliori della libreria.
     */
    fun decide(labels: List<Pair<String, Float>>, lib: List<Pair<String, Float>>): Result {
        val photo = HashMap<String, Float>()
        for ((i, l) in labels.take(8).withIndex()) {
            val d = when (l.first) { in human -> UMANO; in nature -> NATURA; else -> null } ?: continue
            photo[d] = (photo[d] ?: 0f) + l.second / (1 + i * 0.5f)
        }
        // senza etichette di persone o natura, qualunque etichetta concreta dice «oggetto»
        if (photo.isEmpty() && labels.isNotEmpty()) photo[OGGETTI] = labels.first().second * 0.6f
        val libv = HashMap<String, Float>()
        for ((f, s) in lib.sortedByDescending { it.second }.take(6)) libv[ofFamily(f)] = (libv[ofFamily(f)] ?: 0f) + s.coerceAtLeast(0f)
        fun norm(m: Map<String, Float>): Map<String, Float> { val t = m.values.sum(); return if (t <= 0f) emptyMap() else m.mapValues { it.value / t } }
        val pN = norm(photo); val lN = norm(libv)
        val pTop = pN.maxByOrNull { it.value }?.key; val lTop = lN.maxByOrNull { it.value }?.key
        // la foto pesa di più (vede il soggetto vero); la libreria conferma o corregge
        val all = HashMap<String, Float>()
        // senza candidati credibili in libreria decide la foto da sola (prima la sua quota restava al 60%)
        val wp = if (lN.isEmpty()) 1f else 0.6f; val wl = 1f - wp
        for (d in listOf(UMANO, OGGETTI, NATURA)) all[d] = wp * (pN[d] ?: 0f) + wl * (lN[d] ?: 0f)
        val best = all.maxByOrNull { it.value }!!
        val agree = pTop != null && pTop == lTop
        val conf = when {
            pTop == null && lTop == null -> 0f
            agree -> (0.6f + 0.4f * best.value).coerceAtMost(1f)
            lTop == null -> (0.5f + 0.4f * best.value).coerceAtMost(0.9f)
            else -> best.value * 0.8f
        }
        return Result(if (pTop == null && lTop == null) OGGETTI else best.key, conf, pTop, lTop, all)
    }

    /** Fattore sul punteggio di un candidato della libreria: 1 se del dominio giusto, meno se no (con fiducia alta). */
    fun factor(r: Result, family: String): Float =
        if (r.confidence < 0.5f || ofFamily(family) == r.domain) 1f else 1f - 0.25f * r.confidence

    fun toJson(r: Result): JSONObject = JSONObject().put("dominio", r.domain).put("fiducia", r.confidence.toDouble())
        .put("dalla_foto", r.fromPhoto ?: "").put("dalla_libreria", r.fromLibrary ?: "")
        .put("voti", JSONObject(r.votes.mapValues { it.value.toDouble() }))
}
