package it.nik.foto3d.engine

import kotlin.math.roundToInt

/**
 * «Fedeltà alle foto» di un modello, da 0 a 100 (Kotlin puro, si prova sul PC).
 *
 * Idea presa dalle pipeline che fanno girare più motori sulla stessa foto e tengono il migliore («nessun motore
 * vince sempre: si provano e si guarda il risultato», come in dreamers-laboratory/image-to-3d-pipeline): qui
 * serve a confrontare l'originale e le sue rielaborazioni con un numero solo, misurato sulle foto vere e non
 * a occhio. Mette insieme quello che l'app misura già durante il lavoro:
 *  - quanto la sagoma del modello coincide con quella della foto principale (IoU, peso 50%);
 *  - lo stesso per le altre foto allineate (media, peso 30%): un modello che va bene solo di fronte perde punti;
 *  - quanto la profondità stimata dalla foto segue la forma del modello (correlazione, peso 20%).
 * Le parti che mancano (una foto sola, guida della profondità spenta) prendono il valore della sagoma
 * principale: il punteggio resta confrontabile fra lavori fatti con opzioni diverse.
 */
object Fidelity {
    class Parts(val main: Float, val others: Float?, val depth: Float?, val score: Int)

    fun of(mainIou: Float, otherIous: List<Float>, depthCorr: Float?): Parts {
        val m = mainIou.coerceIn(0f, 1f)
        val o = if (otherIous.isEmpty()) null else otherIous.map { it.coerceIn(0f, 1f) }.average().toFloat()
        val d = depthCorr?.takeIf { !it.isNaN() }?.coerceIn(0f, 1f)
        val s = 0.5f * m + 0.3f * (o ?: m) + 0.2f * (d ?: m)
        return Parts(m, o, d, (s * 100f).roundToInt().coerceIn(0, 100))
    }

    /** Fra più versioni dello stesso soggetto, l'indice di quella più fedele (null se meno di due hanno un punteggio). */
    fun best(scores: List<Int?>): Int? {
        val valid = scores.withIndex().filter { it.value != null }
        if (valid.size < 2) return null
        val top = valid.maxBy { it.value!! }
        // a pari punteggio (entro 1 punto) nessuna vince: meglio non suggerire una differenza che non c'è
        return if (valid.count { it.value!! >= top.value!! - 1 } > 1) null else top.index
    }
}
