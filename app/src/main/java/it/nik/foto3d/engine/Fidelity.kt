package it.nik.foto3d.engine

import kotlin.math.roundToInt

/**
 * «Fedeltà alle foto» del pezzo FINITO, da 0 a 100 (Kotlin puro, si prova sul PC).
 *
 * Prima si misurava la forma appena uscita dal motore: rilievo, scalpello, testa e riempimento non spostavano il voto, e la
 * stella «più fedele» non diceva se avevano migliorato. Ora si disegna la mesh finita come la vede ogni foto
 * ([PhotoMeasure]) e si mettono insieme:
 *  - la sagoma dalla foto principale (peso 35%) e dalle altre foto allineate (15%): un modello buono solo di fronte perde punti;
 *  - la forma, cioè dove guardano le superfici secondo le normali lette nella foto, parte lenta (30%);
 *  - il dettaglio, la parte veloce delle stesse normali (20%).
 * Le parti che mancano (una foto sola, reti delle normali non scaricate) prendono il valore della sagoma principale: il
 * voto resta confrontabile fra lavori fatti con opzioni diverse, purché le reti installate siano le stesse.
 */
object Fidelity {
    class Parts(val main: Float, val others: Float?, val shape: Float?, val detail: Float?, val score: Int, /** lo stesso voto da 0 a 1, non arrotondato */ val value: Float)

    /** [mainIou] e [otherIous] = sagome 0..1; [shape] e [detail] da [PhotoMeasure.Result]. */
    fun of(mainIou: Float, otherIous: List<Float>, shape: Float? = null, detail: Float? = null): Parts {
        val m = mainIou.coerceIn(0f, 1f)
        val o = if (otherIous.isEmpty()) null else otherIous.map { it.coerceIn(0f, 1f) }.average().toFloat()
        // il coseno medio di una forma sbagliata è già 0,8: si allarga la scala dove le differenze contano davvero
        val f = shape?.takeIf { !it.isNaN() }?.let { ((it - SHAPE_LOW) / (1f - SHAPE_LOW)).coerceIn(0f, 1f) }
        val d = detail?.takeIf { !it.isNaN() }?.let { (it / DETAIL_FULL).coerceIn(0f, 1f) }
        val s = 0.35f * m + 0.15f * (o ?: m) + 0.3f * (f ?: m) + 0.2f * (d ?: m)
        return Parts(m, o, f, d, (s * 100f).roundToInt().coerceIn(0, 100), s)
    }

    private const val SHAPE_LOW = 0.75f     // coseno medio delle normali lente che vale zero
    private const val DETAIL_FULL = 0.6f    // concordanza del dettaglio che vale il massimo (di più è già copia della rete)

    /** Fra più versioni dello stesso soggetto, l'indice di quella più fedele (null se meno di due hanno un punteggio). */
    fun best(scores: List<Int?>): Int? {
        val valid = scores.withIndex().filter { it.value != null }
        if (valid.size < 2) return null
        val top = valid.maxBy { it.value!! }
        // a pari punteggio (entro 1 punto) nessuna vince: meglio non suggerire una differenza che non c'è
        return if (valid.count { it.value!! >= top.value!! - 1 } > 1) null else top.index
    }
}
