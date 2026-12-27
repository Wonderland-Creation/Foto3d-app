package it.nik.foto3d.engine

import it.nik.foto3d.engine.TripoSgEngine.Tier

/**
 * Scelta del livello del trasformatore TripoSG (32 / 32 snello / 16 / 8 / 4 bit) in base a cosa è scaricato,
 * alla memoria e ai livelli che hanno già fatto chiudere l'app. Kotlin puro: si prova senza telefono
 * (test in app/src/test), in particolare che la catena di ripiego scenda e non torni mai su.
 */
object SgTierPolicy {
    /** Dal più fedele al più leggero: un ripiego va solo verso destra. */
    val ORDER = listOf(Tier.FP32, Tier.FP32_LEAN, Tier.Q16, Tier.Q8, Tier.Q4)
    fun rank(t: Tier) = ORDER.indexOf(t)

    /**
     * @param has livelli scaricati (FP32 e FP32_LEAN usano lo stesso file: o tutti e due o nessuno)
     * @param crashed livelli che hanno già fatto chiudere l'app (FP32 e FP32_LEAN insieme)
     */
    class Env(
        val has: Set<Tier>,
        val crashed: Set<Tier>,
        val availMb: Long,
        val totalMb: Long,
        val weightsMb: (Tier) -> Long,
    ) {
        fun ok(t: Tier) = t in has && t !in crashed
    }

    /** Livello più fedele fra quelli ridotti ancora buoni; se non c'è niente, il meno peggio scaricato. */
    private fun reduced(e: Env): Tier = when {
        e.ok(Tier.Q16) -> Tier.Q16
        e.ok(Tier.Q8) -> Tier.Q8
        Tier.Q4 in e.has -> Tier.Q4            // l'ultimo gradino: non c'è niente sotto, si usa anche se aveva chiuso
        Tier.Q8 in e.has -> Tier.Q8
        Tier.Q16 in e.has -> Tier.Q16
        else -> Tier.FP32_LEAN
    }

    /** Livello per la precisione chiesta in Opzioni ("fp32", "q16", "q8", altro = "q4"). */
    fun pick(prec: String, e: Env): Tier {
        val anyReduced = Tier.Q16 in e.has || Tier.Q8 in e.has || Tier.Q4 in e.has
        return when (prec) {
            "fp32" -> when {
                Tier.FP32 !in e.has -> reduced(e)
                Tier.FP32 in e.crashed && anyReduced -> reduced(e)
                e.availMb >= 2 * e.weightsMb(Tier.FP32) + 1500 && Tier.FP32 !in e.crashed -> Tier.FP32
                e.totalMb >= 11_000 -> Tier.FP32_LEAN
                else -> reduced(e)
            }
            // 16 bit: se la memoria del telefono non basta neanche aspettando, meglio l'8 bit che farsi chiudere
            "q16" -> when {
                e.ok(Tier.Q16) && e.totalMb >= e.weightsMb(Tier.Q16) + 4000 -> Tier.Q16
                e.ok(Tier.Q8) -> Tier.Q8
                Tier.Q4 in e.has -> Tier.Q4
                Tier.Q8 in e.has -> Tier.Q8
                Tier.Q16 in e.has -> Tier.Q16
                else -> Tier.FP32_LEAN
            }
            "q8" -> when {
                e.ok(Tier.Q8) -> Tier.Q8
                Tier.Q4 in e.has -> Tier.Q4
                Tier.Q8 in e.has -> Tier.Q8   // aveva chiuso ma non c'è niente di più leggero: mai risalire al 16
                else -> reduced(e)            // per esempio solo il 16 bit scaricato: meglio di una piena precisione
            }
            else -> when {
                Tier.Q4 in e.has -> Tier.Q4
                Tier.Q8 in e.has -> Tier.Q8
                else -> reduced(e)
            }
        }
    }

    /** Memoria «viva» da trovare libera prima di caricare il livello (MB). */
    fun needMb(t: Tier, weightsMb: (Tier) -> Long): Long = when (t) {
        Tier.FP32 -> 2 * weightsMb(t) + 1200
        Tier.FP32_LEAN -> 2500L
        // snello: pesi mappati + una matrice dequantizzata alla volta (vero solo col grafo di OnnxOrder) + attivazioni
        // di una chiamata da 1. Misurato: 1,8 GB di lavoro oltre ai pesi, che Android può rileggere dal file se mancano
        Tier.Q16 -> weightsMb(t) * 6 / 5 + 900
        else -> weightsMb(t) + 900
    }

    /** Prossimo livello più leggero, ancora buono, per un ripiego mentre si aspetta la memoria; null se non c'è. */
    fun lighter(t: Tier, e: Env): Tier? =
        ORDER.drop(rank(t) + 1).firstOrNull { it != Tier.FP32_LEAN && e.ok(it) }

    /** Livelli da segnare come «hanno chiuso l'app» quando Android chiude l'app mentre si usa [t]. */
    fun crashSet(t: Tier): Set<Tier> = when (t) {
        Tier.FP32, Tier.FP32_LEAN -> setOf(Tier.FP32, Tier.FP32_LEAN)
        else -> setOf(t)
    }
}
