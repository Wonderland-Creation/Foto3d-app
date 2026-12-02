package it.nik.foto3d.engine

import it.nik.foto3d.engine.TripoSgEngine.Tier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * La catena di ripiego del trasformatore TripoSG deve essere monotona e aciclica: ogni volta che Android chiude
 * l'app con un livello, quello si segna e il livello scelto dopo non è mai più fedele (pesante) del precedente;
 * dopo pochi passi la scelta si ferma. Si prova con budget di memoria finti, per ogni combinazione di file scaricati.
 */
class SgTierPolicyTest {
    private val weights = mapOf(Tier.FP32 to 5800L, Tier.FP32_LEAN to 5800L, Tier.Q16 to 2900L, Tier.Q8 to 1500L, Tier.Q4 to 800L)
    private fun env(has: Set<Tier>, crashed: Set<Tier> = emptySet(), avail: Long = 6000, total: Long = 11_400) =
        SgTierPolicy.Env(has, crashed, avail, total) { weights.getValue(it) }

    private val reducedTiers = listOf(Tier.Q16, Tier.Q8, Tier.Q4)
    /** Ogni combinazione di file scaricati (la piena precisione porta con sé anche la versione snella). */
    private fun allDownloads(): List<Set<Tier>> = (0 until 16).map { m ->
        buildSet {
            if (m and 1 != 0) { add(Tier.FP32); add(Tier.FP32_LEAN) }
            reducedTiers.forEachIndexed { i, t -> if (m and (2 shl i) != 0) add(t) }
        }
    }.filter { it.isNotEmpty() }

    @Test
    fun crashChainNeverGoesUpAndStops() {
        for (has in allDownloads()) for (prec in listOf("fp32", "q16", "q8", "q4"))
            for (avail in listOf(500L, 4000L, 20_000L)) for (total in listOf(5_500L, 7_500L, 11_400L)) {
                var crashed = emptySet<Tier>()
                var prev = SgTierPolicy.pick(prec, env(has, crashed, avail, total))
                val seen = mutableListOf(prev)
                var steps = 0
                while (true) {
                    crashed = crashed + SgTierPolicy.crashSet(prev)
                    val next = SgTierPolicy.pick(prec, env(has, crashed, avail, total))
                    val ctx = "has=$has prec=$prec avail=$avail total=$total sequenza=$seen→$next"
                    assertTrue("risale di livello: $ctx", SgTierPolicy.rank(next) >= SgTierPolicy.rank(prev))
                    if (next == prev) break                       // punto fermo: niente di più leggero da provare
                    assertTrue("ciclo: $ctx", next !in seen)
                    seen += next; prev = next
                    assertTrue("troppi passi: $ctx", ++steps <= SgTierPolicy.ORDER.size)
                }
            }
    }

    @Test
    fun neverPicksCrashedTierWhenALighterOneIsUsable() {
        for (has in allDownloads()) for (prec in listOf("fp32", "q16", "q8")) for (c in reducedTiers + Tier.FP32) {
            val crashed = SgTierPolicy.crashSet(c)
            val t = SgTierPolicy.pick(prec, env(has, crashed))
            val lighterOk = SgTierPolicy.ORDER.drop(SgTierPolicy.rank(c) + 1).any { it in has && it !in crashed && it != Tier.FP32_LEAN }
            if (lighterOk && t in crashed) throw AssertionError("ha scelto $t che aveva chiuso l'app (has=$has prec=$prec)")
        }
    }

    @Test
    fun fullChainOn12GbPhone() {
        val all = setOf(Tier.FP32, Tier.FP32_LEAN, Tier.Q16, Tier.Q8, Tier.Q4)
        // memoria abbondante: piena precisione normale
        assertEquals(Tier.FP32, SgTierPolicy.pick("fp32", env(all, avail = 13_200)))
        // poca memoria libera ma telefono da 12 GB: piena precisione snella
        assertEquals(Tier.FP32_LEAN, SgTierPolicy.pick("fp32", env(all, avail = 4000)))
        // la piena precisione ha chiuso l'app → 16 → 8 → 4
        assertEquals(Tier.Q16, SgTierPolicy.pick("fp32", env(all, crashed = setOf(Tier.FP32, Tier.FP32_LEAN))))
        assertEquals(Tier.Q8, SgTierPolicy.pick("fp32", env(all, crashed = setOf(Tier.FP32, Tier.FP32_LEAN, Tier.Q16))))
        assertEquals(Tier.Q4, SgTierPolicy.pick("fp32", env(all, crashed = setOf(Tier.FP32, Tier.FP32_LEAN, Tier.Q16, Tier.Q8))))
    }

    @Test
    fun q16NeedsEnoughPhysicalMemory() {
        val has = setOf(Tier.Q16, Tier.Q8, Tier.Q4)
        assertEquals(Tier.Q16, SgTierPolicy.pick("q16", env(has, total = 11_400)))
        assertEquals(Tier.Q8, SgTierPolicy.pick("q16", env(has, total = 5_500)))
    }

    @Test
    fun lighterSkipsCrashedAndLean() {
        val all = setOf(Tier.FP32, Tier.FP32_LEAN, Tier.Q16, Tier.Q8, Tier.Q4)
        assertEquals(Tier.Q8, SgTierPolicy.lighter(Tier.Q16, env(all)))
        assertEquals(Tier.Q4, SgTierPolicy.lighter(Tier.Q16, env(all, crashed = setOf(Tier.Q8))))
        assertEquals(Tier.Q16, SgTierPolicy.lighter(Tier.FP32, env(all)))
        assertNull(SgTierPolicy.lighter(Tier.Q4, env(all)))
    }

    @Test
    fun memoryNeedShrinksDownTheChain() {
        val needs = listOf(Tier.FP32, Tier.Q16, Tier.Q8, Tier.Q4).map { SgTierPolicy.needMb(it) { t -> weights.getValue(t) } }
        assertEquals(needs.sortedDescending(), needs)
        assertNotEquals(0L, needs.last())
    }
}
