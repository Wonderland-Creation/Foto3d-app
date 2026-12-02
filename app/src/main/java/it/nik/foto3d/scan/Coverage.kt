package it.nik.foto3d.scan

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Cupola di copertura: da quali direzioni l'oggetto è stato fotografato (fotogrammi chiave nitidi).
 * Direzione = dal centro dell'oggetto alla camera; azimut in [AZ] settori, elevazione in [EL] fasce
 * da -15° (un po' da sotto, se l'oggetto è sollevato) fino alla verticale.
 */
class Coverage {
    val count = IntArray(AZ * EL)

    /** settore (az, el) della direzione camera − centro; null se troppo da sotto */
    fun bin(cx: Float, cy: Float, cz: Float, px: Float, py: Float, pz: Float): Pair<Int, Int>? {
        val dx = px - cx; val dy = py - cy; val dz = pz - cz
        val l = sqrt(dx * dx + dy * dy + dz * dz)
        if (l < 1e-4f) return null
        val el = Math.toDegrees(asin((dy / l).toDouble())).toFloat()
        if (el < EL_MIN) return null
        // azimut crescente = camera che gira verso la propria destra (vista dall'alto, attorno all'oggetto)
        val az = ((atan2(dx, dz) / (2 * PI).toFloat() + 1f) % 1f)
        val a = (az * AZ).toInt().coerceIn(0, AZ - 1)
        val e = ((el - EL_MIN) / (90f - EL_MIN) * EL).toInt().coerceIn(0, EL - 1)
        return a to e
    }

    fun add(b: Pair<Int, Int>) { count[b.second * AZ + b.first]++ }

    /** quota di settori coperti (almeno 1 foto), pesata: la calotta in alto conta meno (meno area) */
    fun share(): Float {
        var tot = 0f; var got = 0f
        for (e in 0 until EL) {
            val wgt = if (e == EL - 1) 0.4f else 1f
            for (a in 0 until AZ) { tot += wgt; if (count[e * AZ + a] > 0) got += wgt }
        }
        return got / tot
    }

    /**
     * Suggerimento: verso il settore vuoto più vicino a dove si è adesso (prima la stessa fascia, poi le altre).
     */
    fun hint(cur: Pair<Int, Int>?): String {
        if (cur == null) return "Alza un po' il telefono: sei troppo sotto l'oggetto"
        var best: Pair<Int, Int>? = null; var bestD = Int.MAX_VALUE
        for (e in 0 until EL) for (a in 0 until AZ) {
            if (count[e * AZ + a] > 0) continue
            var da = abs(a - cur.first); da = minOf(da, AZ - da)
            val d = da * 2 + abs(e - cur.second) * 3
            if (d < bestD) { bestD = d; best = a to e }
        }
        val b = best ?: return "Copertura completa: puoi premere «Fine»"
        if (bestD == 0) return "Tieni fermo un attimo: sto acquisendo questo lato"
        var da = b.first - cur.first
        if (da > AZ / 2) da -= AZ
        if (da < -AZ / 2) da += AZ
        val de = b.second - cur.second
        return when {
            abs(da) * 2 >= abs(de) * 3 && da != 0 -> if (da > 0) "Gira attorno all'oggetto verso destra →" else "Gira attorno all'oggetto verso sinistra ←"
            de > 0 -> "Alza il telefono e inquadra più dall'alto ↑"
            de < 0 -> "Abbassa il telefono, più di lato ↓"
            else -> "Continua a girare attorno"
        }
    }

    companion object {
        const val AZ = 16
        const val EL = 5
        const val EL_MIN = -15f
    }
}
