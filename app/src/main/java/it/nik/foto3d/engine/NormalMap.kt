package it.nik.foto3d.engine

import kotlin.math.max
import kotlin.math.sqrt

/**
 * Mappa delle normali su una zona della foto: pixel (i, j) della mappa ↔ pixel della foto
 * (x0 + (i + 0.5) · step, y0 + (j + 0.5) · step). n = 3 componenti unitarie per pixel, NaN dove non c'è niente.
 */
class NormalMap(val x0: Float, val y0: Float, val step: Float, val w: Int, val h: Int, val n: FloatArray) {
    /** Normale bilineare nel punto (x, y) della foto, in out[0..2]; false se fuori. */
    fun sample(x: Float, y: Float, out: FloatArray): Boolean {
        val fx = (x - x0) / step - 0.5f; val fy = (y - y0) / step - 0.5f
        if (fx < 0f || fy < 0f || fx > w - 1.001f || fy > h - 1.001f) return false
        val i = fx.toInt(); val j = fy.toInt(); val ax = fx - i; val ay = fy - j
        var sx = 0f; var sy = 0f; var sz = 0f; var ww = 0f
        for ((di, dj, wt) in listOf(Triple(0, 0, (1 - ax) * (1 - ay)), Triple(1, 0, ax * (1 - ay)), Triple(0, 1, (1 - ax) * ay), Triple(1, 1, ax * ay))) {
            val q = ((j + dj) * w + i + di) * 3
            if (n[q].isNaN() || wt <= 0f) continue
            sx += n[q] * wt; sy += n[q + 1] * wt; sz += n[q + 2] * wt; ww += wt
        }
        if (ww < 0.25f) return false
        val l = sqrt(sx * sx + sy * sy + sz * sz); if (l < 1e-6f) return false
        out[0] = sx / l; out[1] = sy / l; out[2] = sz / l
        return true
    }

    /** Tutto in un vettore solo, da salvare su disco. */
    fun pack(): FloatArray = floatArrayOf(x0, y0, step, w.toFloat(), h.toFloat()) + n

    companion object {
        fun unpack(a: FloatArray): NormalMap {
            val w = a[3].toInt(); val h = a[4].toInt()
            require(w > 0 && h > 0 && a.size == 5 + w * h * 3) { "mappa delle normali rovinata" }
            return NormalMap(a[0], a[1], a[2], w, h, a.copyOfRange(5, a.size))
        }

        /** Riquadro (x0, y0, x1, y1) allargato di grow attorno al centro e reso quadrato. */
        fun square(b: FloatArray, grow: Float): FloatArray {
            val cx = (b[0] + b[2]) / 2; val cy = (b[1] + b[3]) / 2
            val s = max(b[2] - b[0], b[3] - b[1]) * grow / 2
            return floatArrayOf(cx - s, cy - s, cx + s, cy + s)
        }

        /** Incolla il viso fm (più fine) nella mappa principale dentro il riquadro fb, con raccordo morbido sul bordo. */
        fun paste(main: NormalMap, fm: NormalMap, fb: FloatArray) {
            val cx = (fb[0] + fb[2]) / 2; val cy = (fb[1] + fb[3]) / 2
            val hw = (fb[2] - fb[0]) / 2; val hh = (fb[3] - fb[1]) / 2
            val s = FloatArray(3)
            for (j in 0 until main.h) for (i in 0 until main.w) {
                val x = main.x0 + (i + 0.5f) * main.step; val y = main.y0 + (j + 0.5f) * main.step
                val dx = (x - cx) / hw; val dy = (y - cy) / hh
                val r = sqrt(dx * dx + dy * dy)
                if (r >= 1f) continue
                // pieno fino a 0,7 del riquadro, poi sfuma
                val t = ((1f - r) / 0.3f).coerceIn(0f, 1f); val wgt = t * t * (3 - 2 * t)
                if (!fm.sample(x, y, s)) continue
                val q = (j * main.w + i) * 3
                if (main.n[q].isNaN()) { main.n[q] = s[0]; main.n[q + 1] = s[1]; main.n[q + 2] = s[2]; continue }
                val a = main.n[q] * (1 - wgt) + s[0] * wgt; val b = main.n[q + 1] * (1 - wgt) + s[1] * wgt; val c = main.n[q + 2] * (1 - wgt) + s[2] * wgt
                val l = sqrt(a * a + b * b + c * c).coerceAtLeast(1e-6f)
                main.n[q] = a / l; main.n[q + 1] = b / l; main.n[q + 2] = c / l
            }
        }
    }
}
