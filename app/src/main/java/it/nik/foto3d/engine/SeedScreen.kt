package it.nik.foto3d.engine

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * «Varianti ×N» (come il ×N di Rodin), Kotlin puro, si prova sul PC.
 *
 * TripoSG parte da rumore casuale: con semi diversi la stessa foto dà forme diverse, e una è quasi sempre più
 * fedele delle altre. Invece di generarle tutte fino in fondo, ogni variante fa solo i primi passi (quelli in cui
 * si decide la forma), da lì si stima la forma finale e si confronta la sua sagoma vista di fronte con quella
 * della foto. Solo la migliore prosegue fino all'ultimo passo.
 *
 * Il confronto è indipendente dalla scala e dalla posizione: le due sagome si ritagliano sul proprio riquadro e si
 * portano a [SIDE]×[SIDE] mantenendo le proporzioni, poi IoU. Così conta la forma, non quanto è grande.
 */
object SeedScreen {
    const val SIDE = 64

    /**
     * Sagoma frontale di una griglia di occupazione res³ (indice i + res·(j + res·k), (i, j, k) = (X, Y, Z) dell'app,
     * positivo = dentro). Chi scatta guarda da +X: colonna = Y (destra della foto = +Y), riga 0 = Z massimo.
     */
    fun frontMask(occ: FloatArray, res: Int): FloatArray {
        require(occ.size == res * res * res)
        val m = FloatArray(res * res)
        for (k in 0 until res) for (j in 0 until res) {
            var inside = false
            var i = 0
            while (i < res && !inside) { if (occ[i + res * (j + res * k)] > 0f) inside = true; i++ }
            if (inside) m[(res - 1 - k) * res + j] = 1f
        }
        return m
    }

    /** Ritaglio sul riquadro del soggetto (valori ≥ thr) e scala a SIDE×SIDE centrata, proporzioni mantenute. */
    fun normalize(mask: FloatArray, w: Int, h: Int, thr: Float = 0.5f): FloatArray? {
        var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
        for (y in 0 until h) for (x in 0 until w) if (mask[y * w + x] >= thr) {
            x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
        }
        if (x1 < 0) return null
        val bw = x1 - x0 + 1; val bh = y1 - y0 + 1
        val s = max(bw, bh).toFloat() / SIDE
        val ox = (SIDE - bw / s) / 2f; val oy = (SIDE - bh / s) / 2f
        val out = FloatArray(SIDE * SIDE)
        for (v in 0 until SIDE) for (u in 0 until SIDE) {
            val sx = ((u + 0.5f - ox) * s).toInt(); val sy = ((v + 0.5f - oy) * s).toInt()
            if (sx !in 0 until bw || sy !in 0 until bh) continue
            if (mask[(y0 + sy) * w + (x0 + sx)] >= thr) out[v * SIDE + u] = 1f
        }
        return out
    }

    fun iou(a: FloatArray, b: FloatArray): Float {
        var inter = 0; var uni = 0
        for (k in a.indices) { val p = a[k] > 0.5f; val q = b[k] > 0.5f; if (p && q) inter++; if (p || q) uni++ }
        return if (uni == 0) 0f else inter.toFloat() / uni
    }

    /** IoU fra la sagoma della foto (maschera w×h) e la sagoma frontale della griglia di una variante. */
    fun score(photoMask: FloatArray, w: Int, h: Int, occ: FloatArray, res: Int): Float {
        val a = normalize(photoMask, w, h) ?: return 0f
        val b = normalize(frontMask(occ, res), res, res) ?: return 0f
        return iou(a, b)
    }

    /** Semi delle varianti: il primo è quello di sempre, gli altri distanti (niente sequenze vicine del generatore). */
    fun seeds(base: Long, n: Int): List<Long> = List(n.coerceAtLeast(1)) { base + it * 7_919L * 104_729L }

    /** Quanti passi fa ogni variante prima del confronto: circa il 30% (mai meno di 3, mai tutti). */
    fun screenSteps(steps: Int): Int = (steps * 0.3f).roundToInt().coerceIn(min(3, steps), max(1, steps - 1))

    /** Indice della variante migliore. */
    fun best(scores: List<Float>): Int = scores.indices.maxByOrNull { scores[it] } ?: 0
}
