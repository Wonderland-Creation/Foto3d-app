package it.nik.foto3d.engine

import it.nik.foto3d.mesh.NormalSample
import kotlin.math.max
import kotlin.math.min

/**
 * Dalla mappa delle normali della rete alle normali volute per i punti del modello (Kotlin puro: app e banco di
 * prova usano lo stesso codice).
 */
object NormalAlign {
    /**
     * Per ogni punto di [model] visibile dalla foto (vista [f], maschera [mask] lato f.size): la normale stimata, portata
     * negli assi del modello. [toPhoto] (u, v, out) = dall'immagine preparata ai pixel della foto su cui è fatta [nm].
     * Assi e versi della rete non sono noti a priori: fra le 48 combinazioni si tiene quella che va più d'accordo con
     * le normali attuali della mesh [modelNor]. [grazing] > 0: dove la superficie è vista di taglio (coseno sotto quel
     * valore) la foto dice poco e il peso cala fino a zero.
     */
    fun targets(model: FloatArray, modelNor: FloatArray, f: ShapeGuide.View, mask: FloatArray, tolerance: Float,
                toPhoto: (Float, Float, FloatArray) -> Unit, nm: NormalMap, grazing: Float = 0f): NormalSample {
        // tutto negli assi della fotocamera (anche inclinata); alla fine le normali tornano negli assi del modello
        val world = f.toView(model); val meshNor = f.turn(modelNor)
        val n = world.size / 3
        val size = f.size
        val g = 256
        val cell = IntArray(n)
        val front = FloatArray(g * g) { -Float.MAX_VALUE }
        for (v in 0 until n) {
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val gu = (u / size * g).toInt(); val gv = (vv / size * g).toInt()
            cell[v] = if (gu in 0 until g && gv in 0 until g) gv * g + gu else -1
            if (cell[v] >= 0) front[cell[v]] = max(front[cell[v]], f.depth(world[v * 3], world[v * 3 + 1]))
        }
        // accanto a un salto di profondità (naso davanti alla guancia, braccio davanti al petto) la rete mescola le due
        // superfici: chi sta dietro il bordo conta poco, chi sta davanti la metà
        val soft = FloatArray(g * g) { 1f }
        for (y in 0 until g) for (x in 0 until g) { val c = y * g + x; val d = front[c]; if (d == -Float.MAX_VALUE) continue
            for (b in -2..2) for (a in -2..2) { val xx = x + a; val yy = y + b; if (xx !in 0 until g || yy !in 0 until g) continue
                val e = front[yy * g + xx]; if (e == -Float.MAX_VALUE) continue
                if (e - d > 4f * tolerance) soft[c] = min(soft[c], 0.1f) else if (d - e > 4f * tolerance) soft[c] = min(soft[c], 0.5f) } }
        val vis = FloatArray(n); val raw = FloatArray(n * 3)
        val s = FloatArray(3); val xy = FloatArray(2)
        for (v in 0 until n) {
            if (cell[v] < 0) continue
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val a = mask[vv.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)]
            val d = front[cell[v]] - f.depth(world[v * 3], world[v * 3 + 1])
            val t = (1f - d / tolerance).coerceIn(0f, 1f)
            val inside = ((a - 0.6f) * 2.5f).coerceIn(0f, 1f)
            var w = t * t * (3 - 2 * t) * inside * soft[cell[v]]
            if (grazing > 0f) {
                val c = (f.dx * meshNor[v * 3] + f.dy * meshNor[v * 3 + 1]) / kotlin.math.sqrt(f.dx * f.dx + f.dy * f.dy).coerceAtLeast(1e-6f)
                val q = ((c - grazing * 0.5f) / (grazing * 0.5f)).coerceIn(0f, 1f); w *= q * q * (3 - 2 * q)
            }
            if (w <= 0f) continue
            toPhoto(u, vv, xy)
            if (!nm.sample(xy[0], xy[1], s)) continue
            vis[v] = w; raw[v * 3] = s[0]; raw[v * 3 + 1] = s[1]; raw[v * 3 + 2] = s[2]
        }
        // assi della foto nel modello: destra (u cresce), giù (v cresce), verso la fotocamera (profondità cresce)
        val hl = kotlin.math.sqrt(f.hx * f.hx + f.hy * f.hy).coerceAtLeast(1e-6f)
        val dl = kotlin.math.sqrt(f.dx * f.dx + f.dy * f.dy).coerceAtLeast(1e-6f)
        val su = if (f.au >= 0f) 1f else -1f; val sv = if (f.av >= 0f) 1f else -1f
        val B = arrayOf(floatArrayOf(su * f.hx / hl, su * f.hy / hl, 0f), floatArrayOf(0f, 0f, sv), floatArrayOf(f.dx / dl, f.dy / dl, 0f))
        val perms = listOf(intArrayOf(0, 1, 2), intArrayOf(0, 2, 1), intArrayOf(1, 0, 2), intArrayOf(1, 2, 0), intArrayOf(2, 0, 1), intArrayOf(2, 1, 0))
        var best = -2.0; var bp = perms[0]; var bs = intArrayOf(1, 1, 1)
        for (pm in perms) for (sg in 0 until 8) {
            val sgn = intArrayOf(if (sg and 1 != 0) -1 else 1, if (sg and 2 != 0) -1 else 1, if (sg and 4 != 0) -1 else 1)
            var acc = 0.0; var wt = 0.0
            for (v in 0 until n) {
                val w = vis[v]; if (w <= 0f) continue
                var dot = 0f
                for (i in 0..2) {
                    val c = sgn[i] * raw[v * 3 + pm[i]]
                    dot += c * (B[i][0] * meshNor[v * 3] + B[i][1] * meshNor[v * 3 + 1] + B[i][2] * meshNor[v * 3 + 2])
                }
                acc += w * dot; wt += w
            }
            if (wt > 0 && acc / wt > best) { best = acc / wt; bp = pm; bs = sgn }
        }
        val used = vis.count { it > 0f }
        val tn = FloatArray(n * 3)
        for (v in 0 until n) {
            if (vis[v] <= 0f) { tn[v * 3] = meshNor[v * 3]; tn[v * 3 + 1] = meshNor[v * 3 + 1]; tn[v * 3 + 2] = meshNor[v * 3 + 2]; continue }
            var x = 0f; var y = 0f; var z = 0f
            for (i in 0..2) { val c = bs[i] * raw[v * 3 + bp[i]]; x += c * B[i][0]; y += c * B[i][1]; z += c * B[i][2] }
            val l = kotlin.math.sqrt(x * x + y * y + z * z).coerceAtLeast(1e-6f)
            tn[v * 3] = x / l; tn[v * 3 + 1] = y / l; tn[v * 3 + 2] = z / l
        }
        return NormalSample(f.turn(tn, back = true), vis, best.toFloat(), used)
    }
}
