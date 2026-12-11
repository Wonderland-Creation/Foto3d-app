package it.nik.foto3d.scan

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Fusione volumetrica (TSDF) in un cubo fisso attorno all'oggetto, in metri e nel sistema del mondo di ARCore
 * (Y in alto). Griglia n³, indice i + n·(j + n·k) con (i, j, k) = (x, y, z), come SurfaceNets.
 *
 * Valore per voxel, convenzione dell'app: positivo = dentro, negativo = fuori, in [-1, 1] (distanza / troncamento).
 *  - vicino alla superficie vista (± troncamento lungo il raggio) → distanza vera con segno;
 *  - davanti alla superficie, lungo il raggio fino all'oggetto → «spazio vuoto» (scolpito, -1);
 *  - mai visto → dentro (+1, peso 0): con una scansione tutto attorno resta solo il pieno dell'oggetto, chiuso
 *    e stampabile.
 * Il peso conta quante volte il voxel è stato visto (max [W_MAX]): serve sia alla media sia al visore (colore).
 */
class Fusion(val n: Int, val voxel: Float, val min: FloatArray) {
    val f = FloatArray(n * n * n) { 1f }
    val w = ByteArray(n * n * n)
    val trunc = 3f * voxel
    val size = n * voxel
    @Volatile var frames = 0
        private set
    @Volatile var planeY: Float? = null

    private fun upd(idx: Int, v: Float, inc: Int) {
        val wo = w[idx].toInt() and 0xFF
        f[idx] = if (wo == 0) v else (f[idx] * wo + v * inc) / (wo + inc)
        w[idx] = min(W_MAX, wo + inc).toByte()
    }

    /**
     * Una mappa di profondità (mm, 0 = non valida), con intrinseci già scalati alla sua risoluzione e la posa
     * della camera (matrice 4×4 per colonne, convenzione OpenGL: la camera guarda verso -Z, Y in alto).
     * conf = confidenza 0..255 per pixel (null = tutte valide).
     */
    fun integrate(depth: ShortArray, conf: ByteArray?, dw: Int, dh: Int, fx: Float, fy: Float, cx: Float, cy: Float,
                  pose: FloatArray, minConf: Int = 60) =
        integrateCore(dw, dh, fx, fy, cx, cy, pose, { p -> (depth[p].toInt() and 0xFFFF) / 1000f },
            { p -> if (conf != null) conf[p].toInt() and 0xFF else 255 }, minConf)

    /** Come [integrate], con profondità in metri (float, ≤ 0 = non valida): per la rifinitura sotto il millimetro. */
    fun integrateMeters(depthM: FloatArray, dw: Int, dh: Int, fx: Float, fy: Float, cx: Float, cy: Float, pose: FloatArray,
                        carve: Boolean = true) =
        integrateCore(dw, dh, fx, fy, cx, cy, pose, { p -> depthM[p] }, { 255 }, 0, carve)

    private inline fun integrateCore(dw: Int, dh: Int, fx: Float, fy: Float, cx: Float, cy: Float, pose: FloatArray,
                                     depthAt: (Int) -> Float, confAt: (Int) -> Int, minConf: Int, carve: Boolean = true,
                                     edgeReject: Boolean = true) {
        val ox = pose[12]; val oy = pose[13]; val oz = pose[14]
        val bx0 = min[0]; val by0 = min[1]; val bz0 = min[2]
        val bx1 = bx0 + size; val by1 = by0 + size; val bz1 = bz0 + size
        val maxD = 0.15f + 3f * size + 2f   // oltre non serve (e la profondità da movimento è poco precisa)
        val inv = 1f / voxel
        for (v in 0 until dh) for (u in 0 until dw) {
            val p = v * dw + u
            val d = depthAt(p)
            if (d <= 0f) continue
            val c = confAt(p)
            if (c < minConf) continue
            if (d < 0.08f || d > maxD) continue
            // pixel «volanti» sui bordi dell'oggetto (metà sfondo, metà oggetto): danno la peluria attorno alla sagoma.
            // Se un vicino ha una profondità molto diversa, il pixel sta su un salto e non si fonde.
            if (edgeReject && u > 0 && v > 0 && u < dw - 1 && v < dh - 1) {
                val jump = 0.03f * d + 0.004f
                val d1 = depthAt(p - 1); val d2 = depthAt(p + 1); val d3 = depthAt(p - dw); val d4 = depthAt(p + dw)
                if ((d1 > 0f && abs(d1 - d) > jump) || (d2 > 0f && abs(d2 - d) > jump) ||
                    (d3 > 0f && abs(d3 - d) > jump) || (d4 > 0f && abs(d4 - d) > jump)) continue
            }
            // peso: confidenza alta e camera vicina valgono di più (l'errore della profondità cresce col quadrato della distanza)
            val inc = (if (c >= 200) 2 else 1) + (if (d < 0.45f) 1 else 0)
            // raggio nel sistema della camera (z = -1), poi nel mondo
            val xc = (u + 0.5f - cx) / fx; val yc = -(v + 0.5f - cy) / fy; val zc = -1f
            var rx = pose[0] * xc + pose[4] * yc + pose[8] * zc
            var ry = pose[1] * xc + pose[5] * yc + pose[9] * zc
            var rz = pose[2] * xc + pose[6] * yc + pose[10] * zc
            val len = sqrt(rx * rx + ry * ry + rz * rz)
            val L = d * len                       // distanza lungo il raggio fino alla superficie
            rx /= len; ry /= len; rz /= len
            // ingresso/uscita del raggio nel cubo
            var t0 = 0f; var t1 = L + trunc
            if (!clip(ox, rx, bx0, bx1).let { t0 = max(t0, it.first); t1 = min(t1, it.second); t0 <= t1 }) continue
            if (!clip(oy, ry, by0, by1).let { t0 = max(t0, it.first); t1 = min(t1, it.second); t0 <= t1 }) continue
            if (!clip(oz, rz, bz0, bz1).let { t0 = max(t0, it.first); t1 = min(t1, it.second); t0 <= t1 }) continue
            // spazio vuoto davanti alla superficie (un pixel su quattro basta: i raggi vicini coprono gli stessi voxel)
            if (carve && (u and 1) == 0 && (v and 1) == 0) {
                var t = t0
                val tEnd = min(t1, L - trunc)
                while (t < tEnd) {
                    val i = floor((ox + rx * t - bx0) * inv).toInt()
                    val j = floor((oy + ry * t - by0) * inv).toInt()
                    val k = floor((oz + rz * t - bz0) * inv).toInt()
                    if (i in 0 until n && j in 0 until n && k in 0 until n) upd(i + n * (j + n * k), -1f, 1)
                    t += voxel
                }
            }
            // banda attorno alla superficie: distanza con segno vera
            var t = max(t0, L - trunc)
            val tEnd = min(t1, L + trunc)
            while (t <= tEnd) {
                val i = floor((ox + rx * t - bx0) * inv).toInt()
                val j = floor((oy + ry * t - by0) * inv).toInt()
                val k = floor((oz + rz * t - bz0) * inv).toInt()
                if (i in 0 until n && j in 0 until n && k in 0 until n) {
                    val sdf = L - t   // > 0 davanti (fuori), < 0 dietro (dentro)
                    upd(i + n * (j + n * k), (-sdf / trunc).coerceIn(-1f, 1f), inc)
                }
                t += voxel * 0.5f
            }
        }
        frames++
    }

    /**
     * Vuoto deciso a voti (fotogrammetria senza profondità di ARCore): i voxel mai toccati dalla banda della
     * superficie diventano «fuori» se almeno [minVotes] foto diverse li hanno attraversati prima della superficie.
     */
    fun applyCarveVotes(votes: ByteArray, minVotes: Int) {
        for (q in f.indices) {
            if (w[q].toInt() != 0) continue
            if ((votes[q].toInt() and 0xFF) >= minVotes) { f[q] = -1f; w[q] = 1 }
        }
    }

    private fun clip(o: Float, r: Float, lo: Float, hi: Float): Pair<Float, Float> {
        if (abs(r) < 1e-9f) return if (o in lo..hi) (-1e9f to 1e9f) else (1f to 0f)
        val a = (lo - o) / r; val b = (hi - o) / r
        return if (a < b) a to b else b to a
    }

    /**
     * Punti della superficie per il visore: voxel visti vicino allo zero. col = rgb per punto, secondo quante volte
     * il voxel è stato visto (rosso poco, giallo, verde bene). Al massimo [maxPts] punti.
     */
    fun surfacePoints(maxPts: Int = 250_000): Pair<FloatArray, FloatArray> {
        var cnt = 0
        val nn = n * n * n
        for (q in 0 until nn) if (w[q].toInt() != 0 && abs(f[q]) < 0.34f) cnt++
        val stride = max(1, (cnt + maxPts - 1) / maxPts)
        val m = cnt / stride + 1
        val pos = FloatArray(m * 3); val col = FloatArray(m * 3)
        var c = 0; var seen = 0
        for (k in 0 until n) for (j in 0 until n) for (i in 0 until n) {
            val q = i + n * (j + n * k)
            val wq = w[q].toInt() and 0xFF
            if (wq == 0 || abs(f[q]) >= 0.34f) continue
            if (seen++ % stride != 0 || c >= m) continue
            pos[c * 3] = min[0] + (i + 0.5f) * voxel
            pos[c * 3 + 1] = min[1] + (j + 0.5f) * voxel
            pos[c * 3 + 2] = min[2] + (k + 0.5f) * voxel
            val a = (wq / 12f).coerceIn(0f, 1f)
            // rosso → giallo → verde
            col[c * 3] = if (a < 0.5f) 1f else 1f - (a - 0.5f) * 2f
            col[c * 3 + 1] = if (a < 0.5f) 0.25f + a * 1.5f else 1f
            col[c * 3 + 2] = 0.15f
            c++
        }
        return pos.copyOf(c * 3) to col.copyOf(c * 3)
    }

    /** Quota di superficie vista abbastanza volte (verde) sul totale visto: indice di qualità per il visore. */
    fun goodShare(): Float {
        var all = 0; var good = 0
        for (q in f.indices) {
            val wq = w[q].toInt() and 0xFF
            if (wq == 0 || abs(f[q]) >= 0.34f) continue
            all++; if (wq >= 8) good++
        }
        return if (all == 0) 0f else good.toFloat() / all
    }

    /**
     * Campo finale per la superficie (dentro > 0): bordi del cubo fuori, tutto sotto il piano d'appoggio fuori
     * (se noto), il resto come fuso.
     */
    /** Copia del volume per poter tornare indietro durante la scansione. */
    class Snapshot(val f: FloatArray, val w: ByteArray, val frames: Int, val keyframes: Int, val t: Long)

    fun snapshot(keyframes: Int): Snapshot = Snapshot(f.copyOf(), w.copyOf(), frames, keyframes, System.currentTimeMillis())

    fun restore(s: Snapshot) {
        System.arraycopy(s.f, 0, f, 0, f.size)
        System.arraycopy(s.w, 0, w, 0, w.size)
        frames = s.frames
    }

    fun finalField(): FloatArray = closeField(f.copyOf())

    /**
     * Come [finalField] ma scrive nel campo stesso, senza copia (4 byte a voxel in meno: a 320³ sono 130 MB).
     * Dopo la chiamata il volume non è più integrabile: solo per l'export finale.
     */
    fun finalFieldInPlace(): FloatArray = closeField(f)

    private fun closeField(g: FloatArray): FloatArray {
        val py = planeY
        val jCut = if (py != null) floor((py + 0.0015f - min[1]) / voxel).toInt() else -1
        for (k in 0 until n) for (j in 0 until n) for (i in 0 until n) {
            val q = i + n * (j + n * k)
            if (i == 0 || j == 0 || k == 0 || i == n - 1 || j == n - 1 || k == n - 1 || j <= jCut) g[q] = -1f
        }
        return g
    }

    companion object {
        const val W_MAX = 60
    }
}
