package it.nik.foto3d.scan

import java.util.concurrent.ForkJoinPool
import java.util.concurrent.atomic.AtomicInteger
import java.util.stream.IntStream
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Fotogrammetria densa vera dello scanner (Kotlin puro: si prova anche sul PC).
 *
 * Per ogni foto chiave si calcola una mappa di profondità confrontandola con 4 foto vicine (plane-sweep stereo,
 * il metodo di COLMAP e OpenMVS). Per ogni pixel si provano tante profondità, e a ognuna il pixel cade in un
 * punto diverso delle foto vicine. La profondità giusta è quella in cui un quadratino 5×5 attorno al pixel
 * coincide con le foto vicine (correlazione normalizzata). Le pose le dà ARCore: non serve ricostruire le camere.
 * Poi ogni mappa si controlla con le altre: un punto resta solo se almeno due foto vicine, con le loro mappe,
 * lo vedono alla stessa profondità. Così cadono riflessi, zone senza trama e falsi abbinamenti.
 *
 * Due modi:
 *  - [Mode.PHOTOS_ONLY]: senza la profondità di ARCore (telefoni senza Depth API, o profondità non arrivata).
 *    La forma viene solo dalle foto. Si cerca fino a 2,5 m, a 160 px di larghezza e 160 profondità: anche lo
 *    sfondo con trama (tavolo, pavimento, pareti) trova la sua profondità, e i raggi che lo raggiungono
 *    svuotano lo spazio attorno all'oggetto.
 *    Lo spazio è vuoto solo se lo dicono almeno [CARVE_VOTES] foto diverse: un falso abbinamento da solo non scava
 *    gallerie nell'oggetto. Lo spazio mai svuotato resta pieno, come nello scanner con la profondità, quindi il
 *    modello esce chiuso e stampabile; le parti che nessuna foto vede (sotto) restano piene fino al piano.
 *  - [Mode.GUIDED]: con un volume già fatto (profondità di ARCore). Si cerca solo a ±4 voxel dalla superficie
 *    nota, a 320 px di larghezza: è dettaglio misurato che si aggiunge alla forma.
 */
object DenseMvs {
    enum class Mode { PHOTOS_ONLY, GUIDED }

    class Out(val maps: Int, val tried: Int, val pixels: Long, val mode: Mode)

    private const val R = 2                 // quadratino (2R+1)² = 5×5
    private const val MIN_SCORE = 0.6f
    private const val MIN_VAR = 9f          // varianza minima del grigio nel quadratino (trama)
    private const val FAR = 2.5f            // fin dove si cerca senza guida (m)
    internal const val CARVE_VOTES = 4      // foto che devono dire «vuoto» perché un voxel lo sia

    /** Foto a risoluzione di lavoro, con gli intrinseci scalati. */
    internal class Small(val g: FloatArray, val w: Int, val h: Int, val fx: Float, val fy: Float, val cx: Float, val cy: Float,
                         val pose: FloatArray)

    /** Mappa di profondità (m lungo -Z, 0 = niente) e, per pixel, dove il raggio esce dal cubo (-1 = non lo attraversa). */
    internal class DMap(val d: FloatArray, val exit: FloatArray)

    /**
     * Calcola le mappe e le fonde in [target]. [guide] = volume con la forma già nota (modo GUIDED), oppure null.
     */
    fun run(target: Fusion, views: List<MvsRefine.View>, guide: Fusion?, maxThreads: Int = 3, progress: (Float) -> Unit = {}): Out {
        val mode = if (guide != null && guide.frames > 0) Mode.GUIDED else Mode.PHOTOS_ONLY
        if (views.size < 3) return Out(0, views.size, 0, mode)
        val workW = if (mode == Mode.GUIDED) 320 else 160
        val small = views.map { shrink(it, workW) }
        val cx = target.min[0] + target.size / 2; val cy = target.min[1] + target.size / 2; val cz = target.min[2] + target.size / 2
        val nbs = small.indices.map { neighbors(small, it, cx, cy, cz) }
        val maps = arrayOfNulls<DMap>(small.size)
        val done = AtomicInteger()
        val pool = ForkJoinPool(max(1, min(maxThreads, Runtime.getRuntime().availableProcessors())))
        try {
            pool.submit {
                IntStream.range(0, small.size).parallel().forEach { r ->
                    if (nbs[r].size >= 2) maps[r] = depthMap(small, r, nbs[r], target, guide, mode)
                    progress(0.8f * done.incrementAndGet() / small.size)
                }
            }.get()
        } finally { pool.shutdown() }
        // controllo fra viste, poi fusione (in ordine: la fusione non è fatta per più thread)
        var fused = 0; var px = 0L
        val tol = if (mode == Mode.GUIDED) target.voxel else 1.5f * target.voxel
        val nn = target.n * target.n * target.n
        val votes = if (mode == Mode.PHOTOS_ONLY) ByteArray(nn) else null
        val stamp = if (mode == Mode.PHOTOS_ONLY) IntArray(nn) { -1 } else null
        for (r in small.indices) {
            val m = maps[r]
            if (m != null) {
                val f = consistent(small, maps, r, nbs[r], tol)
                var cnt = 0
                for (d in f) if (d > 0f) cnt++
                if (cnt >= 200) {
                    val s = small[r]
                    if (mode == Mode.GUIDED) {
                        target.integrateMeters(f, s.w, s.h, s.fx, s.fy, s.cx, s.cy, s.pose, carve = true)
                    } else {
                        // solo la banda attorno alla superficie; il vuoto si decide a voti, sotto
                        target.integrateMeters(f, s.w, s.h, s.fx, s.fy, s.cx, s.cy, s.pose, carve = false)
                        carveVotes(target, s, f, r, votes!!, stamp!!)
                    }
                    fused++; px += cnt
                }
            }
            progress(0.8f + 0.2f * (r + 1) / small.size)
        }
        if (votes != null) target.applyCarveVotes(votes, CARVE_VOTES)
        return Out(fused, small.size, px, mode)
    }

    /** Voti «vuoto» della foto [r]: voxel attraversati dai raggi prima della superficie trovata (una volta per foto). */
    private fun carveVotes(fu: Fusion, s: Small, d: FloatArray, r: Int, votes: ByteArray, stamp: IntArray) {
        val p = s.pose
        val ox = p[12]; val oy = p[13]; val oz = p[14]
        val n = fu.n; val inv = 1f / fu.voxel; val step = 0.5f * fu.voxel
        val lo = fu.min; val sz = fu.size
        for (v in 0 until s.h) for (u in 0 until s.w) {
            val q = v * s.w + u
            val dep = d[q]; if (dep <= 0f) continue
            val xc = (u + 0.5f - s.cx) / s.fx; val yc = -(v + 0.5f - s.cy) / s.fy
            var rx = p[0] * xc + p[4] * yc - p[8]; var ry = p[1] * xc + p[5] * yc - p[9]; var rz = p[2] * xc + p[6] * yc - p[10]
            val len = sqrt(rx * rx + ry * ry + rz * rz)
            val L = dep * len
            rx /= len; ry /= len; rz /= len
            val tc = cubeHit(ox, oy, oz, rx, ry, rz, lo, sz) ?: continue
            var t = tc.first
            val tEnd = min(tc.second, L - fu.trunc)
            while (t < tEnd) {
                val i = floor((ox + rx * t - lo[0]) * inv).toInt()
                val j = floor((oy + ry * t - lo[1]) * inv).toInt()
                val k = floor((oz + rz * t - lo[2]) * inv).toInt()
                if (i in 0 until n && j in 0 until n && k in 0 until n) {
                    val idx = i + n * (j + n * k)
                    if (stamp[idx] != r) {
                        stamp[idx] = r
                        val vv = votes[idx].toInt() and 0xFF
                        if (vv < 255) votes[idx] = (vv + 1).toByte()
                    }
                }
                t += step
            }
        }
    }

    /** Ingresso e uscita del raggio (direzione unitaria) nel cubo, o null se non lo attraversa. */
    private fun cubeHit(ox: Float, oy: Float, oz: Float, rx: Float, ry: Float, rz: Float, lo: FloatArray, sz: Float): Pair<Float, Float>? {
        var t0 = 0f; var t1 = Float.MAX_VALUE
        val o = floatArrayOf(ox, oy, oz); val d = floatArrayOf(rx, ry, rz)
        for (a in 0..2) {
            if (abs(d[a]) < 1e-9f) { if (o[a] < lo[a] || o[a] > lo[a] + sz) return null; continue }
            var ta = (lo[a] - o[a]) / d[a]; var tb = (lo[a] + sz - o[a]) / d[a]
            if (ta > tb) { val t = ta; ta = tb; tb = t }
            t0 = max(t0, ta); t1 = min(t1, tb)
        }
        return if (t0 < t1) t0 to t1 else null
    }

    /** Grigio ridotto a [workW] di larghezza (media sui blocchi), intrinseci scalati. */
    internal fun shrink(v: MvsRefine.View, workW: Int): Small {
        val k = max(1, (v.w.toFloat() / workW).roundToInt())
        val w = v.w / k; val h = v.h / k
        val g = FloatArray(w * h)
        val inv = 1f / (k * k)
        for (y in 0 until h) for (x in 0 until w) {
            var s = 0
            for (j in 0 until k) { val o = (y * k + j) * v.w + x * k; for (i in 0 until k) s += v.gray[o + i].toInt() and 0xFF }
            g[y * w + x] = s * inv
        }
        val sc = 1f / k
        return Small(g, w, h, v.fx * sc, v.fy * sc, v.cx * sc, v.cy * sc, v.pose)
    }

    /** Fino a 4 foto che guardano lo stesso punto da 5°–35° di differenza (meglio vicino a 15°). */
    internal fun neighbors(sm: List<Small>, r: Int, cx: Float, cy: Float, cz: Float): IntArray {
        val a = dirTo(sm[r].pose, cx, cy, cz)
        val cand = ArrayList<Pair<Float, Int>>()
        for (q in sm.indices) {
            if (q == r) continue
            val b = dirTo(sm[q].pose, cx, cy, cz)
            val th = Math.toDegrees(acos((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).coerceIn(-1f, 1f)).toDouble()).toFloat()
            if (th < 5f || th > 35f) continue
            // il centro deve stare davanti alla camera vicina
            val p = sm[q].pose
            val dz = -(p[8] * (cx - p[12]) + p[9] * (cy - p[13]) + p[10] * (cz - p[14]))
            if (dz <= 0.05f) continue
            cand.add(abs(th - 15f) to q)
        }
        return cand.sortedBy { it.first }.take(4).map { it.second }.toIntArray()
    }

    private fun dirTo(p: FloatArray, cx: Float, cy: Float, cz: Float): FloatArray {
        val x = p[12] - cx; val y = p[13] - cy; val z = p[14] - cz
        val l = sqrt(x * x + y * y + z * z)
        return floatArrayOf(x / l, y / l, z / l)
    }

    /** Somma a finestra (2R+1)² con due passate (righe, colonne); bordi a zero. */
    private fun box(src: FloatArray, w: Int, h: Int, tmp: FloatArray, out: FloatArray) {
        for (y in 0 until h) {
            var s = 0f
            val o = y * w
            for (x in 0 until min(w, R + 1)) s += src[o + x]
            for (x in 0 until w) {
                tmp[o + x] = s
                val add = x + R + 1; val rem = x - R
                if (add < w) s += src[o + add]
                if (rem >= 0) s -= src[o + rem]
            }
        }
        for (x in 0 until w) {
            var s = 0f
            for (y in 0 until min(h, R + 1)) s += tmp[y * w + x]
            for (y in 0 until h) {
                out[y * w + x] = s
                val add = y + R + 1; val rem = y - R
                if (add < h) s += tmp[add * w + x]
                if (rem >= 0) s -= tmp[rem * w + x]
            }
        }
    }

    /** Mappa di profondità della foto [r]. */
    internal fun depthMap(sm: List<Small>, r: Int, nb: IntArray, target: Fusion, guide: Fusion?, mode: Mode): DMap? {
        val s = sm[r]; val w = s.w; val h = s.h; val n = w * h
        val p = s.pose
        val ox = p[12]; val oy = p[13]; val oz = p[14]
        // raggi nel mondo (non normalizzati: punto = o + D·profondità, profondità lungo -Z)
        val dx = FloatArray(n); val dy = FloatArray(n); val dz = FloatArray(n)
        val dmin = FloatArray(n); val dmax = FloatArray(n)
        val exit = FloatArray(n) { -1f }
        var any = 0
        for (v in 0 until h) for (u in 0 until w) {
            val q = v * w + u
            val xc = (u + 0.5f - s.cx) / s.fx; val yc = -(v + 0.5f - s.cy) / s.fy
            val rx = p[0] * xc + p[4] * yc - p[8]; val ry = p[1] * xc + p[5] * yc - p[9]; val rz = p[2] * xc + p[6] * yc - p[10]
            dx[q] = rx; dy[q] = ry; dz[q] = rz
            // in profondità lungo -Z: il raggio (rx, ry, rz) avanza di 1 in profondità per ogni unità di t
            val tc = cubeHit(ox, oy, oz, rx, ry, rz, target.min, target.size)
            if (tc != null) exit[q] = tc.second
            if (mode == Mode.GUIDED) {
                val z0 = Refine.castRayDepth(guide!!, p, xc, yc)
                if (z0 <= 0f) continue
                val m = 4f * guide.voxel
                dmin[q] = max(0.05f, z0 - m); dmax[q] = z0 + m; any++
            } else {
                // tutto il raggio fino a FAR: anche lo sfondo trova la sua profondità (serve a svuotare il cubo)
                dmin[q] = if (tc != null) max(0.05f, tc.first) else 0.1f
                dmax[q] = FAR
                if (dmin[q] < dmax[q]) any++ else dmax[q] = 0f
            }
        }
        if (any < 200) return null
        val planes = if (mode == Mode.GUIDED) 33 else 160
        // statistiche della foto di riferimento sul quadratino
        val tmp = FloatArray(n)
        val sa = FloatArray(n); val saa = FloatArray(n)
        val a2 = FloatArray(n) { s.g[it] * s.g[it] }
        box(s.g, w, h, tmp, sa); box(a2, w, h, tmp, saa)
        val area = ((2 * R + 1) * (2 * R + 1)).toFloat()
        val va = FloatArray(n) { (saa[it] - sa[it] * sa[it] / area) / area }
        val scores = FloatArray(planes * n) { -1f }
        val b = FloatArray(n); val ab = FloatArray(n); val bb = FloatArray(n); val valid = FloatArray(n)
        val sb = FloatArray(n); val sbb = FloatArray(n); val sab = FloatArray(n); val sv = FloatArray(n)
        val per = Array(nb.size) { FloatArray(n) }
        for (k in 0 until planes) {
            val f = k.toFloat() / (planes - 1)
            for ((e, qi) in nb.withIndex()) {
                val qv = sm[qi]; val qp = qv.pose
                for (q in 0 until n) {
                    if (dmax[q] <= 0f) { b[q] = 0f; valid[q] = 0f; continue }
                    // profondità uniforme nell'inverso (più fitta vicino alla camera), come nella fotogrammetria
                    val inv = 1f / dmax[q] + (1f / dmin[q] - 1f / dmax[q]) * f
                    val d = 1f / inv
                    val X = ox + dx[q] * d; val Y = oy + dy[q] * d; val Z = oz + dz[q] * d
                    val ex = X - qp[12]; val ey = Y - qp[13]; val ez = Z - qp[14]
                    val zc = -(qp[8] * ex + qp[9] * ey + qp[10] * ez)
                    if (zc <= 0.02f) { b[q] = 0f; valid[q] = 0f; continue }
                    val uq = qv.cx + qv.fx * (qp[0] * ex + qp[1] * ey + qp[2] * ez) / zc - 0.5f
                    val vq = qv.cy - qv.fy * (qp[4] * ex + qp[5] * ey + qp[6] * ez) / zc - 0.5f
                    if (uq < 0f || vq < 0f || uq >= qv.w - 1.001f || vq >= qv.h - 1.001f) { b[q] = 0f; valid[q] = 0f; continue }
                    val i = uq.toInt(); val j = vq.toInt(); val fu = uq - i; val fv = vq - j
                    val o = j * qv.w + i
                    b[q] = (qv.g[o] * (1 - fu) + qv.g[o + 1] * fu) * (1 - fv) + (qv.g[o + qv.w] * (1 - fu) + qv.g[o + qv.w + 1] * fu) * fv
                    valid[q] = 1f
                }
                for (q in 0 until n) { bb[q] = b[q] * b[q]; ab[q] = s.g[q] * b[q] }
                box(b, w, h, tmp, sb); box(bb, w, h, tmp, sbb); box(ab, w, h, tmp, sab); box(valid, w, h, tmp, sv)
                val out = per[e]
                for (q in 0 until n) {
                    if (sv[q] < area - 0.5f) { out[q] = -1f; continue }
                    val vb = (sbb[q] - sb[q] * sb[q] / area) / area
                    val cov = (sab[q] - sa[q] * sb[q] / area) / area
                    out[q] = cov / sqrt(max(va[q] * vb, 1e-6f))
                }
            }
            // media delle due foto vicine che combaciano meglio: una vicina che non vede il punto (coperto) non conta
            val o = k * n
            for (q in 0 until n) {
                var b1 = -1f; var b2 = -1f
                for (e in nb.indices) {
                    val z = per[e][q]
                    if (z > b1) { b2 = b1; b1 = z } else if (z > b2) b2 = z
                }
                scores[o + q] = if (nb.size >= 2) 0.5f * (b1 + b2) else b1
            }
        }
        val out = FloatArray(n)
        for (q in 0 until n) {
            if (dmax[q] <= 0f || va[q] < MIN_VAR) continue
            var best = -2f; var kb = -1
            for (k in 0 until planes) { val sc = scores[k * n + q]; if (sc > best) { best = sc; kb = k } }
            if (best < MIN_SCORE || kb <= 0 || kb >= planes - 1) continue
            val y0 = scores[(kb - 1) * n + q]; val y2 = scores[(kb + 1) * n + q]
            val den = y0 - 2 * best + y2
            val dk = if (den < -1e-6f) (0.5f * (y0 - y2) / den).coerceIn(-0.5f, 0.5f) else 0f
            val f = (kb + dk) / (planes - 1)
            out[q] = 1f / (1f / dmax[q] + (1f / dmin[q] - 1f / dmax[q]) * f)
        }
        return DMap(out, exit)
    }

    /**
     * Tiene i pixel della mappa [r] confermati da almeno due mappe vicine (o una, se ce n'è una sola).
     * Punto nel cubo: la vicina lo deve vedere alla stessa profondità. Punto oltre il cubo (sfondo): basta che la
     * vicina, in quel pixel, veda anche lei oltre il cubo, o non lo attraversi proprio.
     */
    internal fun consistent(sm: List<Small>, maps: Array<DMap?>, r: Int, nb: IntArray, tol: Float): FloatArray {
        val s = sm[r]; val m = maps[r]!!; val p = s.pose
        val out = FloatArray(m.d.size)
        val avail = nb.count { maps[it] != null }
        if (avail == 0) return out
        val need = min(2, avail)
        for (v in 0 until s.h) for (u in 0 until s.w) {
            val q = v * s.w + u
            val d = m.d[q]; if (d <= 0f) continue
            val far = m.exit[q] > 0f && d > m.exit[q]
            val xc = (u + 0.5f - s.cx) / s.fx; val yc = -(v + 0.5f - s.cy) / s.fy
            val X = p[12] + (p[0] * xc + p[4] * yc - p[8]) * d
            val Y = p[13] + (p[1] * xc + p[5] * yc - p[9]) * d
            val Z = p[14] + (p[2] * xc + p[6] * yc - p[10]) * d
            var agree = 0
            for (qi in nb) {
                val mq = maps[qi] ?: continue
                val qv = sm[qi]; val qp = qv.pose
                val ex = X - qp[12]; val ey = Y - qp[13]; val ez = Z - qp[14]
                val zc = -(qp[8] * ex + qp[9] * ey + qp[10] * ez)
                if (zc <= 0.02f) continue
                val uq = floor(qv.cx + qv.fx * (qp[0] * ex + qp[1] * ey + qp[2] * ez) / zc).toInt()
                val vq = floor(qv.cy - qv.fy * (qp[4] * ex + qp[5] * ey + qp[6] * ez) / zc).toInt()
                if (uq < 0 || vq < 0 || uq >= qv.w || vq >= qv.h) continue
                val o = vq * qv.w + uq
                val dq = mq.d[o]
                val ok = if (far) dq > mq.exit[o]
                         else dq > 0f && abs(dq - zc) < max(0.01f * zc, tol)
                if (ok) agree++
            }
            if (agree >= need) out[q] = d
        }
        return out
    }
}
