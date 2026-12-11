package it.nik.foto3d.scan

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import it.nik.foto3d.engine.DepthEngine
import java.io.File
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Rifinitura fotogrammetrica dello scanner, tutta sul telefono.
 *
 * La profondità di ARCore è grossolana (circa 160×90 punti): basta per la forma, non per il dettaglio fine.
 * Le foto chiave invece sono nitide e hanno la posa esatta. Per ognuna:
 *  1. dal volume già fuso si ricava la profondità vera (in metri) di ogni pixel, lanciando i raggi nel volume;
 *  2. Depth Anything V2 dà, dalla sola foto, una profondità relativa molto più fine (bordi, pieghe, rilievi);
 *  3. la seconda si porta sulla prima (scala e scostamento sull'inverso della profondità, minimi quadrati con
 *     scarto dei punti peggiori): diventa una profondità in metri col dettaglio della foto;
 *  4. si accetta solo vicino alla superficie già nota (al massimo 2 voxel grossi di scostamento), così la
 *     rifinitura aggiunge dettaglio ma non può spostare la forma;
 *  5. tutte le foto si fondono in un volume a risoluzione doppia (voxel metà), partito dal volume grossolano.
 * È la stessa idea della fotogrammetria densa (molte viste con pose note → profondità per vista → fusione),
 * con la profondità per vista stimata da una rete invece che dal confronto fra coppie di foto.
 */
object Refine {
    class Out(val fusion: Fusion, val used: Int, val tried: Int)

    fun run(coarse: Fusion, kfs: List<Keyframe>, framesDir: File, depth: DepthEngine, maxFrames: Int = 72,
            progress: (String, Float) -> Unit): Out? {
        if (!depth.ready || kfs.isEmpty()) return null
        val n = coarse.n
        val n2 = fineSize(n)
        if (n2 <= n) return null
        val fine = Fusion(n2, coarse.size / n2, coarse.min.copyOf()).also { it.planeY = coarse.planeY }
        // partenza dal volume grossolano (vicino più prossimo), con peso basso: le foto decidono il dettaglio
        progress("Rifinitura: preparo il volume fine…", 0f)
        for (k in 0 until n2) for (j in 0 until n2) for (i in 0 until n2) {
            val qc = (i * n / n2) + n * ((j * n / n2) + n * (k * n / n2))
            val q = i + n2 * (j + n2 * k)
            fine.f[q] = coarse.f[qc]
            fine.w[q] = min(3, coarse.w[qc].toInt() and 0xFF).toByte()
        }
        // foto chiave distribuite su tutta la scansione
        val avail = kfs.filter { File(framesDir, it.file).exists() }
        if (avail.isEmpty()) return null
        val pick = if (avail.size <= maxFrames) avail else List(maxFrames) { avail[(it * avail.size) / maxFrames] }
        var used = 0
        val batch = 6
        for (b0 in pick.indices step batch) {
            val group = pick.subList(b0, min(pick.size, b0 + batch))
            val bmps = group.map { kf -> runCatching { BitmapFactory.decodeFile(File(framesDir, kf.file).path) }.getOrNull() }
            val ok = group.indices.filter { bmps[it] != null }
            val maps = runCatching { depth.estimate(ok.map { bmps[it]!! }) }.getOrNull() ?: emptyList()
            for ((mi, gi) in ok.withIndex()) {
                val map = maps.getOrNull(mi) ?: continue
                val kf = group[gi]; val bmp = bmps[gi]!!
                if (frame(coarse, fine, kf, bmp.width, bmp.height, map)) used++
                progress("Rifinitura dalle foto: ${b0 + gi + 1} di ${pick.size}", (b0 + gi + 1f) / pick.size)
            }
            bmps.forEach { it?.recycle() }
        }
        return if (used >= 3) Out(fine, used, pick.size) else null
    }

    /**
     * Lato del volume fine: il doppio del grossolano se la memoria lo permette, altrimenti il più grande che ci sta
     * (volume + copia per la superficie + margine), multiplo di 16. Con la scansione a 192 il doppio non entra quasi mai.
     */
    fun fineSize(n: Int): Int {
        System.gc()
        val rt = Runtime.getRuntime()
        val free = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory())
        // picco all'export: campo 4 + peso 1 + celle di SurfaceNets 4 + mesh/colori ~3 (il campo finale ora è in loco).
        // Si tiene fuori anche ciò che serve alla rifinitura (foto, mappe di profondità: ~40 MB) e un margine del 35%
        // per la frammentazione: con 512 MB di heap un'allocazione grande può fallire anche con memoria «libera».
        val perVoxel = 4 + 1 + 4 + 3
        val budget = (free - 40L * 1024 * 1024) * 0.65
        var n2 = n * 2
        while (n2 > n && n2.toLong() * n2 * n2 * perVoxel > budget) n2 -= 16
        return n2
    }

    /** Una foto chiave: profondità grossolana dal volume, profondità fine dalla rete, fusione nel volume fine. */
    private fun frame(coarse: Fusion, fine: Fusion, kf: Keyframe, iw: Int, ih: Int, map: DepthEngine.Map): Boolean {
        // risoluzione di lavoro: metà della foto (le foto chiave di ARCore sono di solito 640×480)
        val s = if (iw > 400) 0.5f else 1f
        val dw = (iw * s).toInt(); val dh = (ih * s).toInt()
        // intrinseci della foto chiave (riferiti a kf.w × kf.h) portati a dw × dh
        val sx = dw.toFloat() / kf.w; val sy = dh.toFloat() / kf.h
        val fx = kf.fx * sx; val fy = kf.fy * sy; val cx = kf.cx * sx; val cy = kf.cy * sy
        val pose = kf.pose
        val zc = FloatArray(dw * dh)   // profondità (lungo -Z della camera) dal volume, 0 = niente
        val disp = FloatArray(dw * dh)
        var nValid = 0
        for (v in 0 until dh) for (u in 0 until dw) {
            val p = v * dw + u
            val z = castRay(coarse, pose, (u + 0.5f - cx) / fx, -(v + 0.5f - cy) / fy)
            if (z <= 0f) continue
            val dv = map.at((u + 0.5f) / dw, (v + 0.5f) / dh)
            if (dv.isNaN() || dv <= 0f) continue
            zc[p] = z; disp[p] = dv; nValid++
        }
        if (nValid < 500) return false
        // 1/z ≈ a·disp + b, minimi quadrati; secondo giro senza il 25% dei punti peggiori
        var a = 0.0; var b = 0.0
        var keep = BooleanArray(dw * dh) { zc[it] > 0f }
        repeat(2) { pass ->
            var sx2 = 0.0; var sxy = 0.0; var sxs = 0.0; var sys = 0.0; var cnt = 0
            for (p in zc.indices) if (keep[p]) {
                val x = disp[p].toDouble(); val y = 1.0 / zc[p]
                sx2 += x * x; sxy += x * y; sxs += x; sys += y; cnt++
            }
            if (cnt < 300) return false
            val den = cnt * sx2 - sxs * sxs
            if (abs(den) < 1e-12) return false
            a = (cnt * sxy - sxs * sys) / den; b = (sys - a * sxs) / cnt
            if (pass == 0) {
                val res = FloatArray(cnt); var c = 0
                for (p in zc.indices) if (keep[p]) res[c++] = abs((a * disp[p] + b - 1.0 / zc[p]).toFloat())
                val thr = res.sorted()[(cnt * 3) / 4]
                keep = BooleanArray(dw * dh) { p -> zc[p] > 0f && abs((a * disp[p] + b - 1.0 / zc[p]).toFloat()) <= thr }
            }
        }
        if (a <= 0.0) return false   // la rete deve dire «più vicino» dove il volume dice più vicino
        // accordo: correlazione fra le due profondità sui punti tenuti
        var mx = 0.0; var my = 0.0; var c = 0
        for (p in zc.indices) if (keep[p]) { mx += a * disp[p] + b; my += 1.0 / zc[p]; c++ }
        mx /= c; my /= c
        var sxy = 0.0; var sxx = 0.0; var syy = 0.0
        for (p in zc.indices) if (keep[p]) {
            val x = a * disp[p] + b - mx; val y = 1.0 / zc[p] - my
            sxy += x * y; sxx += x * x; syy += y * y
        }
        val r = sxy / sqrt(max(1e-18, sxx * syy))
        if (r < 0.8) return false
        // profondità fine in metri, solo vicino alla superficie nota
        val lim = 2f * coarse.voxel
        val dm = FloatArray(dw * dh)
        var nf = 0
        for (p in zc.indices) {
            if (zc[p] <= 0f) continue
            val inv = a * disp[p] + b
            if (inv <= 1e-6) continue
            val z = (1.0 / inv).toFloat()
            if (abs(z - zc[p]) > lim) continue
            dm[p] = z; nf++
        }
        if (nf < 300) return false
        fine.integrateMeters(dm, dw, dh, fx, fy, cx, cy, pose, carve = true)
        return true
    }

    /** Profondità (metri lungo -Z) della superficie del volume vista dal pixel (xc, yc) della camera; 0 = niente. */
    internal fun castRayDepth(fu: Fusion, pose: FloatArray, xc: Float, yc: Float): Float = castRay(fu, pose, xc, yc)

    /**
     * Raggio dalla camera per il pixel (xc, yc) a z = -1 (convenzione di Fusion): primo passaggio da fuori (< 0)
     * a dentro (> 0) fra voxel visti, con interpolazione lineare dello zero. Ritorna la profondità lungo -Z della
     * camera in metri, 0 se il raggio non tocca la superficie.
     */
    private fun castRay(fu: Fusion, pose: FloatArray, xc: Float, yc: Float): Float {
        val ox = pose[12]; val oy = pose[13]; val oz = pose[14]
        var rx = pose[0] * xc + pose[4] * yc - pose[8]
        var ry = pose[1] * xc + pose[5] * yc - pose[9]
        var rz = pose[2] * xc + pose[6] * yc - pose[10]
        val len = sqrt(rx * rx + ry * ry + rz * rz)
        rx /= len; ry /= len; rz /= len
        val n = fu.n; val vs = fu.voxel; val mn = fu.min; val sz = fu.size
        var t0 = 0f; var t1 = 1e9f
        for (ax in 0..2) {
            val o = if (ax == 0) ox else if (ax == 1) oy else oz
            val r = if (ax == 0) rx else if (ax == 1) ry else rz
            val lo = mn[ax]; val hi = mn[ax] + sz
            if (abs(r) < 1e-9f) { if (o < lo || o > hi) return 0f; continue }
            var a = (lo - o) / r; var b = (hi - o) / r
            if (a > b) { val tt = a; a = b; b = tt }
            t0 = max(t0, a); t1 = min(t1, b)
        }
        if (t0 >= t1) return 0f
        val inv = 1f / vs
        var prevV = Float.NaN; var prevT = 0f
        var t = t0 + 1e-4f
        while (t <= t1) {
            val i = floor((ox + rx * t - mn[0]) * inv).toInt()
            val j = floor((oy + ry * t - mn[1]) * inv).toInt()
            val k = floor((oz + rz * t - mn[2]) * inv).toInt()
            if (i in 0 until n && j in 0 until n && k in 0 until n) {
                val q = i + n * (j + n * k)
                val seen = fu.w[q].toInt() != 0
                val v = fu.f[q]
                if (seen && !prevV.isNaN() && prevV < 0f && v > 0f) {
                    val tz = prevT + (t - prevT) * (-prevV / (v - prevV))
                    return tz / len   // lunghezza lungo il raggio → profondità lungo -Z
                }
                prevV = if (seen) v else Float.NaN; prevT = t
            }
            t += vs * 0.5f
        }
        return 0f
    }
}
