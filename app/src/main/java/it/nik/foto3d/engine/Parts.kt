package it.nik.foto3d.engine

import android.graphics.Bitmap
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.PoseLandmark
import com.google.mlkit.vision.pose.defaults.PoseDetectorOptions
import it.nik.foto3d.mesh.FloatList
import it.nik.foto3d.mesh.IntList
import it.nik.foto3d.mesh.Mesh
import it.nik.foto3d.mesh.Printable
import it.nik.foto3d.mesh.SurfaceNets
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Testa e mani rifatte a parte (tutto sul telefono).
 *
 * Il viso e le mani occupano pochi pixel della foto intera, quindi TripoSR li vede sfocati. Qui:
 * 1. si trovano testa e mani nella foto (ML Kit Pose, sul telefono; senza persona: la testa dalla sagoma);
 * 2. si ritaglia ogni parte dalla foto a piena risoluzione e la si fa analizzare da sola a TripoSR;
 * 3. si allinea la parte al corpo confrontando le sagome (stessa vista frontale) e la profondità;
 * 4. si toglie quella zona dal corpo e la si sostituisce con la parte, calcolata su una griglia fine solo lì,
 *    con un tratto di sovrapposizione (collo, polso) perché nella stampa le due parti si saldino.
 * Il viso può essere reso simmetrico (destra = sinistra) quando la ricostruzione esce storta.
 *
 * Coordinate del modello TripoSR: Z in su, la foto è vista lungo X; asse orizzontale della foto = ±Y
 * (il segno si ricava confrontando la sagoma con la foto).
 */
object Parts {
    enum class Kind(val label: String) { HEAD("testa"), HAND_L("mano sinistra"), HAND_R("mano destra") }

    /** Zona nella foto preparata (pixel 0..size): riquadro, punto di taglio e direzione verso la parte. */
    class Region(val kind: Kind, val u0: Float, val v0: Float, val u1: Float, val v1: Float,
                 val cutU: Float, val cutV: Float, val dirU: Float, val dirV: Float)

    private val detector by lazy {
        PoseDetection.getClient(PoseDetectorOptions.Builder().setDetectorMode(PoseDetectorOptions.SINGLE_IMAGE_MODE).build())
    }

    // ------------------------------------------------------------------ 1. dove sono testa e mani
    fun detect(prep: Segmenter.Prepared, wantHead: Boolean, wantHands: Boolean): List<Region> {
        val size = prep.size
        val out = ArrayList<Region>()
        val pose = runCatching { Tasks.await(detector.process(InputImage.fromBitmap(prep.preview, 0)), 40, TimeUnit.SECONDS) }.getOrNull()
        fun lm(t: Int) = pose?.getPoseLandmark(t)?.takeIf { it.inFrameLikelihood > 0.5f }?.position
        val eyes = listOfNotNull(lm(PoseLandmark.LEFT_EYE), lm(PoseLandmark.RIGHT_EYE))
        val mouth = listOfNotNull(lm(PoseLandmark.LEFT_MOUTH), lm(PoseLandmark.RIGHT_MOUTH))
        val nose = lm(PoseLandmark.NOSE)
        if (wantHead) {
            if (eyes.size == 2 && mouth.isNotEmpty() && nose != null) {
                val eyeV = eyes.map { it.y }.average().toFloat()
                val mouthV = mouth.map { it.y }.average().toFloat()
                val cu = nose.x
                // proporzioni: occhi a metà testa, bocca a circa 1/3 tra occhi e mento
                val headH = max((mouthV - eyeV) / 0.32f, hypot(eyes[0].x - eyes[1].x, eyes[0].y - eyes[1].y) * 2.6f)
                val ears = listOfNotNull(lm(PoseLandmark.LEFT_EAR), lm(PoseLandmark.RIGHT_EAR))
                val headW = max(if (ears.size == 2) abs(ears[0].x - ears[1].x) * 1.3f else 0f, headH * 0.8f)
                val top = min(maskTop(prep, cu - headW * 0.4f, cu + headW * 0.4f, eyeV) ?: (eyeV - headH * 0.6f), eyeV - headH * 0.45f)
                val chin = eyeV + headH * 0.5f
                val cut = chin + headH * 0.12f
                out.add(Region(Kind.HEAD, cu - headW * 0.75f, top - headH * 0.06f, cu + headW * 0.75f, cut + headH * 0.18f,
                    cu, cut, 0f, -1f))
            } else headFromSilhouette(prep)?.let { out.add(it) }
        }
        if (wantHands && pose != null) {
            for ((kind, w, e, fingers) in listOf(
                Quad(Kind.HAND_L, PoseLandmark.LEFT_WRIST, PoseLandmark.LEFT_ELBOW, listOf(PoseLandmark.LEFT_PINKY, PoseLandmark.LEFT_INDEX, PoseLandmark.LEFT_THUMB)),
                Quad(Kind.HAND_R, PoseLandmark.RIGHT_WRIST, PoseLandmark.RIGHT_ELBOW, listOf(PoseLandmark.RIGHT_PINKY, PoseLandmark.RIGHT_INDEX, PoseLandmark.RIGHT_THUMB)),
            )) {
                val wr = lm(w) ?: continue
                val f = fingers.mapNotNull { lm(it) }
                if (f.isEmpty()) continue
                val hu = f.map { it.x }.average().toFloat(); val hv = f.map { it.y }.average().toFloat()
                var du = hu - wr.x; var dv = hv - wr.y
                lm(e)?.let { el -> du = wr.x - el.x; dv = wr.y - el.y }  // direzione dell'avambraccio, più stabile
                val dl = hypot(du, dv).takeIf { it > 1e-3f } ?: continue
                du /= dl; dv /= dl
                // i punti di ML Kit sono sulle nocche: la mano vera è circa il doppio
                val len = max(f.maxOf { hypot(it.x - wr.x, it.y - wr.y) } * 2.3f, size * 0.035f)
                val cu = wr.x + du * len * 0.45f; val cv = wr.y + dv * len * 0.45f
                val half = len * 0.75f
                out.add(Region(kind, cu - half, cv - half, cu + half, cv + half, wr.x - du * len * 0.05f, wr.y - dv * len * 0.05f, du, dv))
            }
        }
        return out
    }

    private data class Quad(val kind: Kind, val w: Int, val e: Int, val f: List<Int>)

    private fun maskTop(p: Segmenter.Prepared, ua: Float, ub: Float, below: Float): Float? {
        val s = p.size
        for (v in 0 until below.toInt().coerceIn(0, s)) for (u in ua.toInt().coerceIn(0, s - 1)..ub.toInt().coerceIn(0, s - 1))
            if (p.mask[v * s + u] > 0.5f) return v.toFloat()
        return null
    }

    /** Senza punti del corpo: la testa è sopra la riga più stretta della sagoma nella parte alta. */
    private fun headFromSilhouette(p: Segmenter.Prepared): Region? {
        val s = p.size
        val rows = IntArray(s); val left = IntArray(s) { s }; val right = IntArray(s) { -1 }
        for (v in 0 until s) for (u in 0 until s) if (p.mask[v * s + u] > 0.5f) { rows[v]++; left[v] = min(left[v], u); right[v] = max(right[v], u) }
        val top = rows.indexOfFirst { it > 0 }; val bot = rows.indexOfLast { it > 0 }
        if (top < 0 || bot - top < 40) return null
        val h = bot - top
        var neck = -1; var best = Int.MAX_VALUE
        for (v in top + (h * 0.08f).toInt()..top + (h * 0.35f).toInt()) if (rows[v] in 1 until best) { best = rows[v]; neck = v }
        if (neck < 0) return null
        val headRows = (top..neck).filter { rows[it] > 0 }
        val ua = headRows.minOf { left[it] }.toFloat(); val ub = headRows.maxOf { right[it] }.toFloat()
        val hh = (neck - top).toFloat()
        // testa troppo larga rispetto all'altezza: non è una testa (es. un vaso)
        if (ub - ua > hh * 2.2f) return null
        val cu = (ua + ub) / 2
        return Region(Kind.HEAD, ua - hh * 0.1f, top - hh * 0.05f, ub + hh * 0.1f, neck + hh * 0.25f, cu, neck.toFloat(), 0f, -1f)
    }

    // ------------------------------------------------------------------ 3. dalla foto preparata al modello e ritorno
    /** Corrispondenza foto preparata ↔ modello: Y = ay·u + by, Z = az·v + bz (sagoma frontale). */
    class Reg(val ay: Float, val by: Float, val az: Float, val bz: Float) {
        fun y(u: Float) = ay * u + by
        fun z(v: Float) = az * v + bz
        fun u(y: Float) = (y - by) / ay
        fun v(z: Float) = (z - bz) / az
    }

    /** Sagoma del volume vista di fronte (proiezione lungo X) confrontata con la maschera: scala, posizione e verso. */
    fun register(field: FloatArray, n: Int, thr: Float, r: Float, mask: FloatArray, size: Int, forceSign: Float? = null): Reg {
        val occ = BooleanArray(n * n)  // [j + n*k]
        for (k in 0 until n) for (j in 0 until n) for (i in 0 until n) if (field[i + n * (j + n * k)] > thr) { occ[j + n * k] = true }
        var j0 = n; var j1 = -1; var k0 = n; var k1 = -1
        for (k in 0 until n) for (j in 0 until n) if (occ[j + n * k]) { j0 = min(j0, j); j1 = max(j1, j); k0 = min(k0, k); k1 = max(k1, k) }
        var u0 = size; var u1 = -1; var v0 = size; var v1 = -1
        for (v in 0 until size) for (u in 0 until size) if (mask[v * size + u] > 0.5f) { u0 = min(u0, u); u1 = max(u1, u); v0 = min(v0, v); v1 = max(v1, v) }
        require(j1 >= 0 && u1 >= 0) { "sagoma vuota" }
        val cell = 2f * r / (n - 1)
        val yA = -r + j0 * cell; val yB = -r + j1 * cell; val zA = -r + k0 * cell; val zB = -r + k1 * cell
        val az = -(zB - zA) / max(1, v1 - v0); val bz = zB - az * v0          // v in giù, Z in su
        fun make(sign: Float): Reg {
            val ay = sign * (yB - yA) / max(1, u1 - u0)
            val by = if (sign > 0) yA - ay * u0 else yB - ay * u0
            return Reg(ay, by, az, bz)
        }
        if (forceSign != null) return make(forceSign)
        // il verso giusto è quello in cui la sagoma del modello combacia meglio con la foto
        fun iou(rg: Reg): Float {
            var inter = 0; var uni = 0
            for (k in k0..k1) for (j in j0..j1) {
                val u = rg.u(-r + j * cell).roundToInt(); val v = rg.v(-r + k * cell).roundToInt()
                val m = u in 0 until size && v in 0 until size && mask[v * size + u] > 0.5f
                val o = occ[j + n * k]
                if (m && o) inter++; if (m || o) uni++
            }
            return inter.toFloat() / max(1, uni)
        }
        val a = make(1f); val b = make(-1f)
        return if (iou(a) >= iou(b)) a else b
    }

    /** Media della profondità (X) dei campioni pieni nel riquadro (Y, Z) indicato. */
    fun depthCenter(field: FloatArray, n: Int, thr: Float, r: Float, ya: Float, yb: Float, za: Float, zb: Float): Float? {
        val cell = 2f * r / (n - 1)
        var s = 0.0; var c = 0
        for (k in 0 until n) { val z = -r + k * cell; if (z < za || z > zb) continue
            for (j in 0 until n) { val y = -r + j * cell; if (y < ya || y > yb) continue
                for (i in 0 until n) if (field[i + n * (j + n * k)] > thr) { s += -r + i * cell; c++ } } }
        return if (c > 0) (s / c).toFloat() else null
    }

    /** Trasformazione dal modello della parte al modello del corpo (scala per asse + traslazione). */
    class Xform(val sx: Float, val sy: Float, val sz: Float, val tx: Float, val ty: Float, val tz: Float) {
        fun toBody(x: Float, y: Float, z: Float, o: FloatArray) { o[0] = sx * x + tx; o[1] = sy * y + ty; o[2] = sz * z + tz }
        fun toPart(x: Float, y: Float, z: Float, o: FloatArray) { o[0] = (x - tx) / sx; o[1] = (y - ty) / sy; o[2] = (z - tz) / sz }
    }

    // ------------------------------------------------------------------ 4. sostituzione nel corpo e mesh della parte
    /** Il riquadro della parte nel modello del corpo, con il piano di taglio. */
    class Zone(val ya: Float, val yb: Float, val za: Float, val zb: Float,
               val cy: Float, val cz: Float, val dy: Float, val dz: Float) {
        /** > 0 dal lato della parte rispetto al piano di taglio. */
        fun side(y: Float, z: Float) = (y - cy) * dy + (z - cz) * dz
        fun inside(y: Float, z: Float) = y in ya..yb && z in za..zb
    }

    fun zoneOf(rg: Region, body: Reg): Zone {
        val y0 = body.y(rg.u0); val y1 = body.y(rg.u1); val z0 = body.z(rg.v0); val z1 = body.z(rg.v1)
        var dy = body.ay * rg.dirU; var dz = body.az * rg.dirV
        val l = sqrt(dy * dy + dz * dz).takeIf { it > 1e-9f } ?: 1f
        dy /= l; dz /= l
        return Zone(min(y0, y1), max(y0, y1), min(z0, z1), max(z0, z1), body.y(rg.cutU), body.z(rg.cutV), dy, dz)
    }

    /** Toglie dal corpo la parte oltre il piano di taglio dentro il riquadro (resta un taglio netto). */
    fun carve(field: FloatArray, n: Int, r: Float, z: Zone, thr: Float, xRange: Pair<Float, Float>) {
        val cell = 2f * r / (n - 1)
        for (k in 0 until n) { val zz = -r + k * cell
            for (j in 0 until n) { val yy = -r + j * cell
                if (!z.inside(yy, zz) || z.side(yy, zz) <= 0f) continue
                for (i in 0 until n) {
                    val xx = -r + i * cell
                    if (xx < xRange.first || xx > xRange.second) continue
                    val q = i + n * (j + n * k); if (field[q] > thr) field[q] = thr - 1f
                } } }
    }

    /** Estensione in profondità (X) del corpo nel riquadro, allargata del margine indicato. */
    fun depthRange(field: FloatArray, n: Int, thr: Float, r: Float, z: Zone, margin: Float): Pair<Float, Float>? {
        val cell = 2f * r / (n - 1)
        var a = Float.MAX_VALUE; var b = -Float.MAX_VALUE
        for (k in 0 until n) { val zz = -r + k * cell
            for (j in 0 until n) { val yy = -r + j * cell
                if (!z.inside(yy, zz)) continue
                for (i in 0 until n) if (field[i + n * (j + n * k)] > thr) { val xx = -r + i * cell; a = min(a, xx); b = max(b, xx) } } }
        if (a > b) return null
        val w = b - a
        return (a - w * margin) to (b + w * margin)
    }

    /**
     * Mesh della parte nel modello del corpo, su una griglia fine solo nel suo riquadro.
     * density = densità della parte (punti nel modello della parte). symmetry 0..1: quanto rendere uguali destra e sinistra.
     * overlap = quanto la parte entra nel corpo oltre il taglio (unità del modello).
     */
    fun partMesh(zone: Zone, xRange: Pair<Float, Float>, m: Int, thr: Float, x: Xform, partR: Float,
                 density: (FloatArray) -> FloatArray, symmetry: Float, overlap: Float, mirrorY: Float?,
                 hole: ((Float, Float, Float) -> Boolean)? = null): Mesh? {
        val ya = zone.ya; val za = zone.za; val xa = xRange.first
        val ext = max(max(zone.yb - zone.ya, zone.zb - zone.za), xRange.second - xRange.first)
        val cell = ext / (m - 1)
        val cnt = m * m * m
        val pts = FloatArray(cnt * 3); val o = FloatArray(3)
        var q = 0
        for (k in 0 until m) for (j in 0 until m) for (i in 0 until m) {
            x.toPart(xa + i * cell, ya + j * cell, za + k * cell, o)
            pts[q++] = o[0]; pts[q++] = o[1]; pts[q++] = o[2]
        }
        var d = densityChunked(pts, density)
        if (symmetry > 0f && mirrorY != null) {
            // stessa griglia specchiata rispetto al piano centrale (Y = mirrorY nel corpo)
            val mp = FloatArray(cnt * 3); q = 0
            for (k in 0 until m) for (j in 0 until m) for (i in 0 until m) {
                x.toPart(xa + i * cell, 2 * mirrorY - (ya + j * cell), za + k * cell, o)
                mp[q++] = o[0]; mp[q++] = o[1]; mp[q++] = o[2]
            }
            val dm = densityChunked(mp, density)
            d = FloatArray(cnt) { (1f - symmetry * 0.5f) * d[it] + symmetry * 0.5f * dm[it] }
        }
        val g = FloatArray(cnt)
        for (k in 0 until m) for (j in 0 until m) for (i in 0 until m) {
            val idx = i + m * (j + m * k)
            val yy = ya + j * cell; val zz = za + k * cell
            // fuori dal cubo del modello della parte non c'è niente; dietro il taglio solo il tratto di saldatura
            x.toPart(xa + i * cell, yy, zz, o)
            val inPart = abs(o[0]) < partR && abs(o[1]) < partR && abs(o[2]) < partR
            g[idx] = if (!inPart || zone.side(yy, zz) < -overlap) -1f else d[idx] - thr
            if (hole != null && hole(xa + i * cell, yy, zz)) g[idx] = -1f
            if (i == 0 || j == 0 || k == 0 || i == m - 1 || j == m - 1 || k == m - 1) g[idx] = min(g[idx], -1f)
        }
        if (Printable.keepMainBodies(g, m) < 0) return null
        val mesh = SurfaceNets.build(g, m)
        if (mesh.tCount == 0) return null
        Printable.taubin(mesh, 3, BooleanArray(mesh.vCount), 2)
        for (v in 0 until mesh.vCount) {  // da celle a coordinate del corpo
            mesh.pos[v * 3] = xa + mesh.pos[v * 3] * cell
            mesh.pos[v * 3 + 1] = ya + mesh.pos[v * 3 + 1] * cell
            mesh.pos[v * 3 + 2] = za + mesh.pos[v * 3 + 2] * cell
        }
        return mesh
    }

    private fun densityChunked(pts: FloatArray, density: (FloatArray) -> FloatArray): FloatArray {
        val n = pts.size / 3; val out = FloatArray(n)
        val chunk = 262144
        var s = 0
        while (s < n) {
            val c = min(chunk, n - s)
            System.arraycopy(density(pts.copyOfRange(s * 3, (s + c) * 3)), 0, out, s, c)
            s += c
        }
        return out
    }

    /** Quanto è storto il viso: differenza media tra la densità e la sua immagine speccchiata (0 = simmetrico). */
    fun asymmetry(zone: Zone, xRange: Pair<Float, Float>, x: Xform, thr: Float, density: (FloatArray) -> FloatArray, mirrorY: Float): Float {
        val m = 28; val o = FloatArray(3)
        val pts = FloatArray(m * m * m * 3); val mp = FloatArray(m * m * m * 3); var q = 0
        for (k in 0 until m) for (j in 0 until m) for (i in 0 until m) {
            val xx = xRange.first + (xRange.second - xRange.first) * i / (m - 1)
            val yy = zone.ya + (zone.yb - zone.ya) * j / (m - 1); val zz = zone.za + (zone.zb - zone.za) * k / (m - 1)
            x.toPart(xx, yy, zz, o); pts[q] = o[0]; pts[q + 1] = o[1]; pts[q + 2] = o[2]
            x.toPart(xx, 2 * mirrorY - yy, zz, o); mp[q] = o[0]; mp[q + 1] = o[1]; mp[q + 2] = o[2]
            q += 3
        }
        val a = density(pts); val b = density(mp)
        var diff = 0; var tot = 0
        for (t in a.indices) { val ia = a[t] > thr; val ib = b[t] > thr; if (ia || ib) { tot++; if (ia != ib) diff++ } }
        return diff.toFloat() / max(1, tot)
    }

    /** Piano centrale del viso: la Y in cui la parte è più simmetrica (cercata attorno al centro del riquadro). */
    fun bestMirror(zone: Zone, xRange: Pair<Float, Float>, x: Xform, thr: Float, density: (FloatArray) -> FloatArray): Float {
        val c = (zone.ya + zone.yb) / 2; val w = zone.yb - zone.ya
        var best = c; var bestA = Float.MAX_VALUE
        for (t in -4..4) {
            val y = c + t * w * 0.025f
            val a = asymmetry(zone, xRange, x, thr, density, y)
            if (a < bestA) { bestA = a; best = y }
        }
        return best
    }

    /** Centro (x, y) e larghezza (lungo Y) della sezione del corpo appena sotto il taglio. */
    fun neckSection(field: FloatArray, n: Int, thr: Float, r: Float, z: Zone, xRange: Pair<Float, Float>): Triple<Float, Float, Float>? {
        val cell = 2f * r / (n - 1)
        var sx = 0.0; var sy = 0.0; var c = 0; var ya = Float.MAX_VALUE; var yb = -Float.MAX_VALUE
        for (k in 0 until n) { val zz = -r + k * cell
            for (j in 0 until n) { val yy = -r + j * cell
                if (!z.inside(yy, zz)) continue
                val sd = z.side(yy, zz); if (sd > 0f || sd < -2.5f * cell) continue
                for (i in 0 until n) { val xx = -r + i * cell
                    if (xx < xRange.first || xx > xRange.second || field[i + n * (j + n * k)] <= thr) continue
                    sx += xx; sy += yy; c++; ya = min(ya, yy); yb = max(yb, yy) } } }
        return if (c < 4) null else Triple((sx / c).toFloat(), (sy / c).toFloat(), yb - ya)
    }

    /** Punti della superficie (celle piene con un vicino vuoto), al massimo maxPts, in coordinate modello. */
    fun surfacePoints(field: FloatArray, n: Int, thr: Float, r: Float, maxPts: Int): FloatArray {
        val cell = 2f * r / (n - 1)
        val idx = IntList(1 shl 16)
        for (k in 1 until n - 1) for (j in 1 until n - 1) for (i in 1 until n - 1) {
            val q = i + n * (j + n * k)
            if (field[q] <= thr) continue
            if (field[q - 1] <= thr || field[q + 1] <= thr || field[q - n] <= thr || field[q + n] <= thr ||
                field[q - n * n] <= thr || field[q + n * n] <= thr) idx.add(q)
        }
        val step = max(1, idx.size / maxPts)
        val out = FloatList(idx.size / step * 3 + 3)
        var t = 0
        while (t < idx.size) {
            val q = idx[t]; val i = q % n; val j = (q / n) % n; val k = q / (n * n)
            out.add(-r + i * cell); out.add(-r + j * cell); out.add(-r + k * cell)
            t += step
        }
        return out.toArray()
    }

    /** Lato più lungo del volume pieno (unità modello). */
    fun occupiedMax(field: FloatArray, n: Int, thr: Float, r: Float): Float {
        val lo = IntArray(3) { n }; val hi = IntArray(3) { -1 }
        for (k in 0 until n) for (j in 0 until n) for (i in 0 until n) if (field[i + n * (j + n * k)] > thr) {
            lo[0] = min(lo[0], i); hi[0] = max(hi[0], i); lo[1] = min(lo[1], j); hi[1] = max(hi[1], j); lo[2] = min(lo[2], k); hi[2] = max(hi[2], k)
        }
        return (0..2).maxOf { hi[it] - lo[it] } * 2f * r / (n - 1)
    }

    /** Cilindro chiuso (perno) da c + a·t0 a c + a·t1, raggio rad, colore grigio chiaro. */
    fun cylinder(c: FloatArray, a: FloatArray, rad: Float, t0: Float, t1: Float, seg: Int = 40): Mesh {
        // due assi perpendicolari ad a
        val ref = if (abs(a[0]) < 0.9f) floatArrayOf(1f, 0f, 0f) else floatArrayOf(0f, 1f, 0f)
        val u = floatArrayOf(a[1] * ref[2] - a[2] * ref[1], a[2] * ref[0] - a[0] * ref[2], a[0] * ref[1] - a[1] * ref[0])
        val ul = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]); for (q in 0..2) u[q] /= ul
        val w = floatArrayOf(a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2], a[0] * u[1] - a[1] * u[0])
        val pos = FloatList(seg * 6 + 6); val idx = IntList(seg * 12)
        for (ring in 0..1) {
            val t = if (ring == 0) t0 else t1
            for (s in 0 until seg) {
                val ang = 2.0 * Math.PI * s / seg
                val ca = kotlin.math.cos(ang).toFloat() * rad; val sa = kotlin.math.sin(ang).toFloat() * rad
                for (q in 0..2) pos.add(c[q] + a[q] * t + u[q] * ca + w[q] * sa)
            }
        }
        val b0 = 2 * seg; val b1 = 2 * seg + 1
        for (q in 0..2) pos.add(c[q] + a[q] * t0)
        for (q in 0..2) pos.add(c[q] + a[q] * t1)
        for (s in 0 until seg) {
            val s1 = (s + 1) % seg
            idx.add(s); idx.add(s1); idx.add(seg + s1); idx.add(s); idx.add(seg + s1); idx.add(seg + s)  // fianco
            idx.add(b0); idx.add(s1); idx.add(s)          // fondo
            idx.add(b1); idx.add(seg + s); idx.add(seg + s1)  // cima
        }
        val p = pos.toArray()
        return Mesh(p, idx.toArray(), FloatArray(p.size) { 0.82f })
    }

    /** Unisce più mesh (tutte con o senza colori). */
    fun merge(parts: List<Mesh>): Mesh {
        val pos = FloatList(1 shl 20); val col = FloatList(1 shl 20)
        val idx = IntList(1 shl 20)
        var base = 0
        val colored = parts.all { it.col != null }
        for (m in parts) {
            for (v in m.pos) pos.add(v)
            if (colored) for (v in m.col!!) col.add(v)
            for (i in m.idx) idx.add(base + i)
            base += m.vCount
        }
        return Mesh(pos.toArray(), idx.toArray(), if (colored) col.toArray() else null)
    }
}
