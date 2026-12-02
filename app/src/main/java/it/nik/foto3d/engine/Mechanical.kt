package it.nik.foto3d.engine

import android.graphics.Bitmap
import it.nik.foto3d.mesh.Mesh
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pezzi meccanici di rivoluzione (viti, perni, alberi, distanziali, bulloni con dado) ricostruiti GEOMETRICI
 * dalla sagoma della foto: niente IA che «immagina», ma misure.
 *  1. asse del pezzo dalla sagoma (componenti principali), profilo del raggio lungo l'asse
 *  2. tratti a diametro costante; dove il bordo ha un'ondulazione regolare c'è un filetto: il passo si misura
 *     (autocorrelazione del bordo) e si aggancia alla tabella ISO metrica più vicina
 *  3. un tratto corto più largo accanto a un filetto è un dado: esagono con la chiave della tabella DIN
 *  4. superficie esatta: cilindri, filetto elicoidale col profilo ISO (destro), esagono, smussi alle estremità
 * Scala: dalla «quota reale» (lunghezza o diametro massimo); senza quota si stima 80 mm di lunghezza.
 */
object Mechanical {

    class Thread(val pitch: Float, val depth: Float, val nominal: Float?, val measuredPitch: Float)
    class Segment(var z0: Float, var z1: Float, var r: Float, var thread: Thread? = null, var hexAf: Float? = null)
    class Result(val mesh: Mesh, val notes: List<String>, val segments: List<Segment>)

    // ISO 261/262: diametro → passo grosso, passi fini
    private val ISO = listOf(
        floatArrayOf(2f, 0.4f, 0.25f), floatArrayOf(2.5f, 0.45f, 0.35f), floatArrayOf(3f, 0.5f, 0.35f),
        floatArrayOf(4f, 0.7f, 0.5f), floatArrayOf(5f, 0.8f, 0.5f), floatArrayOf(6f, 1f, 0.75f),
        floatArrayOf(8f, 1.25f, 1f, 0.75f), floatArrayOf(10f, 1.5f, 1.25f, 1f), floatArrayOf(12f, 1.75f, 1.5f, 1.25f, 1f),
        floatArrayOf(14f, 2f, 1.5f), floatArrayOf(16f, 2f, 1.5f), floatArrayOf(18f, 2.5f, 2f, 1.5f),
        floatArrayOf(20f, 2.5f, 2f, 1.5f), floatArrayOf(22f, 2.5f, 2f, 1.5f), floatArrayOf(24f, 3f, 2f),
        floatArrayOf(27f, 3f, 2f), floatArrayOf(30f, 3.5f, 2f), floatArrayOf(36f, 4f, 3f),
    )
    // chiave del dado (DIN 934) per diametro nominale
    private val NUT_AF = mapOf(3f to 5.5f, 4f to 7f, 5f to 8f, 6f to 10f, 8f to 13f, 10f to 17f, 12f to 19f, 14f to 22f,
        16f to 24f, 18f to 27f, 20f to 30f, 22f to 32f, 24f to 36f, 27f to 41f, 30f to 46f, 36f to 55f)

    /** fg = soggetto ritagliato con trasparenza (un solo pezzo). sizeMm/axis = quota reale e a cosa si riferisce. */
    fun make(fg: Bitmap, sizeMm: Float?, axis: String): Result {
        val notes = ArrayList<String>()
        // ---- 1. pixel del soggetto (al massimo ~1600 px sul lato lungo)
        val k = max(1, max(fg.width, fg.height) / 1600)
        val w = fg.width / k; val h = fg.height / k
        val src = if (k > 1) Bitmap.createScaledBitmap(fg, w, h, true) else fg
        val px = IntArray(w * h); src.getPixels(px, 0, w, 0, 0, w, h)
        var n = 0; var mx = 0.0; var my = 0.0
        for (i in px.indices) if ((px[i] ushr 24) > 128) { n++; mx += i % w; my += i / w }
        if (n < 500) throw IllegalStateException("Pezzo non trovato nella foto: serve un solo pezzo ben staccato dallo sfondo.")
        mx /= n; my /= n
        var sxx = 0.0; var syy = 0.0; var sxy = 0.0
        for (i in px.indices) if ((px[i] ushr 24) > 128) {
            val dx = i % w - mx; val dy = i / w - my
            sxx += dx * dx; syy += dy * dy; sxy += dx * dy
        }
        // asse = direzione di massima estensione; t lungo l'asse, s di traverso
        val ang = 0.5 * atan2(2 * sxy, sxx - syy)
        val ax = cos(ang); val ay = sin(ang)
        // orientamento: la parte alta della foto diventa l'alto del pezzo
        // t cresce verso il basso della foto (y dell'immagine cresce in giù): t minimo = cima del pezzo
        val (ux, uy) = if (ay < 0) (-ax to -ay) else (ax to ay)
        var tMin = Double.MAX_VALUE; var tMax = -Double.MAX_VALUE
        for (i in px.indices) if ((px[i] ushr 24) > 128) {
            val t = (i % w - mx) * ux + (i / w - my) * uy
            tMin = min(tMin, t); tMax = max(tMax, t)
        }
        val L = (tMax - tMin).toInt() + 1
        val lo = FloatArray(L) { Float.MAX_VALUE }; val hi = FloatArray(L) { -Float.MAX_VALUE }
        for (i in px.indices) if ((px[i] ushr 24) > 128) {
            val dx = i % w - mx; val dy = i / w - my
            val t = ((dx * ux + dy * uy) - tMin).toInt().coerceIn(0, L - 1)
            val s = (-dx * uy + dy * ux).toFloat()
            if (s < lo[t]) lo[t] = s; if (s > hi[t]) hi[t] = s
        }
        // righe vuote (buchi della maschera): dal vicino
        for (t in 0 until L) if (lo[t] > hi[t]) { val q = if (t > 0) t - 1 else t + 1; lo[t] = lo[q.coerceIn(0, L - 1)]; hi[t] = hi[q.coerceIn(0, L - 1)] }
        val width = FloatArray(L) { max(0f, hi[it] - lo[it]) }
        val wMax = width.sorted()[(L * 0.98).toInt().coerceIn(0, L - 1)]

        // ---- scala
        val mmPerPx: Float = when {
            sizeMm != null && (axis == "larghezza" || axis == "profondita") -> sizeMm / wMax
            sizeMm != null -> sizeMm / L
            else -> { notes.add("Scala stimata (lunghezza 80 mm): metti la «quota reale» per le misure vere."); 80f / L }
        }

        // ---- 2. tratti a diametro costante (raggio lisciato, cambi netti)
        val win = max(3, L / 80)
        val sm = FloatArray(L) { t ->
            val a = max(0, t - win); val b = min(L - 1, t + win)
            val arr = width.copyOfRange(a, b + 1); arr.sort(); arr[arr.size / 2]
        }
        val cuts = ArrayList<Int>(); cuts.add(0)
        var ref = sm[0]
        var t = 1
        while (t < L) {
            if (abs(sm[t] - ref) > 0.07f * wMax) {
                // il cambio deve durare: non un granello
                val until = min(L - 1, t + win)
                if ((t..until).all { abs(sm[it] - ref) > 0.05f * wMax }) { cuts.add(t); ref = sm[t] }
            } else ref = ref * 0.98f + sm[t] * 0.02f
            t++
        }
        cuts.add(L)
        // tratti troppo corti si uniscono al vicino più simile
        var segs = (0 until cuts.size - 1).map { intArrayOf(cuts[it], cuts[it + 1]) }.toMutableList()
        var changed = true
        while (changed && segs.size > 1) {
            changed = false
            val minLen = max(4, L / 40)
            val iShort = segs.indices.firstOrNull { segs[it][1] - segs[it][0] < minLen } ?: break
            val med = { s: IntArray -> width.copyOfRange(s[0], s[1]).sorted().let { it[it.size / 2] } }
            val j = when {
                iShort == 0 -> 1
                iShort == segs.size - 1 -> iShort - 1
                abs(med(segs[iShort - 1]) - med(segs[iShort])) < abs(med(segs[iShort + 1]) - med(segs[iShort])) -> iShort - 1
                else -> iShort + 1
            }
            val a = min(iShort, j); val b = max(iShort, j)
            segs[a] = intArrayOf(segs[a][0], segs[b][1]); segs.removeAt(b); changed = true
        }

        // ---- filetti: bordo meno la sua media mobile → ondulazione; autocorrelazione → passo
        val out = ArrayList<Segment>()
        for (sg in segs) {
            val a = sg[0]; val b = sg[1]
            val ws = width.copyOfRange(a, b).sorted()
            val med = ws[ws.size / 2]
            val seg = Segment(((L - b) * mmPerPx), ((L - a) * mmPerPx), med / 2f * mmPerPx)
            val th = detectThread(lo, hi, a, b, med)
            if (th != null) {
                // diametro di cresta: ogni fianco per conto suo (i due lati sono sfasati di mezzo passo,
                // quindi la larghezza di una riga non arriva mai al diametro esterno)
                val dMeas = th.majorPx * mmPerPx
                val pMeas = th.pitchPx * mmPerPx
                val row = ISO.minByOrNull { abs(it[0] - dMeas) }!!
                val snap = abs(row[0] - dMeas) / row[0] < 0.1f
                val pitch = if (snap) (1 until row.size).map { row[it] }.minByOrNull { abs(it - pMeas) }!! else pMeas
                val d = if (snap) row[0] else dMeas
                seg.r = d / 2f
                seg.thread = Thread(pitch, 0.6134f * pitch, if (snap) d else null, pMeas)
            }
            out.add(seg)
        }
        out.sortBy { it.z0 }

        // ---- 3. dadi: tratto corto, più largo, accanto a un filetto
        for ((i, s) in out.withIndex()) {
            if (s.thread != null) continue
            val nb = listOfNotNull(out.getOrNull(i - 1), out.getOrNull(i + 1)).firstOrNull { it.thread != null } ?: continue
            if (s.r > nb.r * 1.2f && (s.z1 - s.z0) < nb.r * 2.2f) {
                val nom = nb.thread!!.nominal
                val af = nom?.let { NUT_AF[it] } ?: (2f * s.r * 0.93f)
                s.hexAf = af
                s.r = af / 2f / cos(PI.toFloat() / 6f)
            }
        }

        // ---- note per l'utente
        val lenMm = out.maxOf { it.z1 }
        notes.add("Lunghezza ${fmt(lenMm)} mm, diametro massimo ${fmt(out.maxOf { if (it.hexAf != null) it.hexAf!! else it.r * 2 })} mm.")
        for (s in out) {
            val th = s.thread
            if (th != null) notes.add(
                (if (th.nominal != null) "Filetto M${fmt(th.nominal)}×${fmt(th.pitch)}" else "Filetto Ø ${fmt(s.r * 2)} × passo ${fmt(th.pitch)}") +
                    " su ${fmt(s.z1 - s.z0)} mm (passo misurato ${fmt(th.measuredPitch)} mm).")
            if (s.hexAf != null) notes.add("Esagono (testa o dado) chiave ${fmt(s.hexAf!!)} mm, alto ${fmt(s.z1 - s.z0)} mm" +
                (if (out.any { it.thread?.nominal != null }) " (chiave DIN 934; le ISO M10/M12/M14/M22 sono 1 mm più piccole)." else "."))
        }
        if (out.any { it.thread?.nominal != null }) notes.add("Filetti a misura nominale: per avvitare un dado vero stampa con strati fini (0,12 mm) " +
            "o riduci il pezzo dello 0,5–1% se entra duro.")
        notes.add("Ricostruzione geometrica dalla sagoma: cave, fori trasversali e incisioni non si vedono nel profilo e non ci sono.")

        return Result(build(out), notes, out)
    }

    private class ThreadFit(val pitchPx: Float, val majorPx: Float, val minorPx: Float)

    /**
     * Filetto nel tratto [a, b): passo e diametri in pixel, o null se il bordo non ondula in modo regolare.
     * Si guarda solo l'interno del tratto (i gradini alle estremità darebbero false ondulazioni); ogni fianco
     * si misura dalla linea d'asse (retta stimata sul tratto), così anche un pezzo un po' storto va bene.
     */
    private fun detectThread(lo: FloatArray, hi: FloatArray, a0: Int, b0: Int, diam: Float): ThreadFit? {
        if (diam < 6f) return null
        val win = max(3, (diam * 0.35f).toInt())
        val a = a0 + win; val n = b0 - win - a
        if (n < 24) return null
        // linea d'asse: retta ai minimi quadrati sul centro (lo+hi)/2
        var st = 0.0; var sm = 0.0; var stt = 0.0; var stm = 0.0
        for (i in 0 until n) { val m = (lo[a + i] + hi[a + i]) / 2.0; st += i; sm += m; stt += i.toDouble() * i; stm += i * m }
        val den0 = n * stt - st * st
        val c1 = if (abs(den0) > 1e-9) (n * stm - st * sm) / den0 else 0.0
        val c0 = (sm - c1 * st) / n
        val rl = FloatArray(n) { (c0 + c1 * it - lo[a + it]).toFloat() }
        val rr = FloatArray(n) { (hi[a + it] - (c0 + c1 * it)).toFloat() }
        fun detrend(e: FloatArray): FloatArray {
            val pre = DoubleArray(n + 1); for (i in 0 until n) pre[i + 1] = pre[i] + e[i]
            return FloatArray(n) { i -> val lo2 = max(0, i - win); val hi2 = min(n - 1, i + win); (e[i] - (pre[hi2 + 1] - pre[lo2]) / (hi2 - lo2 + 1)).toFloat() }
        }
        val dl = detrend(rl); val dr = detrend(rr)
        val minLag = max(2, (diam * 0.04f).toInt()); val maxLag = min(n / 3, (diam * 0.3f).toInt() + 2)
        if (maxLag <= minLag + 1) return null
        fun ac(d: FloatArray, lag: Int): Float {
            var s = 0.0; var s0 = 0.0
            for (i in 0 until n - lag) { s += d[i] * d[i + lag]; s0 += d[i] * d[i] }
            return if (s0 > 1e-9) (s / s0).toFloat() else 0f
        }
        val curve = FloatArray(maxLag + 2) { lag -> if (lag < 1 || lag > maxLag) -1f else (ac(dl, lag) + ac(dr, lag)) / 2f }
        // il picco vero viene DOPO la prima discesa sotto zero (prima ci sono solo gobbe del rumore di bordo);
        // fra i picchi rimasti si prende il primo alto quasi quanto il massimo (non un multiplo del passo)
        val firstNeg = (1..maxLag).firstOrNull { curve[it] < 0f } ?: return null
        val from = max(firstNeg, minLag)
        if (from >= maxLag) return null
        var gv = -1f; for (lag in from..maxLag) gv = max(gv, curve[lag])
        if (gv < 0.3f) return null
        var best = -1
        for (lag in from..maxLag) if (curve[lag] >= 0.85f * gv && curve[lag] >= curve[lag - 1] && curve[lag] >= curve[lag + 1]) { best = lag; break }
        if (best < 0) return null
        // ampiezza: dentini veri, non rumore del bordo
        var e = 0.0; for (i in 0 until n) e += (dl[i] * dl[i] + dr[i] * dr[i]) / 2
        if (sqrt(e / n) < max(0.5, diam * 0.008)) return null
        // posizione fine del picco (parabola)
        val y0 = curve[best - 1]; val y1 = curve[best]; val y2 = curve[best + 1]
        val den = y0 - 2 * y1 + y2
        val pitch = best + if (abs(den) > 1e-6f) (0.5f * (y0 - y2) / den).coerceIn(-0.5f, 0.5f) else 0f
        fun pct(v: FloatArray, q: Float) = v.sortedArray()[(v.size * q).toInt().coerceIn(0, v.size - 1)]
        return ThreadFit(pitch, pct(rl, 0.95f) + pct(rr, 0.95f), pct(rl, 0.05f) + pct(rr, 0.05f))
    }

    // ------------------------------------------------------------------ superficie esatta
    private fun build(segs: List<Segment>): Mesh {
        val nT = 120  // multiplo di 6: gli spigoli dell'esagono cadono sui vertici
        val zTop = segs.maxOf { it.z1 }
        val pos = ArrayList<Float>(); val idx = ArrayList<Int>()
        val rings = ArrayList<Int>()  // indice del primo vertice di ogni anello
        val ch = 0.6f  // smusso alle estremità (mm), al massimo la profondità del filetto
        fun radius(s: Segment, th: Float, z: Float): Float {
            var r = s.r
            s.hexAf?.let { af -> val a = ((th % (PI.toFloat() / 3f)) + PI.toFloat() / 3f) % (PI.toFloat() / 3f) - PI.toFloat() / 6f; r = af / 2f / cos(a) }
            s.thread?.let { t ->
                // profilo ISO esterno: cresta piatta P/8, fianchi a 60°, nocciolo d3 = d − 1,2269·P; elica destra
                val ph = ((z - t.pitch * th / (2f * PI.toFloat())) / t.pitch).let { it - floor(it) }
                val c = 1f / 16f                                   // metà cresta (cresta piatta P/8)
                val fl = (t.depth * 0.57735f / t.pitch).coerceAtMost(0.5f - c - 0.02f)  // fianco a 60°: profondità·tan 30°
                val f = when {
                    ph < c || ph > 1f - c -> 0f
                    ph in c + fl..1f - c - fl -> 1f
                    ph < 0.5f -> (ph - c) / fl
                    else -> (1f - c - ph) / fl
                }
                r -= t.depth * f
                // smusso alle estremità del pezzo
                val endDist = min(z, zTop - z)
                val e = if (s.z0 <= 1e-3f || abs(s.z1 - zTop) < 1e-3f) endDist else Float.MAX_VALUE
                if (e < t.depth + ch) r = min(r, s.r - t.depth + e)
            }
            if (s.thread == null && s.hexAf == null) {
                val e = min(z, zTop - z)
                if (e < ch) r = min(r, s.r - ch + e)
            }
            return max(0.05f, r)
        }
        fun ring(s: Segment, z: Float) {
            rings.add(pos.size / 3)
            for (i in 0 until nT) {
                val th = 2f * PI.toFloat() * i / nT
                val r = radius(s, th, z)
                pos.add(r * cos(th)); pos.add(r * sin(th)); pos.add(z)
            }
        }
        for (s in segs) {
            val len = s.z1 - s.z0
            val dz = s.thread?.let { it.pitch / 16f } ?: if (s.hexAf != null) len else min(len, ch / 2f).coerceAtLeast(len / 64f)
            val steps = max(1, (len / dz).roundToInt())
            // per i tratti lisci bastano gli estremi (più quelli degli smussi)
            val zs = if (s.thread == null && s.hexAf == null) {
                listOf(s.z0, min(s.z1, s.z0 + ch), max(s.z0, s.z1 - ch), s.z1).distinct().sorted()
            } else (0..steps).map { s.z0 + len * it / steps }
            for (z in zs) ring(s, z)
        }
        // pareti fra anelli consecutivi (anche i gradini fra un tratto e l'altro, alla stessa quota)
        for (q in 0 until rings.size - 1) {
            val a = rings[q]; val b = rings[q + 1]
            for (i in 0 until nT) {
                val i1 = (i + 1) % nT
                idx.add(a + i); idx.add(a + i1); idx.add(b + i1)
                idx.add(a + i); idx.add(b + i1); idx.add(b + i)
            }
        }
        // tappi
        val bottom = pos.size / 3; pos.add(0f); pos.add(0f); pos.add(0f)
        val top = pos.size / 3; pos.add(0f); pos.add(0f); pos.add(zTop)
        val r0 = rings.first(); val rN = rings.last()
        for (i in 0 until nT) {
            val i1 = (i + 1) % nT
            idx.add(bottom); idx.add(r0 + i1); idx.add(r0 + i)
            idx.add(top); idx.add(rN + i); idx.add(rN + i1)
        }
        val p = pos.toFloatArray()
        return Mesh(p, idx.toIntArray(), FloatArray(p.size) { 0.62f })
    }

    private fun fmt(v: Float): String {
        if (abs(v - v.roundToInt()) < 0.01f) return v.roundToInt().toString()
        return String.format(Locale.ITALY, "%.2f", v).trimEnd('0').trimEnd(',')
    }
}
