package it.nik.foto3d.engine

import it.nik.foto3d.mesh.Mesh
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Impronte dei modelli e confronto foto ↔ modello, in Kotlin puro (niente Android: si prova anche sul PC).
 * Copiato in tools/export_library.py: render, riquadro, sagoma e profondità devono restare identici.
 *
 * Formato 1 (vecchio): 8 viste ogni 45° con alzo 12°, sagoma 48×48, niente profondità.
 * Formato 2: 24 viste = 8 azimut × 3 alzi (5°, 22°, 45°), sagoma 96×96, profondità 32×32. Vista v = alzo·8 + azimut.
 *
 * Ricerca in due passi:
 *  1. per ogni modello e vista: sagoma (anche specchiata) + «contenuto» (impronta DINOv2), veloce, su tutto;
 *  2. sui migliori: contorno (distanza fra i bordi), profondità (quando la foto ne avrà una), angolo affinato fra
 *     le viste vicine. Il punteggio finale ha una soglia: sotto, il risultato è segnato come debole.
 */
object LibMatch {
    const val RENDER = 256
    const val DIM = 1024
    /*
     * Soglie e pesi tarati sulla libreria v2 vera (400 modelli scelti a caso, ciascuno visto da un angolo fuori dalle
     * 24 viste, sagoma rovinata di 1-2 px e proporzioni ±8%, profondità stimata finta: non lineare, sfocata, rumorosa):
     * con l'impronta di contenuto il modello giusto è il primo l'89% delle volte; senza, solo il 50% (molte sagome
     * si somigliano). Se il modello giusto non è in libreria, il migliore degli altri supera 0,80 una volta su
     * quattro: di solito è un oggetto dello stesso tipo, che come guida va bene.
     */
    /** Sotto: non affidabile come base (con l'impronta di contenuto). */
    const val WEAK = 0.60f
    /** Da qui in su: somiglianza buona (con l'impronta di contenuto). */
    const val GOOD = 0.80f
    /** Senza impronta di contenuto (TripoSG non installato) la sola forma distingue poco: soglie più alte. */
    const val WEAK_SHAPE = 0.75f
    const val GOOD_SHAPE = 0.90f
    fun weakAt(hasDino: Boolean) = if (hasDino) WEAK else WEAK_SHAPE
    fun goodAt(hasDino: Boolean) = if (hasDino) GOOD else GOOD_SHAPE
    /** Versione delle impronte calcolate dall'app (se cambia, vanno rifatte). */
    const val DESC_VERSION = 2

    class Format(val views: Int, val az: FloatArray, val el: FloatArray, val sil: Int, val depth: Int, val thumbView: Int) {
        val azCount get() = az.size
        val words get() = sil * sil / 64
        fun azOf(v: Int) = az[v % azCount]
        fun elOf(v: Int) = el[v / azCount]
        fun view(a: Int, e: Int) = e * azCount + ((a % azCount) + azCount) % azCount

        companion object {
            private val AZ8 = FloatArray(8) { it * 45f }
            val V1 = Format(8, AZ8, floatArrayOf(12f), 48, 0, 1)
            val V2 = Format(24, AZ8, floatArrayOf(5f, 22f, 45f), 96, 32, 9)
            fun of(version: Int) = if (version >= 2) V2 else V1
        }
    }

    // ------------------------------------------------------------------ render (identico a export_library._render)
    class Img(val size: Int, val rgb: FloatArray, val alpha: FloatArray, val depth: FloatArray) {
        fun whiteRgb(): FloatArray = FloatArray(size * size * 3) { i -> val a = alpha[i / 3]; rgb[i] * a + (1 - a) }
    }

    /** Centrato, lato più lungo = 2 (per viste e confronti). */
    fun normalized(m: Mesh): Mesh {
        val (mn, mx) = m.bounds()
        val c = FloatArray(3) { (mn[it] + mx[it]) / 2 }
        val s = 2f / max(1e-6f, maxOf(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]))
        return Mesh(FloatArray(m.pos.size) { (m.pos[it] - c[it % 3]) * s }, m.idx, m.col)
    }

    /**
     * Vista ortografica da azimut az (gradi, attorno a Z, 0 = da −Y cioè dal davanti) e alzo el.
     * Ombreggiatura semplice; colori del modello se ci sono. depth: più grande = più vicino alla camera.
     */
    fun render(m: Mesh, az: Float, el: Float, size: Int = RENDER): Img {
        val a = Math.toRadians(az.toDouble()); val e = Math.toRadians(el.toDouble())
        val rx = cos(a).toFloat(); val ry = sin(a).toFloat()
        val dx = (-sin(a) * cos(e)).toFloat(); val dy = (cos(a) * cos(e)).toFloat(); val dz = (-sin(e)).toFloat()
        val ux = (-sin(a) * sin(e)).toFloat(); val uy = (cos(a) * sin(e)).toFloat(); val uz = cos(e).toFloat()
        val n = m.vCount
        val sx = FloatArray(n); val sy = FloatArray(n); val sd = FloatArray(n)
        val scale = size * 0.42f
        for (i in 0 until n) {
            val x = m.pos[i * 3]; val y = m.pos[i * 3 + 1]; val z = m.pos[i * 3 + 2]
            sx[i] = size / 2f + (x * rx + y * ry) * scale
            sy[i] = size / 2f - (x * ux + y * uy + z * uz) * scale
            sd[i] = -(x * dx + y * dy + z * dz)
        }
        val zb = FloatArray(size * size) { -3.4e38f }
        val rgb = FloatArray(size * size * 3); val al = FloatArray(size * size)
        val lx = -dx * 0.6f + ux * 0.6f + rx * 0.3f; val ly = -dy * 0.6f + uy * 0.6f + ry * 0.3f; val lz = -dz * 0.6f + uz * 0.6f
        val ll = sqrt(lx * lx + ly * ly + lz * lz)
        val c = m.col
        for (t in 0 until m.tCount) {
            val i0 = m.idx[t * 3]; val i1 = m.idx[t * 3 + 1]; val i2 = m.idx[t * 3 + 2]
            val ax = m.pos[i1 * 3] - m.pos[i0 * 3]; val ay = m.pos[i1 * 3 + 1] - m.pos[i0 * 3 + 1]; val az2 = m.pos[i1 * 3 + 2] - m.pos[i0 * 3 + 2]
            val bx = m.pos[i2 * 3] - m.pos[i0 * 3]; val by = m.pos[i2 * 3 + 1] - m.pos[i0 * 3 + 1]; val bz = m.pos[i2 * 3 + 2] - m.pos[i0 * 3 + 2]
            var nx = ay * bz - az2 * by; var ny = az2 * bx - ax * bz; var nz = ax * by - ay * bx
            val nl = sqrt(nx * nx + ny * ny + nz * nz); if (nl < 1e-12f) continue
            nx /= nl; ny /= nl; nz /= nl
            val shade = 0.35f + 0.65f * abs(nx * lx + ny * ly + nz * lz) / ll
            val x0 = minOf(sx[i0], sx[i1], sx[i2]).toInt().coerceIn(0, size - 1); val x1 = maxOf(sx[i0], sx[i1], sx[i2]).toInt().coerceIn(0, size - 1)
            val y0 = minOf(sy[i0], sy[i1], sy[i2]).toInt().coerceIn(0, size - 1); val y1 = maxOf(sy[i0], sy[i1], sy[i2]).toInt().coerceIn(0, size - 1)
            val den = (sy[i1] - sy[i2]) * (sx[i0] - sx[i2]) + (sx[i2] - sx[i1]) * (sy[i0] - sy[i2])
            if (abs(den) < 1e-9f) continue
            for (py in y0..y1) for (pxx in x0..x1) {
                val fx = pxx + 0.5f; val fy = py + 0.5f
                val w0 = ((sy[i1] - sy[i2]) * (fx - sx[i2]) + (sx[i2] - sx[i1]) * (fy - sy[i2])) / den
                val w1 = ((sy[i2] - sy[i0]) * (fx - sx[i2]) + (sx[i0] - sx[i2]) * (fy - sy[i2])) / den
                val w2 = 1 - w0 - w1
                if (w0 < 0 || w1 < 0 || w2 < 0) continue
                val d = w0 * sd[i0] + w1 * sd[i1] + w2 * sd[i2]
                val q = py * size + pxx
                if (d <= zb[q]) continue
                zb[q] = d; al[q] = 1f
                for (ch in 0..2) {
                    val base = if (c != null) w0 * c[i0 * 3 + ch] + w1 * c[i1 * 3 + ch] + w2 * c[i2 * 3 + ch] else 0.78f
                    rgb[q * 3 + ch] = (base * shade).coerceIn(0f, 1f)
                }
            }
        }
        return Img(size, rgb, al, zb)
    }

    // ------------------------------------------------------------------ sagoma e profondità
    /** Riquadro quadrato attorno al soggetto: x0, y0 dell'angolo, lato, rapporto larghezza/altezza; null se vuoto. */
    fun cropBox(alpha: FloatArray, w: Int, h: Int): FloatArray? {
        var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
        for (y in 0 until h) for (x in 0 until w) if (alpha[y * w + x] > 0.5f) {
            x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
        }
        if (x1 < 0) return null
        val bw = x1 - x0 + 1; val bh = y1 - y0 + 1
        val side = max(bw, bh).toFloat()
        return floatArrayOf(x0 - (side - bw) / 2f, y0 - (side - bh) / 2f, side, bw.toFloat() / bh)
    }

    /** Sagoma res×res (0/1) ritagliata sul soggetto e centrata, + rapporto larghezza/altezza. */
    fun silhouette(alpha: FloatArray, w: Int, h: Int, res: Int): Pair<ByteArray, Float> {
        val out = ByteArray(res * res)
        val b = cropBox(alpha, w, h) ?: return out to 1f
        val bx = b[0]; val by = b[1]; val side = b[2]
        for (gy in 0 until res) {
            val y = (by + (gy + 0.5f) * side / res).toInt()
            if (y !in 0 until h) continue
            for (gx in 0 until res) {
                val x = (bx + (gx + 0.5f) * side / res).toInt()
                if (x in 0 until w && alpha[y * w + x] > 0.5f) out[gy * res + gx] = 1
            }
        }
        return out to b[3]
    }

    /**
     * Profondità res×res nello stesso riquadro della sagoma: in ogni cella il punto più vicino, se la cella è
     * coperta almeno per ¼. Valori: (profondità − media) / lato del riquadro · 127, −128 = vuoto.
     * size = lato del render (per passare da pixel a unità del modello normalizzato).
     */
    fun depthMap(depth: FloatArray, alpha: FloatArray, w: Int, h: Int, size: Int, res: Int): ByteArray {
        val out = ByteArray(res * res) { -128 }
        val b = cropBox(alpha, w, h) ?: return out
        val bx = b[0]; val by = b[1]; val side = b[2]
        val vals = DoubleArray(res * res) { Double.NaN }
        val step = side / res
        var sum = 0.0; var cnt = 0
        for (gy in 0 until res) {
            val ya = max(floor(by + gy * step).toInt(), 0); val yb = min(max(floor(by + (gy + 1) * step).toInt(), ya + 1), h)
            for (gx in 0 until res) {
                val xa = max(floor(bx + gx * step).toInt(), 0); val xb = min(max(floor(bx + (gx + 1) * step).toInt(), xa + 1), w)
                if (xa >= w || ya >= h) continue
                var c = 0; var best = -Float.MAX_VALUE
                for (y in ya until yb) for (x in xa until xb) if (alpha[y * w + x] > 0.5f) { c++; best = max(best, depth[y * w + x]) }
                if (c > 0 && c * 4 >= (yb - ya) * (xb - xa)) { vals[gy * res + gx] = best.toDouble(); sum += best; cnt++ }
            }
        }
        if (cnt == 0) return out
        val mean = sum / cnt
        val sideUnits = side / (size * 0.42f)
        for (k in vals.indices) if (!vals[k].isNaN()) {
            out[k] = Math.round((vals[k] - mean) / max(1e-6f, sideUnits) * 127.0).coerceIn(-127L, 127L).toByte()
        }
        return out
    }

    fun mirror(s: ByteArray, res: Int) = ByteArray(s.size) { s[(it / res) * res + (res - 1 - it % res)] }

    fun pack(s: ByteArray): LongArray {
        val o = LongArray((s.size + 63) / 64)
        for (k in s.indices) if (s[k].toInt() == 1) o[k / 64] = o[k / 64] or (1L shl (k % 64))
        return o
    }

    fun unpack(bits: LongArray, off: Int, n: Int): ByteArray =
        ByteArray(n) { k -> if ((bits[off + k / 64] ushr (k % 64)) and 1L == 1L) 1 else 0 }

    // ------------------------------------------------------------------ la foto, pronta per il confronto
    /** Sagoma della foto a una risoluzione: normale e specchiata, a bit, e mappe di distanza dal bordo per il contorno. */
    class SilQ(val res: Int, val raw: ByteArray) {
        val mir = mirror(raw, res)
        val bits = pack(raw); val bitsM = pack(mir)
        val count = bits.sumOf { java.lang.Long.bitCount(it) }
        val countM = bitsM.sumOf { java.lang.Long.bitCount(it) }
        val dist by lazy { edgeDistance(raw, res) }
        val distM by lazy { edgeDistance(mir, res) }
    }

    /**
     * La foto (soggetto scontornato, alpha w×h): sagome alle due risoluzioni dei formati, rapporto, impronta
     * DINOv2 (o null) e, quando ci sarà la stima di profondità dalla foto, la sua mappa 32×32 (o null).
     */
    class Query(alpha: FloatArray, w: Int, h: Int, val dino: FloatArray?, val depth: ByteArray? = null) {
        val aspect: Float
        private val sils = HashMap<Int, SilQ>()
        init {
            val (s48, a) = silhouette(alpha, w, h, 48); aspect = a
            sils[48] = SilQ(48, s48)
            sils[96] = SilQ(96, silhouette(alpha, w, h, 96).first)
        }
        fun sil(res: Int): SilQ = sils.getOrPut(res) { throw IllegalArgumentException("risoluzione $res") }
        /** Impronta quantizzata come quelle della libreria pronta (prodotto fra interi, poi una scala). */
        val dinoQ: Pair<ByteArray, Float>? by lazy { dino?.let { quantize(it) } }
    }

    /** Interi −127..127 e scala (come quant() di export_library). */
    fun quantize(v: FloatArray): Pair<ByteArray, Float> {
        val m = v.maxOf { abs(it) }.coerceAtLeast(1e-8f) / 127f
        return ByteArray(v.size) { Math.round(v[it] / m).coerceIn(-127, 127).toByte() } to m
    }

    // ------------------------------------------------------------------ passo 1: sagoma + contenuto
    /** IoU fra la sagoma della foto (bits, count) e quella di una vista (lib, a partire da off parole). */
    fun iou(q: LongArray, qCount: Int, lib: LongArray, off: Int, words: Int): Float {
        var i = 0; var c = 0
        for (k in 0 until words) { val s = lib[off + k]; i += java.lang.Long.bitCount(s and q[k]); c += java.lang.Long.bitCount(s) }
        val u = qCount + c - i
        return if (u > 0) i.toFloat() / u else 0f
    }

    /** Somiglianza di contenuto 0..1 dal coseno delle impronte (sotto 0,3 = niente in comune). */
    fun dinoNorm(cos: Float) = ((cos - 0.3f) / 0.6f).coerceIn(0f, 1f)

    fun stage1(iou: Float, cos: Float?) = if (cos != null) 0.35f * iou + 0.65f * dinoNorm(cos) else iou

    // ------------------------------------------------------------------ passo 2: contorno, profondità, angolo
    /** Distanza (in celle) di ogni cella, dentro e fuori, dal bordo della sagoma: trasformata a due passate (chamfer 3-4). */
    fun edgeDistance(s: ByteArray, res: Int): FloatArray {
        val inf = 1e9f
        val d = FloatArray(res * res) { inf }
        for (y in 0 until res) for (x in 0 until res) {
            val k = y * res + x
            if (s[k].toInt() != 1) continue
            val edge = x == 0 || y == 0 || x == res - 1 || y == res - 1 ||
                s[k - 1].toInt() == 0 || s[k + 1].toInt() == 0 || s[k - res].toInt() == 0 || s[k + res].toInt() == 0
            if (edge) d[k] = 0f
        }
        for (y in 0 until res) for (x in 0 until res) {
            val k = y * res + x; var v = d[k]
            if (x > 0) v = min(v, d[k - 1] + 3f)
            if (y > 0) { v = min(v, d[k - res] + 3f); if (x > 0) v = min(v, d[k - res - 1] + 4f); if (x < res - 1) v = min(v, d[k - res + 1] + 4f) }
            d[k] = v
        }
        for (y in res - 1 downTo 0) for (x in res - 1 downTo 0) {
            val k = y * res + x; var v = d[k]
            if (x < res - 1) v = min(v, d[k + 1] + 3f)
            if (y < res - 1) { v = min(v, d[k + res] + 3f); if (x < res - 1) v = min(v, d[k + res + 1] + 4f); if (x > 0) v = min(v, d[k + res - 1] + 4f) }
            d[k] = v
        }
        for (k in d.indices) d[k] = d[k] / 3f
        return d
    }

    /** Contorno 0..1: distanza media dei bordi della vista dal bordo della foto (simmetrica: anche foto → vista). */
    fun contour(q: SilQ, mirrored: Boolean, lib: LongArray, off: Int): Float {
        val res = q.res
        val s = unpack(lib, off, res * res)
        val dq = if (mirrored) q.distM else q.dist
        val qs = if (mirrored) q.mir else q.raw
        var sum = 0.0; var n = 0
        for (y in 0 until res) for (x in 0 until res) {
            val k = y * res + x
            if (s[k].toInt() != 1) continue
            val edge = x == 0 || y == 0 || x == res - 1 || y == res - 1 ||
                s[k - 1].toInt() == 0 || s[k + 1].toInt() == 0 || s[k - res].toInt() == 0 || s[k + res].toInt() == 0
            if (edge) { sum += dq[k]; n++ }
        }
        if (n == 0) return 0f
        val dl = edgeDistance(s, res)
        var sum2 = 0.0; var n2 = 0
        for (y in 0 until res) for (x in 0 until res) {
            val k = y * res + x
            if (qs[k].toInt() != 1 || dq[k] > 0f) continue
            sum2 += dl[k]; n2++
        }
        val mean = (sum / n + (if (n2 > 0) sum2 / n2 else sum / n)) / 2.0
        return exp(-(min(mean, res.toDouble())) / (0.035 * res)).toFloat()
    }

    /**
     * Profondità 0..1: correlazione fra le due mappe dove sono piene tutte e due. Non dipende dalla scala né dallo
     * spostamento: la profondità stimata dalla foto (Depth Anything) è relativa, quella della libreria è in unità del
     * modello. null se mancano, se si sovrappongono poco o se il modello visto così è piatto (niente da confrontare).
     */
    fun depthScore(q: ByteArray?, mirrored: Boolean, lib: ByteArray?, off: Int, res: Int): Float? {
        if (q == null || lib == null) return null
        val qq = if (mirrored) mirror(q, res) else q
        var n = 0; var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0
        for (k in 0 until res * res) {
            val a = qq[k].toInt(); val b = lib[off + k].toInt()
            if (a == -128 || b == -128) continue
            n++; sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b
        }
        if (n < res * res / 20) return null
        val va = saa / n - (sa / n) * (sa / n); val vb = sbb / n - (sb / n) * (sb / n)
        if (vb < 9.0 || va < 1e-6) return null
        val r = (sab / n - (sa / n) * (sb / n)) / sqrt(va * vb)
        return r.coerceIn(0.0, 1.0).toFloat()
    }

    /** Punteggio finale: parti presenti, pesi rinormalizzati. */
    fun final(iou: Float, contour: Float, cos: Float?, depth: Float?): Float {
        // pesi tarati (vedi sopra): il contenuto conta più della sagoma, il contorno aggiunge poco
        var s = 0.25f * iou + 0.1f * contour; var w = 0.35f
        if (cos != null) { s += 0.8f * dinoNorm(cos); w += 0.8f }
        if (depth != null) { s += 0.15f * depth; w += 0.15f }
        return s / w
    }

    /** Scostamento (−0,5..0,5 passi) del massimo fra tre punteggi vicini: parabola per tre punti. */
    fun peakOffset(left: Float, mid: Float, right: Float): Float {
        val den = left - 2 * mid + right
        if (den >= -1e-6f) return 0f  // non è un massimo
        return (0.5f * (left - right) / den).coerceIn(-0.5f, 0.5f)
    }

    /**
     * Vista ricostruita del risultato: azimut fine (gradi), alzo della foto, se la foto è specchiata, punteggio finale
     * e le sue parti. Il modello va girato di −azimuth e, se mirrored, specchiato sul piano verticale della vista.
     */
    class Fine(val view: Int, val azimuth: Float, val elevation: Float, val mirrored: Boolean,
               val score: Float, val iou: Float, val contour: Float, val dino: Float?, val depth: Float?) {
        val weak get() = score < weakAt(dino != null)
        val good get() = score >= goodAt(dino != null)
    }

    /**
     * Passo 2 su un modello: si parte dalla vista migliore del passo 1 (v) e dai punteggi del passo 1 delle viste
     * dello stesso alzo (ring, indice = azimut), si aggiungono contorno e profondità, si affina l'azimut.
     */
    fun refine(q: Query, fmt: Format, v: Int, ring: FloatArray, bits: LongArray, bitsOff: Int,
               cos: Float?, depth: ByteArray?, depthOff: Int): Fine {
        val sq = q.sil(fmt.sil)
        val i0 = iou(sq.bits, sq.count, bits, bitsOff, fmt.words)
        val i1 = iou(sq.bitsM, sq.countM, bits, bitsOff, fmt.words)
        val mirrored = i1 > i0 + 0.01f
        val iouV = max(i0, i1)
        val c = contour(sq, mirrored, bits, bitsOff)
        val d = if (fmt.depth > 0) depthScore(q.depth, mirrored, depth, depthOff, fmt.depth) else null
        val a = v % fmt.azCount
        val off = peakOffset(ring[(a + fmt.azCount - 1) % fmt.azCount], ring[a], ring[(a + 1) % fmt.azCount])
        val step = 360f / fmt.azCount
        return Fine(v, ((fmt.azOf(v) + off * step) % 360f + 360f) % 360f, fmt.elOf(v), mirrored,
            final(iouV, c, cos, d), iouV, c, cos, d)
    }

    // ------------------------------------------------------------------ allineamento fine sul modello vero
    class Pose(val azimuth: Float, val elevation: Float, val mirrored: Boolean, val iou: Float)

    /**
     * Con la mesh in mano (dopo averla scaricata) si cerca la vista che combacia meglio con la sagoma della foto, a
     * passi fini attorno a quella trovata nella libreria (che è a passi di 45°): azimut ±30°, alzo ±15°, specchio sì/no.
     * Due giri: grossolano (5°) e fine (1°). Rende a 128 px: basta per una sagoma 96.
     */
    fun align(m: Mesh, q: Query, az0: Float, el0: Float): Pose {
        val norm = normalized(m)
        val sq = q.sil(96)
        val words = 96 * 96 / 64
        fun score(az: Float, el: Float): Pose {
            val im = render(norm, az, el, 128)
            val b = pack(silhouette(im.alpha, 128, 128, 96).first)
            val i0 = iou(sq.bits, sq.count, b, 0, words); val i1 = iou(sq.bitsM, sq.countM, b, 0, words)
            return Pose(((az % 360f) + 360f) % 360f, el, i1 > i0, max(i0, i1))
        }
        var best = score(az0, el0)
        var e = -15f
        while (e <= 15f) {
            var a = -30f
            while (a <= 30f) { val p = score(az0 + a, (el0 + e).coerceIn(-10f, 80f)); if (p.iou > best.iou) best = p; a += 5f }
            e += 7.5f
        }
        val ca = best.azimuth; val ce = best.elevation
        e = -6f
        while (e <= 6f) {
            var a = -5f
            while (a <= 5f) { val p = score(ca + a, (ce + e).coerceIn(-10f, 80f)); if (p.iou > best.iou) best = p; a += 1f }
            e += 2f
        }
        return best
    }

    // ------------------------------------------------------------------ usare il risultato come base
    /**
     * Il modello (Z su) girato e specchiato come nella foto: se la foto è specchiata, prima si specchia il modello sul
     * piano verticale che contiene la direzione di vista (così la sua vista diventa l'immagine speculare), poi lo si
     * gira di −azimuth perché il lato visto stia davanti (−Y). widthScale allarga la larghezza vista (X dopo il giro).
     */
    fun orient(src: Mesh, azimuth: Float, mirrored: Boolean, widthScale: Float): Mesh {
        val a = Math.toRadians(azimuth.toDouble())
        val rx = cos(a).toFloat(); val ry = sin(a).toFloat()  // destra della camera
        val phi = -a; val c = cos(phi).toFloat(); val s = sin(phi).toFloat()
        val pos = FloatArray(src.pos.size)
        for (v in 0 until src.vCount) {
            var x = src.pos[v * 3]; var y = src.pos[v * 3 + 1]
            if (mirrored) { val d = x * rx + y * ry; x -= 2 * d * rx; y -= 2 * d * ry }
            pos[v * 3] = (x * c - y * s) * widthScale; pos[v * 3 + 1] = x * s + y * c; pos[v * 3 + 2] = src.pos[v * 3 + 2]
        }
        val idx = if (mirrored) IntArray(src.idx.size) { k -> src.idx[k - k % 3 + (2 - k % 3)] } else src.idx  // specchio: verso dei triangoli invertito
        return Mesh(pos, idx, src.col)
    }
}
