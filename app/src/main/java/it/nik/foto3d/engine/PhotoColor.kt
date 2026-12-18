package it.nik.foto3d.engine

import it.nik.foto3d.mesh.ShadeSample

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/**
 * Colori dalle foto vere («allineamento all'immagine»), da una o più foto.
 *
 * TripoSR stima i colori a bassa definizione. Ogni foto vede però una parte del modello in modo nitido:
 * i punti della superficie visibili da quella foto prendono il colore del pixel corrispondente (a piena
 * risoluzione); dove più foto vedono lo stesso punto si fa la media pesata, dove nessuna lo vede resta il
 * colore stimato, con passaggi morbidi.
 *
 * Da che lato è stata scattata ogni foto si ricava da solo: si provano 8 direzioni attorno al modello e si
 * tiene quella la cui sagoma combacia con la foto; fra davanti e dietro (sagome speculari) decidono i colori.
 * Facoltativo: «togli le ombre» divide per la luce a grande scala della foto (resta il colore del materiale).
 */
class PhotoColor(
    private val views: List<Photo>, private val tolerance: Float, private val delight: Boolean,
    /** direzioni da provare per la foto principale (0 = davanti, 4 = dietro) */
    private val mainAngles: List<Int> = listOf(0, 4),
    /** false = il motore non ha colori (TripoSG): base neutra, niente correzione di esposizione sui colori stimati */
    private val estimatedBase: Boolean = true,
    /** retro senza foto: prende i colori della foto principale «in trasparenza» invece di restare neutro */
    private val fillBack: Boolean = false,
    /** viste scelte a mano (vedi [Photo.tag]) già scartate prima dell'allineamento (scontorno non riuscito) */
    val skippedTags: List<Int> = emptyList(),
) {

    /** Una foto: pixel a piena risoluzione + preparazione (maschera e corrispondenza con la foto). */
    class Photo(bmp: Bitmap, val prep: Segmenter.Prepared, val scale: Float, val isMain: Boolean,
                /** vista indicata a mano: 0 = non indicata (si prova ogni lato), 1 = lato sinistro del soggetto, 2 = lato destro, 3 = dietro */
                val tag: Int = 0) {
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h).also { bmp.getPixels(it, 0, w, 0, 0, w, h) }
        internal var light: FloatArray? = null
        internal var lw = 0
        internal var lh = 0
    }

    private class Fit(val dx: Float, val dy: Float, val hx: Float, val hy: Float,
                      val au: Float, val bu: Float, val av: Float, val bv: Float, val iou: Float = 1f) {
        fun u(x: Float, y: Float) = au * (x * hx + y * hy) + bu
        fun v(z: Float) = av * z + bv
        fun depth(x: Float, y: Float) = x * dx + y * dy
    }

    private val fits = HashMap<Photo, Fit>()

    /**
     * Allinea le foto su un insieme di punti dell'oggetto intero (serve quando poi si colorano pezzi
     * separati: corpo senza testa, testa, mani, che da soli non hanno la sagoma della foto).
     */
    fun prime(world: FloatArray, base: FloatArray, onPhoto: ((done: Int, tot: Int) -> Unit)? = null) {
        for ((i, ph) in views.withIndex()) {
            onPhoto?.invoke(i, views.size)
            fit(ph, world, base)?.let { fits[ph] = it }
        }
        onPhoto?.invoke(views.size, views.size)
    }

    /** Quante foto ci sono e quante si sono allineate al volume (dopo prime). */
    val photoCount get() = views.size
    val fittedCount get() = fits.size

    /** La foto principale e come vede il volume (dopo prime): serve alla guida della forma. */
    class MainFit(val photo: Photo, val view: ShapeGuide.View, val iou: Float)

    fun mainFit(): MainFit? = allFits().firstOrNull { it.photo.isMain }

    /** Tutte le foto allineate al volume (la principale per prima): le altre guidano i lati e il retro. */
    fun allFits(): List<MainFit> = views.sortedByDescending { it.isMain }.mapNotNull { ph ->
        fits[ph]?.let { f -> MainFit(ph, ShapeGuide.View(f.dx, f.dy, f.hx, f.hy, f.au, f.bu, f.av, f.bv, ph.prep.size), f.iou) }
    }

    /**
     * Sagoma fedele: toglie dal volume quello che, visto da una delle foto allineate, cadrebbe fuori dal
     * soggetto (con un margine per l'errore di prospettiva). TripoSR tende a «gonfiare» i contorni; così il
     * profilo torna quello della foto. Non aggiunge volume, toglie solo. Ritorna le celle tolte.
     */
    fun carve(field: FloatArray, n: Int, thr: Float, r: Float, marginPx: Int, minIou: Float = 0f): Int {
        val cell = 2f * r / (n - 1)
        var removed = 0
        for ((ph, f) in fits) {
            // allineamento non abbastanza sicuro: rifilare toglierebbe volume buono. Le viste in più (testa girata o
            // piegata rispetto alla principale) rifilano solo se combaciano molto bene
            if (f.iou < (if (ph.isMain) minIou else max(minIou, 0.75f))) continue
            val size = ph.prep.size
            // maschera allargata di marginPx (massimo locale separabile)
            val m0 = BooleanArray(size * size) { ph.prep.mask[it] > 0.3f }
            val tmp = BooleanArray(size * size); val dil = BooleanArray(size * size)
            for (v in 0 until size) for (u in 0 until size) {
                var any = false
                for (k in -marginPx..marginPx) { val uu = u + k; if (uu in 0 until size && m0[v * size + uu]) { any = true; break } }
                tmp[v * size + u] = any
            }
            for (v in 0 until size) for (u in 0 until size) {
                var any = false
                for (k in -marginPx..marginPx) { val vv = v + k; if (vv in 0 until size && tmp[vv * size + u]) { any = true; break } }
                dil[v * size + u] = any
            }
            for (k in 0 until n) { val z = -r + k * cell; val vv = f.v(z).toInt()
                for (j in 0 until n) { val y = -r + j * cell
                    for (i in 0 until n) {
                        val q = i + n * (j + n * k)
                        if (field[q] <= thr) continue
                        val uf = f.u(-r + i * cell, y); val u = uf.toInt()
                        val inside = u in 0 until size && vv in 0 until size && dil[vv * size + u]
                        // fuori dalla foto (soggetto tagliato dal bordo) non si sa niente: si lascia com'è
                        if (!inside && inPhoto(ph, uf, f.v(z))) { field[q] = thr - 1f; removed++ }
                    } } }
        }
        return removed
    }

    /** world = vertici (xyz piatti, coordinate modello, Z in su), base = colori stimati. */
    fun apply(world: FloatArray, base: FloatArray): FloatArray {
        val n = world.size / 3
        val sum = FloatArray(n * 3)
        val wsum = FloatArray(n)
        var wMain: FloatArray? = null
        for (ph in views.sortedByDescending { it.isMain }) {
            if (delight && ph.light == null) buildLight(ph)
            val fit = fits[ph] ?: fit(ph, world, base)?.also { fits[ph] = it } ?: continue
            val col = FloatArray(n * 3)
            val wt = weights(ph, fit, world, col)
            if (ph.isMain) wMain = wt.copyOf()
            else {
                // le altre foto completano (fianchi, calotta, nuca): dove la principale vede bene vince lei, così una
                // testa girata o piegata in un'altra foto non sposta occhi e bocca. Peso anche secondo l'allineamento.
                val t = ((fit.iou - 0.62f) / 0.23f).coerceIn(0f, 1f)
                val q = t * t * (3 - 2 * t)
                val wm = wMain
                for (v in 0 until n) wt[v] *= q * (if (wm != null) 1f - 0.85f * min(1f, wm[v]) else 1f)
            }
            // stessa esposizione per tutte le foto: guadagno per canale rispetto ai colori stimati
            val gain = if (!estimatedBase) FloatArray(3) { 1f } else FloatArray(3) { c ->
                var a = 0.0; var b = 0.0
                for (v in 0 until n) if (wt[v] > 0.5f) { a += base[v * 3 + c]; b += col[v * 3 + c] }
                if (b > 1e-6) (a / b).toFloat().coerceIn(0.75f, 1.35f) else 1f
            }
            for (v in 0 until n) {
                val k = wt[v]; if (k <= 0f) continue
                for (c in 0..2) sum[v * 3 + c] += k * (col[v * 3 + c] * gain[c]).coerceIn(0f, 1f)
                wsum[v] += k
            }
            if (fillBack && ph.isMain) {
                // stessa foto vista da dietro, stessi pixel: il retro riprende i colori del davanti (peso basso:
                // una foto vera del retro, se c'è, vince)
                val back = Fit(-fit.dx, -fit.dy, fit.hx, fit.hy, fit.au, fit.bu, fit.av, fit.bv)
                val colB = FloatArray(n * 3)
                val wb = weights(ph, back, world, colB)
                for (v in 0 until n) {
                    val k = wb[v] * 0.35f * (1f - min(1f, wt[v])); if (k <= 0f) continue
                    for (c in 0..2) sum[v * 3 + c] += k * colB[v * 3 + c]
                    wsum[v] += k
                }
            }
        }
        val out = FloatArray(n * 3)
        for (v in 0 until n) {
            val k = min(1f, wsum[v])
            for (c in 0..2) {
                val photo = if (wsum[v] > 0f) sum[v * 3 + c] / wsum[v] else base[v * 3 + c]
                out[v * 3 + c] = base[v * 3 + c] * (1 - k) + photo * k
            }
        }
        return out
    }

    // ------------------------------------------------------------------ da che lato è la foto
    /**
     * Il punto (u, v) dell'immagine preparata cade dentro la foto vera, lontano dai suoi bordi? Dove il soggetto è
     * tagliato dal bordo della foto (busto, spalle, nuca) la sagoma non dice dove finisce l'oggetto: quella zona non
     * conta né per allineare né per rifilare.
     */
    private fun inPhoto(ph: Photo, u: Float, v: Float): Boolean {
        val pw = ph.w / ph.scale; val phh = ph.h / ph.scale
        val m = 0.012f * max(pw, phh)
        val x = ph.prep.toPhotoX(u); val y = ph.prep.toPhotoY(v)
        return x >= m && y >= m && x <= pw - 1 - m && y <= phh - 1 - m
    }

    /**
     * Allineamento di una foto al modello. Per ogni direzione: proiezione ortografica con UNA sola scala (prima
     * larghezza e altezza si adattavano ognuna al riquadro, e con un soggetto tagliato dal bordo della foto il
     * riquadro non è l'oggetto: scala e posizione venivano sbagliate). Punto di partenza dai lati del riquadro che
     * non toccano il bordo della foto, poi ricerca di scala e spostamento (grossolana, poi fine) che massimizza
     * l'IoU fra sagoma del modello e maschera, contata solo dentro la foto. Resta in gara anche l'allineamento
     * vecchio sul riquadro: vince quello che combacia meglio.
     */
    private fun fit(ph: Photo, world: FloatArray, base: FloatArray): Fit? {
        val n = world.size / 3
        val size = ph.prep.size
        var u0 = size; var u1 = -1; var v0 = size; var v1 = -1
        for (v in 0 until size) for (u in 0 until size) if (ph.prep.mask[v * size + u] > 0.5f) {
            u0 = min(u0, u); u1 = max(u1, u); v0 = min(v0, v); v1 = max(v1, v)
        }
        if (u1 < 0) return null
        // lati del soggetto tagliati dal bordo della foto
        val vm = (v0 + v1) / 2f; val um = (u0 + u1) / 2f
        val cutL = !inPhoto(ph, u0.toFloat(), vm); val cutR = !inPhoto(ph, u1.toFloat(), vm)
        val cutT = !inPhoto(ph, um, v0.toFloat()); val cutB = !inPhoto(ph, um, v1.toFloat())
        // griglia di confronto: maschera e zona valida (dentro la foto)
        val g = 96
        val valid = BooleanArray(g * g) { inPhoto(ph, ((it % g) + 0.5f) * size / g, ((it / g) + 0.5f) * size / g) }
        val msk = BooleanArray(g * g) {
            ph.prep.mask[(((it / g) + 0.5f) * size / g).toInt() * size + (((it % g) + 0.5f) * size / g).toInt()] > 0.5f
        }
        // punti diradati per la ricerca (la sagoma a 96×96 non ha bisogno di tutti i 60 000)
        val stride = max(1, n / 6000)
        val m = (n + stride - 1) / stride
        val px = FloatArray(m); val py = FloatArray(m); val pz = FloatArray(m)
        for (k in 0 until m) { val v = k * stride; px[k] = world[v * 3]; py[k] = world[v * 3 + 1]; pz[k] = world[v * 3 + 2] }
        var zA = Float.MAX_VALUE; var zB = -Float.MAX_VALUE
        for (v in 0 until n) { zA = min(zA, world[v * 3 + 2]); zB = max(zB, world[v * 3 + 2]) }
        val hit = BooleanArray(g * g); val row = BooleanArray(g * g); val occ = BooleanArray(g * g)
        val hy0 = FloatArray(m)
        fun iouOf(au: Float, bu: Float, av: Float, bv: Float): Float {
            java.util.Arrays.fill(hit, false)
            val k0 = g.toFloat() / size
            for (k in 0 until m) {
                val gu = ((au * hy0[k] + bu) * k0).toInt(); val gv = ((av * pz[k] + bv) * k0).toInt()
                if (gu in 0 until g && gv in 0 until g) hit[gv * g + gu] = true
            }
            // sagoma allargata di una cella (come prima, ma separabile: molto più veloce)
            for (y in 0 until g) for (x in 0 until g) { val i = y * g + x
                row[i] = hit[i] || (x > 0 && hit[i - 1]) || (x < g - 1 && hit[i + 1]) }
            for (y in 0 until g) for (x in 0 until g) { val i = y * g + x
                occ[i] = row[i] || (y > 0 && row[i - g]) || (y < g - 1 && row[i + g]) }
            var inter = 0; var uni = 0
            for (c in 0 until g * g) { if (!valid[c]) continue
                val mm = msk[c]; val o = occ[c]; if (mm && o) inter++; if (mm || o) uni++ }
            return inter.toFloat() / max(1, uni)
        }
        val angles = if (ph.isMain) mainAngles else tagAngles(ph) ?: (0 until 8).toList()
        data class Cand(val f: Fit, val iou: Float)
        val cands = ArrayList<Cand>()
        class Dir(val dx: Float, val dy: Float, val hx: Float, val hy: Float, val yA: Float, val yB: Float, var c: Cand)
        val dirs = ArrayList<Dir>()
        for (a in angles) {
            val t = a * Math.PI.toFloat() / 4
            val dx = cos(t); val dy = sin(t); val hx = -sin(t); val hy = cos(t)
            var yA = Float.MAX_VALUE; var yB = -Float.MAX_VALUE
            for (v in 0 until n) { val y = world[v * 3] * hx + world[v * 3 + 1] * hy; yA = min(yA, y); yB = max(yB, y) }
            for (k in 0 until m) hy0[k] = px[k] * hx + py[k] * hy
            // allineamento vecchio (riquadro su riquadro, scale separate): resta come candidato
            val auO = (u1 - u0) / max(1e-6f, yB - yA); val buO = u0 - auO * yA
            val avO = -(v1 - v0) / max(1e-6f, zB - zA); val bvO = v0 - avO * zB
            val q = iouOf(auO, buO, avO, bvO)
            dirs.add(Dir(dx, dy, hx, hy, yA, yB, Cand(Fit(dx, dy, hx, hy, auO, buO, avO, bvO, q), q)))
        }
        // ricerca a scala unica solo sulle 3 direzioni più promettenti (il telefono non deve aspettare)
        for (d in dirs.sortedByDescending { it.c.iou }.take(3)) {
            val yA = d.yA; val yB = d.yB
            for (k in 0 until m) hy0[k] = px[k] * d.hx + py[k] * d.hy
            // partenza a scala unica dai lati non tagliati
            val sw = (u1 - u0) / max(1e-6f, yB - yA); val sh = (v1 - v0) / max(1e-6f, zB - zA)
            val hOk = !cutL && !cutR; val vOk = !cutT && !cutB
            val s0 = when { hOk && vOk -> kotlin.math.sqrt(sw * sh); hOk -> sw; vOk -> sh; else -> max(sw, sh) }
            fun buFor(s: Float) = when { !cutL -> u0 - s * yA; !cutR -> u1 - s * yB; else -> (u0 + u1) / 2f - s * (yA + yB) / 2f }
            fun bvFor(s: Float) = when { !cutT -> v0 + s * zB; !cutB -> v1 + s * zA; else -> (v0 + v1) / 2f + s * (zA + zB) / 2f }
            // con un lato tagliato la parte visibile è più piccola dell'oggetto: la scala vera può essere più grande
            val sLo = if (hOk || vOk) 0.85f else 0.95f; val sHi = if (hOk && vOk) 1.18f else 1.5f
            var bi = -1f; var sC = s0; var buC = buFor(s0); var bvC = bvFor(s0)
            for (si in 0..6) { val s = s0 * (sLo + (sHi - sLo) * si / 6f)
                for (iu in -3..3) for (iv in -3..3) {
                    val bu = buFor(s) + iu * 0.025f * size; val bv = bvFor(s) + iv * 0.025f * size
                    val q = iouOf(s, bu, -s, bv)
                    if (q > bi) { bi = q; sC = s; buC = bu; bvC = bv }
                } }
            // rifinitura: a scala diversa lo spostamento si riferisce al centro del modello, non all'origine
            val cu = (yA + yB) / 2f; val cz = (zA + zB) / 2f
            var fs = sC; var fbu = buC; var fbv = bvC
            for (si in -1..1) { val s = sC * (1f + 0.02f * si)
                val bu0 = buC + (sC - s) * cu; val bv0 = bvC - (sC - s) * cz
                for (iu in -2..2) for (iv in -2..2) {
                    val bu = bu0 + iu * 0.0075f * size; val bv = bv0 + iv * 0.0075f * size
                    val q = iouOf(s, bu, -s, bv)
                    if (q > bi) { bi = q; fs = s; fbu = bu; fbv = bv }
                } }
            if (bi > d.c.iou) d.c = Cand(Fit(d.dx, d.dy, d.hx, d.hy, fs, fbu, -fs, fbv, bi), bi)
        }
        dirs.forEach { cands.add(it.c) }
        val best = cands.maxOf { it.iou }
        // la foto non è di questo oggetto (o è troppo diversa). Per le viste in più la soglia è più alta: una vista
        // con la testa girata o piegata rispetto alla principale combacia male e sporcherebbe colori e sagoma
        if (best < (if (ph.isMain) 0.5f else 0.62f)) return null
        // a parità di sagoma (davanti/dietro sono speculari) vince chi ha i colori più simili
        // senza colori stimati decide la sagoma; a parità (oggetti simmetrici: davanti e dietro sono speculari)
        // vince la direzione più vicina al davanti del modello, da cui si fotografa quasi sempre
        if (!estimatedBase) return cands.filter { it.iou >= best - 0.03f }.maxByOrNull { it.f.dx }?.f
        return cands.filter { it.iou >= best - 0.04f }.minByOrNull { colorError(ph, it.f, world, base) }?.f
    }

    /**
     * Vista indicata a mano (sinistra, destra, dietro): si prova solo attorno a quel lato, ±45° (le foto a mano libera
     * non sono mai esattamente a 90°), partendo dalla direzione trovata per la principale. Il «sinistra» è quello del
     * soggetto: la fotocamera della principale lo guarda in faccia, il suo lato sinistro sta a +90° (nel verso in cui
     * qui cresce l'angolo: la destra dell'immagine è la direzione ruotata di +90°). null = nessuna indicazione, o la
     * principale non si è allineata: si provano tutte e 8 le direzioni come prima.
     */
    private fun tagAngles(ph: Photo): List<Int>? {
        if (ph.tag == 0) return null
        val mf = fits.entries.firstOrNull { it.key.isMain }?.value ?: return null
        val am = Math.round(atan2(mf.dy, mf.dx) / (Math.PI.toFloat() / 4)).mod(8)
        val offs = when (ph.tag) { 1 -> intArrayOf(1, 2, 3); 2 -> intArrayOf(7, 6, 5); 3 -> intArrayOf(3, 4, 5); else -> return null }
        return offs.map { (am + it) % 8 }
    }

    /** Viste scelte a mano che non si sono allineate alla sagoma (e che quindi non contano): scontorno o allineamento falliti. */
    fun unusedTags(): List<Int> = skippedTags + views.filter { !it.isMain && it.tag != 0 && fits[it] == null }.map { it.tag }

    private fun colorError(ph: Photo, f: Fit, world: FloatArray, base: FloatArray): Double {
        val n = world.size / 3
        val col = FloatArray(n * 3)
        val wt = weights(ph, f, world, col)
        var s = 0.0; var c = 0
        for (v in 0 until n) if (wt[v] > 0.5f) {
            s += abs(base[v * 3] - col[v * 3]) + abs(base[v * 3 + 1] - col[v * 3 + 1]) + abs(base[v * 3 + 2] - col[v * 3 + 2]); c++
        }
        return if (c < 50) Double.MAX_VALUE else s / c
    }

    /**
     * Per lo «scalpello»: luminosità della foto principale (0..1, senza «togli le ombre»: qui le ombre servono,
     * sono loro a dire la forma), quanto bene la foto vede ogni punto (0..1) e il colore indipendente dalla luce
     * (cromaticità r, g: un cambio di colore è disegno, non rilievo). null se la foto non è allineata.
     */
    fun shading(world: FloatArray): ShadeSample? {
        val ph = views.firstOrNull { it.isMain } ?: return null
        val f = fits[ph] ?: return null
        if (f.iou < 0.7f) return null
        val n = world.size / 3
        val size = ph.prep.size
        val g = 256
        val cell = IntArray(n)
        val front = FloatArray(g * g) { -Float.MAX_VALUE }
        for (v in 0 until n) {
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val gu = (u / size * g).toInt(); val gv = (vv / size * g).toInt()
            cell[v] = if (gu in 0 until g && gv in 0 until g) gv * g + gu else -1
            if (cell[v] >= 0) front[cell[v]] = max(front[cell[v]], f.depth(world[v * 3], world[v * 3 + 1]))
        }
        val lum = FloatArray(n); val vis = FloatArray(n); val chroma = FloatArray(n * 2)
        val rgb = FloatArray(3)
        val saved = ph.light; ph.light = null
        try {
            for (v in 0 until n) {
                if (cell[v] < 0) continue
                val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
                val a = ph.prep.mask[vv.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)]
                val d = front[cell[v]] - f.depth(world[v * 3], world[v * 3 + 1])
                val t = (1f - d / tolerance).coerceIn(0f, 1f)
                // bordi della sagoma esclusi con margine: lì il pixel mescola lo sfondo e le ombre non sono forma
                val inside = ((a - 0.6f) * 2.5f).coerceIn(0f, 1f)
                vis[v] = t * t * (3 - 2 * t) * inside
                if (vis[v] > 0f) {
                    sample(ph, ph.prep.toPhotoX(u) * ph.scale, ph.prep.toPhotoY(vv) * ph.scale, rgb, 0)
                    lum[v] = 0.299f * rgb[0] + 0.587f * rgb[1] + 0.114f * rgb[2]
                    val sum = rgb[0] + rgb[1] + rgb[2] + 0.03f
                    chroma[v * 2] = rgb[0] / sum; chroma[v * 2 + 1] = rgb[1] / sum
                }
            }
        } finally { ph.light = saved }
        return ShadeSample(lum, vis, chroma)
    }

    /** La foto principale a piena risoluzione (pixel, lato) e il riquadro del soggetto in quei pixel, per le normali. */
    class MainImage(val px: IntArray, val w: Int, val h: Int, val box: FloatArray, val scale: Float, val prep: Segmenter.Prepared)

    fun mainImage(): MainImage? {
        val ph = views.firstOrNull { it.isMain } ?: return null
        val pr = ph.prep; val size = pr.size
        var u0 = size; var v0 = size; var u1 = -1; var v1 = -1
        for (v in 0 until size) for (u in 0 until size) if (pr.mask[v * size + u] > 0.5f) {
            if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v
        }
        if (u1 < 0) return null
        val pad = 0.04f * max(u1 - u0, v1 - v0)
        val box = floatArrayOf(pr.toPhotoX(u0 - pad) * ph.scale, pr.toPhotoY(v0 - pad) * ph.scale,
            pr.toPhotoX(u1 + 1 + pad) * ph.scale, pr.toPhotoY(v1 + 1 + pad) * ph.scale)
        return MainImage(ph.px, ph.w, ph.h, box, ph.scale, pr)
    }

    /**
     * Normali volute per i punti [world] (coordinate del modello) dalla mappa della rete: per ogni punto visibile
     * dalla foto principale la normale stimata, portata negli assi del modello. Assi e versi della rete non sono
     * noti a priori: fra le 48 combinazioni (permutazioni con segno) si tiene quella che va più d'accordo con le
     * normali attuali della mesh [meshNor]; se nessuna va d'accordo (accordo medio sotto 0,5) le normali non si usano.
     * Torna null se la foto non è allineata.
     */
    fun normalTargets(world: FloatArray, meshNor: FloatArray, nm: NormalEngine.NormalMap): it.nik.foto3d.mesh.NormalSample? {
        val ph = views.firstOrNull { it.isMain } ?: return null
        val f = fits[ph] ?: return null
        if (f.iou < 0.7f) return null
        val n = world.size / 3
        val size = ph.prep.size
        val g = 256
        val cell = IntArray(n)
        val front = FloatArray(g * g) { -Float.MAX_VALUE }
        for (v in 0 until n) {
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val gu = (u / size * g).toInt(); val gv = (vv / size * g).toInt()
            cell[v] = if (gu in 0 until g && gv in 0 until g) gv * g + gu else -1
            if (cell[v] >= 0) front[cell[v]] = max(front[cell[v]], f.depth(world[v * 3], world[v * 3 + 1]))
        }
        val vis = FloatArray(n); val raw = FloatArray(n * 3)
        val s = FloatArray(3)
        for (v in 0 until n) {
            if (cell[v] < 0) continue
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val a = ph.prep.mask[vv.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)]
            val d = front[cell[v]] - f.depth(world[v * 3], world[v * 3 + 1])
            val t = (1f - d / tolerance).coerceIn(0f, 1f)
            val inside = ((a - 0.6f) * 2.5f).coerceIn(0f, 1f)
            val w = t * t * (3 - 2 * t) * inside
            if (w <= 0f) continue
            if (!nm.sample(ph.prep.toPhotoX(u) * ph.scale, ph.prep.toPhotoY(vv) * ph.scale, s)) continue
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
        return it.nik.foto3d.mesh.NormalSample(tn, vis, best.toFloat(), used)
    }

    /**
     * Dove cade ogni punto nella foto principale, per i capelli a parte: x, y nell'immagine [image] (la foto
     * principale ridotta a lato ≤ [maxSide]), visibilità 0..1 e «quanto sta dietro» 0..1 (0 = il punto più
     * vicino alla fotocamera nella sua cella, 1 = il più lontano). null se la foto non è allineata.
     */
    class MainPixels(val image: Bitmap, val x: FloatArray, val y: FloatArray, val vis: FloatArray, val back: FloatArray)

    fun mainPixels(world: FloatArray, maxSide: Int = 1024): MainPixels? {
        val ph = views.firstOrNull { it.isMain } ?: return null
        val f = fits[ph] ?: return null
        if (f.iou < 0.7f) return null
        val n = world.size / 3
        val size = ph.prep.size
        val g = 128
        val cell = IntArray(n)
        val dep = FloatArray(n)
        val front = FloatArray(g * g) { -Float.MAX_VALUE }; val rear = FloatArray(g * g) { Float.MAX_VALUE }
        for (v in 0 until n) {
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val gu = (u / size * g).toInt(); val gv = (vv / size * g).toInt()
            cell[v] = if (gu in 0 until g && gv in 0 until g) gv * g + gu else -1
            dep[v] = f.depth(world[v * 3], world[v * 3 + 1])
            if (cell[v] >= 0) { front[cell[v]] = max(front[cell[v]], dep[v]); rear[cell[v]] = min(rear[cell[v]], dep[v]) }
        }
        val k = min(1f, maxSide.toFloat() / max(ph.w, ph.h))
        val iw = max(1, (ph.w * k).toInt()); val ih = max(1, (ph.h * k).toInt())
        val full = Bitmap.createBitmap(ph.px, ph.w, ph.h, Bitmap.Config.ARGB_8888)
        val image = if (k < 1f) Bitmap.createScaledBitmap(full, iw, ih, true).also { full.recycle() } else full
        val x = FloatArray(n); val y = FloatArray(n); val vis = FloatArray(n); val back = FloatArray(n)
        for (v in 0 until n) {
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            x[v] = ph.prep.toPhotoX(u) * ph.scale * k; y[v] = ph.prep.toPhotoY(vv) * ph.scale * k
            val c = cell[v]
            if (c < 0) { x[v] = -1f; y[v] = -1f; continue }
            val span = front[c] - rear[c]
            back[v] = if (span > 1e-6f) (front[c] - dep[v]) / span else 0f
            val d = front[c] - dep[v]
            val t = (1f - d / tolerance).coerceIn(0f, 1f)
            vis[v] = t * t * (3 - 2 * t)
        }
        return MainPixels(image, x, y, vis, back)
    }

    // ------------------------------------------------------------------ texture dalle foto (pixel per pixel)
    /**
     * Profondità visibile da una foto (griglia 256×256 sull'immagine preparata): per ogni cella, il punto della
     * mesh più vicino alla fotocamera. Serve a capire se un punto qualsiasi è visto o coperto.
     */
    private fun frontOf(ph: Photo, f: Fit, world: FloatArray): FloatArray {
        val g = 256; val size = ph.prep.size
        val front = FloatArray(g * g) { -Float.MAX_VALUE }
        for (v in 0 until world.size / 3) {
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val gu = (u / size * g).toInt(); val gv = (vv / size * g).toInt()
            if (gu in 0 until g && gv in 0 until g) { val c = gv * g + gu; front[c] = max(front[c], f.depth(world[v * 3], world[v * 3 + 1])) }
        }
        return front
    }

    /** Come [weights], ma per un punto qualsiasi con la profondità visibile già calcolata dalla mesh intera. */
    private fun weightAt(ph: Photo, f: Fit, front: FloatArray, x: Float, y: Float, z: Float, out: FloatArray, o: Int): Float {
        val g = 256; val size = ph.prep.size
        val u = f.u(x, y); val vv = f.v(z)
        val gu = (u / size * g).toInt(); val gv = (vv / size * g).toInt()
        if (gu !in 0 until g || gv !in 0 until g) return 0f
        var fr = front[gv * g + gu]
        if (fr == -Float.MAX_VALUE) {
            // cella senza vertici (mesh rada rispetto alla griglia): si guarda attorno
            for (b in -1..1) for (a in -1..1) {
                val x2 = gu + a; val y2 = gv + b
                if (x2 in 0 until g && y2 in 0 until g) fr = max(fr, front[y2 * g + x2])
            }
            if (fr == -Float.MAX_VALUE) return 0f
        }
        val a = ph.prep.mask[vv.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)]
        sample(ph, ph.prep.toPhotoX(u) * ph.scale, ph.prep.toPhotoY(vv) * ph.scale, out, o)
        val d = fr - f.depth(x, y)
        val t = (1f - d / tolerance).coerceIn(0f, 1f)
        return t * t * (3 - 2 * t) * ((a - 0.5f) * 2f).coerceIn(0f, 1f) * (if (ph.isMain) 1f else 0.8f)
    }

    /**
     * Colori dalle foto per punti qualsiasi della superficie (i pixel di una texture), con la stessa logica di [apply]
     * ma senza passare dai vertici: ogni pixel della texture prende il SUO pixel della foto, a piena risoluzione.
     * meshWorld/meshBase = vertici e colori della mesh intera (coordinate modello): danno allineamento, visibilità
     * ed esposizione. Ritorna una funzione (punti, colori di base) → colori; null se nessuna foto si allinea.
     */
    fun texelSampler(meshWorld: FloatArray, meshBase: FloatArray): ((FloatArray, FloatArray) -> FloatArray)? {
        class P(val ph: Photo, val f: Fit, val front: FloatArray, val gain: FloatArray, val q: Float,
                val back: Fit?, val backFront: FloatArray?)
        val nv = meshWorld.size / 3
        val list = ArrayList<P>()
        for (ph in views.sortedByDescending { it.isMain }) {
            if (delight && ph.light == null) buildLight(ph)
            val fit = fits[ph] ?: fit(ph, meshWorld, meshBase)?.also { fits[ph] = it } ?: continue
            val col = FloatArray(nv * 3)
            val wt = weights(ph, fit, meshWorld, col)
            val gain = if (!estimatedBase) FloatArray(3) { 1f } else FloatArray(3) { c ->
                var a = 0.0; var b = 0.0
                for (v in 0 until nv) if (wt[v] > 0.5f) { a += meshBase[v * 3 + c]; b += col[v * 3 + c] }
                if (b > 1e-6) (a / b).toFloat().coerceIn(0.75f, 1.35f) else 1f
            }
            val t = ((fit.iou - 0.62f) / 0.23f).coerceIn(0f, 1f)
            val q = if (ph.isMain) 1f else t * t * (3 - 2 * t)
            val back = if (fillBack && ph.isMain) Fit(-fit.dx, -fit.dy, fit.hx, fit.hy, fit.au, fit.bu, fit.av, fit.bv) else null
            list.add(P(ph, fit, frontOf(ph, fit, meshWorld), gain, q, back, back?.let { frontOf(ph, it, meshWorld) }))
        }
        if (list.isEmpty()) return null
        return { pts, base ->
            val n = pts.size / 3
            val out = FloatArray(n * 3)
            val c = FloatArray(3)
            for (v in 0 until n) {
                val x = pts[v * 3]; val y = pts[v * 3 + 1]; val z = pts[v * 3 + 2]
                var sr = 0f; var sg = 0f; var sb = 0f; var ws = 0f; var wMain = -1f
                for (e in list) {
                    var w = weightAt(e.ph, e.f, e.front, x, y, z, c, 0)
                    if (e.ph.isMain) wMain = w
                    else w *= e.q * (if (wMain >= 0f) 1f - 0.85f * min(1f, wMain) else 1f)
                    if (w > 0f) {
                        sr += w * (c[0] * e.gain[0]).coerceIn(0f, 1f); sg += w * (c[1] * e.gain[1]).coerceIn(0f, 1f)
                        sb += w * (c[2] * e.gain[2]).coerceIn(0f, 1f); ws += w
                    }
                    if (e.back != null && e.backFront != null) {
                        val wb = weightAt(e.ph, e.back, e.backFront, x, y, z, c, 0) * 0.35f * (1f - min(1f, max(wMain, 0f)))
                        if (wb > 0f) { sr += wb * c[0]; sg += wb * c[1]; sb += wb * c[2]; ws += wb }
                    }
                }
                val k = min(1f, ws)
                val b0 = base[v * 3]; val b1 = base[v * 3 + 1]; val b2 = base[v * 3 + 2]
                if (ws > 0f) {
                    out[v * 3] = b0 * (1 - k) + sr / ws * k; out[v * 3 + 1] = b1 * (1 - k) + sg / ws * k; out[v * 3 + 2] = b2 * (1 - k) + sb / ws * k
                } else { out[v * 3] = b0; out[v * 3 + 1] = b1; out[v * 3 + 2] = b2 }
            }
            out
        }
    }

    /** Peso di visibilità per vertice (0..1) e colore della foto in col. */
    private fun weights(ph: Photo, f: Fit, world: FloatArray, col: FloatArray): FloatArray {
        val n = world.size / 3
        val size = ph.prep.size
        val g = 256
        val cell = IntArray(n)
        val front = FloatArray(g * g) { -Float.MAX_VALUE }
        for (v in 0 until n) {
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val gu = (u / size * g).toInt(); val gv = (vv / size * g).toInt()
            cell[v] = if (gu in 0 until g && gv in 0 until g) gv * g + gu else -1
            if (cell[v] >= 0) front[cell[v]] = max(front[cell[v]], f.depth(world[v * 3], world[v * 3 + 1]))
        }
        return FloatArray(n) { v ->
            if (cell[v] < 0) 0f else {
                val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
                val a = ph.prep.mask[vv.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)]
                sample(ph, ph.prep.toPhotoX(u) * ph.scale, ph.prep.toPhotoY(vv) * ph.scale, col, v * 3)
                val d = front[cell[v]] - f.depth(world[v * 3], world[v * 3 + 1])
                val t = (1f - d / tolerance).coerceIn(0f, 1f)
                // ai bordi della sagoma la foto mescola lo sfondo: lì conta di più il colore stimato
                t * t * (3 - 2 * t) * ((a - 0.5f) * 2f).coerceIn(0f, 1f) * (if (ph.isMain) 1f else 0.8f)
            }
        }
    }

    /** Colore bilineare in (x, y) della foto, diviso per la luce locale se «togli le ombre» è attivo. */
    private fun sample(ph: Photo, x: Float, y: Float, out: FloatArray, o: Int) {
        val w = ph.w; val h = ph.h; val px = ph.px
        val xf = x.coerceIn(0f, w - 1.001f); val yf = y.coerceIn(0f, h - 1.001f)
        val x0 = floor(xf).toInt(); val y0 = floor(yf).toInt()
        val fx = xf - x0; val fy = yf - y0
        val x1 = min(x0 + 1, w - 1); val y1 = min(y0 + 1, h - 1)
        val c00 = px[y0 * w + x0]; val c10 = px[y0 * w + x1]; val c01 = px[y1 * w + x0]; val c11 = px[y1 * w + x1]
        var gain = 1f
        ph.light?.let { L ->
            val lx = (xf / w * ph.lw).toInt().coerceIn(0, ph.lw - 1); val ly = (yf / h * ph.lh).toInt().coerceIn(0, ph.lh - 1)
            gain = L[ly * ph.lw + lx]
        }
        for ((i, sh) in intArrayOf(16, 8, 0).withIndex()) {
            val v = ((c00 shr sh) and 255) * (1 - fx) * (1 - fy) + ((c10 shr sh) and 255) * fx * (1 - fy) +
                ((c01 shr sh) and 255) * (1 - fx) * fy + ((c11 shr sh) and 255) * fx * fy
            out[o + i] = (v / 255f * gain).coerceIn(0f, 1f)
        }
    }

    /**
     * Luce a grande scala della foto, solo sul soggetto: media mobile della luminosità pesata dalla maschera.
     * Il fattore porta ogni zona verso la luminosità media (ombre più chiare, riflessi più tenui), senza
     * toccare i dettagli piccoli (occhi, scritte, motivi), che sono variazioni rapide.
     */
    private fun buildLight(ph: Photo) {
        val lw = 96; val lh = max(1, (96f * ph.h / ph.w).toInt())
        val lum = FloatArray(lw * lh); val msk = FloatArray(lw * lh)
        for (gy in 0 until lh) for (gx in 0 until lw) {
            val x = ((gx + 0.5f) / lw * ph.w).toInt().coerceIn(0, ph.w - 1); val y = ((gy + 0.5f) / lh * ph.h).toInt().coerceIn(0, ph.h - 1)
            val c = ph.px[y * ph.w + x]
            lum[gy * lw + gx] = (0.299f * ((c shr 16) and 255) + 0.587f * ((c shr 8) and 255) + 0.114f * (c and 255)) / 255f
            val u = ph.prep.toPrepU(x / ph.scale); val v = ph.prep.toPrepV(y / ph.scale)
            val s = ph.prep.size
            msk[gy * lw + gx] = if (u in 0f..(s - 1f) && v in 0f..(s - 1f)) ph.prep.mask[v.toInt() * s + u.toInt()] else 0f
        }
        val r = 5
        fun blur(a: FloatArray): FloatArray {  // media mobile separabile
            val t = FloatArray(a.size); val o = FloatArray(a.size)
            for (y in 0 until lh) for (x in 0 until lw) { var s = 0f; for (k in -r..r) s += a[y * lw + (x + k).coerceIn(0, lw - 1)]; t[y * lw + x] = s }
            for (y in 0 until lh) for (x in 0 until lw) { var s = 0f; for (k in -r..r) s += t[(y + k).coerceIn(0, lh - 1) * lw + x]; o[y * lw + x] = s }
            return o
        }
        val num = blur(FloatArray(lum.size) { lum[it] * msk[it] }); val den = blur(msk)
        var mean = 0.0; var cnt = 0.0
        for (i in lum.indices) if (msk[i] > 0.5f) { mean += ln(max(lum[i], 0.02f).toDouble()); cnt++ }
        val target = if (cnt > 0) exp(mean / cnt).toFloat() else 0.5f
        ph.light = FloatArray(lum.size) { i ->
            val local = if (den[i] > 1e-3f) num[i] / den[i] else target
            (target / max(local, 0.03f)).pow(0.6f).coerceIn(0.65f, 1.6f)
        }
        ph.lw = lw; ph.lh = lh
    }
}
