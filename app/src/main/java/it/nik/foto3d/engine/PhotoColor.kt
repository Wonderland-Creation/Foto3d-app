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

    /**
     * Come una foto vede il modello e quanto la sagoma combacia. [view] può essere inclinata e vicina (prospettiva): prima di
     * [u], [v] e [depth] i punti passano da [see]. [flat] = la migliore con la fotocamera dritta e lontana, per la guida della
     * forma, che ragiona così.
     */
    private class Fit(val view: ShapeGuide.View, val iou: Float = 1f, val flat: ShapeGuide.View = view, val flatIou: Float = iou) {
        constructor(c: PhotoAlign.Cand) : this(c.view, c.iou, c.flat, c.flatIou)
        fun see(world: FloatArray) = view.toView(world)
        val dx get() = view.dx; val dy get() = view.dy
        fun u(x: Float, y: Float) = view.u(x, y)
        fun v(z: Float) = view.v(z)
        fun depth(x: Float, y: Float) = view.depth(x, y)
        /** La stessa foto «in trasparenza», come se guardasse da dietro. */
        fun fromBehind() = Fit(ShapeGuide.View(-view.dx, -view.dy, view.hx, view.hy, view.au, view.bu, view.av, view.bv, view.size,
            -view.pitch, -view.persp))
    }

    private val fits = HashMap<Photo, Fit>()
    /** Le altre direzioni in gara per la foto principale: con le normali ([refineMain]) una può vincere. */
    private var mainRivals: List<PhotoAlign.Cand> = emptyList()

    /**
     * Allinea le foto su un insieme di punti dell'oggetto intero (serve quando poi si colorano pezzi
     * separati: corpo senza testa, testa, mani, che da soli non hanno la sagoma della foto).
     */
    fun prime(world: FloatArray, base: FloatArray, onPhoto: ((done: Int, tot: Int) -> Unit)? = null) {
        fits.clear()
        for ((i, ph) in views.withIndex()) {
            onPhoto?.invoke(i, views.size)
            fit(ph, world, base)?.let { fits[ph] = it }
        }
        onPhoto?.invoke(views.size, views.size)
    }

    /** Quante foto ci sono e quante si sono allineate al volume (dopo prime). */
    val photoCount get() = views.size
    val fittedCount get() = fits.size

    /** Una foto e come vede il volume (dopo prime), con la fotocamera dritta: serve alla guida della forma. [bestIou] = con la vista vera. */
    class MainFit(val photo: Photo, val view: ShapeGuide.View, val iou: Float, val bestIou: Float)

    /** Pixel dell'immagine preparata che stanno davvero dentro la foto (fuori: il soggetto può continuare, ma non si sa come). */
    fun insidePhoto(ph: Photo): (Float, Float) -> Boolean = { u, v -> inPhoto(ph, u, v) }

    fun mainFit(): MainFit? = allFits().firstOrNull { it.photo.isMain }

    /** Tutte le foto allineate al volume (la principale per prima): le altre guidano i lati e il retro. */
    fun allFits(): List<MainFit> = views.sortedByDescending { it.isMain }.mapNotNull { ph ->
        fits[ph]?.let { f -> MainFit(ph, f.flat, f.flatIou, f.iou) }
    }

    /**
     * Sagoma fedele: toglie dal volume quello che, visto da una delle foto allineate, cadrebbe fuori dal
     * soggetto (con un margine per l'errore di prospettiva). TripoSR tende a «gonfiare» i contorni; così il
     * profilo torna quello della foto. Non aggiunge volume, toglie solo. Ritorna le celle tolte.
     */
    fun carve(field: FloatArray, n: Int, thr: Float, r: Float, marginPx: Int, minIou: Float = 0f): Int =
        // allineamento non abbastanza sicuro: rifilare toglierebbe volume buono. Le viste in più (testa girata o
        // piegata rispetto alla principale) rifilano solo se combaciano molto bene
        PhotoAlign.carve(field, n, thr, r, marginPx, fits.filter { (ph, f) -> f.iou >= (if (ph.isMain) minIou else max(minIou, 0.75f)) }.map { (ph, f) -> shot(ph, f) })

    private fun shot(ph: Photo, f: Fit) = PhotoAlign.Shot(f.view, ph.prep.mask) { u, v -> inPhoto(ph, u, v) }

    /**
     * Profondità del soggetto dalle foto indicate come sinistra o destra (vedi [PhotoAlign.depthFromSide]): fra le due vince
     * quella che combacia meglio. [world] = punti della superficie. Da chiamare dopo [prime]; se si usa, le foto vanno riallineate.
     */
    fun depthFromSides(world: FloatArray): PhotoAlign.Depth? {
        val mf = fits.entries.firstOrNull { it.key.isMain }?.value ?: return null
        return views.filter { it.tag == 1 || it.tag == 2 }.mapNotNull { ph ->
            PhotoAlign.depthFromSide(ph.prep.size, ph.prep.mask, { u, v -> inPhoto(ph, u, v) }, world, mf.dx, mf.dy, tagAngles(ph) ?: return@mapNotNull null)
        }.maxByOrNull { it.after }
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
                val back = fit.fromBehind()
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
        val angles = if (ph.isMain) mainAngles else tagAngles(ph) ?: (0 until 8).toList()
        val cands = PhotoAlign.candidates(ph.prep.size, ph.prep.mask, { u, v -> inPhoto(ph, u, v) }, world, angles, tilt = true)
        val best = cands.maxOfOrNull { it.iou } ?: return null
        // la foto non è di questo oggetto (o è troppo diversa). Per le viste in più la soglia è più alta: una vista
        // con la testa girata o piegata rispetto alla principale combacia male e sporcherebbe colori e sagoma
        if (best < (if (ph.isMain) 0.5f else 0.62f)) return null
        // a parità di sagoma (davanti/dietro sono speculari) vince chi ha i colori più simili
        // senza colori stimati decide la sagoma; a parità (oggetti simmetrici: davanti e dietro sono speculari)
        // vince la direzione più vicina al davanti del modello, da cui si fotografa quasi sempre
        val win = if (!estimatedBase) cands.filter { it.iou >= best - 0.03f }.maxByOrNull { it.view.dx }
            else cands.filter { it.iou >= best - 0.04f }.minByOrNull { colorError(ph, Fit(it), world, base) }
        if (win != null && ph.isMain) mainRivals = PhotoAlign.rivals(win, cands).drop(1)
        return win?.let { Fit(it) }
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
    fun shading(model: FloatArray): ShadeSample? {
        val ph = views.firstOrNull { it.isMain } ?: return null
        val f = fits[ph] ?: return null
        if (f.iou < 0.7f) return null
        val world = f.see(model)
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
     * Rifinisce la vista della foto principale con le normali [nm]: la sagoma da sola dice poco su quanto il pezzo è inclinato.
     * [world], [nor] = superficie del modello e sue normali. Da qui dipendono rilievo e colori: da 3 mm di errore su 80 a meno di uno.
     */
    fun refineMain(world: FloatArray, nor: FloatArray, nm: NormalMap) {
        if (straight) return
        val ph = views.firstOrNull { it.isMain } ?: return
        val f = fits[ph] ?: return
        val n = world.size / 3; val st = max(1, n / 60_000)
        fun thin(a: FloatArray) = if (st == 1) a else FloatArray(((n + st - 1) / st) * 3) { a[(it / 3) * st * 3 + it % 3] }
        fits[ph] = Fit(PhotoAlign.refine(listOf(PhotoAlign.Cand(f.view, f.iou, f.flat, f.flatIou)) + mainRivals, ph.prep.mask, { u, v -> inPhoto(ph, u, v) },
            thin(world), thin(nor), nm, photoMap(ph)))
        mainRivals = emptyList()
    }

    /**
     * Foto principale con la fotocamera dritta, e resta così: le teste a parte ([HeadPatch]) si innestano su quella vista, pixel per
     * pixel. Con la vista inclinata di [refineMain] rilievo e colori del viso cadrebbero qualche centesimo di viso più in là.
     */
    fun straighten() {
        val ph = views.firstOrNull { it.isMain } ?: return
        fits[ph]?.let { fits[ph] = Fit(it.flat, it.flatIou) }; mainRivals = emptyList(); straight = true
    }
    var straight = false; private set

    /** La vista della foto principale (dopo [prime] e [refineMain]) per il rapporto di prova: giro e inclinazione in gradi, vicinanza, sagoma. */
    fun mainView(): FloatArray? = fits.entries.firstOrNull { it.key.isMain }?.value?.let { f ->
        floatArrayOf(Math.toDegrees(atan2(f.dy, f.dx).toDouble()).toFloat(), Math.toDegrees(f.view.pitch.toDouble()).toFloat(), f.view.persp, f.iou, f.flatIou) }

    /**
     * Normali volute per i punti [world] (coordinate del modello) dalla mappa della rete: per ogni punto visibile
     * dalla foto principale la normale stimata, portata negli assi del modello. Assi e versi della rete non sono
     * noti a priori: fra le 48 combinazioni (permutazioni con segno) si tiene quella che va più d'accordo con le
     * normali attuali della mesh [meshNor]; se nessuna va d'accordo (accordo medio sotto 0,5) le normali non si usano.
     * Se la sagoma combacia poco il peso cala ([Thresholds.reliefTrust]); null = foto non allineata, o troppo poco per fidarsi.
     */
    fun normalTargets(world: FloatArray, meshNor: FloatArray, nm: NormalMap): it.nik.foto3d.mesh.NormalSample? {
        val ph = views.firstOrNull { it.isMain } ?: return null
        val f = fits[ph] ?: return null
        val trust = Thresholds.reliefTrust(f.iou)
        if (trust <= 0.05f) return null
        val t = NormalAlign.targets(world, meshNor, f.view, ph.prep.mask, tolerance, photoMap(ph), nm, grazing = 0.25f)
        if (trust < 1f) for (v in t.vis.indices) t.vis[v] *= trust
        return t
    }

    /**
     * Quanto il pezzo FINITO ([world] vertici nel modello, [idx] triangoli) somiglia a ogni foto allineata: la principale per
     * prima, con le normali della foto [nm] se ci sono; le altre solo la sagoma. Vuoto se la principale non è allineata.
     */
    fun measure(world: FloatArray, idx: IntArray, nm: NormalMap?): List<PhotoMeasure.Result> {
        if (fits.keys.none { it.isMain }) return emptyList()
        return views.sortedByDescending { it.isMain }.mapNotNull { ph ->
            val f = fits[ph] ?: return@mapNotNull null
            PhotoMeasure.measure(PhotoMeasure.draw(world, idx, f.view), f.view, ph.prep.mask, { u, v -> inPhoto(ph, u, v) },
                if (ph.isMain) nm else null, photoMap(ph))
        }
    }

    /** La fotocamera della foto principale, in pixel della foto a piena risoluzione (gli stessi di [mainImage]). */
    fun mainCam(): Nape.Cam? = fits.entries.firstOrNull { it.key.isMain }?.let { (ph, f) ->
        Nape.Cam(f.view, ph.prep.toPhotoX(0f) * ph.scale, ph.prep.toPhotoY(0f) * ph.scale, ph.prep.side.toFloat() / ph.prep.size * ph.scale) }

    /** Dall'immagine preparata (u, v) ai pixel della foto a piena risoluzione. */
    private fun photoMap(ph: Photo): (Float, Float, FloatArray) -> Unit = { u, v, o ->
        o[0] = ph.prep.toPhotoX(u) * ph.scale; o[1] = ph.prep.toPhotoY(v) * ph.scale
    }

    /**
     * Dove cade ogni punto nella foto principale, per i capelli a parte: x, y nell'immagine [image] (la foto
     * principale ridotta a lato ≤ [maxSide]), visibilità 0..1 e «quanto sta dietro» 0..1 (0 = il punto più
     * vicino alla fotocamera nella sua cella, 1 = il più lontano). null se la foto non è allineata.
     */
    class MainPixels(val image: Bitmap, val x: FloatArray, val y: FloatArray, val vis: FloatArray, val back: FloatArray)

    fun mainPixels(model: FloatArray, maxSide: Int = 1024): MainPixels? {
        val ph = views.firstOrNull { it.isMain } ?: return null
        val f = fits[ph] ?: return null
        if (f.iou < 0.7f) return null
        val world = f.see(model)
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
        cover(ph, f, world, front, g)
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
    private fun frontOf(ph: Photo, f: Fit, model: FloatArray): FloatArray {
        val world = f.see(model)
        val g = 256; val size = ph.prep.size
        val front = FloatArray(g * g) { -Float.MAX_VALUE }
        for (v in 0 until world.size / 3) {
            val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
            val gu = (u / size * g).toInt(); val gv = (vv / size * g).toInt()
            if (gu in 0 until g && gv in 0 until g) { val c = gv * g + gu; front[c] = max(front[c], f.depth(world[v * 3], world[v * 3 + 1])) }
        }
        cover(ph, f, world, front, g)
        return front
    }

    /** Triangoli del modello, se larghi (mesh semplificata): coi soli vertici, dove sono radi, il dietro si vedeva attraverso il davanti. */
    var triangles: IntArray? = null
    private fun cover(ph: Photo, f: Fit, world: FloatArray, front: FloatArray, g: Int) {
        val t = triangles ?: return; val size = ph.prep.size; val nv = world.size / 3
        val x = FloatArray(3); val y = FloatArray(3); val d = FloatArray(3)
        for (i in 0 until t.size / 3) {
            for (k in 0..2) { val v = t[i * 3 + k]; if (v >= nv) return
                x[k] = f.u(world[v * 3], world[v * 3 + 1]) / size * g; y[k] = f.v(world[v * 3 + 2]) / size * g; d[k] = f.depth(world[v * 3], world[v * 3 + 1]) }
            val span = max(max(x[0], max(x[1], x[2])) - min(x[0], min(x[1], x[2])), max(y[0], max(y[1], y[2])) - min(y[0], min(y[1], y[2])))
            val n = (span * 2).toInt() + 1; if (n < 2 || n > 512) continue
            for (a in 0..n) for (b in 0..n - a) {
                val p = a.toFloat() / n; val q = b.toFloat() / n; val r = 1 - p - q
                val gu = (x[0] * p + x[1] * q + x[2] * r).toInt(); val gv = (y[0] * p + y[1] * q + y[2] * r).toInt()
                if (gu in 0 until g && gv in 0 until g) { val c = gv * g + gu; front[c] = max(front[c], d[0] * p + d[1] * q + d[2] * r) }
            }
        }
    }

    /**
     * Quante celle non prendere dalla foto subito dietro il contorno di qualcosa che sta davanti (0 = nessuna, come sul telefono). Modello e foto non
     * combaciano mai al punto: accanto a una foglia il mento prendeva il verde della foglia, e da lì il verde girava dietro. Il punto prende dai vicini.
     */
    var border = 0
    /** Occhi e sopracciglia (x, y, raggio nella foto principale): lì la foto è già agganciata al viso, e vale sempre. */
    var eyes: FloatArray? = null
    private val step = 0.05f      // salto di profondità, su un modello di raggio 1, che è un contorno e non una parete ripida
    private fun edges(ph: Photo, front: FloatArray, g: Int): FloatArray? {
        if (border <= 0) return null
        val none = -Float.MAX_VALUE; val size = ph.prep.size; val far = FloatArray(g * g) { none }; val ring = IntArray(g * g) { -1 }; var now = ArrayList<Int>()
        fun near(c: Int, f: (Int) -> Unit) { val x = c % g; val y = c / g
            for (b in -1..1) for (a in -1..1) if ((a != 0 || b != 0) && x + a in 0 until g && y + b in 0 until g) f((y + b) * g + x + a) }
        for (c in 0 until g * g) if (front[c] != none) { near(c) { q -> if (front[q] - front[c] > step) far[c] = max(far[c], front[q]) }
            if (far[c] != none) { ring[c] = 0; now.add(c) } }
        for (r in 1..border) { val next = ArrayList<Int>()
            for (c in now) near(c) { q -> if (ring[q] < 0 && front[q] != none && abs(front[q] - front[c]) < step && far[c] - front[q] > step * 0.5f) { far[q] = far[c]; ring[q] = r; next.add(q) } }
            now = next }
        // una foglia o un dito tutti dentro la fascia non hanno vicini da cui prendere: restano come li vede la foto
        val free = BooleanArray(g * g); now = ArrayList(); for (c in 0 until g * g) if (front[c] != none && ring[c] < 0) { free[c] = true; now.add(c) }
        while (now.isNotEmpty()) { val next = ArrayList<Int>(); for (c in now) near(c) { q -> if (ring[q] >= 0 && !free[q] && abs(front[q] - front[c]) < step * 0.7f) { free[q] = true; next.add(q) } }; now = next }
        val keep = FloatArray(g * g) { c -> if (ring[c] < 0 || !free[c]) 1f else if (ring[c] == border) 0.5f else 0f }
        if (ph.isMain) eyes?.let { e -> for (c in 0 until g * g) if (keep[c] < 1f) {
            val x = ph.prep.toPhotoX((c % g + 0.5f) * size / g) * ph.scale; val y = ph.prep.toPhotoY((c / g + 0.5f) * size / g) * ph.scale
            for (k in e.indices step 3) if ((e[k] - x) * (e[k] - x) + (e[k + 1] - y) * (e[k + 1] - y) < e[k + 2] * e[k + 2]) keep[c] = 1f } }
        return keep
    }

    /** Come [weights], ma per un punto qualsiasi (già passato da [Fit.see]) con la profondità visibile già calcolata dalla mesh intera. */
    private fun weightAt(ph: Photo, f: Fit, front: FloatArray, keep: FloatArray?, x: Float, y: Float, z: Float, out: FloatArray, o: Int): Float {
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
        return t * t * (3 - 2 * t) * ((a - 0.5f) * 2f).coerceIn(0f, 1f) * (if (ph.isMain) 1f else 0.8f) * (keep?.get(gv * g + gu) ?: 1f)
    }

    /**
     * Colori dalle foto per punti qualsiasi della superficie (i pixel di una texture), con la stessa logica di [apply]
     * ma senza passare dai vertici: ogni pixel della texture prende il SUO pixel della foto, a piena risoluzione.
     * meshWorld/meshBase = vertici e colori della mesh intera (coordinate modello): danno allineamento, visibilità
     * ed esposizione. Ritorna una funzione (punti, colori di base) → colori; null se nessuna foto si allinea.
     */
    fun texelSampler(meshWorld: FloatArray, meshBase: FloatArray): ((FloatArray, FloatArray) -> FloatArray)? {
        class P(val ph: Photo, val f: Fit, val front: FloatArray, val gain: FloatArray, val q: Float,
                val back: Fit?, val backFront: FloatArray?) { val keep = edges(ph, front, 256); val backKeep = backFront?.let { edges(ph, it, 256) } }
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
            val back = if (fillBack && ph.isMain) fit.fromBehind() else null
            list.add(P(ph, fit, frontOf(ph, fit, meshWorld), gain, q, back, back?.let { frontOf(ph, it, meshWorld) }))
        }
        if (list.isEmpty()) return null
        return { pts, base ->
            val n = pts.size / 3
            val out = FloatArray(n * 3)
            val c = FloatArray(3)
            val seen = list.map { it.f.see(pts) }; val behind = list.map { it.back?.see(pts) }
            for (v in 0 until n) {
                var sr = 0f; var sg = 0f; var sb = 0f; var ws = 0f; var wMain = -1f
                for ((i, e) in list.withIndex()) {
                    val a = seen[i]
                    var w = weightAt(e.ph, e.f, e.front, e.keep, a[v * 3], a[v * 3 + 1], a[v * 3 + 2], c, 0)
                    if (e.ph.isMain) wMain = w
                    else w *= e.q * (if (wMain >= 0f) 1f - 0.85f * min(1f, wMain) else 1f)
                    if (w > 0f) {
                        sr += w * (c[0] * e.gain[0]).coerceIn(0f, 1f); sg += w * (c[1] * e.gain[1]).coerceIn(0f, 1f)
                        sb += w * (c[2] * e.gain[2]).coerceIn(0f, 1f); ws += w
                    }
                    if (e.back != null && e.backFront != null) {
                        val b = behind[i]!!
                        val wb = weightAt(e.ph, e.back, e.backFront, e.backKeep, b[v * 3], b[v * 3 + 1], b[v * 3 + 2], c, 0) * 0.35f * (1f - min(1f, max(wMain, 0f)))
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
    private fun weights(ph: Photo, f: Fit, model: FloatArray, col: FloatArray): FloatArray {
        val world = f.see(model)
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
        cover(ph, f, world, front, g); val keep = edges(ph, front, g)
        return FloatArray(n) { v ->
            if (cell[v] < 0) 0f else {
                val u = f.u(world[v * 3], world[v * 3 + 1]); val vv = f.v(world[v * 3 + 2])
                val a = ph.prep.mask[vv.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)]
                sample(ph, ph.prep.toPhotoX(u) * ph.scale, ph.prep.toPhotoY(vv) * ph.scale, col, v * 3)
                val d = front[cell[v]] - f.depth(world[v * 3], world[v * 3 + 1])
                val t = (1f - d / tolerance).coerceIn(0f, 1f)
                // ai bordi della sagoma la foto mescola lo sfondo: lì conta di più il colore stimato
                t * t * (3 - 2 * t) * ((a - 0.5f) * 2f).coerceIn(0f, 1f) * (if (ph.isMain) 1f else 0.8f) * (keep?.get(cell[v]) ?: 1f)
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
