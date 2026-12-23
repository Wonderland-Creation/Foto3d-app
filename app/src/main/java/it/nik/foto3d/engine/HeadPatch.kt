package it.nik.foto3d.engine

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Teste a parte per TripoSR (Kotlin puro, provato sul PC con tools/bench/cli/BancoSR.kt).
 *
 * In una foto con il corpo o con più persone il viso è piccolo e TripoSR lo fa piatto, come un bassorilievo. Dandogli la sola testa
 * la fa tonda, con i capelli dietro e lineamenti che si riconoscono. Ma il ritaglio deve avere la FORMA di una testa: con un
 * rettangolo (o col bordo della foto che taglia) TripoSR fa una cartolina con il viso in rilievo. Qui:
 *  1. dai 478 punti del viso si disegna la sagoma della testa ([Shape]): ovale di viso e capelli, nel verso in cui è inclinata, più il
 *     collo che si stringe; dove la foto finisce o c'è una mano l'ovale si stringe, altrove valgono i capelli veri dello scontorno;
 *  2. TripoSR la genera da sola;
 *  3. la testa torna al suo posto ([Placement]): posizione e scala dai pixel della foto, che legano le due forme, profondità dal
 *     davanti del viso; nel volume prende il posto di quella piatta e sul collo sfuma nel corpo ([Placement.weight]).
 */
object HeadPatch {
    /** solo i visi piccoli: oltre, il motore li vede già bene (viso / lato lungo del soggetto) */
    const val MAX_FACE = 0.33f
    const val MIN_FACE = 0.05f
    /** griglia della testa: nel volume intero vale come una griglia almeno doppia di quella normale */
    const val GRID = 193
    /** larghezza dello stacco fra testa e resto, in larghezze di viso */
    private const val RIM = 0.05f

    /**
     * Sagoma della testa nella foto (pixel). Assi: [ax] verso l'alto della testa, [rx] verso destra; misure in larghezze di viso [w].
     * [left], [right] = mezza larghezza dell'ovale dai due lati; [top], [bottom] = quote lungo l'asse; [chin] = quota del mento.
     */
    class Shape(val ax: FloatArray, val rx: FloatArray, val w: Float, val cs: Float, val top: Float, val chin: Float,
                val left: Float, val right: Float, private val sweepLeft: Float, private val sweepRight: Float, val tightTop: Boolean,
                private val hands: List<FloatArray>) {
        private val bottom = chin - 0.06f * w
        private val c = (top + bottom) / 2; private val h = (top - bottom) / 2
        private val neckEnd = chin + 0.25f * w - NECK * w

        /** Quanto si è dentro la sagoma, in pixel (negativo fuori): ovale o collo. */
        fun depth(x: Float, y: Float): Float {
            val s = x * rx[0] + y * rx[1] - cs; val t = x * ax[0] + y * ax[1]
            val side = (if (s < 0) left else right) * w
            val e = ((abs(s) / side).pow(2.3f) + (abs(t - c) / h).pow(2.3f)).pow(1 / 2.3f)
            val oval = (1f - e) * min(side, h)
            val d = chin + 0.25f * w - t   // lungo il collo
            val neck = if (d <= 0f) -Float.MAX_VALUE else min(min(d, t - neckEnd), w * (0.36f - 0.05f * d / w) - abs(s))
            return max(oval, neck)
        }

        /**
         * Il ritaglio per il motore, in pixel (negativo fuori). Con i lati liberi anche le spalle, fino a [BUST] sotto il mento: con il
         * solo collo TripoSR fa spesso una maschera vuota. Dove la foto finisce o c'è una mano le spalle sarebbero tagliate dritte e
         * verrebbe una cartolina: lì solo il collo.
         */
        fun crop(x: Float, y: Float): Float {
            val d = depth(x, y)
            if (sweepLeft > 0f || sweepRight > 0f) return d
            val s = x * rx[0] + y * rx[1] - cs; val t = x * ax[0] + y * ax[1]
            return max(d, min(1.3f * w - abs(s), min(chin + 0.3f * w - t, t - chin + BUST * w)))
        }

        /** Dalla mano (ossa e avambraccio) alla distanza in pixel. */
        private fun hand(x: Float, y: Float): Float {
            var b = Float.MAX_VALUE
            for (p in hands) { val m = p.size / 3
                for (q in 0 until m) for (o in intArrayOf(q - 1, if (q in intArrayOf(5, 9, 13, 17)) 0 else q - 1)) if (o >= 0) b = min(b, seg(x, y, p[o * 3], p[o * 3 + 1], p[q * 3], p[q * 3 + 1]))
                // l'avambraccio: dal polso, opposto al medio
                b = min(b, seg(x, y, p[0], p[1], p[0] + (p[0] - p[27]) * 1.6f, p[1] + (p[1] - p[28]) * 1.6f)) }
            return b
        }

        /**
         * Quanto vale la testa in questo pixel: 1 nella sagoma e appena attorno; 1 anche sui resti della testa piatta (capelli fuori
         * dall'ovale, ma solo dai lati stretti, dal mento in su e non dove c'è la mano), così si tolgono; lungo il collo scende a 0.
         */
        fun weight(x: Float, y: Float): Float {
            val s = x * rx[0] + y * rx[1] - cs; val t = x * ax[0] + y * ax[1]
            val fade = ease((t - neckEnd) / (0.4f * w))
            if (depth(x, y) > -RIM * w) return fade
            val side = if (s < 0) left else right
            // dal lato dove finisce la foto fino al bordo; dove c'è una mano o un vicino solo un orlo
            val reach = if (s < 0) sweepLeft else sweepRight
            val swept = if (abs(s) < reach * w) ease((t - chin - 0.15f * w) / (0.25f * w)) else if (tightTop && t > top - 0.5f * w && abs(s) < (side + 0.12f) * w) 1f else 0f
            return if (swept <= 0f || hands.isEmpty()) swept else swept * ease((hand(x, y) - 0.17f * w) / (0.04f * w))
        }
    }

    private fun ease(x: Float): Float { val c = x.coerceIn(0f, 1f); return c * c * (3 - 2 * c) }

    private fun seg(x: Float, y: Float, ax: Float, ay: Float, bx: Float, by: Float): Float {
        val dx = bx - ax; val dy = by - ay; val t = (((x - ax) * dx + (y - ay) * dy) / max(1e-6f, dx * dx + dy * dy)).coerceIn(0f, 1f)
        return hypot(x - ax - dx * t, y - ay - dy * t)
    }

    /** Lunghezza del collo sotto il mento, in larghezze di viso. */
    private const val NECK = 0.5f
    private const val BUST = 1.4f
    /** mezza larghezza dell'ovale: stretta (foto che finisce, mano, vicino) o larga (valgono i capelli dello scontorno) */
    private const val TIGHT = 0.6f
    private const val WIDE = 1.0f

    /**
     * La sagoma dai punti del viso ([pts], 478 × (x, y, z) in pixel della foto [W]×[H]). [hands] = 21 punti per mano, [others] = gli
     * altri visi (stesso formato): da quel lato ci si stringe.
     */
    fun shape(pts: FloatArray, W: Int, H: Int, hands: List<FloatArray> = emptyList(), others: List<FloatArray> = emptyList()): Shape? {
        if (pts.size < 468 * 3) return null
        var ux = pts[30] - pts[456]; var uy = pts[31] - pts[457]   // dal mento (152) alla fronte (10)
        val l = hypot(ux, uy); if (l < 4f) return null
        ux /= l; uy /= l
        val ax = floatArrayOf(ux, uy); val rx = floatArrayOf(-uy, ux)
        var s0 = Float.MAX_VALUE; var s1 = -Float.MAX_VALUE; var t0 = Float.MAX_VALUE; var t1 = -Float.MAX_VALUE
        for (q in OVAL) { val s = pts[q * 3] * rx[0] + pts[q * 3 + 1] * rx[1]; val t = pts[q * 3] * ax[0] + pts[q * 3 + 1] * ax[1]
            s0 = min(s0, s); s1 = max(s1, s); t0 = min(t0, t); t1 = max(t1, t) }
        val w = s1 - s0; val cs = (s0 + s1) / 2
        fun at(s: Float, t: Float) = floatArrayOf((cs + s) * rx[0] + t * ax[0], (cs + s) * rx[1] + t * ax[1])
        fun inside(p: FloatArray) = p[0] >= 0.004f * W && p[0] <= W * 0.996f && p[1] >= 0.004f * H && p[1] <= H * 0.996f
        // 0 = libero, 1 = la foto finisce entro la larghezza piena, 2 = c'è una mano o un altro viso
        fun busy(side: Int): Int {
            for (p in hands + others) for (q in 0 until p.size / 3) {
                val s = p[q * 3] * rx[0] + p[q * 3 + 1] * rx[1] - cs; val t = p[q * 3] * ax[0] + p[q * 3 + 1] * ax[1]
                if (s * side in 0.3f * w..WIDE * w && t > t0 - 0.1f * w && t < t1 + 0.9f * w) return 2
            }
            for (t in floatArrayOf(t0 + 0.2f * w, (t0 + t1) / 2, t1)) if (!inside(at(side * WIDE * w, t))) return 1
            return 0
        }
        val tl = busy(-1); val tr = busy(1)
        // in alto: i capelli fino a 0,95 larghezze, ma la cima deve stare nella foto, così resta tonda
        var top = t1 + 0.95f * w; var tt = false
        while (top > t1 + 0.1f * w && !inside(at(0f, top))) { top -= 0.01f * w; tt = true }
        if (tt) top = min(top, t1 + 0.55f * w)
        fun half(b: Int) = if (b == 0) WIDE else TIGHT
        fun sweep(b: Int) = when (b) { 0 -> 0f; 1 -> 1.25f; else -> TIGHT + 0.12f }
        return Shape(ax, rx, w, cs, top, t0, half(tl), half(tr), sweep(tl), sweep(tr), tt, hands)
    }

    private val OVAL = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)

    /** Vista di una forma e corrispondenza dell'immagine preparata con la foto: x = ox + u·s, y = oy + v·s (pixel della foto). */
    class Frame(val view: ShapeGuide.View, val ox: Float, val oy: Float, val s: Float) {
        val dl = sqrt(view.dx * view.dx + view.dy * view.dy); val dx = view.dx / dl; val dy = view.dy / dl
        /** unità del volume per pixel della foto */
        val unit get() = view.unit / s
    }

    /** Una testa al suo posto nel volume intero: punto del volume → punto della testa, e quanto vale lì. */
    class Placement(val body: Frame, val head: Frame, val shape: Shape, val k: Float, val shift: Float) {
        /** (x, y, z) del volume → (x, y, z) della testa in [o]; torna il peso (0 = la testa qui non c'entra). */
        fun map(x: Float, y: Float, z: Float, o: FloatArray): Float {
            val px = body.ox + body.view.u(x, y) * body.s; val py = body.oy + body.view.v(z) * body.s
            val w = shape.weight(px, py)
            if (w <= 0f) return 0f
            val hv = head.view
            val h = ((px - head.ox) / head.s - hv.bu) / hv.au; val zz = ((py - head.oy) / head.s - hv.bv) / hv.av
            val d = (x * body.dx + y * body.dy - shift) / k
            o[0] = d * head.dx + h * hv.hx; o[1] = d * head.dy + h * hv.hy; o[2] = zz
            return w
        }
    }

    /**
     * Posa: la scala dai pixel, la profondità portando il davanti del viso della testa su quello del volume (mediana sui punti del
     * viso [pts], in pixel della foto). null se il viso non incontra le due forme.
     */
    fun place(body: Frame, field: FloatArray, n: Int, head: Frame, headField: FloatArray, nh: Int, thr: Float, r: Float, shape: Shape, pts: FloatArray): Placement? {
        val k = body.unit / head.unit
        val l = ArrayList<Float>(); val a1 = ArrayList<Float>(); val a2 = ArrayList<Float>()
        for (q in 0 until 468 step 3) {
            val a = front(body, field, n, thr, r, pts[q * 3], pts[q * 3 + 1]) ?: continue
            val b = front(head, headField, nh, thr, r, pts[q * 3], pts[q * 3 + 1]) ?: continue
            l.add(a - k * b); a1.add(b); a2.add(-pts[q * 3 + 2])
        }
        // viso all'incavo (di profilo, o ritagliato male, TripoSR a volte lo fa a rovescio) o piatto: meglio quello di prima
        if (l.size < 40 || corr(a1, a2) < MIN_RELIEF) return null
        l.sort(); return Placement(body, head, shape, k, l[l.size / 2])
    }

    /** Quanto il rilievo del viso generato segue quello dei punti di MediaPipe (correlazione), perché la testa si possa usare. */
    const val MIN_RELIEF = 0.6f

    private fun corr(a: List<Float>, b: List<Float>): Float {
        val ma = a.average(); val mb = b.average(); var x = 0.0; var y = 0.0; var z = 0.0
        for (i in a.indices) { val p = a[i] - ma; val q = b[i] - mb; x += p * q; y += p * p; z += q * q }
        return if (y <= 0 || z <= 0) 0f else (x / sqrt(y * z)).toFloat()
    }

    /**
     * La testa generata è spesso una buccia: vuota dentro, a volte con un buco sulla nuca. La testa deformabile la riempie stando appena
     * sotto la superficie, così capelli e forma restano quelli del motore; se il motore ha fatto solo la maschera, mette lei la nuca.
     * [pts] = punti del viso nell'immagine preparata della testa. Torna le celle aggiunte, 0 se non serve o non torna.
     */
    fun fill(tpl: HeadFit.Template, pts: FloatArray, field: FloatArray, n: Int, thr: Float, r: Float, view: ShapeGuide.View, mask: FloatArray,
             inPhoto: (Float, Float) -> Boolean): Int {
        val target = HeadFit.place(pts, view, field, n, thr, r) ?: return 0
        val f0 = HeadFit.fit(tpl, target) ?: return 0
        val fit = HeadFit.refineDense(tpl, f0, target) ?: f0
        if (fit.err > Thresholds.HEAD_FIT_MAX_ERROR || HeadFit.agreement(fit, view, mask) < Thresholds.HEAD_MIN_INSIDE) return 0
        val head = HeadFit.inside(fit, view, mask, inPhoto, ((target[33]?.get(2) ?: 0f) + (target[263]?.get(2) ?: 0f)) / 2)
        val k = HandParts.slope(field, n, thr, r)
        val g0 = HeadFit.guide(head, view, field, n, r, k, thr, mask, inPhoto = inPhoto)
        val g = if (g0.deep >= HeadFit.DEEP_ENOUGH) HeadFit.guide(head, view, field, n, r, k, thr, mask, 0.045f, inPhoto) else g0
        return HeadFit.apply(field, n, r, g, thr)
    }

    /** Il davanti del volume sul raggio di un pixel della foto. */
    private fun front(f: Frame, field: FloatArray, n: Int, thr: Float, r: Float, px: Float, py: Float): Float? {
        val v = f.view; val h = ((px - f.ox) / f.s - v.bu) / v.au; val z = ((py - f.oy) / f.s - v.bv) / v.av; val cell = 2f * r / (n - 1)
        var d = r * 1.3f
        while (d > -r * 1.3f) {
            val i = (d * f.dx + h * v.hx + r) / cell; val j = (d * f.dy + h * v.hy + r) / cell; val k = (z + r) / cell
            if (i in 0f..(n - 1f) && j in 0f..(n - 1f) && k in 0f..(n - 1f) && ShapeGuide.trilinear(field, n, i, j, k) > thr) return d
            d -= cell * 0.5f
        }
        return null
    }

    /**
     * Valore nel punto: la testa [headAt] dove pesa 1, il volume [orig] dove pesa 0. Le densità di TripoSR vanno da 0 a migliaia: si
     * mescolano dopo averle strette attorno alla soglia, se no nella sfumatura del collo vincerebbe sempre il pieno.
     */
    private fun mix(orig: Float, head: Float, w: Float, thr: Float): Float =
        if (w <= 0f) orig else if (w >= 1f) head else (1 - w) * orig.coerceIn(0f, 2 * thr) + w * head.coerceIn(0f, 2 * thr)

    /** Scrive la testa nel volume (sul posto). Torna le celle cambiate da vuoto a pieno o viceversa. */
    fun apply(field: FloatArray, n: Int, r: Float, thr: Float, p: Placement, headField: FloatArray, nh: Int): Int {
        val cell = 2f * r / (n - 1); val o = FloatArray(3); var c = 0
        val seam = ArrayList<Int>()
        for (kk in 0 until n) for (j in 0 until n) for (i in 0 until n) {
            val w = p.map(-r + i * cell, -r + j * cell, -r + kk * cell, o); if (w <= 0f) continue
            val q = i + n * (j + n * kk); val v = mix(field[q], sample(headField, nh, r, o), w, thr)
            if ((v > thr) != (field[q] > thr)) c++
            field[q] = v
            if (w < 1f && i in 1 until n - 1 && j in 1 until n - 1 && kk in 1 until n - 1) seam.add(q)
        }
        // la cucitura (collo, resti della testa piatta): le due forme non hanno la stessa profondità e resterebbe un gradino frastagliato
        val idx = seam.toIntArray(); val t = FloatArray(idx.size); val st = intArrayOf(1, -1, n, -n, n * n, -n * n)
        fun at(q: Int) = field[q].coerceIn(0f, 2 * thr)
        repeat(SOFTEN) {
            for (a in idx.indices) { var s = 2 * at(idx[a]); for (d in st) s += at(idx[a] + d); t[a] = s / 8 }
            for (a in idx.indices) field[idx[a]] = t[a]
        }
        return c
    }

    /** giri di lisciatura della cucitura */
    private const val SOFTEN = 8

    /**
     * Valori nei punti, per la rifinitura della superficie: la testa e il volume dove uno dei due vale da solo, [field] (già cucito) nella
     * cucitura. [orig] = il motore nei punti dati, [headAt] = la testa in punti suoi.
     */
    fun values(pts: FloatArray, orig: FloatArray, field: FloatArray, n: Int, r: Float, p: Placement, headAt: (FloatArray) -> FloatArray): FloatArray {
        val b = FloatArray(3)
        val inside = into(pts, p) { q, w -> if (w >= 1f) true else { b[0] = pts[q * 3]; b[1] = pts[q * 3 + 1]; b[2] = pts[q * 3 + 2]; orig[q] = sample(field, n, r, b); false } }
        if (inside.first.isNotEmpty()) { val v = headAt(inside.second); for ((c, q) in inside.first.withIndex()) orig[q] = v[c] }
        return orig
    }

    /** I punti che cadono nella testa e che [take] accetta (indice, peso), con le coordinate nella testa. */
    fun into(pts: FloatArray, p: Placement, take: (Int, Float) -> Boolean): Pair<IntArray, FloatArray> {
        val o = FloatArray(3); val id = ArrayList<Int>(); val l = ArrayList<Float>()
        for (q in 0 until pts.size / 3) {
            val w = p.map(pts[q * 3], pts[q * 3 + 1], pts[q * 3 + 2], o)
            if (w > 0f && take(q, w)) { id.add(q); l.add(o[0]); l.add(o[1]); l.add(o[2]) }
        }
        return id.toIntArray() to l.toFloatArray()
    }

    /** Vicino a una cella che [fill] ha riempito? Lì il motore direbbe «vuoto»: vale il volume riempito. */
    fun filledNear(filled: BooleanArray, n: Int, r: Float, x: Float, y: Float, z: Float): Boolean {
        val s = (n - 1) / (2f * r); val i = ((x + r) * s).toInt(); val j = ((y + r) * s).toInt(); val k = ((z + r) * s).toInt()
        if (i !in 0 until n - 1 || j !in 0 until n - 1 || k !in 0 until n - 1) return false
        for (c in 0..1) for (b in 0..1) for (a in 0..1) if (filled[i + a + n * (j + b + n * (k + c))]) return true
        return false
    }

    /** Il volume della testa in un punto, 0 (vuoto) fuori dal cubo. */
    fun sample(g: FloatArray, n: Int, r: Float, o: FloatArray): Float {
        val s = (n - 1) / (2f * r); val x = (o[0] + r) * s; val y = (o[1] + r) * s; val z = (o[2] + r) * s
        return if (x < 0f || y < 0f || z < 0f || x > n - 1f || y > n - 1f || z > n - 1f) 0f else ShapeGuide.trilinear(g, n, x, y, z)
    }
}
