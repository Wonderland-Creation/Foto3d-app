package it.nik.foto3d.engine

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Prepara la guida della forma sul telefono: profondità della foto intera, viso e mani ad alta risoluzione con i
 * loro punti 3D, dita separate dove la foto mostra lo spazio fra loro. Il calcolo vero è in ShapeGuide.
 */
object GuideRunner {
    class Opts(val depth: Boolean, val face: Boolean, val hands: Boolean, val wDepth: Float,
               val wFace: Float = 0.9f, val wHand: Float = 0.75f, val head: Boolean = false)

    /**
     * Il volume è già deformato sul posto. source = punti → punti del volume originale (per la rifinitura), o null se
     * non è cambiato niente. hands = punti delle mani nell'immagine preparata della foto principale (u, v, z) per
     * ricostruirle (HandParts). stats = numeri per il rapporto.
     */
    class Out(val source: ((FloatArray) -> FloatArray)?, val notes: List<String>, val stats: Map<String, Any>,
              val hands: List<FloatArray>, val faces: List<FloatArray> = emptyList())

    /**
     * Foto principale: davanti, viso, mani, retro dalla libreria. Poi ogni altra foto allineata (di lato, di
     * schiena) corregge il lato che vede con la sua profondità: una foto di schiena vale più della libreria, che
     * allora pesa meno.
     */
    fun run(field: FloatArray, n: Int, thr: Float, r: Float, fits: List<PhotoColor.MainFit>, depth: DepthEngine?,
            lm: Landmarks?, opts: Opts, lib0: ShapeGuide.LibGuide?, show: (String) -> Unit): Out {
        val mf = fits.first()
        val notes = ArrayList<String>(); val stats = LinkedHashMap<String, Any>()
        stats["foto_allineate"] = fits.size; stats["allineamento_principale"] = mf.iou
        // c'è una foto di schiena (direzione opposta, ben allineata)? allora il retro lo dà lei
        val others = if (depth != null && depth.ready && opts.depth) fits.drop(1).filter { it.iou >= Thresholds.EXTRA_VIEW_MIN_IOU } else emptyList()
        val hasBack = others.any { it.view.dx * mf.view.dx + it.view.dy * mf.view.dy < -0.5f }
        val lib = lib0?.let { if (hasBack) ShapeGuide.LibGuide(it.mesh, it.weight * 0.3f, it.symmetricLR, it.name) else it }
        val main = runMain(field, n, thr, r, mf, depth, lm, opts, lib, show)
        notes.addAll(main.notes); main.stats.forEach { (k, v) -> stats[k] = v }
        val warps = ArrayList<ShapeGuide.Warp>()
        main.warp?.let { it.applyInPlace(field, n, r); warps.add(it) }
        // altre foto: stessa correzione, dal loro punto di vista (il loro «davanti» è il nostro lato o retro)
        others.forEachIndexed { k, of ->
            runCatching {
                val dot = of.view.dx * mf.view.dx + of.view.dy * mf.view.dy
                val side = when { dot < -0.5f -> "di schiena"; dot < 0.5f -> "di lato"; else -> "quasi di fronte" }
                show("Profondità della foto ${k + 2} ($side)…")
                val prep = of.photo.prep; val size = prep.size
                val ras = ShapeGuide.Raster(size, max(1, 512 / size))
                val m = depth!!.estimate(listOf(prep.preview))[0]
                val est = FloatArray(ras.n * ras.n) { q -> m.at(ras.u(q % ras.n) / size, ras.v(q / ras.n) / size) }
                val res = ShapeGuide.build(field, n, thr, r, of.view, prep.mask, ras, est, opts.wDepth, emptyList(), null)
                res.warp?.let { it.applyInPlace(field, n, r); warps.add(it) }
                notes.add("Foto ${k + 2} ($side): " + (res.notes.firstOrNull { it.startsWith("Davanti") }?.replace("Davanti corretto", "lato corretto")
                    ?: res.notes.firstOrNull() ?: "nessuna correzione."))
                stats["foto_${k + 2}"] = mapOf("vista" to side, "allineamento" to of.iou) + res.stats
            }.onFailure { notes.add("Foto ${k + 2}: profondità non usata (${it.message}).") }
        }
        if (hasBack && lib0 != null) notes.add("C'è una foto di schiena: il retro dalla libreria pesa meno (×0,3).")
        // il volume finale nel punto p = volume originale nel punto source1(source2(…(p))), deformazioni in ordine inverso
        val src: ((FloatArray) -> FloatArray)? = if (warps.isEmpty()) null else { pts ->
            var q = pts; for (w in warps.asReversed()) q = w.source(q); q
        }
        return Out(src, notes, stats, main.hands, main.faces)
    }

    /**
     * Rifà i punti (viso o mano) su un ritaglio quadrato ingrandito a «out» px preso dalla foto a piena risoluzione,
     * e li riporta nelle coordinate della foto base. Tiene i nuovi solo se sono lo stesso viso/mano (centro e misura
     * coerenti con i vecchi), altrimenti torna i vecchi (stessa istanza).
     */
    private fun refinePoints(p: FloatArray, grow: Float, out: Int, ph: PhotoColor.Photo, detect: (Bitmap) -> List<FloatArray>): FloatArray {
        val b = Landmarks.box(p, grow)
        val cx = (b[0] + b[2]) / 2; val cy = (b[1] + b[3]) / 2
        val side = max(b[2] - b[0], b[3] - b[1])
        // utile solo se il ritaglio ingrandisce davvero (il viso nella foto base è più piccolo del ritaglio)
        if (side >= out || side < 8f) return p
        val x0 = cx - side / 2; val y0 = cy - side / 2
        val px = IntArray(out * out)
        for (j in 0 until out) for (i in 0 until out) {
            // campionamento bilineare dalla foto a piena risoluzione
            val fx = ((x0 + (i + 0.5f) * side / out) * ph.scale - 0.5f); val fy = ((y0 + (j + 0.5f) * side / out) * ph.scale - 0.5f)
            val xi = fx.toInt(); val yi = fy.toInt()
            if (xi < 0 || yi < 0 || xi >= ph.w - 1 || yi >= ph.h - 1) { px[j * out + i] = -0x7f7f80; continue }
            val tx = fx - xi; val ty = fy - yi
            val c00 = ph.px[yi * ph.w + xi]; val c10 = ph.px[yi * ph.w + xi + 1]; val c01 = ph.px[(yi + 1) * ph.w + xi]; val c11 = ph.px[(yi + 1) * ph.w + xi + 1]
            var o = 0xFF shl 24
            for (sh in intArrayOf(16, 8, 0)) {
                val v = ((c00 shr sh) and 255) * (1 - tx) * (1 - ty) + ((c10 shr sh) and 255) * tx * (1 - ty) +
                    ((c01 shr sh) and 255) * (1 - tx) * ty + ((c11 shr sh) and 255) * tx * ty
                o = o or (v.toInt().coerceIn(0, 255) shl sh)
            }
            px[j * out + i] = o
        }
        val crop = Bitmap.createBitmap(px, out, out, Bitmap.Config.ARGB_8888)
        val found = runCatching { detect(crop) }.getOrDefault(emptyList())
        crop.recycle()
        val q = found.firstOrNull() ?: return p
        if (q.size != p.size) return p
        val k = side / out
        val r = FloatArray(q.size) { i -> when (i % 3) { 0 -> x0 + q[i] * k; 1 -> y0 + q[i] * k; else -> q[i] * k } }
        // stesso soggetto? centro entro un quarto della misura, misura fra 0,7 e 1,4 volte
        val ob = Landmarks.box(p, 1f); val nb = Landmarks.box(r, 1f)
        val os = max(ob[2] - ob[0], ob[3] - ob[1]); val ns = max(nb[2] - nb[0], nb[3] - nb[1])
        val dc = kotlin.math.hypot((ob[0] + ob[2]) / 2 - (nb[0] + nb[2]) / 2, (ob[1] + ob[3]) / 2 - (nb[1] + nb[3]) / 2)
        return if (os > 0 && ns / os in 0.7f..1.4f && dc < os * 0.25f) r else p
    }

    private class MainOut(val warp: ShapeGuide.Warp?, val notes: List<String>, val stats: Map<String, Any>, val hands: List<FloatArray>,
                          val faces: List<FloatArray>)

    private fun runMain(field: FloatArray, n: Int, thr: Float, r: Float, mf: PhotoColor.MainFit, depth: DepthEngine?,
                        lm: Landmarks?, opts: Opts, lib: ShapeGuide.LibGuide?, show: (String) -> Unit): MainOut {
        val ph = mf.photo; val prep = ph.prep; val size = prep.size
        val sub = max(1, 1024 / size)
        val ras = ShapeGuide.Raster(size, sub); val N = ras.n
        val notes = ArrayList<String>()
        val photoW = (ph.w / ph.scale).roundToInt(); val photoH = (ph.h / ph.scale).roundToInt()

        // punti di viso e mani sulla foto (coordinate della foto «base», quella dello scontorno)
        var faces: List<FloatArray> = emptyList(); var hands: List<FloatArray> = emptyList()
        if (lm != null && (opts.face || opts.hands || opts.head)) runCatching {
            show("Cerco viso e mani nella foto…")
            val hi = Bitmap.createBitmap(ph.px, ph.w, ph.h, Bitmap.Config.ARGB_8888)
            val base = Bitmap.createScaledBitmap(hi, photoW, photoH, true)
            if (opts.face || opts.head) faces = lm.faces(base, 4)  // famiglie: anche il terzo viso (il neonato)
            if (opts.hands) hands = lm.hands(base)
            // seconda passata: in una foto a figura intera il viso è piccolo (poche decine di pixel) e i punti sono
            // approssimativi. Si rifanno su un ritaglio ingrandito preso dalla foto a piena risoluzione.
            if (faces.isNotEmpty() || hands.isNotEmpty()) {
                show("Punti di viso e mani: seconda passata ad alta risoluzione…")
                var better = 0
                faces = faces.map { p -> refinePoints(p, 1.7f, 768, ph, { b -> lm.faces(b, 1) }).also { if (it !== p) better++ } }
                hands = hands.map { p -> refinePoints(p, 1.9f, 512, ph, { b -> lm.hands(b, 1) }).also { if (it !== p) better++ } }
                if (better > 0) notes.add("Viso/mani: punti ricalcolati su ritaglio ad alta risoluzione ($better).")
            }
            hi.recycle(); base.recycle()
        }.onFailure { notes.add("Punti di viso e mani non disponibili: ${it.message}") }

        // ritaglio quadrato dalla foto ad alta risoluzione attorno a un riquadro (coordinate della foto base)
        fun square(b: FloatArray): FloatArray {
            val cx = (b[0] + b[2]) / 2; val cy = (b[1] + b[3]) / 2; val s = max(b[2] - b[0], b[3] - b[1]).coerceAtLeast(16f)
            return floatArrayOf(cx - s / 2, cy - s / 2, s)
        }
        fun crop(sq: FloatArray, out: Int): Bitmap {
            val px = IntArray(out * out)
            for (j in 0 until out) for (i in 0 until out) {
                val x = ((sq[0] + (i + 0.5f) * sq[2] / out) * ph.scale).toInt(); val y = ((sq[1] + (j + 0.5f) * sq[2] / out) * ph.scale).toInt()
                px[j * out + i] = if (x in 0 until ph.w && y in 0 until ph.h) ph.px[y * ph.w + x] else -0x7f7f80
            }
            return Bitmap.createBitmap(px, out, out, Bitmap.Config.ARGB_8888)
        }

        var est: FloatArray? = null
        val regions = ArrayList<ShapeGuide.Region>()
        if (opts.depth && depth != null && depth.ready) runCatching {
            show("Profondità dalla foto (Depth Anything)…")
            data class Zone(val name: String, val pts: FloatArray, val sq: FloatArray, val weight: Float)
            val zones = ArrayList<Zone>()
            if (opts.face) faces.forEachIndexed { k, p -> zones.add(Zone(if (faces.size > 1) "viso ${k + 1}" else "viso", p, square(Landmarks.box(p, 1.35f)), opts.wFace)) }
            hands.forEachIndexed { k, p -> zones.add(Zone(if (hands.size > 1) "mano ${k + 1}" else "mano", p, square(Landmarks.box(p, 1.5f)), opts.wHand)) }
            val imgs = ArrayList<Bitmap>()
            imgs.add(prep.preview)
            zones.forEach { imgs.add(crop(it.sq, depth.side)) }
            val maps = depth.estimate(imgs)
            est = FloatArray(N * N) { q -> maps[0].at(ras.u(q % N) / size, ras.v(q / N) / size) }
            zones.forEachIndexed { k, z ->
                val m = maps[k + 1]
                val e = FloatArray(N * N) { q ->
                    val x = prep.toPhotoX(ras.u(q % N)); val y = prep.toPhotoY(ras.v(q / N))
                    m.at((x - z.sq[0]) / z.sq[2], (y - z.sq[1]) / z.sq[2])
                }
                val bp = Landmarks.box(z.pts, if (z.name.startsWith("viso")) 1.2f else 1.3f)
                val box = floatArrayOf(prep.toPrepU(bp[0]), prep.toPrepV(bp[1]), prep.toPrepU(bp[2]), prep.toPrepV(bp[3]))
                // punti 3D in unità del volume: z dei punti (pixel della foto, piccolo = vicino) → profondità (grande = vicino)
                val k3 = z.pts.size / 3
                val anchors = FloatArray(k3 * 3)
                for (p in 0 until k3) {
                    anchors[p * 3] = prep.toPrepU(z.pts[p * 3]); anchors[p * 3 + 1] = prep.toPrepV(z.pts[p * 3 + 1])
                    anchors[p * 3 + 2] = -z.pts[p * 3 + 2] * size / prep.side * mf.view.unit
                }
                regions.add(ShapeGuide.Region(z.name, box, e, z.weight, anchors))
            }
        }.onFailure { notes.add("Profondità dalla foto saltata: ${it.message}") }

        // dita separate: dove la foto fine mostra lo spazio fra le dita, il volume si toglie
        if (hands.isNotEmpty() && mf.iou >= Thresholds.HAND_MIN_INSIDE) runCatching {
            val fg = prep.fg
            for (p in hands) {
                val b = Landmarks.box(p, 1.25f)
                val x0 = b[0].toInt().coerceIn(0, fg.width - 1); val y0 = b[1].toInt().coerceIn(0, fg.height - 1)
                val x1 = b[2].toInt().coerceIn(x0 + 1, fg.width); val y1 = b[3].toInt().coerceIn(y0 + 1, fg.height)
                val bw = x1 - x0; val bh = y1 - y0
                val a = IntArray(bw * bh); fg.getPixels(a, 0, bw, x0, y0, bw, bh)
                val box = floatArrayOf(prep.toPrepU(x0.toFloat()), prep.toPrepV(y0.toFloat()), prep.toPrepU(x1.toFloat()), prep.toPrepV(y1.toFloat()))
                val removed = ShapeGuide.carveRegion(field, n, thr, r, mf.view, box) { u, v ->
                    val x = prep.toPhotoX(u).toInt() - x0; val y = prep.toPhotoY(v).toInt() - y0
                    var any = false
                    for (dy in -1..1) for (dx in -1..1) {
                        val xx = x + dx; val yy = y + dy
                        if (xx in 0 until bw && yy in 0 until bh && (a[yy * bw + xx] ushr 24) > 76) any = true
                    }
                    any
                }
                if (removed > 0) notes.add("Mano: separate le dita (tolte $removed celle fra le dita).")
            }
        }

        // mani nell'immagine preparata (u, v, z in pixel dell'immagine preparata) per ricostruirle dopo
        fun toPrep(p: FloatArray) = FloatArray(p.size) { k -> when (k % 3) { 0 -> prep.toPrepU(p[k]); 1 -> prep.toPrepV(p[k]); else -> p[k] * size / prep.side } }
        val handsPrep = hands.map { toPrep(it) }
        val facesPrep = faces.map { toPrep(it) }
        val st = LinkedHashMap<String, Any>()
        st["visi"] = faces.size; st["mani"] = hands.size
        if (est == null && lib == null) return MainOut(null, notes, st, handsPrep, facesPrep)
        show("Guida della forma…")
        val res = ShapeGuide.build(field, n, thr, r, mf.view, prep.mask, ras, est, if (opts.depth) opts.wDepth else 0f, regions, lib)
        res.stats.forEach { (k, v) -> st[k] = v }
        return MainOut(res.warp, notes + res.notes, st, handsPrep, facesPrep)
    }
}
