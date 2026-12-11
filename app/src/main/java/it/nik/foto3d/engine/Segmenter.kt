package it.nik.foto3d.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Paint
import android.net.Uri
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import java.io.File
import java.util.concurrent.TimeUnit
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * Scontorno del soggetto (ML Kit, on-device) + stesso pre-processing di TripoSR:
 * ritaglio sul soggetto, quadrato con soggetto all'85%, sfondo grigio 0.5, 512×512.
 */
object Segmenter {
    private val client by lazy {
        SubjectSegmentation.getClient(SubjectSegmenterOptions.Builder().enableForegroundBitmap().build())
    }

    fun decode(ctx: Context, uri: Uri, maxSide: Int): Bitmap {
        val src = ImageDecoder.createSource(ctx.contentResolver, uri)
        return decode(src, maxSide)
    }

    fun decode(file: File, maxSide: Int): Bitmap = decode(ImageDecoder.createSource(file), maxSide)

    private fun decode(src: ImageDecoder.Source, maxSide: Int): Bitmap =
        ImageDecoder.decodeBitmap(src) { dec, info, _ ->
            val s = info.size
            val k = maxSide.toFloat() / max(s.width, s.height)
            if (k < 1f) dec.setTargetSize((s.width * k).toInt(), (s.height * k).toInt())
            dec.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            dec.isMutableRequired = true
        }

    // ------------------------------------------------ leva sfondo / rileva soggetti (scheda Immagini)
    // Nota: il client ML Kit «più soggetti» va in crash nativo su alcuni telefoni (Xiaomi, HyperOS 3).
    // Si usa solo il client «primo piano» (lo stesso del 3D, collaudato) e i soggetti si separano qui:
    // ogni zona di primo piano non collegata alle altre è un soggetto.

    class Subject(val bitmap: Bitmap, val x: Int, val y: Int) {
        val thumb: Bitmap by lazy {
            val k = 160f / max(bitmap.width, bitmap.height)
            Bitmap.createScaledBitmap(bitmap, max(1, (bitmap.width * k).toInt()), max(1, (bitmap.height * k).toInt()), true)
        }
    }

    class Subjects(val all: Bitmap?, val subjects: List<Subject>)

    /**
     * Tutti i soggetti in primo piano (ritagliati) + i singoli soggetti. Da chiamare fuori dal main thread.
     * faces = visi trovati nella foto (cx, cy, lato in pixel della foto): le persone che si toccano (abbracciate,
     * un bimbo in braccio) sono una sola zona di primo piano, e con i visi si separano una per una.
     */
    fun subjects(photo: Bitmap, faces: List<FloatArray> = emptyList()): Subjects {
        // dimensioni pari: alcuni driver GPU leggono oltre la riga con larghezze dispari
        val src = if (photo.width % 2 == 0 && photo.height % 2 == 0 && photo.config == Bitmap.Config.ARGB_8888) photo
            else Bitmap.createScaledBitmap(photo, photo.width / 2 * 2, photo.height / 2 * 2, true).copy(Bitmap.Config.ARGB_8888, false)
        var last: Exception? = null
        var fg: Bitmap? = null
        // con lo scontorno offline installato non si aspetta un minuto il modulo di ML Kit: due tentativi e poi lui
        val tries = if (OfflineSegmenter.available) 2 else 12
        for (attempt in 0 until tries) {  // al primo uso il modulo può essere ancora in download
            try {
                fg = Tasks.await(client.process(InputImage.fromBitmap(src, 0)), 30, TimeUnit.SECONDS).foregroundBitmap
                break
            } catch (e: Exception) { last = e; if (attempt < tries - 1) Thread.sleep(if (tries == 2) 1500 else 5000) }
        }
        if (fg == null) fg = runCatching { OfflineSegmenter.foreground(src) }.getOrNull()
        val f = fg ?: throw last ?: IllegalStateException("scontorno fallito")
        val sx = f.width.toFloat() / photo.width; val sy = f.height.toFloat() / photo.height
        return Subjects(trim(f), split(f, faces.map { floatArrayOf(it[0] * sx, it[1] * sy, it[2] * sx) }))
    }

    /**
     * Pixel di una zona divisi fra i visi che contiene: ognuno va al viso più vicino, con la distanza misurata in
     * «lati del viso» (un viso piccolo, il neonato, si prende meno spazio) e in verticale contata a metà (il corpo
     * sta sotto il viso). Torna, per ogni pixel della griglia, l'indice del viso (−1 = fuori).
     */
    internal fun assignToFaces(on: BooleanArray, lab: IntArray, id: Int, gw: Int, gh: Int, fc: List<FloatArray>): IntArray {
        val own = IntArray(gw * gh) { -1 }
        for (q in 0 until gw * gh) {
            if (lab[q] != id) continue
            val x = (q % gw).toFloat(); val y = (q / gw).toFloat()
            var best = -1; var bd = Float.MAX_VALUE
            for ((i, c) in fc.withIndex()) {
                val dx = (x - c[0]) / c[2]
                // sopra il viso pesa pieno (capelli, non il vicino), sotto a metà
                val dy = (y - c[1]) / c[2] * (if (y > c[1]) 0.5f else 1f)
                val d = dx * dx + dy * dy
                if (d < bd) { bd = d; best = i }
            }
            own[q] = best
        }
        // per ogni viso resta solo il pezzo collegato al viso (niente briciole staccate)
        val keep = IntArray(gw * gh) { -1 }
        val stack = IntArray(gw * gh)
        for ((i, c) in fc.withIndex()) {
            var st = (c[1].toInt().coerceIn(0, gh - 1)) * gw + c[0].toInt().coerceIn(0, gw - 1)
            if (own[st] != i) {
                // centro del viso fuori dalla maschera: il pixel suo più vicino
                var bd = Int.MAX_VALUE
                for (q in own.indices) if (own[q] == i) {
                    val d = (q % gw - c[0].toInt()).let { it * it } + (q / gw - c[1].toInt()).let { it * it }
                    if (d < bd) { bd = d; st = q }
                }
                if (own[st] != i) continue
            }
            var sp = 0; stack[sp++] = st; keep[st] = i
            while (sp > 0) {
                val q = stack[--sp]; val x = q % gw; val y = q / gw
                if (x > 0 && own[q - 1] == i && keep[q - 1] < 0) { keep[q - 1] = i; stack[sp++] = q - 1 }
                if (x < gw - 1 && own[q + 1] == i && keep[q + 1] < 0) { keep[q + 1] = i; stack[sp++] = q + 1 }
                if (y > 0 && own[q - gw] == i && keep[q - gw] < 0) { keep[q - gw] = i; stack[sp++] = q - gw }
                if (y < gh - 1 && own[q + gw] == i && keep[q + gw] < 0) { keep[q + gw] = i; stack[sp++] = q + gw }
            }
        }
        return keep
    }

    /** Separa il primo piano in soggetti: componenti collegate della maschera (su una griglia ridotta), poi una persona per viso. */
    private fun split(fg: Bitmap, faces: List<FloatArray> = emptyList()): List<Subject> {
        val w = fg.width; val h = fg.height
        val k = max(1, max(w, h) / 384)
        val gw = w / k; val gh = h / k
        val px = IntArray(w * h); fg.getPixels(px, 0, w, 0, 0, w, h)
        val on = BooleanArray(gw * gh) { i -> (px[(i / gw) * k * w + (i % gw) * k] ushr 24) > 100 }
        val lab = IntArray(gw * gh) { -1 }
        val boxes = ArrayList<IntArray>()  // x0, y0, x1, y1, area (griglia ridotta)
        val stack = IntArray(gw * gh)
        for (st in 0 until gw * gh) {
            if (!on[st] || lab[st] >= 0) continue
            val id = boxes.size; val bx = intArrayOf(gw, gh, -1, -1, 0)
            var sp = 0; stack[sp++] = st; lab[st] = id
            while (sp > 0) {
                val q = stack[--sp]; val x = q % gw; val y = q / gw
                bx[0] = min(bx[0], x); bx[1] = min(bx[1], y); bx[2] = max(bx[2], x); bx[3] = max(bx[3], y); bx[4]++
                if (x > 0 && on[q - 1] && lab[q - 1] < 0) { lab[q - 1] = id; stack[sp++] = q - 1 }
                if (x < gw - 1 && on[q + 1] && lab[q + 1] < 0) { lab[q + 1] = id; stack[sp++] = q + 1 }
                if (y > 0 && on[q - gw] && lab[q - gw] < 0) { lab[q - gw] = id; stack[sp++] = q - gw }
                if (y < gh - 1 && on[q + gw] && lab[q + gw] < 0) { lab[q + gw] = id; stack[sp++] = q + gw }
            }
            boxes.add(bx)
        }
        val total = boxes.sumOf { it[4] }.coerceAtLeast(1)
        val out = ArrayList<Subject>()
        // visi sulla griglia ridotta, ognuno nella zona che lo contiene (o la più vicina entro mezzo viso)
        val fcAll = faces.map { floatArrayOf(it[0] / k, it[1] / k, (it[2] / k).coerceAtLeast(2f)) }
        fun zoneOf(c: FloatArray): Int {
            val cx = c[0].toInt().coerceIn(0, gw - 1); val cy = c[1].toInt().coerceIn(0, gh - 1)
            if (lab[cy * gw + cx] >= 0) return lab[cy * gw + cx]
            val rr = (c[2] / 2).toInt().coerceAtLeast(1)
            for (d in 1..rr) for (yy in cy - d..cy + d) for (xx in cx - d..cx + d)
                if (xx in 0 until gw && yy in 0 until gh && lab[yy * gw + xx] >= 0) return lab[yy * gw + xx]
            return -1
        }
        val facesIn = HashMap<Int, MutableList<FloatArray>>()
        for (c in fcAll) { val z = zoneOf(c); if (z >= 0) facesIn.getOrPut(z) { ArrayList() }.add(c) }
        for ((id, bx) in boxes.withIndex()) {
            if (bx[4] < total * 0.03f) continue  // briciole
            val fc = facesIn[id]
            if (fc != null && fc.size >= 2) {
                val keep = assignToFaces(on, lab, id, gw, gh, fc)
                for (i in fc.indices) {
                    var gx0 = gw; var gy0 = gh; var gx1 = -1; var gy1 = -1; var cnt = 0
                    for (q in keep.indices) if (keep[q] == i) {
                        val x = q % gw; val y = q / gw; cnt++
                        gx0 = min(gx0, x); gy0 = min(gy0, y); gx1 = max(gx1, x); gy1 = max(gy1, y)
                    }
                    if (cnt < total * 0.01f) continue
                    val x0 = gx0 * k; val y0 = gy0 * k
                    val x1 = min(w, (gx1 + 1) * k); val y1 = min(h, (gy1 + 1) * k)
                    val cw = x1 - x0; val ch = y1 - y0
                    if (cw < 4 || ch < 4) continue
                    val cp = IntArray(cw * ch)
                    for (y in 0 until ch) for (x in 0 until cw) {
                        val gx = min(gw - 1, (x0 + x) / k); val gy = min(gh - 1, (y0 + y) / k)
                        cp[y * cw + x] = if (keep[gy * gw + gx] == i) px[(y0 + y) * w + x0 + x] else 0
                    }
                    out.add(Subject(Bitmap.createBitmap(cp, cw, ch, Bitmap.Config.ARGB_8888), x0, y0))
                }
                continue
            }
            val x0 = bx[0] * k; val y0 = bx[1] * k
            val x1 = min(w, (bx[2] + 1) * k); val y1 = min(h, (bx[3] + 1) * k)
            val cw = x1 - x0; val ch = y1 - y0
            if (cw < 4 || ch < 4) continue
            val cp = IntArray(cw * ch)
            for (y in 0 until ch) for (x in 0 until cw) {
                val gx = min(gw - 1, (x0 + x) / k); val gy = min(gh - 1, (y0 + y) / k)
                // solo i pixel di questo soggetto (gli altri soggetti nel riquadro diventano trasparenti)
                cp[y * cw + x] = if (lab[gy * gw + gx] == id || !on[gy * gw + gx]) px[(y0 + y) * w + x0 + x] else 0
            }
            out.add(Subject(Bitmap.createBitmap(cp, cw, ch, Bitmap.Config.ARGB_8888), x0, y0))
        }
        return out.sortedByDescending { it.bitmap.width * it.bitmap.height }
    }

    /** Ritaglia sui pixel non trasparenti, con un piccolo margine. */
    fun trim(b: Bitmap, margin: Float = 0.04f): Bitmap {
        val w = b.width; val h = b.height
        val px = IntArray(w * h); b.getPixels(px, 0, w, 0, 0, w, h)
        var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
        for (y in 0 until h) for (x in 0 until w) if ((px[y * w + x] ushr 24) > 8) {
            if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
        }
        if (x1 < 0) return b
        val m = (max(x1 - x0, y1 - y0) * margin).toInt()
        x0 = maxOf(0, x0 - m); y0 = maxOf(0, y0 - m); x1 = minOf(w - 1, x1 + m); y1 = minOf(h - 1, y1 + m)
        return Bitmap.createBitmap(b, x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    }

    /** Soggetto su sfondo pieno (bianco, grigio) o trasparente, con un margine attorno. */
    fun compose(subject: Bitmap, bg: String): Bitmap {
        val s = trim(subject)
        val pad = (max(s.width, s.height) * 0.08f).toInt()
        val out = Bitmap.createBitmap(s.width + pad * 2, s.height + pad * 2, Bitmap.Config.ARGB_8888)
        Canvas(out).apply {
            when (bg) { "bianco" -> drawColor(Color.WHITE); "grigio" -> drawColor(Color.rgb(128, 128, 128)) }
            drawBitmap(s, pad.toFloat(), pad.toFloat(), Paint(Paint.FILTER_BITMAP_FLAG))
        }
        return out
    }

    /**
     * Immagine pronta per TripoSR + quanto serve per ritrovare i punti nella foto originale:
     * pixel (u, v) dell'immagine 512 → foto: x = x0 + u·side/size − padX, y = y0 + v·side/size − padY.
     * fg = soggetto ritagliato con trasparenza, nelle coordinate della foto. mask = alpha 0..1 a size×size.
     */
    class Prepared(
        val input: FloatArray, val preview: Bitmap, val segmented: Boolean,
        val fg: Bitmap, val x0: Int, val y0: Int, val cw: Int, val ch: Int, val side: Int, val size: Int, val mask: FloatArray,
        /** perché lo scontorno non è riuscito (vuoto se è riuscito) */
        val reason: String = "",
        /** lato lungo del riquadro col metodo vecchio (alpha > 0), solo per confronto nella diagnosi */
        val oldSide: Int = 0,
        /** cosa ha fatto la pre-elaborazione (buchi chiusi, bordi, luce), per la diagnosi */
        val enhance: String = "",
    ) {
        fun toPhotoX(u: Float) = x0 + u * side / size - (side - cw) / 2f
        fun toPhotoY(v: Float) = y0 + v * side / size - (side - ch) / 2f
        fun toPrepU(x: Float) = (x - x0 + (side - cw) / 2f) * size / side
        fun toPrepV(y: Float) = (y - y0 + (side - ch) / 2f) * size / side
    }

    /** Da chiamare fuori dal main thread. */
    fun prepare(photo: Bitmap, size: Int, fgRatio: Float, bg: Int = 128): Prepared {
        var segmented = true
        var reason = ""
        var offlineUsed = false
        val fg: Bitmap = try {
            var last: Exception? = null
            var result: Bitmap? = null
            // con lo scontorno offline installato non si aspetta un minuto il modulo di ML Kit: due tentativi e poi lui
            val tries = if (OfflineSegmenter.available) 2 else 12
            for (attempt in 0 until tries) { // al primo uso il modulo può essere ancora in download
                try {
                    val even = if (photo.width % 2 == 0 && photo.height % 2 == 0) photo
                        else Bitmap.createScaledBitmap(photo, photo.width / 2 * 2, photo.height / 2 * 2, true)
                    result = Tasks.await(client.process(InputImage.fromBitmap(even, 0)), 30, TimeUnit.SECONDS).foregroundBitmap
                    break
                } catch (e: Exception) { last = e; if (attempt < tries - 1) Thread.sleep(if (tries == 2) 1500 else 5000) }
            }
            result ?: run {
                val off = runCatching { OfflineSegmenter.foreground(photo) }.getOrNull()
                if (off != null) { offlineUsed = true; reason = "ML Kit non disponibile (${last?.javaClass?.simpleName}): scontorno offline ISNet" }
                off
            } ?: throw last ?: IllegalStateException("scontorno fallito")
        } catch (e: Exception) {
            segmented = false
            reason = "ML Kit: ${e.javaClass.simpleName}: ${e.message}"
            photo.copy(Bitmap.Config.ARGB_8888, false)
        }
        var p = fromForeground(fg, size, fgRatio, bg, if (segmented) photo else null)
        // ML Kit ha risposto ma non ha trovato il soggetto (maschera vuota): seconda opinione dallo scontorno offline
        if (segmented && !p.segmented && !offlineUsed) runCatching { OfflineSegmenter.foreground(photo) }.getOrNull()?.let { off ->
            val p2 = fromForeground(off, size, fgRatio, bg, photo)
            if (p2.segmented) { p = p2; offlineUsed = true; reason = "ML Kit non ha trovato il soggetto: scontorno offline ISNet" }
        }
        // con lo scontorno offline riuscito il motivo resta solo come nota (la diagnosi lo mostra), non come errore
        val ok = segmented && p.segmented
        return Prepared(p.input, p.preview, ok, p.fg, p.x0, p.y0, p.cw, p.ch, p.side, p.size, p.mask,
            if (ok && !offlineUsed) "" else reason.ifEmpty { p.reason }, p.oldSide,
            if (offlineUsed) listOf("scontorno offline (ISNet)", p.enhance).filter { it.isNotEmpty() }.joinToString(" · ") else p.enhance)
    }

    /** Come prepare, ma da un soggetto già ritagliato (trasparente attorno): nessuno scontorno in più. */
    fun fromForeground(fgIn: Bitmap, size: Int, fgRatio: Float, bgGray: Int = 128, photo: Bitmap? = null): Prepared {
        var segmented = true
        // maschera pulita: il riquadro si calcola sul soggetto vero, non su aloni e briciole
        val w = fgIn.width; val h = fgIn.height
        val px = IntArray(w * h); fgIn.getPixels(px, 0, w, 0, 0, w, h)
        // riquadro col metodo vecchio (alpha > 0): solo per il confronto prima/dopo nella diagnosi
        var ox0 = w; var oy0 = h; var ox1 = -1; var oy1 = -1
        for (y in 0 until h) for (x in 0 until w) if ((px[y * w + x] ushr 24) > 0) {
            if (x < ox0) ox0 = x; if (x > ox1) ox1 = x; if (y < oy0) oy0 = y; if (y > oy1) oy1 = y
        }
        val oldSide = if (ox1 < 0) 0 else max(ox1 - ox0 + 1, oy1 - oy0 + 1)
        val box = cleanMask(px, w, h)
        // pre-elaborazione (vedi Preprocess): solo se lo scontorno ha trovato il soggetto
        val notes = ArrayList<String>()
        if (box != null && Preprocess.enabled) runCatching {
            // i pixel veri della foto per chiudere i buchi (solo se combacia pixel per pixel con lo scontorno)
            // ML Kit lavora su lati pari: una foto di 1153 px torna 1152 e prima la foto vera veniva scartata
            // (niente buchi chiusi). Con 1-2 px di differenza si riporta la foto alla misura dello scontorno.
            val photoPx = photo?.let { ph ->
                val fit = when {
                    ph.width == w && ph.height == h -> ph
                    kotlin.math.abs(ph.width - w) <= 2 && kotlin.math.abs(ph.height - h) <= 2 -> Bitmap.createScaledBitmap(ph, w, h, true)
                    else -> null
                }
                fit?.let { b -> IntArray(w * h).also { b.getPixels(it, 0, w, 0, 0, w, h); if (b !== ph) b.recycle() } }
            }
            // senza la foto vera (dimensioni diverse) i buchi non si toccano: i pixel trasparenti non hanno colore
            val holes = if (photoPx != null) Preprocess.fillHoles(px, w, h, photoPx) else 0
            if (holes > 0) notes.add("buchi della maschera chiusi: $holes px")
            val deco = Preprocess.decontaminate(px, w, h)
            if (deco > 0) notes.add("bordi ripuliti dallo sfondo: $deco px")
            Preprocess.balance(px, w, h, photoPx).takeIf { it.isNotEmpty() }?.let { notes.add(it) }
        }
        val fg = if (box != null) Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888) else fgIn
        var x0: Int; var y0: Int; var x1: Int; var y1: Int
        if (box != null) { x0 = box[0]; y0 = box[1]; x1 = box[2]; y1 = box[3] }
        else { x0 = 0; y0 = 0; x1 = w - 1; y1 = h - 1; segmented = false }
        val cw = x1 - x0 + 1; val ch = y1 - y0 + 1
        val crop = Bitmap.createBitmap(fg, x0, y0, cw, ch)

        // quadrato con soggetto all'85% su grigio 0.5
        val side = ceil(max(cw, ch) / fgRatio).toInt()
        val sq = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
        Canvas(sq).drawBitmap(crop, ((side - cw) / 2).toFloat(), ((side - ch) / 2).toFloat(), Paint(Paint.FILTER_BITMAP_FLAG))
        val alpha = if (Preprocess.enabled) Preprocess.downscale(sq, size) else Bitmap.createScaledBitmap(sq, size, size, true)
        val ap = IntArray(size * size); alpha.getPixels(ap, 0, size, 0, 0, size, size)
        val mask = FloatArray(size * size) { (ap[it] ushr 24) / 255f }
        val bg = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
        Canvas(bg).apply { drawColor(Color.rgb(bgGray, bgGray, bgGray)); drawBitmap(sq, 0f, 0f, null) }
        val img = if (Preprocess.enabled) Preprocess.downscale(bg, size) else Bitmap.createScaledBitmap(bg, size, size, true)
        if (Preprocess.enabled) notes.add("riduzione a ${size}px per media d'area")
        val p = IntArray(size * size); img.getPixels(p, 0, size, 0, 0, size, size)
        val input = FloatArray(size * size * 3)
        for (i in p.indices) {
            val c = p[i]
            input[i * 3] = ((c shr 16) and 255) / 255f
            input[i * 3 + 1] = ((c shr 8) and 255) / 255f
            input[i * 3 + 2] = (c and 255) / 255f
        }
        return Prepared(input, img, segmented, fg, x0, y0, cw, ch, side, size, mask,
            if (segmented) "" else "maschera vuota o soggetto sotto lo 0,2% della foto", oldSide, notes.joinToString(" · "))
    }

    /**
     * Diagnosi dello scontorno (per i test, cartella «diagnosi» del modello), lato lungo ≤ 1024:
     * nome_prep.png = ciò che entra nel motore · nome_mask.png = alpha morbido dopo cleanMask (per l'IoU: soglia 0,5)
     * nome_maschera.png = foto con la maschera in rosso al 40% (per giudicare a occhio ombra e aloni).
     * Non cambia nulla del calcolo; se fallisce non ferma il modello.
     */
    fun saveDiagnostics(dir: File, name: String, photo: Bitmap, prep: Prepared) {
        runCatching {
            dir.mkdirs()
            fun png(b: Bitmap, f: String) = File(dir, f).outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 100, it) }
            png(prep.preview, "${name}_prep.png")
            val fg = prep.fg
            val k = min(1f, 1024f / max(fg.width, fg.height))
            val w = max(1, (fg.width * k).toInt()); val h = max(1, (fg.height * k).toInt())
            val a = IntArray(w * h); Bitmap.createScaledBitmap(fg, w, h, true).getPixels(a, 0, w, 0, 0, w, h)
            val p = IntArray(w * h); Bitmap.createScaledBitmap(photo, w, h, true).getPixels(p, 0, w, 0, 0, w, h)
            val mask = IntArray(w * h); val over = IntArray(w * h)
            var on = 0
            for (i in 0 until w * h) {
                val al = a[i] ushr 24
                if (al >= 128) on++
                mask[i] = Color.rgb(al, al, al)
                val t = 0.4f * al / 255f; val c = p[i]
                over[i] = Color.rgb(
                    (((c shr 16) and 255) * (1 - t) + 255 * t).toInt(),
                    (((c shr 8) and 255) * (1 - t)).toInt(),
                    ((c and 255) * (1 - t)).toInt())
            }
            png(Bitmap.createBitmap(mask, w, h, Bitmap.Config.ARGB_8888), "${name}_mask.png")
            png(Bitmap.createBitmap(over, w, h, Bitmap.Config.ARGB_8888), "${name}_maschera.png")
            val info = "foto ${photo.width}×${photo.height} · soggetto (alpha ≥ 0,5) ${"%.1f".format(100f * on / (w * h))}% della foto" +
                " · riquadro ${prep.cw}×${prep.ch} px da (${prep.x0}, ${prep.y0})" +
                (if (prep.oldSide > 0) " · lato lungo prima (alpha>0) ${prep.oldSide} px, ora ${max(prep.cw, prep.ch)} px" +
                    " (${"%+.1f".format(100f * (max(prep.cw, prep.ch) - prep.oldSide) / prep.oldSide)}%)" else "") +
                " · riquadro = ${"%.0f".format(100f * max(prep.cw.toFloat() / prep.fg.width, prep.ch.toFloat() / prep.fg.height))}% della foto (lato)" +
                " · tocca il bordo della foto: ${listOfNotNull(
                    "sinistra".takeIf { prep.x0 <= 2 }, "sopra".takeIf { prep.y0 <= 2 },
                    "destra".takeIf { prep.x0 + prep.cw >= prep.fg.width - 2 }, "sotto".takeIf { prep.y0 + prep.ch >= prep.fg.height - 2 },
                ).ifEmpty { listOf("no") }.joinToString(", ")}\n"
            File(dir, "${name}_info.txt").writeText(info + (if (prep.enhance.isNotEmpty()) "pre-elaborazione: ${prep.enhance}\n" else ""))
            if (!prep.segmented) File(dir, "${name}_SCONTORNO_FALLITO.txt").writeText("${prep.reason.ifEmpty { "motivo sconosciuto" }}\n$info")
            val readme = File(dir, "LEGGIMI.txt")
            if (!readme.exists()) readme.writeText(
                "ingresso_*  = l'immagine che entra davvero nel motore 3D (per TripoSG: 256 su bianco, lato 1,2×).\n" +
                "vista_N_*   = le foto usate per i colori. Il loro _prep usa i parametri di TripoSR, ma per i colori contano\n" +
                "              solo la maschera e la corrispondenza con la foto: scala e posizione si ricavano dalla sagoma,\n" +
                "              i colori si leggono dalla foto a piena risoluzione. Per giudicare il DiT guarda ingresso_*.\n" +
                "_mask = alpha morbido dopo la pulizia (IoU: soglia 0,5) · _maschera = foto con la maschera in rosso al 40%\n" +
                "_SCONTORNO_FALLITO = lo scontorno di quella foto non è riuscito (dentro: il motivo). _SCARTATA = conseguenza:\n" +
                "        quella vista non è stata usata per i colori. Una vista N>0 fallita ha quindi entrambi i file.\n" +
                "_info = area del soggetto e riquadro (con il confronto prima/dopo la pulizia), misurati sulla FOTO ORIGINALE (non sull'immagine del motore, dove il\n" +
                "        soggetto occupa sempre la stessa quota per costruzione: 83% con TripoSG, 85% con TripoSR).\n" +
                "        Riquadro sotto il 20% della foto = soggetto troppo piccolo; «tocca il bordo» = rischio di oggetto tagliato.\n" +
                "_SCARTATA / _SCONTORNO_FALLITO = viste perse, con il motivo\n")
        }
    }

    /**
     * Pulisce la maschera (in place su px) e restituisce il riquadro del soggetto [x0, y0, x1, y1], o null se vuota.
     * Soggetto = alpha ≥ 128 (lo scontorno dà bordi sfumati: con «alpha > 0» il riquadro si allarga su aloni e
     * briciole e il soggetto finisce decentrato o più piccolo). Si tiene la zona più grande più quelle vicine e
     * non trascurabili (pezzi staccati veri: manici, piedi); il resto diventa trasparente. I bordi sfumati
     * attaccati al soggetto restano, così il contorno non si seghetta.
     */
    internal fun cleanMask(px: IntArray, w: Int, h: Int): IntArray? {
        val n = w * h
        val lab = IntArray(n) { if ((px[it] ushr 24) >= 128) -1 else -2 }  // -1 da etichettare, -2 fuori
        val boxes = ArrayList<IntArray>()  // x0, y0, x1, y1, area
        val stack = IntArray(n)            // ogni pixel entra una volta sola
        for (st in 0 until n) {
            if (lab[st] != -1) continue
            val id = boxes.size; val b = intArrayOf(w, h, -1, -1, 0)
            var sp = 0; stack[sp++] = st; lab[st] = id
            while (sp > 0) {
                val q = stack[--sp]; val x = q % w; val y = q / w
                if (x < b[0]) b[0] = x; if (x > b[2]) b[2] = x; if (y < b[1]) b[1] = y; if (y > b[3]) b[3] = y; b[4]++
                for (dy in -1..1) for (dx in -1..1) {  // 8-connessione: le parti sottili in diagonale restano unite
                    val nx = x + dx; val ny = y + dy
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue
                    val r = ny * w + nx
                    if (lab[r] == -1) { lab[r] = id; stack[sp++] = r }
                }
            }
            boxes.add(b)
        }
        if (boxes.isEmpty()) return null
        val main = boxes.indices.maxBy { boxes[it][4] }
        val m = boxes[main]
        if (m[4] < n * 0.002f) return null  // nessun soggetto credibile
        val gx = ((m[2] - m[0]) * 0.15f).toInt(); val gy = ((m[3] - m[1]) * 0.15f).toInt()
        val keep = BooleanArray(boxes.size) { i ->
            val b = boxes[i]
            i == main || (b[4] >= m[4] * 0.02f &&
                b[2] >= m[0] - gx && b[0] <= m[2] + gx && b[3] >= m[1] - gy && b[1] <= m[3] + gy)
        }
        var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
        for (i in boxes.indices) if (keep[i]) {
            val b = boxes[i]; x0 = min(x0, b[0]); y0 = min(y0, b[1]); x1 = max(x1, b[2]); y1 = max(y1, b[3])
        }
        // fuori dal soggetto: zone scartate e sfumature oltre 2 px dal riquadro diventano trasparenti
        val ex0 = x0 - 2; val ey0 = y0 - 2; val ex1 = x1 + 2; val ey1 = y1 + 2
        for (i in 0 until n) {
            val l = lab[i]
            if (l >= 0) { if (!keep[l]) px[i] = 0 }
            else if (px[i] != 0) { val x = i % w; val y = i / w; if (x < ex0 || x > ex1 || y < ey0 || y > ey1) px[i] = 0 }
        }
        // riquadro con i 2 px di sfumatura: il ritaglio non deve tagliare l'antialias del contorno
        return intArrayOf(max(0, ex0), max(0, ey0), min(w - 1, ex1), min(h - 1, ey1))
    }
}
