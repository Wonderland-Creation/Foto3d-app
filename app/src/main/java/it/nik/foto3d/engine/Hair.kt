package it.nik.foto3d.engine

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter
import java.io.File
import java.io.RandomAccessFile
import java.nio.channels.FileChannel

/**
 * Capelli della foto con il segmentatore dei capelli di MediaPipe (hair_segmenter.tflite, Apache 2.0), dagli
 * «aiuti per la forma». Maschera alla misura della foto data, true = capelli. null se il modello non c'è.
 */
object HairSegmenter {
    const val FILE = "hair_segmenter.tflite"

    fun available(ctx: Context) = File(File(ctx.filesDir, "aiuti"), FILE).let { it.exists() && it.length() > 10_000 }

    fun mask(ctx: Context, bmp: Bitmap): BooleanArray? {
        val f = File(File(ctx.filesDir, "aiuti"), FILE)
        if (!f.exists()) return null
        val buf = RandomAccessFile(f, "r").use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, f.length()) }
        val opts = ImageSegmenter.ImageSegmenterOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetBuffer(buf).build())
            .setRunningMode(RunningMode.IMAGE)
            .setOutputCategoryMask(true).setOutputConfidenceMasks(false)
            .build()
        val argb = if (bmp.config == Bitmap.Config.ARGB_8888) bmp else bmp.copy(Bitmap.Config.ARGB_8888, false)
        return ImageSegmenter.createFromOptions(ctx, opts).use { seg ->
            val res = seg.segment(BitmapImageBuilder(argb).build())
            val m = res.categoryMask().orElse(null) ?: return@use null
            val bb = ByteBufferExtractor.extract(m)
            val mw = m.width; val mh = m.height
            // categoria 1 = capelli; la maschera può uscire a un'altra misura: si riporta alla foto
            BooleanArray(bmp.width * bmp.height) { q ->
                val x = (q % bmp.width) * mw / bmp.width; val y = (q / bmp.width) * mh / bmp.height
                (bb.get(y * mw + x).toInt() and 0xFF) == 1
            }
        }
    }
}

/**
 * Capelli come parte a sé (Kotlin puro: si prova sul PC). Idea presa da SRM-Hair (capelli ricostruiti come pezzo
 * separato dalla testa), qui in forma semplice e adatta alla stampa: i triangoli dei capelli si dipingono per un
 * secondo filamento nel 3MF, la mesh resta una sola e chiusa.
 *  - dove la foto principale vede il punto, decide la maschera dei capelli (maggioranza nei 3×3 pixel attorno);
 *  - dove la foto non lo vede (nuca, retro), il punto è capelli se sta nella metà posteriore della sua colonna e
 *    cade, nella foto, dentro la fascia dei capelli: fra la riga più alta dei capelli in quella colonna e la
 *    riga più bassa dei capelli in tutta la testa (la nuca arriva lì, i capelli lunghi scendono fin lì);
 *  - poi due passate di maggioranza fra vicini puliscono i bordi, e un triangolo è capelli se lo sono almeno
 *    due dei suoi vertici.
 */
object HairSplit {
    class Out(val tri: BooleanArray, val hairTris: Int, val share: Float)

    fun label(idx: IntArray, nv: Int, x: FloatArray, y: FloatArray, vis: FloatArray, back: FloatArray,
              mask: BooleanArray, mw: Int, mh: Int): Out? {
        // fascia dei capelli nella foto
        val top = IntArray(mw) { Int.MAX_VALUE }
        var low = -1; var x0 = mw; var x1 = -1; var hairPx = 0
        for (q in mask.indices) if (mask[q]) {
            val px = q % mw; val py = q / mw
            if (py < top[px]) top[px] = py
            if (py > low) low = py
            if (px < x0) x0 = px; if (px > x1) x1 = px
            hairPx++
        }
        if (hairPx < 0.003f * mw * mh) return null   // niente capelli riconosciuti (testa rasata, cappello…)
        // riga alta per colonna, allargata alle colonne vicine (fra un ciuffo e l'altro la maschera ha buchi)
        val topS = IntArray(mw) { Int.MAX_VALUE }
        val rad = maxOf(2, (x1 - x0) / 40)
        for (c in x0..x1) for (d in -rad..rad) { val cc = c + d; if (cc in 0 until mw) topS[c] = minOf(topS[c], top[cc]) }
        val lab = BooleanArray(nv)
        for (v in 0 until nv) {
            val px = x[v]; val py = y[v]
            if (px < 0f || py < 0f || px >= mw || py >= mh) continue
            val ix = px.toInt(); val iy = py.toInt()
            if (vis[v] >= 0.5f) {
                var on = 0; var all = 0
                for (j in -1..1) for (i in -1..1) {
                    val xx = ix + i; val yy = iy + j
                    if (xx !in 0 until mw || yy !in 0 until mh) continue
                    all++; if (mask[yy * mw + xx]) on++
                }
                lab[v] = on * 2 > all
            } else {
                lab[v] = back[v] >= 0.5f && ix in x0..x1 && topS[ix] != Int.MAX_VALUE && iy >= topS[ix] && iy <= low
            }
        }
        // maggioranza fra vicini (2 passate)
        val nbS = IntArray(nv + 1)
        for (t in idx.indices) nbS[idx[t]] += 2
        val start = IntArray(nv + 1)
        for (v in 0 until nv) start[v + 1] = start[v] + nbS[v]
        val fill = start.copyOf(); val nb = IntArray(start[nv])
        for (t in 0 until idx.size / 3) for (e in 0..2) {
            val a = idx[t * 3 + e]
            nb[fill[a]++] = idx[t * 3 + (e + 1) % 3]; nb[fill[a]++] = idx[t * 3 + (e + 2) % 3]
        }
        var cur = lab
        repeat(2) {
            val nx = BooleanArray(nv)
            for (v in 0 until nv) {
                var on = if (cur[v]) 1 else 0; var all = 1
                for (e in start[v] until start[v + 1]) { all++; if (cur[nb[e]]) on++ }
                nx[v] = on * 2 > all
            }
            cur = nx
        }
        val nt = idx.size / 3
        val tri = BooleanArray(nt)
        var c = 0
        for (t in 0 until nt) {
            val k = (if (cur[idx[t * 3]]) 1 else 0) + (if (cur[idx[t * 3 + 1]]) 1 else 0) + (if (cur[idx[t * 3 + 2]]) 1 else 0)
            if (k >= 2) { tri[t] = true; c++ }
        }
        val share = c.toFloat() / nt.coerceAtLeast(1)
        // troppo pochi (rumore) o quasi tutto (maschera sbagliata): meglio niente
        if (share < 0.01f || share > 0.6f) return null
        return Out(tri, c, share)
    }
}
