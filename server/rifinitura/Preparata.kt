package it.nik.foto3d.engine

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.roundToInt

/** Sul PC lo sfondo lo toglie il server: qui resta solo la foto preparata, con le stesse formule dell'app (Segmenter.fromForeground). */
object Segmenter {
    class Prepared(val fg: Bitmap, val x0: Int, val y0: Int, val cw: Int, val ch: Int, val side: Int, val size: Int, val mask: FloatArray) {
        fun toPhotoX(u: Float) = x0 + u * side / size - (side - cw) / 2f
        fun toPhotoY(v: Float) = y0 + v * side / size - (side - ch) / 2f
        fun toPrepU(x: Float) = (x - x0 + (side - cw) / 2f) * size / side
        fun toPrepV(y: Float) = (y - y0 + (side - ch) / 2f) * size / side
    }

    fun prepare(fg: Bitmap, size: Int = 512, ratio: Float = 0.85f): Prepared {
        val w = fg.width; val h = fg.height; val px = IntArray(w * h); fg.getPixels(px, 0, w, 0, 0, w, h)
        var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
        for (y in 0 until h) for (x in 0 until w) if ((px[y * w + x] ushr 24) > 127) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y }
        if (x1 < 0) throw IllegalStateException("Nella foto non trovo il soggetto.")
        val cw = x1 - x0 + 1; val ch = y1 - y0 + 1; val side = (max(cw, ch) / ratio).roundToInt(); val mask = FloatArray(size * size)
        val p = Prepared(fg, x0, y0, cw, ch, side, size, mask); val k = side.toFloat() / size; val r = max(1, k.roundToInt())
        for (v in 0 until size) for (u in 0 until size) {
            val cx = p.toPhotoX(u + .5f); val cy = p.toPhotoY(v + .5f); var s = 0; var n = 0
            for (j in 0 until r) for (i in 0 until r) {
                val x = (cx + (i + .5f) / r * k - k / 2).toInt(); val y = (cy + (j + .5f) / r * k - k / 2).toInt(); n++
                if (x in x0..x1 && y in y0..y1) s += px[y * w + x] ushr 24
            }
            mask[v * size + u] = s / (255f * n)
        }
        return p
    }
}
