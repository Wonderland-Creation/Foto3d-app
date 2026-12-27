package android.graphics

/** Sul PC un'immagine è solo una griglia di pixel ARGB: basta alle parti dell'app che la usano per i calcoli (colori dalle foto, pezzo meccanico). */
class Bitmap(val width: Int, val height: Int, private val argb: IntArray) {
    enum class Config { ARGB_8888 }
    fun getPixels(out: IntArray, off: Int, stride: Int, x: Int, y: Int, w: Int, h: Int) { for (r in 0 until h) System.arraycopy(argb, (y + r) * width + x, out, off + r * stride, w) }
    fun recycle() = Unit
    companion object {
        fun createBitmap(px: IntArray, w: Int, h: Int, @Suppress("UNUSED_PARAMETER") c: Config) = Bitmap(w, h, px)
        /** Rimpicciolisce facendo la media dell'area, ingrandisce interpolando (alpha pesata, come su Android). */
        fun createScaledBitmap(b: Bitmap, w: Int, h: Int, @Suppress("UNUSED_PARAMETER") filter: Boolean): Bitmap {
            if (w == b.width && h == b.height) return b
            val out = IntArray(w * h); val sx = b.width.toFloat() / w; val sy = b.height.toFloat() / h
            for (y in 0 until h) for (x in 0 until w) {
                val x0 = (x * sx).toInt().coerceIn(0, b.width - 1); val x1 = maxOf(x0, ((x + 1) * sx).toInt() - 1).coerceAtMost(b.width - 1)
                val y0 = (y * sy).toInt().coerceIn(0, b.height - 1); val y1 = maxOf(y0, ((y + 1) * sy).toInt() - 1).coerceAtMost(b.height - 1)
                var a = 0L; var r = 0L; var g = 0L; var bl = 0L; var n = 0L
                for (yy in y0..y1) for (xx in x0..x1) { val c = b.argb[yy * b.width + xx]; val al = (c ushr 24).toLong(); a += al; r += ((c shr 16) and 255) * al; g += ((c shr 8) and 255) * al; bl += (c and 255) * al; n++ }
                val q = maxOf(1L, a)
                out[y * w + x] = ((a / n).toInt() shl 24) or ((r / q).toInt() shl 16) or ((g / q).toInt() shl 8) or (bl / q).toInt()
            }
            return Bitmap(w, h, out)
        }
    }
}
