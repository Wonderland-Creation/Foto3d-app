package it.nik.foto3d.engine

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import java.io.File
import java.io.RandomAccessFile
import java.nio.channels.FileChannel

/**
 * Punti 3D di viso (478) e mani (21 per mano) con MediaPipe (Apache 2.0), sul telefono.
 * Ogni gruppo esce come x, y in pixel della foto data e z in pixel (stessa scala di x, MediaPipe: «z usa
 * all'incirca la scala di x»; più piccolo = più vicino a chi scatta).
 */
class Landmarks(private val ctx: Context, private val face: File, private val hand: File) {

    private fun buffer(f: File) = RandomAccessFile(f, "r").use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, f.length()) }

    /** [conf] = quanto dev'essere sicuro di aver visto un viso (0,5 = come di serie). */
    fun faces(bmp: Bitmap, max: Int = 2, conf: Float = 0.5f): List<FloatArray> {
        if (!face.exists()) return emptyList()
        val img = BitmapImageBuilder(argb(bmp)).build()
        val opts = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetBuffer(buffer(face)).build())
            .setRunningMode(RunningMode.IMAGE).setNumFaces(max)
            .setMinFaceDetectionConfidence(conf).setMinFacePresenceConfidence(conf).build()
        return FaceLandmarker.createFromOptions(ctx, opts).use { fl ->
            fl.detect(img).faceLandmarks().map { pts -> flat(pts.map { Triple(it.x(), it.y(), it.z()) }, bmp.width, bmp.height) }
        }
    }

    /** Come [faces], ma per tante immagini di fila: il modello si carica una volta sola. */
    fun <T> facesMany(max: Int = 1, block: ((Bitmap) -> List<FloatArray>) -> T): T? {
        if (!face.exists()) return null
        val opts = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetBuffer(buffer(face)).build())
            .setRunningMode(RunningMode.IMAGE).setNumFaces(max).build()
        return FaceLandmarker.createFromOptions(ctx, opts).use { fl ->
            block { bmp -> fl.detect(BitmapImageBuilder(argb(bmp)).build()).faceLandmarks().map { pts -> flat(pts.map { Triple(it.x(), it.y(), it.z()) }, bmp.width, bmp.height) } }
        }
    }

    fun hands(bmp: Bitmap, max: Int = 2): List<FloatArray> {
        if (!hand.exists()) return emptyList()
        val img = BitmapImageBuilder(argb(bmp)).build()
        val opts = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetBuffer(buffer(hand)).build())
            .setRunningMode(RunningMode.IMAGE).setNumHands(max).build()
        return HandLandmarker.createFromOptions(ctx, opts).use { hl ->
            hl.detect(img).landmarks().map { pts -> flat(pts.map { Triple(it.x(), it.y(), it.z()) }, bmp.width, bmp.height) }
        }
    }

    private fun argb(b: Bitmap) = if (b.config == Bitmap.Config.ARGB_8888) b else b.copy(Bitmap.Config.ARGB_8888, false)

    private fun flat(p: List<Triple<Float, Float, Float>>, w: Int, h: Int) =
        FloatArray(p.size * 3).also { o -> p.forEachIndexed { k, t -> o[k * 3] = t.first * w; o[k * 3 + 1] = t.second * h; o[k * 3 + 2] = t.third * w } }

    companion object {
        /** Riquadro (x0, y0, x1, y1) dei punti, allargato di «grow» attorno al centro. */
        fun box(p: FloatArray, grow: Float): FloatArray {
            var x0 = Float.MAX_VALUE; var y0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var y1 = -Float.MAX_VALUE
            for (k in 0 until p.size / 3) { x0 = minOf(x0, p[k * 3]); x1 = maxOf(x1, p[k * 3]); y0 = minOf(y0, p[k * 3 + 1]); y1 = maxOf(y1, p[k * 3 + 1]) }
            val cx = (x0 + x1) / 2; val cy = (y0 + y1) / 2; val hw = (x1 - x0) / 2 * grow; val hh = (y1 - y0) / 2 * grow
            return floatArrayOf(cx - hw, cy - hh, cx + hw, cy + hh)
        }
    }
}
