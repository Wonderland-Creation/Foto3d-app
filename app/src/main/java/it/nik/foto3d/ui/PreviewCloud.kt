package it.nik.foto3d.ui

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * La forma che sta emergendo, come nuvola di punti che ruota. Sono punti VERI della superficie stimata
 * (decoder su griglia rada a metà calcolo), non un effetto grafico. Coordinate dell'app: Z su, si guarda da +X.
 */
@Composable
fun PreviewCloud(points: FloatArray, modifier: Modifier = Modifier) {
    val color = MaterialTheme.colorScheme.onSurface
    val turn = rememberInfiniteTransition(label = "giro")
    val ang by turn.animateFloat(0f, (2 * Math.PI).toFloat(), infiniteRepeatable(tween(9000, easing = LinearEasing), RepeatMode.Restart), label = "angolo")
    // centro e scala fissati sui punti (non cambiano mentre ruota)
    val frame = remember(points) {
        val n = points.size / 3
        var cx = 0f; var cy = 0f; var cz = 0f
        for (p in 0 until n) { cx += points[p * 3]; cy += points[p * 3 + 1]; cz += points[p * 3 + 2] }
        if (n > 0) { cx /= n; cy /= n; cz /= n }
        var r = 1e-3f
        for (p in 0 until n) {
            val dx = points[p * 3] - cx; val dy = points[p * 3 + 1] - cy; val dz = points[p * 3 + 2] - cz
            r = max(r, kotlin.math.sqrt(dx * dx + dy * dy + dz * dz))
        }
        floatArrayOf(cx, cy, cz, r)
    }
    Canvas(modifier.fillMaxWidth().aspectRatio(1f)) {
        val s = size.minDimension * 0.46f / frame[3]
        val ox = size.width / 2; val oy = size.height / 2
        val c = cos(ang); val sn = sin(ang)
        val n = points.size / 3
        for (p in 0 until n) {
            val x = points[p * 3] - frame[0]; val y = points[p * 3 + 1] - frame[1]; val z = points[p * 3 + 2] - frame[2]
            // rotazione attorno a Z, poi vista da +X: orizzontale = Y, verticale = −Z, profondità = X
            val xr = x * c - y * sn; val yr = x * sn + y * c
            val depth = (xr / frame[3] + 1f) / 2f  // 0 dietro, 1 davanti
            drawCircle(color.copy(alpha = 0.15f + 0.55f * depth.coerceIn(0f, 1f)), radius = 1.2f + 1.3f * depth,
                center = Offset(ox + yr * s, oy - z * s))
        }
    }
}

