package it.nik.foto3d.ui

import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Visualizzatore a schermo intero: due dita per ingrandire (fino a 10×) e spostare, doppio tocco per passare da
 * intero a 3× nel punto toccato e ritorno. Con più immagini: frecce, o scorrimento orizzontale quando non è ingrandita.
 * Le immagini si caricano a piena risoluzione (lato massimo 4096 px) per vedere i dettagli.
 */
@Composable
fun ZoomViewer(files: List<File>, start: Int, onClose: () -> Unit) {
    if (files.isEmpty()) { onClose(); return }
    var index by remember { mutableIntStateOf(start.coerceIn(0, files.size - 1)) }
    Dialog(onClose, DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false)) {
        Box(Modifier.fillMaxSize().background(Color.Black)) {
            val f = files[index]
            val img by produceState<ImageBitmap?>(null, f.path) { value = withContext(Dispatchers.IO) { load(f) } }
            ZoomImage(img, f.path,
                onSwipe = { dir -> if (files.size > 1) index = (index + dir + files.size) % files.size })
            Row(Modifier.fillMaxWidth().statusBarsPadding().padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
                if (files.size > 1) Text("${index + 1} / ${files.size}", color = Color.White, modifier = Modifier.padding(start = 8.dp))
                Box(Modifier.weight(1f))
                TextButton(onClose) { Text("Chiudi", color = Color.White) }
            }
            if (files.size > 1) Row(Modifier.align(Alignment.BottomCenter).navigationBarsPadding().padding(12.dp)) {
                TextButton({ index = (index - 1 + files.size) % files.size }) { Text("‹ Precedente", color = Color.White) }
                TextButton({ index = (index + 1) % files.size }) { Text("Successiva ›", color = Color.White) }
            }
        }
    }
}

@Composable
private fun ZoomImage(img: ImageBitmap?, key: String, onSwipe: (Int) -> Unit) {
    var scale by remember(key) { mutableFloatStateOf(1f) }
    var off by remember(key) { mutableStateOf(Offset.Zero) }
    var box by remember { mutableStateOf(IntSize.Zero) }
    var swipe by remember(key) { mutableFloatStateOf(0f) }
    fun clamp(o: Offset, s: Float): Offset {
        val mx = (s - 1f) * box.width / 2f; val my = (s - 1f) * box.height / 2f
        return Offset(o.x.coerceIn(-mx, mx), o.y.coerceIn(-my, my))
    }
    LaunchedEffect(key) { scale = 1f; off = Offset.Zero }
    Box(
        Modifier.fillMaxSize().onSizeChanged { box = it }
            .pointerInput(key) {
                detectTapGestures(onDoubleTap = { p ->
                    if (scale > 1.05f) { scale = 1f; off = Offset.Zero }
                    else {
                        // ingrandisce nel punto toccato
                        val s = 3f
                        val c = Offset(box.width / 2f, box.height / 2f)
                        scale = s; off = clamp((c - p) * (s - 1f), s)
                    }
                })
            }
            .pointerInput(key) {
                detectTransformGestures { centroid, pan, zoom, _ ->
                    val ns = (scale * zoom).coerceIn(1f, 10f)
                    if (ns <= 1.01f && zoom == 1f) {
                        // non ingrandita: lo scorrimento orizzontale cambia immagine
                        swipe += pan.x
                        if (kotlin.math.abs(swipe) > box.width * 0.2f) { onSwipe(if (swipe < 0) 1 else -1); swipe = 0f }
                    } else {
                        // lo zoom resta centrato sotto le dita
                        val c = Offset(box.width / 2f, box.height / 2f)
                        val k = ns / scale
                        off = clamp((off + pan) * k + (centroid - c) * (1 - k), ns)
                        scale = ns
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        if (img == null) Text("Carico…", color = Color.White)
        else Image(img, null, Modifier.fillMaxSize().graphicsLayer {
            scaleX = scale; scaleY = scale; translationX = off.x; translationY = off.y
        }, contentScale = ContentScale.Fit)
    }
}

private fun load(f: File): ImageBitmap? = runCatching {
    val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(f.path, o)
    var s = 1
    while (maxOf(o.outWidth, o.outHeight) / s > 4096) s *= 2
    BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply { inSampleSize = s })?.asImageBitmap()
}.getOrNull()
