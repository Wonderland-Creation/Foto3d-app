package it.nik.foto3d.ui

import android.graphics.BitmapFactory
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.ui.graphics.Color
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import it.nik.foto3d.AppViewModel
import it.nik.foto3d.engine.MultiViewEngine
import java.io.File

/** Scheda «Immagini»: dal testo a un'immagine, sul telefono e senza internet; poi «Trasforma in 3D». */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ImagesScreen(vm: AppViewModel) {
    LaunchedEffect(Unit) { vm.refreshGallery() }
    val cutPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { it?.let(vm::cutoutPick) }
    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
        Section("Crea un'immagine", Ico.Sparkle) {
            if (!vm.imagesReady) {
                Text("Il generatore non è ancora installato.")
                Hint("Opzioni → «Scarica il generatore» da internet o dal Mac (una volta sola, in Wi-Fi). Poi funziona offline.")
                return@Section
            }
            OutlinedTextField(
                vm.genPrompt, { vm.genPrompt = it }, Modifier.fillMaxWidth(),
                label = { Text("Cosa vuoi? (italiano o inglese)") },
                placeholder = { Text("una tartaruga con un cappellino") }, minLines = 2,
            )
            Hint("Scrivi in italiano o in inglese: il testo si traduce sul telefono (la prima volta scarica ~30 MB). " +
                "Frasi brevi: prima il soggetto, poi aspetto e stile. «senza …» funziona: quello che escludi viene tolto dal testo " +
                "e il generatore se ne allontana. Per dare più peso a una parola: (vele rosse:1.4) oppure ((vele rosse)).")
            OutlinedTextField(
                vm.genNegative, { vm.genNegative = it }, Modifier.fillMaxWidth().padding(top = 6.dp),
                label = { Text("Da evitare (facoltativo)") },
                placeholder = { Text("vele, persone, scritte") }, singleLine = true,
            )
            Text("Quanto evitare", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 6.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(0f to "Spento", 0.6f to "Poco", 1f to "Medio", 1.6f to "Molto").forEach { (v, l) ->
                    FilterChip(vm.negStrength == v, { vm.updateNegStrength(v) }, label = { Text(l) })
                }
            }
            Hint("Più è forte, più l'esclusione tiene; troppo forte bruciacchia i colori. Raddoppia il tempo solo quando c'è qualcosa da evitare.")
            if (vm.genEnglish.isNotBlank()) Hint(vm.genEnglish)
            Text("Stile", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 6.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("foto" to "Foto realistica", "3d" to "Per il 3D (statuina, fondo bianco)", "libero" to "Solo il mio testo").forEach { (k, l) ->
                    FilterChip(vm.genStyle == k, { vm.genStyle = k }, label = { Text(l) })
                }
            }
            if (vm.genStyle == "foto" && vm.imagesLcmReady && (!vm.useQuality || vm.lcmSteps < 8))
                Hint("Per le foto realistiche rende meglio il motore qualità a 8 passi.")
            Text("Varianti per volta", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 6.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(1, 2, 4).forEach { n -> FilterChip(vm.variants == n, { vm.updateVariants(n) }, label = { Text(if (n == 1) "1" else "$n · scegli la migliore") }) }
            }
            if (vm.imagesHqReady) Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.useHq, { vm.updateHq(it) })
                Text("Alta qualità (decoder completo: più nitida, qualche secondo in più)", Modifier.padding(start = 10.dp),
                    style = MaterialTheme.typography.bodyMedium)
            } else Hint("Per immagini più nitide: Opzioni → «Scarica il decoder di qualità».")
            if (vm.imagesLcmReady) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Switch(vm.useQuality, { vm.updateQuality(it) })
                    Text("Motore qualità (più passi: immagini più coerenti, più lento)", Modifier.padding(start = 10.dp),
                        style = MaterialTheme.typography.bodyMedium)
                }
                if (vm.useQuality) FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    vm.lcmStepOptions.forEach { n ->
                        FilterChip(vm.lcmSteps == n, { vm.updateLcmSteps(n) }, label = {
                            Text(when (n) { 4 -> "4 passi · rapido"; 8 -> "8 passi · dettaglio"; else -> "$n passi" })
                        })
                    }
                }
            } else Hint("Per immagini più coerenti (oggetti interi, anatomia): Opzioni → «Scarica il generatore qualità».")
            val busy = vm.genBusy
            if (busy != null) {
                LinearProgressIndicator({ busy }, Modifier.fillMaxWidth().padding(top = 8.dp))
                Hint(vm.genStep)
            } else {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 8.dp)) {
                    Button({ vm.generateImage() }, enabled = vm.genPrompt.isNotBlank()) { Text("Genera") }
                    if (vm.genLast != null) OutlinedButton({ vm.generateImage() }) { Text("Un'altra") }
                }
                if (vm.genStep.isNotBlank()) Hint(vm.genStep)
            }
        }
        if (vm.genBatch.size > 1) Section("Varianti", Ico.Image) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                vm.genBatch.forEach { f ->
                    val bmp = remember(f.path) { decodeThumb(f) }
                    if (bmp != null) Image(
                        bmp.asImageBitmap(), null,
                        Modifier.size(150.dp).clip(RoundedCornerShape(14.dp))
                            .border(BorderStroke(3.dp, if (vm.genLast == f) MaterialTheme.colorScheme.primary else Color.Transparent), RoundedCornerShape(14.dp))
                            .clickable { vm.genLast = f },
                        contentScale = ContentScale.Crop,
                    )
                }
            }
            Hint("Tocca la variante migliore: sotto la vedi grande, pronta per il 3D.")
        }
        vm.genLast?.let { f -> ImageCard(vm, f) }

        Section("Leva lo sfondo · rileva il soggetto", Ico.Wand) {
            Text("Da una tua foto: ritaglia il soggetto, oppure scegli quale se ce ne sono più di uno.",
                style = MaterialTheme.typography.bodyMedium)
            Button({ cutPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                Modifier.padding(top = 8.dp), enabled = !vm.cutBusy) { Text(if (vm.cutSource == null) "Scegli una foto" else "Un'altra foto") }
            if (vm.cutBusy) LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 8.dp))
            if (vm.cutMsg.isNotBlank()) Hint(vm.cutMsg)
            if (vm.cutSubjects.size > 1) {
                Text("Soggetto", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 6.dp)) {
                    item {
                        FilterChip(vm.cutChoice == -1, { vm.cutChoice = -1; vm.saveCutout() }, label = { Text("Tutti") })
                    }
                    items(vm.cutSubjects.size) { i ->
                        val sel = vm.cutChoice == i
                        Image(
                            vm.cutSubjects[i].thumb.asImageBitmap(), "soggetto ${i + 1}",
                            Modifier.size(72.dp).clip(RoundedCornerShape(12.dp))
                                .background(MaterialTheme.colorScheme.surfaceVariant)
                                .border(BorderStroke(if (sel) 3.dp else 1.dp, if (sel) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant), RoundedCornerShape(12.dp))
                                .clickable { vm.cutChoice = i; vm.saveCutout() }.padding(4.dp),
                        )
                    }
                }
            }
            if (vm.cutSubjects.isNotEmpty()) {
                Text("Sfondo", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf("bianco" to "Bianco (per il 3D)", "trasparente" to "Trasparente", "grigio" to "Grigio").forEach { (k, l) ->
                        FilterChip(vm.cutBg == k, { vm.cutBg = k; vm.saveCutout() }, label = { Text(l) })
                    }
                }
                Hint("Il risultato compare qui sopra come immagine: puoi salvarlo nella galleria o trasformarlo in 3D.")
            }
        }
        if (vm.gallery.isNotEmpty()) Section("Le tue immagini", Ico.Image) {
            LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                items(vm.gallery, key = { it.path }) { f ->
                    val bmp = remember(f.path) { decodeThumb(f) }
                    if (bmp != null) Image(
                        bmp.asImageBitmap(), null,
                        Modifier.size(96.dp).clip(RoundedCornerShape(14.dp)).clickable { vm.genLast = f },
                        contentScale = ContentScale.Crop,
                    )
                }
            }
            Hint("Tocca un'immagine per aprirla.")
        }
    }
}

@Composable
private fun ImageCard(vm: AppViewModel, f: File) {
    Section("Immagine", Ico.Image) {
        val bmp = remember(f.path, f.lastModified()) { BitmapFactory.decodeFile(f.path) }
        var zoom by remember { mutableStateOf(false) }
        if (bmp != null) Image(
            bmp.asImageBitmap(), null,
            Modifier.fillMaxWidth().aspectRatio(1f).clip(RoundedCornerShape(18.dp)).clickable { zoom = true },
        )
        if (zoom) {
            val list = if (f in vm.gallery) vm.gallery.toList() else listOf(f)
            ZoomViewer(list, list.indexOf(f).coerceAtLeast(0)) { zoom = false }
        }
        Hint("Tocca l'immagine per ingrandirla (due dita o doppio tocco).")
        val txt = remember(f.path) { File(f.path.removeSuffix(".png") + ".txt").takeIf { it.exists() }?.readText() }
        txt?.let { Hint(it) }
        Spacer(Modifier.height(8.dp))
        BigButton("Trasforma in 3D") { vm.imageTo3d(f) }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 6.dp)) {
            OutlinedButton({ vm.saveImageToGallery(f) }) { Text("Salva nella galleria") }
            OutlinedButton({ vm.deleteImage(f) }) { Text("Elimina") }
        }
    }
    SixViews(vm, f)
}

/** Sei viste della stessa figura (MV-Adapter sul telefono), poi il 3D con le viste come foto in più. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SixViews(vm: AppViewModel, f: File) {
    LaunchedEffect(f.path) { vm.loadViews(f) }
    Section("Sei viste", Ico.Image) {
        Text("La stessa figura vista da davanti, dai lati e da dietro, inventata dall'IA partendo da questa immagine.",
            style = MaterialTheme.typography.bodyMedium)
        if (!vm.mvReady) {
            Hint("Il motore sei viste non è installato (MV-Adapter, circa 2 GB, una volta sola in Wi-Fi).")
            val dl = vm.mvDl
            if (dl != null) LinearProgressIndicator({ dl }, Modifier.fillMaxWidth().padding(top = 8.dp))
            else if (vm.imageModelOnline) Button({ vm.downloadMultiView() }, Modifier.padding(top = 8.dp)) { Text("Scarica il motore sei viste") }
            if (vm.mvMsg.isNotBlank()) Hint(vm.mvMsg)
            return@Section
        }
        val busy = vm.mvBusy
        if (busy != null) {
            LinearProgressIndicator({ busy }, Modifier.fillMaxWidth().padding(top = 8.dp))
            Hint(vm.mvStep)
            OutlinedButton({ vm.stopViews() }, Modifier.padding(top = 6.dp)) { Text("Ferma") }
            Hint("Puoi uscire dall'app: continua in secondo piano (vedi la notifica).")
        } else {
            Text("Passi", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 6.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                vm.multiView.steps.forEach { n ->
                    FilterChip(vm.mvSteps == n, { vm.updateMvSteps(n) }, label = {
                        Text(when (n) { 15 -> "15 · più veloce"; 30 -> "30 · più fedele"; else -> "$n" })
                    })
                }
            }
            Hint("Il soggetto viene scontornato da solo. Funziona meglio con un soggetto intero e ben staccato dallo sfondo. " +
                "Sopra e sotto il modello non li fa.")
            Button({ vm.makeViews(f) }, Modifier.padding(top = 8.dp)) {
                Text(if (vm.mvSource == f && vm.mvViews.isNotEmpty()) "Rifai le sei viste" else "Crea le sei viste")
            }
            if (vm.mvStep.isNotBlank()) Hint(vm.mvStep)
        }
        if (vm.mvSource == f && vm.mvViews.size == 6) {
            var zoomAt by remember { mutableStateOf(-1) }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.padding(top = 10.dp)) {
                vm.mvViews.forEachIndexed { i, v ->
                    val bmp = remember(v.path, v.lastModified()) { decodeThumb(v) }
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        if (bmp != null) Image(bmp.asImageBitmap(), MultiViewEngine.LABELS[i],
                            Modifier.size(104.dp).clip(RoundedCornerShape(12.dp)).clickable { zoomAt = i },
                            contentScale = ContentScale.Crop)
                        Text(MultiViewEngine.LABELS[i], style = MaterialTheme.typography.labelSmall)
                    }
                }
            }
            if (zoomAt >= 0) ZoomViewer(vm.mvViews.toList(), zoomAt) { zoomAt = -1 }
            Hint("Destra e sinistra sono quelle di chi guarda. Tocca una vista per ingrandirla.")
            BigButton("Trasforma in 3D con le viste", modifier = Modifier.padding(top = 8.dp)) { vm.viewsTo3d() }
            Hint("La tua immagine resta la foto principale (davanti); le viste di lato e di dietro entrano come foto in più " +
                "e danno i colori e la sagoma dei lati e del retro, invece di copiarli dal davanti.")
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 6.dp)) {
                OutlinedButton({ vm.mvViews.forEach { vm.saveImageToGallery(it) } }) { Text("Salva le viste nella galleria") }
            }
        }
    }
}

private fun decodeThumb(f: File) = runCatching {
    val o = BitmapFactory.Options().apply { inSampleSize = 4 }
    BitmapFactory.decodeFile(f.path, o)
}.getOrNull()
