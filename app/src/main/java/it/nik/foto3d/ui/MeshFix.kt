@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package it.nik.foto3d.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import it.nik.foto3d.AppViewModel
import it.nik.foto3d.mesh.MeshRepair
import it.nik.foto3d.view.MeshView

/**
 * Clean Studio: un file 3D qualsiasi (modello IA, scansione, file scaricato) → diagnosi in numeri, pulizia
 * (riparazione mirata che tiene i triangoli, oppure superficie rifatta), prima/dopo e mappa delle differenze nel
 * visore, confronto con la foto di riferimento con un punteggio. Tutto sul telefono, offline.
 */
@Composable
fun MeshFixScreen(vm: AppViewModel) {
    val ctx = LocalContext.current
    val dark = isSystemInDarkTheme()
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(vm::fixPick) }
    val photoPicker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { it?.let(vm::cmpPick) }
    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
        // ---------------------------------------------------------------- file e diagnosi
        Section("Clean Studio", Ico.Cube) {
            Hint("Per modelli generati dall'IA, scansioni e file scaricati: diagnosi dei difetti, pulizia, confronto " +
                "prima/dopo con la mappa delle differenze e confronto con la foto. Tutto sul telefono, offline.")
            OutlinedButton({ picker.launch(arrayOf("*/*")) }, Modifier.fillMaxWidth().padding(top = 8.dp)) {
                Text(if (vm.fixSrc == null) "Scegli il file (STL, OBJ, PLY, GLB, 3MF)" else "File: ${vm.fixName}")
            }
            if (vm.fixAnalyzing) {
                LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 8.dp))
                Hint(vm.fixStep)
            }
            if (vm.fixCheckIn.isNotEmpty()) {
                Text("Diagnosi", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
                vm.fixCheckIn.forEach { Hint(it) }
            } else if (!vm.fixAnalyzing && vm.fixBusy == null && vm.fixStep.isNotBlank()) Hint(vm.fixStep)
        }

        // ---------------------------------------------------------------- visore prima / dopo / differenze
        if (vm.fixCheckIn.isNotEmpty()) Section("Anteprima", Ico.Cube) {
            AndroidView(
                factory = { MeshView(it, dark) },
                update = { it.setMesh(vm.fixShown()) },
                modifier = Modifier.fillMaxWidth().height(320.dp).clip(RoundedCornerShape(18.dp)),
            )
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 8.dp)) {
                FilterChip(vm.fixView == 0, { vm.fixView = 0 }, label = { Text("Prima") })
                if (vm.fixHasOut) {
                    FilterChip(vm.fixView == 1, { vm.fixView = 1 }, label = { Text("Dopo") })
                    FilterChip(vm.fixView == 2, { vm.fixView = 2 }, label = { Text("Differenze") })
                }
            }
            Hint(if (vm.fixView == 2) "Blu = forma identica · verde/giallo = ritoccata · rosso = cambiata molto (toppe dei buchi, punte tolte)."
                else "Trascina per ruotare, pizzica per lo zoom.")
        }

        // ---------------------------------------------------------------- pulizia
        if (vm.fixSrc != null) Section("Pulizia", Ico.Sparkle) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(!vm.fixRemesh, { vm.updateFixRemesh(false) }, label = { Text("Ripara · tiene i triangoli") })
                FilterChip(vm.fixRemesh, { vm.updateFixRemesh(true) }, label = { Text("Rifai la superficie") })
            }
            Hint(if (!vm.fixRemesh)
                "Corregge solo i difetti: chiude i buchi con toppe raccordate, sistema le normali girate e gli spigoli non-manifold, " +
                    "toglie triangoli doppi e briciole. Il resto resta identico al file (dettaglio e colori)."
            else "Rifà tutta la superficie su una griglia regolare: sempre chiusa e stampabile, anche da mesh molto rovinate. " +
                "In modalità «fedele» i punti restano sulla superficie originale e gli spigoli vivi vengono ricostruiti.")
            if (!vm.fixRemesh) {
                Text("Buchi", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(MeshRepair.HOLES_NONE to "Lasciali", MeshRepair.HOLES_SMALL to "Chiudi i piccoli", MeshRepair.HOLES_ALL to "Chiudi tutti")
                        .forEach { (k, l) -> FilterChip(vm.fixHoles == k, { vm.updateFixHoles(k) }, label = { Text(l) }) }
                }
                Hint("«Piccoli» lascia aperti i bordi grandi: il contorno di un bassorilievo o il fondo aperto di una scansione.")
            } else {
                Text("Dettaglio", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(128 to "Leggero", 192 to "Medio", 256 to "Alto", 320 to "Massimo").forEach { (n, l) ->
                        FilterChip(vm.fixRes == n, { vm.updateFixRes(n) }, label = { Text(l) })
                    }
                }
                Hint("Punti per lato della griglia: più dettaglio = più triangoli e più tempo (Massimo usa ~200 MB).")
            }
            Text("Superficie", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(0 to (if (vm.fixRemesh) "Fedele · spigoli vivi" else "Com'è"), -1 to "Pulita · tiene gli spigoli",
                    -2 to "Pulita forte · tiene gli spigoli", 1 to "Levigata poco", 3 to "Levigata", 6 to "Molto levigata").forEach { (k, l) ->
                    FilterChip(vm.fixSmooth == k, { vm.updateFixSmooth(k) }, label = { Text(l) })
                }
            }
            Hint("«Pulita» toglie la buccia d'arancia dei modelli IA e il rumore delle scansioni senza arrotondare spigoli e " +
                "lineamenti (consigliata per i modelli generati). Levigata smussa tutto allo stesso modo.")
            Text("Triangoli", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(0 to "Tutti", 500_000 to "500 mila", 200_000 to "200 mila", 80_000 to "80 mila", 20_000 to "20 mila").forEach { (k, l) ->
                    FilterChip(vm.fixTarget == k, { vm.updateFixTarget(k) }, label = { Text(l) })
                }
            }
            Hint("I triangoli si tolgono prima dove la superficie è piatta e restano dove c'è dettaglio.")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 6.dp)) {
                Switch(vm.fixIslands, { vm.updateFixIslands(it) })
                Text("Togli i pezzetti staccati", Modifier.padding(start = 10.dp), style = MaterialTheme.typography.bodyMedium)
            }
            val busy = vm.fixBusy
            if (busy != null) {
                LinearProgressIndicator({ busy }, Modifier.fillMaxWidth().padding(top = 8.dp))
                Hint(vm.fixStep)
            } else {
                Button({ vm.fixRun() }, Modifier.fillMaxWidth().padding(top = 8.dp), enabled = !vm.fixAnalyzing) { Text("Pulisci") }
                if (vm.fixStep.isNotBlank() && !vm.fixAnalyzing) Hint(vm.fixStep)
            }
        }

        // ---------------------------------------------------------------- risultato
        if (vm.fixOut != null && vm.fixBusy == null) Section("Risultato", Ico.Sparkle) {
            Text("Cosa è stato fatto", style = MaterialTheme.typography.labelLarge)
            vm.fixNotes.forEach { Hint("• $it") }
            if (vm.fixCheckOut.isNotEmpty()) {
                Text("Diagnosi dopo la pulizia", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 8.dp))
                vm.fixCheckOut.forEach { Hint(it) }
            }
            if (vm.fixDevLines.isNotEmpty()) {
                Text("Quanto è cambiata la forma", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 8.dp))
                vm.fixDevLines.forEach { Hint(it) }
            }
            vm.fixFile("stl")?.let { f ->
                Button({ vm.openViewerFile(f, f.name) }, Modifier.fillMaxWidth().padding(top = 6.dp)) { Text("Apri nel visore (misure, scalpello)") }
            }
            vm.fixFile("glb")?.let { f -> OutlinedButton({ vm.openViewerFile(f, f.name) }, Modifier.fillMaxWidth()) { Text("Apri a colori nel visore (GLB)") } }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("stl", "3mf", "glb", "obj").filter { vm.fixFile(it) != null }.forEach { ext ->
                    OutlinedButton({ vm.fixShare(ext)?.let { ctx.startActivity(it) } }, Modifier.weight(1f)) { Text(ext.uppercase()) }
                }
            }
            OutlinedButton({ vm.fixSave() }, Modifier.fillMaxWidth()) { Text("Salva in Download/Foto3D/Migliorate") }
        }

        // ---------------------------------------------------------------- confronto con la foto
        if (vm.fixCheckIn.isNotEmpty()) PhotoCompare(vm) { photoPicker.launch("image/*") }
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun PhotoCompare(vm: AppViewModel, pick: () -> Unit) {
    var mode by rememberSaveable { mutableIntStateOf(0) }   // 0 sovrapposti, 1 differenze, 2 affiancati
    var alpha by rememberSaveable { mutableFloatStateOf(0.55f) }
    Section("Confronto con la foto", Ico.Camera) {
        Hint("Scegli la foto da cui è nato il modello (o una foto dell'oggetto vero): l'app scontorna il soggetto, trova da " +
            "sola la posa in cui il modello combacia meglio e misura quanto della sagoma manca o è in più, per il file originale e per quello pulito.")
        OutlinedButton(pick, Modifier.fillMaxWidth().padding(top = 8.dp)) {
            Text(if (vm.cmpPhoto == null) "Scegli la foto" else "Cambia foto")
        }
        if (vm.cmpPhoto != null && vm.cmpRef == null && vm.cmpBusy == null)
            Button({ vm.cmpAuto() }, Modifier.fillMaxWidth().padding(top = 6.dp)) { Text("Confronta con la foto") }
        vm.cmpBusy?.let { LinearProgressIndicator({ it }, Modifier.fillMaxWidth().padding(top = 8.dp)) }
        if (vm.cmpStep.isNotBlank()) Hint(vm.cmpStep)
        val ref = vm.cmpRef; val model = vm.cmpModel; val diff = vm.cmpDiff
        if (ref != null && model != null && diff != null) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 8.dp)) {
                listOf("Sovrapposti", "Differenze", "Affiancati").forEachIndexed { i, l -> FilterChip(mode == i, { mode = i }, label = { Text(l) }) }
            }
            val ratio = ref.width.toFloat() / ref.height
            when (mode) {
                0 -> Box(Modifier.fillMaxWidth().aspectRatio(ratio).clip(RoundedCornerShape(14.dp))) {
                    Pic(ref, Modifier.fillMaxWidth().aspectRatio(ratio))
                    Pic(model, Modifier.fillMaxWidth().aspectRatio(ratio), alpha)
                }
                1 -> Pic(diff, Modifier.fillMaxWidth().aspectRatio(ratio).clip(RoundedCornerShape(14.dp)))
                else -> Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Pic(ref, Modifier.weight(1f).aspectRatio(ratio).clip(RoundedCornerShape(10.dp)))
                    Pic(model, Modifier.weight(1f).aspectRatio(ratio).clip(RoundedCornerShape(10.dp)))
                }
            }
            when (mode) {
                0 -> {
                    Slider(alpha, { alpha = it }, Modifier.fillMaxWidth())
                    Hint("Trasparenza del modello sopra la foto.")
                }
                1 -> Hint("Arancio = c'è nella foto ma manca nel modello · azzurro = c'è nel modello ma non nella foto · linea bianca = contorno del modello.")
                else -> {}
            }
            if (vm.fixHasOut) FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(vm.cmpWhich == 0, { vm.cmpUseWhich(0) }, label = { Text("Originale") })
                FilterChip(vm.cmpWhich == 1, { vm.cmpUseWhich(1) }, label = { Text("Pulita") })
            }
            vm.cmpLines.forEach { Hint(it) }
            Text("Posa", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 8.dp))
            val enabled = vm.cmpBusy == null
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OutlinedButton({ vm.cmpNudge(-10f, 0f) }, enabled = enabled) { Text("⟲ 10°") }
                OutlinedButton({ vm.cmpNudge(10f, 0f) }, enabled = enabled) { Text("10° ⟳") }
                OutlinedButton({ vm.cmpNudge(0f, 10f) }, enabled = enabled) { Text("Più dall'alto") }
                OutlinedButton({ vm.cmpNudge(0f, -10f) }, enabled = enabled) { Text("Più dal basso") }
                OutlinedButton({ vm.cmpNudge(180f, 0f) }, enabled = enabled) { Text("Gira 180°") }
                OutlinedButton({ vm.cmpNudge(0f, 0f, nextUp = true) }, enabled = enabled) { Text("Cambia lato in alto") }
                OutlinedButton({ vm.cmpAuto() }, enabled = enabled) { Text("Posa automatica") }
            }
            Hint("La posa si trova dalla sagoma: davanti e dietro hanno la stessa sagoma speculare, se vedi il retro premi «Gira 180°».")
        }
    }
}

@Composable
private fun Pic(b: ImageBitmap, modifier: Modifier, alpha: Float = 1f) =
    Image(b, null, modifier, contentScale = ContentScale.FillBounds, alpha = alpha)
