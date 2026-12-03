@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package it.nik.foto3d.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import it.nik.foto3d.AppViewModel

/** Miglioratore di mesh: un file 3D qualsiasi → pulito, chiuso, con triangoli regolari e spigoli vivi. */
@Composable
fun MeshFixScreen(vm: AppViewModel) {
    val ctx = LocalContext.current
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(vm::fixPick) }
    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
        Section("Migliora una mesh", Ico.Cube) {
            Hint("Per scansioni, modelli generati o file scaricati: toglie i pezzetti staccati, chiude i buchi, rifà la " +
                "superficie con triangoli regolari e la rende stampabile. In modalità «fedele» i punti restano sulla superficie " +
                "originale e gli spigoli vivi vengono ricostruiti. Tutto sul telefono, offline.")
            OutlinedButton({ picker.launch(arrayOf("*/*")) }, Modifier.fillMaxWidth().padding(top = 8.dp)) {
                Text(if (vm.fixSrc == null) "Scegli il file (STL, OBJ, PLY, GLB, 3MF)" else "File: ${vm.fixName}")
            }
            Text("Dettaglio", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(128 to "Leggero", 192 to "Medio", 256 to "Alto", 320 to "Massimo").forEach { (n, l) ->
                    FilterChip(vm.fixRes == n, { vm.updateFixRes(n) }, label = { Text(l) })
                }
            }
            Hint("Punti per lato della griglia: più dettaglio = più triangoli e più tempo (Massimo usa ~200 MB).")
            Text("Superficie", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(0 to "Fedele · spigoli vivi", -1 to "Pulita · tiene gli spigoli", -2 to "Pulita forte · tiene gli spigoli",
                    1 to "Levigata poco", 3 to "Levigata", 6 to "Molto levigata").forEach { (k, l) ->
                    FilterChip(vm.fixSmooth == k, { vm.updateFixSmooth(k) }, label = { Text(l) })
                }
            }
            Hint("Fedele per pezzi tecnici e modelli già buoni. «Pulita» toglie la buccia d'arancia dei modelli IA e il rumore " +
                "delle scansioni senza arrotondare spigoli e lineamenti (consigliata per i modelli generati). Levigata smussa tutto allo stesso modo.")
            Text("Triangoli", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(0 to "Tutti", 500_000 to "500 mila", 200_000 to "200 mila", 80_000 to "80 mila", 20_000 to "20 mila").forEach { (k, l) ->
                    FilterChip(vm.fixTarget == k, { vm.updateFixTarget(k) }, label = { Text(l) })
                }
            }
            Hint("Come il numero di poligoni di Meshy: i triangoli si tolgono prima dove la superficie è piatta e restano dove c'è " +
                "dettaglio. File più leggero a parità di aspetto; con «Massimo» + 200 mila hai dettaglio alto e file gestibile.")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 6.dp)) {
                Switch(vm.fixRemesh, { vm.updateFixRemesh(it) })
                Text("Rifai la superficie (chiusa e regolare)", Modifier.padding(start = 10.dp), style = MaterialTheme.typography.bodyMedium)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.fixIslands, { vm.updateFixIslands(it) })
                Text("Togli i pezzetti staccati", Modifier.padding(start = 10.dp), style = MaterialTheme.typography.bodyMedium)
            }
            val busy = vm.fixBusy
            if (busy != null) {
                LinearProgressIndicator({ busy }, Modifier.fillMaxWidth().padding(top = 8.dp))
                Hint(vm.fixStep)
            } else {
                Button({ vm.fixRun() }, Modifier.fillMaxWidth().padding(top = 8.dp), enabled = vm.fixSrc != null) { Text("Migliora") }
                if (vm.fixStep.isNotBlank()) Hint(vm.fixStep)
            }
        }
        if (vm.fixOut != null && vm.fixBusy == null) Section("Risultato", Ico.Sparkle) {
            vm.fixNotes.forEach { Hint("• $it") }
            vm.fixFile("stl")?.let { f ->
                Button({ vm.openViewerFile(f, f.name) }, Modifier.fillMaxWidth().padding(top = 6.dp)) { Text("Apri nel visore") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("stl", "3mf", "glb", "obj").filter { vm.fixFile(it) != null }.forEach { ext ->
                    OutlinedButton({ vm.fixShare(ext)?.let { ctx.startActivity(it) } }, Modifier.weight(1f)) { Text(ext.uppercase()) }
                }
            }
            OutlinedButton({ vm.fixSave() }, Modifier.fillMaxWidth()) { Text("Salva in Download/Foto3D/Migliorate") }
        }
    }
}
