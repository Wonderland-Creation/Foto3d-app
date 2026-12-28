@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package it.nik.foto3d.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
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
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import it.nik.foto3d.AppViewModel
import it.nik.foto3d.view.MeshView

/**
 * Statua: dalla forma grezza dell'IA (o da un file qualsiasi) a una figura da statuina: via la buccia (scaglie,
 * frange, capelli a scaglie), forme rinforzate, pieghe incise, piani tesi. Prima/dopo e mappa delle differenze.
 */
@Composable
fun StatueScreen(vm: AppViewModel) {
    val ctx = LocalContext.current
    val dark = isSystemInDarkTheme()
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(vm::stPick) }
    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
        Section("Statua", Ico.Cube) {
            Hint("Come fa uno scultore su un abbozzo: toglie la buccia (scaglie, frange del tessuto, capelli a scaglie) e " +
                "rinforza le forme che fanno riconoscere il soggetto: pieghe, palpebre, naso, dita. Il dettaglio finissimo " +
                "sparisce apposta: resta una figura pulita e netta, da stampare. Tutto sul telefono, offline.")
            OutlinedButton({ picker.launch(arrayOf("*/*")) }, Modifier.fillMaxWidth().padding(top = 8.dp)) {
                Text(if (vm.stSrc == null) "Scegli il file (STL, OBJ, PLY, GLB, 3MF)" else "File: ${vm.stName}")
            }
            if (vm.stSrc == null) Hint("Oppure dalla pagina di un modello: «Statua · pulita e definita come una statuina».")
        }

        if (vm.stSrc != null) Section("Anteprima", Ico.Cube) {
            AndroidView(
                factory = { MeshView(it, dark) },
                update = { it.setMesh(vm.stShown()) },
                modifier = Modifier.fillMaxWidth().height(320.dp).clip(RoundedCornerShape(18.dp)),
            )
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 8.dp)) {
                FilterChip(vm.stView == 0, { vm.stView = 0 }, label = { Text("Prima") })
                if (vm.stHasOut) {
                    FilterChip(vm.stView == 1, { vm.stView = 1 }, label = { Text("Dopo") })
                    FilterChip(vm.stView == 2, { vm.stView = 2 }, label = { Text("Differenze") })
                }
            }
            Hint(if (vm.stView == 2) "Blu = forma identica · verde/giallo = ritoccata · rosso = cambiata molto."
                else "Trascina per ruotare, pizzica per lo zoom.")
        }

        if (vm.stSrc != null) Section("Quanto", Ico.Sparkle) {
            Text("Definizione", style = MaterialTheme.typography.labelLarge)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(0 to "Leggera", 1 to "Media", 2 to "Forte").forEach { (k, l) ->
                    FilterChip(vm.stLevel == k, { vm.updateStLevel(k) }, label = { Text(l) })
                }
            }
            Hint("Quanto si rinforzano pieghe e lineamenti. Forte = effetto scolpito, ma esagera anche i difetti del modello.")
            Text("Pulizia", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(0 to "Fine", 1 to "Media", 2 to "Forte").forEach { (k, l) ->
                    FilterChip(vm.stClean == k, { vm.updateStClean(k) }, label = { Text(l) })
                }
            }
            Hint("Quanto è grande la «buccia» da togliere. Forte toglie anche le pieghe piccole: più statuina, meno fedele.")
            Text("Dettaglio della superficie", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(192 to "Medio", 256 to "Alto", 320 to "Massimo", 0 to "Triangoli del file").forEach { (n, l) ->
                    FilterChip(vm.stRes == n, { vm.updateStRes(n) }, label = { Text(l) })
                }
            }
            Hint("La superficie si rifà chiusa e regolare prima di scolpire. «Triangoli del file» salta questo passo (più veloce, " +
                "ma con una mesh irregolare il risultato è meno uniforme).")
            val busy = vm.stBusy
            if (busy != null) {
                LinearProgressIndicator({ busy }, Modifier.fillMaxWidth().padding(top = 8.dp))
                Hint(vm.stStep)
            } else {
                Button({ vm.stRun() }, Modifier.fillMaxWidth().padding(top = 8.dp)) { Text("Fai la statua") }
                if (vm.stStep.isNotBlank()) Hint(vm.stStep)
            }
        }

        if (vm.stOut != null && vm.stBusy == null) Section("Risultato", Ico.Sparkle) {
            Text("Cosa è stato fatto", style = MaterialTheme.typography.labelLarge)
            vm.stNotes.forEach { Hint("• $it") }
            if (vm.stDevLines.isNotEmpty()) {
                Text("Quanto è cambiata la forma", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 8.dp))
                vm.stDevLines.forEach { Hint(it) }
            }
            vm.stFile("stl")?.let { f ->
                Button({ vm.openViewerFile(f, f.name) }, Modifier.fillMaxWidth().padding(top = 6.dp)) { Text("Apri nel visore (misure, scalpello)") }
            }
            vm.stFile("glb")?.let { f -> OutlinedButton({ vm.openViewerFile(f, f.name) }, Modifier.fillMaxWidth()) { Text("Apri a colori nel visore (GLB)") } }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("stl", "3mf", "glb", "obj").filter { vm.stFile(it) != null }.forEach { ext ->
                    OutlinedButton({ vm.stShare(ext)?.let { ctx.startActivity(it) } }, Modifier.weight(1f)) { Text(ext.uppercase()) }
                }
            }
            OutlinedButton({ vm.stSave() }, Modifier.fillMaxWidth()) { Text("Salva in Download/Foto3D/Statue") }
            Hint("Per rifinire a mano: apri nel visore e usa lo Scalpello (Leviga sui piani, Proteggi sul viso).")
        }
        Spacer(Modifier.height(24.dp))
    }
}
