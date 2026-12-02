@file:OptIn(ExperimentalLayoutApi::class)

package it.nik.foto3d.ui

import android.graphics.BitmapFactory
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import it.nik.foto3d.AppViewModel
import it.nik.foto3d.Screen
import it.nik.foto3d.data.Job
import it.nik.foto3d.data.Params
import it.nik.foto3d.engine.LibMatch
import it.nik.foto3d.engine.Library
import java.util.Locale
import kotlin.math.roundToInt

@Composable
private fun libThumb(vm: AppViewModel, id: String): ImageBitmap? = remember(id) {
    runCatching { vm.thumbFile(id)?.takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.path)?.asImageBitmap() } }.getOrNull()
}

@Composable
private fun fileThumb(f: java.io.File?): ImageBitmap? = remember(f?.path) {
    runCatching { f?.takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.path)?.asImageBitmap() } }.getOrNull()
}

@Composable
private fun Thumb(img: ImageBitmap?, size: Int = 64) {
    val cs = MaterialTheme.colorScheme
    Box(Modifier.size(size.dp).clip(RoundedCornerShape(12.dp)).background(cs.surface)
        .border(BorderStroke(1.dp, cs.outlineVariant), RoundedCornerShape(12.dp)), contentAlignment = Alignment.Center) {
        if (img != null) Image(img, null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
        else androidx.compose.material3.Icon(Ico.Cube, null, tint = cs.primary)
    }
}

/** Pagina «Libreria»: i modelli veri da cui l'app attinge. */
@Composable
fun LibraryScreen(vm: AppViewModel) {
    var family by remember { mutableStateOf(Library.FAMILIES[1]) }
    var filter by remember { mutableStateOf<String?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> uri?.let { vm.libImport(it, family) } }
    val list = vm.libItems.filter { filter == null || it.family == filter }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        item {
            Section("Aggiungi modelli veri", Ico.Plus) {
                Text("Modelli tuoi o scaricati (STL, OBJ, 3MF) e quelli creati con l'app. Quando generi da una foto, " +
                    "l'app cerca qui i più simili e può usarli come base, o aggiungerli come pezzi in «Aggiungi dettagli».",
                    style = MaterialTheme.typography.bodyMedium)
                Text("Famiglia del prossimo file", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Library.FAMILIES.forEach { f -> FilterChip(family == f, { family = f }, label = { Text(f) }) }
                }
                Spacer(Modifier.height(8.dp))
                val busy = vm.libBusy
                if (busy != null) { Hint(busy); LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 6.dp)) }
                else Button({ picker.launch(arrayOf("*/*")) }, Modifier.fillMaxWidth()) { Text("Importa file 3D") }
                Hint("Per uso personale va bene tutto; per condividere l'app servono modelli con licenza libera (CC0, CC-BY).")
                val stale = vm.libStaleCount()
                if (stale > 0 && busy == null) {
                    TextButton({ vm.libRedescribe() }) {
                        Text("Aggiorna le impronte di $stale modelli (24 viste, profondità" + (if (vm.sgReady) ", contenuto con TripoSG)" else ")"))
                    }
                }
            }
        }
        item {
            Section("Libreria pronta", Ico.Stack) {
                Text("Migliaia di modelli veri con licenza libera (oggetti scansionati da Google, modelli Objaverse CC0/CC-BY), " +
                    "controllati (mesh pulita, posa standard, misura reale) e già descritti per la ricerca. " +
                    "Sul telefono sta solo l'indice; il modello si scarica quando lo scegli.",
                    style = MaterialTheme.typography.bodyMedium)
                val dl = vm.catDl
                if (dl != null) { LinearProgressIndicator({ dl }, Modifier.fillMaxWidth().padding(top = 8.dp)) }
                else Row(Modifier.padding(top = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button({ vm.downloadCatalog() }, enabled = vm.catOnline) {
                        Text(if (vm.catCount > 0) "Aggiorna (${vm.catCount} modelli)" else "Scarica la libreria pronta")
                    }
                    if (vm.catCount > 0) OutlinedButton({ vm.deleteCatalog() }) { Text("Togli") }
                }
                if (!vm.catOnline) Hint("Serve l'app creata da GitHub (sa da dove scaricare).")
                if (vm.catMsg.isNotBlank()) Hint(vm.catMsg)
                Hint("Licenze: CC-BY chiede di citare l'autore se condividi il modello: autore e pagina sono nella scheda del modello in libreria.")
            }
        }
        item {
            Section("Ricerca in rete", Ico.Globe) {
                Text("Quando la libreria non ha niente di simile, dalla pagina «Nuovo» l'app riconosce l'oggetto e cerca modelli " +
                    "su Sketchfab e Thingiverse. Cercare è libero; per scaricare servono le chiavi gratuite del tuo account.",
                    style = MaterialTheme.typography.bodyMedium)
                var sf by remember { mutableStateOf(vm.sketchfabToken) }
                var tv by remember { mutableStateOf(vm.thingiverseToken) }
                androidx.compose.material3.OutlinedTextField(sf, { sf = it; vm.updateSketchfabToken(it) }, Modifier.fillMaxWidth().padding(top = 8.dp),
                    label = { Text("Token API Sketchfab") }, singleLine = true)
                Hint("sketchfab.com → Impostazioni → Password & API → «API Token».")
                androidx.compose.material3.OutlinedTextField(tv, { tv = it; vm.updateThingiverseToken(it) }, Modifier.fillMaxWidth().padding(top = 8.dp),
                    label = { Text("App token Thingiverse (facoltativo)") }, singleLine = true)
                Hint("thingiverse.com/developers → «Create an App» → copia l'«App Token». Senza, si cerca solo su Sketchfab.")
            }
        }
        item {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(filter == null, { filter = null }, label = { Text("Tutti (${vm.libItems.size})") })
                Library.FAMILIES.forEach { f ->
                    val n = vm.libItems.count { it.family == f }
                    if (n > 0) FilterChip(filter == f, { filter = f }, label = { Text("$f ($n)") })
                }
            }
        }
        if (list.isEmpty()) item { Hint("Nessun modello qui. Importa un file, oppure dalla pagina di un modello: «Aggiungi alla libreria».") }
        items(list, key = { it.id }) { itm ->
            var open by remember { mutableStateOf(false) }
            Card(
                Modifier.fillMaxWidth(), shape = MaterialTheme.shapes.large,
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            ) {
                Column(Modifier.padding(12.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Thumb(libThumb(vm, itm.id))
                        Column(Modifier.padding(start = 12.dp).weight(1f)) {
                            Text(itm.name, fontWeight = FontWeight.SemiBold)
                            Text("${itm.family} · ${itm.sizeMm.joinToString(" × ") { v -> String.format(Locale.ITALY, "%.0f", v) }} mm" +
                                (when (itm.symmetry) { "piano" -> " · simmetrico"; "rot" -> " · di rotazione"; else -> "" }) +
                                (if (itm.hasDino) " · impronta IA" else "") + (if (itm.fmt < 2) " · impronte vecchie" else ""),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        TextButton({ open = !open }) { Text(if (open) "Chiudi" else "Modifica") }
                    }
                    if (open) {
                        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 6.dp)) {
                            Library.FAMILIES.forEach { f -> FilterChip(itm.family == f, { vm.libSetFamily(itm.id, f) }, label = { Text(f) }) }
                        }
                        OutlinedButton({ vm.libDelete(itm.id) }, Modifier.padding(top = 6.dp)) { Text("Togli dalla libreria") }
                    }
                }
            }
        }
    }
}

/** Nella pagina «Nuovo»: i modelli della libreria (tua e pronta) più simili alla foto scelta, e quelli dalla rete. */
@Composable
fun LibrarySuggest(vm: AppViewModel, name: String, params: () -> Params) {
    if (vm.thumbs.isEmpty()) return
    Section("Dalla libreria", Ico.Stack) {
        Text("Invece di inventare, parti da un modello vero: l'app cerca i più simili alla foto (sagoma" +
            (if (vm.sgReady) " e contenuto" else "") + ") nella tua libreria" + (if (vm.catCount > 0) " e nella libreria pronta (${vm.catCount})" else "") +
            " e li gira come nella foto.", style = MaterialTheme.typography.bodyMedium)
        val busy = vm.libBusy
        if (busy != null) { Hint(busy); LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 6.dp)) }
        else OutlinedButton({ vm.libSearch() }, Modifier.fillMaxWidth().padding(top = 8.dp), enabled = vm.libItems.isNotEmpty() || vm.catCount > 0) {
            Text("Cerca simili nella libreria")
        }
        if (vm.libItems.isEmpty() && vm.catCount == 0) Hint("Libreria vuota: scarica la libreria pronta dalla pagina «Libreria», o cerca in rete qui sotto.")
        if (vm.libSearchMsg.isNotBlank()) Hint(vm.libSearchMsg)
        vm.libMatches.forEach { m ->
            val ready = m.item.id.startsWith("cat:")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 10.dp)) {
                Thumb(libThumb(vm, m.item.id), 56)
                Column(Modifier.padding(start = 10.dp).weight(1f)) {
                    Text(m.item.name, fontWeight = FontWeight.SemiBold, maxLines = 2)
                    Text("Somiglianza ${(m.score * 100).roundToInt()}% (${m.trust}) · ${m.item.family}" + (if (ready) " · ${m.item.source.removePrefix("Libreria pronta · ")}" else ""),
                        style = MaterialTheme.typography.bodySmall, maxLines = 2,
                        color = if (m.weak) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface)
                    Text("Vista ~${m.azimuth.roundToInt()}°" + (if (m.mirrored) ", specchiata" else "") + " · sagoma ${(m.silIou * 100).roundToInt()}%" +
                        (m.contour?.let { " · contorno ${(it * 100).roundToInt()}%" } ?: "") + (m.dino?.let { " · contenuto ${(LibMatch.dinoNorm(it) * 100).roundToInt()}%" } ?: ""),
                        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1)
                    if (ready) TextButton({ vm.catAdd(m) }, enabled = vm.libBusy == null) { Text("Solo in libreria") }
                }
                Button({ vm.libUseBase(m, name, params()) }, enabled = vm.libBusy == null) { Text("Usa come base") }
            }
        }

        // ---- dalla rete
        Text("Dalla rete", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 14.dp))
        var q by remember { mutableStateOf(vm.webQuery) }
        androidx.compose.material3.OutlinedTextField(q, { q = it }, Modifier.fillMaxWidth().padding(top = 4.dp), singleLine = true,
            label = { Text("Cosa cercare (vuoto = lo riconosce l'app)") }, placeholder = { Text("es. coffee mug, sneaker, hammer") })
        val wb = vm.webBusy
        if (wb != null) { Hint(wb); LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 6.dp)) }
        else OutlinedButton({ vm.webSearch(q) }, Modifier.fillMaxWidth().padding(top = 6.dp)) {
            Text("Cerca in rete (Sketchfab" + (if (vm.thingiverseToken.isNotBlank()) ", Thingiverse)" else ")"))
        }
        if (vm.webQuery.isNotBlank() && q.isBlank() && wb == null && vm.webHits.isNotEmpty()) Hint("Cercato: «${vm.webQuery}»")
        if (vm.webMsg.isNotBlank()) Hint(vm.webMsg)
        if (vm.webHits.isNotEmpty() && vm.sketchfabToken.isBlank() && vm.webHits.any { it.source == "Sketchfab" })
            Hint("Per scaricare da Sketchfab metti il tuo token nella pagina «Libreria» → Ricerca in rete.")
        vm.webHits.forEach { h ->
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 10.dp)) {
                Thumb(fileThumb(h.thumb), 56)
                Column(Modifier.padding(start = 10.dp).weight(1f)) {
                    Text(h.name, fontWeight = FontWeight.SemiBold, maxLines = 2)
                    Text(listOfNotNull(h.source, h.score?.let { "somiglianza ${((it - 0.3f) / 0.6f * 100).coerceIn(0f, 100f).roundToInt()}%" },
                        h.license.ifBlank { null }, h.author.ifBlank { null }).joinToString(" · "),
                        style = MaterialTheme.typography.bodySmall, maxLines = 2)
                    TextButton({ vm.webUse(h, "Oggetti", false, name, params()) }, enabled = vm.webBusy == null) { Text("Solo in libreria") }
                }
                Button({ vm.webUse(h, "Oggetti", true, name, params()) }, enabled = vm.webBusy == null) { Text("Usa come base") }
            }
        }
    }
}

/** Nella pagina di un modello: aggiungerlo alla libreria. */
@Composable
fun LibraryAddCard(vm: AppViewModel, j: Job) {
    if (j.status != "done" || !vm.store.file(j.id, "preview.bin").exists()) return
    var family by remember(j.id) { mutableStateOf(if (j.isMech) "Meccanica" else "Oggetti") }
    Section("Libreria", Ico.Stack) {
        Text("Tienilo come modello di riferimento: verrà proposto quando una foto gli somiglia, e si potrà " +
            "aggiungere come pezzo ad altri modelli.", style = MaterialTheme.typography.bodyMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 6.dp)) {
            Library.FAMILIES.forEach { f -> FilterChip(family == f, { family = f }, label = { Text(f) }) }
        }
        Row(Modifier.padding(top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            Button({ vm.libAddJob(j.id, family) }, enabled = vm.libBusy == null) { Text("Aggiungi alla libreria") }
            Spacer(Modifier.width(8.dp))
            TextButton({ vm.screen = Screen.Library }) { Text("Apri libreria") }
        }
    }
}
