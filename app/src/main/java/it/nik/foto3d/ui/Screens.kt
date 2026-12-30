@file:OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)

package it.nik.foto3d.ui

import android.graphics.BitmapFactory
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import it.nik.foto3d.AppViewModel
import it.nik.foto3d.Screen
import it.nik.foto3d.data.Job
import it.nik.foto3d.data.Params
import it.nik.foto3d.engine.Fidelity
import it.nik.foto3d.engine.OfflineSegmenter
import it.nik.foto3d.engine.HairSegmenter
import it.nik.foto3d.mesh.Mesh
import it.nik.foto3d.mesh.Up
import it.nik.foto3d.view.MeshView
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val AXES = listOf("altezza" to "Altezza", "larghezza" to "Larghezza", "profondita" to "Profondità", "max" to "Lato più lungo")
private val MAC_ROT = listOf("nessuna" to "Nessuna", "x+90" to "X +90°", "x-90" to "X −90°", "x180" to "X 180°", "y+90" to "Y +90°", "y-90" to "Y −90°")

@Composable
fun App(vm: AppViewModel) {
    val snack = remember { SnackbarHostState() }
    LaunchedEffect(Unit) {
        if (vm.lastCrash != null) vm.toast = "L'app si era chiusa per un errore: il dettaglio è in Opzioni, in cima."
    }
    LaunchedEffect(vm.toast) { vm.toast?.let { snack.showSnackbar(it); vm.toast = null } }
    BackHandler(enabled = vm.screen != Screen.Home) {
        vm.screen = when (val s = vm.screen) {
            is Screen.Compose -> Screen.Detail(s.baseId)
            is Screen.Detail -> Screen.History
            Screen.Library -> Screen.History
            Screen.Drawing -> Screen.Home
            Screen.MeshFix -> Screen.Home
            Screen.Statue -> Screen.Home
            else -> Screen.Home
        }
    }
    Scaffold(
        topBar = {
            val back: (() -> Unit)? = when (val s = vm.screen) {
                is Screen.Detail -> ({ vm.screen = Screen.History })
                is Screen.Compose -> ({ vm.screen = Screen.Detail(s.baseId) })
                Screen.Library -> ({ vm.screen = Screen.History })
                Screen.Drawing -> ({ vm.screen = Screen.Home })
                Screen.MeshFix -> ({ vm.screen = Screen.Home })
                Screen.Statue -> ({ vm.screen = Screen.Home })
                else -> null
            }
            TopAppBar(
                title = {
                    Column {
                        Text(buildAnnotatedString {
                            append("Foto")
                            withStyle(SpanStyle(color = MaterialTheme.colorScheme.primary)) { append("3D") }
                        }, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.ExtraBold)
                        Text(subtitle(vm.screen), style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                },
                navigationIcon = {
                    if (back != null) IconButton(back) { Icon(Ico.Back, "Indietro") }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
            )
        },
        bottomBar = {
            NavigationBar(containerColor = MaterialTheme.colorScheme.surfaceContainer, tonalElevation = 0.dp) {
                val s = vm.screen
                val itemColors = NavigationBarItemDefaults.colors(
                    selectedIconColor = MaterialTheme.colorScheme.onPrimary,
                    indicatorColor = MaterialTheme.colorScheme.primary,
                    selectedTextColor = MaterialTheme.colorScheme.primary,
                )
                listOf(
                    Triple(s == Screen.Home || s == Screen.Drawing || s == Screen.MeshFix || s == Screen.Statue, Ico.Camera, "Nuovo") to Screen.Home,
                    Triple(s == Screen.History || s is Screen.Detail || s is Screen.Compose || s == Screen.Library, Ico.Stack, "Storico") to Screen.History,
                    Triple(s == Screen.Images, Ico.Sparkle, "Immagini") to Screen.Images,
                    Triple(s == Screen.Viewer, Ico.Cube, "Visore") to Screen.Viewer,
                    Triple(s == Screen.Settings, Ico.Gear, "Opzioni") to Screen.Settings,
                ).forEach { (t, dest) ->
                    NavigationBarItem(t.first, { vm.screen = dest }, icon = { Icon(t.second, null) },
                        label = { Text(t.third) }, colors = itemColors)
                }
            }
        },
        snackbarHost = { SnackbarHost(snack) },
        containerColor = MaterialTheme.colorScheme.background,
    ) { pad ->
        Box(Modifier.padding(pad).fillMaxSize()) {
            when (val s = vm.screen) {
                Screen.Home -> HomeScreen(vm)
                Screen.History -> HistoryScreen(vm)
                Screen.Settings -> SettingsScreen(vm)
                is Screen.Detail -> DetailScreen(vm, s.id)
                Screen.Viewer -> ViewerScreen(vm)
                Screen.Images -> ImagesScreen(vm)
                is Screen.Compose -> ComposeScreen(vm, s.baseId)
                Screen.Library -> LibraryScreen(vm)
                Screen.Drawing -> DrawingScreen(vm)
                Screen.MeshFix -> MeshFixScreen(vm)
                Screen.Statue -> StatueScreen(vm)
            }
        }
    }
}

private fun subtitle(s: Screen) = when (s) {
    Screen.Home -> "Da una foto a un modello da stampare"
    Screen.History -> "I tuoi modelli"
    Screen.Settings -> "Motori, modelli e qualità"
    is Screen.Detail -> "Modello"
    Screen.Viewer -> "Apri, modifica e converti file 3D"
    Screen.Images -> "Dal testo a un'immagine, offline"
    is Screen.Compose -> "Aggiungi oggetti al modello"
    Screen.Library -> "Modelli veri da cui attingere"
    Screen.Drawing -> "Banco 2D e 3D · misure in millimetri"
    Screen.MeshFix -> "Clean Studio · diagnosi, pulizia, confronto"
    Screen.Statue -> "Statua · forma pulita e definita"
}

@Composable
internal fun Section(title: String, icon: androidx.compose.ui.graphics.vector.ImageVector? = null, content: @Composable () -> Unit) {
    Card(
        Modifier.fillMaxWidth().padding(bottom = 14.dp),
        shape = MaterialTheme.shapes.large,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Column(Modifier.padding(18.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (icon != null) {
                    Box(
                        Modifier.size(30.dp).clip(RoundedCornerShape(10.dp)).background(MaterialTheme.colorScheme.primaryContainer),
                        contentAlignment = Alignment.Center,
                    ) { Icon(icon, null, Modifier.size(18.dp), tint = MaterialTheme.colorScheme.primary) }
                    Spacer(Modifier.width(10.dp))
                }
                Text(title.uppercase(), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Spacer(Modifier.height(12.dp))
            content()
        }
    }
}

@Composable
internal fun Hint(text: String) =
    Text(text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 6.dp))

/** Pulsante principale grande, con sfumatura arancio. */
@Composable
internal fun BigButton(text: String, enabled: Boolean = true, modifier: Modifier = Modifier, onClick: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    Box(
        modifier.fillMaxWidth().height(56.dp).clip(RoundedCornerShape(18.dp))
            .background(if (enabled) Brush.horizontalGradient(listOf(cs.primary, lerp(cs.primary, Color(0xFFFFB347), 0.45f)))
                        else Brush.horizontalGradient(listOf(cs.surfaceVariant, cs.surfaceVariant)))
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Text(text, fontWeight = FontWeight.Bold, style = MaterialTheme.typography.titleMedium,
            color = if (enabled) cs.onPrimary else cs.onSurfaceVariant)
    }
}

@Composable
private fun StatusPill(status: String) {
    val cs = MaterialTheme.colorScheme
    val (txt, bg, fg) = when (status) {
        "done" -> Triple("Pronto", cs.secondaryContainer, cs.onSecondaryContainer)
        "error" -> Triple("Errore", cs.error.copy(alpha = 0.15f), cs.error)
        "stopped" -> Triple("Fermato", cs.surfaceVariant, cs.onSurfaceVariant)
        else -> Triple("In corso", cs.primaryContainer, cs.onPrimaryContainer)
    }
    Text(txt, Modifier.clip(RoundedCornerShape(50)).background(bg).padding(horizontal = 10.dp, vertical = 4.dp),
        color = fg, style = MaterialTheme.typography.labelMedium)
}

// ====================================================================== NUOVO
@Composable
private fun HomeScreen(vm: AppViewModel) {
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(8)) { vm.pickPhotos(it) }
    val videoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { vm.pickVideo(it) }
    // riquadri facoltativi accanto alla foto principale: annullare la scelta non deve togliere la foto già messa
    val slotPick = mapOf(
        1 to rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { u -> if (u != null) vm.setViewPhoto(1, u) },
        2 to rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { u -> if (u != null) vm.setViewPhoto(2, u) },
        3 to rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { u -> if (u != null) vm.setViewPhoto(3, u) },
    )
    val options = vm.engineOptions()
    var engineKey by rememberSaveable { mutableStateOf(vm.defaultEngine()) }
    LaunchedEffect(vm.macEngines, vm.pcEngines, vm.phoneReady, vm.sgReady) {
        if (options.none { it.key == engineKey && it.enabled }) engineKey = vm.defaultEngine()
    }
    var name by rememberSaveable { mutableStateOf("") }
    val ps = remember { ParamsState(Params(up = vm.defaultUp())) }
    val isPhone = engineKey.startsWith("phone")
    // ogni motore ha il suo «su» naturale (TripoSR: Z, TripoSG: Y)
    LaunchedEffect(engineKey) { ps.up = vm.defaultUp(engineKey) }

    Column(Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp)) {
        // riquadro grande per le foto: vuoto invita a sceglierle, pieno le mostra
        val cs = MaterialTheme.colorScheme
        val pick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
        val pickVideo = { videoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly)) }
        vm.videoBusy?.let { msg ->
            LinearProgressIndicator(Modifier.fillMaxWidth().padding(bottom = 4.dp))
            Hint(msg)
        }
        if (vm.thumbs.isEmpty()) {
            Box(
                Modifier.fillMaxWidth().height(190.dp).padding(bottom = 14.dp).clip(RoundedCornerShape(24.dp))
                    .background(Brush.linearGradient(listOf(cs.primaryContainer, cs.secondaryContainer)))
                    .clickable(onClick = pick),
                contentAlignment = Alignment.Center,
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Box(Modifier.size(64.dp).clip(RoundedCornerShape(20.dp)).background(cs.primary), contentAlignment = Alignment.Center) {
                        Icon(Ico.Camera, null, Modifier.size(32.dp), tint = cs.onPrimary)
                    }
                    Spacer(Modifier.height(12.dp))
                    Text("Foto principale · vista frontale", style = MaterialTheme.typography.titleMedium, color = cs.onPrimaryContainer)
                    Text("oggetto intero · sfondo uniforme · luce diffusa", style = MaterialTheme.typography.bodySmall,
                        color = cs.onPrimaryContainer.copy(alpha = 0.75f))
                    Text("poi, se vuoi, sinistra · destra · dietro", style = MaterialTheme.typography.bodySmall,
                        color = cs.onPrimaryContainer.copy(alpha = 0.75f))
                }
            }
            OutlinedButton(pickVideo, Modifier.fillMaxWidth().padding(bottom = 4.dp), enabled = vm.videoBusy == null) {
                Text("Oppure da un video girato attorno all'oggetto")
            }
            Hint("Un giro lento e completo, 10–30 secondi, iniziando dal davanti: l'app sceglie 8 fotogrammi nitidi " +
                "distribuiti lungo il giro e li usa come foto. Tieni fermo il soggetto (una persona non deve girare la testa).")
            Spacer(Modifier.height(10.dp))
        } else Section("Foto", Ico.Image) {
            var zoomAt by remember { mutableStateOf<Int?>(null) }
            LazyRow(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                itemsIndexed(vm.thumbs) { i, bmp ->
                    val main = i == vm.mainPhoto
                    Box(
                        Modifier.size(96.dp).clip(RoundedCornerShape(16.dp))
                            .border(BorderStroke(3.dp, if (main) cs.primary else cs.outlineVariant), RoundedCornerShape(16.dp))
                            .clickable { vm.mainPhoto = i }
                    ) {
                        Image(bmp, null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
                        // vista di questa foto: la principale è il davanti, le altre quella scelta nei riquadri
                        val viewName = if (main) "Davanti" else when (vm.pickedTags.getOrNull(i) ?: 0) {
                            1 -> "Sinistra"; 2 -> "Destra"; 3 -> "Dietro"; else -> null
                        }
                        viewName?.let {
                            Text(it, Modifier.align(Alignment.TopStart).padding(4.dp).clip(RoundedCornerShape(8.dp))
                                .background(Color.Black.copy(alpha = 0.55f)).padding(horizontal = 6.dp, vertical = 2.dp),
                                color = Color.White, style = MaterialTheme.typography.labelSmall)
                        }
                        // lente: apre la foto a schermo intero con lo zoom
                        Box(Modifier.align(Alignment.BottomEnd).padding(4.dp).size(28.dp).clip(RoundedCornerShape(14.dp))
                            .background(Color.Black.copy(alpha = 0.55f)).clickable { zoomAt = i }, contentAlignment = Alignment.Center) {
                            Text("⌕", color = Color.White)
                        }
                    }
                }
            }
            zoomAt?.let { z -> ZoomViewer(vm.picked.toList(), z) { zoomAt = null } }
            if (vm.thumbs.size > 1) Hint("La foto con il bordo arancio è quella da cui parte la generazione: tocca per cambiarla.")
            Text("Altre viste (facoltative)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            Row(Modifier.padding(top = 6.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                listOf(1 to "Sinistra", 2 to "Destra", 3 to "Dietro").forEach { (tag, label) ->
                    val at = vm.pickedTags.indexOf(tag)
                    Box(
                        Modifier.size(96.dp).clip(RoundedCornerShape(16.dp))
                            .border(BorderStroke(if (at >= 0) 2.dp else 1.dp, if (at >= 0) cs.primary else cs.outlineVariant), RoundedCornerShape(16.dp))
                            .clickable { slotPick[tag]?.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                        contentAlignment = Alignment.Center,
                    ) {
                        if (at >= 0 && at < vm.thumbs.size) {
                            Image(vm.thumbs[at], null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
                            Text(label, Modifier.align(Alignment.TopStart).padding(4.dp).clip(RoundedCornerShape(8.dp))
                                .background(Color.Black.copy(alpha = 0.55f)).padding(horizontal = 6.dp, vertical = 2.dp),
                                color = Color.White, style = MaterialTheme.typography.labelSmall)
                            // togli: il riquadro torna vuoto e il modello si fa senza quella vista
                            Box(Modifier.align(Alignment.BottomEnd).padding(4.dp).size(28.dp).clip(RoundedCornerShape(14.dp))
                                .background(Color.Black.copy(alpha = 0.55f)).clickable { vm.setViewPhoto(tag, null) },
                                contentAlignment = Alignment.Center) { Text("✕", color = Color.White) }
                        } else Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            Text("+", style = MaterialTheme.typography.headlineMedium, color = cs.primary)
                            Text(label, style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant)
                        }
                    }
                }
            }
            Hint("La principale è il davanti. Le altre viste sono facoltative: «sinistra» e «destra» sono i lati del soggetto " +
                "(la sua sinistra e la sua destra). Non serve scattare dal punto preciso né alla stessa scala; meglio la stessa distanza " +
                "e la stessa posa. " + (if (vm.sideDepth) "Sinistra e destra correggono anche la profondità della forma. " else "Servono per i colori di lati e retro. ") + "Se una foto non combacia con la sagoma della principale viene ignorata e lo trovi nelle note del modello.")
            Row {
                TextButton(pick) { Text("Cambia foto") }
                TextButton(pickVideo, enabled = vm.videoBusy == null) { Text("Da un video") }
            }
        }

        Section("Motore", Ico.Cube) {
            options.forEach { o ->
                val sel = o.key == engineKey
                Row(
                    Modifier.fillMaxWidth().padding(vertical = 4.dp).clip(RoundedCornerShape(14.dp))
                        .border(BorderStroke(if (sel) 2.dp else 1.dp, if (sel) cs.primary else cs.outlineVariant), RoundedCornerShape(14.dp))
                        .background(if (sel) cs.primaryContainer.copy(alpha = 0.35f) else Color.Transparent)
                        .selectable(sel, enabled = o.enabled) { engineKey = o.key }.padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(if (o.key.startsWith("phone")) Ico.Phone else Ico.Laptop, null, Modifier.size(26.dp),
                        tint = if (o.enabled) cs.primary else cs.onSurfaceVariant)
                    Column(Modifier.padding(start = 12.dp).weight(1f)) {
                        Text(o.label, fontWeight = FontWeight.SemiBold, color = if (o.enabled) cs.onSurface else cs.onSurfaceVariant)
                        Text(o.note, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                    }
                    RadioButton(sel, null, enabled = o.enabled)
                }
            }
            if (vm.macEngines == null) TextButton({ vm.checkMac() }) { Text("Riprova collegamento al Mac") }
            val remote = engineKey.startsWith("pc:") || engineKey.startsWith("mac:")
            if (remote || engineKey == "phone" || engineKey == "phone-sg") HeadsChoice(vm, remote)
        }

        Section("Stampa", Ico.Printer) {
            OutlinedTextField(name, { name = it.take(60) }, Modifier.fillMaxWidth(), label = { Text("Nome") }, singleLine = true,
                shape = RoundedCornerShape(14.dp))
            Spacer(Modifier.height(8.dp))
            ParamsEditor(ps, isPhone)
        }

        LibrarySuggest(vm, name) { ps.toParams() }

        BigButton("Genera modello 3D", enabled = vm.picked.isNotEmpty() && options.any { it.key == engineKey && it.enabled }) {
            vm.generate(engineKey, name, ps.toParams()); name = ""
        }
        Spacer(Modifier.height(14.dp))
        Section("Pezzo tecnico, senza foto", Ico.Cube) {
            Hint("Piastre, staffe, flange, distanziali: disegni il profilo in millimetri (fori, asole, esagoni, serie di fori) " +
                "e diventa un pezzo 3D da stampare, oppure G-code per la fresa CNC.")
            OutlinedButton({ vm.screen = Screen.Drawing }, Modifier.fillMaxWidth().padding(top = 8.dp)) { Text("Apri il Banco 2D e 3D") }
            val sctx = androidx.compose.ui.platform.LocalContext.current
            OutlinedButton({ sctx.startActivity(android.content.Intent(sctx, it.nik.foto3d.scan.ScanActivity::class.java)) },
                Modifier.fillMaxWidth().padding(top = 8.dp)) { Text("Scanner 3D · gira attorno all'oggetto") }
            OutlinedButton({ vm.screen = Screen.MeshFix }, Modifier.fillMaxWidth().padding(top = 8.dp)) {
                Text("Clean Studio · pulisci e confronta una mesh")
            }
            OutlinedButton({ vm.screen = Screen.Statue }, Modifier.fillMaxWidth().padding(top = 8.dp)) {
                Text("Statua · forma grezza → figura pulita e definita")
            }
        }
        Spacer(Modifier.height(24.dp))
    }
}

/** Testa a parte, lavoro per lavoro. Sul telefono «sempre» e «automatica» sono la stessa cosa. */
@Composable
private fun HeadsChoice(vm: AppViewModel, remote: Boolean) {
    Text("Testa a parte", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        listOf("no" to "No", "auto" to "Automatica", "si" to "Sempre").filter { remote || it.first != "si" }.forEach { (k, l) ->
            FilterChip(vm.headsPick == k || (!remote && k == "auto" && vm.headsPick == "si"), { vm.updateHeads(k) }, label = { Text(l) })
        }
    }
    Hint(when {
        vm.headsPick == "no" -> "Il modello resta come lo fa il motore, tutto in una volta. Va bene quando accanto al viso ci sono oggetti, o se il viso è già grande."
        remote && vm.headsPick == "si" -> "Se nella foto il viso è piccolo la testa si rigenera da sola e si rimette sul corpo, anche con TRELLIS.2. Una generazione in più per testa."
        else -> "Se nella foto il viso è piccolo la testa si rigenera da sola e si rimette sul corpo: più dettaglio, una generazione in più." +
            if (remote) " Con TRELLIS.2 di serie non si fa." else ""
    })
}

class ParamsState(p: Params) {
    var dim by mutableStateOf(p.dimMm?.let { if (it % 1f == 0f) it.toInt().toString() else it.toString() } ?: "")
    var axis by mutableStateOf(p.dimAxis)
    var flat by mutableStateOf(p.flatBase)
    var cut by mutableStateOf(p.cutMm.toString())
    var up by mutableStateOf(p.up)
    var rotate by mutableStateOf(p.rotate)

    fun toParams() = Params(
        dimMm = dim.replace(',', '.').toFloatOrNull()?.takeIf { it > 0f },
        dimAxis = axis, flatBase = flat,
        cutMm = cut.replace(',', '.').toFloatOrNull()?.takeIf { it > 0f } ?: 1f,
        up = up, rotate = rotate,
    )
}

@Composable
private fun ParamsEditor(s: ParamsState, phone: Boolean) {
    OutlinedTextField(
        s.dim, { s.dim = it.filter { c -> c.isDigit() || c == ',' || c == '.' }.take(7) }, Modifier.fillMaxWidth(),
        label = { Text("Quota reale (mm)") }, placeholder = { Text("es. 80") }, singleLine = true,
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
    )
    Hint("Riferita a:")
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        AXES.forEach { (k, l) -> FilterChip(s.axis == k, { s.axis = k }, label = { Text(l) }) }
    }
    Hint("Vuota = lato più lungo a 80 mm. Si corregge anche dopo, senza rigenerare.")
    Row(Modifier.fillMaxWidth().padding(top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        Text("Base piana per l'appoggio", Modifier.weight(1f), fontWeight = FontWeight.SemiBold)
        Switch(s.flat, { s.flat = it })
    }
    var adv by remember { mutableStateOf(false) }
    TextButton({ adv = !adv }) { Text(if (adv) "Nascondi avanzate" else "Avanzate") }
    if (adv) {
        OutlinedTextField(
            s.cut, { s.cut = it.filter { c -> c.isDigit() || c == ',' || c == '.' }.take(5) }, Modifier.fillMaxWidth(),
            label = { Text("Taglio della base (mm)") }, singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
        )
        Hint(if (phone) "Lato del modello che va verso l'alto:" else "Correggi orientamento:")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            if (phone) Up.entries.forEach { u -> FilterChip(s.up == u, { s.up = u }, label = { Text(u.label) }) }
            else MAC_ROT.forEach { (k, l) -> FilterChip(s.rotate == k, { s.rotate = k }, label = { Text(l) }) }
        }
    }
}

// ====================================================================== DETTAGLIO
@Composable
private fun DetailScreen(vm: AppViewModel, id: String) {
    val j = vm.jobs[id]
    if (j == null) { Text("Modello non trovato", Modifier.padding(16.dp)); return }
    val ctx = LocalContext.current
    val view = LocalView.current
    LaunchedEffect(j.isRunning) { view.keepScreenOn = j.isRunning && j.isPhone }

    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(j.name, style = MaterialTheme.typography.headlineSmall)
                Text(j.engineLabel, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            StatusPill(if (j.status == "error" && j.error?.startsWith("Fermato") == true) "stopped" else j.status)
        }
        Spacer(Modifier.height(12.dp))

        when (j.status) {
            "running" -> {
                Section("In corso") {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(Modifier.size(22.dp), strokeWidth = 3.dp)
                        Text(j.step, Modifier.padding(start = 12.dp), fontWeight = FontWeight.SemiBold)
                    }
                    val p = if (j.isPhone) vm.progress[id] ?: 0f else vm.macOverall(id) ?: 0f
                    Spacer(Modifier.height(12.dp))
                    if (p > 0f) LinearProgressIndicator({ p }, Modifier.fillMaxWidth()) else LinearProgressIndicator(Modifier.fillMaxWidth())
                    if (j.isPhone) RunInfo(vm, j, p) else MacRunInfo(vm, j)
                    vm.previewPoints[id]?.let { pts ->
                        Spacer(Modifier.height(8.dp))
                        PreviewCloud(pts)
                        Hint("Anteprima vera della forma che sta emergendo (stima a metà calcolo, griglia rada).")
                    }
                    Hint(if (j.isPhone) "Puoi uscire dall'app o spegnere lo schermo: il calcolo continua e l'avanzamento è nella notifica. " +
                            "Non chiuderla dalle app recenti."
                         else "Puoi chiudere l'app: il ${vm.remoteName(j.engine)} continua e il risultato lo ritrovi nello Storico.")
                    StopButtons(vm, j)
                }
                val img = remember(id) {
                    runCatching {
                        BitmapFactory.decodeFile(vm.store.file(id, "input_0.jpg").path, BitmapFactory.Options().apply { inSampleSize = 2 })?.asImageBitmap()
                    }.getOrNull()
                }
                var zoom by remember { mutableStateOf(false) }
                img?.let { Image(it, null, Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).clickable { zoom = true }, contentScale = ContentScale.FillWidth) }
                if (zoom) ZoomViewer((0 until 8).map { vm.store.file(id, "input_$it.jpg") }.filter { it.exists() }, 0) { zoom = false }
            }
            "error" -> {
                Section("Errore") {
                    Text(j.error ?: "Errore sconosciuto", color = MaterialTheme.colorScheme.error, fontWeight = FontWeight.SemiBold)
                }
                if (vm.canKeepAnyway(j)) {
                    OutlinedButton({ vm.keepAnyway(id) }, Modifier.fillMaxWidth().padding(bottom = 10.dp)) { Text("Tienilo comunque (l'oggetto è davvero piatto)") }
                }
                if (vm.canResume(j)) {
                    Button({ vm.resume(id) }, Modifier.fillMaxWidth().padding(bottom = 4.dp)) { Text("Riprendi da dove era arrivato") }
                    Hint("Punto salvato: ${vm.resumePoint(j)}.")
                    Spacer(Modifier.height(6.dp))
                }
                if (vm.canRestart(j)) {
                    if (vm.canResume(j)) OutlinedButton({ vm.restart(id) }, Modifier.fillMaxWidth().padding(bottom = 10.dp)) { Text("Rifai da capo (stesse foto)") }
                    else Button({ vm.restart(id) }, Modifier.fillMaxWidth().padding(bottom = 10.dp)) { Text("Rifai da capo (stesse foto)") }
                }
                if (vm.canReprocess(j)) ReprocessCard(vm, j)
                RedoCard(vm, j)
            }
            else -> ResultView(vm, j, ctx)
        }
        if (!j.isRunning) {
            Spacer(Modifier.height(8.dp))
            OutlinedButton({ vm.delete(id) }, Modifier.fillMaxWidth()) { Text("Elimina", color = MaterialTheme.colorScheme.error) }
        }
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun ResultView(vm: AppViewModel, j: Job, ctx: android.content.Context) {
    val dark = isSystemInDarkTheme()
    var mesh by remember(j.id) { mutableStateOf<Mesh?>(null) }
    LaunchedEffect(j.id, vm.meshVersion) { mesh = vm.loadMesh(j.id) }
    LaunchedEffect(j.id) { vm.colorsIfMissing(j.id) }
    val st = j.stats

    Section("Anteprima", Ico.Cube) {
        AndroidView(
            factory = { MeshView(it, dark) },
            update = { it.setMesh(vm.shown(mesh)) },
            modifier = Modifier.fillMaxWidth().height(340.dp).clip(RoundedCornerShape(18.dp)),
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 8.dp)) {
            FilterChip(!vm.whiteFinish, { vm.updateWhiteFinish(false) }, label = { Text("Colori") })
            FilterChip(vm.whiteFinish, { vm.updateWhiteFinish(true) }, label = { Text("Bianco (per la stampa)") })
        }
        Hint("Trascina per ruotare, pizzica per lo zoom. «Bianco» vale per anteprima, OBJ, PLY e GLB; " +
            "STL e 3MF sono sempre senza colori. Si cambia quando vuoi, senza rigenerare.")
        if (!vm.whiteFinish) (vm.colorMsg[j.id] ?: if (mesh != null && mesh?.col == null) "Questo modello non ha colori: c'è solo la forma." else null)
            ?.let { Text(it, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(top = 6.dp)) }
        if (st != null) {
            Spacer(Modifier.height(10.dp))
            StatRow("Dimensioni L × P × A", st.dims.joinToString(" × ") { "%.1f".format(Locale.ITALY, it) } + " mm")
            StatRow("Mesh", (if (st.closed) "chiusa ✓" else "aperta ⚠") + " · ${st.faces / 1000}k triangoli")
            StatRow("Volume pieno", st.volumeCm3?.let { "%.1f cm³".format(Locale.ITALY, it) } ?: "–")
            StatRow("PLA se pieno al 100%", st.grams?.let { "$it g" } ?: "–")
            st.genSeconds?.let { StatRow("Tempo di generazione", AppViewModel.fmtTime(it)) }
            st.fidelity?.let { StatRow("Fedeltà alle foto", "$it / 100") }
            st.warnings.forEach { Hint("• $it") }
        }
    }

    Section("Stampa", Ico.Printer) {
        val has3mf = vm.store.file(j.id, "modello.3mf").exists()
        if (has3mf) Button({ vm.shareIntent(j.id, "3mf")?.let(ctx::startActivity) }, Modifier.fillMaxWidth()) { Text("Invia 3MF (Bambu Handy, Studio…)") }
        OutlinedButton({ vm.shareIntent(j.id, "stl")?.let(ctx::startActivity) }, Modifier.fillMaxWidth()) { Text("Invia STL") }
        OutlinedButton({ vm.saveToDownloads(j.id) }, Modifier.fillMaxWidth()) { Text("Salva in Download/Foto3D") }
        OutlinedButton({ vm.openViewer(j.id) }, Modifier.fillMaxWidth()) { Text("Apri nel visore (misure, modifica, converti)") }
        OutlinedButton({ vm.fixFromJob(j.id) }, Modifier.fillMaxWidth()) { Text("Clean Studio · pulisci e confronta con la foto") }
        OutlinedButton({ vm.stFromJob(j.id) }, Modifier.fillMaxWidth()) { Text("Statua · pulita e definita come una statuina") }
        if (vm.hasDiagnostics(j.id)) OutlinedButton({ vm.shareDiagnostics(j.id)?.let(ctx::startActivity) }, Modifier.fillMaxWidth()) {
            Text("Condividi diagnosi scontorno (zip)")
        }
    }

    Section("Esporta", Ico.Stack) {
        var faces by remember { mutableStateOf(50_000) }
        val total = j.stats?.faces ?: 0
        Text("Versione leggera", style = MaterialTheme.typography.labelLarge)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(10_000 to "10k · giochi, web", 50_000 to "50k · bilanciata", 150_000 to "150k · dettaglio").forEach { (f, l) ->
                FilterChip(faces == f, { faces = f }, label = { Text(l) }, enabled = total == 0 || f < total)
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            OutlinedButton({ vm.export(j.id, "stl", faces, ctx::startActivity) }, Modifier.weight(1f), enabled = !vm.exportBusy) { Text("STL leggero") }
            OutlinedButton({ vm.export(j.id, "3mf", faces, ctx::startActivity) }, Modifier.weight(1f), enabled = !vm.exportBusy) { Text("3MF leggero") }
        }
        Hint("Meno facce = file piccolo, apertura veloce nel programma di stampa; le forme principali restano. " +
            "Per stampare al massimo dettaglio usa il file completo qui sopra.")
        Text("Per altri programmi (Blender, ZBrush, giochi)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            OutlinedButton({ vm.export(j.id, "obj", null, ctx::startActivity) }, Modifier.weight(1f), enabled = !vm.exportBusy) { Text(if (vm.whiteFinish) "OBJ bianco" else "OBJ colori") }
            OutlinedButton({ vm.export(j.id, "ply", null, ctx::startActivity) }, Modifier.weight(1f), enabled = !vm.exportBusy) { Text(if (vm.whiteFinish) "PLY bianco" else "PLY colori") }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth().padding(top = 6.dp)) {
            OutlinedButton({ vm.export(j.id, "glb", faces, ctx::startActivity) }, Modifier.weight(1f), enabled = !vm.exportBusy) { Text(if (vm.whiteFinish) "GLB bianco" else "GLB con texture") }
            OutlinedButton({ vm.shareReport(j.id, ctx::startActivity) }, Modifier.weight(1f)) { Text("Rapporto di prova") }
        }
        if (remember(j.id, vm.meshVersion) { vm.hasSkin(j.id) }) {
            Text("Modello a colori originale (GLB, texture intera)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                Button({ vm.openSkin(j.id) }, Modifier.weight(1f)) { Text("Apri nel visore") }
                OutlinedButton({ vm.shareSkin(j.id, ctx::startActivity) }, Modifier.weight(1f)) { Text("Invia GLB") }
            }
            Hint("Il più bello da guardare: col viso nelle proporzioni della foto, gli occhi a strati (iride, cornea, ciglia), il naso e la bocca veri se il computer li ha fatti. L'anteprima e i file da stampare hanno la forma sola.")
        }
        if (remember(j.id, vm.meshVersion, vm.layeredEyes, vm.realMouth, vm.realNose, vm.realEars, vm.realHair, vm.faceShape, j.status) { vm.canEyes(j.id) }) {
            Text("Con ${vm.faceParts} (GLB)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                Button({ vm.openEyes(j.id) }, Modifier.weight(1f), enabled = !vm.exportBusy) { Text("Apri nel visore") }
                OutlinedButton({ vm.openEyes(j.id, ctx::startActivity) }, Modifier.weight(1f), enabled = !vm.exportBusy) { Text("Invia GLB") }
            }
            Hint("Li fa il telefono, senza rete: il viso con le proporzioni della foto, occhi con iride e cornea, ciglia e sopracciglia a peli, occhiali con le lenti di vetro, il naso con le narici cave, e la bocca con labbra vere e, se è aperta, denti, " +
                "gengive e lingua. Vale per i modelli con un viso, anche per quelli già fatti: la prima volta ci mette un po'. L'anteprima e i file da stampare restano com'erano.")
        }
        remember(j.id, vm.meshVersion, vm.layeredEyes, vm.realMouth, vm.realNose, vm.realEars, vm.realHair, vm.faceShape, j.status, j.stats) { vm.facePrinted(j.id) }?.let { on ->
            Text("${vm.faceParts.replaceFirstChar { it.uppercase() }} nella stampa (STL e 3MF)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            OutlinedButton({ vm.setFacePrint(j.id, !on) }, Modifier.fillMaxWidth(), enabled = !vm.exportBusy) { Text(if (on) "Togli dal modello da stampare" else "Fondi nel modello da stampare") }
            Hint(if (on) "L'anteprima, l'STL e il 3MF hanno il viso rifatto, in un pezzo solo. Se non ti piace, togliendolo torna la forma di prima."
                else "Cambia la forma, non solo i colori: proporzioni del viso come nella foto, narici cave, labbra vere (coi denti se la bocca è aperta), palpebre e occhi in rilievo con l'iride incisa, orecchie con le pieghe, capelli e barba a ciocche scolpite, fusi in un pezzo solo e chiuso. " +
                    "Rende sui busti e sulle teste; su una figura intera il viso è troppo piccolo per vedersi. Ci mette un minuto o due, e si può togliere.")
        }
        var reportPreview by remember(j.id) { mutableStateOf<String?>(null) }
        Button({ reportPreview = vm.reportText(j.id) }, Modifier.fillMaxWidth().padding(top = 6.dp)) { Text("Copia rapporto (da incollare in chat)") }
        reportPreview?.let { txt ->
            AlertDialog(
                onDismissRequest = { reportPreview = null },
                title = { Text("Cosa c'è nel rapporto") },
                text = {
                    Column {
                        Text("Numeri della generazione, versione dell'app, note di diagnosi e memoria. Nessuna foto. " +
                            "Se lo incolli in un posto pubblico (per esempio una issue su GitHub) lo vede chiunque.",
                            style = MaterialTheme.typography.bodySmall)
                        Text(txt.take(3000) + if (txt.length > 3000) "\n… (${txt.length / 1000} kB in tutto)" else "",
                            style = MaterialTheme.typography.bodySmall,
                            modifier = Modifier.padding(top = 8.dp).heightIn(max = 320.dp).verticalScroll(rememberScrollState()))
                    }
                },
                confirmButton = { TextButton({ vm.copyReport(txt); reportPreview = null }) { Text("Copia") } },
                dismissButton = { TextButton({ reportPreview = null }) { Text("Annulla") } },
            )
        }
        Hint("GLB con texture: il colore del modello completo su un'immagine, si vede colorato in tutti i visualizzatori " +
            "(Windows, Android, siti) anche con poche facce. Rapporto di prova: i numeri della generazione, da mandarmi per tarare l'app.")
        val inputs = remember(j.id) { (0 until 8).map { vm.store.file(j.id, "input_$it.jpg") }.filter { it.exists() } + listOf(vm.store.file(j.id, "prep.png")).filter { it.exists() } }
        if (inputs.isNotEmpty()) {
            var zoomAt by remember { mutableStateOf<Int?>(null) }
            Text("Foto del modello (tocca per ingrandire)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 4.dp)) {
                itemsIndexed(inputs) { i, f ->
                    val t = remember(f.path) { runCatching { BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply { inSampleSize = 8 })?.asImageBitmap() }.getOrNull() }
                    if (t != null) Image(t, null, Modifier.size(72.dp).clip(RoundedCornerShape(12.dp)).clickable { zoomAt = i }, contentScale = ContentScale.Crop)
                }
            }
            zoomAt?.let { z -> ZoomViewer(inputs, z) { zoomAt = null } }
        }
        if (vm.exportBusy) LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 8.dp))
    }

    Section("Aggiungi dettagli", Ico.Wand) {
        BigButton("＋ Aggiungi oggetti") { vm.openCompose(j.id) }
        Hint("Mettili al posto giusto da soli: un cappello va in testa, una borsa in mano, le ali sulla schiena. " +
            "Puoi scrivere dove («nella mano sinistra») e poi rifinire con le frecce. Il risultato è un nuovo modello.")
    }
    LibraryAddCard(vm, j)
    if (vm.canReprocess(j)) ReprocessCard(vm, j)
    RedoCard(vm, j)
}

/** Rifai lo stesso lavoro (stesse foto e misure) con un altro motore, e passa da una versione all'altra. */
@Composable
private fun RedoCard(vm: AppViewModel, j: Job) {
    val engines = vm.redoEngines(j)
    val related = vm.relatedJobs(j)
    if (engines.isEmpty() && related.size < 2) return
    Section("Rielabora con un altro motore", Ico.Stack) {
        if (related.size > 1) {
            Text("Versioni dello stesso soggetto:", style = MaterialTheme.typography.bodyMedium)
            // la più fedele alle foto (sagome di tutte le foto + profondità), se la differenza è reale
            val best = Fidelity.best(related.map { r -> r.stats?.fidelity })
            related.forEachIndexed { ri, r ->
                val cur = r.id == j.id
                val info = r.stats?.let { st -> " · ${st.faces} facce" + (st.genSeconds?.let { s -> " · ${AppViewModel.fmtTime(s)}" } ?: "") +
                    (st.fidelity?.let { f -> " · fedeltà $f" } ?: "") }
                    ?: if (r.isRunning) " · in corso" else if (r.status == "error") " · non riuscito" else ""
                Text((if (cur) "▶ " else "• ") + r.engineLabel.substringAfter("· ") + info + (if (ri == best) "  ★ più fedele" else ""),
                    Modifier.fillMaxWidth().clickable(enabled = !cur) { vm.screen = Screen.Detail(r.id) }.padding(vertical = 6.dp),
                    fontWeight = if (cur) FontWeight.SemiBold else FontWeight.Normal,
                    color = if (cur) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.primary)
            }
            Spacer(Modifier.height(8.dp))
        }
        if (engines.isNotEmpty()) {
            Text("Stesse foto, stesse misure: nasce un nuovo modello e questo resta com'è.", style = MaterialTheme.typography.bodyMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                engines.forEach { e ->
                    OutlinedButton({ vm.redoWith(j.id, e.key) }, Modifier.padding(top = 6.dp)) {
                        Text(if (e.key == j.engine) "Riprova con ${e.label.substringAfter("· ").substringBefore(" (")}"
                             else e.label.substringAfter("· ").substringBefore(" ("))
                    }
                }
            }
            Hint("Se il telefono sta già calcolando un altro modello, il nuovo aspetta il suo turno.")
            val missing = vm.missingEngines(j)
            if (missing.size >= 1 && !j.isRunning && j.stats?.fidelity != null) {
                Button({ vm.redoAll(j.id) }, Modifier.fillMaxWidth().padding(top = 8.dp)) {
                    Text("Prova tutti i motori e tieni il più fedele")
                }
                Hint("Rifà il soggetto con " + missing.joinToString(" e ") { it.label.substringAfter("· ").substringBefore(" (") } +
                    ", uno alla volta. Alla fine la versione più fedele alle foto ha la stella ★.")
            }
        }
    }
}

@Composable
private fun StatRow(label: String, value: String) {
    Row(Modifier.fillMaxWidth().padding(vertical = 3.dp)) {
        Text(label, Modifier.weight(1f), color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun ReprocessCard(vm: AppViewModel, j: Job) {
    val ps = remember(j.id, j.params) { ParamsState(j.params) }
    if (j.isSg) {
        val cur = remember(j.id, j.status) { vm.gridRes(j.id) }
        val opts = listOf(257 to "257", 385 to "385", 513 to "513").filter { it.first <= vm.sgMaxRes }
        var res by remember(j.id, cur) { mutableStateOf(opts.lastOrNull { it.first != cur }?.first ?: 257) }
        Section("Più dettaglio", Ico.Wand) {
            Text("Superficie calcolata a ${cur ?: "?"}³. La forma è salvata: si rifà solo la superficie, senza ripetere i passi.",
                style = MaterialTheme.typography.bodyMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 6.dp)) {
                opts.forEach { (r, l) -> FilterChip(res == r, { res = r }, label = { Text(l) }, enabled = r != cur) }
            }
            Hint("Più fine = spigoli, dita e pieghe più nitidi. Il massimo dipende dalla memoria che Android dà all'app (qui ${vm.sgMaxRes}³).")
            Spacer(Modifier.height(8.dp))
            Button({ vm.reprocess(j.id, j.params, res) }, Modifier.fillMaxWidth(), enabled = res != cur) { Text("Ricalcola a ${res}³") }
        }
    }
    if (j.isPhone && !j.isMech && !j.isLib && !j.isLike) {
        var head by remember { mutableStateOf(true) }
        var hands by remember { mutableStateOf(true) }
        Section("Testa e mani a parte", Ico.Wand) {
            Text("Viso e mani occupano pochi pixel della foto intera. Qui si ritagliano dalla foto a piena risoluzione, " +
                "si ricostruiscono da sole su una griglia fine e si saldano al corpo.", style = MaterialTheme.typography.bodyMedium)
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                Switch(head, { head = it }); Text("Testa", Modifier.padding(start = 8.dp, end = 20.dp))
                Switch(hands, { hands = it }); Text("Mani e dita", Modifier.padding(start = 8.dp))
            }
            Text("Simmetria del viso", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("auto" to "Auto", "nessuna" to "Nessuna", "leggera" to "Leggera", "piena" to "Piena").forEach { (k, l) ->
                    FilterChip(vm.partsSymmetry == k, { vm.updateSymmetry(k) }, label = { Text(l) })
                }
            }
            Hint("Auto: misura quanto è storto il viso ricostruito e lo pareggia di più quanto più è storto, " +
                "così resta fedele quando è venuto bene. Serve una figura di fronte con il viso visibile.")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                Switch(vm.splitHead, { vm.updateSplitHead(it) })
                Text("Stampa a pezzi: testa staccata con perno", Modifier.padding(start = 8.dp))
            }
            Hint("La testa si stampa da sola appoggiata sul taglio del collo: viso senza segni dei supporti. " +
                "Perno nel corpo, foro con 0,2 mm di gioco nella testa; i due pezzi escono affiancati sullo stesso piatto.")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                Checkbox(vm.autoParts, { vm.updateAutoParts(it) })
                Text("Automatico dopo ogni generazione col telefono")
            }
            Spacer(Modifier.height(8.dp))
            val what = listOfNotNull("testa".takeIf { head }, "mani".takeIf { hands }).joinToString(" e ")
            Button({ vm.refineParts(j.id, head, hands, split = vm.splitHead) }, Modifier.fillMaxWidth(), enabled = head || hands || vm.splitHead) {
                Text(when {
                    what.isNotEmpty() && vm.splitHead -> "Rifai $what e stacca la testa"
                    what.isNotEmpty() -> "Rifai $what a parte"
                    else -> "Stacca la testa con perno"
                })
            }
            Hint((if (j.isSg) "Con TripoSG ogni parte rifà la sua forma (fino a 30 passi): qualche minuto per parte. "
                else "Circa 1–3 minuti per parte. ") + "Per tornare al modello senza parti: «Correggi senza rigenerare» → Applica.")
        }
    }
    if (j.isPhone && !j.isSg && !j.isMech && !j.isLib && !j.isLike) {
        val cur = remember(j.id, j.status) { vm.gridRes(j.id) }
        var res by remember(j.id, cur) { mutableStateOf(maxOf(cur ?: 160, 224)) }
        Section("Più dettaglio", Ico.Wand) {
            Text("Calcolato a ${cur ?: "?"}³. Si può ricalcolare più fine senza rifare l'analisi della foto.",
                style = MaterialTheme.typography.bodyMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 6.dp)) {
                listOf(192 to "192", 224 to "224", 256 to "256 · massimo").forEach { (r, l) ->
                    FilterChip(res == r, { res = r }, label = { Text(l) }, enabled = r != cur)
                }
            }
            Hint("Più fine = forme e colori più definiti (256 ≈ 4× il tempo di 160 e più memoria). " +
                "Il limite resta il motore del telefono: per la massima definizione usa il Mac (TRELLIS.2).")
            Spacer(Modifier.height(8.dp))
            Button({ vm.reprocess(j.id, j.params, res) }, Modifier.fillMaxWidth(), enabled = res != cur) { Text("Ricalcola a ${res}³") }
        }
    }
    Section("Correggi senza rigenerare", Ico.Gear) {
        ParamsEditor(ps, j.isPhone)
        Spacer(Modifier.height(8.dp))
        Button({ vm.reprocess(j.id, ps.toParams()) }, Modifier.fillMaxWidth()) { Text("Applica") }
    }
}

/** Ferma il lavoro in corso, oppure lo ferma e lo elimina (con conferma). */
@Composable
private fun StopButtons(vm: AppViewModel, j: Job) {
    var ask by remember { mutableStateOf<Boolean?>(null) }  // false = ferma, true = ferma ed elimina
    val busy = j.step == "Arresto in corso…"
    val ghost = !vm.isComputing(j.id)
    val there = j.isRemote && j.remoteId != null   // le foto sono arrivate: il calcolo è sull'altro computer
    Spacer(Modifier.height(12.dp))
    if (ghost && !j.isPhone) {
        Hint("Nessuno sta seguendo questo lavoro sul ${vm.remoteName(j.engine)} (app chiusa a metà). «Riprendi»: se le foto non erano arrivate le rimanda, " +
            "altrimenti riprende a seguirlo.")
        Button({ vm.reviveMac(j.id) }, Modifier.fillMaxWidth()) { Text("Riprendi") }
        Spacer(Modifier.height(8.dp))
    } else if (ghost) Hint("Questo lavoro risulta in corso ma nessun calcolo sta girando (interrotto a metà): puoi chiuderlo o eliminarlo.")
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton({ ask = false }, Modifier.weight(1f), enabled = !busy) {
            Text(if (busy) "Arresto…" else if (ghost) "Chiudi" else "Ferma")
        }
        OutlinedButton({ ask = true }, Modifier.weight(1f), enabled = !busy) {
            Text("Ferma ed elimina", color = MaterialTheme.colorScheme.error)
        }
    }
    ask?.let { del ->
        AlertDialog(
            onDismissRequest = { ask = null },
            title = { Text(if (del) "Fermare ed eliminare?" else "Fermare il lavoro?") },
            text = { Text(if (del) "Il calcolo si interrompe e «${j.name}» viene cancellato con le sue foto. Non si può annullare."
                          else if (there) "«Ferma sul ${vm.remoteName(j.engine)}»: il calcolo si interrompe anche lì e passa al prossimo lavoro.\n" +
                              "«Solo qui»: il ${vm.remoteName(j.engine)} lo finisce, e lo ritrovi con «Riprendi»."
                          else "Il calcolo si interrompe subito. Le foto restano: potrai rifarlo da capo o eliminarlo." +
                              (if (j.stats != null) " Se c'era già un modello finito, torna quello." else "")) },
            confirmButton = { TextButton({ vm.stopJob(j.id, thenDelete = del); ask = null }) {
                Text(if (del) "Ferma ed elimina" else if (there) "Ferma sul ${vm.remoteName(j.engine)}" else "Ferma", color = MaterialTheme.colorScheme.error) } },
            dismissButton = {
                Row {
                    TextButton({ ask = null }) { Text("Continua") }
                    if (there && !del) TextButton({ vm.stopJob(j.id, alsoRemote = false); ask = null }) { Text("Solo qui") }
                }
            },
        )
    }
}

// ====================================================================== STORICO
@Composable
private fun HistoryScreen(vm: AppViewModel) {
    Column(Modifier.fillMaxSize()) {
        LibraryEntry(vm)
        HistoryList(vm)
    }
}

@Composable
private fun HistoryList(vm: AppViewModel) {
    val list = vm.jobs.values.sortedByDescending { it.created }
    if (list.isEmpty()) {
        Column(Modifier.fillMaxSize().padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center) {
            Icon(Ico.Cube, null, Modifier.size(56.dp), tint = MaterialTheme.colorScheme.primary)
            Spacer(Modifier.height(12.dp))
            Text("Nessun modello ancora", style = MaterialTheme.typography.titleMedium)
            Hint("Parti da «Nuovo» con una foto, oppure da «Immagini» con una descrizione.")
        }
        return
    }
    val fmt = remember { SimpleDateFormat("d MMM · HH:mm", Locale.ITALY) }
    val broken = remember(list) { vm.brokenCount() }
    var askClean by remember { mutableStateOf(false) }
    if (askClean) AlertDialog(
        onDismissRequest = { askClean = false },
        title = { Text("Pulire i lavori interrotti?") },
        text = { Text("Si eliminano i $broken lavori con errore o fermati (con le loro foto) e le cartelle rimaste a metà. " +
            "I modelli pronti e quelli in corso non si toccano.") },
        confirmButton = { TextButton({ vm.cleanBroken(); askClean = false }) { Text("Pulisci", color = MaterialTheme.colorScheme.error) } },
        dismissButton = { TextButton({ askClean = false }) { Text("Annulla") } },
    )
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        if (broken > 0) item(key = "pulisci") {
            OutlinedButton({ askClean = true }, Modifier.fillMaxWidth()) {
                Text("Pulisci lavori interrotti ($broken)", color = MaterialTheme.colorScheme.error)
            }
        }
        items(list, key = { it.id }) { j ->
            val thumb = remember(j.id, j.status) {
                runCatching {
                    listOf("prep.png", "input_0.jpg").map { vm.store.file(j.id, it) }.firstOrNull { it.exists() }?.let {
                        BitmapFactory.decodeFile(it.path, BitmapFactory.Options().apply { inSampleSize = 4 })?.asImageBitmap()
                    }
                }.getOrNull()
            }
            Card(
                Modifier.fillMaxWidth().clickable { vm.screen = Screen.Detail(j.id) },
                shape = MaterialTheme.shapes.large,
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            ) {
                Row(Modifier.padding(10.dp), verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        Modifier.size(64.dp).clip(RoundedCornerShape(14.dp)).background(MaterialTheme.colorScheme.surfaceVariant),
                        contentAlignment = Alignment.Center,
                    ) {
                        if (thumb != null) Image(thumb, null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
                        else Icon(Ico.Cube, null, Modifier.size(28.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    Column(Modifier.weight(1f).padding(horizontal = 12.dp)) {
                        Text(j.name, fontWeight = FontWeight.SemiBold, maxLines = 2)
                        Text("${fmt.format(Date(j.created))} · ${j.engineLabel}", style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                        j.stats?.dims?.takeIf { it.size == 3 }?.let { d ->
                            Text(d.joinToString(" × ") { "%.0f".format(Locale.ITALY, it) } + " mm",
                                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                    StatusPill(if (j.status == "error" && j.error?.startsWith("Fermato") == true) "stopped" else j.status)
                }
            }
        }
    }
}

// ====================================================================== IMPOSTAZIONI
@Composable
private fun GuideOpt(on: Boolean, set: (Boolean) -> Unit, label: String) =
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
        Switch(on, set); Spacer(Modifier.width(10.dp)); Text(label)
    }

@Composable
private fun ServerCode(code: String, where: String, onChange: (String) -> Unit) {
    OutlinedTextField(
        code, onChange, Modifier.fillMaxWidth().padding(top = 8.dp),
        label = { Text("Codice") }, placeholder = { Text("K7QM-4RTX") }, singleLine = true,
        supportingText = { Text("Lo mostra il server del $where quando parte. Si scrive una volta sola; con un server vecchio lascialo vuoto.") },
        keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Characters, autoCorrectEnabled = false, keyboardType = KeyboardType.Ascii),
    )
}

@Composable
private fun SettingsScreen(vm: AppViewModel) {
    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
        vm.lastCrash?.let { crash ->
            val ctxc = LocalContext.current
            Section("L'app si è chiusa l'ultima volta", Ico.Gear) {
                Text(crash.lineSequence().take(6).joinToString("\n"), style = MaterialTheme.typography.bodySmall,
                    fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace)
                Hint("Mandalo a chi ti aiuta con l'app: dice esattamente dove si è fermata.")
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 8.dp)) {
                    Button({
                        ctxc.startActivity(android.content.Intent.createChooser(android.content.Intent(android.content.Intent.ACTION_SEND).apply {
                            type = "text/plain"; putExtra(android.content.Intent.EXTRA_TEXT, crash)
                        }, "Invia l'errore a…"))
                    }) { Text("Condividi l'errore") }
                    OutlinedButton({ vm.clearCrash() }) { Text("Cancella") }
                }
            }
        }

        Section("Mac (motore di qualità)", Ico.Laptop) {
            OutlinedTextField(
                vm.macUrl, { vm.updateMacUrl(it) }, Modifier.fillMaxWidth(),
                label = { Text("Indirizzo del Mac") }, placeholder = { Text("192.168.1.23:8000") }, singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
            )
            ServerCode(vm.macCode, "Mac") { vm.updateMacCode(it) }
            Hint("È l'indirizzo che mostra l'icona «Foto3D server» sul Mac (o il vecchio start.sh). Fuori casa: indirizzo Tailscale del Mac. " +
                "Mentre calcola il Mac non va in stop da solo; un lavoro interrotto da un riavvio riparte da solo sul Mac.")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                Button({ vm.checkMac() }) { Text("Verifica") }
                Spacer(Modifier.width(12.dp))
                Text(vm.macMessage, style = MaterialTheme.typography.bodyMedium)
            }
        }

        Section("PC (motori privati)", Ico.Laptop) {
            OutlinedTextField(
                vm.pcUrl, { vm.updatePcUrl(it) }, Modifier.fillMaxWidth(),
                label = { Text("Indirizzo del PC (lo trova l'app)") }, placeholder = { Text("vuoto: premi Verifica") }, singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
            )
            ServerCode(vm.pcCode, "PC") { vm.updatePcCode(it) }
            Hint("Basta il codice, che si legge nella finestra del server sul PC: con «Verifica» l'app cerca il PC sulla rete e salva l'indirizzo. " +
                "Se il router lo cambia, lo ritrova da sola in casa e con la VPN. I motori del PC restano sul PC: " +
                "l'app manda solo le foto e riceve il modello.")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                Switch(vm.pcGpu, { vm.updatePcGpu(it) })
                Spacer(Modifier.width(10.dp))
                Text("Usa la scheda video del PC «a pezzi»", Modifier.weight(1f))
            }
            Hint("Il modello non sta nella scheda video: i suoi pezzi ci salgono uno alla volta. Molto più veloce del " +
                "solo processore. Se la scheda non basta, il PC rifà da solo sul processore. Spenta: sempre processore.")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                Button({ vm.checkPc(manual = true) }, enabled = !vm.pcBusy) { Text("Verifica") }
                Spacer(Modifier.width(8.dp))
                if (vm.pcOn == false) Button({ vm.turnPcOn() }, enabled = !vm.pcBusy) { Text("Accendi") }
                if (vm.pcOn == true) OutlinedButton({ vm.turnPcOff() }, enabled = !vm.pcBusy) { Text("Spegni") }
            }
            Text(vm.pcMessage, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(top = 6.dp))
            Hint("Accendi e Spegni riguardano il server dei motori, non il PC. Per accenderlo da qui attiva prima, su Wonderland Studio, " +
                "Foto → 3D → Dal telefono. Fuori casa serve la VPN accesa.")
            vm.pcAskOff?.let { why ->
                AlertDialog(
                    onDismissRequest = { vm.pcAskOff = null },
                    title = { Text("Spegnere lo stesso?") },
                    text = { Text("$why. Quello che è a metà riparte da capo alla prossima accensione.") },
                    confirmButton = { TextButton({ vm.turnPcOff(anyway = true) }) { Text("Spegni", color = MaterialTheme.colorScheme.error) } },
                    dismissButton = { TextButton({ vm.pcAskOff = null }) { Text("Lascia acceso") } },
                )
            }
        }

        Section("Informazioni e licenze") {
            Text("Foto3D", fontWeight = FontWeight.SemiBold)
            Hint("© 2026 Wonderland-Creation. Tutti i diritti riservati: l'app si può usare liberamente, " +
                "il codice non si può copiare, modificare o ridistribuire senza permesso scritto.")
            Hint("Tutto gira sul telefono: foto, immagini e modelli non vengono inviati a nessuno " +
                "(tranne al tuo Mac, se lo colleghi).")
            Hint("• TripoSR (3D sul telefono) – Stability AI e Tripo AI, licenza MIT.")
            Hint("• TripoSG (3D ad alta fedeltà sul telefono) – VAST-AI, licenza MIT. Lettore d'immagine DINOv2 (Meta), Apache 2.0.")
            Hint("• SDXS-512-DreamShaper (immagini) – licenza CreativeML OpenRAIL++-M: vietato usarlo per contenuti " +
                "illegali, per danneggiare o discriminare persone, per disinformazione o per sfruttare minori.")
            Hint("• ONNX Runtime (Microsoft) e three.js – licenza MIT. Scontorno: Google ML Kit.")
            Hint("• Depth Anything V2 Small e MediaPipe (viso e mani) – licenza Apache 2.0.")
            Hint("• Libreria pronta: Google Scanned Objects (CC-BY 4.0), Objaverse (CC0, CC-BY, CC-BY-SA; autori in " +
                "ATTRIBUZIONI.txt nella release), parti e testa deformabile generate con MakeHuman (CC0).")
            Hint("I modelli si scaricano dalla pagina Releases del progetto su GitHub, oppure dal proprio Mac.")
        }

        Section("TripoSG · alta fedeltà (telefono)", Ico.Cube) {
            Text(when {
                !vm.sgReady -> "TripoSG non installato"
                else -> "TripoSG installato ✓ · " + listOfNotNull("veloce".takeIf { vm.sg.hasFast }, "8 bit".takeIf { vm.sgHasQ8 },
                    "16 bit".takeIf { vm.sgHasQ16 }, "piena precisione".takeIf { vm.sgHasFull }).joinToString(" · ")
            }, fontWeight = FontWeight.SemiBold)
            Hint("Motore molto più preciso di TripoSR (VAST-AI, licenza MIT). Si scarica una volta, poi funziona senza rete.")
            Text("Qualità", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 6.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("bozza" to "Bozza", "normale" to "Normale", "alta" to "Alta", "massima" to "Massima").forEach { (k, l) ->
                    FilterChip(vm.sgPreset == k, { vm.applySgPreset(k) }, label = { Text(l) })
                }
            }
            Hint(when (vm.sgPreset) {
                "bozza" -> "Per provare la foto: 512 gettoni, 10 passi, 4 bit. Pochi minuti, dettagli grossolani."
                "normale" -> "1024 gettoni, 20 passi, 8 bit, griglia 257. Una sola variante."
                "alta" -> "Consigliata. 2048 gettoni, 30 passi, 8 bit, griglia 257. Misurata su 8 statue: fedele quanto " +
                    "le impostazioni ufficiali a 50 passi, in metà tempo."
                "massima" -> "2048 gettoni, 50 passi (come l'originale) con guida piena, 16 bit, griglia 513, 5 varianti. " +
                    "Molto lenta: lasciala lavorare in secondo piano."
                else -> "Personalizzata: hai cambiato a mano una delle voci qui sotto."
            })
            Text("Precisione del motore", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 6.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("q4" to "Veloce · 4 bit", "q8" to "Alta · 8 bit", "q16" to "Molto alta · 16 bit", "fp32" to "Massima · 32 bit").forEach { (k, l) ->
                    FilterChip(vm.sgPrec == k, { vm.updateSgPrec(k) }, label = { Text(l) })
                }
            }
            Hint(when (vm.sgPrec) {
                "q8" -> "Pesi a 8 bit per canale: forma praticamente uguale alla piena precisione con circa 1,6 GB di memoria. " +
                    "Consigliata con 12 GB di RAM."
                "q16" -> "Pesi a 16 bit per canale (~2,9 GB, metà della piena precisione): forma quasi identica alla piena " +
                    "precisione, i calcoli restano a 32 bit. Gira in modalità snella (niente seconda copia dei pesi, guida in due " +
                    "tempi). Se dopo un minuto la memoria non basta usa l'8 bit invece di farsi chiudere da Android."
                "fp32" -> "Pesi originali (~6 GB). L'app sceglie da sola: modalità normale se c'è memoria, altrimenti modalità " +
                    "snella (pesi letti dal file, niente seconda copia, guida in due tempi). Se la memoria non basta usa l'8 bit."
                else -> "Pesi a 4 bit: la più rapida, un po' meno fedele sui dettagli piccoli."
            })
            val tier = remember(vm.sgPrec, vm.sgReady, vm.sgHasQ8, vm.sgHasQ16, vm.sgHasFull, vm.sgFp32Crashed, vm.sgQ16Crashed, vm.sgQ8Crashed) { if (vm.sgReady) vm.sgPickTier().first else null }
            if (tier != null) Hint("Con la memoria libera adesso userebbe: ${tier.label}.")
            if (vm.sgFp32Crashed || vm.sgQ16Crashed || vm.sgQ8Crashed) Row(verticalAlignment = Alignment.CenterVertically) {
                Text(when {
                        vm.sgQ8Crashed -> "L'8 bit aveva chiuso l'app per memoria: ora si usa da solo il 4 bit."
                        vm.sgQ16Crashed -> "Il 16 bit aveva chiuso l'app per memoria: ora si usa da solo l'8 bit."
                        else -> "La piena precisione aveva chiuso l'app: ora si passa da sola al 16 o all'8 bit."
                     },
                    style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
                TextButton({ vm.retryFp32() }) { Text("Riprova") }
            }
            val sdl = vm.sgDl
            if (sdl != null) LinearProgressIndicator({ sdl }, Modifier.fillMaxWidth().padding(top = 8.dp))
            else if (vm.internetModel) Button({ vm.downloadSg() }, Modifier.padding(top = 8.dp)) {
                Text(when {
                    !vm.sgReady -> "Scarica TripoSG"
                    vm.sgPrec == "fp32" && !vm.sgHasFull -> "Scarica la piena precisione"
                    vm.sgPrec == "q8" && !vm.sgHasQ8 -> "Scarica la versione a 8 bit"
                    vm.sgPrec == "q16" && !vm.sgHasQ16 -> "Scarica la versione a 16 bit"
                    else -> "Riscarica / aggiorna TripoSG"
                })
            }
            if (vm.sgMsg.isNotBlank()) Hint(vm.sgMsg)
            Text("Finezza della forma (gettoni)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(512 to "512 · rapida", 1024 to "1024 · bilanciata", 2048 to "2048 · massima").forEach { (k, l) ->
                    FilterChip(vm.sgTokens == k, { vm.updateSgTokens(k) }, label = { Text(l) })
                }
            }
            Hint("Più gettoni = dettagli più piccoli, ma ogni passo costa di più (2048 ≈ 2,5× il tempo di 1024).")
            Text("Passi di generazione", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(10 to "10", 15 to "15", 20 to "20", 30 to "30", 50 to "50 · originale").forEach { (k, l) ->
                    FilterChip(vm.sgSteps == k, { vm.updateSgSteps(k) }, label = { Text(l) })
                }
            }
            Hint("Ogni passo rifinisce la forma; con questo tipo di modello 15 passi sono già molto vicini ai 50 originali.")
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                Switch(vm.sgShortCfg, { vm.updateSgShortCfg(it) })
                Spacer(Modifier.width(10.dp))
                Text("Guida solo nei primi passi (più veloce)")
            }
            Hint("La guida «con e senza foto» serve dove si decide la forma; negli ultimi passi si salta: quasi metà del calcolo in meno.")
            Text("Forme da provare (tiene la più fedele)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(1 to "1", 2 to "2", 3 to "3", 4 to "4").forEach { (k, l) ->
                    FilterChip(vm.sgTries == k, { vm.updateSgTries(k) }, label = { Text(l) })
                }
            }
            Hint("Con la stessa foto il motore dà ogni volta una forma diversa, e una può venire molto meglio delle altre. Qui le genera " +
                "tutte fino in fondo, le confronta con la foto e tiene la migliore. Il tempo si moltiplica: con 3 ci vuole il triplo, " +
                "va bene di notte. Se Android chiude l'app, «Riprendi» riparte dalla forma che manca. I voti finiscono nelle note del modello.")
            Text("Varianti (semi diversi)", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(1 to "×1", 3 to "×3", 5 to "×5").forEach { (k, l) ->
                    FilterChip(vm.sgVariants == k, { vm.updateSgVariants(k) }, label = { Text(l) })
                }
            }
            Hint("Ogni variante fa solo il primo 30% dei passi, poi si confronta la sua sagoma con la foto: prosegue solo la " +
                "migliore. ×3 costa circa il 60% di tempo in più di ×1. Dopo così pochi passi però la scelta è incerta: vale solo con " +
                "«TripoSG originale» spento, e «Forme da provare» sceglie molto meglio.")
            Text("Griglia della superficie", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(257 to "257", 385 to "385", 513 to "513").filter { it.first <= vm.sgMaxRes }.forEach { (k, l) ->
                    FilterChip(vm.sgRes == k, { vm.updateSgRes(k) }, label = { Text(l) })
                }
            }
            Hint("Calcolata a strati: fitta solo vicino alla superficie. Con «Rifinitura sulla superficie vera» i vertici " +
                "si posano sul modello esatto, più fini della griglia. Massimo consentito su questo telefono: ${vm.sgMaxRes}³.")
        }

        Section("Telefono (motore offline)", Ico.Phone) {
            Text(if (vm.phoneReady) "Modello TripoSR installato ✓" else "Modello non installato", fontWeight = FontWeight.SemiBold)
            Hint(if (vm.internetModel) "Si scarica una volta sola (circa 1,6 GB, meglio in Wi-Fi): da internet, senza Mac, " +
                    "oppure dal Mac. Poi il motore del telefono funziona sempre, anche senza rete."
                 else "Si scarica una volta dal Mac (circa 1,5 GB, in Wi-Fi). Prima lancia prepara_telefono.sh sul Mac.")
            Spacer(Modifier.height(8.dp))
            val dl = vm.modelDl
            if (dl != null) {
                LinearProgressIndicator({ dl }, Modifier.fillMaxWidth())
            } else {
                if (vm.internetModel) {
                    Button({ vm.downloadModel(fromInternet = true) }) {
                        Text(if (vm.phoneReady) "Riscarica il modello da internet" else "Scarica il modello da internet")
                    }
                    Spacer(Modifier.height(8.dp))
                }
                OutlinedButton({ vm.downloadModel() }, enabled = vm.macEngines != null) {
                    Text(if (vm.phoneReady) "Aggiorna modello dal Mac" else "Scarica modello dal Mac")
                }
            }
            if (vm.modelMsg.isNotBlank()) Hint(vm.modelMsg)

            Spacer(Modifier.height(16.dp))
            Text(if (vm.imagesReady) "Generatore di immagini installato ✓" else "Generatore di immagini non installato",
                fontWeight = FontWeight.SemiBold)
            Hint("SDXS (un solo passo, circa 1,4 GB): crea immagini dal testo sul telefono, senza internet.")
            val idl = vm.imageModelDl
            if (idl != null) LinearProgressIndicator({ idl }, Modifier.fillMaxWidth().padding(top = 8.dp))
            else {
                if (vm.imageModelOnline) Button({ vm.downloadImageModel() }, Modifier.padding(top = 8.dp)) {
                    Text(if (vm.imagesReady) "Riscarica il generatore" else "Scarica il generatore da internet")
                }
                OutlinedButton({ vm.downloadImageModel(fromMac = true) }, Modifier.padding(top = 8.dp), enabled = vm.macEngines != null) {
                    Text("Scarica il generatore dal Mac")
                }
            }
            if (vm.imagesReady && vm.imageModelOnline && vm.imageModelDl == null) {
                OutlinedButton({ vm.downloadImageHq() }, Modifier.padding(top = 8.dp)) {
                    Text(if (vm.imagesHqReady) "Decoder di qualità installato ✓ (riscarica)" else "Scarica il decoder di qualità (~200 MB)")
                }
                Hint("Facoltativo: stesse immagini, ma molto più nitide (occhi, scritte, texture).")
                OutlinedButton({ vm.downloadImageLcm() }, Modifier.padding(top = 8.dp)) {
                    Text(if (vm.imagesLcmReady) "Generatore qualità installato ✓ (riscarica)" else "Scarica il generatore qualità (~1 GB)")
                }
                Hint("Facoltativo: un secondo motore (Stable Diffusion 1.5 + LCM, 4–8 passi). Immagini molto più coerenti, " +
                    "ma circa un minuto per immagine invece di pochi secondi. In Wi-Fi.")
            }
            if (vm.imageModelOnline) {
                val mdl = vm.mvDl
                if (mdl != null) LinearProgressIndicator({ mdl }, Modifier.fillMaxWidth().padding(top = 8.dp))
                else OutlinedButton({ vm.downloadMultiView() }, Modifier.padding(top = 8.dp)) {
                    Text(if (vm.mvReady) "Motore sei viste installato ✓ (riscarica)" else "Scarica il motore sei viste (~2 GB)")
                }
                Hint("Facoltativo: da un'immagine crea la stessa figura vista da davanti, dai lati e da dietro (MV-Adapter, " +
                    "Apache-2.0). Lento: diversi minuti per le sei viste. Le viste servono anche al 3D come foto in più.")
                if (vm.mvMsg.isNotBlank()) Hint(vm.mvMsg)
            }
            if (vm.imageModelMsg.isNotBlank()) Hint(vm.imageModelMsg)

            Spacer(Modifier.height(16.dp))
            Text("Risoluzione del volume", fontWeight = FontWeight.SemiBold)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(128 to "128 · veloce", 160 to "160 · bilanciata", 192 to "192 · dettaglio", 224 to "224 · massimo").forEach { (r, l) ->
                    FilterChip(vm.resolution == r, { vm.setRes(r) }, label = { Text(l) })
                }
            }
            Hint("Più alta = superfici più fini ma calcolo più lungo (192 ≈ 2× il tempo di 160, 224 ≈ 3×).")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.photoColors, { vm.updatePhotoColors(it) })
                Spacer(Modifier.width(10.dp))
                Text("Colori dalla foto vera")
            }
            Hint("La parte del modello che si vede nelle foto prende i colori nitidi delle foto (occhi, scritte, motivi). " +
                "Con più foto dello stesso oggetto (lati, retro) si colorano anche fianchi e retro: il lato di ogni foto lo trova da solo.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.fitSilhouette, { vm.updateFitSilhouette(it) })
                Spacer(Modifier.width(10.dp))
                Text("Sagoma fedele alle foto")
            }
            Hint("Il motore tende a «gonfiare» i contorni: il volume viene rifilato sul profilo vero delle foto " +
                "(con più foto, da più lati). Toglie solo l'eccesso; se l'allineamento non torna, non tocca niente.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.enhanceInput, { vm.updateEnhanceInput(it) })
                Spacer(Modifier.width(10.dp))
                Text("Prepara la foto per il motore")
            }
            Hint("Prima del 3D: chiude i buchi piccoli dello scontorno, toglie l'alone dello sfondo ai bordi " +
                "e riduce la foto senza scalini. I colori non si toccano. Vale per tutti i motori " +
                "del telefono; cosa ha fatto lo trovi nella diagnosi del modello.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.delightPhotos, { vm.updateDelight(it) }, enabled = vm.photoColors)
                Spacer(Modifier.width(10.dp))
                Text("Togli ombre e riflessi delle foto")
            }
            Hint("Pareggia la luce a grande scala (ombre, zone bruciate) e lascia i dettagli: il colore resta quello del materiale.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(vm.autoParts, { vm.updateAutoParts(it) })
                Text("Testa e mani a parte in automatico")
            }
            Hint("Spuntato: dopo ogni generazione col telefono rifà da sola testa e mani (e stacca la testa se è scelto). " +
                "Non spuntato: lo fai tu dalla pagina del modello quando vuoi.")
            Text("Profilo di stampa nel 3MF", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("standard" to "Standard", "miniatura" to "Miniatura", "dettaglio" to "Dettaglio", "rapida" to "Rapida").forEach { (k, l) ->
                    FilterChip(vm.printProfile == k, { vm.updatePrintProfile(k) }, label = { Text(l) })
                }
            }
            Hint(when (vm.printProfile) {
                "miniatura" -> "Strati 0,08 mm, 3 pareti, supporti ad albero. In Bambu Studio scegli l'ugello 0,2 per il massimo."
                "dettaglio" -> "Strati 0,12 mm, 3 pareti, supporti ad albero: buon compromesso con l'ugello 0,4."
                "rapida" -> "Strati 0,24 mm, 2 pareti, supporti ad albero: prove veloci."
                else -> "Nessuna impostazione nel file: decide il programma di stampa."
            } + " Vale per i 3MF creati da ora (Bambu Studio e Orca lo leggono).")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.pureTripoSG, { vm.updatePureTripoSG(it) })
                Spacer(Modifier.width(10.dp))
                Text("TripoSG originale (consigliato)")
            }
            Hint("La forma esce dal motore e resta così: niente ritocchi alla foto, profondità stimata, testa adattata, mani, " +
                "scalpello o rifilo. Restano colori, misura, riempimento dei gusci e chiusura per la stampa. Spegnilo per provare le passate in più.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.solidShells, { vm.updateSolidShells(it) })
                Spacer(Modifier.width(10.dp))
                Text("Riempi i gusci vuoti (consigliato)")
            }
            Hint("TripoSG a volte fa una buccia vuota più sottile della griglia: teste senza fronte o nuca, pezzi che non si stampano. " +
                "Così le pareti perse si ritrovano, l'interno diventa pieno e le lamiere aperte (carrozzerie, vestiti) prendono uno spessore stampabile. Tazze, vasi e finestre restano aperti; campane e paralumi " +
                "(aperti solo sotto) no: per quelli spegnilo. Vale anche con «Rielabora» sui modelli già fatti.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.cleanNape, { vm.updateCleanNape(it) })
                Spacer(Modifier.width(10.dp))
                Text("Togli il viso sulla nuca (consigliato)")
            }
            Hint("Nei ritratti TripoSG a volte rifà occhi e occhiali anche dietro la testa, dove la foto non vede. L'app guarda la nuca e, se ci trova un viso, " +
                "la riporta liscia; con «Forme da provare» quella forma perde punti. Vale anche con «Rielabora» sui modelli già fatti.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.sideDepth, { vm.updateSideDepth(it) })
                Spacer(Modifier.width(10.dp))
                Text("Profondità dalle foto di lato (in prova)")
            }
            Hint("Da una foto sola il motore si inventa quanto è profondo il soggetto. Con una foto nel riquadro Sinistra o Destra la forma " +
                "si allunga o si accorcia finché la sagoma di lato combacia; se non combacia bene resta com'è.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.faceShape, { vm.updateFaceShape(it) })
                Spacer(Modifier.width(10.dp))
                Text("Fisionomia della foto nei modelli a colori")
            }
            Hint("Per i modelli del telefono, del PC e del Mac. Prima di rifare occhi, naso e bocca, l'app confronta i punti del viso della foto con quelli del modello, visto dallo stesso lato, e ne corregge " +
                "la forma: larghezza del viso, mascella, mento, distanza degli occhi, e di profilo quanto sporge il naso e quanto rientrano gli occhi. Asimmetrie, rughe e barba restano. Se il viso non " +
                "viene più vicino alla foto, o nella foto non si vede, resta com'era. Nel visore, in Strumenti, si possono accendere i punti del viso con le misure. Si vede nei file GLB; nel modello da " +
                "stampare solo con l'interruttore qui sotto. Sul telefono servono gli «aiuti per la forma».")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.layeredEyes, { vm.updateLayeredEyes(it) })
                Spacer(Modifier.width(10.dp))
                Text("Occhi a strati nei modelli a colori")
            }
            Hint("Per i modelli del telefono, del PC e del Mac. Il motore dipinge gli occhi su una superficie impastata: così diventano veri, con l'iride " +
                "incassata sotto la cornea trasparente, la pupilla, le palpebre, le ciglia e le sopracciglia a peli; forma, colore e sguardo vengono dalla foto. Gli occhiali hanno " +
                "lenti di vetro con la tinta della foto, e sotto gli occhi ci sono. Occhi chiusi o troppo piccoli restano com'erano. Si vedono nei file GLB, anche dopo Clean Studio e " +
                "Statua; nel modello da stampare solo con l'interruttore qui sotto. Sul telefono servono gli «aiuti per la forma».")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.realNose, { vm.updateRealNose(it) })
                Spacer(Modifier.width(10.dp))
                Text("Naso vero nei modelli a colori")
            }
            Hint("Per i modelli del telefono, del PC e del Mac. Il motore fa la punta tonda e dipinge le narici di scuro: così punta, ali e dorso hanno la forma di un naso vero, larghi e storti come nella foto, " +
                "le narici sono cave, ognuna aperta come nella foto, e i pori sono più larghi e lucidi sulla punta e sulle ali. Un naso coperto (mano, mascherina) o visto troppo di lato " +
                "resta com'era. Si vede nei file GLB, anche dopo Clean Studio e Statua; nel modello da stampare solo con l'interruttore qui sotto. Sul telefono servono gli «aiuti per la forma».")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.realMouth, { vm.updateRealMouth(it) })
                Spacer(Modifier.width(10.dp))
                Text("Bocca vera nei modelli a colori")
            }
            Hint("Per i modelli del telefono, del PC e del Mac. Il motore dipinge la bocca su una superficie impastata: così le labbra hanno la forma di una bocca vera, con contorno, posa e colore della foto, i solchi e " +
                "l'umido dove servono. Se è aperta ci sono anche denti, gengive, lingua e palato. Una bocca coperta (fiori, mano, mascherina) o troppo " +
                "piccola resta com'era. Si vede nei file GLB, anche dopo Clean Studio e Statua; nel modello da stampare solo con l'interruttore qui sotto. Sul telefono servono gli «aiuti per la forma».")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.realEars, { vm.updateRealEars(it) })
                Spacer(Modifier.width(10.dp))
                Text("Orecchie vere nei modelli a colori")
            }
            Hint("Per i modelli del telefono, del PC e del Mac. Il motore fa una gobba con le pieghe dipinte: così l'orecchio ha elice, conca, trago e lobo veri. Posto, misura, inclinazione e sporgenza sono quelli " +
                "del modello, uno per lato; le pieghe sono di un orecchio medio, perché dalla foto non si leggono. Se è coperto da capelli o da un cappello resta com'era. Si vede nei file GLB; nel modello da stampare solo con l'interruttore qui sotto. Sul telefono " +
                "servono gli «aiuti per la forma».")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.realHair, { vm.updateRealHair(it) })
                Spacer(Modifier.width(10.dp))
                Text("Capelli, barba e baffi a ciocche")
            }
            Hint("Per i modelli del telefono, del PC e del Mac. Sopra alla massa liscia del motore crescono ciocche vere, che seguono il verso che si vede sul modello e ne prendono il colore. La barba si fa solo se " +
                "nella foto c'è, corta o lunga a seconda di quanto si vede; la lunghezza dei peli è una stima. Si vede nei file GLB; nel modello da stampare solo con l'interruttore qui sotto. Sul telefono servono gli «aiuti per la forma» e " +
                "qualche secondo in più.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.facePrint, { vm.updateFacePrint(it) }, enabled = vm.layeredEyes || vm.realNose || vm.realMouth || vm.realEars || vm.realHair || vm.faceShape)
                Spacer(Modifier.width(10.dp))
                Text("Anche nel modello da stampare")
            }
            Hint("Le parti accese qui sopra vengono fuse anche nella forma di STL e 3MF, in un pezzo solo e chiuso: narici cave ma poco profonde, labbra vere (coi denti attaccati se la bocca è aperta), " +
                "palpebre e occhi in rilievo con l'iride incisa, orecchie con le pieghe, capelli e barba a ciocche scolpite, larghe quanto basta a un ugello; niente ciglia né cornee, che una stampante non può fare. Rende sui busti e sulle teste; su una figura intera il viso è troppo piccolo " +
                "per vedersi. Vale dai prossimi modelli; su quelli già fatti si mette, o si toglie, da Esporta.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.headsPick != "no", { vm.updateHeads(if (it) "auto" else "no") })
                Spacer(Modifier.width(10.dp))
                Text("Teste a parte (visi piccoli nella foto)")
            }
            Hint("Si sceglie anche nella schermata Nuovo, sotto il motore, lavoro per lavoro. In una foto con il corpo o con più persone ogni viso è piccolo per il motore, e TripoSR lo fa piatto. Così ogni testa piccola " +
                "si ritaglia dalla foto a piena risoluzione, il motore la genera da sola e l'app la rimette al suo posto: viso " +
                "molto più fedele. Vale per TripoSG e per TripoSR. Costa una generazione in più per persona. Con TripoSR la griglia " +
                "si infittisce da sola e le teste di profilo si rifanno con la testa deformabile. Vale anche per i motori del PC e del Mac, con il " +
                "server aggiornato: lì la testa nuova si scarta se torna peggio con la foto. " +
                "Serve scaricare gli aiuti (punti del viso).")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.normalRelief, { vm.updateNormalRelief(it) })
                Spacer(Modifier.width(10.dp))
                Text("Rilievo dalle normali (IA)")
            }
            Hint("Una rete (MoGe-2) stima dalla foto le normali della superficie, " +
                "ogni viso anche da solo ad alta risoluzione; la mesh si scolpisce finché coincidono: occhi, labbra, " +
                "pieghe e capelli veri, dove la foto li vede. Le stesse normali dicono da che altezza e distanza è stata scattata la " +
                "foto, così anche i colori cadono al posto giusto. Serve scaricare gli aiuti.")
            if (vm.normalRelief) {
                Text("Forza del rilievo: ${(vm.normalStrength * 100).toInt()}%", style = MaterialTheme.typography.bodyMedium)
                Slider(vm.normalStrength, { vm.updateNormalStrength(it) }, valueRange = 0.2f..1f)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.refineSurface, { vm.updateRefine(it) })
                Spacer(Modifier.width(10.dp))
                Text("Rifinitura sulla superficie vera")
            }
            Hint("Dopo la griglia, ogni punto della superficie viene riportato dove il modello la vede davvero: " +
                "dettagli più netti e niente «scalini», al costo di qualche secondo in più. Vale anche per «Rielabora».")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.sculptSurface, { vm.updateSculpt(it) }, enabled = vm.refineSurface)
                Spacer(Modifier.width(10.dp))
                Text("Scalpello: spigoli vivi")
            }
            Hint("Dopo la rifinitura chiede al modello le normali vere e porta ogni punto dove i piani della superficie si " +
                "incontrano (come il Dual Contouring): spigoli, angoli e bordi tornano netti invece che arrotondati, " +
                "e non si fa più la levigatura finale che li cancellava. Serve «Rifinitura sulla superficie vera».")
            Text("Dettaglio dalla foto: " + if (vm.photoDetail <= 0f) "spento" else "${(vm.photoDetail * 100).toInt()}%",
                Modifier.padding(top = 8.dp))
            Slider(vm.photoDetail, { vm.updatePhotoDetail(((it * 20).toInt() / 20f)) }, valueRange = 0f..1f, enabled = vm.refineSurface && vm.sculptSurface)
            Hint("Scolpisce il rilievo fine (pieghe, incisioni, lineamenti) dalle ombre della foto principale, solo dove la " +
                "foto vede il pezzo. 60% = il rilievo nella misura che le ombre indicano, 100% = accentuato. I cambi di " +
                "colore (disegni, scritte) si riconoscono e non diventano rilievo. Di serie è spento: con il rilievo dalle " +
                "normali della foto acceso non aggiunge niente.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.shadeExclude, { vm.updateShadeExclude(it) }, enabled = vm.refineSurface && vm.sculptSurface && vm.photoDetail > 0f)
                Spacer(Modifier.width(10.dp))
                Text("Disegni e scritte non diventano rilievo")
            }
            Hint("Riconosce i cambi di colore e i salti netti di luminosità e non li legge come ombre. Spegnilo solo su " +
                "oggetti di un colore solo, se vedi sparire rilievo vero (legno, tessuto, venature).")
            Text("Riduzione del rumore", Modifier.padding(top = 8.dp))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("Spenta", "Automatica", "Sempre").forEachIndexed { i, label ->
                    FilterChip(vm.shadeDenoise == i, { vm.updateShadeDenoise(i) }, { Text(label) },
                        enabled = vm.refineSurface && vm.sculptSurface && vm.photoDetail > 0f)
                }
            }
            Hint("Per foto in poca luce: il rumore del sensore non diventa rilievo «sabbioso». Automatica = solo se la " +
                "foto principale è stata scattata da ISO 1600 in su (più forte da 3200). Sempre = anche con buona luce, " +
                "a costo di un dettaglio un po' più morbido.")
            Text("Somiglianza: lineamenti accentuati " + if (vm.likenessExaggerate <= 0f) "spento" else "${(vm.likenessExaggerate * 100).toInt()}%",
                Modifier.padding(top = 8.dp))
            Slider(vm.likenessExaggerate, { vm.updateLikenessExaggerate(((it * 20).toInt() / 20f)) }, valueRange = 0f..0.6f)
            Hint("Per «Somiglianza: busto» e «mini figura». Accentua ciò che distingue il viso dal viso medio (naso, mento, " +
                "zigomi) senza cambiare la grandezza della testa: un 20–30% rende la statuina più riconoscibile, oltre " +
                "diventa caricatura. 0 = come la foto.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.likenessFaceDetail, { vm.updateLikenessFaceDetail(it) })
                Spacer(Modifier.width(10.dp))
                Text("Somiglianza: dettaglio del viso dai 468 punti")
            }
            Hint("Naso, zigomi e bocca presi dai punti del viso oltre le forme medie della testa. Si applica solo se " +
                "avvicina davvero il viso alla foto. Spento = testa più liscia e generica.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.reportShot, { vm.updateReportShot(it) })
                Spacer(Modifier.width(10.dp))
                Text("Dati dello scatto nel rapporto")
            }
            Hint("ISO, tempo, diaframma, flash e formato di ogni foto nel «Copia rapporto»: servono a capire se un " +
                "risultato scarso dipende dalla foto o dal calcolo. Non contengono posizione né data.")
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(vm.livePreview, { vm.updateLivePreview(it) })
                Spacer(Modifier.width(10.dp))
                Text("Anteprima dal vivo della forma")
            }
            Hint("Ogni 8 passi mostra la forma che sta emergendo. Costa qualche secondo per anteprima e si salta da sola " +
                "se la memoria libera è poca.")
            var bgOk by remember { mutableStateOf(vm.backgroundAllowed) }
            val bgLauncher = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) {
                bgOk = vm.backgroundAllowed
            }
            OutlinedButton({ runCatching { bgLauncher.launch(vm.backgroundIntent()) } }, Modifier.padding(top = 8.dp), enabled = !bgOk) {
                Text(if (bgOk) "Calcolo in secondo piano consentito ✓" else "Consenti il calcolo a schermo spento")
            }
            Hint("Toglie l'ottimizzazione della batteria per Foto3D, così il telefono non la ferma durante un calcolo lungo. " +
                "Sugli Xiaomi conviene anche: Impostazioni → App → Foto3D → Risparmio batteria → «Nessuna restrizione».")
        }

        Section("Guida della forma", Ico.Cube) {
            Text(if (vm.aiutiReady) "Aiuti installati ✓" else "Aiuti non installati", fontWeight = FontWeight.SemiBold)
            Hint("Dopo il motore la forma si completa con la foto: la testa dai punti 3D del viso, le mani dai loro 21 punti " +
                "(MediaPipe). Vale per TripoSR e per TripoSG con «TripoSG originale» spento. " +
                "Circa 110 MB da scaricare una volta, licenze Apache 2.0, poi tutto offline.")
            val adl = vm.aiutiDl
            if (adl != null) LinearProgressIndicator({ adl }, Modifier.fillMaxWidth().padding(top = 8.dp))
            else if (vm.internetModel) Button({ vm.downloadAiuti() }, Modifier.padding(top = 8.dp)) {
                Text(if (vm.aiutiReady) "Riscarica / aggiorna gli aiuti" else "Scarica gli aiuti")
            }
            if (vm.aiutiMsg.isNotBlank()) Hint(vm.aiutiMsg)
            if (vm.aiutiReady) Hint(if (OfflineSegmenter.available)
                "Scontorno offline (ISNet) installato ✓: se ML Kit non c'è o non trova il soggetto, lo fa lui, senza rete."
                else "Scontorno offline non installato: «Riscarica / aggiorna gli aiuti» scarica solo lui (~180 MB). " +
                    "Serve se Google Play services manca o non c'è rete al primo uso.")
            if (vm.aiutiReady) Hint(if (HairSegmenter.available(LocalContext.current))
                "Capelli a parte ✓: nei modelli di persone il 3MF ha i capelli dipinti per il filamento 2."
                else "Capelli a parte non installati: arrivano con «Riscarica / aggiorna gli aiuti» (meno di 1 MB).")
            GuideOpt(vm.guideDepth, { vm.updateGuideDepth(it) }, "Davanti dalla profondità della foto (di solito peggiora)")
            GuideOpt(vm.guideFace, { vm.updateGuideFace(it) }, "Viso fine (478 punti, con la profondità)")
            GuideOpt(vm.guideHands, { vm.updateGuideHands(it) }, "Dita separate (e mani fini, con la profondità)")
            GuideOpt(vm.guideLib, { vm.updateGuideLib(it) }, "Retro dal modello della libreria (di solito peggiora)")
            GuideOpt(vm.guideHandParts, { vm.updateGuideHandParts(it) }, "Mani ricostruite dai 21 punti (in prova)")
            GuideOpt(vm.guideHead, { vm.updateGuideHead(it) }, "Testa completa dai punti del viso")
            Hint("La testa si completa solo se il motore ne ha fatta una parte (viso a maschera, nuca vuota) o se il bordo della foto la " +
                "taglia: aggiunge soltanto, i capelli restano. Le mani ricostruite sono spente di serie: escono ossute, di solito è meglio quella del motore. " +
                "Profondità e retro dalla libreria sono spenti di serie: misurati su forme note, quasi sempre allontanano il pezzo da quello vero.")
            Text("Forza della profondità: ${(vm.guideStrength * 100).toInt()}%", style = MaterialTheme.typography.labelLarge,
                modifier = Modifier.padding(top = 10.dp))
            Slider(vm.guideStrength, { vm.updateGuideStrength(((it * 20).toInt() / 20f)) }, valueRange = 0.3f..0.9f)
            Hint("Più alta = il davanti segue di più la foto (rilievi più marcati, anche gli errori della stima). " +
                "Il retro dalla libreria si usa solo se la somiglianza è almeno «discreta».")
        }

        Section("Velocità di TripoSG") {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(vm.accel == "cpu", { vm.updateAccel("cpu") }, label = { Text("CPU") })
                FilterChip(vm.accel == "xnnpack", { vm.updateAccel("xnnpack") }, label = { Text("XNNPACK (sperimentale)") })
            }
            Hint("XNNPACK usa codice ARM ottimizzato per le moltiplicazioni: su alcuni telefoni è più veloce, su altri uguale. " +
                "Prova un modello con ognuna e confronta i tempi nel rapporto di prova. Se non parte, si torna alla CPU da solo.")
        }

        Section("Informazioni") {
            Text("Foto3D genera modelli 3D da foto. Con il Mac usa TRELLIS.2, sul telefono TripoSR. " +
                "Tutto gira sui tuoi dispositivi: nessun account, nessuna chiave, nessun dato in cloud. " +
                "Lo scontorno usa ML Kit di Google, che lavora sul telefono.",
                style = MaterialTheme.typography.bodyMedium)
        }

        // firma in fondo alle opzioni
        Column(Modifier.fillMaxWidth().padding(top = 24.dp, bottom = 16.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text("App di Nik Wonderland", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold,
                color = MaterialTheme.colorScheme.primary)
            Text("Foto3D · versione ${it.nik.foto3d.BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun LibraryEntry(vm: AppViewModel) {
    Card(
        Modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, top = 12.dp).clickable { vm.screen = Screen.Library },
        shape = MaterialTheme.shapes.large,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer),
    ) {
        Row(Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Ico.Stack, null, tint = MaterialTheme.colorScheme.primary)
            Column(Modifier.padding(start = 12.dp).weight(1f)) {
                Text("Libreria", fontWeight = FontWeight.SemiBold)
                Text("${vm.libItems.size} modelli veri da cui attingere", style = MaterialTheme.typography.bodySmall)
            }
            Text("Apri", color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.SemiBold)
        }
    }
}


/** A che punto è il lavoro sul Mac o sul PC: fasi (invio, coda, calcolo, download), percentuale, tempo trascorso e quanto manca. */
@Composable
private fun MacRunInfo(vm: AppViewModel, j: it.nik.foto3d.data.Job) {
    var now by remember { mutableStateOf(System.currentTimeMillis()) }
    LaunchedEffect(j.id) { while (true) { kotlinx.coroutines.delay(1000); now = System.currentTimeMillis() } }
    val r = vm.macRun[j.id] ?: return
    val elapsed = ((now - r.startedAt) / 1000).toInt().coerceAtLeast(0)
    val overall = vm.macOverall(j.id)
    val left = vm.macRemaining(j.id)
    val line = buildString {
        overall?.let { append("${(it * 100).toInt()}% · ") }
        append("in corso da ${AppViewModel.fmtTime(elapsed)}")
        when {
            r.unreachableSince > 0 -> append(" · in attesa del ${vm.remoteName(j.engine)}")
            left != null && left > 0 -> append(" · mancano circa ${AppViewModel.fmtTime(AppViewModel.roundEta(left))}")
            left == null && r.stage == 2 -> append(" · tempo rimanente: lo stimo dopo il primo lavoro finito con questo motore")
        }
    }
    Spacer(Modifier.height(8.dp))
    Text(line, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
    val rn = vm.remoteName(j.engine)
    if (r.sent > 1) Hint("Foto rimandate da sole ${r.sent - 1} ${if (r.sent == 2) "volta" else "volte"}: il $rn aveva perso il lavoro.")
    Spacer(Modifier.height(6.dp))
    val stageSecs = ((now - r.stageStart) / 1000).toInt().coerceAtLeast(0)
    val names = listOf("Invio foto al $rn", "In coda sul $rn", "Calcolo sul $rn", "Scarico il modello")
    names.forEachIndexed { i, n ->
        val cur = i == r.stage
        val done = i < r.stage
        val detail = when {
            !cur -> ""
            i == 0 -> r.stagePct?.let { " — ${(it * 100).toInt()}%" } ?: ""
            i == 1 -> if (r.queuePos > 0) " — posizione ${r.queuePos}" else ""
            i == 2 -> (r.serverStep.takeIf { it.isNotBlank() }?.let { " — $it" } ?: "") +
                (r.stagePct?.let { " · ${(it * 100).toInt()}%" } ?: "") + " · ${AppViewModel.fmtTime(r.elapsedS ?: stageSecs)}"
            else -> r.stagePct?.let { " — ${(it * 100).toInt()}%" } ?: ""
        }
        if (i == 1 && !cur) return@forEachIndexed  // la coda si mostra solo se il lavoro aspetta davvero
        Text((if (cur) "▶ " else if (done) "✓ " else "○ ") + n + detail,
            style = MaterialTheme.typography.bodySmall,
            fontWeight = if (cur) FontWeight.SemiBold else FontWeight.Normal,
            color = if (cur) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** A che punto è il calcolo sul telefono: tempo trascorso, quota della fase, durata tipica, fasi fatte e in corso. */
@Composable
private fun RunInfo(vm: AppViewModel, j: it.nik.foto3d.data.Job, p: Float) {
    var now by remember { mutableStateOf(System.currentTimeMillis()) }
    // memoria dal vivo (app e libera per Android), come l'indicatore della RAM di Modly: si vede arrivare il limite
    var mem by remember { mutableStateOf(vm.memNow()) }
    LaunchedEffect(j.id) {
        var tick = 0
        while (true) {
            kotlinx.coroutines.delay(1000); now = System.currentTimeMillis()
            if (++tick % 2 == 0) mem = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { vm.memNow() }
        }
    }
    val phases = vm.phases[j.id].orEmpty()
    val elapsed = ((now - vm.runStart(j.id)) / 1000).toInt().coerceAtLeast(0)
    val typical = vm.typicalSeconds(j)
    val line = buildString {
        append("In corso da ${AppViewModel.fmtTime(elapsed)}")
        if (p > 0f) append(" · questa fase al ${(p * 100).toInt()}%")
        if (typical != null) {
            append(" · di solito ~${AppViewModel.fmtTime(typical)}")
            val left = typical - elapsed
            if (left > 30) append(" (mancano circa ${AppViewModel.fmtTime(left)})")
        }
    }
    Spacer(Modifier.height(8.dp))
    Text(line, style = MaterialTheme.typography.bodyMedium)
    if (j.isPhone) {
        val (appMb, freeMb) = mem
        Text("Memoria: app %,d MB · libera %,d MB".format(Locale.ITALY, appMb, freeMb) + if (freeMb < 800) " · quasi finita" else "",
            style = MaterialTheme.typography.bodySmall,
            color = if (freeMb < 800) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
    }
    if (phases.isNotEmpty()) {
        Spacer(Modifier.height(6.dp))
        phases.forEachIndexed { i, ph ->
            val secs = (((ph.end ?: now) - ph.start) / 1000).toInt().coerceAtLeast(0)
            val current = ph.end == null
            Text((if (current) "▶ " else "✓ ") + "${i + 1}. ${ph.name} — ${AppViewModel.fmtTime(secs)}",
                style = MaterialTheme.typography.bodySmall,
                fontWeight = if (current) FontWeight.SemiBold else FontWeight.Normal,
                color = if (current) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}
