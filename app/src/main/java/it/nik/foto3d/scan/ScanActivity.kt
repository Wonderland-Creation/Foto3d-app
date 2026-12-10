@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package it.nik.foto3d.scan

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.provider.MediaStore
import android.view.MotionEvent
import android.view.WindowManager
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.FileProvider
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Session
import it.nik.foto3d.MainActivity
import it.nik.foto3d.ui.Foto3DTheme
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.concurrent.thread
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** Stato dello scanner mostrato sopra la camera (aggiornato dal thread principale). */
class ScanUi(private val act: ComponentActivity) {
    var phase by mutableStateOf("aim")          // aim · scan · work · done · error
    var msg by mutableStateOf("Avvio della camera…")
    var warn by mutableStateOf("")
    var frames by mutableIntStateOf(0)
    var fused by mutableIntStateOf(0)
    var cov by mutableStateOf(IntArray(Coverage.AZ * Coverage.EL))
    var share by mutableStateOf(0f)
    var here by mutableStateOf<Pair<Int, Int>?>(null)
    var work by mutableStateOf(0f)
    var result by mutableStateOf("")
    var hasPlane by mutableStateOf(false)

    var canUndo by mutableStateOf(false)

    fun update(m: String, w: String, nk: Int, c: IntArray, s: Float, fr: Int, h: Pair<Int, Int>?) {
        if (phase != "aim" && phase != "adjust" && phase != "scan" && phase != "paused") return
        msg = m; warn = w; frames = nk; cov = c; share = s; fused = fr; here = h
    }
    fun started(plane: Boolean, depth: Boolean) {
        phase = "scan"; hasPlane = plane
        if (!depth) warn = "Profondità di ARCore non disponibile: la forma verrà dalla fotogrammetria. Gira piano e fai tante foto, l'oggetto deve avere trama"
    }
    fun stageChanged(st: ScanEngine.Stage, snaps: Int) {
        if (phase == "work" || phase == "done" || phase == "error") return
        phase = when (st) {
            ScanEngine.Stage.AIM -> "aim"; ScanEngine.Stage.ADJUST -> "adjust"
            ScanEngine.Stage.SCAN -> "scan"; ScanEngine.Stage.PAUSED -> "paused"
        }
        canUndo = snaps > 0 || st == ScanEngine.Stage.SCAN
    }
    fun toast(t: String) = Toast.makeText(act, t, Toast.LENGTH_SHORT).show()
}

/**
 * Scanner 3D: ARCore (posizione della camera in scala vera + profondità) con fusione volumetrica in tempo reale.
 * Si vede crescere la superficie sopra l'oggetto, colorata da rosso (poco vista) a verde (vista bene), con una
 * cupola che mostra i lati già fotografati e un suggerimento su dove girare. Alla fine: modello chiuso in mm
 * (PLY con colori + STL) e foto con pose per la fotogrammetria densa.
 */
class ScanActivity : ComponentActivity() {
    private lateinit var ui: ScanUi
    private lateinit var engine: ScanEngine
    private var glView: GLSurfaceView? = null
    private var session: Session? = null
    private var installAsked = false
    private val outDir by lazy {
        File(filesDir, "scans/" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.ITALY).format(Date())).also { it.mkdirs() }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        ui = ScanUi(this)
        engine = ScanEngine(ui, outDir)
        setContent { Foto3DTheme { Screen() } }
    }

    override fun onResume() {
        super.onResume()
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 7); return
        }
        if (ui.phase == "work" || ui.phase == "done") return
        if (session == null) {
            try {
                when (ArCoreApk.getInstance().requestInstall(this, !installAsked)) {
                    ArCoreApk.InstallStatus.INSTALL_REQUESTED -> { installAsked = true; return }
                    else -> {}
                }
                val s = Session(this)
                engine.depthSupported = ScanEngine.configure(s)
                session = s
                engine.session = s
            } catch (e: Exception) {
                ui.phase = "error"
                ui.msg = "ARCore non disponibile su questo telefono (${e.javaClass.simpleName}). " +
                    "Serve «Google Play Services per AR» dal Play Store."
                return
            }
        }
        try { session?.resume() } catch (e: Exception) { ui.phase = "error"; ui.msg = "Camera non disponibile: ${e.message}"; return }
        glView?.onResume()
    }

    override fun onPause() {
        super.onPause()
        glView?.onPause()
        session?.pause()
    }

    override fun onDestroy() {
        super.onDestroy()
        session?.close()
    }

    @Deprecated("Deprecated in Java")
    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.firstOrNull() != PackageManager.PERMISSION_GRANTED) {
            ui.phase = "error"; ui.msg = "Senza il permesso della camera lo scanner non può funzionare."
        }
    }

    private fun finishScan() {
        if (ui.phase != "scan" && ui.phase != "paused") return
        ui.phase = "work"; ui.msg = "Chiudo l'acquisizione…"
        thread(name = "scan-export") {
            engine.stop()
            runOnUiThread { glView?.onPause(); session?.pause() }
            val kfs = synchronized(engine.keyframes) { engine.keyframes.toList() }
            // rifinitura fotogrammetrica (serve Depth Anything, «aiuti per la forma»): volume a voxel metà
            val coarse = engine.fusion
            val dep = it.nik.foto3d.engine.DepthEngine.get(this)
            var refNote = if (coarse != null && coarse.frames > 0 && !dep.ready)
                " · rifinitura fine non fatta: scarica gli «aiuti per la forma» in Opzioni" else ""
            var refined = if (coarse != null && coarse.frames > 0 && dep.ready) runCatching {
                Refine.run(coarse, kfs, java.io.File(outDir, "frames"), dep) { m, p -> runOnUiThread { ui.msg = m; ui.work = p } }
            }.getOrNull() else null
            if (refined != null) refNote = " · rifinita da ${refined.used} foto (voxel %.1f mm)".format(refined.fusion.voxel * 1000f)
            else if (coarse != null && coarse.frames > 0 && dep.ready) refNote = " · rifinitura fine non riuscita: tenuto il volume di ARCore"
            val prog: (String, Float) -> Unit = { m, p -> runOnUiThread { ui.msg = m; ui.work = p } }
            // fotogrammetria densa: profondità dal confronto fra le foto chiave (pose di ARCore). Senza la profondità
            // di ARCore la forma viene tutta da qui; con la profondità aggiunge il dettaglio misurato attorno alla superficie.
            if (coarse != null && kfs.size >= 3) {
                val target = refined?.fusion ?: coarse
                val guide = coarse.takeIf { it.frames > 0 }
                val dense = runCatching {
                    val views = ScanExport.loadViews(kfs, outDir)
                    DenseMvs.run(target, views, guide) { p -> prog("Fotogrammetria: profondità dal confronto fra le foto…", p) }
                }.getOrNull()
                if (dense != null && dense.maps > 0)
                    refNote += " · fotogrammetria densa da ${dense.maps} foto" + if (guide == null) " (senza profondità di ARCore)" else ""
                else if (guide == null) refNote += " · fotogrammetria non riuscita: servono più foto con trama, da angolazioni vicine"
            }
            System.gc()
            var r = runCatching { ScanExport.run(refined?.fusion ?: coarse, kfs, outDir, prog) }
            // memoria piena col volume fine: si butta e si riparte dal volume di ARCore (più grossolano, ma il lavoro si salva)
            if (refined != null && r.exceptionOrNull() is OutOfMemoryError && coarse != null) {
                refined = null
                System.gc(); Thread.sleep(300); System.gc()
                runOnUiThread { ui.msg = "Memoria piena col volume fine: esporto quello di ARCore…" }
                r = runCatching { ScanExport.run(coarse, kfs, outDir, prog) }
                if (r.isSuccess) refNote = " · rifinitura fine scartata: memoria del telefono insufficiente"
            }
            // copia automatica nella cartella pubblica: il lavoro resta anche se l'app si chiude o viene disinstallata
            val saved = if (r.isSuccess) saveToDownloads() else emptyList()
            runOnUiThread {
                r.onFailure {
                    ui.phase = "error"
                    ui.msg = if (it is OutOfMemoryError) "Memoria del telefono insufficiente per ricostruire questa scansione. " +
                        "Le foto con le pose sono salvate: chiudi le altre app e riprova, oppure usa un cubo più piccolo o una risoluzione più bassa."
                        else "Errore nella ricostruzione: ${it.message}"
                }
                r.onSuccess { res ->
                    ui.phase = "done"; ui.work = 1f
                    ui.result = if (res.ply != null) {
                        val s = res.sizeMm!!
                        val mv = res.mvs
                        val mvsNote = when {
                            mv == null -> ""
                            mv.applied -> " · dettaglio dal confronto fra le foto sul %d%% della superficie".format((mv.accepted * 100).toInt())
                            else -> " · confronto fra le foto: nessun miglioramento (superficie liscia o foto poco nitide)"
                        }
                        "Modello pronto: %.0f × %.0f × %.0f mm · %,d triangoli · %d foto chiave".format(s[0], s[1], s[2], res.triangles, res.frames) + refNote + mvsNote
                    } else "Nessuna superficie: la fotogrammetria non ha trovato abbastanza punti (oggetto liscio o poche foto). Salvate ${res.frames} foto con le pose."
                    ui.msg = if (saved.isNotEmpty()) "Salvato in Download/Foto3D/Scansioni/${outDir.name}: ${saved.joinToString()}"
                        else "Salvataggio in Download non riuscito: usa «Invia» per tenere i file"
                }
            }
        }
    }

    /** Copia i modelli (e le pose per la fotogrammetria) in Download/Foto3D/Scansioni/<data>/ con MediaStore. */
    private fun saveToDownloads(): List<String> {
        val dir = "Download/Foto3D/Scansioni/${outDir.name}"
        val done = ArrayList<String>()
        val files = listOf("scan.glb", "scan.stl", "scan.obj", "scan.3mf", "scan.ply", "poses.json")
            .map { File(outDir, it) }.filter { it.exists() && it.length() > 0 }
        for (f in files) runCatching {
            val cv = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, f.name)
                // octet-stream: Android non cambia l'estensione; i visori riconoscono il formato dal nome
                put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                put(MediaStore.Downloads.RELATIVE_PATH, dir)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv) ?: return@runCatching
            contentResolver.openOutputStream(uri)?.use { o -> f.inputStream().use { it.copyTo(o, 1 shl 16) } }
            contentResolver.update(uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
            done.add(f.extension.uppercase())
        }
        return done
    }

    private fun openInViewer() {
        val f = File(outDir, "scan.ply").takeIf { it.exists() } ?: return
        val uri = FileProvider.getUriForFile(this, "$packageName.files", f)
        startActivity(Intent(this, MainActivity::class.java).apply {
            action = Intent.ACTION_VIEW
            setDataAndType(uri, "application/octet-stream")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        })
        finish()
    }

    /** Apre il file con un'app esterna (il visore che usi tu); se nessuna lo accetta, ripiega su «Invia». */
    private fun openWith(name: String, type: String) {
        val f = File(outDir, name).takeIf { it.exists() } ?: return
        val uri = FileProvider.getUriForFile(this, "$packageName.files", f)
        val view = Intent(Intent.ACTION_VIEW).apply { setDataAndType(uri, type); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        try { startActivity(Intent.createChooser(view, "Apri $name con…")) }
        catch (e: Exception) { share(name, type) }
    }

    private fun share(name: String, type: String) {
        val f = File(outDir, name).takeIf { it.exists() } ?: return
        val uri = FileProvider.getUriForFile(this, "$packageName.files", f)
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            this.type = type; putExtra(Intent.EXTRA_STREAM, uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }, "Invia $name"))
    }

    @androidx.compose.runtime.Composable
    private fun Screen() {
        Box(Modifier.fillMaxSize().background(Color.Black)) {
            if (ui.phase != "error") AndroidView(factory = { ctx ->
                GLSurfaceView(ctx).apply {
                    preserveEGLContextOnPause = true
                    setEGLContextClientVersion(2)
                    setEGLConfigChooser(8, 8, 8, 8, 16, 0)
                    setRenderer(engine)
                    renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
                    setOnTouchListener { v, e ->
                        if (e.action == MotionEvent.ACTION_UP) { engine.tap(e.x, e.y); v.performClick() }
                        true
                    }
                    glView = this
                    if (session != null) onResume()
                }
            }, modifier = Modifier.fillMaxSize())
            if (ui.phase == "aim") Reticle(Modifier.align(Alignment.Center))
            Column(Modifier.fillMaxSize().safeDrawingPadding().padding(12.dp)) {
                Panel {
                    Text(ui.msg, color = Color.White, fontWeight = FontWeight.SemiBold)
                    if (ui.warn.isNotBlank()) Text(ui.warn, color = Color(0xFFFFC857), style = MaterialTheme.typography.bodySmall)
                    if (ui.phase == "scan" || ui.phase == "paused") Text(
                        "Foto chiave ${ui.frames} · copertura ${(ui.share * 100).toInt()}% · profondità fuse ${ui.fused}" +
                            if (ui.hasPlane) " · base sul piano" else "",
                        color = Color(0xFFCFD8DC), style = MaterialTheme.typography.bodySmall)
                }
                if (ui.phase == "aim" || ui.phase == "adjust") {
                    Spacer(Modifier.padding(4.dp))
                    Panel {
                        Text("Grandezza dell'oggetto", color = Color.White, style = MaterialTheme.typography.labelLarge)
                        var sel by androidx.compose.runtime.remember { mutableStateOf(engine.boxSize) }
                        var res by androidx.compose.runtime.remember { mutableStateOf(engine.res) }
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            listOf(0.25f to "≤ 25 cm", 0.5f to "≤ 50 cm", 1f to "≤ 1 m", 2.5f to "≤ 2,5 m").forEach { (s, l) ->
                                FilterChip(sel == s, { sel = s; engine.resize(s) }, label = { Text(l) })
                            }
                        }
                        Text("Dettaglio", color = Color.White, style = MaterialTheme.typography.labelLarge)
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            listOf(128 to "Normale", 160 to "Alto", 192 to "Massimo").forEach { (n, l) ->
                                FilterChip(res == n, { res = n; engine.res = n }, label = { Text(l) })
                            }
                        }
                        Text("%.1f mm per voxel (rifinitura dalle foto: fino a %.1f mm). Più piccolo il cubo, più fine il dettaglio."
                            .format(sel * 1000 / res, sel * 500 / res), color = Color(0xFFCFD8DC), style = MaterialTheme.typography.bodySmall)
                    }
                }
                Spacer(Modifier.weight(1f))
                if (ui.phase == "aim") Panel {
                    Text("Il cubo arancione (azzurro se è sul piano) segue il mirino: è lo spazio che verrà acquisito.",
                        color = Color(0xFFCFD8DC), style = MaterialTheme.typography.bodySmall)
                    Button({ engine.confirm() }, Modifier.fillMaxWidth()) { Text("Fissa qui") }
                    OutlinedButton({ finish() }, Modifier.fillMaxWidth()) { Text("Annulla", color = Color.White) }
                }
                if (ui.phase == "adjust") Panel {
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        OutlinedButton({ engine.nudge(0.01f) }, Modifier.weight(1f)) { Text("▲ su 1 cm", color = Color.White) }
                        OutlinedButton({ engine.nudge(-0.01f) }, Modifier.weight(1f)) { Text("▼ giù 1 cm", color = Color.White) }
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        OutlinedButton({ engine.reaim() }, Modifier.weight(1f)) { Text("← Rimira", color = Color.White) }
                        Button({ engine.start() }, Modifier.weight(1f)) { Text("Inizia") }
                    }
                }
                if (ui.phase == "scan" || ui.phase == "paused") Row(verticalAlignment = Alignment.Bottom) {
                    Dome(ui.cov, ui.here)
                    Spacer(Modifier.width(12.dp))
                    Column(Modifier.weight(1f)) {
                        Button({ finishScan() }, Modifier.fillMaxWidth()) { Text("Fine · crea il modello") }
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            if (ui.phase == "scan") OutlinedButton({ engine.pause() }, Modifier.weight(1f)) { Text("Pausa", color = Color.White) }
                            else Button({ engine.resume() }, Modifier.weight(1f)) { Text("Riprendi") }
                            OutlinedButton({ engine.undo() }, Modifier.weight(1f), enabled = ui.canUndo) { Text("↶ Indietro", color = Color.White) }
                        }
                        if (ui.phase == "paused") Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            OutlinedButton({ engine.restart() }, Modifier.weight(1f)) { Text("Ricomincia", color = Color.White) }
                            OutlinedButton({ engine.reaim() }, Modifier.weight(1f)) { Text("Sposta cubo", color = Color.White) }
                        }
                        OutlinedButton({ finish() }, Modifier.fillMaxWidth()) { Text("Annulla", color = Color.White) }
                    }
                }
                if (ui.phase == "work") Panel { LinearProgressIndicator({ ui.work }, Modifier.fillMaxWidth()) }
                if (ui.phase == "done") Panel {
                    Text(ui.result, color = Color.White)
                    if (File(outDir, "scan.ply").exists()) {
                        Button({ openInViewer() }, Modifier.fillMaxWidth()) { Text("Apri nel visore (misure, sezione)") }
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            OutlinedButton({ openWith("scan.glb", "model/gltf-binary") }, Modifier.weight(1f)) { Text("Apri GLB con…", color = Color.White) }
                            OutlinedButton({ share("scan.glb", "model/gltf-binary") }, Modifier.weight(1f)) { Text("Invia GLB", color = Color.White) }
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            OutlinedButton({ share("scan.stl", "model/stl") }, Modifier.weight(1f)) { Text("STL", color = Color.White) }
                            OutlinedButton({ share("scan.obj", "model/obj") }, Modifier.weight(1f)) { Text("OBJ", color = Color.White) }
                            OutlinedButton({ share("scan.3mf", "model/3mf") }, Modifier.weight(1f)) { Text("3MF", color = Color.White) }
                        }
                    }
                    OutlinedButton({ finish() }, Modifier.fillMaxWidth()) { Text("Chiudi", color = Color.White) }
                }
                if (ui.phase == "error") Panel {
                    Text(ui.msg, color = Color.White)
                    OutlinedButton({ finish() }, Modifier.fillMaxWidth()) { Text("Chiudi", color = Color.White) }
                }
            }
        }
    }

    @androidx.compose.runtime.Composable
    private fun Panel(content: @androidx.compose.runtime.Composable () -> Unit) {
        Column(Modifier.fillMaxWidth().background(Color(0xAA000000), RoundedCornerShape(12.dp)).padding(10.dp)) { content() }
    }

    /** Mirino al centro dello schermo: il cubo di anteprima segue questo punto. */
    @androidx.compose.runtime.Composable
    private fun Reticle(modifier: Modifier) {
        Canvas(modifier.size(64.dp)) {
            val c = Offset(size.width / 2, size.height / 2)
            val r = size.minDimension / 2 - 3f
            drawCircle(Color(0xCC000000), r, c, style = Stroke(width = 6f))
            drawCircle(Color.White, r, c, style = Stroke(width = 3f))
            for ((dx, dy) in listOf(1f to 0f, -1f to 0f, 0f to 1f, 0f to -1f)) {
                drawLine(Color.White, Offset(c.x + dx * r * 0.35f, c.y + dy * r * 0.35f), Offset(c.x + dx * r * 0.95f, c.y + dy * r * 0.95f), 3f)
            }
            drawCircle(Color.White, 4f, c)
        }
    }

    /** Cupola vista dall'alto: anelli = altezza (fuori orizzontale, centro dall'alto), spicchi = giro attorno. */
    @androidx.compose.runtime.Composable
    private fun Dome(cov: IntArray, here: Pair<Int, Int>?) {
        Canvas(Modifier.size(120.dp).background(Color(0xAA000000), RoundedCornerShape(60.dp))) {
            val r0 = size.minDimension / 2 - 4f
            val c = Offset(size.width / 2, size.height / 2)
            val az = Coverage.AZ; val el = Coverage.EL
            for (e in 0 until el) for (a in 0 until az) {
                val n = cov[e * az + a]
                val color = when { n == 0 -> Color(0x33FFFFFF); n == 1 -> Color(0xCCFFC857); else -> Color(0xCC4CAF50) }
                val ro = r0 * (el - e) / el; val ri = r0 * (el - e - 1) / el
                val start = a * 360f / az - 90f
                drawArc(color, start, 360f / az - 2f, useCenter = false, topLeft = Offset(c.x - (ro + ri) / 2, c.y - (ro + ri) / 2),
                    size = androidx.compose.ui.geometry.Size(ro + ri, ro + ri), style = Stroke(width = (ro - ri) * 0.85f))
            }
            here?.let { (a, e) ->
                val ang = ((a + 0.5f) * 360f / az - 90f) * PI.toFloat() / 180f
                val rr = r0 * (el - e - 0.5f) / el
                drawCircle(Color.White, 6f, Offset(c.x + rr * cos(ang), c.y + rr * sin(ang)))
            }
        }
    }
}
