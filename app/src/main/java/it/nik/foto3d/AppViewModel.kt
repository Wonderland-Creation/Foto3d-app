package it.nik.foto3d

import android.app.Application
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.provider.MediaStore
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.CancellationException
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.core.content.FileProvider
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import it.nik.foto3d.data.Job
import it.nik.foto3d.data.JobStore
import it.nik.foto3d.data.MacClient
import it.nik.foto3d.data.Params
import it.nik.foto3d.data.Stats
import it.nik.foto3d.data.Trova
import it.nik.foto3d.engine.ImageEngine
import it.nik.foto3d.engine.MultiViewEngine
import it.nik.foto3d.engine.Catalog
import it.nik.foto3d.engine.DepthEngine
import it.nik.foto3d.engine.Fidelity
import it.nik.foto3d.engine.RemoteCheck
import it.nik.foto3d.engine.HeadGraft
import it.nik.foto3d.engine.SeedScreen
import it.nik.foto3d.engine.HairSegmenter
import it.nik.foto3d.engine.HairSplit
import it.nik.foto3d.engine.PhotoAlign
import it.nik.foto3d.engine.Nape
import it.nik.foto3d.engine.PhotoColor
import it.nik.foto3d.engine.NormalEngine
import it.nik.foto3d.engine.NormalMap
import it.nik.foto3d.engine.Domain
import it.nik.foto3d.engine.GuideRunner
import it.nik.foto3d.engine.HandParts
import it.nik.foto3d.engine.HeadFit
import it.nik.foto3d.engine.HeadPatch
import it.nik.foto3d.engine.HeadMold
import it.nik.foto3d.engine.Landmarks
import it.nik.foto3d.engine.Likeness
import it.nik.foto3d.engine.ShapeGuide
import it.nik.foto3d.engine.DeviceMonitor
import it.nik.foto3d.engine.MemLog
import it.nik.foto3d.engine.OfflineSegmenter
import it.nik.foto3d.engine.SgTierPolicy
import it.nik.foto3d.engine.Thresholds
import it.nik.foto3d.engine.LibMatch
import it.nik.foto3d.engine.Library
import it.nik.foto3d.engine.Parts
import it.nik.foto3d.engine.Preprocess
import it.nik.foto3d.engine.PromptTranslator
import it.nik.foto3d.engine.PromptParser
import it.nik.foto3d.mesh.LayeredEyes
import it.nik.foto3d.mesh.PrintFace
import it.nik.foto3d.mesh.LayeredGlb
import it.nik.foto3d.mesh.Light
import it.nik.foto3d.mesh.Pixels
import it.nik.foto3d.mesh.Textured
import it.nik.foto3d.engine.Segmenter
import it.nik.foto3d.engine.Stop
import it.nik.foto3d.engine.TripoEngine
import it.nik.foto3d.engine.TripoSgEngine
import it.nik.foto3d.engine.TripoSgEngine.Tier as SgTier
import it.nik.foto3d.engine.WebModels
import it.nik.foto3d.mesh.Mesh
import it.nik.foto3d.mesh.MeshIO
import it.nik.foto3d.mesh.MeshImprove
import it.nik.foto3d.mesh.Shells
import it.nik.foto3d.mesh.Skin
import it.nik.foto3d.mesh.SkinColor
import it.nik.foto3d.mesh.Statue
import it.nik.foto3d.mesh.MeshCheck
import it.nik.foto3d.mesh.MeshDeviation
import it.nik.foto3d.mesh.MeshRepair
import it.nik.foto3d.mesh.PhotoMatch
import it.nik.foto3d.mesh.MeshRead
import it.nik.foto3d.engine.Gltf
import it.nik.foto3d.scan.ScanExport
import it.nik.foto3d.mesh.PrintParams
import it.nik.foto3d.mesh.Printable
import it.nik.foto3d.mesh.Up
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

sealed interface Screen {
    data object Home : Screen
    data object History : Screen
    data object Settings : Screen
    data class Detail(val id: String) : Screen
    data object Viewer : Screen
    data object Images : Screen
    data class Compose(val baseId: String) : Screen
    data object Library : Screen
    /** Banco 2D: disegno tecnico, estrusione in 3D, G-code */
    data object Drawing : Screen
    /** Miglioratore di mesh: pulizia, superficie rifatta chiusa, spigoli vivi */
    data object MeshFix : Screen
    /** Statua: dalla forma grezza a una figura da statuina, pulita e definita */
    data object Statue : Screen
}

/** Cosa mostrare nel visore 3D: un file dell'app (lavoro) o un file arrivato da un'altra app. */
data class ViewerSource(val file: java.io.File? = null, val uri: Uri? = null, val name: String, val token: Long = System.nanoTime())

data class EngineOption(val key: String, val label: String, val note: String, val enabled: Boolean)

class AppViewModel(app: Application) : AndroidViewModel(app) {
    private val ctx get() = getApplication<Application>()
    private val prefs = app.getSharedPreferences("foto3d", 0)
    val store = JobStore(app)
    /** Memoria, calore e ultima chiusura del telefono (dichiarato presto: lo usano i blocchi init). */
    private val device = DeviceMonitor(app)
    val engine = TripoEngine.get(app)

    var screen by mutableStateOf<Screen>(Screen.Home)

    // ------------------------------------------------------------------ generatore di immagini (offline)
    val images = ImageEngine.get(app)
    var imagesReady by mutableStateOf(images.ready)
    var imageModelDl by mutableStateOf<Float?>(null)
    var imageModelMsg by mutableStateOf("")
    var genPrompt by mutableStateOf(prefs.getString("prompt", "") ?: "")
    /** Stile del generatore: "foto" (realistica), "3d" (statuina intera su fondo bianco), "libero" (solo il tuo testo).
     *  Prima c'era solo la casella «Per il 3D», accesa di base: ogni immagine diventava una statuina su fondo bianco. */
    var genStyle by mutableStateOf(prefs.getString("stile", null) ?: if (prefs.getBoolean("for3d", false)) "3d" else "foto")
    var genBusy by mutableStateOf<Float?>(null)
    var genStep by mutableStateOf("")
    var genLast by mutableStateOf<File?>(null)
    val gallery = mutableStateListOf<File>()
    private val galleryDir = File(app.filesDir, "immagini").apply { mkdirs() }
    val imageModelOnline: Boolean get() = BuildConfig.IMAGE_MODEL_URL.isNotBlank()
    var imagesHqReady by mutableStateOf(images.hqReady)
    var useHq by mutableStateOf(prefs.getBoolean("hq", true))
        private set
    fun updateHq(on: Boolean) { useHq = on; prefs.edit().putBoolean("hq", on).apply() }
    var variants by mutableStateOf(prefs.getInt("variants", 1))
        private set
    fun updateVariants(n: Int) { variants = n; prefs.edit().putInt("variants", n).apply() }
    /** Generatore qualità (LCM, 4–8 passi): più lento, immagini più coerenti. */
    var imagesLcmReady by mutableStateOf(images.lcmReady)
    var useQuality by mutableStateOf(prefs.getBoolean("quality", true))
        private set
    fun updateQuality(on: Boolean) { useQuality = on; prefs.edit().putBoolean("quality", on).apply() }
    var lcmSteps by mutableStateOf(prefs.getInt("lcmSteps", 4))
        private set
    fun updateLcmSteps(n: Int) { lcmSteps = n; prefs.edit().putInt("lcmSteps", n).apply() }
    val lcmStepOptions: List<Int> get() = if (imagesLcmReady) images.lcmSteps.ifEmpty { listOf(4) } else listOf(4)
    /** Cose da evitare nell'immagine (italiano o inglese), oltre a quelle dette con «senza» nel testo. */
    var genNegative by mutableStateOf(prefs.getString("negativo", "") ?: "")
    /** Quanto il generatore si allontana da ciò che è escluso: 0 = spento, 1 = medio. */
    var negStrength by mutableStateOf(prefs.getFloat("forzaNeg", 1f))
        private set
    fun updateNegStrength(v: Float) { negStrength = v; prefs.edit().putFloat("forzaNeg", v).apply() }
    /** Testo effettivamente mandato al generatore (dopo la traduzione), per mostrarlo sotto il campo. */
    var genEnglish by mutableStateOf("")
    /** Ultime varianti generate insieme (si sceglie la migliore). */
    val genBatch = mutableStateListOf<File>()

    /** Decoder di qualità: file a parte nella stessa pagina Releases (circa 200 MB). */
    fun downloadImageHq() {
        if (imageModelDl != null) return
        imageModelDl = 0f; imageModelMsg = "Collegamento a internet…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val c = MacClient(BuildConfig.IMAGE_MODEL_URL)
                images.dir.mkdirs()
                val hj = File(images.dir, "hq.download.json")
                c.download("/hq.json", hj)
                val meta = JSONObject(hj.readText())
                val f = meta.optString("file", "vae_decoder_hq.onnx")
                withContext(Dispatchers.Main) { imageModelMsg = "Scarico il decoder di qualità (${meta.optLong("size") / 1_000_000} MB)…" }
                c.download("/$f", File(images.dir, f)) { p -> viewModelScope.launch(Dispatchers.Main) { imageModelDl = p } }
                hj.renameTo(File(images.dir, "hq.json"))
                withContext(Dispatchers.Main) {
                    imagesHqReady = images.hqReady; imageModelDl = null; imageModelMsg = "Decoder di qualità installato ✓"
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    imageModelDl = null
                    imageModelMsg = "Decoder di qualità non disponibile (${e.message}). Se il progetto è appena stato aggiornato, " +
                        "aspetta che GitHub finisca di prepararlo e riprova."
                }
            }
        }
    }

    /** Generatore qualità: file a parte nella stessa pagina Releases (circa 1 GB). */
    fun downloadImageLcm() {
        if (imageModelDl != null) return
        imageModelDl = 0f; imageModelMsg = "Collegamento a internet…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val c = MacClient(BuildConfig.IMAGE_MODEL_URL)
                images.dir.mkdirs()
                val mf = File(images.dir, "lcm.download.json")
                c.download("/lcm.json", mf)
                val meta = JSONObject(mf.readText())
                val sizes = meta.getJSONObject("files")
                val files = sizes.keys().asSequence().toList()
                for ((i, f) in files.withIndex()) {
                    val dest = File(images.dir, f)
                    if (dest.exists() && dest.length() == sizes.optLong(f)) continue  // già scaricato (download ripreso)
                    withContext(Dispatchers.Main) { imageModelMsg = "Scarico $f (${sizes.optLong(f) / 1_000_000} MB)…" }
                    c.download("/$f", dest) { p -> viewModelScope.launch(Dispatchers.Main) { imageModelDl = (i + p) / files.size } }
                }
                mf.renameTo(File(images.dir, "lcm.json"))
                images.reset()
                withContext(Dispatchers.Main) {
                    imagesLcmReady = images.lcmReady; imageModelDl = null
                    imageModelMsg = "Generatore qualità installato ✓ (licenza del modello: ${meta.optString("license", "?")})"
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    imageModelDl = null
                    imageModelMsg = "Generatore qualità non disponibile (${e.message}). Se il progetto è appena stato aggiornato, " +
                        "aspetta che GitHub finisca di prepararlo (può volerci più di un'ora) e riprova."
                }
            }
        }
    }

    fun refreshGallery() {
        gallery.clear()
        gallery.addAll(galleryDir.listFiles { f -> f.extension == "png" }.orEmpty().sortedByDescending { it.lastModified() }.take(30))
    }

    fun downloadImageModel(fromMac: Boolean = false) {
        if (imageModelDl != null) return
        imageModelDl = 0f; imageModelMsg = if (fromMac) "Collegamento al Mac…" else "Collegamento a internet…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                // dal Mac (prepara_telefono.sh) oppure da internet (pagina Releases di GitHub): stessi file
                val c = if (fromMac) mac() else MacClient(BuildConfig.IMAGE_MODEL_URL)
                val pre = if (fromMac) "/mobile/immagini" else ""
                images.dir.mkdirs()
                val mf = File(images.dir, "meta.download.json")
                c.download("$pre/meta.json", mf)
                val meta = JSONObject(mf.readText())
                val files = meta.getJSONObject("files").keys().asSequence().toList()
                for ((i, f) in files.withIndex()) {
                    val size = meta.getJSONObject("files").optLong(f, -1)
                    if (File(images.dir, f).length() == size) continue  // già scaricato (download ripreso)
                    withContext(Dispatchers.Main) { imageModelMsg = "Scarico $f (${size / 1_000_000} MB)…" }
                    c.download("$pre/$f", File(images.dir, f)) { p ->
                        viewModelScope.launch(Dispatchers.Main) { imageModelDl = (i + p) / files.size }
                    }
                }
                mf.renameTo(File(images.dir, "meta.json"))
                images.reset()
                val check = runCatching { images.selfTest() }.getOrElse { it.message }
                withContext(Dispatchers.Main) {
                    imagesReady = images.ready; imagesHqReady = images.hqReady; imagesLcmReady = images.lcmReady; imageModelDl = null
                    imageModelMsg = if (check == null) "Generatore installato ✓" else "Installato, ma attenzione: $check"
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) { imageModelMsg = "Download fallito: ${e.message}"; imageModelDl = null }
            }
        }
    }

    fun generateImage(seed: Long = System.currentTimeMillis()) {
        val text = genPrompt.trim()
        if (text.isEmpty() || genBusy != null) return
        prefs.edit().putString("prompt", text).putString("stile", genStyle).putString("negativo", genNegative.trim()).apply()
        val negUser = genNegative.trim()
        val style = genStyle
        val negK = negStrength
        genBusy = 0f; genStep = "Preparo…"; genStart = System.currentTimeMillis()
        val count = variants.coerceIn(1, 4)
        val hq = useHq && images.hqReady
        val quality = useQuality && images.lcmReady
        val steps = lcmSteps
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val t0 = System.currentTimeMillis()
                // il generatore capisce l'inglese: si traduce sul telefono (la prima volta scarica ~30 MB)
                withContext(Dispatchers.Main) { genStep = "Traduco il testo…" }
                val tr = withContext(Dispatchers.IO) { PromptTranslator.toEnglish(text) }
                val negTr = if (negUser.isNotEmpty()) withContext(Dispatchers.IO) { PromptTranslator.toEnglish(negUser).text } else ""
                // «senza X» non lo capisce nessun codificatore di testo: X va tolto dal testo e messo fra le cose da evitare
                val sp = PromptParser.split(tr.text)
                val excluded = (sp.negatives + listOfNotNull(negTr.takeIf { it.isNotBlank() })).joinToString(", ")
                // figura intera in stile foto: si allontana sempre dal primo piano (raddoppia il tempo, ma senza non esce)
                val fullBody = style == "foto" && ImageEngine.wantsFullBody(sp.positive)
                val negative = when {
                    negK <= 0f -> ""
                    excluded.isNotBlank() -> excluded + ", " + (if (fullBody) ImageEngine.FULL_BODY_NEG + ", " else "") + PromptParser.defaultNegative(style)
                    fullBody -> ImageEngine.FULL_BODY_NEG + ", " + PromptParser.defaultNegative(style)
                    else -> ""
                }
                withContext(Dispatchers.Main) {
                    val shown = PromptParser.plain(sp.positive)
                    genEnglish = when (tr.how) {
                        "inglese" -> if (sp.negatives.isEmpty()) "" else "Testo usato: $shown"
                        // senza traduzione vera le parole italiane restano tali e il generatore le ignora: va detto
                        "dizionario" -> "Traduzione non disponibile (serve internet una volta per scaricarla): ho usato il dizionario di base, " +
                            "le parole non tradotte vengono ignorate. Testo usato: $shown"
                        else -> "In inglese: $shown"
                    } + (if (excluded.isNotBlank()) (if (negK > 0f) "\nDa evitare: $excluded" else "\nDa evitare: $excluded (spento: forza a zero)") else "")
                }
                val prompt = when (style) {
                    "3d" -> ImageEngine.for3d(sp.positive)
                    "libero" -> sp.positive
                    else -> ImageEngine.forPhoto(sp.positive)
                }
                val made = ArrayList<File>()
                for (k in 0 until count) {
                    val onProgress: (Float, String) -> Unit = { p, s ->
                        viewModelScope.launch(Dispatchers.Main) {
                            genBusy = (k + p) / count; genStep = if (count > 1) "Variante ${k + 1} di $count · $s" else s
                        }
                    }
                    awaitMemory(ImageEngine.NEED_MB, "") { msg ->
                        viewModelScope.launch(Dispatchers.Main) { genStep = msg }
                    }
                    val bmp = if (quality) images.generateLcm(prompt, seed + k * 7919L, steps, hq, negative, negK, onProgress)
                        else images.generate(prompt, seed + k * 7919L, hq, negative, 0.7f * negK, onProgress)
                    val f = File(galleryDir, "img_${System.currentTimeMillis()}.png")
                    f.outputStream().use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
                    File(f.path.removeSuffix(".png") + ".txt").writeText(text)
                    made.add(f)
                }
                val secs = ((System.currentTimeMillis() - t0) / 1000).toInt()
                withContext(Dispatchers.Main) {
                    genLast = made.first(); genBatch.clear(); if (made.size > 1) genBatch.addAll(made)
                    genBusy = null
                    genStep = (if (made.size > 1) "${made.size} varianti in ${fmtTime(secs)}: tocca la migliore" else "Fatta in ${fmtTime(secs)}") +
                        (if (quality) " · motore qualità, $steps passi" else "") + (if (hq) " · decoder di qualità" else "")
                    refreshGallery()
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) {
                    genBusy = null
                    genStep = if (e is OutOfMemoryError) "Memoria insufficiente: chiudi altre app e riprova" else "Errore: ${e.message}"
                }
            }
        }
    }

    // ------------------------------------------------------------------ scontorno di una foto (leva sfondo / rileva soggetti)
    var cutSource by mutableStateOf<android.graphics.Bitmap?>(null)
    val cutSubjects = mutableStateListOf<Segmenter.Subject>()
    var cutChoice by mutableStateOf(-1)      // -1 = tutti i soggetti
    var cutBg by mutableStateOf("bianco")   // bianco | trasparente | grigio
    var cutBusy by mutableStateOf(false)
    var cutMsg by mutableStateOf("")
    private var cutAll: android.graphics.Bitmap? = null

    fun cutoutPick(uri: Uri) {
        cutBusy = true; cutMsg = "Cerco il soggetto…"; cutSubjects.clear(); cutChoice = -1
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val photo = Segmenter.decode(ctx, uri, 2048)
                // visi nella foto: le persone abbracciate (o un bimbo in braccio) si separano una per viso
                val faces = runCatching {
                    if (!depthEng.hasLandmarks) emptyList() else {
                        val small = Segmenter.decode(ctx, uri, 1280)
                        val k = photo.width.toFloat() / small.width
                        Landmarks(ctx, depthEng.faceTask, depthEng.handTask).faces(small, 6).map { p ->
                            val b = Landmarks.box(p, 1f)
                            floatArrayOf((b[0] + b[2]) / 2 * k, (b[1] + b[3]) / 2 * k, maxOf(b[2] - b[0], b[3] - b[1]) * k)
                        }
                    }
                }.getOrDefault(emptyList())
                val res = Segmenter.subjects(photo, faces)
                withContext(Dispatchers.Main) {
                    cutSource = photo; cutAll = res.all; cutSubjects.addAll(res.subjects)
                    cutMsg = when (res.subjects.size) {
                        0 -> "Nessun soggetto riconosciuto: prova una foto con l'oggetto più grande e uno sfondo più semplice."
                        1 -> "Soggetto trovato."
                        else -> "Trovati ${res.subjects.size} soggetti" + (if (faces.size >= 2) " (una persona per viso)" else "") +
                            ": scegline uno per il 3D. Una persona per volta dà volti molto più definiti."
                    }
                    cutBusy = false
                    if (res.subjects.isNotEmpty()) saveCutout()
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) { cutBusy = false; cutMsg = "Scontorno non riuscito: ${e.message}" }
            }
        }
    }

    /** Crea l'immagine scontornata (soggetto scelto, sfondo scelto) e la mette tra le immagini. */
    fun saveCutout() {
        val src = (if (cutChoice in cutSubjects.indices) cutSubjects[cutChoice].bitmap else cutAll) ?: return
        val bg = cutBg
        viewModelScope.launch(Dispatchers.Default) {
          try {
            val out = Segmenter.compose(src, bg)
            val f = File(galleryDir, "cut_${System.currentTimeMillis()}.png")
            f.outputStream().use { out.compress(Bitmap.CompressFormat.PNG, 100, it) }
            File(f.path.removeSuffix(".png") + ".txt").writeText("Foto scontornata" +
                (if (cutChoice >= 0) " · soggetto ${cutChoice + 1}" else "") + " · sfondo $bg")
            withContext(Dispatchers.Main) {
                // una sola versione per scontorno: la precedente (non salvata altrove) si sostituisce
                genLast?.takeIf { it.name.startsWith("cut_") }?.let { deleteImage(it) }
                genLast = f; genBatch.clear(); refreshGallery()
            }
          } catch (e: Throwable) {
            withContext(Dispatchers.Main) { cutMsg = "Scontorno non riuscito: ${e.message}" }
          }
        }
    }

    // ------------------------------------------------------------------ sei viste (MV-Adapter, offline)
    val multiView = MultiViewEngine.get(app)
    var mvReady by mutableStateOf(multiView.ready)
    var mvDl by mutableStateOf<Float?>(null)
    var mvMsg by mutableStateOf("")
    var mvBusy by mutableStateOf<Float?>(null)
    var mvStep by mutableStateOf("")
    private var mvStart = 0L
    @Volatile private var mvStop = false
    /** Immagine di partenza delle ultime viste e le 6 viste (stesso ordine di MultiViewEngine.LABELS). */
    var mvSource by mutableStateOf<File?>(null)
    val mvViews = mutableStateListOf<File>()
    var mvSteps by mutableStateOf(prefs.getInt("mvSteps", 20))
        private set
    fun updateMvSteps(n: Int) { mvSteps = n; prefs.edit().putInt("mvSteps", n).apply() }
    private fun mvDir(src: File) = File(galleryDir, "viste_${src.nameWithoutExtension}")

    /** Le viste già fatte per questa immagine (se ci sono), così riaprendola si ritrovano. */
    fun loadViews(src: File) {
        val d = mvDir(src)
        val fs = (0 until 6).map { File(d, "vista_$it.png") }
        if (fs.all { it.exists() }) { mvSource = src; mvViews.clear(); mvViews.addAll(fs) }
        else if (mvSource != src) { mvSource = null; mvViews.clear() }
    }

    /** Motore sei viste: file a parte nella stessa pagina Releases delle immagini (circa 2 GB). */
    fun downloadMultiView() {
        if (mvDl != null) return
        mvDl = 0f; mvMsg = "Collegamento a internet…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val c = MacClient(BuildConfig.IMAGE_MODEL_URL)
                multiView.dir.mkdirs()
                val mf = File(multiView.dir, "mv.download.json")
                c.download("/mv.json", mf)
                val meta = JSONObject(mf.readText())
                val sizes = meta.getJSONObject("files")
                val files = sizes.keys().asSequence().toList()
                for ((i, f) in files.withIndex()) {
                    val dest = File(multiView.dir, f)
                    if (dest.exists() && dest.length() == sizes.optLong(f)) continue  // già scaricato (download ripreso)
                    withContext(Dispatchers.Main) { mvMsg = "Scarico $f (${sizes.optLong(f) / 1_000_000} MB)…" }
                    c.download("/$f", dest) { p -> viewModelScope.launch(Dispatchers.Main) { mvDl = (i + p) / files.size } }
                }
                File(multiView.dir, "mv.json").delete()
                mf.renameTo(File(multiView.dir, "mv.json"))
                withContext(Dispatchers.Main) {
                    mvReady = multiView.ready; mvDl = null
                    mvMsg = if (mvReady) "Motore sei viste installato ✓ (MV-Adapter, Apache-2.0)" else "Download incompleto: riprova"
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    mvDl = null
                    mvMsg = "Motore sei viste non disponibile (${e.message}). Se il progetto è appena stato aggiornato, " +
                        "aspetta che GitHub finisca di prepararlo (qualche ora la prima volta) e riprova."
                }
            }
        }
    }

    fun stopViews() { mvStop = true; mvStep = "Mi fermo alla fine del passo in corso…" }

    /**
     * Le sei viste dell'immagine: scontorno (se non è già trasparente), poi MV-Adapter sul telefono.
     * Le viste finiscono in immagini/viste_<nome>/vista_0..5.png (0 davanti, 1 davanti-destra, 2 destra, 3 dietro,
     * 4 sinistra, 5 davanti-sinistra) più il foglio con tutte.
     */
    fun makeViews(src: File, seed: Long = System.currentTimeMillis()) {
        if (mvBusy != null || !multiView.ready) return
        mvBusy = 0f; mvStep = "Preparo…"; mvStart = System.currentTimeMillis(); mvStop = false
        val steps = mvSteps
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val photo = android.graphics.BitmapFactory.decodeFile(src.path) ?: throw Exception("immagine non leggibile")
                // soggetto con il fondo trasparente: se l'immagine lo è già si usa così, altrimenti scontorno
                val cut = if (photo.hasAlpha() && hasTransparency(photo)) photo else {
                    withContext(Dispatchers.Main) { mvStep = "Scontorno il soggetto…" }
                    Segmenter.subjects(photo).all ?: throw Exception("scontorno non riuscito: prova con un soggetto su fondo semplice")
                }
                while (!heavyTurn.tryLock()) {
                    if (mvStop) throw InterruptedException()
                    heavyNow?.let { (_, name) -> withContext(Dispatchers.Main) { mvStep = "In coda: aspetto che finisca «$name»…" } }
                    delay(1000)
                }
                try {
                heavyNow = "" to "Sei viste"
                awaitMemory(multiView.needMb, "") { msg -> viewModelScope.launch(Dispatchers.Main) { mvStep = msg } }
                val t0 = System.currentTimeMillis()
                val (prepared, views) = multiView.generate(cut, steps, seed, { p, s ->
                    viewModelScope.launch(Dispatchers.Main) { mvBusy = p; mvStep = s }
                }, stop = { mvStop }, between = {
                    pauseWhileLowMemory { msg -> viewModelScope.launch(Dispatchers.Main) { mvStep = "Viste $msg" } }
                })
                val d = mvDir(src).apply { deleteRecursively(); mkdirs() }
                val files = views.mapIndexed { i, b ->
                    File(d, "vista_$i.png").also { f -> f.outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 100, it) } }
                }
                File(d, "ingresso.png").outputStream().use { prepared.compress(Bitmap.CompressFormat.PNG, 100, it) }
                // foglio unico: le 6 viste in fila
                val w = views[0].width
                val sheet = Bitmap.createBitmap(w * views.size, w, Bitmap.Config.ARGB_8888)
                android.graphics.Canvas(sheet).apply { views.forEachIndexed { i, b -> drawBitmap(b, (i * w).toFloat(), 0f, null) } }
                File(d, "foglio.png").outputStream().use { sheet.compress(Bitmap.CompressFormat.PNG, 100, it) }
                val secs = ((System.currentTimeMillis() - t0) / 1000).toInt()
                File(d, "info.txt").writeText("$steps passi, seme $seed, ${fmtTime(secs)} sul telefono\n")
                withContext(Dispatchers.Main) {
                    mvSource = src; mvViews.clear(); mvViews.addAll(files)
                    mvBusy = null; mvStep = "Sei viste fatte in ${fmtTime(secs)} · $steps passi"
                }
                } finally { heavyNow = null; heavyTurn.unlock() }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) {
                    mvBusy = null
                    mvStep = when (e) {
                        is InterruptedException -> "Fermato"
                        is OutOfMemoryError -> "Memoria insufficiente: chiudi le altre app e riprova"
                        else -> "Errore: ${e.message}"
                    }
                }
            }
        }
    }

    private fun hasTransparency(b: Bitmap): Boolean {
        val w = b.width; val h = b.height
        val row = IntArray(w)
        for (y in 0 until h step maxOf(1, h / 64)) {
            b.getPixels(row, 0, w, 0, y, w, 1)
            if (row.any { (it ushr 24) < 250 }) return true
        }
        return false
    }

    /**
     * Il 3D con le viste: la foto vera come principale (davanti, più dettaglio), poi le viste generate dei lati e
     * del retro come foto in più. L'app le allinea da sola (prova gli 8 angoli attorno, e queste sono a 45° esatti).
     */
    fun viewsTo3d() {
        val src = mvSource ?: return
        if (mvViews.size < 6) return
        val main = runCatching {
            val b = android.graphics.BitmapFactory.decodeFile(src.path)
            if (b != null && b.hasAlpha()) {
                val flat = Segmenter.compose(b, "bianco")
                File(ctx.cacheDir, "per3d_${src.nameWithoutExtension}.png").also { o ->
                    o.outputStream().use { flat.compress(Bitmap.CompressFormat.PNG, 100, it) }
                }
            } else src
        }.getOrDefault(src)
        // ordine: davanti (foto vera), destra, dietro, sinistra, poi i tre quarti
        val extra = listOf(2, 3, 4, 1, 5).map { mvViews[it] }
        pickPhotos((listOf(main) + extra).map { Uri.fromFile(it) })
        screen = Screen.Home
    }

    /** Usa l'immagine come foto per il 3D. */
    fun imageTo3d(f: File) {
        // PNG trasparente: per il 3D serve un fondo pieno (il nero del JPEG confonderebbe lo scontorno)
        val use = runCatching {
            val b = android.graphics.BitmapFactory.decodeFile(f.path)
            if (b != null && b.hasAlpha()) {
                val flat = Segmenter.compose(b, "bianco")
                File(ctx.cacheDir, "per3d_${f.nameWithoutExtension}.png").also { o ->
                    o.outputStream().use { flat.compress(Bitmap.CompressFormat.PNG, 100, it) }
                }
            } else f
        }.getOrDefault(f)
        pickPhotos(listOf(Uri.fromFile(use)))
        screen = Screen.Home
    }

    fun deleteImage(f: File) {
        f.delete(); File(f.path.removeSuffix(".png") + ".txt").delete()
        if (genLast == f) genLast = null
        refreshGallery()
    }

    fun saveImageToGallery(f: File) {
        viewModelScope.launch(Dispatchers.IO) {
            val ok = runCatching {
                val cv = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, f.name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Foto3D")
                }
                val uri = ctx.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv)!!
                ctx.contentResolver.openOutputStream(uri)!!.use { out -> f.inputStream().use { it.copyTo(out) } }
            }.isSuccess
            withContext(Dispatchers.Main) { toast = if (ok) "Salvata in Immagini/Foto3D" else "Salvataggio non riuscito" }
        }
    }

    // visore 3D (pagina web con le librerie dentro l'app: funziona offline)
    var viewerSource by mutableStateOf<ViewerSource?>(null)

    /** Il modello di un lavoro nel visore: coi colori, se li ha e non si è scelto «Bianco» (3MF e STL non li portano). */
    fun openViewer(id: String) {
        viewModelScope.launch {
            val f = withContext(Dispatchers.IO) { runCatching { coloredPly(id) }.getOrNull() }
                ?: listOf("modello.3mf", "modello.stl").map { store.file(id, it) }.firstOrNull { it.exists() } ?: return@launch
            viewerSource = ViewerSource(file = f, name = "${jobs[id]?.let { safeName(it) } ?: "modello"}.${f.extension}")
            screen = Screen.Viewer
        }
    }

    /** PLY a colori per il visore, stesse misure e stesso verso del 3MF. null = senza colori, o troppo grande: il visore lo alleggerirebbe perdendoli. */
    private fun coloredPly(id: String): File? {
        val src = store.file(id, "preview.bin").takeIf { it.exists() && !whiteFinish } ?: return null
        val out = store.file(id, "visore_colori.ply")
        if (out.exists() && out.lastModified() >= src.lastModified()) return out
        val m = Mesh.load(src)
        if (m.col == null || m.tCount > 1_500_000) return null
        val tmp = store.file(id, "visore_colori.tmp")
        Light.writePly(m, tmp)
        out.delete()
        return out.takeIf { tmp.renameTo(it) }
    }

    /** Disegno del Banco da mostrare appena la pagina è pronta (id), oppure file da importarci: {nome, testo}. */
    var bancoDoc by mutableStateOf<String?>(null)
    var bancoFile by mutableStateOf<String?>(null)

    fun openBanco(id: String?) { bancoDoc = id; screen = Screen.Drawing }

    /** DXF o STEP aperto da un'altra app: finisce nel Banco come disegno nuovo. */
    fun openBancoFile(uri: Uri, name: String) {
        viewModelScope.launch {
            try {
                val t = withContext(Dispatchers.IO) { ctx.contentResolver.openInputStream(uri)!!.use { String(it.readBytes(), Charsets.UTF_8) } }
                bancoFile = JSONObject().put("nome", name).put("testo", t).put("nuovo", true).toString()
                screen = Screen.Drawing
            } catch (e: Exception) {
                android.widget.Toast.makeText(ctx, "Non riesco a leggere «$name»: ${e.message}", android.widget.Toast.LENGTH_LONG).show()
            }
        }
    }

    /** Un file dell'app (per esempio il pezzo estruso dal Banco 2D) nel visore. */
    fun openViewerFile(f: File, name: String) {
        viewerSource = ViewerSource(file = f, name = name)
        screen = Screen.Viewer
    }

    fun openViewer(uri: Uri, name: String) {
        viewerSource = ViewerSource(uri = uri, name = name)
        screen = Screen.Viewer
    }

    // foto scelte
    val picked = mutableStateListOf<File>()
    val thumbs = mutableStateListOf<ImageBitmap>()
    /** Vista indicata a mano per ogni foto di [picked] (stesso ordine): 0 = nessuna, 1 = lato sinistro del soggetto, 2 = destro, 3 = dietro. */
    val pickedTags = mutableStateListOf<Int>()
    var mainPhoto by mutableStateOf(0)

    // lavori
    val jobs = mutableStateMapOf<String, Job>()
    val progress = mutableStateMapOf<String, Float>()
    private data class Notice(val busy: Boolean, val text: String, val pct: Int, val since: Long, val stoppable: Boolean = false)
    private var genStart = 0L
    /** Fasi del calcolo in corso, per lavoro; si azzera quando il lavoro finisce. */
    val phases = mutableStateMapOf<String, List<Phase>>()
    private val polling: MutableSet<String> = java.util.Collections.synchronizedSet(HashSet())
    /** Calcolo vivo di ogni lavoro (per poterlo fermare). */
    private val workers = java.util.concurrent.ConcurrentHashMap<String, kotlinx.coroutines.Job>()
    /** Cambia a ogni avvio/fine di un calcolo: così la schermata si accorge subito se un lavoro è vivo o rimasto a metà. */
    private var workTick by mutableStateOf(0)
    /** Lavori di cui è stato chiesto l'arresto: finché il calcolo non è uscito, i suoi aggiornamenti si ignorano. */
    private val stopping: MutableSet<String> = java.util.concurrent.ConcurrentHashMap.newKeySet()
    /** Lavori da eliminare appena il calcolo è uscito («Ferma ed elimina»). */
    private val deleteAfterStop: MutableSet<String> = java.util.concurrent.ConcurrentHashMap.newKeySet()

    // Mac
    var macUrl by mutableStateOf(prefs.getString("macUrl", "") ?: "")
        private set
    var macCode by mutableStateOf(prefs.getString("macCode", "") ?: "")
        private set
    var macEngines by mutableStateOf<List<MacClient.Engine>?>(null)
    var macMessage by mutableStateOf("Non verificato")

    // PC: server privato a parte (motori che restano solo sul PC di casa), stesso protocollo del Mac
    var pcUrl by mutableStateOf(prefs.getString("pcUrl", "") ?: "")
        private set
    var pcCode by mutableStateOf(prefs.getString("pcCode", "") ?: "")
        private set
    var pcEngines by mutableStateOf<List<MacClient.Engine>?>(null)
    /** Il server del PC: true acceso, false spento ma accendibile da qui (risponde il guardiano), null non si sa. */
    var pcOn by mutableStateOf<Boolean?>(null)
        private set
    /** Accensione o spegnimento in corso. */
    var pcBusy by mutableStateOf(false)
        private set
    /** Il PC sta lavorando: serve la conferma per spegnerlo lo stesso (il testo dice che cosa c'è in corso). */
    var pcAskOff by mutableStateOf<String?>(null)
    var pcMessage by mutableStateOf("Non verificato")

    /** Server che fa girare un motore remoto: «pc:…» il PC, altrimenti il Mac. */
    private fun remoteUrl(engine: String) = if (engine.startsWith("pc:")) pcUrl else macUrl
    private fun remote(engine: String) = if (engine.startsWith("pc:")) pc() else mac()
    private fun mac() = MacClient(macUrl, macCode)
    private fun pc(): MacClient { val u = pcUrl; val c = pcCode; return MacClient(u, c) { guardPc(u, c) } }

    /** Il PC già riconosciuto: indirizzo, codice e rete. Se ne cambia uno si ricontrolla. */
    @Volatile private var pcSeen = ""
    @Volatile private var lastFind = 0L
    private val findTurn = kotlinx.coroutines.sync.Mutex()
    private fun seeker(code: String) = Trova("foto3d", code.uppercase().filter { it in 'A'..'Z' || it in '0'..'9' }, "/api/chi")

    /** Prima di mandare il codice: a quell'indirizzo c'è davvero il PC? Il router può averlo dato a un altro apparecchio. */
    private fun guardPc(url: String, code: String) {
        val key = "$url|$code|${it.nik.foto3d.engine.Rete.quale}"
        if (code.isBlank() || key == pcSeen) return
        val (ip, port) = Trova.dove(url, 8010) ?: return  // un nome e non un indirizzo: come sempre
        when (seeker(code).chiE(ip, port)) {
            Trova.Esito.LUI -> {
                pcSeen = key
                val here = it.nik.foto3d.engine.Rete.luogo()
                prefs.edit().putString("pcProvato", code).apply {
                    // trovato senza VPN sulla stessa rete: questo Wi-Fi è casa, e qui l'app può cercarlo da sola
                    if (!here.vpn && here.impronta != null && Trova.rete(here.mio) == Trova.rete(ip)) putString("casa", here.impronta)
                }.apply()
            }
            Trova.Esito.CODICE -> throw MacClient.Locked("Il codice non è quello di questo PC: è scritto nella finestra del server Foto3D")
            // chi si è già fatto riconoscere una volta deve continuare a farlo
            Trova.Esito.VECCHIO -> if (prefs.getString("pcProvato", null) == code) throw MacClient.NotHim("Il PC non si fa riconoscere: aggiorna il server Foto3D")
            Trova.Esito.ALTRO -> throw MacClient.NotHim("a questo indirizzo ora c'è un altro apparecchio")
            Trova.Esito.NESSUNO -> throw java.net.ConnectException("non risponde")
        }
    }

    /**
     * Il router ha cambiato indirizzo al PC? Lo cerca e salva quello nuovo. Da sola solo in casa o con la VPN, e non più di una volta al
     * minuto; [manual] = chiesto con «Verifica». True se ora l'indirizzo è un altro.
     */
    private suspend fun findPc(manual: Boolean): Boolean {
        val code = pcCode; val old = pcUrl
        if (code.isBlank() || (!manual && System.currentTimeMillis() - lastFind < 60_000)) return false
        return findTurn.withLock {
            if (pcUrl != old) return@withLock true  // l'ha appena trovato qualcun altro
            val nets = Trova.reti(Trova.dove(old, 8010)?.first, it.nik.foto3d.engine.Rete.luogo(), prefs.getString("casa", null), manual)
            if (nets.isEmpty()) return@withLock false
            lastFind = System.currentTimeMillis()
            if (manual) withContext(Dispatchers.Main) { pcMessage = "Lo cerco sulla rete…" }
            val port = Trova.dove(old, 8010)?.second ?: 8010
            val ip = withContext(Dispatchers.IO) { seeker(code).cerca(nets, port) } ?: return@withLock false
            val now = "$ip:$port"
            if (now == old.trim().removePrefix("http://").trimEnd('/')) return@withLock true  // è sempre lì, adesso risponde
            withContext(Dispatchers.Main) { updatePcUrl(now); toast = "Il PC ha cambiato indirizzo: trovato a $ip" }
            true
        }
    }
    /** «PC» o «Mac»: chi calcola il lavoro. Tutti i testi dei lavori remoti passano da qui, mai «Mac» scritto fisso. */
    fun remoteName(engine: String) = if (engine.startsWith("pc:")) "PC" else "Mac"
    /** A che punto sono i lavori sul Mac (fase, avanzamento, quanto manca). Dichiarato prima di init: lo usa il polling. */
    val macRun = mutableStateMapOf<String, MacRun>()
    /** Rinvii automatici già fatti per lavoro (Mac riavviato o lavoro perso). */
    private val macResends = java.util.concurrent.ConcurrentHashMap<String, Int>()
    /** Lavori chiusi solo sul telefono: il computer li sta finendo. */
    private val leftRunning = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()

    // impostazioni motore telefono
    var resolution by mutableStateOf(prefs.getInt("res", 160))
        private set
    var phoneReady by mutableStateOf(engine.ready)
    var modelDl by mutableStateOf<Float?>(null)
    var modelMsg by mutableStateOf("")

    var toast by mutableStateOf<String?>(null)
    var meshVersion by mutableStateOf(0)

    /** Errore che ha chiuso l'app l'ultima volta (testo completo), da mostrare e condividere. */
    var lastCrash by mutableStateOf(runCatching { File(app.filesDir, "crash.txt").takeIf { it.exists() }?.readText() }.getOrNull())
    fun clearCrash() { File(ctx.filesDir, "crash.txt").delete(); lastCrash = null }

    init {
        MeshIO.profile = prefs.getString("printProfile", "standard") ?: "standard"
        val why = lastExitReason()
        for (j in store.all()) {
            jobs[j.id] = if (j.isRunning && j.isPhone)
                j.copy(status = "error", error = "Interrotto: l'app è stata chiusa durante la generazione" +
                    (if (j.step.isNotBlank()) " (ultimo passaggio: «${j.step}»)." else ".") +
                    (why?.let { "\nCausa secondo Android: $it" } ?: "") +
                    "\nIl lavoro fatto fin lì è salvato: con «Riprendi» riparte da dove era arrivato.").also { store.save(it) }
            else j
        }
        checkMac()
        checkPc()
        installHeadV2()
        // lavori sul Mac rimasti a metà: se le foto non erano arrivate si rimandano da sole, altrimenti si riprende a seguirli
        jobs.values.filter { it.isRunning && !it.isPhone }.forEach { reviveMac(it.id) }
        // «Ferma» dalla notifica: ferma il calcolo del telefono in corso
        ComputeService.onStop = { viewModelScope.launch(Dispatchers.Main) {
            if (mvBusy != null) stopViews()
            phoneJobNow()?.takeIf { it.id !in stopping }?.let { stopJob(it.id) }
        } }
        // calcolo in secondo piano: finché il telefono lavora c'è un servizio in primo piano con la notifica
        viewModelScope.launch {
            snapshotFlow {
                val run = phoneJobNow()
                val mac = jobs.values.firstOrNull { it.isRunning && !it.isPhone && isComputing(it.id) }
                val gb = genBusy
                when {
                    run != null -> {
                        val ph = phases[run.id].orEmpty()
                        val fase = if (ph.isNotEmpty()) "fase ${ph.size} · " else ""
                        Notice(true, "${run.name} — $fase${run.step.ifBlank { "in corso" }}",
                            progress[run.id]?.let { (it * 100).toInt() } ?: -1, runStart(run.id), stoppable = run.id !in stopping)
                    }
                    gb != null -> Notice(true, "Immagine: ${genStep.ifBlank { "in corso" }}", (gb * 100).toInt(), genStart)
                    mvBusy != null -> Notice(true, "Sei viste: ${mvStep.ifBlank { "in corso" }}", ((mvBusy ?: 0f) * 100).toInt(), mvStart, stoppable = true)
                    // lavoro sul Mac: la notifica tiene vivo l'invio delle foto e il controllo anche a schermo spento
                    mac != null -> {
                        val pct = macOverall(mac.id)
                        val left = macRemaining(mac.id)
                        Notice(true, "${mac.name} — ${mac.step.ifBlank { "sul ${remoteName(mac.engine)}" }}" +
                            (pct?.let { " · ${(it * 100).toInt()}%" } ?: "") +
                            (left?.takeIf { it > 0 }?.let { " · mancano ~${fmtTime(roundEta(it))}" } ?: ""),
                            pct?.let { (it * 100).toInt() } ?: -1, macRun[mac.id]?.startedAt ?: runStart(mac.id))
                    }
                    else -> Notice(false, "", 0, 0L)
                }
            }.distinctUntilChanged().collect { n ->
                if (n.busy) ComputeService.update(ctx, n.text, if (n.pct < 0) -1f else n.pct / 100f, n.since, n.stoppable) else ComputeService.stop(ctx)
            }
        }
    }


    // stato del telefono (memoria, calore, ultima chiusura): in engine/DeviceMonitor.kt
    /** Memoria adesso: (usata dall'app, libera per Android) in MB, per l'indicatore dal vivo durante il calcolo. */
    fun memNow(): Pair<Long, Long> = runCatching { MemLog.procStatus().first to device.availMb() }.getOrDefault(0L to 0L)
    private fun lastExitReason(): String? = device.lastExitReason()
    private fun lastExitCode(): Int? = device.lastExitCode()
    private fun lowMemory(): Boolean = device.lowMemory()
    private fun tooHot(): Boolean = device.tooHot()
    private fun availMb(): Long = device.availMb()
    private fun totalMb(): Long = device.totalMb()

    /**
     * Aspetta che il telefono abbia memoria libera per caricare un modello di needMb MB (con un po' di margine).
     * Nel frattempo dice cosa aspetta; dopo 20 minuti si arrende con un messaggio chiaro.
     */
    /** Aspetta la memoria; con [giveUpSec] > 0 dopo quel tempo torna false invece di dare errore (per ripiegare). */
    private suspend fun awaitMemory(needMb: Long, hint: String, giveUpSec: Int = 0, show: (String) -> Unit): Boolean {
        if (needMb <= 0) return true
        val want = needMb + 200  // la stima di Android conta già la cache che può liberare: niente margini larghi, o si aspetta per niente
        var t0 = 0L
        while (true) {
            val free = availMb()
            if (free >= want && !lowMemory()) return true
            if (t0 == 0L) { t0 = System.currentTimeMillis(); images.reset(); System.gc() }
            val waited = ((System.currentTimeMillis() - t0) / 1000).toInt()
            if (giveUpSec > 0 && waited >= giveUpSec) return false
            if (waited > 20 * 60) throw Exception("Memoria insufficiente: servono circa $want MB, il telefono ne ha liberi $free " +
                "dopo 20 minuti di attesa. Chiudi le altre app e riprova. $hint".trim())
            show("In attesa di memoria libera: servono ~$want MB, liberi $free MB. Chiudi le app che non usi: riparte da solo " +
                "(in attesa da ${fmtTime(waited)}). $hint".trim())
            delay(3000)
        }
    }

    /**
     * Pausa (sul thread di calcolo) finché la memoria del telefono resta agli sgoccioli o il telefono è troppo
     * caldo; al massimo 15 minuti. Col caldo Android rallenta la CPU per conto suo e, se insiste, chiude le app:
     * meglio fermarsi un paio di minuti fra un passo e l'altro e ripartire a piena velocità.
     */
    private fun pauseWhileLowMemory(show: (String) -> Unit) {
        if (!lowMemory() && !tooHot()) return
        val t0 = System.currentTimeMillis()
        if (lowMemory()) System.gc()
        while ((lowMemory() || tooHot()) && System.currentTimeMillis() - t0 < 15 * 60_000L) {
            Stop.check()
            val why = if (lowMemory()) "memoria del telefono quasi finita" else "telefono molto caldo, lo lascio raffreddare"
            show("in pausa: $why, riprende da solo (${fmtTime(((System.currentTimeMillis() - t0) / 1000).toInt())})")
            Thread.sleep(2000)
        }
    }

    /** Android non deve «addormentare» l'app durante un calcolo lungo a schermo spento (Xiaomi in particolare). */
    val backgroundAllowed: Boolean get() =
        (ctx.getSystemService(android.content.Context.POWER_SERVICE) as android.os.PowerManager).isIgnoringBatteryOptimizations(ctx.packageName)
    fun backgroundIntent() = Intent(android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
        Uri.parse("package:${ctx.packageName}"))

    // ------------------------------------------------------------------ TripoSG (telefono, alta fedeltà)
    val sg = TripoSgEngine.get(app)
    var sgReady by mutableStateOf(sg.ready)
    var sgHasFull by mutableStateOf(sg.hasFull)
    var sgDl by mutableStateOf<Float?>(null)
    var sgMsg by mutableStateOf("")
    var sgSteps by mutableStateOf(prefs.getInt("sgSteps2", 15))
        private set
    fun updateSgSteps(n: Int) { sgSteps = n; prefs.edit().putInt("sgSteps2", n).apply(); customPreset() }
    /** «gettoni»: quanto è fine la forma; il tempo cresce più che in proporzione */
    var sgTokens by mutableStateOf(prefs.getInt("sgTokens", 1024))
        private set
    fun updateSgTokens(n: Int) { sgTokens = n; prefs.edit().putInt("sgTokens", n).apply(); customPreset() }
    /** guida con/senza immagine solo nei primi passi (quasi metà del lavoro in meno, forma praticamente uguale) */
    var sgShortCfg by mutableStateOf(prefs.getBoolean("sgShortCfg", true))
        private set
    fun updateSgShortCfg(on: Boolean) { sgShortCfg = on; prefs.edit().putBoolean("sgShortCfg", on).apply(); customPreset() }
    private val sgCfgFrac: Float get() = if (sgShortCfg) (sg.meta?.optDouble("cfg_frac", 0.6)?.toFloat() ?: 0.6f) else 1f
    /** Precisione desiderata del trasformatore: "q4" veloce, "q8" alta fedeltà, "q16" quasi piena, "fp32" massima. */
    var sgPrec by mutableStateOf(prefs.getString("sgPrec", null) ?: if (prefs.getBoolean("sgFull2", false)) "fp32" else "q4")
        private set
    fun updateSgPrec(p: String) { sgPrec = p; prefs.edit().putString("sgPrec", p).apply(); customPreset() }
    val sgFull: Boolean get() = sgPrec == "fp32"
    var sgHasQ8 by mutableStateOf(sg.hasQ8)
    var sgHasQ16 by mutableStateOf(sg.hasQ16)
    /** La piena precisione ha già fatto chiudere l'app su questo telefono: da allora si usa l'8 bit (finché non si riprova). */
    var sgFp32Crashed by mutableStateOf(prefs.getBoolean("sgFp32Crashed", false))
        private set
    fun retryFp32() {
        sgFp32Crashed = false; sgQ16Crashed = false; sgQ8Crashed = false
        prefs.edit().putBoolean("sgFp32Crashed", false).putBoolean("sgQ16Crashed", false).putBoolean("sgQ8Crashed", false).apply()
    }
    /** Il 16 bit ha già fatto chiudere l'app su questo telefono: da allora si usa da solo l'8 bit (finché non si riprova). */
    var sgQ16Crashed by mutableStateOf(prefs.getBoolean("sgQ16Crashed", false))
        private set
    /** L'8 bit ha già fatto chiudere l'app su questo telefono: da allora si usa il 4 bit (finché non si riprova). */
    var sgQ8Crashed by mutableStateOf(prefs.getBoolean("sgQ8Crashed", false))
        private set
    /** Segno «sto caricando/calcolando con questo livello»: se al riavvio c'è ancora, Android ha chiuso l'app lì. */
    private val sgLoadingMark get() = File(sg.dir, "caricamento_fp32.txt")

    /**
     * Profilo di memoria: sceglie come far girare il trasformatore con la memoria che c'è ADESSO.
     *  - piena precisione normale se ci stanno pesi + copia pre-impacchettata + attivazioni;
     *  - piena precisione snella (pesi mappati dal file, niente seconda copia) su telefoni da ≥ 11 GB;
     *  - altrimenti 16 bit, poi 8 bit, poi 4 bit. Se la piena precisione ha già fatto chiudere l'app, si passa da sola
     *    alla versione ridotta più fedele scaricata (16 bit, se no 8 bit).
     * Restituisce il livello e la memoria da aspettare prima di caricarlo.
     */
    fun sgPickTier(prec: String = sgPrec): Pair<TripoSgEngine.Tier, Long> {
        val tier = SgTierPolicy.pick(prec, sgEnv())
        return tier to SgTierPolicy.needMb(tier) { sg.weightsMb(it) }
    }

    /** Stato per la scelta del livello: cosa è scaricato, cosa ha già chiuso l'app, memoria adesso. */
    private fun sgEnv(): SgTierPolicy.Env {
        val has = buildSet {
            if (sg.hasFull) { add(SgTier.FP32); add(SgTier.FP32_LEAN) }
            if (sg.hasQ16) add(SgTier.Q16); if (sg.hasQ8) add(SgTier.Q8); if (sg.hasFast) add(SgTier.Q4)
        }
        val crashed = buildSet {
            if (sgFp32Crashed) addAll(SgTierPolicy.crashSet(SgTier.FP32))
            if (sgQ16Crashed) add(SgTier.Q16); if (sgQ8Crashed) add(SgTier.Q8)
        }
        return SgTierPolicy.Env(has, crashed, availMb(), totalMb()) { sg.weightsMb(it) }
    }

    init {
        // l'ultima volta Android ha chiuso l'app mentre il trasformatore caricava o calcolava: si segna quel livello
        // come «troppo pesante per questo telefono» e la catena scende (32 → 16 → 8 → 4 bit, mai al contrario).
        // Una chiusura voluta (arresto forzato, aggiornamento dell'app) non conta.
        if (sgLoadingMark.exists()) {
            val lines = runCatching { sgLoadingMark.readLines().map { it.trim() } }.getOrDefault(emptyList())
            sgLoadingMark.delete()
            val tier = SgTier.entries.firstOrNull { it.name == lines.getOrNull(0) } ?: SgTier.FP32
            val jobId = lines.getOrNull(1).orEmpty()
            val code = lastExitCode()
            val wanted = code == android.app.ApplicationExitInfo.REASON_USER_STOPPED ||
                code == android.app.ApplicationExitInfo.REASON_USER_REQUESTED ||
                code == android.app.ApplicationExitInfo.REASON_PACKAGE_UPDATED
            if (jobId.isNotBlank()) runCatching {
                MemLog(File(store.dir(jobId), "diagnosi/memoria.txt"), ctx)
                    .note("CHIUSURA durante ${tier.name}: ${lastExitReason() ?: "motivo non noto"}" + (if (wanted) " (voluta: livello non segnato)" else ""))
            }
            if (!wanted) when (tier) {
                SgTier.Q16 -> {
                    sgQ16Crashed = true
                    prefs.edit().putBoolean("sgQ16Crashed", true).apply()
                    sgMsg = "Il 16 bit ha fatto chiudere l'app per memoria: da ora si usa da solo l'8 bit. Puoi riprovarlo in Opzioni."
                }
                SgTier.Q8 -> {
                    sgQ8Crashed = true
                    prefs.edit().putBoolean("sgQ8Crashed", true).apply()
                    sgMsg = "L'8 bit ha fatto chiudere l'app per memoria: da ora si usa da solo il 4 bit. Puoi riprovarlo in Opzioni."
                }
                SgTier.Q4 -> sgMsg = "Il 4 bit ha fatto chiudere l'app: è il livello più leggero, chiudi le altre app o abbassa i gettoni in Opzioni."
                else -> {
                    sgFp32Crashed = true
                    prefs.edit().putBoolean("sgFp32Crashed", true).apply()
                    sgMsg = "La piena precisione ha fatto chiudere l'app: da ora si usa da sola la versione a 16 bit o a 8 bit (se scaricata). " +
                        "Puoi riprovarla in Opzioni."
                }
            }
        }
        // il 16 bit chiudeva l'app perché srotolava i pesi tutti insieme: corretto (OnnxLight), quindi si riprova una volta
        if (!prefs.contains("sgQ16Ordinato")) {
            prefs.edit().putBoolean("sgQ16Ordinato", true).putBoolean("sgQ16Crashed", false).apply()
            if (sgQ16Crashed) { sgQ16Crashed = false; sgMsg = "Il 16 bit ora usa molta meno memoria: torna disponibile." }
        }
    }
    /** Griglia più fine che la memoria dell'app regge (la superficie poi si rifinisce sul modello vero). */
    val sgMaxRes: Int = run {
        val mb = (app.getSystemService(android.content.Context.ACTIVITY_SERVICE) as android.app.ActivityManager).largeMemoryClass
        when { mb >= 3000 -> 513; mb >= 1000 -> 385; else -> 257 }
    }
    var sgRes by mutableStateOf(prefs.getInt("sgRes", 257).coerceAtMost(sgMaxRes))
        private set
    fun updateSgRes(n: Int) { sgRes = n.coerceAtMost(sgMaxRes); prefs.edit().putInt("sgRes", sgRes).apply(); customPreset() }

    /**
     * «Varianti ×N»: quante forme diverse (semi diversi) prova TripoSG nei primi passi prima di scegliere quella la cui
     * sagoma combacia meglio con la foto ([it.nik.foto3d.engine.SeedScreen]). 1 = come prima.
     */
    var sgVariants by mutableStateOf(prefs.getInt("sgVariants", 3))
        private set
    fun updateSgVariants(n: Int) { sgVariants = n.coerceIn(1, 5); prefs.edit().putInt("sgVariants", sgVariants).apply(); customPreset() }

    /**
     * «Forme da provare»: TripoSG parte da rumore casuale, e con la stessa foto un seme può venire molto meglio di un altro.
     * Ogni forma si genera fino in fondo e il voto sulle foto (sagoma e normali, [Fidelity]) sceglie. Dopo i primi passi non
     * si può ancora dire quale verrà meglio (misurato sul banco), quindi niente scorciatoie: ×3 costa tre volte tanto.
     */
    var sgTries by mutableStateOf(prefs.getInt("sgTries", 1))
        private set
    fun updateSgTries(n: Int) { sgTries = n.coerceIn(1, 4); prefs.edit().putInt("sgTries", sgTries).apply() }

    /**
     * Qualità in un solo comando (come «High» di Rodin): imposta insieme gettoni, passi, guida, precisione, griglia e
     * varianti. "" = personalizzata (una delle voci cambiata a mano).
     * I valori di prima (4 bit, 1024 gettoni, 15 passi, griglia 257) erano tarati per la velocità: TripoSG è addestrato
     * con 2048 gettoni e 50 passi, e con la metà dei gettoni perde proprio i dettagli piccoli.
     */
    var sgPreset by mutableStateOf(prefs.getString("sgPreset", "") ?: "")
        private set
    private fun customPreset() { if (!applyingPreset && sgPreset.isNotEmpty()) { sgPreset = ""; prefs.edit().putString("sgPreset", "").apply() } }
    private var applyingPreset = false

    fun applySgPreset(p: String) {
        applyingPreset = true
        try {
            when (p) {
                "bozza" -> { updateSgTokens(512); updateSgSteps(10); updateSgShortCfg(true); updateSgPrec("q4"); updateSgRes(257); updateSgVariants(1) }
                "normale" -> { updateSgTokens(1024); updateSgSteps(20); updateSgShortCfg(true); updateSgPrec("q8"); updateSgRes(257); updateSgVariants(1) }
                // «Alta» = 2048 gettoni, 30 passi, guida nel 60% dei passi. Misurato sul banco di prova (8 statue, run
                // 48953668394): F-score 1% medio 56.2 contro 55.6 delle impostazioni ufficiali (50 passi, guida piena)
                // e 55.9 del modello a 32 bit: stessa fedeltà a metà tempo, quindi niente 50 passi.
                // Griglia 257: con la rifinitura sul modello vero la 385 dà gli stessi numeri (misurato) e costa tre volte la memoria.
                "alta" -> { updateSgTokens(2048); updateSgSteps(30); updateSgShortCfg(true); updateSgPrec("q8"); updateSgRes(257); updateSgVariants(3) }
                "massima" -> { updateSgTokens(2048); updateSgSteps(50); updateSgShortCfg(false); updateSgPrec("q16"); updateSgRes(513); updateSgVariants(5) }
                else -> return
            }
        } finally { applyingPreset = false }
        sgPreset = p; prefs.edit().putString("sgPreset", p).apply()
    }

    init {
        // una volta sola: chi aveva i valori veloci di prima passa ad «Alta» (poi decide lui)
        if (!prefs.contains("sgPreset")) applySgPreset("alta")
        // una volta sola: chi ha avuto «Alta» a 50 passi (versione di stamattina) torna a 30 passi, misurati uguali
        if (!prefs.getBoolean("sgPresetBanco", false)) {
            if (sgPreset == "alta" || sgPreset == "normale") applySgPreset(sgPreset)
            prefs.edit().putBoolean("sgPresetBanco", true).apply()
        }
    }
    private val sgUrl: String get() = BuildConfig.MODEL_URL.replace("/modello-v1", "/triposg-v1")

    /** Scarica TripoSG dalla pagina Releases (release «triposg-v1»). full = anche il trasformatore a piena precisione. */
    fun downloadSg(prec: String = sgPrec) {
        if (sgDl != null) return
        sgDl = 0f; sgMsg = "Collegamento a internet…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val c = MacClient(sgUrl)
                sg.dir.mkdirs()
                val mf = File(sg.dir, "meta.download.json")
                // conversione installata o, se un'installazione si è interrotta, quella che si stava scaricando
                val had = sg.meta ?: runCatching { JSONObject(mf.readText()) }.getOrNull()
                c.download("/meta.json", mf)
                val meta = JSONObject(mf.readText())
                val sizes = meta.optJSONObject("files") ?: JSONObject()
                // la stessa? allora i file completi non si riscaricano; se è nuova, tutto da capo
                val same = had?.optLong("version", -1L) == meta.optLong("version", -2L)
                val fp = meta.optJSONObject("transformer_fp32")
                // l'8 bit veloce (MatMulNBits) sostituisce il vecchio 8 bit quando la release lo ha: stessa fedeltà, calcolo a 8 bit
                val q8 = meta.optJSONObject("transformer_q8n") ?: meta.optJSONObject("transformer_q8")
                val q8f = if (meta.has("transformer_q8n")) listOf("transformer_q8n.onnx", "transformer_q8n.onnx.data")
                          else listOf("transformer_q8.onnx", "transformer_q8.onnx.data")
                val q16 = meta.optJSONObject("transformer_q16")
                val useFull = prec == "fp32" && fp != null
                val useQ16 = prec == "q16" && q16 != null
                fun partsOf(o: JSONObject?) = o?.optJSONArray("parts")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
                val parts = partsOf(fp)
                val parts16 = partsOf(q16)
                val list = arrayListOf("image_encoder.onnx", "vae_latents.onnx", "vae_query.onnx")
                when {
                    useFull -> {
                        list.add("transformer_fp32.onnx")
                        // l'8 bit insieme alla piena precisione: è il ripiego automatico se la memoria non basta
                        if (q8 != null) list.addAll(q8f)
                    }
                    useQ16 -> {
                        list.add("transformer_q16.onnx")
                        // l'8 bit insieme al 16 bit: è il ripiego automatico se la memoria non basta
                        if (q8 != null) list.addAll(q8f)
                    }
                    prec == "q8" && q8 != null -> list.addAll(q8f)
                    prec == "q16" && q8 != null -> list.addAll(q8f)
                    else -> list.addAll(listOf("transformer.onnx", "transformer.onnx.data"))
                }
                if (prec == "q8" && q8 == null) withContext(Dispatchers.Main) {
                    sgMsg = "La versione a 8 bit non è ancora pubblicata su GitHub: scarico la veloce, riprova più tardi."
                }
                if (prec == "q16" && q16 == null) withContext(Dispatchers.Main) {
                    sgMsg = "La versione a 16 bit non è ancora pubblicata su GitHub: scarico " +
                        (if (q8 != null) "l'8 bit" else "la veloce") + ", riprova più tardi."
                }
                val all = list + (if (useFull) parts else emptyList()) + (if (useQ16) parts16 else emptyList())
                if (!same) {
                    // conversione nuova: i file della vecchia che non si riscaricano (es. il trasformatore dell'altra
                    // versione) non devono restare, altrimenti si mischierebbero pezzi di due conversioni diverse
                    File(sg.dir, "meta.json").delete()
                    sg.dir.listFiles()?.filter { it.name != mf.name && (it.name.endsWith(".onnx") || it.name.endsWith(".data") || it.name.contains(".part")) }
                        ?.forEach { it.delete() }
                    withContext(Dispatchers.Main) { sgReady = false; sgHasFull = false }
                }
                val total = all.sumOf { sizes.optLong(it) }.coerceAtLeast(1)
                val free = android.os.StatFs(sg.dir.path).availableBytes
                // quello che c'è già (file completi, a metà o pezzi già riuniti) non occupa altro spazio
                val need = total - (sg.dir.listFiles()?.filter { x -> all.any { x.name.startsWith(it.substringBefore(".part")) } }?.sumOf { it.length() } ?: 0L)
                    .coerceAtMost(total) + 500_000_000L +
                    (all.filter { ".part" in it }.maxOfOrNull { sizes.optLong(it) } ?: 0L)  // mentre si riunisce, un pezzo sta due volte sul disco
                if (free < need) throw Exception("Spazio libero insufficiente: servono circa ${need / 1_000_000_000} GB, liberi ${free / 1_000_000_000} GB.")
                var done = 0L
                fun fetch(name: String, dest: File, label: String) {
                    val size = sizes.optLong(name)
                    viewModelScope.launch(Dispatchers.Main) { sgMsg = "$label (${size / 1_000_000} MB)…" }
                    c.download("/$name", dest) { p -> viewModelScope.launch(Dispatchers.Main) { sgDl = (done + p * size) / total } }
                    done += size
                }
                for (name in list) {
                    val dest = File(sg.dir, name)
                    if (same && dest.exists() && dest.length() == sizes.optLong(name, -1)) { done += dest.length(); continue }
                    fetch(name, dest, "Scarico $name")
                }
                // i trasformatori grandi sono divisi in pezzi sotto i 2 GB: si riuniscono qui, un pezzo alla volta
                fun joinParts(dataName: String, ps: List<String>, label: String) {
                    val data = File(sg.dir, dataName)
                    val expected = ps.sumOf { sizes.optLong(it) }
                    if (!same || data.length() != expected) {
                        // pezzi già riuniti prima di un'interruzione: si tengono quelli interi, l'ultimo a metà si taglia via
                        var k = 0; var ok = 0L
                        while (same && k < ps.size && ok + sizes.optLong(ps[k]) <= data.length()) ok += sizes.optLong(ps[k++])
                        if (data.exists()) java.io.RandomAccessFile(data, "rw").use { it.setLength(ok) }
                        done += ok
                        for ((i, pn) in ps.withIndex()) {
                            if (i < k) continue
                            val tmp = File(sg.dir, pn)
                            if (same && tmp.length() == sizes.optLong(pn)) done += tmp.length()
                            else fetch(pn, tmp, "$label, pezzo ${i + 1} di ${ps.size}")
                            java.io.FileOutputStream(data, true).use { out -> tmp.inputStream().use { it.copyTo(out, 1 shl 20) } }
                            tmp.delete()
                        }
                        if (data.length() != expected) { data.delete(); throw Exception("pezzi di $dataName incompleti") }
                    } else done += expected
                }
                if (useFull) joinParts(fp!!.optString("data", "transformer_fp32.onnx.data"), parts, "Scarico il trasformatore completo")
                if (useQ16) joinParts(q16!!.optString("data", "transformer_q16.onnx.data"), parts16, "Scarico il trasformatore a 16 bit")
                File(sg.dir, "meta.json").delete()
                mf.renameTo(File(sg.dir, "meta.json"))
                // c'è l'8 bit veloce: il vecchio 8 bit (stessi pesi, calcolo a 32 bit) occupa solo spazio
                if (sg.hasQ8n) listOf("transformer_q8.onnx", "transformer_q8.ord.onnx", "transformer_q8.onnx.data").forEach { File(sg.dir, it).delete() }
                withContext(Dispatchers.Main) {
                    sgReady = sg.ready; sgHasFull = sg.hasFull; sgHasQ8 = sg.hasQ8; sgHasQ16 = sg.hasQ16; sgDl = null
                    sgMsg = if (sg.ready) "TripoSG installato ✓" else "Download incompleto: riprova."
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    sgDl = null
                    sgMsg = "Download fallito: ${e.message}. Se TripoSG è appena stato convertito, aspetta che GitHub finisca e riprova."
                }
            }
        }
    }

    // ------------------------------------------------------------------ aiuti per la forma (release «aiuti-v1»)
    val depthEng = DepthEngine.get(app)
    var aiutiReady by mutableStateOf(depthEng.ready)
    var aiutiDl by mutableStateOf<Float?>(null)
    var aiutiMsg by mutableStateOf("")
    private val aiutiUrl: String get() = BuildConfig.MODEL_URL.replace("/modello-v1", "/aiuti-v1")
    /**
     * Profondità dalla foto sul davanti (e viso e mani fini, e le altre foto). Spenta di serie: misurata su 8 forme note
     * (tools/bench, bench_tripoSR) peggiora quasi sempre il motore. Chiave nuova, così si spegne anche dove era accesa.
     */
    var guideDepth by mutableStateOf(prefs.getBoolean("guideDepth2", false)); private set
    fun updateGuideDepth(on: Boolean) { guideDepth = on; prefs.edit().putBoolean("guideDepth2", on).apply() }
    /** viso: dettaglio ad alta risoluzione e rilievo in scala coi 478 punti */
    var guideFace by mutableStateOf(prefs.getBoolean("guideFace", true)); private set
    fun updateGuideFace(on: Boolean) { guideFace = on; prefs.edit().putBoolean("guideFace", on).apply() }
    /** mani: dettaglio e dita separate */
    var guideHands by mutableStateOf(prefs.getBoolean("guideHands", true)); private set
    fun updateGuideHands(on: Boolean) { guideHands = on; prefs.edit().putBoolean("guideHands", on).apply() }
    /** retro dal modello più simile della libreria (se affidabile o discreto); spento di serie: al banco peggiora la forma intera (nefertiti da 63 a 53 punti F1) */
    var guideLib by mutableStateOf(prefs.getBoolean("guideLib2", false)); private set
    fun updateGuideLib(on: Boolean) { guideLib = on; prefs.edit().putBoolean("guideLib2", on).apply() }
    /** quanto pesa la profondità della foto sul davanti (0,3 leggera … 0,9 forte) */
    var guideStrength by mutableStateOf(prefs.getFloat("guideStrength", 0.6f)); private set
    fun updateGuideStrength(v: Float) { guideStrength = v; prefs.edit().putFloat("guideStrength", v).apply() }
    /** mani rifatte dai 21 punti (dita vere invece della «moffola» del motore) */
    var guideHandParts by mutableStateOf(prefs.getBoolean("guideHandParts2", false)); private set
    fun updateGuideHandParts(on: Boolean) { guideHandParts = on; prefs.edit().putBoolean("guideHandParts2", on).apply() }
    /** testa completa dai punti del viso (testa deformabile della libreria pronta): riempie retro e lati nascosti */
    var guideHead by mutableStateOf(prefs.getBoolean("guideHead", true)); private set
    fun updateGuideHead(on: Boolean) { guideHead = on; prefs.edit().putBoolean("guideHead", on).apply() }
    private var headTpl: Pair<Long, HeadFit.Template>? = null
    /** Testa deformabile v2 (dalla release «testa-v2», 1,1 MB): è dentro l'app, si copia al primo avvio. Niente internet. */
    private fun installHeadV2() {
        val dir = File(ctx.filesDir, "testa_v2")
        if (File(dir, "testa.bin").exists()) return
        runCatching {
            val tmp = File(ctx.filesDir, "testa_v2.nuova").apply { deleteRecursively(); mkdirs() }
            ctx.assets.open("testa/testa.bin").use { i -> File(tmp, "testa.bin").outputStream().use { i.copyTo(it) } }
            dir.deleteRecursively()
            if (!tmp.renameTo(dir)) tmp.deleteRecursively()
        }
    }

    /** Testa deformabile dalla libreria pronta (testa.bin), letta una volta. null se la libreria non la porta. */
    private fun headTemplate(): HeadFit.Template? {
        // la testa v2 (corrispondenze trovate con MediaPipe) vince su quella della libreria pronta
        val f = File(ctx.filesDir, "testa_v2/testa.bin").takeIf { it.exists() } ?: File(catalog.dir, "testa.bin")
        if (!f.exists()) return null
        headTpl?.let { if (it.first == f.lastModified()) return it.second }
        return HeadFit.load(f)?.also { headTpl = f.lastModified() to it }
    }
    /** acceleratore per TripoSG: "cpu" o "xnnpack" (vale dalla prossima generazione) */
    var accel by mutableStateOf(prefs.getString("accel", "cpu") ?: "cpu"); private set
    fun updateAccel(v: String) { accel = v; prefs.edit().putString("accel", v).apply(); TripoSgEngine.accel = v }
    private val accelInit = run { TripoSgEngine.accel = accel }

    /** Condivide il rapporto di prova di un modello (JSON). */
    /**
     * Rapporto di prova (più le note di diagnosi dello scontorno) negli appunti, da incollare in chat:
     * più semplice del menu di condivisione. Testo compatto (senza rientri) per stare negli appunti.
     */
    /** Testo del rapporto (null se non c'è): lo stesso che va negli appunti, da mostrare prima di copiarlo. */
    fun reportText(id: String): String? {
        val f = store.file(id, "rapporto.json")
        if (!f.exists()) { toast = "Nessun rapporto: rielabora il modello con questa versione dell'app."; return null }
        val sb = StringBuilder()
        sb.append("RAPPORTO FOTO3D · ").append(jobs[id]?.engineLabel ?: "").append(" · app ").append(BuildConfig.VERSION_NAME).append('\n')
        sb.append(runCatching { JSONObject(f.readText()).toString() }.getOrElse { f.readText() })
        File(store.dir(id), "diagnosi").listFiles { x -> x.name.endsWith(".txt") }?.sortedBy { it.name }?.forEach { t ->
            sb.append("\n--- ").append(t.name).append('\n').append(t.readText().take(4000))
        }
        // niente percorsi interni del telefono (contengono il nome del pacchetto e dell'utente Android)
        return sb.toString().replace(ctx.filesDir.parent ?: "\u0000", "…").replace(ctx.cacheDir.path, "…")
    }

    /** Copia negli appunti il testo già mostrato all'utente (segnato come sensibile: Android 13+ non lo mostra in anteprima). */
    fun copyReport(text: String) {
        val cm = ctx.getSystemService(android.content.Context.CLIPBOARD_SERVICE) as android.content.ClipboardManager
        val clip = android.content.ClipData.newPlainText("Rapporto Foto3D", text)
        clip.description.extras = android.os.PersistableBundle().apply {
            putBoolean(if (android.os.Build.VERSION.SDK_INT >= 33) android.content.ClipDescription.EXTRA_IS_SENSITIVE
                       else "android.content.extra.IS_SENSITIVE", true)
        }
        cm.setPrimaryClip(clip)
        toast = "Rapporto copiato (${text.length / 1000} kB di testo): incollalo nella chat con Claude"
    }

    fun shareReport(id: String, open: (Intent) -> Unit) {
        val f = store.file(id, "rapporto.json")
        if (!f.exists()) { toast = "Nessun rapporto: rielabora il modello con questa versione dell'app."; return }
        shareFile(id, f, "application/json", "Invia il rapporto di prova a…")?.let(open)
    }

    /** Scarica Depth Anything V2 Small e i punti di viso e mani di MediaPipe (~110 MB, una volta). */
    fun downloadAiuti() {
        if (aiutiDl != null) return
        aiutiDl = 0f; aiutiMsg = "Collegamento a internet…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val c = MacClient(aiutiUrl)
                depthEng.dir.mkdirs()
                val mf = File(depthEng.dir, "meta.download.json")
                c.download("/meta.json", mf)
                val meta = JSONObject(mf.readText())
                val sizes = meta.optJSONObject("files") ?: JSONObject()
                // reti delle normali (meta.json → normals): MoGe-2 per tutto; Sapiens (1,4 GB, solo persone) solo se MoGe-2 manca
                val normalFiles = meta.optJSONObject("normals")?.let { nn -> nn.keys().asSequence().filter { it != "sapiens" || (!nn.has("moge_b") && !nn.has("moge_l")) }.mapNotNull { nn.optJSONObject(it)?.optString("file") }.toList() } ?: emptyList()
                val list = (listOf("depth_anything_v2_small.onnx", "face_landmarker.task", "hand_landmarker.task",
                    OfflineSegmenter.FILE, HairSegmenter.FILE) + normalFiles).filter { sizes.has(it) }
                val total = list.sumOf { sizes.optLong(it) }.coerceAtLeast(1)
                var done = 0L
                for (name in list) {
                    val size = sizes.optLong(name)
                    val dest = File(depthEng.dir, name)
                    if (dest.exists() && dest.length() == size) { done += size; continue }
                    withContext(Dispatchers.Main) { aiutiMsg = "Scarico $name (${size / 1_000_000} MB)…" }
                    val tmp = File(depthEng.dir, "$name.part")
                    c.download("/$name", tmp) { p -> viewModelScope.launch(Dispatchers.Main) { aiutiDl = (done + p * size) / total } }
                    tmp.renameTo(dest)
                    done += size
                }
                File(depthEng.dir, "meta.json").delete(); mf.renameTo(File(depthEng.dir, "meta.json"))
                withContext(Dispatchers.Main) {
                    aiutiReady = depthEng.ready; aiutiDl = null
                    aiutiMsg = if (depthEng.ready) "Aiuti installati ✓" + (if (depthEng.hasLandmarks) " (profondità, viso e mani)" else " (solo profondità)") +
                        (if (OfflineSegmenter.available) " · scontorno offline ✓" else "") else "Download incompleto: riprova."
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    aiutiDl = null
                    aiutiMsg = "Download fallito: ${e.message}. Se GitHub sta ancora preparando gli aiuti, aspetta e riprova."
                }
            }
        }
    }

    /**
     * Il modello più simile della libreria per guidare il retro: cercato con la foto principale, preso solo se la
     * somiglianza è almeno «discreta», girato e specchiato al grado come nella foto. null se niente di adatto.
     */
    private fun libGuideFor(fg: Bitmap, report: JSONObject? = null, others: List<Bitmap> = emptyList()): ShapeGuide.LibGuide? {
        val q = library.query(fg, sg.takeIf { it.ready }, depthEng)
        // con le altre foto (lati, retro) si cercano più candidati e si tengono quelli che tornano da più lati
        val top = if (others.isEmpty()) 2 else 6
        val mine = library.search(q, top)
        val ready = runCatching { catalog.search(q, top) }.getOrDefault(emptyList())
        data class C(val key: String, val score: Float, val dino: Boolean, val az: Float, val el: Float, val name: String, val info: JSONObject?,
                     val fam: String, val load: () -> Mesh)
        val cands0 = mine.map { m -> C("t:${m.item.id}", m.score, m.dino != null, m.azimuth, m.elevation, m.item.name, m.item.info, m.item.family, { Mesh.load(library.model(m.item.id)) }) } +
            ready.map { h -> C("c:${h.entry.n}", h.score, h.dino != null, h.azimuth, h.elevation, h.entry.name, h.entry.info, h.entry.family, {
                val f = File(ctx.cacheDir, "guida_lib.bin"); f.writeBytes(catalog.fetchModel(catUrl, h.entry)); Mesh.load(f) }) }
        // punteggio da più foto: media fra la principale (conta di più) e il miglior punteggio dello stesso modello
        // visto da ogni altra foto; un modello che le altre foto non trovano scende
        val cands = if (others.isEmpty()) cands0 else {
            val extra = others.mapNotNull { b ->
                runCatching {
                    val q2 = library.query(b, sg.takeIf { it.ready }, null)
                    (library.search(q2, 12).associate { "t:${it.item.id}" to it.score } +
                        runCatching { catalog.search(q2, 12) }.getOrDefault(emptyList()).associate { "c:${it.entry.n}" to it.score })
                }.getOrNull()
            }
            if (extra.isEmpty()) cands0 else cands0.map { c ->
                val o = extra.map { it[c.key] ?: (c.score * 0.6f) }.average().toFloat()
                c.copy(score = 0.6f * c.score + 0.4f * o)
            }.also { list ->
                report?.put("libreria_piu_foto", JSONObject().put("foto_in_piu", extra.size)
                    .put("punteggi", JSONArray(list.sortedByDescending { it.score }.take(4).map { JSONObject().put("nome", it.name).put("punteggio", it.score.toDouble()) })))
            }
        }
        // tre domini (umano, oggetti, natura): la foto (etichette ML Kit) e la libreria (famiglie dei candidati) si
        // correggono a vicenda; poi il dominio deciso abbassa i candidati di un altro dominio
        // votano solo i candidati che somigliano davvero: una ciabatta al 24% non deve spostare una foto di persone
        val dom = Domain.decide(runCatching { web.rawLabels(fg) }.getOrDefault(emptyList()),
            cands.filter { it.score >= LibMatch.weakAt(it.dino) }.map { it.fam to it.score })
        report?.put("dominio", Domain.toJson(dom))
        val best = cands.map { it.copy(score = it.score * Domain.factor(dom, it.fam)) }.maxByOrNull { it.score } ?: return null
        report?.put("libreria", JSONObject().put("candidati", JSONArray((mine.map { m ->
                JSONObject().put("nome", m.item.name).put("tua", true).put("punteggio", m.score.toDouble()).put("sagoma", m.silIou.toDouble())
                    .put("contorno", (m.contour ?: 0f).toDouble()).put("contenuto", (m.dino ?: -1f).toDouble()).put("azimut", m.azimuth.toDouble())
            } + ready.map { h ->
                JSONObject().put("nome", h.entry.name).put("tua", false).put("punteggio", h.score.toDouble()).put("sagoma", h.iou.toDouble())
                    .put("contorno", h.contour.toDouble()).put("contenuto", (h.dino ?: -1f).toDouble()).put("azimut", h.azimuth.toDouble())
            }))).put("profondita_foto", q.depth != null))
        if (best.score < LibMatch.weakAt(best.dino)) return null
        val src = runCatching { best.load() }.getOrNull() ?: return null
        val pose = LibMatch.align(src, q, best.az, best.el)
        val turned = LibMatch.normalized(LibMatch.orient(src, pose.azimuth, pose.mirrored, 1f))
        val symPlane = best.info?.optJSONObject("sym")?.optString("t") == "piano"
        val lr = symPlane && kotlin.math.abs(kotlin.math.sin(Math.toRadians(pose.azimuth.toDouble()))) < 0.35
        // somiglianza solo «debole»: il retro di un modello qualunque (persona diversa, altra posa) inventava forme
        // (es. un cono dietro la testa). Peso basso, e si usa solo come spinta leggera.
        val w = if (best.score >= LibMatch.goodAt(best.dino)) 0.5f else 0.2f
        return ShapeGuide.LibGuide(turned, w, lr, best.name)
    }

    // ------------------------------------------------------------------ opzioni
    fun engineOptions(): List<EngineOption> {
        val list = ArrayList<EngineOption>()
        pcEngines?.forEach { list.add(EngineOption("pc:${it.id}", "PC · ${it.label}", engineNote(it.label, it.note), true)) }
        macEngines?.forEach { list.add(EngineOption("mac:${it.id}", "Mac · ${it.label}", engineNote(it.label, it.note), true)) }
        val sgBits = if (sgFull && sgHasFull) "piena precisione" else if (sgPrec == "q16" && sgHasQ16) "16 bit" else if (sgPrec == "q8" && sgHasQ8) "8 bit" else "precisione ridotta"
        list.add(EngineOption("phone-sg", "Telefono · TripoSG – alta fedeltà",
            if (sgReady) "Dettagliato · $sgBits" else "Da scaricare in Opzioni", sgReady))
        list.add(EngineOption("phone", "Telefono · TripoSR – veloce",
            if (phoneReady) "Bozza · offline" else "Da scaricare in Opzioni", phoneReady))
        val likeOk = likeReady
        val likeWhy = "Da scaricare in Opzioni → «Scarica gli aiuti»"
        list.add(EngineOption("phone-like", "Telefono · Somiglianza: busto",
            if (likeOk) "Somigliante, non una copia · circa 1 min" else likeWhy, likeOk))
        list.add(EngineOption("phone-like-mini", "Telefono · Somiglianza: mini figura",
            if (likeOk) "Statuina a testa grande · a colori" else likeWhy, likeOk))
        list.add(EngineOption("phone-mech", "Telefono · Pezzo meccanico (misure)",
            "Viti e perni in mm · serve una quota reale", true))
        if (macEngines == null && macUrl.isNotBlank()) list.add(EngineOption("mac:trellis", "Mac · TRELLIS.2", "Mac non raggiungibile", false))
        if (pcEngines == null && pcUrl.isNotBlank()) list.add(EngineOption("pc:?", "PC · motori privati",
            if (pcOn == false) "Server spento: accendilo in Opzioni → PC" else "PC non raggiungibile", false))
        return list
    }

    fun defaultEngine(): String = engineOptions().firstOrNull { it.enabled }?.key ?: "phone"
    fun defaultUp(): Up = runCatching { Up.valueOf(engine.defaultUp) }.getOrDefault(Up.PZ)
    fun defaultUp(engineKey: String): Up =
        if (engineKey == "phone-sg") Up.PZ else defaultUp()  // TripoSG lavora già nel sistema dell'app

    fun updateMacUrl(u: String) { macUrl = u; prefs.edit().putString("macUrl", u.trim()).apply() }
    fun updatePcUrl(u: String) { pcUrl = u; prefs.edit().putString("pcUrl", u.trim()).apply() }
    fun updateMacCode(c: String) { macCode = c; prefs.edit().putString("macCode", c.trim()).apply() }
    fun updatePcCode(c: String) { pcCode = c; prefs.edit().putString("pcCode", c.trim()).apply() }
    private fun whyNot(e: Throwable?) = if (e is MacClient.Locked) e.message.orEmpty() else "Non raggiungibile (${e?.message ?: "errore"})"
    /** Opzione: il PC usa la sua scheda video «a pezzi» (blocchi del modello caricati uno alla volta), se ce la fa. */
    var pcGpu by mutableStateOf(prefs.getBoolean("pcGpu", true))
        private set
    fun updatePcGpu(on: Boolean) { pcGpu = on; prefs.edit().putBoolean("pcGpu", on).apply() }

    /** [manual]: chiesto dalle Opzioni. Se il PC non è più al suo indirizzo lo cerca anche su un Wi-Fi che non è quello di casa. */
    fun checkPc(manual: Boolean = false) {
        if (pcUrl.isBlank() && !(manual && pcCode.isNotBlank())) {
            pcEngines = null; pcOn = null
            pcMessage = if (manual) "Scrivi il codice: l'indirizzo lo trovo io" else "PC non impostato"
            return
        }
        if (pcBusy) return
        pcMessage = "Verifica…"
        viewModelScope.launch(Dispatchers.IO) { readPc(manual) }
    }

    private suspend fun readPc(manual: Boolean = false): Boolean {
        fun ask() = runCatching { if (pcUrl.isBlank()) throw java.net.ConnectException("non l'ho trovato su questa rete"); pc().engines() }
        var r = ask()
        if (r.exceptionOrNull().let { it != null && it !is MacClient.Off && it !is MacClient.Refused } && findPc(manual)) r = ask()
        val e = r.exceptionOrNull()
        val why = if (e is MacClient.Off) runCatching { pc().health() }.getOrNull()?.let { if (it.isNull("errore")) "" else it.optString("errore") }.orEmpty() else ""
        withContext(Dispatchers.Main) {
            pcEngines = r.getOrNull()
            pcOn = when { r.isSuccess -> true; e is MacClient.Off -> false; else -> null }
            pcMessage = when {
                r.isSuccess -> "Collegato ✓ · " + r.getOrNull().orEmpty().joinToString { it.label }
                e is MacClient.Off -> why.ifBlank { "PC acceso, server spento" }
                it.nik.foto3d.engine.Rete.luogo().let { !it.vpn && it.mio == null } -> "Fuori casa: accendi la VPN, poi «Verifica»"
                else -> whyNot(e)
            }
        }
        return r.isSuccess
    }

    /** Accende il server del PC e aspetta che risponda: il controllo delle librerie può durare qualche minuto. */
    fun turnPcOn() {
        if (pcBusy) return
        pcBusy = true; pcMessage = "Accendo…"
        viewModelScope.launch(Dispatchers.IO) {
            val t0 = System.currentTimeMillis()
            try {
                pc().turnOn()
                while (true) {
                    delay(3000)
                    val s = ((System.currentTimeMillis() - t0) / 1000).toInt()
                    // mentre parte la porta non è di nessuno: «non risponde» qui è normale
                    val h = runCatching { pc().health() }.getOrNull()
                    if (h != null && !(h.optBoolean("guardiano") && h.optString("stato") == "avvio")) break
                    if (s > 480) break
                    withContext(Dispatchers.Main) { pcMessage = "Si sta accendendo… ${fmtTime(s)}" }
                }
                if (readPc()) withContext(Dispatchers.Main) { toast = "Server del PC acceso" }
            } catch (e: CancellationException) { throw e } catch (e: Exception) {
                withContext(Dispatchers.Main) { pcMessage = whyNot(e) }
            } finally { withContext(kotlinx.coroutines.NonCancellable + Dispatchers.Main) { pcBusy = false } }
        }
    }

    fun turnPcOff(anyway: Boolean = false) {
        if (pcBusy) return
        pcAskOff = null; pcBusy = true; pcMessage = "Spengo…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                pc().turnOff(anyway)
                delay(5000)  // il tempo di chiudere e, se c'è, del guardiano di riprendere la porta
                readPc()
                withContext(Dispatchers.Main) { if (pcOn == null) pcMessage = "Server spento. Per riaccenderlo da qui serve «Accendere il motore dal telefono» in Wonderland Studio." }
            } catch (e: CancellationException) { throw e } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    if (e is MacClient.Refused && e.code == 409) { pcAskOff = e.message; pcMessage = e.message.orEmpty() }
                    else pcMessage = if (e is MacClient.Refused && e.code == 404) "Il server del PC è vecchio: aggiornalo per spegnerlo da qui" else whyNot(e)
                }
            } finally { withContext(kotlinx.coroutines.NonCancellable + Dispatchers.Main) { pcBusy = false } }
        }
    }
    fun setRes(r: Int) { resolution = r; prefs.edit().putInt("res", r).apply() }
    var refineSurface by mutableStateOf(prefs.getBoolean("refine", true))
        private set
    fun updateRefine(on: Boolean) { refineSurface = on; prefs.edit().putBoolean("refine", on).apply() }
    /** «Scalpello»: normali vere dal modello e spigoli vivi dopo la rifinitura (al posto della levigatura finale). */
    var sculptSurface by mutableStateOf(prefs.getBoolean("sculpt", true))
        private set
    fun updateSculpt(on: Boolean) { sculptSurface = on; prefs.edit().putBoolean("sculpt", on).apply() }
    /**
     * Dettaglio dalla foto: rilievo fine ripreso dalle ombre della foto principale. 0 = spento, di serie: al banco, con il
     * rilievo dalle normali acceso, non aggiunge niente in media, e sulla pelle vera (Lee Perry-Smith) toglie.
     */
    var photoDetail by mutableStateOf(prefs.getFloat("photo_detail2", 0f))
        private set
    fun updatePhotoDetail(v: Float) { photoDetail = v; prefs.edit().putFloat("photo_detail2", v).apply() }
    /** Somiglianza: lineamenti accentuati rispetto al viso medio (0..0,6). */
    var likenessExaggerate by mutableStateOf(prefs.getFloat("likeness_exaggerate", 0f))
        private set
    fun updateLikenessExaggerate(v: Float) { likenessExaggerate = v.coerceIn(0f, 0.6f); prefs.edit().putFloat("likeness_exaggerate", likenessExaggerate).apply() }
    /** Somiglianza: dettaglio del viso dai 468 punti oltre le forme della testa. */
    var likenessFaceDetail by mutableStateOf(prefs.getBoolean("likeness_face_detail", true))
        private set
    fun updateLikenessFaceDetail(on: Boolean) { likenessFaceDetail = on; prefs.edit().putBoolean("likeness_face_detail", on).apply() }
    /** Dettaglio dalla foto: disegni, scritte e cambi di colore non diventano rilievo. */
    var shadeExclude by mutableStateOf(prefs.getBoolean("shade_exclude", true))
        private set
    fun updateShadeExclude(on: Boolean) { shadeExclude = on; prefs.edit().putBoolean("shade_exclude", on).apply() }
    /** Riduzione del rumore per il dettaglio dalla foto: 0 spenta, 1 automatica (ISO alto), 2 sempre. */
    var shadeDenoise by mutableStateOf(prefs.getInt("shade_denoise", 1).coerceIn(0, 2))
        private set
    fun updateShadeDenoise(m: Int) { shadeDenoise = m.coerceIn(0, 2); prefs.edit().putInt("shade_denoise", shadeDenoise).apply() }
    /** Dati dello scatto (ISO, tempo, flash, formato) nel rapporto di prova. */
    var reportShot by mutableStateOf(prefs.getBoolean("report_shot", true))
        private set
    fun updateReportShot(on: Boolean) { reportShot = on; prefs.edit().putBoolean("report_shot", on).apply() }

    /**
     * Passate di riduzione del rumore per il modello in dir: in automatico solo se la foto principale è stata scattata
     * ad ISO alto (da 1600; da 3200 una passata in più). Senza ISO nell'EXIF, in automatico non si fa niente.
     */
    private fun denoisePasses(dir: File): Int {
        if (shadeDenoise == 0) return 0
        val iso = runCatching {
            android.media.ExifInterface(File(dir, "input_0.jpg").path).getAttributeInt(ISO_TAG, 0)
        }.getOrDefault(0)
        return when {
            iso >= 3200 -> 3
            iso >= 1600 -> 2
            shadeDenoise == 2 -> 2
            else -> 0
        }
    }

    /** Anteprima della forma mentre il motore lavora (nuvola di punti). */
    var livePreview by mutableStateOf(prefs.getBoolean("live_preview", true))
        private set
    fun updateLivePreview(on: Boolean) { livePreview = on; prefs.edit().putBoolean("live_preview", on).apply() }
    /** Punti della superficie stimata durante il calcolo (coordinate dell'app, piatte), per lavoro. */
    val previewPoints = mutableStateMapOf<String, FloatArray>()

    fun checkMac() {
        if (macUrl.isBlank()) { macEngines = null; macMessage = "Indirizzo del Mac non impostato"; return }
        macMessage = "Verifica…"
        viewModelScope.launch(Dispatchers.IO) {
            val r = runCatching { mac().engines() }
            withContext(Dispatchers.Main) {
                macEngines = r.getOrNull()
                macMessage = if (r.isSuccess) "Collegato ✓" else whyNot(r.exceptionOrNull())
            }
        }
    }

    /** C'è un indirizzo internet da cui scaricare il modello (APK creato da GitHub)? */
    val internetModel: Boolean get() = BuildConfig.MODEL_URL.isNotBlank()

    fun downloadModel(fromInternet: Boolean = false) {
        if (modelDl != null) return
        modelDl = 0f; modelMsg = if (fromInternet) "Collegamento a internet…" else "Collegamento al Mac…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                // da internet: i file sono nella pagina «Releases» del repository GitHub (stessi nomi del Mac)
                val c = if (fromInternet) MacClient(BuildConfig.MODEL_URL) else mac()
                val meta = if (fromInternet) {
                    engine.dir.mkdirs()
                    val mf = File(engine.dir, "meta.download.json")
                    c.download("/meta.json", mf)
                    JSONObject(mf.readText()).also { mf.delete() }
                } else c.mobileMeta()
                engine.dir.mkdirs()
                val files = listOf("decoder.onnx", "encoder.onnx")
                for ((i, f) in files.withIndex()) {
                    val mb = meta.optJSONObject("files")?.optLong(f)?.div(1_000_000) ?: 0
                    withContext(Dispatchers.Main) { modelMsg = "Scarico $f ($mb MB)…" }
                    c.download(if (fromInternet) "/$f" else "/mobile/$f", File(engine.dir, f)) { p ->
                        viewModelScope.launch(Dispatchers.Main) { modelDl = (i + p) / files.size }
                    }
                }
                File(engine.dir, "meta.json").writeText(meta.toString())
                engine.reset()
                withContext(Dispatchers.Main) { phoneReady = engine.ready; modelMsg = "Modello installato ✓"; modelDl = null }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) { modelMsg = "Download fallito: ${e.message}"; modelDl = null }
            }
        }
    }

    // ------------------------------------------------------------------ foto
    /** Un PNG scontornato (sfondo trasparente) salvato in JPEG diventava NERO dove era trasparente: il motore del
     *  Mac/PC vedeva il soggetto su fondo nero e ricostruiva solo i contorni (16/12/2026, neonato in bianco e nero).
     *  La parte trasparente diventa bianca, come lo sfondo che si aspettano i motori. */
    private fun onWhite(b: Bitmap): Bitmap {
        if (!b.hasAlpha()) return b
        val out = Bitmap.createBitmap(b.width, b.height, Bitmap.Config.ARGB_8888)
        android.graphics.Canvas(out).apply { drawColor(android.graphics.Color.WHITE); drawBitmap(b, 0f, 0f, null) }
        b.recycle()
        return out
    }

    fun pickPhotos(uris: List<Uri>) {
        if (uris.isEmpty()) return
        viewModelScope.launch(Dispatchers.IO) {
            val dir = File(ctx.cacheDir, "picked").apply { deleteRecursively(); mkdirs() }
            val files = ArrayList<File>(); val th = ArrayList<ImageBitmap>()
            for ((i, u) in uris.take(8).withIndex()) {
                try {
                    val bmp = onWhite(Segmenter.decode(ctx, u, 2048)) // già raddrizzata secondo l'EXIF
                    val f = File(dir, "photo_$i.jpg")
                    f.outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 92, it) }
                    copyFocal(u, f)
                    val s = 240f / maxOf(bmp.width, bmp.height)
                    th.add(Bitmap.createScaledBitmap(bmp, maxOf(1, (bmp.width * s).toInt()), maxOf(1, (bmp.height * s).toInt()), true).asImageBitmap())
                    files.add(f)
                    bmp.recycle()
                } catch (e: Throwable) { System.gc() }
            }
            withContext(Dispatchers.Main) {
                picked.clear(); picked.addAll(files); thumbs.clear(); thumbs.addAll(th); mainPhoto = 0; pickedTags.clear(); pickedTags.addAll(files.map { 0 })
                lastQuery = null; lastQueryKey = null; libMatches.clear(); libSearchMsg = ""; webHits.clear(); webMsg = ""; webQuery = ""
                if (files.isEmpty()) toast = "Nessuna foto leggibile"
            }
        }
    }

    /** Vista indicata a mano di ogni foto del lavoro, come viste.json: indice di input_N.jpg → vista (la principale, input_0, non ne ha). */
    private fun writeViewTags(dir: File, order: List<File>) {
        val o = JSONObject()
        order.forEachIndexed { i, f ->
            val t = pickedTags.getOrNull(picked.indexOf(f)) ?: 0
            if (i > 0 && t != 0) o.put(i.toString(), t)
        }
        if (o.length() > 0) File(dir, "viste.json").writeText(o.toString())
    }

    /**
     * Riquadri facoltativi accanto alla foto principale (quella frontale): [tag] 1 = lato sinistro del soggetto, 2 = destro,
     * 3 = dietro. uri = null toglie la foto di quel riquadro. Una foto che poi non combacia con la principale viene ignorata
     * dal motore e la cosa si legge nelle note del modello: il lavoro parte comunque.
     */
    fun setViewPhoto(tag: Int, uri: Uri?) {
        if (tag !in 1..3) return
        if (uri != null && picked.isEmpty()) { toast = "Scegli prima la foto principale (davanti)"; return }
        viewModelScope.launch(Dispatchers.IO) {
            var file: File? = null; var thumb: ImageBitmap? = null
            if (uri != null) try {
                val dir = File(ctx.cacheDir, "picked").apply { mkdirs() }
                val bmp = onWhite(Segmenter.decode(ctx, uri, 2048)) // già raddrizzata secondo l'EXIF
                val f = File(dir, "vista_${tag}_${System.nanoTime()}.jpg")
                f.outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 92, it) }
                copyFocal(uri, f)
                val s = 240f / maxOf(bmp.width, bmp.height)
                thumb = Bitmap.createScaledBitmap(bmp, maxOf(1, (bmp.width * s).toInt()), maxOf(1, (bmp.height * s).toInt()), true).asImageBitmap()
                file = f
                bmp.recycle()
            } catch (e: Throwable) { System.gc() }
            val newFile = file; val newThumb = thumb
            withContext(Dispatchers.Main) {
                if (uri != null && newFile == null) { toast = "Foto non leggibile"; return@withContext }
                val old = pickedTags.indexOfFirst { it == tag }
                if (old >= 0 && old < picked.size) {
                    picked.removeAt(old); thumbs.removeAt(old); pickedTags.removeAt(old)
                    if (old < mainPhoto) mainPhoto-- else if (old == mainPhoto) mainPhoto = 0
                    mainPhoto = mainPhoto.coerceIn(0, maxOf(0, picked.size - 1))
                }
                if (newFile != null && newThumb != null) {
                    if (picked.size >= 8) { toast = "Al massimo 8 foto"; return@withContext }
                    picked.add(newFile); thumbs.add(newThumb); pickedTags.add(tag)
                }
            }
        }
    }

    /**
     * La ricodifica in JPEG perde l'EXIF: si riportano la focale equivalente (serve all'avviso «grandangolo») e i dati
     * dello scatto che servono a leggere il rapporto di prova (ISO, tempo, diaframma, flash), più il formato del file
     * originale, scritto nella descrizione dell'immagine (la copia è sempre JPEG).
     */
    private fun copyFocal(u: Uri, f: File) = runCatching {
        val src = ctx.contentResolver.openInputStream(u)?.use { android.media.ExifInterface(it) }
        val out = android.media.ExifInterface(f.path)
        if (src != null) {
            val mm = src.getAttributeInt(android.media.ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0)
            if (mm > 0) out.setAttribute(android.media.ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, mm.toString())
            for (t in SHOT_TAGS) src.getAttribute(t)?.let { out.setAttribute(t, it) }
        }
        val mime = ctx.contentResolver.getType(u) ?: u.lastPathSegment?.substringAfterLast('.', "")?.lowercase().orEmpty()
        if (mime.isNotEmpty()) out.setAttribute(android.media.ExifInterface.TAG_IMAGE_DESCRIPTION, "$SRC_PREFIX$mime")
        out.saveAttributes()
    }

    /**
     * Dati dello scatto di ogni foto del modello, per il rapporto: senza di questi, quando una foto va male non si
     * capisce se è colpa della formula o dell'acquisizione (rumore ad ISO alto, flash frontale, HEIC ricompresso…).
     */
    private fun shotReport(dir: File): JSONArray {
        val arr = JSONArray()
        for (i in 0 until 8) {
            val f = File(dir, "input_$i.jpg").takeIf { it.exists() } ?: continue
            val o = JSONObject().put("foto", i + 1)
            runCatching {
                val e = android.media.ExifInterface(f.path)
                fun put(k: String, v: Any?) { if (v != null) o.put(k, v) }
                put("iso", e.getAttributeInt(ISO_TAG, 0).takeIf { it > 0 })
                put("tempo_s", e.getAttributeDouble(android.media.ExifInterface.TAG_EXPOSURE_TIME, 0.0).takeIf { it > 0 }
                    ?.let { if (it < 1) "1/${(1 / it).roundToInt()}" else "%.1f".format(it) })
                put("diaframma", e.getAttributeDouble(android.media.ExifInterface.TAG_F_NUMBER, 0.0).takeIf { it > 0 }
                    ?.let { "f/%.1f".format(it) })
                // bit 0 del campo Flash: 1 = il flash è scattato
                put("flash", e.getAttribute(android.media.ExifInterface.TAG_FLASH)?.toIntOrNull()?.let { (it and 1) == 1 })
                put("focale_35mm", e.getAttributeInt(android.media.ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0).takeIf { it > 0 })
                put("formato", e.getAttribute(android.media.ExifInterface.TAG_IMAGE_DESCRIPTION)
                    ?.takeIf { it.startsWith(SRC_PREFIX) }?.removePrefix(SRC_PREFIX))
                put("lato_px", maxOf(e.getAttributeInt(android.media.ExifInterface.TAG_IMAGE_WIDTH, 0),
                    e.getAttributeInt(android.media.ExifInterface.TAG_IMAGE_LENGTH, 0)).takeIf { it > 0 })
            }
            if (o.length() == 1) o.put("nota", "nessun dato di scatto (fotogramma di video o foto senza EXIF)")
            arr.put(o)
        }
        return arr
    }

    /**
     * Videogrammetria: da un video girato attorno all'oggetto, 8 fotogrammi distribuiti su tutta la durata
     * (uno per ogni ottavo del giro), in ciascun tratto il più nitido fra 6 candidati (varianza del laplaciano,
     * il mosso e lo sfocato la abbassano). Diventano le foto del lavoro, come se le avessi scelte tu: il primo
     * fotogramma è la foto principale (inizia a girare dal davanti dell'oggetto).
     */
    var videoBusy by mutableStateOf<String?>(null)
        private set

    fun pickVideo(uri: Uri?) {
        if (uri == null) return
        videoBusy = "Leggo il video…"
        viewModelScope.launch(Dispatchers.IO) {
            val dir = File(ctx.cacheDir, "picked").apply { deleteRecursively(); mkdirs() }
            val files = ArrayList<File>(); val th = ArrayList<ImageBitmap>()
            var err: String? = null
            val mr = android.media.MediaMetadataRetriever()
            try {
                mr.setDataSource(ctx, uri)
                val durUs = (mr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L) * 1000L
                if (durUs < 2_000_000L) throw IllegalStateException("video troppo corto: servono almeno 2 secondi (meglio 10–30)")
                val segs = 8; val cand = 6
                // alcuni telefoni danno i fotogrammi non ruotati: si raddrizzano come nel video
                val rot = mr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
                val vw = mr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
                val vh = mr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
                fun upright(b: Bitmap): Bitmap {
                    if (rot % 180 == 0 || vw == vh) return b
                    // già ruotato se l'orientamento del fotogramma è quello mostrato (lati scambiati)
                    if ((b.width > b.height) != (vw > vh)) return b
                    val r = Bitmap.createBitmap(b, 0, 0, b.width, b.height, android.graphics.Matrix().apply { postRotate(rot.toFloat()) }, true)
                    if (r !== b) b.recycle()
                    return r
                }
                for (sgi in 0 until segs) {
                    var best: Bitmap? = null; var bestSharp = -1.0
                    for (c in 0 until cand) {
                        val t = durUs * (sgi * cand + c + 0.5) / (segs * cand)
                        val fr = mr.getScaledFrameAtTime(t.toLong(), android.media.MediaMetadataRetriever.OPTION_CLOSEST, 2048, 2048) ?: continue
                        val sh = sharpness(fr)
                        if (sh > bestSharp) { best?.recycle(); best = fr; bestSharp = sh } else fr.recycle()
                    }
                    val bmp = upright(best ?: continue)
                    val f = File(dir, "photo_${files.size}.jpg")
                    f.outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 92, it) }
                    val s = 240f / maxOf(bmp.width, bmp.height)
                    th.add(Bitmap.createScaledBitmap(bmp, maxOf(1, (bmp.width * s).toInt()), maxOf(1, (bmp.height * s).toInt()), true).asImageBitmap())
                    files.add(f)
                    bmp.recycle()
                    withContext(Dispatchers.Main) { videoBusy = "Scelgo i fotogrammi più nitidi… ${sgi + 1}/$segs" }
                }
            } catch (e: Throwable) {
                if (e is kotlinx.coroutines.CancellationException) throw e
                err = e.message ?: e.javaClass.simpleName
            } finally { runCatching { mr.release() } }
            withContext(Dispatchers.Main) {
                videoBusy = null
                if (files.isNotEmpty()) {
                    picked.clear(); picked.addAll(files); thumbs.clear(); thumbs.addAll(th); mainPhoto = 0; pickedTags.clear(); pickedTags.addAll(files.map { 0 })
                    lastQuery = null; lastQueryKey = null; libMatches.clear(); libSearchMsg = ""; webHits.clear(); webMsg = ""; webQuery = ""
                    toast = "Dal video: ${files.size} fotogrammi"
                } else toast = "Video non leggibile" + (err?.let { ": $it" } ?: "")
            }
        }
    }

    /** Nitidezza: varianza del laplaciano sulla luminanza ridotta a 256 px (più alta = più nitida). */
    private fun sharpness(b: Bitmap): Double {
        val s = 256f / maxOf(b.width, b.height)
        val w = maxOf(8, (b.width * s).toInt()); val h = maxOf(8, (b.height * s).toInt())
        val sm = Bitmap.createScaledBitmap(b, w, h, true)
        val px = IntArray(w * h); sm.getPixels(px, 0, w, 0, 0, w, h); if (sm !== b) sm.recycle()
        val l = FloatArray(w * h) { val c = px[it]; 0.299f * ((c shr 16) and 255) + 0.587f * ((c shr 8) and 255) + 0.114f * (c and 255) }
        var sum = 0.0; var sq = 0.0; var n = 0
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            val i = y * w + x
            val v = (4 * l[i] - l[i - 1] - l[i + 1] - l[i - w] - l[i + w]).toDouble()
            sum += v; sq += v * v; n++
        }
        if (n == 0) return 0.0
        val m = sum / n
        return sq / n - m * m
    }

    // ------------------------------------------------------------------ generazione
    fun generate(engineKey: String, name: String, params: Params) {
        if (picked.isEmpty()) return
        val id = store.newId()
        val label = engineOptions().firstOrNull { it.key == engineKey }?.label ?: engineKey
        val job = Job(id, name.trim().ifBlank { SimpleDateFormat("'Modello' dd/MM HH:mm", Locale.ITALY).format(Date()) },
            System.currentTimeMillis(), engineKey, label, "running", "Preparazione…", params = params, heads = headsPick)
        val dir = store.dir(id).apply { mkdirs() }
        // la foto principale diventa input_0
        val order = listOf(picked[mainPhoto]) + picked.filterIndexed { i, _ -> i != mainPhoto }
        order.forEachIndexed { i, f -> f.copyTo(File(dir, "input_$i.jpg"), overwrite = true) }
        writeViewTags(dir, order)
        update(job)
        picked.clear(); thumbs.clear(); pickedTags.clear(); mainPhoto = 0
        screen = Screen.Detail(id)
        if (job.isLike) runLike(id) else if (job.isLib) runLib(id) else if (job.isMech) runMech(id) else if (job.isSg) runSg(id) else if (job.isPhone) runPhone(id) else runMac(id)
    }

    // ------------------------------------------------------------------ rielabora con un altro motore
    /** Motori con cui si può rifare questo lavoro (stesse foto): tutti quelli pronti, anche lo stesso (nuovo tentativo). */
    fun redoEngines(j: Job): List<EngineOption> =
        if (j.engine == "composizione" || j.isLib || !store.file(j.id, "input_0.jpg").exists()) emptyList()
        else engineOptions().filter { it.enabled }

    /**
     * Nuovo lavoro con le stesse foto (nello stesso ordine) e gli stessi parametri, ma un altro motore.
     * Resta collegato all'originale per il confronto. Se il telefono sta già calcolando, aspetta il suo turno:
     * due modelli insieme non stanno nella memoria del telefono.
     */
    fun redoWith(id: String, engineKey: String): String? {
        val src = jobs[id] ?: return null
        val opt = engineOptions().firstOrNull { it.key == engineKey && it.enabled } ?: run { toast = "Motore non pronto"; return null }
        val nid = store.newId()
        val dir = store.dir(nid).apply { mkdirs() }
        var n = 0
        for (i in 0 until 8) store.file(id, "input_$i.jpg").takeIf { it.exists() }?.let { it.copyTo(File(dir, "input_$n.jpg"), overwrite = true); n++ }
        if (n == 0) { store.delete(nid); toast = "Le foto di questo lavoro non ci sono più"; return null }
        // l'orientamento di partenza dipende dal motore (TripoSG lavora già Z-su)
        val params = src.params.copy(up = if (engineKey.startsWith("phone")) defaultUp(engineKey) else src.params.up)
        val short = opt.label.substringAfter("· ").substringBefore(" (")
        val job = Job(nid, "${src.name.substringBefore(" · ")} · $short", System.currentTimeMillis(), engineKey, opt.label,
            "running", "In coda…", params = params, parent = id, heads = src.heads)
        update(job)
        screen = Screen.Detail(nid)
        viewModelScope.launch(Dispatchers.Main) {
            // in coda finché un altro calcolo del telefono è in corso
            if (job.isPhone) while (true) {
                val other = jobs.values.firstOrNull { it.id != nid && it.isRunning && it.isPhone && isComputing(it.id) } ?: break
                if (nid in stopping || jobs[nid]?.isRunning != true) return@launch
                jobs[nid]?.let { if (it.step.startsWith("In coda")) update(it.copy(step = "In coda: aspetto che finisca «${other.name}»…"), false) }
                delay(2000)
            }
            if (jobs[nid]?.isRunning != true) return@launch
            when {
                job.isLike -> runLike(nid)
                job.isMech -> runMech(nid)
                job.isSg -> runSg(nid)
                job.isPhone -> runPhone(nid)
                else -> runMac(nid)
            }
        }
        return nid
    }

    /** Motori 3D del telefono che misurano la fedeltà e mancano ancora fra le versioni di questo soggetto. */
    fun missingEngines(j: Job): List<EngineOption> {
        val have = relatedJobs(j).filter { it.status != "error" }.map { it.engine }.toSet()
        return redoEngines(j).filter { (it.key == "phone" || it.key == "phone-sg") && it.key !in have }
    }

    /**
     * «Prova tutti i motori»: rifà il soggetto con ogni motore del telefono che manca, UNO ALLA VOLTA (due modelli
     * insieme non stanno nella memoria), poi la fedeltà alle foto dice quale tenere.
     */
    fun redoAll(id: String) {
        val src = jobs[id] ?: return
        val todo = missingEngines(src).map { it.key }
        if (todo.isEmpty()) { toast = "Tutti i motori del telefono sono già stati provati"; return }
        viewModelScope.launch(Dispatchers.Main) {
            for (key in todo) {
                val nid = redoWith(id, key) ?: continue
                // il prossimo parte solo quando questo è finito (o è stato fermato)
                while (jobs[nid]?.isRunning == true) delay(2000)
            }
            toast = "Prova dei motori finita: in «Rielabora» la versione più fedele ha la stella ★"
        }
    }

    /** Lavori collegati (l'originale e le sue rielaborazioni), per passare dall'uno all'altro. */
    fun relatedJobs(j: Job): List<Job> {
        val root = j.parent?.takeIf { it in jobs } ?: j.id
        return jobs.values.filter { it.id == root || it.parent == root }.sortedBy { it.created }
    }

    private fun update(j: Job, persist: Boolean = true, force: Boolean = false) {
        // lavoro in arresto o già eliminato: il calcolo che sta uscendo non deve riscriverlo (né ricreare la cartella)
        if (!force && (j.id in stopping || (j.id !in jobs && !j.isRunning))) return
        val was = jobs[j.id]
        jobs[j.id] = j
        if (persist) store.save(j)
        trackPhase(j)
        if (was?.isRunning == true && !j.isRunning && !MainActivity.inVista && j.error?.startsWith("Fermato da te") != true)
            ComputeService.finished(ctx, j.id, j.name, j.status == "done", if (j.status == "done") "Tocca per vederlo." else j.error ?: "Errore sconosciuto")
    }

    /** Una fase del calcolo in corso (per mostrare a che punto è e quanto è durata ogni parte). */
    data class Phase(val name: String, val start: Long, val end: Long? = null)

    /** «Forma 3D: passo 3 di 15 · mancano…» → «Forma 3D»; «Scontorno del soggetto…» → «Scontorno del soggetto». */
    private fun phaseName(step: String) = step.substringBefore(':').substringBefore('…').substringBefore(" · ").trim()

    private fun trackPhase(j: Job) {
        if (!(j.isRunning && j.isPhone)) { if (phases.containsKey(j.id)) phases.remove(j.id); return }
        val now = System.currentTimeMillis()
        val name = phaseName(j.step).ifBlank { return }
        val list = phases[j.id].orEmpty()
        if (list.lastOrNull()?.name == name) return
        phases[j.id] = list.mapIndexed { i, p -> if (i == list.lastIndex && p.end == null) p.copy(end = now) else p } + Phase(name, now)
    }

    /** Durata tipica di un lavoro dello stesso tipo (l'ultimo finito con lo stesso motore), in secondi. */
    fun typicalSeconds(j: Job): Int? = jobs.values.asSequence()
        .filter { it.id != j.id && it.engine == j.engine && it.status == "done" }
        .maxByOrNull { it.created }?.stats?.genSeconds?.takeIf { it > 0 }

    /** Momento d'inizio del calcolo in corso (per la notifica e il tempo trascorso). */
    fun runStart(id: String): Long = phases[id]?.firstOrNull()?.start ?: jobs[id]?.created ?: System.currentTimeMillis()

    private fun step(id: String, text: String) {
        Stop.check()
        val j = jobs[id] ?: return
        update(j.copy(step = text)); progress[id] = 0f
    }

    private fun prog(id: String, p: Float) { Stop.check(); viewModelScope.launch(Dispatchers.Main) { progress[id] = p } }

    // ------------------------------------------------------------------ arresto e pulizia dei lavori
    /**
     * Avvia il calcolo di un lavoro in modo che si possa fermare: la coroutine è registrata e porta l'id del
     * lavoro (Stop.tag), così «Ferma» interrompe anche il passo dell'IA in corso. Se il lavoro è in arresto non parte.
     */
    private fun work(id: String, dispatcher: kotlin.coroutines.CoroutineContext, heavy: Boolean = false, block: suspend CoroutineScope.() -> Unit) {
        if (id in stopping) return
        val w = viewModelScope.launch(dispatcher + Stop.tag(id)) {
            if (!heavy) { block(); return@launch }
            if (!heavyTurn.tryLock()) {
                // il lavoro stesso può avere ancora il turno (teste e mani subito dopo la forma): allora non c'è niente da dire
                heavyNow?.takeIf { it.first != id }?.let { (_, name) ->
                    withContext(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = "In coda: aspetto che finisca «$name»…")) } }
                }
                heavyTurn.lock()
            }
            heavyNow = id to jobs[id]?.name.orEmpty()
            try { block() } finally { heavyNow = null; heavyTurn.unlock() }
        }
        workers[id] = w
        viewModelScope.launch(Dispatchers.Main) { workTick++ }
        w.invokeOnCompletion {
            workers.remove(id, w)
            viewModelScope.launch(Dispatchers.Main) { workTick++ }
            if (id in stopping && workers[id] == null) viewModelScope.launch(Dispatchers.Main) { finishStop(id) }
        }
    }

    /**
     * I motori 3D del telefono girano uno alla volta: due insieme non stanno nella memoria, e il secondo dopo 20 minuti
     * d'attesa finiva in errore. Chi arriva dopo resta «In coda», in ordine d'arrivo, e si può fermare.
     */
    private val heavyTurn = kotlinx.coroutines.sync.Mutex()
    /** Chi ha il turno: id e nome. */
    @Volatile private var heavyNow: Pair<String, String>? = null
    /** Lavoro del telefono da mostrare (e fermare) dalla notifica: quello che calcola davvero, non quello in coda. */
    private fun phoneJobNow(): Job? = jobs.values.filter { it.isRunning && it.isPhone }.let { r -> r.firstOrNull { !it.step.startsWith("In coda") } ?: r.firstOrNull() }

    /** Il lavoro ha un calcolo vivo in questa sessione dell'app? */
    fun isComputing(id: String): Boolean { workTick; return workers[id]?.isActive == true }

    /**
     * Lavoro sul Mac «in corso» senza nessuno che lo segua (app chiusa durante l'invio, o seguita da una versione vecchia):
     * se le foto non erano arrivate le rimanda, altrimenti riprende a seguirlo.
     */
    fun reviveMac(id: String) {
        val j = jobs[id] ?: return
        if (!j.isRunning || j.isPhone || isComputing(id) || id in stopping) return
        if (j.remoteId == null) runMac(id) else pollMac(id)
    }

    fun isStopping(id: String): Boolean = id in stopping

    /**
     * Ferma un lavoro in corso. Il passo dell'IA in corso si interrompe subito; i file già salvati restano.
     * Se il lavoro risultava «in corso» ma nessun calcolo gira (rimasto a metà), si chiude subito.
     * thenDelete = true: appena il calcolo è uscito, il lavoro e la sua cartella si eliminano.
     */
    fun stopJob(id: String, thenDelete: Boolean = false, alsoRemote: Boolean = true) {
        val j = jobs[id] ?: return
        val rid = j.remoteId
        if (j.isRunning && j.isRemote && rid != null) { if (alsoRemote) stopRemote(j.engine, rid) else leftRunning.add(id) }
        if (thenDelete) deleteAfterStop.add(id)
        if (!j.isRunning && !thenDelete) return
        stopping.add(id)
        Stop.request(id)
        val w = workers[id]
        if (w == null || !w.isActive) { finishStop(id); return }
        update(j.copy(step = "Arresto in corso…"), persist = false, force = true)
        w.cancel(Stop.Stopped(id))
        // rete di sicurezza: un calcolo nativo che non risponde all'arresto non deve bloccare il lavoro per sempre
        viewModelScope.launch(Dispatchers.Main) {
            delay(20_000)
            if (id in stopping) { workers.remove(id); finishStop(id) }
        }
    }

    /** Dice al computer di smettere. Qualche tentativo, perché fuori casa la rete va e viene; se non risponde lo si dice. */
    private fun stopRemote(engine: String, rid: String) {
        val c = remote(engine); val rn = remoteName(engine)
        viewModelScope.launch(Dispatchers.IO) {
            var why: Throwable? = null
            for (k in 0 until 4) {
                why = runCatching { c.stop(rid) }.exceptionOrNull()
                if (why == null || why is MacClient.Refused || why is MacClient.Locked || why is MacClient.Off) break
                delay(3000)
            }
            val msg = when {
                why == null || why is MacClient.Off -> null
                why is MacClient.Refused && why.code == 404 -> "Il server del $rn è vecchio: il calcolo lì continua. Aggiornalo per fermarlo da qui."
                else -> "Il $rn non risponde: il calcolo lì continua (${why.message})"
            }
            if (msg != null) withContext(Dispatchers.Main) { toast = msg }
        }
    }

    private fun finishStop(id: String) {
        val left = leftRunning.remove(id)
        if (!stopping.remove(id) && id !in deleteAfterStop) return
        Stop.clear(id); progress.remove(id); phases.remove(id); polling.remove(id); macRun.remove(id); macResends.remove(id)
        if (deleteAfterStop.remove(id)) {
            jobs.remove(id); store.delete(id)
            if ((screen as? Screen.Detail)?.id == id) screen = Screen.History
            toast = "Lavoro fermato ed eliminato"
            return
        }
        val j = jobs[id] ?: return
        val was = j.step.takeIf { it.isNotBlank() && it != "Arresto in corso…" }
        // c'era già un modello finito (riprocesso, parti a parte): si torna a quello; altrimenti resta fermato
        val hasModel = j.stats != null && store.file(id, "preview.bin").exists() && store.file(id, "modello.stl").exists()
        if (hasModel) {
            update(j.copy(status = "done", step = "Pronto", error = null), force = true)
            meshVersion++
            toast = "Fermato: resta il modello di prima"
        } else {
            if (left) update(j.copy(status = "error", step = "",
                error = "Fermato da te solo qui: il ${remoteName(j.engine)} lo sta finendo. Con «Riprendi» torni a seguirlo e ricevi il modello."), force = true)
            else update(j.copy(status = "error", step = "", remoteId = null,
                error = "Fermato da te" + (was?.let { " (era a: «$it»)." } ?: ".") +
                    " Puoi rifarlo da capo con le stesse foto oppure eliminarlo."), force = true)
            toast = "Lavoro fermato"
        }
    }

    /** Il lavoro si può rifare da capo con le stesse foto e lo stesso motore? */
    fun canRestart(j: Job): Boolean = !j.isRunning && j.engine != "composizione" &&
        store.file(j.id, if (j.isLib) "lib.json" else "input_0.jpg").exists() &&
        when {
            j.isLib || j.isMech -> true
            j.isLike -> likeReady
            j.isSg -> sgReady
            j.isPhone -> phoneReady
            else -> remoteUrl(j.engine).isNotBlank()
        }

    /** Rifà da capo un lavoro fermato o finito male: stesse foto, stesso motore e parametri; via i file a metà. */
    fun restart(id: String) {
        val j = jobs[id] ?: return
        if (!canRestart(j)) return
        Stop.clear(id)
        val keep = Regex("^(input_\\d+\\.jpg|job\\.json|lib\\.json)$")
        store.dir(id).listFiles()?.forEach { if (!keep.matches(it.name)) it.deleteRecursively() }
        update(j.copy(status = "running", step = "Preparazione…", error = null, stats = null, remoteId = null,
            created = System.currentTimeMillis()), force = true)
        meshVersion++
        macResends.remove(id); macRun.remove(id)
        if (j.isLike) runLike(id) else if (j.isLib) runLib(id) else if (j.isMech) runMech(id) else if (j.isSg) runSg(id) else if (j.isPhone) runPhone(id) else runMac(id)
    }

    /**
     * Il lavoro ha un punto salvato da cui ripartire (passi della forma, forma finita, analisi della foto o volume)?
     * Allora «Riprendi» evita di rifare da capo quello che era già fatto.
     */
    fun canResume(j: Job): Boolean {
        if (j.isRunning || isComputing(j.id) || !store.file(j.id, "input_0.jpg").exists()) return false
        // il computer lo conosce ancora: si torna a seguirlo, senza ricalcolare niente
        if (j.isRemote) return j.status == "error" && j.remoteId != null && j.step != "Scartato" && remoteUrl(j.engine).isNotBlank()
        fun has(vararg f: String) = f.all { store.file(j.id, it).exists() }
        return when {
            j.isSg -> sgReady && (has("sg_passi.json", "sg_passi.bin") || has("latent.json", "latent.bin") || has("tentativi.json"))
            j.isLike -> false   // un minuto da capo: niente punto di ripresa
            j.isPhone && !j.isLib && !j.isMech -> phoneReady && has("codes.json", "codes.bin")
            else -> false
        }
    }

    /** Fino a che punto era arrivato (per il pulsante «Riprendi»). */
    fun resumePoint(j: Job): String {
        fun has(vararg f: String) = f.all { store.file(j.id, it).exists() }
        return when {
            j.isRemote -> "il lavoro è sul ${remoteName(j.engine)}, si torna a seguirlo senza rifarlo"
            has("grid.json", "grid.bin") && (!j.isSg || has("latent.json")) -> "volume pronto, manca la rifinitura"
            j.isSg && has("latent.json", "latent.bin") -> "forma pronta, manca la superficie"
            j.isSg && has("sg_passi.json") -> runCatching {
                val o = JSONObject(store.file(j.id, "sg_passi.json").readText()); "passo ${o.getInt("done")} di ${o.getInt("steps")}"
            }.getOrDefault("passi della forma a metà")
            j.isSg && has("tentativi.json") -> "una o più forme già pronte, mancano le altre"
            else -> "analisi della foto fatta"
        }
    }

    /** Riprende un lavoro interrotto dal punto salvato (stesse foto, motore e impostazioni del lavoro). */
    fun resume(id: String) {
        val j = jobs[id] ?: return
        if (!canResume(j)) { restart(id); return }
        Stop.clear(id)
        update(j.copy(status = "running", step = "Ripresa…", error = null), force = true)
        if (j.isRemote) { macRun.remove(id); pollMac(id) } else if (j.isSg) runSg(id) else runPhone(id)
    }

    /** Lavori finiti male o fermati, più cartelle rimaste a metà (senza job.json): quanti sono. */
    fun brokenCount(): Int = jobs.values.count { it.status == "error" } + orphanDirs().size

    private fun orphanDirs(): List<File> = (store.root.listFiles() ?: emptyArray())
        .filter { it.isDirectory && it.name !in jobs && !workers.containsKey(it.name) && !File(it, "job.json").exists() }

    /**
     * Elimina tutti i lavori con errore o fermati e le cartelle rimaste a metà (senza job.json).
     * I lavori in corso e quelli pronti non si toccano. Dice quanti MB ha liberato.
     */
    fun cleanBroken() {
        val broken = jobs.values.filter { it.status == "error" && !workers.containsKey(it.id) }.map { it.id }
        val orphans = orphanDirs()
        viewModelScope.launch(Dispatchers.IO) {
            fun size(f: File): Long = if (f.isDirectory) (f.listFiles() ?: emptyArray()).sumOf { size(it) } else f.length()
            var bytes = 0L
            broken.forEach { id -> store.dir(id).let { bytes += size(it); it.deleteRecursively() } }
            orphans.forEach { bytes += size(it); it.deleteRecursively() }
            withContext(Dispatchers.Main) {
                broken.forEach { jobs.remove(it); progress.remove(it); phases.remove(it) }
                (screen as? Screen.Detail)?.id?.let { if (it in broken) screen = Screen.History }
                val n = broken.size + orphans.size
                toast = if (n == 0) "Niente da pulire" else "Puliti $n lavori interrotti · liberati ${bytes / 1_000_000} MB"
            }
        }
    }

    private fun fail(id: String, e: Throwable) {
        val j = jobs[id] ?: return
        update(j.copy(status = "error", error = e.message ?: e.javaClass.simpleName))
    }

    // ------------------------------------------------------------------ libreria
    val library = Library(app)
    val libItems = mutableStateListOf<Library.Item>().apply { addAll(library.all()) }
    var libBusy by mutableStateOf<String?>(null)
    val libMatches = mutableStateListOf<Library.Match>()
    var libSearchMsg by mutableStateOf("")
    fun refreshLibrary() { libItems.clear(); libItems.addAll(library.all()) }

    private fun libWork(label: String, block: suspend () -> String?) {
        if (libBusy != null) return
        libBusy = label
        viewModelScope.launch(Dispatchers.Default) {
            val msg = runCatching { block() }.getOrElse { "Non riuscito: ${it.message}" }
            withContext(Dispatchers.Main) { libBusy = null; refreshLibrary(); msg?.let { toast = it } }
        }
    }

    /** File STL/OBJ/3MF scelto dall'utente → libreria. */
    fun libImport(uri: Uri, family: String) = libWork("Importo il modello…") {
        var name = "Modello"
        ctx.contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) name = c.getString(0) ?: name
        }
        val mesh = ctx.contentResolver.openInputStream(uri)!!.use { Library.import(name, it) }
        if (mesh.tCount == 0) throw IllegalStateException("file senza triangoli")
        library.add(mesh, name.substringBeforeLast('.'), family, "file", sg.takeIf { it.ready })
        "«${name.substringBeforeLast('.')}» aggiunto alla libreria (${mesh.tCount} triangoli)."
    }

    /** Un modello dell'app → libreria. */
    fun libAddJob(id: String, family: String) = libWork("Aggiungo alla libreria…") {
        val j = jobs[id] ?: return@libWork null
        val mesh = Mesh.load(store.file(id, "preview.bin"))
        library.add(mesh, j.name, family, "Foto3D", sg.takeIf { it.ready })
        "«${j.name}» aggiunto alla libreria."
    }

    fun libDelete(id: String) { library.delete(id); refreshLibrary() }
    fun libSetFamily(id: String, family: String) { libItems.firstOrNull { it.id == id }?.let { library.rename(id, it.name, family) }; refreshLibrary() }

    /** Lettore d'immagine installato (per sapere quali impronte sono di un lettore vecchio). */
    val encoderNow: String? get() = Library.encoderTag(sg)
    /** Modelli con impronte da rifare: formato vecchio (8 viste, sagome 48) o lettore diverso da quello installato. */
    fun libStaleCount(): Int { val e = encoderNow; return libItems.count { it.stale(e) } }

    /** Rifà viste, sagome, profondità e impronte nel formato attuale per i modelli che ne hanno bisogno. */
    fun libRedescribe() = libWork("Rifaccio le impronte…") {
        val e = encoderNow
        val todo = library.all().filter { it.stale(e) }
        var k = 0
        for (it in todo) {
            k++; withContext(Dispatchers.Main) { libBusy = "Rifaccio le impronte… $k/${todo.size}" }
            library.describe(it.id, sg = sg.takeIf { s -> s.ready })
        }
        "Impronte aggiornate per ${todo.size} modelli (24 viste, sagome fini, profondità" + (if (e != null) ", contenuto)." else ").")
    }

    /** Cerca nella libreria (tua + pronta) i modelli più simili alla foto principale scelta. */
    fun libSearch() {
        val f = picked.getOrNull(mainPhoto) ?: return
        if (libBusy != null) return
        libBusy = "Cerco nella libreria…"; libMatches.clear(); libSearchMsg = ""
        viewModelScope.launch(Dispatchers.Default) {
            val r = runCatching {
                val photo = Segmenter.decode(f, 1536)
                val subs = Segmenter.subjects(photo)
                val fg = subs.subjects.firstOrNull()?.bitmap ?: subs.all ?: throw IllegalStateException("soggetto non trovato")
                val q = library.query(fg, sg.takeIf { it.ready }, depthEng)
                lastQuery = q; lastQueryKey = photoKey(f)
                fun cat(h: Catalog.Hit) = Library.Match(catItem(h.entry), h.score, h.view, h.iou, h.dino, h.aspect, h.azimuth, h.elevation, h.mirrored, h.contour)
                // volto: la ricerca normale confronta la foto con modelli interi; qui si cerca anche solo la testa,
                // e solo fra i modelli umani (teste, busti, parti del viso), dove un ritratto ha senso
                val face = runCatching {
                    if (!depthEng.hasLandmarks) null
                    else Landmarks(ctx, depthEng.faceTask, depthEng.handTask).faces(fg, 1).firstOrNull()
                }.getOrNull()
                faceFound = face != null
                val headHits = if (face == null) emptyList() else runCatching {
                    val b = Landmarks.box(face, 1.6f)
                    val up = (b[3] - b[1]) * 0.12f   // capelli e fronte sopra i punti del viso
                    val x0 = b[0].toInt().coerceIn(0, fg.width - 2); val y0 = (b[1] - up).toInt().coerceIn(0, fg.height - 2)
                    val x1 = b[2].toInt().coerceIn(x0 + 2, fg.width); val y1 = (b[3] - up * 0.5f).toInt().coerceIn(y0 + 2, fg.height)
                    val head = Bitmap.createBitmap(fg, x0, y0, x1 - x0, y1 - y0)
                    val hq = library.query(head, sg.takeIf { it.ready }, depthEng)
                    catalog.search(hq, 6, "Umano").map(::cat) + catalog.search(q, 4, "Umano").map(::cat)
                }.getOrDefault(emptyList())
                val mine = library.search(q, 3)
                val ready = catalog.search(q, 5).map(::cat)
                (headHits + mine + ready).groupBy { it.item.id }.map { (_, v) -> v.maxBy { it.score } }
                    .sortedByDescending { it.score }.take(6)
            }
            withContext(Dispatchers.Main) {
                libBusy = null
                r.onSuccess {
                    libMatches.addAll(it)
                    libSearchMsg = (if (faceFound) "Volto riconosciuto: ho cercato teste e busti fra i modelli umani. La libreria trova forme simili, " +
                        "non la stessa persona: per la somiglianza vera genera con TripoSG con «Viso fine (478 punti)» acceso nelle Opzioni: la testa si adatta ai punti del tuo viso. " else "") + when {
                        it.isEmpty() -> "Nessun modello in libreria: scarica la libreria pronta o cerca in rete."
                        it.all { m -> m.weak } -> "Niente di davvero simile (somiglianza sotto ${(LibMatch.weakAt(it.any { m -> m.dino != null }) * 100).roundToInt()}%): " +
                            "meglio generare con TripoSG, o cercare in rete."
                        else -> ""
                    }
                }
                    .onFailure { libSearchMsg = "Ricerca non riuscita: ${it.message}" }
            }
        }
    }

    // ------------------------------------------------------------------ libreria pronta (release «libreria-v4»)
    val catalog = Catalog(File(app.filesDir, "catalogo"))
    var catCount by mutableStateOf(catalog.count)
    var catDl by mutableStateOf<Float?>(null)
    var catMsg by mutableStateOf("")
    val catOnline: Boolean get() = BuildConfig.MODEL_URL.isNotBlank()
    /** Indirizzo della libreria installata (i modelli si scaricano uno per volta dalla stessa release). */
    private val catUrl: String get() = prefs.getString("cat_url", null) ?: BuildConfig.MODEL_URL.replace("/modello-v1", "/libreria-v5")
    /** Release da provare, dalla più nuova: la v6 ha le parti MakeHuman (busti, teste, nasi, …) che alla v5 mancano. */
    private val catUrls: List<String> get() = listOf("libreria-v6", "libreria-v5").map { BuildConfig.MODEL_URL.replace("/modello-v1", "/$it") }
    @Volatile private var lastQuery: LibMatch.Query? = null
    /** Di quale foto è lastQuery: i file scelti si chiamano sempre photo_N.jpg, quindi conta anche la data. */
    @Volatile private var lastQueryKey: String? = null
    @Volatile private var faceFound = false
    private fun photoKey(f: File) = "${f.path}:${f.lastModified()}:${f.length()}"
    /** L'impronta calcolata per la foto principale attuale, o null se era di un'altra foto. */
    private fun currentQuery(): LibMatch.Query? = picked.getOrNull(mainPhoto)?.let { f -> lastQuery.takeIf { lastQueryKey == photoKey(f) } }

    /** Voce della libreria pronta come «modello» da mostrare fra i risultati (id «cat:N»). */
    private fun catItem(e: Catalog.Entry) = Library.Item("cat:${e.n}", e.name, e.family, 0L,
        "Libreria pronta · ${e.license}" + (if (e.author.isNotBlank()) " · ${e.author}" else ""), e.size, catalog.hasDino,
        catalog.formatVersion, catalog.encoder, e.info)

    /** Anteprima di un modello: della tua libreria, della libreria pronta o di un risultato dalla rete. */
    fun thumbFile(id: String): File? = when {
        id.startsWith("cat:") -> catalog.entry(id.removePrefix("cat:").toInt())?.let { e ->
            File(ctx.cacheDir, "anteprime_cat/${catalog.version}_${e.n}.jpg").also { f ->
                if (!f.exists()) catalog.thumbBytes(e)?.let { f.parentFile?.mkdirs(); f.writeBytes(it) }
            }
        }
        else -> library.thumb(id)
    }

    fun downloadCatalog() {
        if (catDl != null || !catOnline) return
        catDl = 0f; catMsg = "Collegamento a internet…"
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val tmp = File(ctx.filesDir, "catalogo.nuovo").apply { deleteRecursively(); mkdirs() }
                // la più nuova pubblicata (se la v6 è ancora in preparazione su GitHub si prende la v5)
                var url = catUrl; var c = MacClient(url); var lastErr: Exception? = null
                for (u in catUrls) {
                    val ok = runCatching { MacClient(u).download("/index.json", File(tmp, "index.json")) }
                        .onFailure { lastErr = it as? Exception }.isSuccess
                    if (ok) { url = u; c = MacClient(u); break }
                }
                if (!File(tmp, "index.json").exists()) throw lastErr ?: Exception("libreria non raggiungibile")
                val sameUrl = url == catUrl
                val meta = JSONObject(File(tmp, "index.json").readText())
                if (sameUrl && meta.optLong("version") == catalog.version && catalog.installed) {
                    tmp.deleteRecursively()
                    withContext(Dispatchers.Main) { catDl = null; catMsg = "Libreria pronta già aggiornata ✓ (${catalog.count} modelli)" }
                    return@launch
                }
                val sizes = meta.optJSONObject("files") ?: JSONObject()
                val list = Catalog.INDEX_FILES.drop(1).filter { sizes.has(it) }
                val total = list.sumOf { sizes.optLong(it) }.coerceAtLeast(1)
                val free = android.os.StatFs(ctx.filesDir.path).availableBytes
                if (free < total * 3 + 200_000_000L) throw Exception("Spazio libero insufficiente (servono circa ${(total * 3 + 200_000_000L) / 1_000_000} MB).")
                var done = 0L
                for (name in list) {
                    val size = sizes.optLong(name)
                    withContext(Dispatchers.Main) { catMsg = "Scarico $name (${size / 1_000_000} MB)…" }
                    c.download("/$name", File(tmp, name)) { p -> viewModelScope.launch(Dispatchers.Main) { catDl = (done + p * size) / total } }
                    done += size
                    if (name.endsWith(".gz")) {
                        // pacchetto 3: compresso per scaricare meno, scompattato subito (la ricerca legge i file diretti)
                        withContext(Dispatchers.Main) { catMsg = "Scompatto $name…" }
                        val gz = File(tmp, name)
                        java.util.zip.GZIPInputStream(gz.inputStream().buffered(1 shl 16)).use { ins ->
                            File(tmp, name.removeSuffix(".gz")).outputStream().use { ins.copyTo(it, 1 shl 16) }
                        }
                        gz.delete()
                    }
                }
                // sostituzione: la libreria vecchia resta finché la nuova non è completa
                val dst = catalog.dir
                val old = File(ctx.filesDir, "catalogo.vecchio").apply { deleteRecursively() }
                if (dst.exists()) dst.renameTo(old)
                if (!tmp.renameTo(dst)) { old.renameTo(dst); throw Exception("impossibile salvare la libreria") }
                old.deleteRecursively()
                prefs.edit().putString("cat_url", url).apply()
                File(ctx.cacheDir, "anteprime_cat").deleteRecursively()
                catalog.invalidate()
                val n = catalog.count
                withContext(Dispatchers.Main) {
                    catCount = n; catDl = null
                    catMsg = if (n > 0) "Libreria pronta installata ✓ · $n modelli" + (if (catalog.hasDino) " con impronte IA" else "") else "Download incompleto: riprova."
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    catDl = null
                    catMsg = "Download non riuscito: ${e.message}. Se la libreria è appena stata preparata su GitHub, aspetta che finisca e riprova."
                }
            }
        }
    }

    fun deleteCatalog() {
        catalog.dir.deleteRecursively(); catalog.invalidate(); catCount = 0; catMsg = "Libreria pronta tolta."
        File(ctx.cacheDir, "anteprime_cat").deleteRecursively()
    }

    /** Modello della libreria pronta → tua libreria (mesh scaricata, sagome e impronte già pronte). */
    private fun catFetch(n: Int): Library.Item {
        val e = catalog.entry(n) ?: throw IllegalStateException("modello non trovato nell'indice")
        val mesh = catalog.fetchModel(catUrl, e)
        return library.addPrepared(mesh, e.name, e.family,
            "Libreria pronta · ${e.license}" + (if (e.author.isNotBlank()) " · ${e.author}" else "") + " · ${e.url}",
            e.size, catalog.descriptors(e), catalog.thumbBytes(e), catalog.formatVersion, catalog.encoder, e.info)
    }

    /** Solo aggiungere alla tua libreria (senza creare un modello). */
    fun catAdd(m: Library.Match) = libWork("Scarico «${m.item.name}»…") {
        val it = catFetch(m.item.id.removePrefix("cat:").toInt())
        "«${it.name}» aggiunto alla libreria."
    }

    // ------------------------------------------------------------------ modelli dalla rete
    var sketchfabToken by mutableStateOf(prefs.getString("sfToken", "") ?: "")
        private set
    var thingiverseToken by mutableStateOf(prefs.getString("tvToken", "") ?: "")
        private set
    fun updateSketchfabToken(t: String) { sketchfabToken = t.trim(); prefs.edit().putString("sfToken", sketchfabToken).apply() }
    fun updateThingiverseToken(t: String) { thingiverseToken = t.trim(); prefs.edit().putString("tvToken", thingiverseToken).apply() }
    private val web by lazy { WebModels(ctx.cacheDir) }
    val webHits = mutableStateListOf<WebModels.Hit>()
    var webBusy by mutableStateOf<String?>(null)
    var webMsg by mutableStateOf("")
    var webQuery by mutableStateOf("")

    /** Cerca in rete i modelli dell'oggetto nella foto principale. text = parole tue (altrimenti quelle riconosciute). */
    fun webSearch(text: String = webQuery) {
        val f = picked.getOrNull(mainPhoto) ?: return
        if (webBusy != null) return
        webBusy = "Riconosco l'oggetto…"; webHits.clear(); webMsg = ""
        viewModelScope.launch(Dispatchers.IO) {
            val r = runCatching {
                val photo = Segmenter.decode(f, 1024)
                val q = text.trim().ifBlank {
                    web.labels(photo).firstOrNull() ?: throw IllegalStateException("oggetto non riconosciuto: scrivi tu cosa cercare (in inglese)")
                }
                withContext(Dispatchers.Main) { webQuery = q; webBusy = "Cerco «$q» su Sketchfab" + (if (thingiverseToken.isNotBlank()) " e Thingiverse…" else "…") }
                val hits = ArrayList<WebModels.Hit>()
                val errs = ArrayList<String>()
                runCatching { hits.addAll(web.sketchfab(q)) }.onFailure { errs.add("Sketchfab: ${it.message}") }
                if (thingiverseToken.isNotBlank()) runCatching { hits.addAll(web.thingiverse(q, thingiverseToken)) }.onFailure { errs.add("Thingiverse: ${it.message}") }
                if (hits.isEmpty() && errs.isNotEmpty()) throw IllegalStateException(errs.joinToString("; "))
                withContext(Dispatchers.Main) { webBusy = "Confronto ${hits.size} risultati con la foto…" }
                // impronta della foto (se c'è TripoSG): ordina i risultati per contenuto
                val qd = currentQuery()?.dino ?: if (sg.ready) runCatching {
                    val subs = Segmenter.subjects(Segmenter.decode(f, 1536))
                    (subs.subjects.firstOrNull()?.bitmap ?: subs.all)?.let { library.query(it, sg).dino }
                }.getOrNull() else null
                web.rank(hits, qd, sg.takeIf { it.ready }) to errs
            }
            withContext(Dispatchers.Main) {
                webBusy = null
                r.onSuccess { (list, errs) ->
                    webHits.addAll(list.take(12))
                    webMsg = (if (list.isEmpty()) "Nessun modello scaricabile trovato per «$webQuery»: prova altre parole (in inglese)." else "") +
                        (if (errs.isNotEmpty()) " " + errs.joinToString("; ") else "")
                }.onFailure { webMsg = "Ricerca in rete non riuscita: ${it.message}" }
            }
        }
    }

    /** Scarica un risultato dalla rete nella tua libreria; asBase = poi lo usa subito come base del modello. */
    fun webUse(h: WebModels.Hit, family: String, asBase: Boolean, name: String, params: Params) {
        if (webBusy != null) return
        webBusy = "Scarico «${h.name}»…"
        viewModelScope.launch(Dispatchers.Default) {
            val r = runCatching {
                val mesh = web.download(h, sketchfabToken, thingiverseToken) { s -> viewModelScope.launch(Dispatchers.Main) { webBusy = s } }
                if (mesh.tCount == 0) throw IllegalStateException("file senza triangoli")
                withContext(Dispatchers.Main) { webBusy = "Preparo le viste e le impronte…" }
                val item = library.add(mesh, h.name.take(80), family,
                    "${h.source} · ${h.license.ifBlank { "licenza da verificare" }}" + (if (h.author.isNotBlank()) " · ${h.author}" else "") + " · ${h.page}",
                    sg.takeIf { it.ready })
                val match = if (asBase) currentQuery()?.let { library.search(it, 1, setOf(item.id)).firstOrNull() }
                    ?: Library.Match(item, 0f, 0, 0f, null, 1f) else null
                item to match
            }
            withContext(Dispatchers.Main) {
                webBusy = null; refreshLibrary()
                r.onSuccess { (item, match) ->
                    toast = "«${item.name}» aggiunto alla libreria."
                    if (match != null) libUseBase(match, name, params)
                }.onFailure { webMsg = "Download non riuscito: ${it.message}" }
            }
        }
    }

    /** Nuovo modello dal pezzo della libreria, girato come nella foto e con le proporzioni della foto. */
    fun libUseBase(m: Library.Match, name: String, params: Params) {
        if (picked.isEmpty()) return
        if (m.item.id.startsWith("cat:")) {  // prima si scarica il modello dalla libreria pronta, poi si procede uguale
            if (libBusy != null) return
            libBusy = "Scarico «${m.item.name}»…"
            viewModelScope.launch(Dispatchers.IO) {
                val r = runCatching { catFetch(m.item.id.removePrefix("cat:").toInt()) }
                withContext(Dispatchers.Main) {
                    libBusy = null; refreshLibrary()
                    r.onSuccess { libUseBase(m.copy(item = it), name, params) }.onFailure { libSearchMsg = "Download non riuscito: ${it.message}" }
                }
            }
            return
        }
        val id = store.newId()
        val job = Job(id, name.trim().ifBlank { m.item.name }, System.currentTimeMillis(), "phone-lib",
            "Libreria · ${m.item.name}", "running", "Preparazione…", params = params)
        val dir = store.dir(id).apply { mkdirs() }
        val order = listOf(picked[mainPhoto]) + picked.filterIndexed { i, _ -> i != mainPhoto }
        order.forEachIndexed { i, f -> f.copyTo(File(dir, "input_$i.jpg"), overwrite = true) }
        writeViewTags(dir, order)
        File(dir, "lib.json").writeText(JSONObject().put("item", m.item.id).put("view", m.view).put("aspect", m.aspect.toDouble())
            .put("score", m.score.toDouble()).put("az", m.azimuth.toDouble()).put("el", m.elevation.toDouble())
            .put("mirror", m.mirrored).put("trust", m.trust).toString())
        update(job)
        picked.clear(); thumbs.clear(); pickedTags.clear(); mainPhoto = 0; libMatches.clear()
        screen = Screen.Detail(id)
        runLib(id)
    }

    private fun runLib(id: String) {
        work(id, Dispatchers.Default) {
            try {
                val j = jobs[id] ?: return@work
                val dir = store.dir(id)
                val o = JSONObject(File(dir, "lib.json").readText())
                val itemId = o.getString("item")
                val src = Mesh.load(library.model(itemId))
                val view = o.optInt("view"); val asp = o.optDouble("aspect", 1.0).toFloat()
                var az = o.optDouble("az", view * 45.0).toFloat(); var el = o.optDouble("el", 12.0).toFloat()
                var mirrored = o.optBoolean("mirror", false)
                withContext(Dispatchers.Main) { step(id, "Allineo il modello alla foto…") }
                // allineamento fine sul modello vero: la libreria dà la vista a passi di 45°, qui si cerca al grado
                var alignIou: Float? = null
                var q: LibMatch.Query? = null
                runCatching {
                    val photo = Segmenter.decode(File(dir, "input_0.jpg"), 1536)
                    val subs = Segmenter.subjects(photo)
                    val fg = subs.subjects.firstOrNull()?.bitmap ?: subs.all ?: return@runCatching
                    val qq = library.query(fg, null); q = qq
                    val pose = LibMatch.align(src, qq, az, el)
                    az = pose.azimuth; el = pose.elevation; mirrored = pose.mirrored; alignIou = pose.iou
                }
                withContext(Dispatchers.Main) { step(id, "Adatto il modello della libreria…") }
                // girato (e se serve specchiato) perché il lato visto nella foto stia davanti (−Y)
                val turned = LibMatch.orient(src, az, mirrored, 1f)
                // larghezza: rapporto della sagoma della foto su quello del modello visto come nella foto
                val k = (q?.let { qq ->
                    val im = LibMatch.render(LibMatch.normalized(turned), 0f, el, 128)
                    val ma = LibMatch.silhouette(im.alpha, 128, 128, 48).second
                    qq.aspect / kotlin.math.max(1e-3f, ma)
                } ?: asp).coerceIn(0.8f, 1.25f)
                val mesh = LibMatch.orient(src, az, mirrored, k)
                // misura: quota reale se data, altrimenti quella del modello in libreria
                val ext = mesh.extents()
                val p = j.params
                val f = p.dimMm?.let { d ->
                    val ref = when (p.dimAxis) { "altezza" -> ext[2]; "larghezza" -> ext[0]; "profondita" -> ext[1]; else -> maxOf(ext[0], ext[1], ext[2]) }
                    if (ref > 1e-6f) d / ref else 1f
                } ?: 1f
                val (mn, mx) = mesh.bounds()
                val cx = (mn[0] + mx[0]) / 2; val cy = (mn[1] + mx[1]) / 2
                for (v in 0 until mesh.vCount) {
                    mesh.pos[v * 3] = (mesh.pos[v * 3] - cx) * f; mesh.pos[v * 3 + 1] = (mesh.pos[v * 3 + 1] - cy) * f
                    mesh.pos[v * 3 + 2] = (mesh.pos[v * 3 + 2] - mn[2]) * f
                }
                File(dir, "input_0.jpg").takeIf { it.exists() }?.copyTo(File(dir, "prep.png"), overwrite = true)
                mesh.save(File(dir, "preview.bin"))
                MeshIO.writeStl(mesh, File(dir, "modello.stl"))
                MeshIO.write3mf(mesh, File(dir, "modello.3mf"), j.name)
                val vol = mesh.volume() / 1000.0
                val name = libItems.firstOrNull { it.id == itemId }?.name ?: "modello"
                val notes = listOfNotNull(
                    "Base dalla libreria: «$name» (somiglianza ${(o.optDouble("score") * 100).roundToInt()}%, ${o.optString("trust", "discreta")}).",
                    "Girato di ${az.roundToInt()}°" + (if (mirrored) ", specchiato" else "") + " come nella foto (vista da ${el.roundToInt()}° d'alzo)" +
                        (alignIou?.let { "; sagoma combacia al ${(it * 100).roundToInt()}%" } ?: "") + ".",
                    "Larghezza adattata alla foto ×${"%.2f".format(Locale.ITALY, k)}.",
                    if (o.optString("trust") == "debole") "Somiglianza debole: controlla che sia l'oggetto giusto, o genera con TripoSG." else null,
                    "Per aggiungere o sostituire parti: «Aggiungi dettagli» (Componi), anche con altri pezzi della libreria.")
                val stats = Stats(mesh.extents().map { (it * 10).roundToInt() / 10f }, mesh.tCount, true,
                    (vol * 10).roundToInt() / 10.0, (vol * 1.24).roundToInt(), notes, 0)
                withContext(Dispatchers.Main) {
                    jobs[id]?.let { update(it.copy(status = "done", step = "Pronto", error = null, stats = stats)) }
                    meshVersion++
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) { fail(id, e) }
            }
        }
    }

    /** Pezzo meccanico: sagoma → profilo → cilindri, filetti ISO, dadi (geometria esatta, in mm). */
    private fun runMech(id: String) {
        work(id, Dispatchers.Default) {
            val t0 = System.currentTimeMillis()
            try {
                val dir = store.dir(id)
                val j = jobs[id] ?: return@work
                withContext(Dispatchers.Main) { step(id, "Scontorno del pezzo…") }
                val photo = Segmenter.decode(File(dir, "input_0.jpg"), 2400)
                val subs = Segmenter.subjects(photo)
                // più pezzi nella foto: si prende il più grande
                val fg = subs.subjects.firstOrNull()?.bitmap ?: subs.all ?: throw IllegalStateException("Nessun pezzo trovato nella foto.")
                File(dir, "prep.png").outputStream().use { fg.compress(Bitmap.CompressFormat.PNG, 100, it) }
                withContext(Dispatchers.Main) { step(id, "Misure, filetti e superficie…") }
                val p = j.params
                val res = it.nik.foto3d.engine.Mechanical.make(fg, p.dimMm, p.dimAxis)
                val mesh = res.mesh
                // centrato sul piatto, appoggiato su z = 0 (già in mm)
                val (mn, mx) = mesh.bounds()
                val cx = (mn[0] + mx[0]) / 2; val cy = (mn[1] + mx[1]) / 2
                for (v in 0 until mesh.vCount) { mesh.pos[v * 3] -= cx; mesh.pos[v * 3 + 1] -= cy; mesh.pos[v * 3 + 2] -= mn[2] }
                mesh.save(File(dir, "preview.bin"))
                MeshIO.writeStl(mesh, File(dir, "modello.stl"))
                MeshIO.write3mf(mesh, File(dir, "modello.3mf"), j.name)
                val vol = mesh.volume() / 1000.0
                val notes = ArrayList(res.notes)
                if (subs.subjects.size > 1) notes.add(0, "Nella foto ci sono ${subs.subjects.size} pezzi: ricostruito il più grande. Per gli altri, una foto ciascuno.")
                val stats = Stats(mesh.extents().map { (it * 10).roundToInt() / 10f }, mesh.tCount, true,
                    (vol * 10).roundToInt() / 10.0, (vol * 1.24).roundToInt(), notes, ((System.currentTimeMillis() - t0) / 1000).toInt())
                withContext(Dispatchers.Main) {
                    jobs[id]?.let { update(it.copy(status = "done", step = "Pronto", error = null, stats = stats)) }
                    meshVersion++
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) { fail(id, e) }
            }
        }
    }

    /** Somiglianza pronta: punti del viso (aiuti) e testa deformabile (v2 o libreria pronta). */
    // (letto anche durante la costruzione: niente proprietà dichiarate più sotto, solo file)
    val likeReady: Boolean get() = DepthEngine.get(ctx).hasLandmarks &&
        (File(ctx.filesDir, "testa_v2/testa.bin").exists() || File(ctx.filesDir, "catalogo/testa.bin").exists())

    /**
     * Somiglianza: nessun motore pesante. Testa deformabile adattata ai punti del viso, capelli e corpo dalla sagoma
     * della foto, tutto in un volume solo (vedi Likeness). Busto oppure mini figura.
     */
    private fun runLike(id: String) {
        work(id, Dispatchers.Default) {
            val t0 = System.currentTimeMillis()
            try {
                val dir = store.dir(id)
                val j = jobs[id] ?: return@work
                if (!depthEng.hasLandmarks) throw IllegalStateException("Mancano i punti del viso: in Opzioni scarica gli «aiuti per la forma».")
                val tpl = headTemplate() ?: throw IllegalStateException("Manca la testa deformabile: chiudi e riapri l'app (si installa da sola, senza internet).")
                withContext(Dispatchers.Main) { step(id, "Scontorno del soggetto…") }
                val photo0 = Segmenter.decode(File(dir, "input_0.jpg"), 1536)
                val prep = Segmenter.prepare(photo0, 512, 0.85f)
                File(dir, "prep.png").outputStream().use { prep.preview.compress(Bitmap.CompressFormat.PNG, 100, it) }
                val fg = prep.fg
                val photo = if (photo0.width == fg.width && photo0.height == fg.height) photo0
                    else Bitmap.createScaledBitmap(photo0, fg.width, fg.height, true)
                withContext(Dispatchers.Main) {
                    jobs[id]?.let { update(it.copy(segmented = prep.segmented)) }
                    step(id, "Punti del viso…")
                }
                val face = Landmarks(ctx, depthEng.faceTask, depthEng.handTask).faces(photo, 1).firstOrNull()
                    ?: throw IllegalStateException("Nessun viso trovato nella foto: per la somiglianza serve un viso ben visibile, di fronte o quasi.")
                val w = photo.width; val h = photo.height
                val px = IntArray(w * h); photo.getPixels(px, 0, w, 0, 0, w, h)
                val ap = IntArray(w * h); fg.getPixels(ap, 0, w, 0, 0, w, h)
                val alpha = if (prep.segmented) FloatArray(w * h) { (ap[it] ushr 24) / 255f } else FloatArray(w * h) { 1f }
                val style = if (j.engine == "phone-like-mini") Likeness.Style.MINI else Likeness.Style.BUST
                val height = j.params.dimMm?.takeIf { j.params.dimAxis == "altezza" } ?: if (style == Likeness.Style.BUST) 120f else 90f
                val res = Likeness.build(Likeness.Photo(px, alpha, w, h), face, tpl, style, height, exaggerate = likenessExaggerate, faceDetail = likenessFaceDetail) { s, f ->
                    // si chiama anche dai thread del calcolo in parallelo (senza il tag del lavoro): controllo per id
                    if (Stop.isRequested(id)) throw Stop.Stopped(id)
                    viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { if (it.step != s) update(it.copy(step = s), false) }; progress[id] = f }
                }
                val mesh = res.mesh
                mesh.save(File(dir, "preview.bin"))
                MeshIO.writeStl(mesh, File(dir, "modello.stl"))
                MeshIO.write3mf(mesh, File(dir, "modello.3mf"), j.name)
                runCatching { File(dir, "somiglianza.json").writeText(JSONObject(res.stats.mapValues { (_, v) -> if (v is List<*>) JSONArray(v) else v }).toString(2)) }
                val vol = mesh.volume() / 1000.0
                val notes = ArrayList(res.notes)
                if (!prep.segmented) notes.add(0, "Scontorno non riuscito: il busto segue tutta la foto. Meglio una foto con lo sfondo uniforme.")
                val stats = Stats(mesh.extents().map { (it * 10).roundToInt() / 10f }, mesh.tCount, true,
                    (vol * 10).roundToInt() / 10.0, (vol * 1.24).roundToInt(), notes, ((System.currentTimeMillis() - t0) / 1000).toInt())
                withContext(Dispatchers.Main) {
                    jobs[id]?.let { update(it.copy(status = "done", step = "Pronto", error = null, stats = stats)) }
                    meshVersion++
                }
            } catch (e: Throwable) {
                val err = if (e is OutOfMemoryError) Exception("Memoria insufficiente per la somiglianza: chiudi le altre app e riprova.") else e
                withContext(Dispatchers.Main) { fail(id, err) }
            }
        }
    }

    /**
     * TripoSG: foto → caratteristiche → N passi (la forma) → superficie a strati → modello stampabile.
     * Riprende da solo da quello che trova nella cartella del lavoro (lavoro interrotto): griglia finita →
     * solo la rifinitura; latente finito → superficie; passi a metà → riparte dal passo salvato.
     */
    private fun runSg(id: String) {
        work(id, Dispatchers.Default, heavy = true) {
            val t0 = System.currentTimeMillis()
            try {
                val dir = store.dir(id)
                val gridOk = File(dir, "grid.json").exists() && File(dir, "grid.bin").exists()
                val latOk = File(dir, "latent.json").exists() && File(dir, "latent.bin").exists()
                if (gridOk && latOk) {
                    // ripresa: la forma e la griglia ci sono già, manca solo il modello stampabile
                    withContext(Dispatchers.Main) { step(id, "Ripresa: forma e volume già pronti, rifinisco…") }
                    val n = JSONObject(File(dir, "grid.json").readText()).getInt("n")
                    sg.Query(sg.memory(TripoEngine.loadFloats(File(dir, "latent.bin")))).use { q ->
                        withGraft(dir) { parts -> finishSg(id, q, TripoEngine.loadFloats(File(dir, "grid.bin")), n, jobs[id]?.stats?.genSeconds, parts) }
                    }
                    return@work
                }
                val lat: FloatArray
                if (latOk) {
                    withContext(Dispatchers.Main) { step(id, "Ripresa: la forma è già pronta, passo alla superficie…") }
                    lat = TripoEngine.loadFloats(File(dir, "latent.bin"))
                } else {
                    withContext(Dispatchers.Main) { step(id, "Scontorno del soggetto…") }
                    val photo = Segmenter.decode(File(dir, "input_0.jpg"), 1536)
                    // come TripoSG: soggetto centrato, 10% di margine per lato, fondo bianco
                    val prep = if (pureTripoSG) {
                        // come il TripoSG originale: solo scontorno e ritaglio, la foto non si ritocca
                        synchronized(Preprocess) {
                            val was = Preprocess.enabled
                            Preprocess.enabled = false
                            try { Segmenter.prepare(photo, 256, 1f / 1.2f, bg = 255) } finally { Preprocess.enabled = was }
                        }
                    } else Segmenter.prepare(photo, 256, 1f / 1.2f, bg = 255)
                    File(dir, "prep.png").outputStream().use { prep.preview.compress(Bitmap.CompressFormat.PNG, 100, it) }
                    Segmenter.saveDiagnostics(File(dir, "diagnosi"), "ingresso_TripoSG", photo, prep)
                    withContext(Dispatchers.Main) {
                        jobs[id]?.let { update(it.copy(segmented = prep.segmented)) }
                        step(id, "Lettura dell'immagine (IA)…")
                    }
                    val cond = sg.encode(sg.pixels(prep.input, 256))
                    // «Forme da provare»: ogni giro del ciclo è una forma intera con un seme suo; le finite stanno su disco
                    val tries = Tries(dir, sgTries)
                    var latMeta = JSONObject()
                    var chosen: FloatArray? = tries.pick()
                    while (chosen == null) {
                    val nth = if (tries.want > 1) " ${tries.done + 1} di ${tries.want}" else ""
                    // passi già fatti prima di una chiusura dell'app: valgono solo con le stesse impostazioni
                    val ckJson = File(dir, "sg_passi.json"); val ckBin = File(dir, "sg_passi.bin")
                    val steps: Int; val prec: String; val tokens: Int; val cfg: Float; val seed: Long
                    var startStep = 0; var start: FloatArray? = null
                    val ck = runCatching { JSONObject(ckJson.readText()) }.getOrNull()?.takeIf { ckBin.exists() }
                    if (ck != null) {
                        steps = ck.getInt("steps"); prec = ck.optString("prec", if (ck.optBoolean("full")) "fp32" else "q4"); tokens = ck.getInt("tokens")
                        cfg = ck.getDouble("cfg").toFloat(); seed = ck.getLong("seed")
                        startStep = ck.getInt("done")
                        start = TripoEngine.loadFloats(ckBin)
                    } else {
                        steps = sgSteps; prec = sgPrec; tokens = sgTokens; cfg = sgCfgFrac; seed = System.currentTimeMillis()
                    }
                    // controllo prima di caricare: se il trasformatore non ci sta, meglio un messaggio chiaro
                    // che Android che chiude l'app senza dire niente
                    // profilo di memoria: livello scelto in base alla memoria libera adesso (un passo vale per ogni
                    // livello: il latente è lo stesso, quindi una ripresa può anche cambiare livello)
                    images.reset(); System.gc()
                    var (tier, needMb) = sgPickTier(prec)
                    val showWait: (String) -> Unit = { msg -> viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = msg), false) } } }
                    // 16 bit: si aspetta al massimo un minuto, poi si ripiega sull'8 bit invece di farsi chiudere da Android
                    val mlog = MemLog(File(dir, "diagnosi/memoria.txt"), ctx)
                    mlog.mark("scelto ${tier.name} (precisione chiesta $prec, servono ~$needMb MB)")
                    val lighter = if (tier == SgTier.Q16) SgTierPolicy.lighter(tier, sgEnv()) else null
                    if (lighter != null && !awaitMemory(needMb, "", giveUpSec = 60, show = showWait)) {
                        tier = lighter; needMb = SgTierPolicy.needMb(lighter) { sg.weightsMb(it) }
                        mlog.mark("dopo un minuto senza memoria: ripiego su ${tier.name}")
                    }
                    // se la memoria è occupata da altro, si aspetta invece di farsi chiudere da Android
                    awaitMemory(needMb, if (tier.file == "transformer_fp32.onnx") "In Opzioni puoi scegliere «16 bit» (metà memoria, forma quasi identica) o «8 bit» (un quarto)." else "", show = showWait)
                    val freeMb = availMb()
                    val wMb = sg.weightsMb(tier)
                    withContext(Dispatchers.Main) {
                        val why = if (prec == "fp32" && tier != TripoSgEngine.Tier.FP32 && tier != TripoSgEngine.Tier.FP32_LEAN)
                            (if (sgFp32Crashed) " (la piena precisione aveva chiuso l'app)" else " (memoria insufficiente per la piena precisione)")
                            else if (prec == "q16" && tier != TripoSgEngine.Tier.Q16)
                            (if (!sgHasQ16) " (16 bit non scaricato)" else if (sgQ16Crashed) " (il 16 bit aveva chiuso l'app)" else " (memoria insufficiente per il 16 bit)") else ""
                        step(id, if (startStep > 0) "Forma 3D$nth: ripresa dal passo ${startStep + 1} di $steps · ${tier.label}$why…"
                                 else "Forma 3D$nth: carico il motore · ${tier.label}$why (${wMb} MB di pesi, liberi ${freeMb} MB)…")
                    }
                    // segno di caricamento: se Android chiude l'app durante la piena precisione, al prossimo avvio si sa
                    // (vale per ogni livello: anche l'8 bit, se fa chiudere l'app, va segnato per scendere al 4)
                    runCatching { sgLoadingMark.writeText(tier.name + "\n" + id) }
                    mlog.mark("carico ${tier.name} (${wMb} MB di pesi)")
                    // «Varianti ×N»: più semi fanno i primi passi, vince la sagoma più fedele alla foto, solo lei prosegue
                    var useSeed = seed; var useStart = start; var useStartStep = startStep
                    // nell'originale un seme solo, come TripoSG: le varianti costavano 5×15 passi (≈3 ore su CPU) per scegliere a occhio
                    if (ck == null && sgVariants > 1 && steps >= 4 && !pureTripoSG && tries.want <= 1) {
                        val nv = sgVariants
                        val stopAt = SeedScreen.screenSteps(steps)
                        val tScr = System.currentTimeMillis()
                        val parts = try {
                            sg.screen(cond, tokens, steps, SeedScreen.seeds(seed, nv), stopAt, tier, cfg) { i, tot ->
                                Stop.check()
                                pauseWhileLowMemory { msg ->
                                    viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = "Varianti · $msg"), false) } }
                                }
                                val per = (System.currentTimeMillis() - tScr) / 1000 / i.coerceAtLeast(1)
                                viewModelScope.launch(Dispatchers.Main) {
                                    jobs[id]?.let { update(it.copy(step = "Varianti: forma ${(i - 1) / stopAt + 1} di $nv · passo ${(i - 1) % stopAt + 1} di $stopAt · " +
                                        "mancano ~${fmtTime(((tot - i) * per).toInt())}"), true) }
                                    progress[id] = i.toFloat() / tot
                                }
                            }
                        } catch (e: Throwable) { sgLoadingMark.delete(); throw e }
                        mlog.mark("varianti: $nv × $stopAt passi")
                        withContext(Dispatchers.Main) { step(id, "Varianti: confronto le sagome con la foto…") }
                        val scores = parts.map { pp -> runCatching { SeedScreen.score(prep.mask, prep.size, prep.size, sg.occupancy(pp.clean), 49) }.getOrDefault(0f) }
                        val b = SeedScreen.best(scores)
                        useSeed = parts[b].seed; useStart = parts[b].x; useStartStep = stopAt
                        runCatching {
                            File(dir, "varianti.json").writeText(JSONObject().put("provate", nv).put("passi_prova", stopAt).put("scelta", b + 1)
                                .put("sagoma", JSONArray(scores.map { (it * 1000).roundToInt() / 1000.0 })).put("seme", useSeed).toString())
                        }
                        mlog.mark("varianti: sagome ${scores.joinToString { "%.3f".format(it) }} → scelta ${b + 1}")
                    }
                    val tPass = System.currentTimeMillis()
                    var paused = 0L
                    val meta = JSONObject().put("steps", steps).put("prec", prec).put("full", prec == "fp32").put("tokens", tokens).put("cfg", cfg.toDouble()).put("seed", useSeed)
                    if (useStart != null && useStartStep > 0 && ck == null) runCatching {
                        // la variante scelta è già un passo salvato: se Android chiude l'app, si riprende da qui
                        TripoEngine.saveFloats(ckBin, useStart!!)
                        val t = File(dir, "sg_passi.json.tmp"); t.writeText(JSONObject(meta.toString()).put("done", useStartStep).toString()); t.renameTo(ckJson)
                    }
                    val one = try { sg.sample(cond, tokens, steps, useSeed, tier, cfg, useStartStep, useStart,
                        checkpoint = { done, x ->
                            // dopo ogni passo il latente va su disco (mezzo MB): se Android chiude l'app si riprende da qui
                            runCatching {
                                TripoEngine.saveFloats(ckBin, x)
                                val t = File(dir, "sg_passi.json.tmp"); t.writeText(JSONObject(meta.toString()).put("done", done).toString()); t.renameTo(ckJson)
                            }
                        },
                        // anteprima dal vivo: solo se c'è memoria libera in abbondanza (il decoder si carica a parte)
                        preview = if (livePreview) { _, x0 ->
                            runCatching {
                                if (availMb() > 1500) {
                                    val pts = sg.previewPoints(x0)
                                    viewModelScope.launch(Dispatchers.Main) { previewPoints[id] = pts }
                                }
                            }
                        } else null) { i, tot ->
                        Stop.check()
                        if (i == startStep + 1 || i == tot || i % 5 == 0) mlog.mark("passo $i di $tot")
                        // rallentatore: memoria agli sgoccioli o telefono troppo caldo → pausa fra un passo e l'altro
                        val p0 = System.currentTimeMillis()
                        pauseWhileLowMemory { msg ->
                            viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = "Forma 3D$nth: passo $i di $tot · $msg"), false) } }
                        }
                        paused += System.currentTimeMillis() - p0
                        val doneHere = (i - useStartStep).coerceAtLeast(1)
                        val per = (System.currentTimeMillis() - tPass - paused) / 1000 / doneHere
                        viewModelScope.launch(Dispatchers.Main) {
                            jobs[id]?.let { update(it.copy(step = "Forma 3D$nth: passo $i di $tot · mancano ~${fmtTime(((tot - i) * per).toInt())}"), true) }
                            progress[id] = i.toFloat() / tot
                        }
                    }
                    } finally { sgLoadingMark.delete() }
                    mlog.mark("forma finita")
                    withContext(Dispatchers.Main) { previewPoints.remove(id) }
                    latMeta = JSONObject(meta.toString())
                    if (tries.want <= 1) chosen = one
                    else {
                        withContext(Dispatchers.Main) { step(id, "Voto$nth: confronto la forma con la foto…") }
                        val vote = sgVote(id, dir, one)
                        tries.add(one, useSeed, vote)
                        mlog.mark("forma$nth: voto ${vote?.let { "%.3f".format(it) } ?: "non riuscito"}")
                        chosen = tries.pick()
                    }
                    if (chosen == null) { ckBin.delete(); ckJson.delete() }
                    }
                    lat = chosen
                    if (tries.want > 1) latMeta.put("seed", tries.bestSeed)
                    TripoEngine.saveFloats(File(dir, "latent.bin"), lat)
                    File(dir, "latent.json").writeText(latMeta.toString())
                    File(dir, "sg_passi.bin").delete(); File(dir, "sg_passi.json").delete()
                    tries.clean()
                }
                val n = sgRes
                // foto di gruppo: ogni persona piccola si genera da sola dal suo ritaglio (se non riesce, si va avanti)
                val heads = runCatching { sgHeads(id, dir) }.getOrElse { e ->
                    if (e is Stop.Stopped) throw e
                    runCatching { File(dir, "teste.txt").writeText("teste a parte non riuscite: ${e.javaClass.simpleName}: ${e.message}") }
                    emptyList()
                }
                withContext(Dispatchers.Main) { step(id, "Superficie…") }
                // la «memoria» del decoder si calcola una volta e serve sia alla griglia sia alla rifinitura
                sg.Query(sg.memory(lat)).use { q ->
                    var grid = sgGrid(id, q, n)
                    if (heads.isNotEmpty()) {
                        val placed = runCatching { sgPlaceHeads(id, dir, q, grid, n, heads) }.getOrElse { e ->
                            if (e is Stop.Stopped) throw e
                            runCatching { File(dir, "teste.txt").appendText("\ninnesto non riuscito: ${e.javaClass.simpleName}: ${e.message}") }
                            false
                        }
                        if (placed) withGraft(dir) { parts ->
                            if (parts.isNotEmpty()) {
                                withContext(Dispatchers.Main) { step(id, "Superficie con le teste a parte…") }
                                val f = HeadGraft.Field(sg.bounds, HeadGraft.gridLookup(grid, n, sg.bounds), parts.map { it.first to it.second })
                                grid = sg.grid({ p, _ -> f.values(p) }, n) { st, fr -> Stop.check(); viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { if (it.step != st) update(it.copy(step = st), false) }; progress[id] = fr } }
                            }
                        }
                    }
                    TripoEngine.saveFloats(File(dir, "grid.bin"), grid)
                    File(dir, "grid.json").writeText(JSONObject().put("n", n).put("engine", "triposg").toString())
                    withGraft(dir) { parts -> finishSg(id, q, grid, n, ((System.currentTimeMillis() - t0) / 1000).toInt(), parts) }
                }
                if (autoParts) withContext(Dispatchers.Main) { refineParts(id, head = true, hands = true, auto = true) }
            } catch (e: Throwable) {
                val err = if (e is OutOfMemoryError) Exception("Memoria insufficiente: chiudi le altre app, oppure in Opzioni " +
                    "scegli la versione ridotta o una griglia più bassa.") else e
                withContext(Dispatchers.Main) { fail(id, err) }
            }
        }
    }

    private fun sgGrid(id: String, q: TripoSgEngine.Query, n: Int): FloatArray =
        sg.grid(q, n) { s, f -> Stop.check(); viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { if (it.step != s) update(it.copy(step = s), false) }; progress[id] = f } }

    private suspend fun finishSg(id: String, q: TripoSgEngine.Query, grid: FloatArray, n: Int, genSeconds: Int?,
                                 heads: List<Pair<HeadGraft.Placement, (FloatArray) -> FloatArray>> = emptyList()) {
        val dens: (FloatArray) -> FloatArray = if (heads.isEmpty()) { pts -> q.values(pts) }
            else HeadGraft.Field(sg.bounds, { pts -> q.values(pts) }, heads)::values
        finishModel(id, grid, n, 0f, sg.bounds, base = null, dens = dens, genSeconds = genSeconds, sgMode = true)
    }

    // ------------------------------------------------------------------ teste a parte (foto di gruppo)
    /** Una testa generata da sola: ritaglio (x0, y0, x1, y1) e riquadro del soggetto (u0, u1, v0, v1), in pixel della foto. */
    private class HeadShape(val crop: IntArray, val subject: FloatArray, val latent: FloatArray)

    /** Testa a parte per i prossimi lavori: "no", "auto" (come fa di serie il motore) o "si" (anche dove di serie è spenta, come TRELLIS.2). */
    var headsPick by mutableStateOf(prefs.getString("heads", null) ?: if (prefs.getBoolean("sgHeads", true)) "auto" else "no")
        private set
    fun updateHeads(v: String) { headsPick = v; prefs.edit().putString("heads", v).apply() }
    /** Occhi a strati (iride incassata, cornea, ciglia, sopracciglia, occhiali di vetro) nei modelli a colori, del computer e del telefono. */
    var layeredEyes by mutableStateOf(prefs.getBoolean("layeredEyes", true))
        private set
    fun updateLayeredEyes(v: Boolean) { layeredEyes = v; prefs.edit().putBoolean("layeredEyes", v).apply() }
    /** Bocca vera (labbra con la forma e il colore della foto; se è aperta anche denti, gengive e lingua) nei modelli a colori, del computer e del telefono. */
    var realMouth by mutableStateOf(prefs.getBoolean("realMouth", true))
        private set
    fun updateRealMouth(v: Boolean) { realMouth = v; prefs.edit().putBoolean("realMouth", v).apply() }
    /** Il viso prende le proporzioni di quello della foto, prima di rifarne i pezzi. */
    var faceShape by mutableStateOf(prefs.getBoolean("faceShape", true))
        private set
    fun updateFaceShape(v: Boolean) { faceShape = v; prefs.edit().putBoolean("faceShape", v).apply() }
    /** Naso vero (punta e ali con la forma della foto, narici cave, pori) nei modelli a colori, del computer e del telefono. */
    var realNose by mutableStateOf(prefs.getBoolean("realNose", true))
        private set
    fun updateRealNose(v: Boolean) { realNose = v; prefs.edit().putBoolean("realNose", v).apply() }
    /** Orecchie vere (posto e misura dal modello, elice, conca, trago e lobo) nei modelli a colori, del computer e del telefono. */
    var realEars by mutableStateOf(prefs.getBoolean("realEars", true))
        private set
    fun updateRealEars(v: Boolean) { realEars = v; prefs.edit().putBoolean("realEars", v).apply() }
    /** Capelli, barba e baffi a ciocche nei modelli a colori, del computer e del telefono. */
    var realHair by mutableStateOf(prefs.getBoolean("realHair", true))
        private set
    fun updateRealHair(v: Boolean) { realHair = v; prefs.edit().putBoolean("realHair", v).apply() }
    /** Occhi, naso e bocca veri anche dentro al modello da stampare (STL e 3MF), fusi in un pezzo solo. Di serie spento: cambia la forma delle stampe. */
    var facePrint by mutableStateOf(prefs.getBoolean("facePrint", false))
        private set
    fun updateFacePrint(v: Boolean) { facePrint = v; prefs.edit().putBoolean("facePrint", v).apply() }
    /** Le parti del viso accese in Opzioni, a parole: «occhi, naso e bocca veri». */
    val faceParts: String get() {
        val a = listOfNotNull(if (layeredEyes) "occhi" else null, if (realNose) "naso" else null, if (realMouth) "bocca" else null, if (realEars) "orecchie" else null, if (realHair) "capelli" else null)
        return when { a.isEmpty() -> "la fisionomia della foto"; a.size > 1 -> a.dropLast(1).joinToString(", ") + " e " + a.last() + " veri"; realNose -> "naso vero"; realMouth -> "bocca vera"; realEars -> "orecchie vere"; realHair -> "capelli a ciocche"; else -> "occhi veri" }
    }
    /** Vale la scelta fatta quando il lavoro è partito: cambiarla dopo non tocca i lavori in coda né quelli finiti. */
    private fun headsMode(id: String) = jobs[id]?.heads ?: headsPick
    private fun headsOn(id: String) = headsMode(id) != "no"

    /**
     * Foto di gruppo (vedi HeadGraft): trova i visi piccoli, ritaglia la testa di ognuno dalla foto a piena risoluzione
     * e la fa generare a TripoSG da sola, con le stesse impostazioni della forma. Ogni testa finita va su disco
     * (teste.json + testa_k.bin): se Android chiude l'app si riprende dalla testa dopo.
     */
    private suspend fun sgHeads(id: String, dir: File): List<HeadShape> {
        val tj = File(dir, "teste.json")
        val done = runCatching { JSONObject(tj.readText()) }.getOrNull()
        fun load(js: JSONObject): List<HeadShape> {
            val a = js.optJSONArray("teste") ?: return emptyList()
            return (0 until a.length()).mapNotNull { i ->
                val o = a.getJSONObject(i)
                val f = File(dir, o.getString("file")).takeIf { it.exists() } ?: return@mapNotNull null
                val c = o.getJSONArray("ritaglio"); val sb = o.getJSONArray("soggetto")
                HeadShape(IntArray(4) { c.getInt(it) }, FloatArray(4) { sb.getDouble(it).toFloat() }, TripoEngine.loadFloats(f))
            }
        }
        if (done != null && done.optBoolean("finito")) return load(done)
        if (!headsOn(id) || !depthEng.hasLandmarks) return emptyList()
        val input = File(dir, "input_0.jpg"); if (!input.exists()) return emptyList()
        withContext(Dispatchers.Main) { step(id, "Teste a parte: cerco i visi nella foto…") }
        val photo = Segmenter.decode(input, 1536)
        val prep = synchronized(Preprocess) {
            val was = Preprocess.enabled
            Preprocess.enabled = false
            try { Segmenter.prepare(photo, 256, 1f / 1.2f, bg = 255) } finally { Preprocess.enabled = was }
        }
        val notes = ArrayList<String>()
        if (!prep.segmented) { tj.writeText(JSONObject().put("finito", true).put("note", "scontorno non riuscito").toString()); return emptyList() }
        val lm = Landmarks(ctx, depthEng.faceTask, depthEng.handTask)
        val det: (Bitmap) -> List<FloatArray> = { lm.faces(it, 6) }
        val faces = HeadGraft.find(det, photo)
        val side = maxOf(prep.cw, prep.ch).toFloat()
        // un ritratto (viso già grande nella foto) TripoSG lo vede bene: solo i visi piccoli, al massimo MAX_HEADS
        val small = faces.filter { it.size < HeadGraft.MAX_FACE * side && it.size > HeadGraft.MIN_FACE * side }
            .sortedByDescending { it.size }.take(HeadGraft.MAX_HEADS)
        notes.add("visi trovati: ${faces.size}, piccoli da generare a parte: ${small.size}")
        val boxes = small.mapNotNull { f -> HeadGraft.points(det, photo, f)?.let { HeadGraft.headBox(it, photo.width, photo.height) } }
        if (boxes.isEmpty()) { tj.writeText(JSONObject().put("finito", true).put("note", notes.joinToString("; ")).toString()); return emptyList() }
        // impostazioni della forma di gruppo (le stesse per ogni testa)
        val meta = runCatching { JSONObject(File(dir, "latent.json").readText()) }.getOrNull()
        val steps = meta?.optInt("steps", sgSteps) ?: sgSteps
        val prec = meta?.optString("prec", sgPrec) ?: sgPrec
        val tokens = meta?.optInt("tokens", sgTokens) ?: sgTokens
        val cfg = meta?.optDouble("cfg", sgCfgFrac.toDouble())?.toFloat() ?: sgCfgFrac
        val seed = meta?.optLong("seed", 1234L) ?: 1234L
        val arr = (done?.optJSONArray("teste")) ?: JSONArray()
        val grp = JSONArray(listOf(prep.x0, prep.x0 + prep.cw, prep.y0, prep.y0 + prep.ch))
        val fg = prep.fg
        for ((h, box) in boxes.withIndex()) {
            Stop.check()
            val file = "testa_$h.bin"
            if (File(dir, file).exists() && (0 until arr.length()).any { arr.getJSONObject(it).optString("file") == file }) continue
            val x0 = box[0].coerceIn(0, fg.width - 1); val y0 = box[1].coerceIn(0, fg.height - 1)
            val x1 = box[2].coerceIn(x0 + 1, fg.width); val y1 = box[3].coerceIn(y0 + 1, fg.height)
            val crop = Bitmap.createBitmap(fg, x0, y0, x1 - x0, y1 - y0)
            val hp = synchronized(Preprocess) {
                val was = Preprocess.enabled
                Preprocess.enabled = false
                try { Segmenter.fromForeground(crop, 256, 1f / 1.2f, 255) } finally { Preprocess.enabled = was }
            }
            if (!hp.segmented) { notes.add("testa ${h + 1}: ritaglio vuoto"); continue }
            runCatching { File(dir, "diagnosi").mkdirs(); File(dir, "diagnosi/testa_${h + 1}.png").outputStream().use { hp.preview.compress(Bitmap.CompressFormat.PNG, 100, it) } }
            withContext(Dispatchers.Main) { step(id, "Teste a parte: testa ${h + 1} di ${boxes.size} · lettura dell'immagine…") }
            val cond = sg.encode(sg.pixels(hp.input, 256))
            images.reset(); System.gc()
            val (tier, needMb) = sgPickTier(prec)
            awaitMemory(needMb, "", show = { msg -> viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = msg), false) } } })
            runCatching { sgLoadingMark.writeText(tier.name + "\n" + id) }
            val tPass = System.currentTimeMillis()
            val lat = try {
                sg.sample(cond, tokens, steps, seed + h + 1, tier, cfg) { i, tot ->
                    Stop.check()
                    pauseWhileLowMemory { msg -> viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = "Teste a parte: testa ${h + 1} · $msg"), false) } } }
                    val per = (System.currentTimeMillis() - tPass) / 1000 / i.coerceAtLeast(1)
                    viewModelScope.launch(Dispatchers.Main) {
                        jobs[id]?.let { update(it.copy(step = "Teste a parte: testa ${h + 1} di ${boxes.size} · passo $i di $tot · mancano ~${fmtTime(((tot - i) * per).toInt())}"), true) }
                        progress[id] = i.toFloat() / tot
                    }
                }
            } finally { sgLoadingMark.delete() }
            TripoEngine.saveFloats(File(dir, file), lat)
            arr.put(JSONObject().put("file", file).put("ritaglio", JSONArray(listOf(x0, y0, x1, y1)))
                .put("soggetto", JSONArray(listOf(x0 + hp.x0, x0 + hp.x0 + hp.cw, y0 + hp.y0, y0 + hp.y0 + hp.ch))))
            tj.writeText(JSONObject().put("teste", arr).put("gruppo", grp).put("note", notes.joinToString("; ")).toString())
        }
        tj.writeText(JSONObject().put("teste", arr).put("gruppo", grp).put("finito", true).put("note", notes.joinToString("; ")).toString())
        return load(JSONObject(tj.readText()))
    }

    /** Posa di ogni testa nella forma di gruppo (dalla foto e dal davanti delle forme), su disco in innesto.bin. */
    private suspend fun sgPlaceHeads(id: String, dir: File, q: TripoSgEngine.Query, grid: FloatArray, n: Int, heads: List<HeadShape>): Boolean {
        val b = sg.bounds
        val ga = runCatching { JSONObject(File(dir, "teste.json").readText()).getJSONArray("gruppo") }.getOrNull()
        val box = ga?.let { a -> FloatArray(4) { a.getDouble(it).toFloat() } }
            ?: run {
                val photo = Segmenter.decode(File(dir, "input_0.jpg"), 1536)
                val prep = synchronized(Preprocess) {
                    val was = Preprocess.enabled
                    Preprocess.enabled = false
                    try { Segmenter.prepare(photo, 256, 1f / 1.2f, bg = 255) } finally { Preprocess.enabled = was }
                }
                if (!prep.segmented) return false
                floatArrayOf(prep.x0.toFloat(), (prep.x0 + prep.cw).toFloat(), prep.y0.toFloat(), (prep.y0 + prep.ch).toFloat())
            }
        val gMap = HeadGraft.pixelMap(grid, n, b, box[0], box[1], box[2], box[3]) ?: return false
        // superficie del gruppo per la rifinitura della posa (ICP con scala e spostamento)
        val gs = Parts.surfacePoints(grid, n, 0f, b, 120_000)
        val out = ArrayList<Float>()
        val notes = ArrayList<String>()
        for ((h, hs) in heads.withIndex()) {
            Stop.check()
            withContext(Dispatchers.Main) { step(id, "Teste a parte: metto la testa ${h + 1} di ${heads.size} nella forma…") }
            val nh = HEAD_RES
            val hg = sg.Query(sg.memory(hs.latent)).use { hq -> sg.grid(hq, nh) { _, f -> Stop.check(); viewModelScope.launch(Dispatchers.Main) { progress[id] = f } } }
            val pl0 = HeadGraft.place(grid, n, gMap, hg, nh, b, hs.crop, hs.subject[0], hs.subject[1], hs.subject[2], hs.subject[3])
            if (pl0 == null) { notes.add("testa ${h + 1}: posa non trovata"); continue }
            val pl = runCatching { HeadGraft.refine(pl0, Parts.surfacePoints(hg, nh, 0f, b, 30_000), gs, 2f * b / (n - 1)) }.getOrDefault(pl0)
            notes.add("testa ${h + 1}: posa dalla foto scala ${"%.3f".format(pl0.k)} → rifinita ${"%.3f".format(pl.k)}")
            notes.add("testa ${h + 1}: scala ${"%.3f".format(pl.k)}, posizione ${"%.3f".format(pl.tx)} ${"%.3f".format(pl.ty)} ${"%.3f".format(pl.tz)}")
            // la griglia della testa, col velo allargato, è quella che si innesta (su disco: serve anche alla ripresa)
            HeadGraft.widenVeil(hg, nh)
            TripoEngine.saveFloats(File(dir, "testa_${h}_griglia.bin"), hg)
            out.add(h.toFloat()); out.addAll(pl.toFloats().toList())
        }
        runCatching { File(dir, "teste.txt").writeText(notes.joinToString("\n")) }
        if (out.isEmpty()) { File(dir, "innesto.bin").delete(); return false }
        TripoEngine.saveFloats(File(dir, "innesto.bin"), out.toFloatArray())
        return true
    }

    /** Apre le teste innestate (innesto.bin + teste.json) per il tempo di [block]; lista vuota se non ce ne sono. */
    private suspend fun <T> withGraft(dir: File, block: suspend (List<Pair<HeadGraft.Placement, (FloatArray) -> FloatArray>>) -> T): T {
        val inn = File(dir, "innesto.bin").takeIf { it.exists() && headsOn(dir.name) } ?: return block(emptyList())
        val a = TripoEngine.loadFloats(inn)
        val per = 1 + HeadGraft.Placement.SIZE
        val parts = ArrayList<Pair<HeadGraft.Placement, (FloatArray) -> FloatArray>>()
        var o = 0
        while (o + per <= a.size) {
            val h = a[o].toInt()
            val pl = HeadGraft.Placement.of(a.copyOfRange(o + 1, o + per))
            o += per
            val f = File(dir, "testa_${h}_griglia.bin").takeIf { it.exists() } ?: continue
            val g = TripoEngine.loadFloats(f)
            val nh = Math.cbrt(g.size.toDouble()).roundToInt()
            if (nh * nh * nh != g.size) continue
            parts.add(pl to HeadGraft.sampler(g, nh, sg.bounds))
        }
        return block(parts)
    }

    /** Nota del modello sulle teste generate a parte (foto di gruppo). */
    private fun headsNote(dir: File): String? = runCatching {
        if (!File(dir, "innesto.bin").exists() || !headsOn(dir.name)) return null
        val a = TripoEngine.loadFloats(File(dir, "innesto.bin"))
        val k = a.size / (1 + HeadGraft.Placement.SIZE)
        if (k == 0) null else "Foto di gruppo: ${if (k == 1) "1 testa generata" else "$k teste generate"} a parte dal ritaglio a piena risoluzione " +
            "e rimess${if (k == 1) "a" else "e"} nella forma (viso più fedele; si spegne in Nuovo → «Testa a parte»)."
    }.getOrNull()

    /**
     * Le forme finite di «Forme da provare»: latenti e voti nella cartella del lavoro (tentativi.json + tentativo_N.bin), così se
     * Android chiude l'app si riparte dalla prima che manca. [asked] = quante ne vuole adesso l'utente; un lavoro già cominciato
     * tiene il numero con cui è partito.
     */
    private class Tries(private val dir: File, asked: Int) {
        private val f = File(dir, "tentativi.json")
        private val js = runCatching { JSONObject(f.readText()) }.getOrNull()?.takeIf { o ->
            val l = o.optJSONArray("fatti") ?: return@takeIf false
            (0 until l.length()).all { File(dir, "tentativo_${it + 1}.bin").exists() }
        } ?: JSONObject().put("voluti", asked.coerceIn(1, 4)).put("fatti", JSONArray())
        private val list = js.getJSONArray("fatti")
        val want = js.optInt("voluti", 1)
        val done get() = list.length()
        /** La migliore finora: senza voto conta meno di qualsiasi voto, a parità vince la prima. */
        private val best get() = (0 until done).maxByOrNull { list.getJSONObject(it).optDouble("voto", -1.0) } ?: 0
        val bestSeed: Long get() = if (done == 0) 0L else list.getJSONObject(best).getLong("seme")

        fun add(lat: FloatArray, seed: Long, vote: Float?) {
            TripoEngine.saveFloats(File(dir, "tentativo_${done + 1}.bin"), lat)
            list.put(JSONObject().put("seme", seed).put("voto", vote?.toDouble() ?: -1.0))
            js.put("scelta", best + 1)
            val t = File(dir, "tentativi.json.tmp"); t.writeText(js.toString()); t.renameTo(f)
        }

        /** La forma scelta, se ci sono tutte; null = ne mancano ancora. */
        fun pick(): FloatArray? = if (want <= 1 || done < want) null else TripoEngine.loadFloats(File(dir, "tentativo_${best + 1}.bin"))

        /** Finito: restano solo i voti, per la nota e il rapporto. */
        fun clean() { for (k in 1..4) File(dir, "tentativo_$k.bin").delete() }
    }

    /**
     * Voto di una forma appena generata (0..1): si estrae una mesh alla buona (161³), si allinea alla foto come farà il modello
     * finito e si misurano sagoma, forma e dettaglio. null = non riuscito (foto non allineata, memoria): la forma resta in gara
     * ma vince solo se nessuna ha un voto.
     */
    private fun sgVote(id: String, dir: File, lat: FloatArray): Float? = try {
        val n = 161; val r = sg.bounds
        val show: (String, Float) -> Unit = { _, f -> Stop.check(); viewModelScope.launch(Dispatchers.Main) { progress[id] = f.coerceIn(0f, 1f) } }
        val res = sg.Query(sg.memory(lat)).use { q ->
            val g = sg.grid(q, n) { s, f -> show(s, f) }
            var solid: ((FloatArray) -> BooleanArray)? = null; var add: ((FloatArray) -> FloatArray)? = null
            if (solidShells) runCatching {
                val rep = Shells.repair(g, n, 0f, r, Up.PZ) { q.values(it) }
                solid = rep.solid?.let { Shells.inSolid(it, n, r) }; add = rep.added(n, r)
            }
            Printable.build(g, n, 0f, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null, progress = { s, f -> show(s, f) },
                densityFn = { p -> val v = q.values(p); add?.invoke(p)?.let { a -> for (i in v.indices) v[i] += a[i] }; v }, solidFn = solid)
        }
        val pc = photoColorizer(dir, n, true)
        if (pc == null) null else {
            pc.prime(res.world, FloatArray(res.world.size) { 0.5f })
            val nm = runCatching { photoNormals(dir, pc, JSONObject(), ArrayList()) { } }.getOrNull()
            if (nm != null) pc.refineMain(res.world, it.nik.foto3d.mesh.Sculpt.vertexNormals(Mesh(res.world, res.mesh.idx)), nm)
            val seen = pc.measure(res.world, res.mesh.idx, nm)
            // la foto non vede dietro: una forma con un secondo viso sulla nuca perde punti
            val nape = if (cleanNape && napeOf(pc, res.world, res.mesh.idx)?.pos != null) Nape.PENALTY else 0f
            seen.firstOrNull()?.let { m -> Fidelity.of(m.iou, seen.drop(1).map { it.iou }, m.shape, m.detail).value - nape }
        }
    } catch (e: Throwable) {
        if (e is kotlinx.coroutines.CancellationException || e is Stop.Stopped) throw e
        null
    }

    /** Nota del modello sulle forme provate per intero (da tentativi.json). */
    private fun triesNote(dir: File): String? = runCatching {
        val js = JSONObject(File(dir, "tentativi.json").readText()); val l = js.getJSONArray("fatti")
        if (l.length() < 2) null else "Forme provate: ${l.length()}. Quanto somigliano alla foto: " +
            (0 until l.length()).joinToString(" · ") { k -> val v = l.getJSONObject(k).optDouble("voto", -1.0); "${k + 1}: " + if (v < 0) "?" else "${(v * 100).roundToInt()}" } +
            " → tenuta la ${js.optInt("scelta", 1)}."
    }.getOrNull()

    /** Nota del modello sulle varianti provate (da varianti.json, scritto durante la forma). */
    private fun variantNote(dir: File): String? = runCatching {
        val v = JSONObject(File(dir, "varianti.json").readText())
        val sc = v.getJSONArray("sagoma")
        val list = (0 until sc.length()).joinToString(" · ") { "${it + 1}: ${(sc.getDouble(it) * 100).roundToInt()}%" }
        "Varianti provate: ${v.getInt("provate")} (primi ${v.getInt("passi_prova")} passi ciascuna). Sagoma uguale alla foto: $list → " +
            "tenuta la ${v.getInt("scelta")}."
    }.getOrNull()

    private fun runPhone(id: String, res: Int? = null, allowParts: Boolean = true) {
        work(id, Dispatchers.Default, heavy = true) {
            val t0 = System.currentTimeMillis()
            try {
                val dir = store.dir(id)
                // ripresa di un lavoro interrotto: i codici (analisi della foto) e la griglia salvati valgono ancora
                val codesOk = File(dir, "codes.json").exists() && File(dir, "codes.bin").exists()
                val gridOk = codesOk && File(dir, "grid.json").exists() && File(dir, "grid.bin").exists()
                val codes = if (codesOk) {
                    withContext(Dispatchers.Main) { step(id, "Ripresa: analisi della foto già fatta…") }
                    val shape = JSONArray(File(dir, "codes.json").readText()).let { a -> LongArray(a.length()) { a.getLong(it) } }
                    TripoEngine.Codes(TripoEngine.loadFloats(File(dir, "codes.bin")), shape)
                } else {
                    withContext(Dispatchers.Main) { step(id, "Scontorno del soggetto…") }
                    val photo = Segmenter.decode(File(dir, "input_0.jpg"), 1536)
                    val prep = Segmenter.prepare(photo, engine.imageSize, engine.fgRatio)
                    File(dir, "prep.png").outputStream().use { prep.preview.compress(Bitmap.CompressFormat.PNG, 100, it) }
                    Segmenter.saveDiagnostics(File(dir, "diagnosi"), "ingresso_TripoSR", photo, prep)

                    withContext(Dispatchers.Main) {
                        jobs[id]?.let { update(it.copy(segmented = prep.segmented)) }
                        step(id, "Analisi dell'immagine (IA)…")
                    }
                    // si aspetta la memoria al massimo un minuto, poi si prova lo stesso
                    awaitMemory(TripoEngine.NEED_MB, "", giveUpSec = 60) { msg -> viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = msg), false) } } }
                    engine.encode(prep.input).also { c ->
                        TripoEngine.saveFloats(File(dir, "codes.bin"), c.data)
                        File(dir, "codes.json").writeText(JSONArray(c.shape.toList()).toString())
                    }
                }

                val (grid, n) = if (gridOk) {
                    withContext(Dispatchers.Main) { step(id, "Ripresa: volume già calcolato…") }
                    TripoEngine.loadFloats(File(dir, "grid.bin")) to JSONObject(File(dir, "grid.json").readText()).getInt("n")
                } else {
                    val n0 = res ?: resolution
                    withContext(Dispatchers.Main) { step(id, "Calcolo del volume (${n0}³)…") }
                    val g = engine.densityGrid(codes, n0) { prog(id, it) }
                    TripoEngine.saveFloats(File(dir, "grid.bin"), g)
                    File(dir, "grid.json").writeText(JSONObject().put("n", n0).toString())
                    g to n0
                }

                finishPhone(id, codes, grid, n, ((System.currentTimeMillis() - t0) / 1000).toInt())
                // testa e mani a parte subito dopo, se scelto «automatico»
                if (allowParts && autoParts) withContext(Dispatchers.Main) { refineParts(id, head = true, hands = true, auto = true) }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) { fail(id, e) }
            }
        }
    }

    var photoColors by mutableStateOf(prefs.getBoolean("photoColors", true))
        private set
    fun updatePhotoColors(on: Boolean) { photoColors = on; prefs.edit().putBoolean("photoColors", on).apply() }
    var fitSilhouette by mutableStateOf(prefs.getBoolean("fitSil", true))
        private set
    fun updateFitSilhouette(on: Boolean) { fitSilhouette = on; prefs.edit().putBoolean("fitSil", on).apply() }

    /** Finitura «Bianco (per la stampa)»: anteprima, OBJ, PLY e GLB tutti bianchi. I colori restano nel modello salvato:
     *  si torna ai colori quando si vuole, senza rigenerare. STL e 3MF non hanno mai colori. */
    var whiteFinish by mutableStateOf(prefs.getBoolean("whiteFinish", false))
        private set
    fun updateWhiteFinish(on: Boolean) { whiteFinish = on; prefs.edit().putBoolean("whiteFinish", on).apply() }
    fun shown(m: Mesh?): Mesh? = if (m != null && whiteFinish) Mesh(m.pos, m.idx, FloatArray(m.pos.size) { WHITE }) else m

    /** Pre-elaborazione delle foto prima del motore (buchi, bordi, luce, riduzione di qualità). */
    /**
     * «TripoSG originale»: la forma esce dal motore e non si tocca più (niente pre-elaborazione della luce, rifilo
     * della sagoma, profondità, testa, mani, scalpello, dettaglio dalle ombre). Restano colori dalla foto, misura e
     * chiusura per la stampa. Predefinito: su foto vere le passate in più peggioravano la forma del motore.
     */
    /**
     * Rilievo dalle normali (IA): normali della superficie stimate dalla foto da una rete (MoGe-2; Sapiens di riserva,
     * MoGe-2 per gli oggetti), il viso anche da solo ad alta risoluzione; la mesh si scolpisce finché le normali
     * coincidono. Come Unique3D / Hi3DGen / PSHuman. Vale anche con «TripoSG originale»: aggiunge solo il dettaglio fine,
     * senza toccare la forma grande (al banco il rilievo pieno di prima peggiorava le normali su tutti i soggetti, fino a 5 punti).
     */
    var normalRelief by mutableStateOf(prefs.getBoolean("normalRelief", true))
        private set
    fun updateNormalRelief(on: Boolean) { normalRelief = on; prefs.edit().putBoolean("normalRelief", on).apply() }
    /** Forza del rilievo dalle normali (0,3 morbido … 1 pieno). */
    var normalStrength by mutableStateOf(prefs.getFloat("normalStrength", 1f))
        private set
    fun updateNormalStrength(v: Float) { normalStrength = v.coerceIn(0.2f, 1f); prefs.edit().putFloat("normalStrength", normalStrength).apply() }

    /**
     * Mappa delle normali della foto principale (figura intera + ogni viso a parte): serve al rilievo e al voto di
     * fedeltà. Si calcola una volta per lavoro e resta su disco (con «Rielabora» la foto è la stessa). null (con la
     * nota, se il rilievo è acceso) quando mancano le reti.
     */
    private fun photoNormals(dir: File, pc: PhotoColor, report: JSONObject, notes: MutableList<String>, show: (String) -> Unit): NormalMap? {
        val ne = NormalEngine(depthEng.dir)
        if (ne.installed.isEmpty()) {
            if (normalRelief) notes.add("Rilievo dalle normali: in Opzioni tocca «Riscarica / aggiorna gli aiuti» per installare le reti delle normali.")
            return null
        }
        val mi = pc.mainImage() ?: return null
        val bin = File(dir, "normali.bin"); val js = File(dir, "normali.json")
        fun tell(info: JSONObject) {
            val key = info.optString("modello"); val faces = info.optInt("visi")
            report.put("normali", info)
            notes.add("Normali dalla foto con ${NormalEngine.label(key)}" +
                (if (faces > 0) ", $faces vis${if (faces == 1) "o" else "i"} anche da sol${if (faces == 1) "o" else "i"} ad alta risoluzione" else "") + ".")
        }
        // visi nella foto principale (punti di MediaPipe su una copia ridotta), riquadri in pixel della foto grande
        fun findFaces() = runCatching {
            if (!depthEng.hasLandmarks) emptyList() else {
                val big = Bitmap.createBitmap(mi.px, mi.w, mi.h, Bitmap.Config.ARGB_8888)
                val k = minOf(1f, 1600f / maxOf(mi.w, mi.h))
                val small = if (k < 1f) Bitmap.createScaledBitmap(big, (mi.w * k).toInt(), (mi.h * k).toInt(), true) else big
                Landmarks(ctx, depthEng.faceTask, depthEng.handTask).faces(small, 6).map { p ->
                    val b = Landmarks.box(p, 1f)
                    NormalMap.square(floatArrayOf(b[0] / k, b[1] / k, b[2] / k, b[3] / k), 1.6f)
                }.filter { b -> (b[0] + b[2]) / 2 in mi.box[0]..mi.box[2] && (b[1] + b[3]) / 2 in mi.box[1]..mi.box[3] }
            }
        }.getOrDefault(emptyList())
        val want = "${ne.installed.sorted().joinToString("+")}|${mi.w}x${mi.h}|${mi.box.joinToString(",") { it.roundToInt().toString() }}|2"
        runCatching {
            val o = JSONObject(js.readText())
            if (o.optString("chiave") == want) { val m = NormalMap.unpack(TripoEngine.loadFloats(bin)); tell(o.getJSONObject("info")); return m }
        }
        val faces = findFaces()
        val spec = ne.pick(human = faces.isNotEmpty())
        if (spec == null) {
            if (normalRelief) notes.add("Rilievo dalle normali saltato: per gli oggetti serve la rete MoGe-2 (Opzioni → «Riscarica / aggiorna gli aiuti»).")
            return null
        }
        val t0 = System.currentTimeMillis()
        val nm = ne.estimate(spec, mi.px, mi.w, mi.h, mi.box, faces, show)
        val info = JSONObject().put("modello", spec.key).put("visi", faces.size).put("mappa", "${nm.w}×${nm.h}")
            .put("secondi", (System.currentTimeMillis() - t0) / 1000.0).put("licenza", spec.license)
        runCatching { TripoEngine.saveFloats(bin, nm.pack()); js.writeText(JSONObject().put("chiave", want).put("info", info).toString()) }
        tell(info)
        return nm
    }

    var pureTripoSG by mutableStateOf(prefs.getBoolean("pureSG", true))
        private set
    fun updatePureTripoSG(on: Boolean) { pureTripoSG = on; prefs.edit().putBoolean("pureSG", on).apply() }

    /** Ritratti: se TripoSG ha rifatto un viso anche sulla nuca, si toglie (vedi [Nape]). Vale anche con «TripoSG originale». */
    var cleanNape by mutableStateOf(prefs.getBoolean("cleanNape", true))
        private set
    fun updateCleanNape(on: Boolean) { cleanNape = on; prefs.edit().putBoolean("cleanNape", on).apply() }

    /** Controllo della nuca, solo per i ritratti: un viso solo, grande nella foto. null = non è un ritratto, o dietro non c'è nessun viso. */
    private fun napeOf(pc: PhotoColor, w: FloatArray, idx: IntArray): Nape.Result? {
        if (!depthEng.hasLandmarks || (pc.mainFit()?.bestIou ?: 0f) < 0.7f) return null
        val mi = pc.mainImage() ?: return null; val cam = pc.mainCam() ?: return null
        val lm = Landmarks(ctx, depthEng.faceTask, depthEng.handTask); val k = min(1f, 1024f / max(mi.w, mi.h))
        val full = Bitmap.createBitmap(mi.px, mi.w, mi.h, Bitmap.Config.ARGB_8888)
        val small = Bitmap.createScaledBitmap(full, (mi.w * k).roundToInt(), (mi.h * k).roundToInt(), true); if (small !== full) full.recycle()
        val side = max(mi.box[2] - mi.box[0], mi.box[3] - mi.box[1]) * k
        val face = lm.faces(small, 3).filter { p -> val b = Landmarks.box(p, 1f); max(b[2] - b[0], b[3] - b[1]) >= HeadGraft.MAX_FACE * side }.singleOrNull()
        small.recycle(); if (face == null) return null
        val m = Mesh(w, idx); val adj = it.nik.foto3d.mesh.Sculpt.adjacency(m)
        return Nape.clean(cam, w, idx, it.nik.foto3d.mesh.Sculpt.vertexNormals(m), adj.vStart, adj.vNb, FloatArray(face.size) { face[it] / k }) { px, s ->
            Stop.check(); lm.faces(Bitmap.createBitmap(px, s, s, Bitmap.Config.ARGB_8888), 1, Nape.CONFIDENCE).firstOrNull() }
    }

    /**
     * Gusci vuoti (vedi Shells): TripoSG spesso dà una buccia sottile invece di un pieno. Le pareti perse dalla griglia si
     * ritrovano e l'interno si riempie. Vale anche con «TripoSG originale»: la superficie resta quella del motore.
     */
    var solidShells by mutableStateOf(prefs.getBoolean("solidShells", true))
        private set
    fun updateSolidShells(on: Boolean) { solidShells = on; prefs.edit().putBoolean("solidShells", on).apply() }

    /** Foto di sinistra e destra: correggono anche la profondità della forma, non solo i colori (vedi PhotoAlign.depthFromSide). */
    var sideDepth by mutableStateOf(prefs.getBoolean("sideDepth", false))
        private set
    fun updateSideDepth(on: Boolean) { sideDepth = on; prefs.edit().putBoolean("sideDepth", on).apply() }

    var enhanceInput by mutableStateOf(prefs.getBoolean("enhance", true).also { Preprocess.enabled = it })
        private set
    fun updateEnhanceInput(on: Boolean) { enhanceInput = on; Preprocess.enabled = on; prefs.edit().putBoolean("enhance", on).apply() }

    var delightPhotos by mutableStateOf(prefs.getBoolean("delight", true))
        private set
    fun updateDelight(on: Boolean) { delightPhotos = on; prefs.edit().putBoolean("delight", on).apply() }

    /**
     * Colori dalle foto vere: la principale e, se ci sono, le altre foto dello stesso oggetto (lati, retro).
     * null se nessuna foto si riesce ad allineare. Serve sempre (allineamento, sagoma fedele, guida della forma e testa):
     * «Colori dalla foto vera» spento toglie solo i colori, non più anche la forma.
     */
    private fun photoColorizer(dir: File, n: Int, sgMode: Boolean = false, show: ((String, Float) -> Unit)? = null): PhotoColor? {
        val r = if (sgMode) sg.bounds else engine.radius
        val files = (0 until 8).map { File(dir, "input_$it.jpg") }.filter { it.exists() }
        // viste indicate a mano (viste.json, scritto alla creazione del lavoro): indice di input_N → 1 sinistra, 2 destra, 3 dietro
        val tags = runCatching { JSONObject(File(dir, "viste.json").readText()) }.getOrNull()
        fun tagOf(i: Int) = if (i == 0) 0 else tags?.optInt(i.toString(), 0) ?: 0
        val skipped = ArrayList<Int>()
        return try {
            val views = ArrayList<PhotoColor.Photo>()
            for ((k, f) in files.withIndex()) {
                val i = f.name.removePrefix("input_").removeSuffix(".jpg").toIntOrNull() ?: k
                val tag = if (files.size > 1) "Foto ${k + 1} di ${files.size}" else "Foto"
                show?.invoke("$tag: scontorno…", k.toFloat() / files.size)
                // tante foto grandi occupano molta memoria: se il telefono è agli sgoccioli si aspetta qui
                pauseWhileLowMemory { msg -> show?.invoke("$tag: $msg", k.toFloat() / files.size) }
                try {
                    val photo = Segmenter.decode(f, 1536)
                    val prep = Segmenter.prepare(photo, engine.imageSize, engine.fgRatio)
                    // diagnosi di ogni vista (anche di quelle scartate, che restano segnate come tali)
                    Segmenter.saveDiagnostics(File(dir, "diagnosi"), "vista_$i", photo, prep)
                    if (!prep.segmented && i > 0) {
                        File(dir, "diagnosi/vista_${i}_SCARTATA.txt").writeText(
                            "vista non usata per i colori: ${prep.reason.ifEmpty { "scontorno non riuscito" }}\n")
                        tagOf(i).takeIf { it != 0 }?.let { skipped.add(it) }
                        show?.invoke("$tag: scartata (scontorno non riuscito)", (k + 1f) / files.size)
                        continue
                    }
                    show?.invoke("$tag: carico i colori a piena risoluzione…", (k + 0.5f) / files.size)
                    // la principale a piena risoluzione (dettagli del davanti), le altre a 2048: bastano per lati e retro
                    // e 8 foto a 4096 non stanno nella memoria di un telefono
                    val hi = Segmenter.decode(f, if (i == 0) 4096 else 2048)
                    val scale = hi.width.toFloat() / photo.width
                    views.add(PhotoColor.Photo(hi, prep, scale, isMain = i == 0, tag = tagOf(i)))
                    hi.recycle()  // i pixel sono già copiati nella vista
                } catch (e: Throwable) {
                    if (e is kotlinx.coroutines.CancellationException) throw e  // «Ferma»: non va inghiottito
                    if (i > 0) tagOf(i).takeIf { it != 0 }?.let { skipped.add(it) }
                    if (e is OutOfMemoryError) { System.gc(); show?.invoke("$tag: saltata, memoria piena", (k + 1f) / files.size) }
                    runCatching { File(dir, "diagnosi").mkdirs(); File(dir, "diagnosi/vista_${i}_ERRORE.txt").writeText("$e\n") }
                }
            }
            if (views.isEmpty()) null else PhotoColor(views, 2.5f * 2f * r / (n - 1), delightPhotos,
                // TripoSG: la foto principale è sempre «davanti», il motore non stima colori, il retro si riempie dal davanti
                // TripoSG mette l'oggetto nel suo orientamento «naturale» (non quello della foto): si provano tutte
                // le direzioni attorno; niente colori stimati; il retro senza foto si riempie dal davanti
                mainAngles = if (sgMode) (0 until 8).toList() else listOf(0, 4), estimatedBase = !sgMode, fillBack = sgMode,
                skippedTags = skipped)
        } catch (e: Throwable) {
            if (e is kotlinx.coroutines.CancellationException) throw e
            null
        }
    }

    /** Una testa generata da sola da TripoSR ([HeadPatch]): dove va, il suo volume, le celle riempite e i codici per rifinitura e colori. */
    private class SrHead(val place: HeadPatch.Placement, val field: FloatArray, val n: Int, val filled: BooleanArray, val codes: TripoEngine.Codes)

    /** I visi da rifare a parte, nella foto base ([w]×[h]): visti da davanti ([front]: viso e punti) e di profilo ([side]: solo i punti). */
    private class SrFaces(val w: Int, val h: Int, val all: List<Pair<HeadGraft.Face, FloatArray>>, val front: List<Pair<HeadGraft.Face, FloatArray>>,
                          val side: List<FloatArray>, val hair: HeadMold.Mask?, val hands: List<FloatArray>)

    private suspend fun srFaces(id: String, pc: PhotoColor, report: JSONObject): SrFaces? {
        val mf = pc.mainFit() ?: return null
        if (mf.iou < 0.7f) return null
        val ph = mf.photo; val prep = ph.prep
        withContext(Dispatchers.Main) { step(id, "Teste a parte: cerco i visi nella foto…") }
        val hi = Bitmap.createBitmap(ph.px, ph.w, ph.h, Bitmap.Config.ARGB_8888)
        val base = Bitmap.createScaledBitmap(hi, (ph.w / ph.scale).roundToInt(), (ph.h / ph.scale).roundToInt(), true); if (base !== hi) hi.recycle()
        val lm = Landmarks(ctx, depthEng.faceTask, depthEng.handTask)
        val det: (Bitmap) -> List<FloatArray> = { lm.faces(it, 6) }
        val found = HeadGraft.find(det, base); val hands = runCatching { lm.hands(base) }.getOrDefault(emptyList())
        val pts = found.mapNotNull { f -> HeadGraft.points(det, base, f)?.let { f to it } }
        val bw = base.width; val bh = base.height; val side = maxOf(prep.cw, prep.ch).toFloat()
        val small = pts.filter { it.first.size > HeadPatch.MIN_FACE * side && it.first.size < HeadPatch.MAX_FACE * side }.sortedByDescending { it.first.size }.take(HeadGraft.MAX_HEADS)
        // di profilo MediaPipe non vede niente nella foto intera: dove ci sono capelli senza un viso si guarda più da vicino
        var hair: HeadMold.Mask? = null; val prof = ArrayList<FloatArray>()
        if (HairSegmenter.available(ctx)) runCatching {
            withContext(Dispatchers.Main) { step(id, "Teste a parte: cerco le teste di profilo…") }
            val st = max(1, min(bw, bh) / 450); val mw = (bw + st - 1) / st; val mh = (bh + st - 1) / st; val on = BooleanArray(mw * mh)
            val aw = prep.fg.width; val ah = prep.fg.height; val alpha = IntArray(aw * ah).also { prep.fg.getPixels(it, 0, aw, 0, 0, aw, ah) }
            for (f in floatArrayOf(1f, 0.75f)) { val s = (min(bw, bh) * f).toInt(); fun starts(l: Int) = (0 until l - s + s / 2 step max(1, s / 2)).map { min(it, l - s) }.distinct()
                for (y in starts(bh)) for (x in starts(bw)) { Stop.check(); val t = Bitmap.createBitmap(base, x, y, s, s); val m = HairSegmenter.mask(ctx, t); if (t !== base) t.recycle(); if (m == null) continue
                    for (j in 0 until mh) for (i in 0 until mw) { val a = i * st - x; val b = j * st - y; if (a in 0 until s && b in 0 until s && m[b * s + a]) on[j * mw + i] = true } } }
            for (j in 0 until mh) for (i in 0 until mw) if (on[j * mw + i] && (alpha[min(ah - 1, j * st * ah / bh) * aw + min(aw - 1, i * st * aw / bw)] ushr 24) < 128) on[j * mw + i] = false
            val mask = HeadMold.Mask(0f, 0f, st.toFloat(), mw, mh, on); hair = mask
            val looks = HeadMold.looks(mask, pts.map { floatArrayOf(it.first.cx, it.first.cy, it.first.size) }, HeadPatch.MIN_FACE * side)
            val js = JSONArray()
            if (looks.isNotEmpty()) lm.facesMany { one ->
                val px = 512; val crop = Bitmap.createBitmap(px, px, Bitmap.Config.ARGB_8888); val cv = android.graphics.Canvas(crop); val pt = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
                for (l in looks) { val hits = ArrayList<FloatArray>()
                    for (k in l) { Stop.check(); cv.drawColor(android.graphics.Color.WHITE)
                        cv.drawBitmap(base, android.graphics.Matrix().apply { postTranslate(-k.cx, -k.cy); postRotate(-k.deg); postScale(px / k.side, px / k.side); postTranslate(px / 2f, px / 2f) }, pt)
                        one(crop).firstOrNull()?.let { hits.add(k.back(it, px)) } }
                    val p = HeadMold.agree(hits); js.put(JSONObject().put("prove", l.size).put("visi", hits.size).put("trovato", p != null)); if (p != null) prof.add(p) }
                crop.recycle() }
            report.put("profili", js)
        }.onFailure { if (it is kotlinx.coroutines.CancellationException || it is Stop.Stopped) throw it; report.put("errore_profili", it.message ?: "") }
        base.recycle()
        return if (small.isEmpty() && prof.isEmpty()) null else SrFaces(bw, bh, pts, small, prof, hair, hands)
    }

    /** Quanto infittire la griglia perché le teste rifatte abbiano abbastanza celle: la più fitta che serve e che sta in memoria. */
    private fun finerGrid(n: Int, r: Float, pc: PhotoColor, f: SrFaces): Int {
        val mf = pc.mainFit() ?: return n; val prep = mf.photo.prep; val unit = mf.view.unit / (prep.side.toFloat() / prep.size * f.w / prep.fg.width)
        val w = (f.front.map { it.first.size } + f.side.map { p -> 1.2f * kotlin.math.hypot(p[30] - p[456], p[31] - p[457]) }).minOrNull() ?: return n
        val need = 64 * 2 * r / (w * unit)
        val rt = Runtime.getRuntime(); val free = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory())
        return listOf(385, 321, 257).firstOrNull { m -> m > n && (m == 257 || m <= need * 1.25f) && m.toLong() * m * m * (if (m == 257) 22 else 26) < free } ?: n
    }

    /**
     * Teste a parte con TripoSR: ogni viso piccolo si ritaglia con la forma della testa dalla foto a piena risoluzione, il motore la fa
     * da sola e torna al suo posto in [grid] (sul posto). I codici restano su disco: «Applica» non le rigenera.
     */
    private suspend fun srHeads(id: String, dir: File, pc: PhotoColor, sf: SrFaces, grid: FloatArray, n: Int, thr: Float, r: Float, molds: ArrayList<HeadMold.Mold>,
                                notes: ArrayList<String>, report: JSONObject): List<SrHead> {
        val mf = pc.mainFit() ?: return emptyList()
        val ph = mf.photo; val prep = ph.prep; val bw = sf.w; val bh = sf.h; val pts = sf.all; val small = sf.front; val hands = sf.hands
        val lm = Landmarks(ctx, depthEng.faceTask, depthEng.handTask)
        val det: (Bitmap) -> List<FloatArray> = { lm.faces(it, 6) }
        val side = maxOf(prep.cw, prep.ch).toFloat()
        val out = ArrayList<SrHead>(); val js = JSONArray()
        Printable.dropSpecks(grid, n, thr)
        val tpl = headTemplate()
        val aw = prep.fg.width; val ah = prep.fg.height; val alpha = IntArray(aw * ah).also { prep.fg.getPixels(it, 0, aw, 0, 0, aw, ah) }
        fun alphaAt(x: Float, y: Float): Float {   // pixel della foto base; lo scontorno può differire di un pixel
            val fx = (x * aw / bw - 0.5f).coerceIn(0f, aw - 1.001f); val fy = (y * ah / bh - 0.5f).coerceIn(0f, ah - 1.001f); val i = fx.toInt(); val j = fy.toInt(); val tx = fx - i; val ty = fy - j
            fun a(p: Int, q: Int) = (alpha[q * aw + p] ushr 24).toFloat()
            return ((a(i, j) * (1 - tx) + a(i + 1, j) * tx) * (1 - ty) + (a(i, j + 1) * (1 - tx) + a(i + 1, j + 1) * tx) * ty) / 255f
        }
        val body = HeadPatch.Frame(mf.view, prep.toPhotoX(0f) * bw / aw, prep.toPhotoY(0f) * bh / ah, prep.side.toFloat() / prep.size * bw / aw)
        for ((h, fp) in small.withIndex()) runCatching {
            Stop.check()
            val (face, p) = fp
            val tag = if (small.size > 1) "testa ${h + 1} di ${small.size}" else "la testa"
            val o = JSONObject().put("viso", face.size / side.toDouble()); js.put(o)
            val shape = HeadPatch.shape(p, bw, bh, hands, pts.filter { it !== fp }.map { it.second }) ?: return@runCatching
            // riquadro del ritaglio, nella foto
            var x0 = Float.MAX_VALUE; var y0 = Float.MAX_VALUE; var x1 = -1f; var y1 = -1f
            for (y in 0 until bh step 2) for (x in 0 until bw step 2) if (shape.crop(x + 0.5f, y + 0.5f) > -1f) { x0 = min(x0, x.toFloat()); x1 = max(x1, x + 2f); y0 = min(y0, y.toFloat()); y1 = max(y1, y + 2f) }
            if (x1 <= x0 || y1 <= y0) return@runCatching
            val pad = 0.08f * max(x1 - x0, y1 - y0); x0 -= pad; y0 -= pad; x1 += pad; y1 += pad
            val m = min(ph.scale, 1100f / max(x1 - x0, y1 - y0)); val cw = ((x1 - x0) * m).toInt(); val ch = ((y1 - y0) * m).toInt()
            val px = IntArray(cw * ch)
            for (j in 0 until ch) for (i in 0 until cw) {
                val x = x0 + (i + 0.5f) / m; val y = y0 + (j + 0.5f) / m
                if (x < 0f || y < 0f || x >= bw || y >= bh) continue
                val a = alphaAt(x, y) * (shape.crop(x, y) / 2f + 0.5f).coerceIn(0f, 1f); if (a <= 0.004f) continue
                val c = ph.px[(y * ph.scale).toInt().coerceIn(0, ph.h - 1) * ph.w + (x * ph.scale).toInt().coerceIn(0, ph.w - 1)]
                px[j * cw + i] = ((a * 255).roundToInt() shl 24) or (c and 0xFFFFFF)
            }
            val hp = Segmenter.fromForeground(Bitmap.createBitmap(px, cw, ch, Bitmap.Config.ARGB_8888), engine.imageSize, engine.fgRatio)
            if (!hp.segmented) { o.put("esito", "ritaglio vuoto"); return@runCatching }
            runCatching { File(dir, "diagnosi").mkdirs(); File(dir, "diagnosi/testa_SR_${h + 1}.png").outputStream().use { hp.preview.compress(Bitmap.CompressFormat.PNG, 100, it) } }
            // i codici si riusano solo se il viso è lo stesso, al pixel
            val key = "testa_sr_${face.cx.roundToInt()}_${face.cy.roundToInt()}_${face.size.roundToInt()}"
            val fc = File(dir, "$key.bin"); val fj = File(dir, "$key.json")
            val codes = if (fc.exists() && fj.exists()) TripoEngine.Codes(TripoEngine.loadFloats(fc), JSONArray(fj.readText()).let { a -> LongArray(a.length()) { a.getLong(it) } }) else {
                withContext(Dispatchers.Main) { step(id, "Teste a parte: il motore guarda solo $tag…") }
                pauseWhileLowMemory { msg -> viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = msg), false) } } }
                engine.encode(hp.input).also { c -> TripoEngine.saveFloats(fc, c.data); fj.writeText(JSONArray(c.shape.toList()).toString()) }
            }
            withContext(Dispatchers.Main) { step(id, "Teste a parte: volume del${if (small.size > 1) "la $tag" else "la testa"}…") }
            val nh = HeadPatch.GRID; val hg = engine.densityGrid(codes, nh) { prog(id, it) }
            Printable.dropSpecks(hg, nh, thr)
            // come il ritaglio vede la testa: davanti (o dietro, a pari merito vince il davanti)
            val inCrop: (Float, Float) -> Boolean = { u, v -> hp.toPhotoX(u) in 0f..(cw - 1f) && hp.toPhotoY(v) in 0f..(ch - 1f) }
            val cands = PhotoAlign.candidates(hp.size, hp.mask, inCrop, Parts.surfacePoints(hg, nh, thr, r, 60_000), listOf(0, 4), tilt = true)
            val best = cands.maxOfOrNull { it.iou } ?: return@runCatching
            val fit = cands.filter { it.iou >= best - 0.04f }.maxByOrNull { it.view.dx } ?: return@runCatching
            o.put("allineamento", fit.flatIou.toDouble())
            if (fit.flatIou < 0.8f) { o.put("esito", "non combacia"); return@runCatching }
            val head = HeadPatch.Frame(fit.flat, x0 + hp.toPhotoX(0f) / m, y0 + hp.toPhotoY(0f) / m, hp.side.toFloat() / hp.size / m)
            // i lineamenti dove sono nella foto: MediaPipe ritrova i punti del viso sulla testa resa in creta
            val win = HeadPatch.window(p); val cs = 512
            val made = runCatching { det(Bitmap.createBitmap(HeadPatch.clay(head, hg, nh, thr, r, win, cs), cs, cs, Bitmap.Config.ARGB_8888)) }.getOrDefault(emptyList())
                .map { g -> FloatArray(g.size) { i -> val z = win[2] / cs; when (i % 3) { 0 -> win[0] + g[i] * z; 1 -> win[1] + g[i] * z; else -> g[i] * z } } }
                .minByOrNull { g -> kotlin.math.hypot(g[3] - p[3], g[4] - p[4]) }
            val warp = made?.let { HeadPatch.warp(p, it, shape.w) }
            o.put("lineamenti_spostati", warp?.before?.toDouble() ?: JSONObject.NULL).put("viso_ritrovato", made != null)
            // se sulla testa generata MediaPipe non ritrova un viso (pochi pixel, occhiali da sci…) non è meglio di quella di prima
            val pl = if (made == null) null else HeadPatch.place(body, grid, n, head, hg, nh, thr, r, shape, p, warp)
            if (pl == null) {
                o.put("esito", "scartata"); notes.add("Teste a parte: ${if (small.size > 1) "la testa ${h + 1}" else "la testa"} generata da sola non era un viso credibile, tenuta quella di prima.")
                return@runCatching
            }
            val was = hg.copyOf()
            if (tpl != null) {
                val g = made?.takeIf { warp != null } ?: p   // la testa di riempimento segue i lineamenti com'erano, si spostano insieme
                val pp = FloatArray(g.size) { i -> when (i % 3) { 0 -> (g[i] - head.ox) / head.s; 1 -> (g[i] - head.oy) / head.s; else -> g[i] / head.s } }
                o.put("celle_riempite", HeadPatch.fill(tpl, pp, hg, nh, thr, r, fit.flat, hp.mask, inCrop))
            }
            o.put("celle_lato_chiuso", HeadPatch.mend(hg, nh, thr, r, head, shape))
            val filled = BooleanArray(hg.size) { hg[it] != was[it] }
            o.put("esito", "innestata").put("scala", pl.k.toDouble()).put("celle", HeadPatch.apply(grid, n, r, thr, pl, hg, nh))
            out.add(SrHead(pl, hg, nh, filled, codes))
        }.onFailure {
            if (it is kotlinx.coroutines.CancellationException || it is Stop.Stopped) throw it
            notes.add("Teste a parte: testa ${h + 1} saltata (${if (it is OutOfMemoryError) "memoria piena" else it.message}).")
        }
        report.put("teste_a_parte", js)
        // di profilo TripoSR fa la testa a rovescio: la dà lo stampo
        if (tpl != null && sf.side.isNotEmpty()) {
            val ks = HandParts.slope(grid, n, thr, r); val jm = JSONArray()
            for (p in sf.side) runCatching {
                Stop.check(); withContext(Dispatchers.Main) { step(id, "Teste a parte: testa di profilo…") }
                val m = HeadMold.build(tpl, p, body, grid, n, thr, r, sf.hair); val o = JSONObject().put("messa", m != null); jm.put(o)
                if (m != null) { o.put("errore", m.fit.err.toDouble()).put("cranio", m.grown.toDouble()).put("celle", HeadMold.apply(grid, n, r, thr, m, ks)); molds.add(m) }
            }.onFailure { if (it is kotlinx.coroutines.CancellationException || it is Stop.Stopped) throw it; report.put("errore_stampo", it.message ?: "") }
            report.put("teste_di_profilo", jm)
            if (molds.isNotEmpty()) notes.add((if (molds.size == 1) "Una testa di profilo rifatta" else "${molds.size} teste di profilo rifatte") + " con la testa deformabile sui punti del viso: " +
                "di profilo il motore non ci riesce. I capelli sono lisci, ma posizione e misura sono quelle della foto.")
        }
        if (out.isNotEmpty()) notes.add((if (out.size == 1) "La testa era" else "${out.size} teste erano") + " troppo piccol${if (out.size == 1) "a" else "e"} per il motore: " +
            "generat${if (out.size == 1) "a" else "e"} a parte dal ritaglio a piena risoluzione e rimess${if (out.size == 1) "a" else "e"} al suo posto (si spegne in Nuovo → «Testa a parte»).")
        return out
    }

    private suspend fun finishPhone(id: String, codes: TripoEngine.Codes, grid: FloatArray, n: Int, genSeconds: Int?) {
        suspend fun run(finer: Boolean) = finishModel(id, grid, n, engine.threshold, engine.radius,
            base = { pts -> engine.query(codes, pts, wantDensity = false, wantColor = true).second!! },
            dens = { pts -> engine.query(codes, pts, wantDensity = true, wantColor = false).first!! },
            genSeconds = genSeconds, sgMode = false, finer = finer)
        // la griglia infittita per le teste piccole può non stare in memoria: allora si finisce con quella di partenza
        try { run(true) } catch (e: OutOfMemoryError) { if (n >= 257) throw e; System.gc(); run(false) }
    }

    /**
     * Foto col grandangolo (focale equivalente sotto 28 mm: fotocamera frontale, selfie): da vicino la prospettiva
     * ingrandisce il naso e fa rientrare orecchie e fianchi, e il motore ricostruisce proprio quella forma.
     * Solo un avviso nelle note del modello, con il rimedio.
     */
    private fun wideAngleNote(dir: File): String? {
        val wide = ArrayList<String>()
        for (i in 0 until 8) {
            val f = File(dir, "input_$i.jpg").takeIf { it.exists() } ?: continue
            val mm = runCatching {
                android.media.ExifInterface(f.path).getAttributeInt(android.media.ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0)
            }.getOrDefault(0)
            if (mm in 1..27) wide.add("${i + 1} (${mm} mm)")
        }
        if (wide.isEmpty()) return null
        return "Foto col grandangolo: ${wide.joinToString()}. Da vicino deforma le proporzioni (sul viso: naso più grande, " +
            "orecchie e guance che rientrano). Per teste e persone: fotocamera posteriore, zoom 2× e almeno 1 m di distanza."
    }

    /** Colori neutri per i motori senza colori (TripoSG): poi li sostituiscono le foto. */
    private val neutral: (FloatArray) -> FloatArray = { pts -> FloatArray(pts.size) { 0.75f } }

    /** Dal volume al modello stampabile, uguale per i motori del telefono (stesso sistema di riferimento). */
    private suspend fun finishModel(
        id: String, grid0: FloatArray, n0: Int, thr: Float, r: Float,
        base: ((FloatArray) -> FloatArray)?, dens: (FloatArray) -> FloatArray, genSeconds: Int?, sgMode: Boolean,
        finer: Boolean = true,
    ) {
        val j = jobs[id] ?: return
        val p = j.params
        var n = n0   // le teste a parte possono infittire la griglia
        var baseOf = base ?: neutral
        // con più foto questa parte dura: ogni passaggio si vede (testo e percentuale), non resta ferma su «Superficie»
        val showP: (String, Float) -> Unit = { s, f ->
            Stop.check()
            viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { if (it.step != s) update(it.copy(step = s), false) }; progress[id] = f.coerceIn(0f, 1f) }
        }
        val pc = photoColorizer(store.dir(id), n, sgMode, showP)
        val pure = sgMode && pureTripoSG
        var grid = grid0
        val notesExtra = ArrayList<String>()
        val report = JSONObject().put("motore", if (sgMode) "TripoSG" else "TripoSR").put("griglia", n)
        // il campo del motore e la parte riempita, che i passaggi sotto possono spostare insieme al volume
        var densFn = dens
        var solidFn: ((FloatArray) -> BooleanArray)? = null
        fun roomFor(bytesPerCell: Float): Boolean {
            val rt = Runtime.getRuntime()
            return rt.maxMemory() - (rt.totalMemory() - rt.freeMemory()) > grid.size * bytesPerCell
        }
        if (sgMode && solidShells) runCatching {
            // grid0 si salva per «Rielabora»: si ripara una copia
            if (!roomFor(7f)) { notesExtra.add("Controllo dei gusci vuoti saltato: memoria insufficiente a ${n}³ (prova una griglia più bassa)."); return@runCatching }
            showP("Controllo se la forma è un guscio vuoto…", 0f)
            val g = grid0.copyOf()
            val rep = Shells.repair(g, n, thr, r, p.up, dens)
            report.put("gusci", JSONObject().put("pareti_ritrovate", rep.rescued).put("punti_chiesti", rep.asked)
                .put("celle_riempite", rep.filled).put("quota_riempita", rep.share.toDouble()).put("nodi_lamiera", rep.sheet?.nodes ?: 0)
                .put("nodi_deboli", rep.weak?.nodes ?: 0))
            if (rep.rescued == 0 && rep.filled == 0 && rep.sheet == null && rep.weak == null) return@runCatching
            grid = g
            solidFn = rep.solid?.let { Shells.inSolid(it, n, r) }
            rep.added(n, r)?.let { add -> densFn = { pts -> val d = dens(pts); val a = add(pts); for (q in d.indices) d[q] += a[q]; d } }
            if (rep.share < 0.02f && (rep.sheet?.nodes ?: 0) > n * n / 8) notesExtra.add("Lamiere sottili (carrozzeria, vestito, foglie…): portate ad almeno due celle della griglia, " +
                "così non si sbriciolano e si stampano." + (if ((rep.weak?.nodes ?: 0) > 500) " Chiusi anche i tratti dove il motore era incerto." else ""))
            if (rep.share >= 0.02f) notesExtra.add("Il motore aveva fatto un guscio vuoto: l'interno ora è pieno (+${(rep.share * 100).roundToInt()}% di materiale), " +
                "così le pareti sottili non si perdono e il pezzo si stampa.")
        }.onFailure { if (it is kotlinx.coroutines.CancellationException) throw it; report.put("errore_gusci", it.message ?: "") }
        wideAngleNote(store.dir(id))?.let { notesExtra.add(it) }
        variantNote(store.dir(id))?.let { notesExtra.add(it) }
        triesNote(store.dir(id))?.let { notesExtra.add(it) }
        if (sgMode) headsNote(store.dir(id))?.let { notesExtra.add(0, it) }
        if (pc != null) runCatching {
            // allineamento sull'oggetto intero, poi (se scelto) il volume si rifila sulla sagoma delle foto
            showP("Allineo le foto al modello: punti della superficie…", 0f)
            val sp = Parts.surfacePoints(grid, n, thr, r, 60_000)
            if (base != null) showP("Allineo le foto al modello: colori stimati…", 0.05f)
            val sb = baseOf(sp)
            pc.prime(sp, sb) { done, tot ->
                if (done < tot) showP("Allineo le foto al modello: foto ${done + 1} di $tot (cerco da che lato è stata scattata)…",
                    0.1f + 0.9f * done / tot)
            }
            if (pc.photoCount > 1) notesExtra.add("Foto allineate al modello: ${pc.fittedCount} di ${pc.photoCount}" +
                (if (pc.fittedCount < pc.photoCount) " (le altre non combaciano con la sagoma e sono state ignorate)." else "."))
            pc.unusedTags().takeIf { it.isNotEmpty() }?.let { un ->
                val nm = mapOf(1 to "sinistra", 2 to "destra", 3 to "dietro")
                notesExtra.add("Vista " + un.joinToString(", ") { nm[it] ?: "?" } + " non usata: la sagoma non combacia con quella della foto " +
                    "principale (posa diversa, soggetto tagliato, foto troppo da vicino o scontorno non riuscito). Il modello è stato fatto senza.")
            }
            // foto di sinistra o destra: dicono quanto è profondo il soggetto (da una foto sola il motore se lo inventa)
            if (sgMode && sideDepth) {
                showP("Misuro la profondità dalle foto di lato…", 0f)
                val mf = pc.mainFit()
                val dp = if (mf != null && mf.iou >= 0.7f) pc.depthFromSides(sp) else null
                val src = if (dp != null && mf != null) PhotoAlign.stretch(sp, r, mf.view.dx, mf.view.dy, dp.scale) else null
                if (dp != null && src != null) {
                    if (!roomFor(5f)) notesExtra.add("Profondità dalle foto di lato saltata: memoria insufficiente a ${n}³.")
                    else {
                        grid = PhotoAlign.resample(grid, n, r, src)
                        val inner = densFn; densFn = { pts -> inner(src(pts)) }
                        solidFn = solidFn?.let { f -> { pts -> f(src(pts)) } }
                        val sp2 = Parts.surfacePoints(grid, n, thr, r, 60_000)
                        pc.prime(sp2, baseOf(sp2))
                        notesExtra.add("Profondità corretta con la foto di lato: ×${String.format(java.util.Locale.ITALIAN, "%.2f", dp.scale)} " +
                            "(la sagoma di lato ora combacia al ${(dp.after * 100).roundToInt()}%, prima ${(dp.before * 100).roundToInt()}%).")
                        report.put("profondita_da_lato", JSONObject().put("scala", dp.scale.toDouble()).put("prima", dp.before.toDouble()).put("dopo", dp.after.toDouble()))
                    }
                }
            }
            if (fitSilhouette && !pure) {
                showP("Rifilo la sagoma sulle foto…", 0f)
                val g2 = grid.copyOf()
                val rem = pc.carve(g2, n, thr, r, 6, if (sgMode) 0.85f else 0f)
                val tot = grid.count { it > thr }
                // se toglierebbe troppo, l'allineamento è sbagliato: meglio non toccare
                if (rem in 1 until (tot * 0.25f).toInt()) {
                    grid = g2
                    notesExtra.add("Sagoma rifilata sulle foto: tolto il ${(rem * 100f / tot).roundToInt()}% di volume in eccesso ai contorni.")
                }
            }
        }
        // il soggetto tagliato dal bordo è la causa più comune dei lati piatti: si dice, con il rimedio
        pc?.mainFit()?.photo?.prep?.let { q ->
            val cut = listOfNotNull("sopra".takeIf { q.y0 <= 2 }, "a sinistra".takeIf { q.x0 <= 2 }, "a destra".takeIf { q.x0 + q.cw >= q.fg.width - 2 })
            if (cut.isNotEmpty()) notesExtra.add("Il bordo della foto taglia il soggetto ${cut.joinToString(" e ")}: lì il motore non vede altro e chiude la forma " +
                "in piano. Per una figura intera serve una foto con un po' di spazio attorno.")
        }
        // visi piccoli con TripoSR: escono piatti, si rifanno da soli
        var grafted: List<SrHead> = emptyList()
        if (!sgMode && headsOn(id) && pc != null && depthEng.hasLandmarks) runCatching {
            if (!roomFor(14f)) { notesExtra.add("Teste a parte saltate: memoria insufficiente a ${n}³ (prova una griglia più bassa)."); return@runCatching }
            val sf = srFaces(id, pc, report) ?: return@runCatching
            val m = if (finer) finerGrid(n, r, pc, sf) else n
            if (m > n) { showP("Teste a parte: griglia più fitta (${m}³)…", 0f); grid = HeadPatch.regrid(grid, n, m); report.put("griglia_teste", m); n = m }
            else if (grid === grid0) grid = grid0.copyOf()
            val molds = ArrayList<HeadMold.Mold>()
            grafted = srHeads(id, store.dir(id), pc, sf, grid, n, thr, r, molds, notesExtra, report)
            if (grafted.isNotEmpty() || molds.isNotEmpty()) {
                pc.straighten()
                val inner = densFn; val whole = grid; val heads = grafted; val nn = n
                densFn = { pts ->
                    var o = inner(pts)
                    for (md in molds) o = HeadMold.values(pts, o, whole, nn, r, md)
                    for (hd in heads) o = HeadPatch.values(pts, o, whole, nn, r, hd.place) { p ->
                        val d = engine.query(hd.codes, p, wantDensity = true, wantColor = false).first!!; val c = FloatArray(3)
                        for (q in d.indices) { p.copyInto(c, 0, q * 3, q * 3 + 3); if (HeadPatch.filledNear(hd.filled, hd.n, r, c[0], c[1], c[2])) d[q] = HeadPatch.sample(hd.field, hd.n, r, c) }
                        d
                    }
                    o
                }
                val col = baseOf
                baseOf = { pts ->
                    val o = col(pts)
                    for (hd in heads) { val (idx, hp) = HeadPatch.into(pts, hd.place) { _, w -> w > 0.5f }
                        if (idx.isNotEmpty()) { val v = engine.query(hd.codes, hp, wantDensity = false, wantColor = true).second!!; for ((c, q) in idx.withIndex()) v.copyInto(o, q * 3, c * 3, c * 3 + 3) } }
                    o
                }
            }
        }.onFailure {
            if (it is kotlinx.coroutines.CancellationException || it is Stop.Stopped) throw it
            notesExtra.add("Teste a parte non riuscite: ${it.message}"); report.put("errore_teste", it.message ?: "")
        }
        // guida della forma: davanti dalla profondità della foto (viso e mani più fini), retro dalla libreria o
        // dalle altre foto, mani ricostruite dai punti. Tutto finisce anche nel rapporto di prova.
        report.put("foto", (pc?.allFits()?.size ?: 0))
        if (sgMode) runCatching { report.put("tentativi", JSONObject(File(store.dir(id), "tentativi.json").readText())) }
        if (sgMode) runCatching { report.put("varianti", JSONObject(File(store.dir(id), "varianti.json").readText())) }
        val tGuide = System.currentTimeMillis()
        if (pure) notesExtra.add(0, "TripoSG originale: forma del motore lasciata com'è (niente guida, testa, scalpello, rifilo). " +
            "Le passate in più si riaccendono da Opzioni → «TripoSG originale».")
        if (!pure && pc != null && (guideDepth || guideLib || guideHandParts || guideHead)) runCatching {
            val fits = pc.allFits()
            val mf = fits.firstOrNull { it.photo.isMain } ?: return@runCatching
            report.put("allineamento_foto", mf.iou.toDouble())
            if (mf.iou < 0.7f) { notesExtra.add("Guida della forma saltata: la foto non combacia abbastanza col modello."); return@runCatching }
            val show: (String) -> Unit = { s -> Stop.check(); viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = s), false) } } }
            val lib = if (guideLib) runCatching { show("Cerco in libreria un modello per il retro…"); libGuideFor(mf.photo.prep.fg, report,
                fits.drop(1).filter { it.iou >= 0.7f }.take(2).map { it.photo.prep.fg }) }.getOrNull() else null
            val lm = if (depthEng.hasLandmarks) Landmarks(ctx, depthEng.faceTask, depthEng.handTask) else null
            // la guida cambia il volume: si lavora su una copia (l'originale si salva dopo, in «Rielabora»)
            if (grid === grid0) {
                val rt = Runtime.getRuntime()
                val free = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory())
                if (free < grid0.size * 4L * 13 / 10) {
                    notesExtra.add("Guida della forma saltata: memoria insufficiente per una copia del volume a ${n}³ (prova una griglia più bassa).")
                    return@runCatching
                }
                grid = grid0.copyOf()
            }
            val out = GuideRunner.run(grid, n, thr, r, fits, depthEng.takeIf { it.ready }, lm,
                GuideRunner.Opts(guideDepth, guideFace, guideHands, guideStrength, head = guideHead), lib, show)
            notesExtra.addAll(out.notes)
            report.put("guida", JSONObject(out.stats.mapValues { (_, v) -> if (v is Map<*, *>) JSONObject(v) else v }))
            out.source?.let { src ->
                val inner = densFn; densFn = { pts -> inner(src(pts)) }
                solidFn = solidFn?.let { f -> { pts -> f(src(pts)) } }
            }
            if (out.faces.size >= 2 && grafted.isEmpty()) notesExtra.add(0, "Nella foto ci sono ${out.faces.size} persone: il motore vede tutta la scena in ${if (sgMode) 224 else 512} px, " +
                "quindi ogni viso ha poche decine di pixel. Per volti definiti: Immagini → «Leva lo sfondo» → scegli una persona → 3D.")
            // testa completa dai punti del viso: riempie nuca, lati e la cima che la foto non vede (solo aggiunge)
            val tpl = if (guideHead && out.faces.isNotEmpty()) headTemplate() else null
            if (guideHead && out.faces.isNotEmpty() && tpl == null)
                notesExtra.add("Testa dai punti del viso: serve la libreria pronta aggiornata (v5, con la testa deformabile).")
            if (tpl != null) {
                show("Adatto la testa ai punti del viso…")
                Printable.dropSpecks(grid, n, thr)
                val k = HandParts.slope(grid, n, thr, r)
                val mask = mf.photo.prep.mask; val seen = pc.insidePhoto(mf.photo)
                val adds = ArrayList<(Float, Float, Float, Float) -> Float>()
                out.faces.forEachIndexed { h, pts ->
                    val js = JSONObject()
                    val target = HeadFit.place(pts, mf.view, grid, n, thr, r)
                    val fit0 = target?.let { HeadFit.fit(tpl, it) }
                    // tutti i ~468 punti del viso per rifinire forme e posa (si tiene solo se migliora)
                    val fit = fit0?.let { f0 -> runCatching { HeadFit.refineDense(tpl, f0, target) }.getOrNull() ?: f0 }
                    val agree = fit?.let { HeadFit.agreement(it, mf.view, mask) } ?: 0f
                    js.put("messa", fit != null).put("errore_punti", (fit?.err ?: -1f).toDouble()).put("accordo_sagoma", agree.toDouble())
                        .put("errore_punti_prima", (fit0?.err ?: -1f).toDouble()).put("punti_densi", fit?.densePoints ?: 0)
                        .put("errore_denso", (fit?.denseErr ?: -1f).toDouble())
                    fit?.let { f -> js.put("forme", JSONObject(f.topShapes(6).associate { it.first to it.second.toDouble() })) }
                    val tag = if (out.faces.size > 1) "Testa ${h + 1}" else "Testa"
                    // già rifatta da sola: il naso cade nella sagoma di una testa innestata
                    val nx = mf.photo.prep.toPhotoX(pts[3]); val ny = mf.photo.prep.toPhotoY(pts[4])
                    if (grafted.any { it.place.shape.depth(nx, ny) > 0f }) return@forEachIndexed
                    when {
                        fit == null || target == null -> notesExtra.add("$tag: non adattata (il viso non incontra il volume).")
                        fit.err > Thresholds.HEAD_FIT_MAX_ERROR -> notesExtra.add("$tag: non usata, i punti del viso non tornano con una testa (errore ${(fit.err * 100).roundToInt()}%).")
                        // sotto il 60% dentro la sagoma è un'altra cosa; sopra, dove sporge si stringe fin dentro la sagoma
                        agree < Thresholds.HEAD_MIN_INSIDE -> notesExtra.add("$tag: non usata, cadrebbe fuori dalla sagoma (${(agree * 100).roundToInt()}%).")
                        else -> {
                            val eyes = ((target[33]?.get(2) ?: 0f) + (target[263]?.get(2) ?: 0f)) / 2
                            val head = HeadFit.inside(fit, mf.view, mask, seen, eyes)
                            val g = HeadFit.guide(head, mf.view, grid, n, r, k, thr, mask, inPhoto = seen)
                            val gone = HeadFit.missing(grid, n, r, thr, g)
                            js.put("profondita_motore", g.deep.toDouble()).put("manca", gone.toDouble())
                            if (gone < Thresholds.HEAD_MIN_MISSING) notesExtra.add("$tag: quella del motore è già intera, lasciata com'è.")
                            else {
                                val ch = HeadFit.apply(grid, n, r, g, thr)
                                adds.add { x, y, z, o -> g.value(x, y, z, o) }
                                js.put("celle_aggiunte", ch)
                                notesExtra.add("$tag: il motore ne aveva fatta solo una parte (mancava il ${(gone * 100).roundToInt()}%), nuca e lati completati " +
                                    "con la testa adattata ai punti del viso" + (if (fit.densePoints > 0) " (rifinita su ${fit.densePoints} punti)." else "."))
                            }
                            HeadFit.crown(head, g, mf.view, grid, n, r, k, thr, mask, seen, eyes)?.let { c ->
                                js.put("celle_calotta", HeadFit.apply(grid, n, r, c, thr))
                                adds.add { x, y, z, o -> c.value(x, y, z, o) }
                                notesExtra.add("$tag: il bordo della foto la taglia in alto, la cima è stata chiusa continuando i capelli.")
                            }
                        }
                    }
                    report.put(if (out.faces.size > 1) "testa_${h + 1}" else "testa", js)
                }
                if (adds.isNotEmpty()) {
                    val inner = densFn
                    densFn = { pts ->
                        val o = inner(pts)
                        for (q in 0 until pts.size / 3) for (f in adds) o[q] = f(pts[q * 3], pts[q * 3 + 1], pts[q * 3 + 2], o[q])
                        o
                    }
                }
            }
            // mani ricostruite dai 21 punti (dopo la deformazione: la forma della mano non va toccata)
            if (guideHandParts && out.hands.isNotEmpty()) {
                val k = HandParts.slope(grid, n, thr, r)
                val placed = ArrayList<HandParts.Hand>()
                out.hands.forEachIndexed { h, pts ->
                    val hand = HandParts.place(pts, mf.view, grid, n, thr, r)
                    val agree = hand?.let { HandParts.agreement(it, mf.view, mf.photo.prep.mask) } ?: 0f
                    report.put("mano_${h + 1}", JSONObject().put("messa", hand != null).put("accordo_sagoma", agree.toDouble()))
                    if (hand == null) notesExtra.add("Mano ${h + 1}: non ricostruita (la mano non incontra il volume).")
                    else if (agree < Thresholds.HAND_MIN_INSIDE) notesExtra.add("Mano ${h + 1}: non ricostruita, cadrebbe fuori dalla sagoma (${(agree * 100).roundToInt()}%).")
                    else if (HandParts.apply(grid, n, thr, r, hand, k) < 0)
                        notesExtra.add("Mano ${h + 1}: lasciata quella del motore, è appoggiata a qualcosa e rifarla scaverebbe lì.")
                    else {
                        placed.add(hand)
                        notesExtra.add("Mano ${h + 1}: ricostruita dai 21 punti (dita separate, accordo con la foto ${(agree * 100).roundToInt()}%).")
                    }
                }
                if (placed.isNotEmpty()) {
                    val inner = densFn
                    densFn = { pts ->
                        val o = inner(pts)
                        for (q in 0 until pts.size / 3) for (hd in placed)
                            o[q] = HandParts.blend(hd, pts[q * 3], pts[q * 3 + 1], pts[q * 3 + 2], o[q], thr, k)
                        o
                    }
                }
            }
            Unit
        }.onFailure { notesExtra.add("Guida della forma non riuscita: ${it.message}"); report.put("errore_guida", it.message ?: "") }
        report.put("secondi_guida", (System.currentTimeMillis() - tGuide) / 1000.0)
        // le normali della foto servono al rilievo e, sul pezzo finito, al voto di fedeltà
        val photoN = if (pc != null && (pc.mainFit()?.bestIou ?: 0f) >= 0.7f) runCatching {
            photoNormals(store.dir(id), pc, report, notesExtra) { s -> showP(s, 0f) }
        }.onFailure {
            if (it is kotlinx.coroutines.CancellationException) throw it
            notesExtra.add("Normali dalla foto non riuscite: ${it.message}"); report.put("errore_normali", it.message ?: "")
        }.getOrNull() else null
        val nFn: ((FloatArray, FloatArray) -> it.nik.foto3d.mesh.NormalSample?)? =
            if (normalRelief && pc != null && photoN != null) { w, nor -> pc.normalTargets(w, nor, photoN) } else null
        val res = Printable.build(
            grid, n, thr, r,
            PrintParams(p.dimMm, p.dimAxis, p.flatBase, p.cutMm, p.up),
            colorFn = { pts ->
                val b = baseOf(pts)
                (if (photoColors) pc?.let { runCatching { it.apply(pts, b) }.getOrNull() } else null) ?: b
            },
            densityFn = if (refineSurface) densFn else null,  // nell'originale è il campo del motore e basta: è come la decodifica fine di TripoSG
            sculpt = refineSurface && sculptSurface && !pure,
            shadeFn = if (photoDetail > 0f && pc != null && !pure) { w -> runCatching { pc.shading(w) }.getOrNull() } else null,
            shadeStrength = photoDetail / 0.6f,
            shadeExclude = shadeExclude, shadeDenoise = denoisePasses(store.dir(id)),
            // con le normali della foto si capisce anche da che altezza e distanza è stata scattata: colori e rilievo cadono al posto giusto
            surfaceFn = if (pc != null && photoN != null) { w, nor -> pc.refineMain(w, nor, photoN) } else null,
            normalFn = nFn, normalStrength = normalStrength, solidFn = solidFn,
            moveFn = if (sgMode && cleanNape && pc != null) { w, idx ->
                showP("Controllo la nuca…", 0.72f)
                val r = napeOf(pc, w, idx)
                if (r != null) report.put("nuca", JSONObject().put("orbite", r.eyes.toDouble()).put("spianata", r.pos != null).put("vertici", r.vertices).put("spostamento", r.moved.toDouble()))
                if (r?.pos != null) notesExtra.add("Il motore aveva rifatto un viso anche sulla nuca: tolto, lì ora segue la curva della testa (si spegne in Opzioni → «Togli il viso sulla nuca»).")
                r?.pos
            } else null,
            progress = { s, f -> Stop.check(); viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { if (it.step != s) update(it.copy(step = s), false) }; progress[id] = f } },
        )
        val dir = store.dir(id)
        // occhi, naso e bocca veri nella forma da stampare, se accesi: il modello di prima resta da parte, per il GLB e per tornare indietro
        val face = if (facePrint) runCatching { fused(res.mesh, mainPhotoOf(id)) { s -> showP(s, 0.94f) } }.onFailure {
            if (it is CancellationException || it is Stop.Stopped) throw it
            report.put("errore_viso_stampa", it.message ?: it.javaClass.simpleName); notesExtra.add("Occhi, naso e bocca nella stampa non riusciti: resta la forma del motore.")
        }.getOrNull() else null
        face?.let { report.put("viso_stampa", JSONArray(it.report)); notesExtra.add(it.note?.let { n -> "$n. Si toglie in Esporta." } ?: "Occhi, naso e bocca nella stampa: ${it.why}.") }
        val solid = face?.mesh ?: res.mesh
        solid.save(File(dir, "preview.bin"))
        MeshIO.writeStl(solid, File(dir, "modello.stl"))
        if (solid !== res.mesh) res.mesh.save(File(dir, PLAIN)) else File(dir, PLAIN).delete()
        // occhi, naso e bocca veri a strati: in un GLB a parte
        dropFaces(id)
        if (realFaces) runCatching { makeEyes(id, res.mesh) { s -> showP(s, 0.95f) } }.onFailure {
            if (it is CancellationException || it is Stop.Stopped) throw it
            report.put("errore_occhi", it.message ?: it.javaClass.simpleName)
        }.getOrNull()?.let { notesExtra.add("$it. Si vede in Esporta → «Con $faceParts».") }
        // capelli a parte: triangoli dei capelli dipinti per il filamento 2 nel 3MF (serve il segmentatore dei capelli)
        val hair = if (pc != null && HairSegmenter.available(ctx)) runCatching {
            showP("Capelli a parte…", 0.97f)
            hairLabels(pc, res.toPrint, solid)
        }.onFailure { report.put("errore_capelli", it.message ?: "") }.getOrNull() else null
        MeshIO.write3mf(solid, File(dir, "modello.3mf"), j.name, hair?.tri)
        File(dir, "capelli.bin").delete()
        if (hair != null) {
            runCatching { saveHair(dir, solid, hair.tri) }
            notesExtra.add("Capelli a parte: nel 3MF i capelli (${(hair.share * 100).roundToInt()}% della superficie) sono dipinti per il " +
                "filamento 2. In Bambu Studio dai al filamento 2 il colore dei capelli (aggiungilo se c'è un solo filamento).")
            report.put("capelli", JSONObject().put("triangoli", hair.hairTris).put("quota", hair.share.toDouble()))
        }
        // per la texture dalle foto (GLB): da mm di stampa a coordinate modello, dove le foto sono allineate
        if (pc != null) runCatching { saveTexTransform(dir, res.toPrint, n, sgMode, res.mesh, pc.straight) }
        val warn = ArrayList(res.warnings)
        warn.addAll(0, notesExtra)
        if (!j.segmented) warn.add(0, "Scontorno non riuscito: usata la foto intera, il risultato può contenere lo sfondo.")
        // fedeltà alle foto, misurata sul pezzo finito: sagome, forma e dettaglio (per confrontare motori e versioni)
        showP("Misuro la fedeltà alle foto sul pezzo finito…", 0.99f)
        val seen = pc?.let { runCatching { it.measure(res.world, res.mesh.idx, photoN) }.getOrNull() }.orEmpty()
        val fid = seen.firstOrNull()?.let { m -> Fidelity.of(m.iou, seen.drop(1).map { it.iou }, m.shape, m.detail) }
        pc?.mainView()?.let { v -> report.put("vista_foto", JSONObject().put("giro", v[0].roundToInt()).put("inclinazione", v[1].roundToInt())
            .put("vicinanza", v[2].toDouble()).put("sagoma", v[3].toDouble()).put("sagoma_fotocamera_dritta", v[4].toDouble())) }
        if (fid != null) report.put("fedelta", JSONObject().put("punteggio", fid.score).put("sagoma_principale", fid.main.toDouble())
            .put("sagoma_altre_foto", fid.others?.toDouble() ?: JSONObject.NULL)
            .put("forma_normali", seen[0].shape?.toDouble() ?: JSONObject.NULL).put("dettaglio_normali", seen[0].detail?.toDouble() ?: JSONObject.NULL))
        val cm3 = if (solid === res.mesh) res.volumeCm3.toDouble() else solid.volume() / 1000
        val stats = Stats(res.dimsMm.map { (it * 10).roundToInt() / 10f }, solid.tCount, true,
            (cm3 * 10).roundToInt() / 10.0, (cm3 * 1.24).roundToInt(), warn,
            genSeconds ?: j.stats?.genSeconds, fid?.score)
        // rapporto di prova: numeri della guida, della libreria e del risultato, da mandare per tarare le soglie
        runCatching {
            report.put("nome", j.name).put("data", System.currentTimeMillis()).put("secondi_motore", genSeconds ?: JSONObject.NULL)
                .put("facce", res.mesh.tCount).put("misure_mm", JSONArray(res.dimsMm.map { it.toDouble() }))
                .put("note", JSONArray(warn)).put("versione_app", BuildConfig.VERSION_NAME)
                .put("opzioni", JSONObject().put("profondita", guideDepth).put("forza", guideStrength.toDouble()).put("viso", guideFace)
                    .put("preelaborazione", enhanceInput).put("mani", guideHands).put("mani_ricostruite", guideHandParts).put("testa_dai_punti", guideHead).put("retro_libreria", guideLib).put("acceleratore", accel)
                    .put("originale", pure).put("scalpello", refineSurface && sculptSurface && !pure).put("dettaglio_foto", photoDetail.toDouble())
                    .put("escludi_disegni", shadeExclude).put("riduzione_rumore", listOf("spenta", "automatica", "sempre")[shadeDenoise])
                    .put("passate_rumore", denoisePasses(dir)))
            if (reportShot) report.put("scatto", shotReport(dir))
            File(dir, "rapporto.json").writeText(report.toString(2))
        }
        withContext(Dispatchers.Main) {
            jobs[id]?.let { update(it.copy(status = "done", step = "Pronto", error = null, stats = stats)) }
            meshVersion++
        }
    }

    // ------------------------------------------------------------------ Mac
    /**
     * A che punto è un lavoro sul Mac, per la scheda «In corso» e la notifica.
     * stage: 0 invio foto · 1 in coda · 2 calcolo sul Mac · 3 scarico il modello.
     */
    data class MacRun(
        val stage: Int = 0,
        val stageStart: Long = System.currentTimeMillis(),
        val startedAt: Long = System.currentTimeMillis(),
        val stagePct: Float? = null,     // avanzamento della fase in corso (0..1), se si sa
        val serverStep: String = "",
        val elapsedS: Int? = null,       // tempo di calcolo secondo il Mac
        val queuePos: Int = 0,
        val etaS: Int? = null,           // quanto manca secondo il Mac, se lo dice
        val unreachableSince: Long = 0L,
        val sent: Int = 1,               // quante volte le foto sono state mandate (rinvii automatici)
    )

    private suspend fun setMac(id: String, f: (MacRun) -> MacRun) =
        withContext(Dispatchers.Main) { macRun[id] = f(macRun[id] ?: MacRun()) }

    private fun macStage(r: MacRun, stage: Int) =
        if (r.stage == stage) r else r.copy(stage = stage, stageStart = System.currentTimeMillis(), stagePct = null, etaS = null)

    /** Avanzamento complessivo 0..1 (null = non si sa ancora): invio 0–5%, calcolo 5–93%, download 93–100%. */
    fun macOverall(id: String): Float? {
        val r = macRun[id] ?: return null
        return when (r.stage) {
            0 -> 0.05f * (r.stagePct ?: 0f)
            1 -> 0.05f
            2 -> macComputePct(id, r)?.let { 0.05f + 0.88f * it }
            else -> 0.93f + 0.07f * (r.stagePct ?: 0f)
        }
    }

    /** Avanzamento del calcolo sul Mac: quello che dice il Mac, oppure stimato dalla durata dell'ultimo lavoro uguale. */
    private fun macComputePct(id: String, r: MacRun): Float? {
        r.stagePct?.let { return it.coerceIn(0f, 1f) }
        val typ = jobs[id]?.let { typicalSeconds(it) } ?: return null
        val el = r.elapsedS ?: ((System.currentTimeMillis() - r.stageStart) / 1000).toInt()
        return (el.toFloat() / typ).coerceIn(0f, 0.95f)
    }

    /** Secondi che mancano alla fine (null = non si sa ancora). */
    fun macRemaining(id: String): Int? {
        val r = macRun[id] ?: return null
        val j = jobs[id] ?: return null
        val typ = typicalSeconds(j)
        val now = System.currentTimeMillis()
        val stageEl = ((now - r.stageStart) / 1000).toInt()
        return when (r.stage) {
            0 -> r.stagePct?.takeIf { it > 0.05f }?.let { (stageEl * (1 - it) / it).toInt() + (typ ?: 0) } ?: typ
            1 -> typ
            2 -> {
                r.etaS?.let { return it.coerceAtLeast(0) }
                val el = r.elapsedS ?: stageEl
                val p = r.stagePct
                when {
                    p != null && p > 0.03f -> (el * (1 - p) / p).toInt()
                    typ != null -> (typ - el).coerceAtLeast(if (el > typ) 30 else 0)
                    else -> null
                }
            }
            else -> r.stagePct?.takeIf { it > 0.05f }?.let { (stageEl * (1 - it) / it).toInt() } ?: 10
        }
    }

    private fun runMac(id: String) {
        if (!polling.add(id)) return
        work(id, Dispatchers.IO) {
            try {
                submitAndPoll(id)
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) { fail(id, if (e is CancellationException) e else Exception(e.message ?: "Errore col ${jobs[id]?.let { remoteName(it.engine) } ?: "computer"}")) }
            } finally {
                polling.remove(id)
            }
        }
    }

    /**
     * Manda le foto al Mac e segue il lavoro fino al modello scaricato. L'invio riprova da solo (5 volte, con
     * attese crescenti); se il Mac perde il lavoro (riavviato, calcolo interrotto) le foto si rimandano da sole.
     */
    private suspend fun submitAndPoll(id: String) {
        val j = jobs[id] ?: return
        val dir = store.dir(id)
        val photos = (0 until 8).map { File(dir, "input_$it.jpg") }.filter { it.exists() }
        val rn = remoteName(j.engine)
        if (photos.isEmpty()) throw Exception("Foto del lavoro non trovate sul telefono: non si può mandare al $rn.")
        val sent = (macResends[id] ?: 0) + 1
        setMac(id) { MacRun(sent = sent, startedAt = macRun[id]?.startedAt ?: j.created) }
        // la sagoma del soggetto serve al server per lo sfondo, i colori e le teste a parte: si manda sempre
        val mask = runCatching {
            withContext(Dispatchers.Main) { step(id, "Preparo la foto per il $rn…") }
            remoteMask(photos[0], File(dir, "maschera_pc.png"))
        }.getOrElse { if (it is CancellationException || it is Stop.Stopped) throw it; null }
        var rid: String? = null
        var last: Exception? = null
        val key = java.util.UUID.randomUUID().toString()
        val waits = listOf(5, 15, 30, 60)
        for (attempt in 1..5) {
            try {
                withContext(Dispatchers.Main) {
                    step(id, "Invio foto al $rn…" + if (attempt > 1) " (tentativo $attempt di 5)" else "")
                    setMac(id) { macStage(it, 0) }
                }
                val extra = (if (j.engine.startsWith("pc:")) mapOf("gpu" to if (pcGpu) "auto" else "no") else emptyMap()) +
                    ("teste_a_parte" to headsMode(id)) + ("occhi" to if (layeredEyes) "si" else "no") +
                    ("bocca" to if (realMouth) "si" else "no") + ("naso" to if (realNose) "si" else "no") + ("orecchie" to if (realEars) "si" else "no") + ("peli" to if (realHair) "si" else "no") + ("fisionomia" to if (faceShape) "si" else "no") + ("viso_stampa" to if (facePrint) "si" else "no")
                if (attempt > 1 && j.engine.startsWith("pc:")) findPc(false)
                rid = remote(j.engine).submit(photos, 0, j.engine.substringAfter(':'), j.name, j.params, extra, mask, key) { p ->
                    Stop.check()
                    viewModelScope.launch(Dispatchers.Main) { progress[id] = p; macRun[id]?.let { macRun[id] = it.copy(stagePct = p) } }
                }
                break
            } catch (e: CancellationException) { throw e } catch (e: MacClient.Locked) {
                // un altro computer con Foto3D può aver preso quell'indirizzo
                if (j.engine.startsWith("pc:") && findPc(false)) continue
                throw Exception("${e.message}. Scrivilo in Opzioni → $rn → Codice, poi «Rifai».")
            } catch (e: MacClient.Off) {
                throw Exception("Il server del $rn è spento: accendilo in Opzioni → $rn, poi «Rifai».")
            } catch (e: Exception) {
                last = e
                if (attempt == 5) break
                val w = waits[attempt - 1]
                for (left in w downTo 1) {
                    Stop.check()
                    withContext(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = "Invio non riuscito (${e.message ?: "errore"}): riprovo fra $left s"), false) } }
                    delay(1000)
                }
            }
        }
        val remote = rid ?: throw Exception("Invio al $rn fallito dopo 5 tentativi: ${last?.message}. " +
            "Controlla che il $rn sia acceso, con il server Foto3D avviato, e che il telefono sia sulla stessa Wi-Fi o con la VPN accesa, poi «Rifai».")
        withContext(Dispatchers.Main) { jobs[id]?.let { update(it.copy(remoteId = remote, step = "Foto arrivate al $rn")) } }
        setMac(id) { macStage(it, 1) }
        pollLoop(id)
    }

    /** Il soggetto della foto in bianco su nero, dritta come la vede il server. */
    private fun remoteMask(photo: File, dest: File): File? {
        val prep = Segmenter.prepare(Segmenter.decode(photo, 1536), 512, 0.85f); if (!prep.segmented) return null
        val fg = prep.fg
        val w = fg.width; val h = fg.height; val px = IntArray(w * h); fg.getPixels(px, 0, w, 0, 0, w, h)
        for (q in px.indices) { val a = px[q] ushr 24; px[q] = -0x1000000 or (a shl 16) or (a shl 8) or a }
        dest.outputStream().use { Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888).compress(Bitmap.CompressFormat.PNG, 100, it) }
        return dest
    }

    /** Il Mac ha perso il lavoro: rimanda le foto (al massimo 3 volte), altrimenti errore chiaro. */
    private suspend fun resendMac(id: String, why: String) {
        val n = (macResends[id] ?: 0) + 1
        val rn = jobs[id]?.let { remoteName(it.engine) } ?: "computer"
        if (n > 3) throw Exception("Il $rn ha perso il lavoro per la terza volta ($why). Riavvia il server Foto3D sul $rn e premi «Rifai».")
        macResends[id] = n
        withContext(Dispatchers.Main) {
            jobs[id]?.let { update(it.copy(remoteId = null, step = "Il $rn ha perso il lavoro ($why): lo rimando da capo…")) }
        }
        delay(2000)
        submitAndPoll(id)
    }

    private fun pollMac(id: String) {
        if (id in stopping || !polling.add(id)) return
        work(id, Dispatchers.IO) {
            try {
                pollLoop(id)
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) { fail(id, e) }
            } finally {
                polling.remove(id)
            }
        }
    }

    /** Stato «a parole» del Mac che vuol dire: il calcolo non c'è più (riavvio, interruzione). */
    private fun macLost(st: String, s: JSONObject) =
        st in setOf("lost", "interrupted", "interrotto", "stale", "orphan") || s.optBoolean("stale") ||
            (s.has("heartbeat_age_s") && s.optInt("heartbeat_age_s") > 180)

    private suspend fun pollLoop(id: String) {
        jobs[id]?.let { j -> if (macRun[id] == null) setMac(id) { MacRun(stage = 1, startedAt = j.created) } }
        var wait = 2000L
        var lastSig = ""
        var lastPersisted = ""
        while (true) {
            Stop.check()
            val j = jobs[id] ?: return
            val rid = j.remoteId ?: return resendMac(id, "riferimento mancante")
            val s = try {
                remote(j.engine).status(rid)
            } catch (e: MacClient.Gone) {
                return resendMac(id, "non lo conosce più, forse è stato riavviato")
            } catch (e: CancellationException) { throw e } catch (e: Exception) { waitRemote(id, j.engine, e); continue }
            val st = s.optString("status")
            // finché il modello non è arrivato tutto, una rete che cade nello scaricamento conta come «non raggiungibile»
            if (st != "done" && (macRun[id]?.unreachableSince ?: 0L) > 0L) setMac(id) { it.copy(unreachableSince = 0L) }
            when {
                st == "done" -> {
                    setMac(id) { macStage(it, 3) }
                    try { fetchMacResult(id, s); return } catch (e: MacClient.Dropped) { waitRemote(id, j.engine, e) }
                    continue
                }
                st == "error" -> {
                    val msg = s.optString("error", "Errore sul ${remoteName(j.engine)}")
                    // di là è chiuso davvero: non c'è più niente da riprendere
                    if (j.stats == null) withContext(Dispatchers.Main) { jobs[id]?.let { update(it.copy(remoteId = null)) } }
                    if (s.optBoolean("fermato")) throw Exception("$msg. Con «Rifai» riparte da capo.")
                    if (Regex("interrott|riavvi|restart|killed|lost|perso", RegexOption.IGNORE_CASE).containsMatchIn(msg))
                        return resendMac(id, msg)
                    throw Exception(msg)
                }
                macLost(st, s) -> return resendMac(id, "calcolo interrotto sul ${remoteName(j.engine)}")
                else -> {
                    val q = s.optInt("queue_pos")
                    val el = if (s.has("elapsed_s")) s.optInt("elapsed_s") else null
                    // avanzamento dal Mac, se lo manda: «progress» 0..1 oppure «pct» 0..100
                    val pct = when {
                        s.has("progress") -> s.optDouble("progress").toFloat().let { if (it > 1f) it / 100f else it }
                        s.has("pct") -> s.optDouble("pct").toFloat() / 100f
                        else -> null
                    }?.takeIf { !it.isNaN() }?.coerceIn(0f, 1f)
                    val eta = if (s.has("eta_s") && !s.isNull("eta_s")) s.optInt("eta_s") else null
                    val serverStep = s.optString("step")
                    setMac(id) {
                        macStage(it, if (q > 0) 1 else 2).copy(queuePos = q, elapsedS = el, stagePct = pct, etaS = eta, serverStep = serverStep)
                    }
                    val shown = when {
                        q > 0 -> "In coda sul ${remoteName(j.engine)}, posizione $q"
                        serverStep.isNotBlank() -> "${remoteName(j.engine)}: $serverStep"
                        else -> "Calcolo sul ${remoteName(j.engine)}…"
                    }
                    withContext(Dispatchers.Main) {
                        pct?.let { progress[id] = it }
                        // si salva solo quando cambia la fase: alla riapertura si vede il punto giusto
                        jobs[id]?.let { update(it.copy(step = shown), persist = shown != lastPersisted) }
                        lastPersisted = shown
                    }
                }
            }
            // niente di nuovo: si chiede più di rado (fino a 10 s), così il Mac non viene tempestato
            val sig = s.toString().replace(Regex("\"(elapsed_s|eta_s|heartbeat_age_s)\":[0-9.]+"), "")
            wait = if (sig == lastSig) minOf(wait * 3 / 2, 10_000L) else 2000L
            lastSig = sig
            delay(wait)
        }
    }

    /** Computer spento, in stop o rete assente: si aspetta (fino a 2 ore) invece di arrendersi; il lavoro intanto va avanti. */
    private suspend fun waitRemote(id: String, engine: String, e: Exception) {
        val rn = remoteName(engine)
        val since = macRun[id]?.unreachableSince?.takeIf { it > 0 } ?: System.currentTimeMillis()
        setMac(id) { it.copy(unreachableSince = since) }
        val down = ((System.currentTimeMillis() - since) / 1000).toInt()
        if (down > 2 * 3600) throw Exception("Il $rn non risponde da 2 ore (${e.message}). Quando lo raggiungi di nuovo, «Riprendi»: il lavoro è lì.")
        withContext(Dispatchers.Main) {
            val why = when (e) {
                is MacClient.Locked -> "Il $rn chiede il codice: scrivilo in Opzioni → $rn → Codice, poi riprendo da solo"
                is MacClient.Off -> "Server del $rn spento: il lavoro riparte quando lo riaccendi (Opzioni → $rn)"
                is MacClient.NotHim -> "$rn non trovato: ${e.message}. Lo cerco (acceso? Wi-Fi di casa o VPN?)"
                is MacClient.Dropped -> "Rete caduta mentre scaricavo: riprendo da dove ero arrivato"
                else -> "$rn non raggiungibile da ${fmtTime(down)}: riprovo da solo (è acceso? stessa Wi-Fi o VPN?)"
            }
            jobs[id]?.let { update(it.copy(step = why), false) }
        }
        // forse non è spento ma ha cambiato indirizzo: lo si cerca, sempre più di rado
        if (engine.startsWith("pc:") && e !is MacClient.Off && e !is MacClient.Dropped && down >= 5 &&
            (down < 600 || System.currentTimeMillis() - lastFind > 300_000) && findPc(false)) return
        delay(if (down < 60) 2000 else 10_000)
    }

    private suspend fun fetchMacResult(id: String, s: JSONObject) {
        val j = jobs[id] ?: return
        val rid = j.remoteId ?: return
        val dir = store.dir(id)
        val c = remote(j.engine)
        withContext(Dispatchers.Main) { step(id, "Scarico il modello…") }
        val r = s.getJSONObject("result")
        val files = r.optJSONArray("files")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
        fun get(name: String, progress: (Float) -> Unit = {}) = try {
            c.download("/api/jobs/$rid/files/$name", File(dir, name), progress)
        } catch (e: MacClient.Refused) { throw e } catch (e: java.io.IOException) {
            if (e.message.orEmpty().contains("ENOSPC")) throw Exception("Memoria del telefono piena: libera spazio, poi «Riprendi».")
            throw MacClient.Dropped(e.message ?: "rete caduta")
        }
        get("modello.stl") { p ->
            prog(id, p)
            viewModelScope.launch(Dispatchers.Main) { macRun[id]?.let { macRun[id] = it.copy(stagePct = p) } }
        }
        if ("modello.3mf" in files) get("modello.3mf")
        else File(dir, "modello.3mf").delete()
        // STL e 3MF non portano i colori: stanno in un file a parte, e fino al 28/12/2026 non si scaricava (modello sempre grigio)
        val note = fetchColors(id, files) { get(SKIN) { p -> viewModelScope.launch(Dispatchers.Main) { macRun[id]?.let { macRun[id] = it.copy(stagePct = p) } } } }
        val dims = r.getJSONArray("dimensioni_mm").let { a -> List(a.length()) { a.getDouble(it).toFloat() } }
        val warn = (r.optJSONArray("avvisi")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()) + listOfNotNull(note)
        val stats = Stats(dims, r.optInt("facce"), r.optBoolean("chiusa"),
            if (r.isNull("volume_cm3")) null else r.getDouble("volume_cm3"),
            if (r.isNull("grammi_pla_pieno")) null else r.getInt("grammi_pla_pieno"),
            warn, if (s.isNull("generate_s")) j.stats?.genSeconds else s.optInt("generate_s"))
        val bad = RemoteCheck.verdict(remoteName(j.engine), dims, warn)
        withContext(Dispatchers.Main) {
            jobs[id]?.let {
                if (bad != null) update(it.copy(status = "error", step = "Scartato", error = bad, stats = stats))
                else update(it.copy(status = "done", step = "Pronto", error = null, stats = stats))
            }
            macRun.remove(id); macResends.remove(id)
            meshVersion++
        }
    }

    /**
     * Scarica il modello a colori del computer ([get]) e ne mette i colori sull'anteprima, da cui li prendono anche visore, OBJ, PLY,
     * GLB, Componi, Clean Studio e Statua. Il modello c'è comunque: se i colori non vengono, ritorna il perché.
     */
    private suspend fun fetchColors(id: String, files: List<String>, get: () -> Unit): String? {
        val dir = store.dir(id)
        val plain = MeshIO.readStl(File(dir, "modello.stl"))
        var out: Mesh = plain; var note: String? = null
        if (SKIN !in files) File(dir, SKIN).delete()
        else try {
            withContext(Dispatchers.Main) { if (jobs[id]?.isRunning == true) step(id, "Scarico i colori…") }
            get()
            withContext(Dispatchers.Main) { if (jobs[id]?.isRunning == true) step(id, "Metto i colori sul modello…") }
            val skin = Skin()
            val pts = SkinColor.sample(Gltf.read(File(dir, SKIN).readBytes(), ::decodeTexture, skin = skin), skin)
            skin.tex.clear()
            val m = MeshImprove.weld(plain)
            val p = jobs[id]?.params ?: Params()
            val r = SkinColor.paint(m, pts, p.rotate, if (p.flatBase) p.cutMm else 0f)
            if (r.col != null) { m.col = r.col; out = m }
            else note = "Colori non messi sul modello: la versione a colori non combacia con quella da stampare (scarto ${"%.1f".format(Locale.ITALY, r.off * 100)}%). La trovi intera in Esporta."
        } catch (e: CancellationException) { throw e } catch (e: MacClient.Dropped) { throw e } catch (e: Throwable) {
            note = if (e is OutOfMemoryError) "Colori non messi: memoria del telefono piena. Chiudi qualche app e riapri il modello." else "Colori non arrivati: ${e.message}"
            if (e is OutOfMemoryError) File(dir, SKIN).delete()   // alla prossima apertura si riprova
        }
        // prima in un file a parte: l'anteprima di adesso può essere aperta
        val tmp = File(dir, "preview.tmp").apply { delete() }
        out.save(tmp)
        val pv = File(dir, "preview.bin")
        if (!tmp.renameTo(pv)) { pv.delete(); tmp.renameTo(pv) }
        return note
    }

    /** Texture intera, fino a 4096 di lato. */
    private fun decodeTexture(b: ByteArray): Triple<Int, Int, IntArray>? {
        val o = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
        android.graphics.BitmapFactory.decodeByteArray(b, 0, b.size, o)
        var sm = 1; while (maxOf(o.outWidth, o.outHeight) / sm > 4096) sm *= 2
        val bmp = android.graphics.BitmapFactory.decodeByteArray(b, 0, b.size, android.graphics.BitmapFactory.Options().apply { inSampleSize = sm }) ?: return null
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        return Triple(bmp.width, bmp.height, px).also { bmp.recycle() }
    }

    /** Cosa si sa dei colori di un modello del computer, da scrivere sotto l'anteprima. */
    val colorMsg = mutableStateMapOf<String, String>()
    private val colorAsked = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()

    /** Modelli del computer arrivati senza colori (prima del 28/12/2026): se il computer li ha ancora, si prendono aprendo il modello. */
    fun colorsIfMissing(id: String) {
        val j = jobs[id] ?: return
        val rid = j.remoteId ?: return
        if (!j.isRemote || j.status != "done" || store.file(id, SKIN).exists() || !colorAsked.add(id)) return
        val rn = remoteName(j.engine)
        viewModelScope.launch(Dispatchers.IO) {
            suspend fun say(t: String?) = withContext(Dispatchers.Main) { if (t == null) colorMsg.remove(id) else colorMsg[id] = t }
            try {
                say("Prendo i colori dal $rn…")
                val c = remote(j.engine)
                val files = c.status(rid).optJSONObject("result")?.optJSONArray("files")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
                if (SKIN !in files) { say("Il $rn per questo modello ha fatto solo la forma, senza colori."); return@launch }
                val note = fetchColors(id, files) {
                    try { c.download("/api/jobs/$rid/files/$SKIN", store.file(id, SKIN)) }
                    catch (e: MacClient.Refused) { throw e } catch (e: java.io.IOException) { throw MacClient.Dropped(e.message ?: "rete caduta") }
                }
                say(note)
                withContext(Dispatchers.Main) { meshVersion++ }
            } catch (e: CancellationException) { throw e } catch (e: MacClient.Gone) {
                say("Il $rn non ha più questo lavoro: per averlo a colori va rifatto.")
            } catch (e: Throwable) {
                colorAsked.remove(id)   // computer spento o rete assente: si riprova riaprendo il modello
                say(if (e is MacClient.Locked) "Per i colori il $rn chiede il codice: scrivilo in Opzioni → $rn → Codice, poi riapri il modello."
                    else "I colori di questo modello sono sul $rn, che adesso non risponde: accendilo e riapri il modello.")
            }
        }
    }

    // ------------------------------------------------------------------ occhi, naso e bocca fatti dal telefono
    private val realFaces get() = printFaces || realEars || realHair
    /** Quello che si può fondere anche nella forma da stampare: orecchie e capelli no. */
    private val printFaces get() = layeredEyes || realMouth || realNose || faceShape
    /** Il modello coi pezzi scelti in Opzioni: un nome per ogni scelta, così cambiandola si rifà. */
    private fun faceFile(id: String) = store.file(id, FACES + (if (layeredEyes) "_occhi" else "") + (if (realMouth) "_bocca" else "") + (if (realNose) "_naso" else "") + (if (realEars) "_orecchie" else "") + (if (realHair) "_peli" else "") + (if (faceShape) "_viso" else "") + ".glb")
    private fun dropFaces(id: String) { store.dir(id).listFiles()?.forEach { if (it.name.startsWith(FACES) || it.name == "modello_occhi.glb") it.delete() } }
    private fun pixels(b: Bitmap): Pixels {
        val px = IntArray(b.width * b.height); b.getPixels(px, 0, b.width, 0, 0, b.width, b.height)
        // la trasparenza diventa bianco, come sul PC
        for (i in px.indices) { val a = px[i] ushr 24; if (a < 255) { var o = 255; for (s in intArrayOf(16, 8, 0)) o = (o shl 8) or ((((px[i] shr s) and 255) * a + 255 * (255 - a)) / 255); px[i] = o } }
        return Pixels(b.width, b.height, px)
    }
    private fun jpeg(p: Pixels): ByteArray = java.io.ByteArrayOutputStream().also { o ->
        Bitmap.createBitmap(p.argb, p.w, p.h, Bitmap.Config.ARGB_8888).compress(Bitmap.CompressFormat.JPEG, 95, o) }.toByteArray()

    /** [m] con occhi, naso e bocca veri, o null se non si può: senza colori, senza gli aiuti (i punti del viso), nessun viso, o spenti in Opzioni. */
    private fun layered(m: Mesh, photo: Bitmap?, sharp: ((FloatArray, FloatArray) -> FloatArray)? = null, show: (String) -> Unit): LayeredEyes.Result? {
        if (m.col == null || !depthEng.hasLandmarks || !realFaces) return null
        return onFaces { find -> LayeredEyes.build(m, photo?.let(::pixels), find, sharp, mouthMold(), layeredEyes, noseMold(), shapeMold(), aroundFace()) { s, _ -> show(s) } }?.takeIf { it.changed }
    }
    private fun aroundFace(): LayeredEyes.Around? = if (!realEars && !realHair) null else LayeredEyes.Around(
        if (realEars) ({ ctx.assets.open("orecchio/orecchio.bin").use { it.readBytes() } }) else null,
        if (HairSegmenter.available(ctx)) ({ p -> val b = Bitmap.createBitmap(p.argb, p.w, p.h, Bitmap.Config.ARGB_8888); try { HairSegmenter.mask(ctx, b)?.let { m -> FloatArray(m.size) { if (m[it]) 1f else 0f } } } finally { b.recycle() } }) else null,
        realHair) { ctx.assets.open("viso/viso.bin").use { it.readBytes() } }
    private fun mouthMold(): (() -> ByteArray)? = if (realMouth) ({ ctx.assets.open("bocca/bocca.bin").use { it.readBytes() } }) else null
    private fun shapeMold(): (() -> ByteArray)? = if (faceShape) ({ ctx.assets.open("viso/viso.bin").use { it.readBytes() } }) else null
    private fun noseMold(): (() -> ByteArray)? = if (realNose) ({ ctx.assets.open("naso/naso.bin").use { it.readBytes() } }) else null
    private fun <T> onFaces(block: ((Pixels) -> List<FloatArray>) -> T): T? = Landmarks(ctx, depthEng.faceTask, depthEng.handTask).facesMany(6) { faces ->
        block { p -> val b = Bitmap.createBitmap(p.argb, p.w, p.h, Bitmap.Config.ARGB_8888); faces(b).also { b.recycle() } } }

    /** [m], il modello da stampare, con occhi, naso e bocca veri fusi dentro; null senza gli aiuti (i punti del viso) o se sono spenti in Opzioni. */
    private fun fused(m: Mesh, photo: Bitmap?, show: (String) -> Unit): PrintFace.Result? {
        if (!depthEng.hasLandmarks || !printFaces) return null
        return onFaces { find -> PrintFace.build(m, photo?.let(::pixels), find, mouthMold(), noseMold(), layeredEyes, shapeMold()) { s, _ -> show(s) } }
    }
    /** Il modello com'era prima di fonderci il viso, se è ancora quello: chi riscrive l'anteprima lo fa scadere. */
    private fun plainFile(id: String): File? = store.file(id, PLAIN).takeIf { it.exists() && it.lastModified() >= store.file(id, "preview.bin").lastModified() }

    /** Il viso nella forma da stampare: true = c'è, e si può togliere; false = si può mettere; null = non si può, o ce l'ha già messo il computer. */
    fun facePrinted(id: String): Boolean? {
        val j = jobs[id] ?: return null
        if (j.status != "done" || !store.file(id, "preview.bin").exists()) return null
        if (plainFile(id) != null) return true
        return if (!printFaces || !depthEng.hasLandmarks || j.stats?.warnings.orEmpty().any { PrintFace.DONE in it }) null else false
    }
    /** Mette ([on]) o toglie il viso rifatto da anteprima, STL e 3MF di un modello già pronto. */
    fun setFacePrint(id: String, on: Boolean) {
        val j = jobs[id] ?: return; val plain = plainFile(id)
        if (exportBusy || on == (plain != null)) return
        exportBusy = true
        viewModelScope.launch(Dispatchers.Default) {
            val dir = store.dir(id); val pv = File(dir, "preview.bin")
            fun say(s: String) { viewModelScope.launch(Dispatchers.Main) { toast = s } }
            val err = try {
                val was = Mesh.load(pv); var note: String? = null; var why: String? = null
                val now = if (on) fused(was, mainPhotoOf(id), ::say)?.also { note = it.note; why = it.why }?.takeIf { it.changed }?.mesh else Mesh.load(plain!!)
                if (now == null) "Resta com'è: ${why ?: "mancano gli «aiuti per la forma»"}."
                else {
                    say("Salvo i file da stampare…")
                    val hair = loadHair(id, was)?.let { PrintFace.carry(was, it, now) }
                    now.save(pv); MeshIO.writeStl(now, File(dir, "modello.stl")); MeshIO.write3mf(now, File(dir, "modello.3mf"), j.name, hair)
                    if (hair != null) saveHair(dir, now, hair)
                    if (on) was.save(File(dir, PLAIN)) else plain!!.delete()
                    faceFile(id).takeIf { it.exists() }?.setLastModified(System.currentTimeMillis())          // il GLB a strati è lo stesso
                    withContext(Dispatchers.Main) {
                        jobs[id]?.let { x -> x.stats?.let { s ->
                            val cm3 = now.volume() / 1000
                            update(x.copy(stats = s.copy(faces = now.tCount, volumeCm3 = if (s.volumeCm3 == null) null else (cm3 * 10).roundToInt() / 10.0, grams = if (s.grams == null) null else (cm3 * 1.24).roundToInt(),
                                warnings = s.warnings.filter { PrintFace.DONE !in it } + listOfNotNull(note))))
                        } }
                        meshVersion++
                    }
                    if (on) "Fatto: $note." else "Tolto: anteprima, STL e 3MF sono quelli di prima."
                }
            } catch (e: CancellationException) { throw e } catch (e: Throwable) {
                if (e is OutOfMemoryError) "Memoria del telefono piena: chiudi qualche app e riprova." else "Viso nella stampa non riuscito: ${e.message}"
            }
            withContext(Dispatchers.Main) { exportBusy = false; toast = err }
        }
    }
    private fun mainPhotoOf(id: String): Bitmap? = store.file(id, "input_0.jpg").takeIf { it.exists() }?.let { runCatching { Segmenter.decode(it, 2048) }.getOrNull() }

    /** Scrive il modello con occhi, naso e bocca veri nella cartella del lavoro. Ritorna cosa ha fatto, null se non c'era niente da fare. */
    private fun makeEyes(id: String, m: Mesh, show: (String) -> Unit): String? {
        val r = layered(m, mainPhotoOf(id), show = show) ?: return null
        LayeredGlb.write(r, faceFile(id), jobs[id]?.name ?: "Modello", encode = ::jpeg)
        return r.note
    }

    /** Il modello del computer ha già gli occhi a strati? Lo dice l'intestazione, senza leggere tutto il file. */
    private fun skinHasEyes(f: File) = runCatching {
        java.io.DataInputStream(f.inputStream().buffered()).use { i ->
            val h = ByteArray(20); i.readFully(h); val n = java.nio.ByteBuffer.wrap(h).order(java.nio.ByteOrder.LITTLE_ENDIAN).getInt(12)
            val js = ByteArray(n.coerceIn(0, 8_000_000)); i.readFully(js); String(js, Charsets.UTF_8).let { "\"foto3d\":\"occhi\"" in it && ("\"Occhio " in it || "\"Lente " in it) }      // lo stesso segno ce l'ha la bocca
        }
    }.getOrDefault(false)

    /** Si possono fare qui occhi, naso e bocca di questo modello? No se li ha già fatti il computer, o se il modello è senza colori. */
    fun canEyes(id: String): Boolean {
        val f = store.file(id, "preview.bin")
        if (!realFaces || !depthEng.hasLandmarks || !f.exists() || jobs[id]?.status != "done") return false
        if (store.file(id, SKIN).let { it.exists() && skinHasEyes(it) }) return false
        return runCatching { java.io.RandomAccessFile(f, "r").use { it.seek(12); it.read() == 1 } }.getOrDefault(false)      // Mesh.save: 1 = coi colori
    }
    /** Apre nel visore (o invia, con [share]) il modello con occhi, naso e bocca veri; se manca o il modello è cambiato, prima lo fa. */
    fun openEyes(id: String, share: ((Intent) -> Unit)? = null) {
        if (exportBusy) return
        exportBusy = true
        viewModelScope.launch(Dispatchers.Default) {
            val out = faceFile(id); val src = plainFile(id) ?: store.file(id, "preview.bin")          // gli strati vanno sulla pelle del motore, non su quella già rifatta
            val err = try {
                if (!out.exists() || out.lastModified() < src.lastModified()) {
                    dropFaces(id)
                    makeEyes(id, Mesh.load(src)) { s -> viewModelScope.launch(Dispatchers.Main) { toast = s } }
                }
                if (out.exists()) null else "Su questo modello non trovo un viso da rifare: resta com'è."
            } catch (e: CancellationException) { throw e } catch (e: Throwable) {
                if (e is OutOfMemoryError) "Memoria del telefono piena: chiudi qualche app e riprova." else "Viso non riuscito: ${e.message}"
            }
            val intent = if (err == null && share != null) runCatching { shareFile(id, out, "model/gltf-binary", "Invia GLB con $faceParts a…") }.getOrNull() else null
            withContext(Dispatchers.Main) {
                exportBusy = false
                if (err != null) toast = err else if (share != null) intent?.let(share) else openViewerFile(out, "${jobs[id]?.let { safeName(it) } ?: "modello"}_viso.glb")
            }
        }
    }

    /** Il modello a colori così come l'ha fatto il computer, con la texture intera. */
    fun hasSkin(id: String) = store.file(id, SKIN).exists()
    fun openSkin(id: String) = openViewerFile(store.file(id, SKIN), "${jobs[id]?.let { safeName(it) } ?: "modello"}_colori.glb")
    fun shareSkin(id: String, open: (Intent) -> Unit) {
        viewModelScope.launch {
            withContext(Dispatchers.IO) { runCatching { shareFile(id, store.file(id, SKIN), "model/gltf-binary", "Invia GLB a colori originale a…") }.getOrNull() }
                ?.let(open) ?: run { toast = "File a colori non trovato" }
        }
    }

    /** Risultato remoto scartato dal controllo ma con il modello scaricato: si può tenere lo stesso (es. un oggetto davvero piatto). */
    fun canKeepAnyway(j: Job) = j.status == "error" && j.error?.startsWith(RemoteCheck.PREFIX) == true &&
        j.stats != null && store.file(j.id, "preview.bin").exists()

    fun keepAnyway(id: String) {
        val j = jobs[id] ?: return
        if (!canKeepAnyway(j)) return
        val st = j.stats!!
        update(j.copy(status = "done", step = "Pronto (tenuto nonostante il controllo)", error = null,
            stats = st.copy(warnings = listOf("Tenuto a mano: il controllo l'aveva scartato.") + st.warnings)))
        meshVersion++
    }

    // ------------------------------------------------------------------ correzioni
    // ------------------------------------------------------------------ testa e mani rifatte a parte (telefono)
    var partsSymmetry by mutableStateOf(prefs.getString("sym", "auto") ?: "auto")
        private set
    fun updateSymmetry(v: String) { partsSymmetry = v; prefs.edit().putString("sym", v).apply() }
    /** Spunta: testa e mani rifatte da sole dopo ogni generazione col telefono (altrimenti a mano dal modello). */
    var autoParts by mutableStateOf(prefs.getBoolean("autoParts", false))
        private set
    fun updateAutoParts(on: Boolean) { autoParts = on; prefs.edit().putBoolean("autoParts", on).apply() }
    /** Spunta: testa staccata con perno per stamparla a parte (viso senza supporti). */
    var splitHead by mutableStateOf(prefs.getBoolean("splitHead", false))
        private set
    fun updateSplitHead(on: Boolean) { splitHead = on; prefs.edit().putBoolean("splitHead", on).apply() }
    var printProfile by mutableStateOf(prefs.getString("printProfile", "standard") ?: "standard")
        private set
    fun updatePrintProfile(v: String) { printProfile = v; MeshIO.profile = v; prefs.edit().putString("printProfile", v).apply() }

    /**
     * Rifà testa e/o mani da sole (ritagliate dalla foto a piena risoluzione) e le sostituisce nel modello.
     * Usa l'analisi del corpo già salvata: si aggiungono solo le analisi delle parti.
     */
    fun refineParts(id: String, head: Boolean, hands: Boolean, auto: Boolean = false, split: Boolean = splitHead) {
        val j = jobs[id] ?: return
        val sgMode = j.isSg
        if (!j.isPhone || !store.file(id, if (sgMode) "latent.bin" else "codes.bin").exists()) return
        if (id in stopping) return
        update(j.copy(status = "running", step = "Cerco testa e mani…", error = null))
        val sym = partsSymmetry
        work(id, Dispatchers.Default, heavy = true) {
            val t0 = System.currentTimeMillis()
            val closers = ArrayList<AutoCloseable>()
            try {
                val dir = store.dir(id)
                val thr = if (sgMode) 0f else engine.threshold; val r = if (sgMode) sg.bounds else engine.radius
                // il modello del corpo: TripoSR (codici) o TripoSG (forma salvata → memoria del decoder)
                val codes = if (sgMode) null else {
                    val shape = JSONArray(File(dir, "codes.json").readText()).let { a -> LongArray(a.length()) { a.getLong(it) } }
                    TripoEngine.Codes(TripoEngine.loadFloats(File(dir, "codes.bin")), shape)
                }
                val bodyQ = if (sgMode) sg.Query(sg.memory(TripoEngine.loadFloats(File(dir, "latent.bin")))).also { closers.add(it) } else null
                val bodyDens: (FloatArray) -> FloatArray = if (bodyQ != null) { pts -> bodyQ.values(pts) }
                    else { pts -> engine.query(codes!!, pts, wantDensity = true, wantColor = false).first!! }
                val bodyCol: (FloatArray) -> FloatArray = if (sgMode) neutral
                    else { pts -> engine.query(codes!!, pts, wantDensity = false, wantColor = true).second!! }
                val n = JSONObject(File(dir, "grid.json").readText()).getInt("n")
                val grid = TripoEngine.loadFloats(File(dir, "grid.bin"))
                val photo = Segmenter.decode(File(dir, "input_0.jpg"), 1536)
                val prep = Segmenter.prepare(photo, engine.imageSize, engine.fgRatio)
                val regions = Parts.detect(prep, head || split, hands)
                if (regions.isEmpty()) throw IllegalStateException(
                    "Non trovo né testa né mani in questa foto (serve una figura con il viso visibile, di fronte).")
                val body = Parts.register(grid, n, thr, r, prep.mask, prep.size)
                val sign = if (body.ay > 0) 1f else -1f
                val hi = Segmenter.decode(File(dir, "input_0.jpg"), 4096)  // ritagli dalla foto più grande possibile
                val k = hi.width.toFloat() / photo.width

                val carved = grid.copyOf()
                // stampa a pezzi: mm per unità del modello (dalla misura attuale) e perno al collo
                val mmPerUnit = (j.stats?.dims?.maxOrNull() ?: 80f) / Parts.occupiedMax(grid, n, thr, r)
                var peg: Mesh? = null
                var headIndex = -1
                val parts3d = ArrayList<Triple<Mesh, Parts.Xform, (FloatArray) -> FloatArray>>()
                val notes = ArrayList<String>()
                for ((ri, rg) in regions.withIndex()) {
                    val label = rg.kind.label
                    withContext(Dispatchers.Main) { step(id, "${label.replaceFirstChar { it.uppercase() }}: analisi a parte (${ri + 1}/${regions.size})…") }
                    val zone = Parts.zoneOf(rg, body)
                    val xr = Parts.depthRange(grid, n, thr, r, zone, if (rg.kind == Parts.Kind.HEAD) 0.12f else 0.35f) ?: continue
                    val isHead = rg.kind == Parts.Kind.HEAD
                    val xf: Parts.Xform
                    val partDens: (FloatArray) -> FloatArray
                    val partCol: (FloatArray) -> FloatArray
                    if (isHead && !head) {
                        // testa non rifatta, solo staccata: si usa il modello del corpo così com'è
                        xf = Parts.Xform(1f, 1f, 1f, 0f, 0f, 0f); partDens = bodyDens; partCol = bodyCol
                    } else {
                        // ritaglio della parte: colori dalla foto grande, contorno dallo scontorno
                        val x0 = prep.toPhotoX(rg.u0) * k; val y0 = prep.toPhotoY(rg.v0) * k
                        val x1 = prep.toPhotoX(rg.u1) * k; val y1 = prep.toPhotoY(rg.v1) * k
                        val cx0 = x0.toInt().coerceIn(0, hi.width - 2); val cy0 = y0.toInt().coerceIn(0, hi.height - 2)
                        val cx1 = x1.toInt().coerceIn(cx0 + 1, hi.width); val cy1 = y1.toInt().coerceIn(cy0 + 1, hi.height)
                        val cut = cutoutRegion(hi, prep.fg, k, cx0, cy0, cx1, cy1)
                        val pp: Segmenter.Prepared; val pg: FloatArray; val pn: Int
                        if (sgMode) {
                            // la parte da sola con TripoSG: ritaglio a piena risoluzione → forma propria
                            pp = Segmenter.fromForeground(cut, 256, 1f / 1.2f, 255)
                            val cond = sg.encode(sg.pixels(pp.input, 256))
                            val ps = minOf(sgSteps, 30)
                            val lat = sg.sample(cond, minOf(sgTokens, 1024), ps, System.currentTimeMillis(), sgPickTier().first, sgCfgFrac) { i, tot ->
                                viewModelScope.launch(Dispatchers.Main) {
                                    jobs[id]?.let { update(it.copy(step = "${label.replaceFirstChar { c -> c.uppercase() }}: forma a parte, passo $i di $tot"), false) }
                                    progress[id] = 0.8f * i / tot
                                }
                            }
                            val pq = sg.Query(sg.memory(lat)).also { closers.add(it) }
                            pn = 97
                            pg = sg.grid(pq, pn) { _, f -> prog(id, 0.8f + 0.2f * f) }
                            partDens = { pts -> pq.values(pts) }; partCol = neutral
                        } else {
                            pp = Segmenter.fromForeground(cut, engine.imageSize, engine.fgRatio)
                            val pcodes = engine.encode(pp.input)
                            pn = 96
                            pg = engine.densityGrid(pcodes, pn) { prog(id, it * 0.5f) }
                            partDens = { pts -> engine.query(pcodes, pts, wantDensity = true, wantColor = false).first!! }
                            partCol = { pts -> engine.query(pcodes, pts, wantDensity = false, wantColor = true).second!! }
                        }
                        val part = Parts.register(pg, pn, thr, r, pp.mask, pp.size, forceSign = sign)
                        // parte → corpo, asse per asse: Y e Z dalle due sagome, X (profondità) dai centri
                        fun bodyU(up: Float) = prep.toPrepU((pp.toPhotoX(up) + cx0) / k)
                        fun bodyV(vp: Float) = prep.toPrepV((pp.toPhotoY(vp) + cy0) / k)
                        val yA = body.y(bodyU(part.u(0f))); val yB = body.y(bodyU(part.u(1f)))
                        val zA = body.z(bodyV(part.v(0f))); val zB = body.z(bodyV(part.v(1f)))
                        val sy = yB - yA; val sz = zB - zA
                        val dBody = Parts.depthCenter(grid, n, thr, r, zone.ya, zone.yb, zone.za, zone.zb) ?: continue
                        // centro in profondità della parte nello stesso riquadro (non di tutto il ritaglio, che ha anche le spalle)
                        val pya = (zone.ya - yA) / sy; val pyb = (zone.yb - yA) / sy
                        val pza = (zone.za - zA) / sz; val pzb = (zone.zb - zA) / sz
                        val dPart = Parts.depthCenter(pg, pn, thr, r, min(pya, pyb), max(pya, pyb), min(pza, pzb), max(pza, pzb))
                            ?: Parts.depthCenter(pg, pn, thr, r, -r, r, -r, r) ?: continue
                        val sx = (abs(sy) + abs(sz)) / 2
                        xf = Parts.Xform(sx, sy, sz, dBody - sx * dPart, yA, zA)
                    }
                    val dens = partDens

                    // testa staccata: perno nel collo del corpo, foro (con gioco) nella testa
                    var hole: ((Float, Float, Float) -> Boolean)? = null
                    if (isHead && split) {
                        val neck = Parts.neckSection(grid, n, thr, r, zone, xr)
                        if (neck != null) {
                            val (nx, ny, nw) = neck
                            val rMm = (nw * mmPerUnit * 0.22f).coerceIn(1.5f, 4f)
                            val lenMm = (rMm * 1.6f).coerceIn(3f, 7f)
                            val rad = rMm / mmPerUnit; val len = lenMm / mmPerUnit
                            val ax = floatArrayOf(0f, zone.dy, zone.dz)
                            // punto sul piano di taglio sopra il centro del collo
                            val zq = if (abs(zone.dz) > 1e-3f) zone.cz - (ny - zone.cy) * zone.dy / zone.dz else zone.cz
                            val c0 = floatArrayOf(nx, ny, zq)
                            peg = Parts.cylinder(c0, ax, rad, -2f / mmPerUnit, len)
                            val gioco = (0.2f / mmPerUnit) + 0.5f * (2f * r / (n - 1)) * 0.5f
                            val rh = rad + gioco; val lh = len + 0.4f / mmPerUnit
                            hole = { x, y, z ->
                                val px = x - c0[0]; val py = y - c0[1]; val pz = z - c0[2]
                                val tt = py * ax[1] + pz * ax[2]
                                val qx = px; val qy = py - tt * ax[1]; val qz = pz - tt * ax[2]
                                tt > -0.01f && tt < lh && qx * qx + qy * qy + qz * qz < rh * rh
                            }
                            notes.add("Testa staccata con perno Ø ${"%.1f".format(Locale.ITALY, rMm * 2)} mm × ${"%.1f".format(Locale.ITALY, lenMm)} mm (foro con 0,2 mm di gioco).")
                        } else notes.add("Testa staccata senza perno (collo non trovato): incollala.")
                    }
                    var w = 0f; var mirror: Float? = null
                    if (rg.kind == Parts.Kind.HEAD && sym != "nessuna") {
                        mirror = Parts.bestMirror(zone, xr, xf, thr, dens)
                        val a = Parts.asymmetry(zone, xr, xf, thr, dens, mirror)
                        w = when (sym) {
                            "piena" -> 1f
                            "leggera" -> 0.4f
                            else -> if (a > 0.12f) 0.75f else if (a > 0.06f) 0.4f else 0.15f  // auto: più è storto, più si pareggia
                        }
                        notes.add("Viso: asimmetria ${(a * 100).roundToInt()}% → simmetria ${(w * 100).roundToInt()}%.")
                    }
                    withContext(Dispatchers.Main) { step(id, "${label.replaceFirstChar { it.uppercase() }}: superficie fine…") }
                    val cell = 2f * r / (n - 1)
                    val m = if (isHead) 160 else 112
                    val overlap = if (isHead && split) 0f else 2.5f * cell
                    val mesh = Parts.partMesh(zone, xr, m, thr, xf, r, dens, w, overlap, mirror, hole) ?: continue
                    Parts.carve(carved, n, r, zone, thr, xr)
                    if (isHead && split) headIndex = parts3d.size
                    parts3d.add(Triple(mesh, xf, partCol))
                    if (!(isHead && !head)) notes.add("${label.replaceFirstChar { it.uppercase() }} rifatta a parte.")
                }
                if (parts3d.isEmpty()) throw IllegalStateException("Le parti trovate non si sono potute allineare al corpo.")

                withContext(Dispatchers.Main) { step(id, "Unisco le parti al corpo…") }
                val p = j.params
                withContext(Dispatchers.Main) { step(id, "Colori dalle foto…") }
                val pcol = photoColorizer(dir, n, sgMode)?.also { pcz ->
                    // allineamento delle foto sull'oggetto intero, prima di colorare i pezzi
                    runCatching {
                        val sp = Parts.surfacePoints(grid, n, thr, r, 60_000)
                        pcz.prime(sp, bodyCol(sp))
                        if (fitSilhouette) {
                            val g2 = carved.copyOf()
                            val rem = pcz.carve(g2, n, thr, r, 6, if (sgMode) 0.85f else 0f)
                            val tot = carved.count { it > thr }
                            if (rem in 1 until (tot * 0.25f).toInt()) System.arraycopy(g2, 0, carved, 0, g2.size)
                        }
                    }
                }
                val res = Printable.build(
                    carved, n, thr, r, PrintParams(p.dimMm, p.dimAxis, p.flatBase, p.cutMm, p.up),
                    colorFn = { pts ->
                        val base = bodyCol(pts)
                        (if (photoColors) pcol?.let { runCatching { it.apply(pts, base) }.getOrNull() } else null) ?: base
                    },
                    progress = { s, f -> prog(id, f) },
                    densityFn = if (refineSurface) bodyDens else null,
                    sculpt = refineSurface && sculptSurface,
                    shadeFn = if (photoDetail > 0f && pcol != null) { w -> runCatching { pcol.shading(w) }.getOrNull() } else null,
                    shadeStrength = photoDetail / 0.6f,
                    shadeExclude = shadeExclude, shadeDenoise = denoisePasses(dir),
                )
                val all = arrayListOf(res.mesh)
                peg?.let { pm -> all.add(Mesh(res.toPrint(pm.pos), pm.idx, pm.col)) }
                val firstPart = all.size
                val o = FloatArray(3)
                for ((mesh, xf, colFn) in parts3d) {
                    // colori della parte dal suo modello, poi coordinate di stampa come il corpo
                    val q = FloatArray(mesh.pos.size)
                    for (v in 0 until mesh.vCount) { xf.toPart(mesh.pos[v * 3], mesh.pos[v * 3 + 1], mesh.pos[v * 3 + 2], o); System.arraycopy(o, 0, q, v * 3, 3) }
                    val base = runCatching { colFn(q) }.getOrNull()
                    // la parte è in coordinate del corpo: i colori della foto si proiettano allo stesso modo
                    mesh.col = if (base != null && pcol != null && photoColors) runCatching { pcol.apply(mesh.pos, base) }.getOrDefault(base) else base
                    all.add(Mesh(res.toPrint(mesh.pos), mesh.idx, mesh.col ?: FloatArray(mesh.pos.size) { 0.8f }))
                }
                val merged = Parts.merge(all)
                // il corpo senza testa è stato scalato sulla sua altezza: si riporta tutto alla misura di prima,
                // appoggiato sul piatto e centrato
                val prevMax = j.stats?.dims?.maxOrNull()
                run {
                    val (mn, mx) = merged.bounds()
                    val cur = maxOf(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2])
                    val f = if (prevMax != null && cur > 0f) prevMax / cur else 1f
                    val cx = (mn[0] + mx[0]) / 2; val cy = (mn[1] + mx[1]) / 2
                    for (v in 0 until merged.vCount) {
                        merged.pos[v * 3] = (merged.pos[v * 3] - cx) * f
                        merged.pos[v * 3 + 1] = (merged.pos[v * 3 + 1] - cy) * f
                        merged.pos[v * 3 + 2] = (merged.pos[v * 3 + 2] - mn[2]) * f
                    }
                }
                // testa staccata: accanto al corpo, appoggiata sul taglio (il foro guarda il piatto)
                if (headIndex >= 0) {
                    var v0 = 0
                    for (q in 0 until firstPart + headIndex) v0 += all[q].vCount
                    val v1 = v0 + all[firstPart + headIndex].vCount
                    var hxMin = Float.MAX_VALUE; var hzMin = Float.MAX_VALUE; var bxMax = -Float.MAX_VALUE
                    for (v in 0 until merged.vCount) {
                        if (v in v0 until v1) { hxMin = min(hxMin, merged.pos[v * 3]); hzMin = min(hzMin, merged.pos[v * 3 + 2]) }
                        else bxMax = max(bxMax, merged.pos[v * 3])
                    }
                    for (v in v0 until v1) { merged.pos[v * 3] += bxMax + 8f - hxMin; merged.pos[v * 3 + 2] -= hzMin }
                }
                File(dir, "prep.png").outputStream().use { prep.preview.compress(Bitmap.CompressFormat.PNG, 100, it) }
                merged.save(File(dir, "preview.bin"))
                MeshIO.writeStl(merged, File(dir, "modello.stl"))
                MeshIO.write3mf(merged, File(dir, "modello.3mf"), j.name)
                val vol = merged.volume() / 1000.0
                val stats = Stats(merged.extents().map { (it * 10).roundToInt() / 10f }, merged.tCount, true,
                    (vol * 10).roundToInt() / 10.0, (vol * 1.24).roundToInt(),
                    notes + res.warnings + (if (headIndex >= 0) "Due pezzi sullo stesso piatto: corpo con perno e testa con foro."
                        else "Le parti rifatte si compenetrano col corpo: il programma di stampa le salda."),
                    j.stats?.genSeconds)
                withContext(Dispatchers.Main) {
                    jobs[id]?.let { update(it.copy(status = "done", step = "Pronto", stats = stats)) }
                    meshVersion++
                    toast = "Parti rifatte in ${fmtTime(((System.currentTimeMillis() - t0) / 1000).toInt())}"
                }
            } catch (e: Throwable) {
                val err = if (e is OutOfMemoryError) Exception("Memoria del telefono insufficiente: chiudi altre app e riprova.") else e
                withContext(Dispatchers.Main) {
                    if (auto) {
                        // in automatico un insuccesso non rovina il modello: resta quello normale, già salvato
                        jobs[id]?.let { update(it.copy(status = "done", step = "Pronto", error = null)) }
                        toast = "Testa e mani a parte non applicate: ${err.message}"
                    } else fail(id, err)
                }
            } finally {
                closers.forEach { runCatching { it.close() } }
            }
        }
    }

    /** Ritaglio RGBA della parte: colori dalla foto grande, trasparenza dallo scontorno (più piccolo, scalato). */
    private fun cutoutRegion(hi: Bitmap, fg: Bitmap, k: Float, x0: Int, y0: Int, x1: Int, y1: Int): Bitmap {
        val w = x1 - x0; val h = y1 - y0
        val rgb = Bitmap.createBitmap(hi, x0, y0, w, h)
        val fx0 = (x0 / k).toInt().coerceIn(0, fg.width - 1); val fy0 = (y0 / k).toInt().coerceIn(0, fg.height - 1)
        val fw = ((w / k).toInt()).coerceIn(1, fg.width - fx0); val fh = ((h / k).toInt()).coerceIn(1, fg.height - fy0)
        val a = Bitmap.createScaledBitmap(Bitmap.createBitmap(fg, fx0, fy0, fw, fh), w, h, true)
        val pc = IntArray(w * h); val pa = IntArray(w * h)
        rgb.getPixels(pc, 0, w, 0, 0, w, h); a.getPixels(pa, 0, w, 0, 0, w, h)
        for (i in pc.indices) pc[i] = (pa[i] and 0xFF000000.toInt()) or (pc[i] and 0x00FFFFFF)
        return Bitmap.createBitmap(pc, w, h, Bitmap.Config.ARGB_8888)
    }

    /** Risoluzione della griglia con cui è stato calcolato un modello del telefono (null se non c'è). */
    fun gridRes(id: String): Int? =
        runCatching { JSONObject(store.file(id, "grid.json").readText()).getInt("n") }.getOrNull()

    fun reprocess(id: String, params: Params, newRes: Int? = null) {
        val j = jobs[id] ?: return
        if (id in stopping || isComputing(id)) return
        update(j.copy(status = "running", step = "Riprocesso…", error = null, params = params))
        if (j.isLib) {
            runLib(id)
        } else if (j.isMech) {
            runMech(id)  // si rifà tutto: bastano pochi secondi
        } else if (j.isSg) {
            work(id, Dispatchers.Default) {
                try {
                    val dir = store.dir(id)
                    val lat = TripoEngine.loadFloats(File(dir, "latent.bin"))
                    val old = JSONObject(File(dir, "grid.json").readText()).getInt("n")
                    val n = newRes ?: old
                    // la forma (il latente) è salvata: si rifà solo la superficie, niente passi
                    if (n != old) withContext(Dispatchers.Main) { step(id, "Superficie a ${n}³…") }
                    sg.Query(sg.memory(lat)).use { q -> withGraft(dir) { parts ->
                        val grid = if (n != old) {
                            if (parts.isEmpty()) sgGrid(id, q, n) else {
                                val f = HeadGraft.Field(sg.bounds, { p -> q.values(p) }, parts)
                                sg.grid({ p, _ -> f.values(p) }, n) { st, fr -> Stop.check(); viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { if (it.step != st) update(it.copy(step = st), false) }; progress[id] = fr } }
                            }
                        } else TripoEngine.loadFloats(File(dir, "grid.bin"))
                        finishSg(id, q, grid, n, null, parts)
                        if (n != old) {  // salvata solo se è andata: in caso di errore resta la versione precedente
                            TripoEngine.saveFloats(File(dir, "grid.bin"), grid)
                            File(dir, "grid.json").writeText(JSONObject().put("n", n).put("engine", "triposg").toString())
                        }
                    } }
                } catch (e: Throwable) {
                    val err = if (e is OutOfMemoryError) Exception("Memoria del telefono insufficiente per ${newRes}³: prova una griglia più bassa.") else e
                    withContext(Dispatchers.Main) { fail(id, err) }
                }
            }
        } else if (j.isPhone) {
            work(id, Dispatchers.Default) {
                try {
                    val dir = store.dir(id)
                    val shape = JSONArray(File(dir, "codes.json").readText()).let { a -> LongArray(a.length()) { a.getLong(it) } }
                    val codes = TripoEngine.Codes(TripoEngine.loadFloats(File(dir, "codes.bin")), shape)
                    val old = JSONObject(File(dir, "grid.json").readText()).getInt("n")
                    // più dettaglio: si ricalcola solo la griglia dai codici già salvati (l'analisi della foto non si rifà)
                    val (grid, n) = if (newRes != null && newRes != old) {
                        withContext(Dispatchers.Main) { step(id, "Ricalcolo il volume a ${newRes}³…") }
                        engine.densityGrid(codes, newRes) { prog(id, it) } to newRes
                    } else TripoEngine.loadFloats(File(dir, "grid.bin")) to old
                    finishPhone(id, codes, grid, n, null)
                    if (n != old) {  // salvata solo se è andata: in caso di errore resta la versione precedente
                        TripoEngine.saveFloats(File(dir, "grid.bin"), grid)
                        File(dir, "grid.json").writeText(JSONObject().put("n", n).toString())
                    }
                } catch (e: Throwable) {
                    val err = if (e is OutOfMemoryError) Exception("Memoria del telefono insufficiente per ${newRes}³: prova una risoluzione più bassa.") else e
                    withContext(Dispatchers.Main) { fail(id, err) }
                }
            }
        } else {
            work(id, Dispatchers.IO) {
                try {
                    remote(j.engine).reprocess(j.remoteId ?: throw Exception("Lavoro ${remoteName(j.engine)} senza riferimento"), params)
                    pollMac(id)
                } catch (e: Throwable) { withContext(Dispatchers.Main) { fail(id, Exception("${remoteName(j.engine)}: ${e.message}")) } }
            }
        }
    }

    fun canReprocess(j: Job): Boolean =
        if (j.isMech || j.isLib) true else if (j.isPhone) store.file(j.id, "grid.bin").exists() else j.remoteId != null

    fun delete(id: String) {
        // un lavoro ancora vivo prima si ferma, poi si elimina: altrimenti il calcolo ricreerebbe la cartella
        if (isComputing(id)) { stopJob(id, thenDelete = true); screen = Screen.History; return }
        Stop.clear(id); stopping.remove(id); polling.remove(id)
        jobs.remove(id); progress.remove(id); phases.remove(id); store.delete(id); screen = Screen.History
    }

    // ------------------------------------------------------------------ componi (oggetti aggiunti al modello)
    fun openCompose(id: String) { screen = Screen.Compose(id) }

    fun cacheDir(): File = ctx.cacheDir

    /** Modelli pronti da usare come oggetti, per la pagina Componi. */
    fun composableJobsJson(): String {
        val arr = JSONArray()
        store.all().filter { it.status == "done" && store.file(it.id, "preview.bin").exists() }.forEach {
            arr.put(JSONObject().put("id", it.id).put("name", it.name))
        }
        // anche i pezzi della libreria (mani, occhiali, ruote…) si possono aggiungere e posizionare
        library.all().forEach { arr.put(JSONObject().put("id", "lib" + it.id).put("name", "Libreria · ${it.name}")) }
        return arr.toString()
    }

    /** La pagina consegna un'unica mesh (formato anteprima): diventa un nuovo modello. Ritorna l'id. */
    fun saveComposition(name: String, bin: File): String {
        val mesh = Mesh.load(bin)
        require(mesh.tCount > 0) { "mesh vuota" }
        val id = store.newId()
        val dir = store.dir(id).apply { mkdirs() }
        mesh.save(File(dir, "preview.bin"))
        MeshIO.writeStl(mesh, File(dir, "modello.stl"))
        MeshIO.write3mf(mesh, File(dir, "modello.3mf"), name)
        val vol = mesh.volume() / 1000.0
        val dims = mesh.extents().map { (it * 10).roundToInt() / 10f }
        val stats = Stats(dims, mesh.tCount, true, (vol * 10).roundToInt() / 10.0, (vol * 1.24).roundToInt(),
            listOf("Composizione: le parti si compenetrano di 1 mm e il programma di stampa le salda in un pezzo unico. " +
                "Volume e grammi sono stimati per eccesso nelle zone dove le parti si sovrappongono."), null)
        val job = Job(id, name.trim().ifBlank { "Composizione" }, System.currentTimeMillis(), "composizione", "Composizione",
            "done", "Pronto", stats = stats)
        store.save(job)
        viewModelScope.launch(Dispatchers.Main) { jobs[id] = job; meshVersion++ }
        return id
    }

    // ------------------------------------------------------------------ mini generatore 3D da testo (per Componi)
    /** Pronto solo se ci sono sia il generatore di immagini sia il modello 3D del telefono. */
    fun textTo3dMissing(): String = when {
        !images.ready -> "Manca il generatore di immagini: Opzioni → «Scarica il generatore»."
        !engine.ready -> "Manca il modello 3D del telefono: Opzioni → «Scarica il modello»."
        else -> ""
    }

    /**
     * Testo → immagine (SDXS) → 3D (TripoSR), tutto sul telefono. Ritorna subito l'id del nuovo modello;
     * la pagina Componi ne segue l'avanzamento e, quando è pronto, lo aggiunge alla scena.
     */
    fun textTo3d(text: String): String {
        if (textTo3dMissing().isNotEmpty() || text.isBlank()) return ""
        val id = store.newId()
        val job = Job(id, text.trim().take(60), System.currentTimeMillis(), "phone", "Testo → 3D", "running",
            "Disegno l'oggetto…", params = Params(flatBase = false, up = defaultUp()))
        store.dir(id).mkdirs()
        viewModelScope.launch(Dispatchers.Main) { update(job) }
        work(id, Dispatchers.Default, heavy = true) {
            try {
                val sp = PromptParser.split(PromptTranslator.toEnglish(text).text)
                val neg = if (sp.negatives.isEmpty()) "" else sp.negatives.joinToString(", ") + ", " + PromptParser.defaultNegative("3d")
                awaitMemory(ImageEngine.NEED_MB, "") { msg -> viewModelScope.launch(Dispatchers.Main) { jobs[id]?.let { update(it.copy(step = msg), false) } } }
                val bmp = if (useQuality && images.lcmReady)
                    images.generateLcm(ImageEngine.forObject(sp.positive), System.currentTimeMillis(), lcmSteps, useHq && images.hqReady, neg, negStrength) { p, _ -> prog(id, p) }
                else images.generate(ImageEngine.forObject(sp.positive), System.currentTimeMillis(), false, neg, 0.7f * negStrength) { p, _ -> prog(id, p) }
                File(store.dir(id), "input_0.jpg").outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                // oggetto piccolo da aggiungere: griglia media, basta e fa prima
                withContext(Dispatchers.Main) { runPhone(id, minOf(resolution, 160), allowParts = false) }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) { fail(id, e) }
            }
        }
        return id
    }

    /** Stato di un modello per la pagina Componi: {status, step, progress, error}. */
    fun jobStateJson(id: String): String {
        val j = jobs[id] ?: store.load(id) ?: return JSONObject().put("status", "missing").toString()
        return JSONObject().put("status", j.status).put("step", j.step).put("progress", (progress[id] ?: 0f).toDouble())
            .put("error", j.error ?: "").toString()
    }

    fun openDetailLater(id: String) { viewModelScope.launch(Dispatchers.Main) { screen = Screen.Detail(id) } }
    fun openImagesLater() { viewModelScope.launch(Dispatchers.Main) { screen = Screen.Images } }

    // ------------------------------------------------------------------ anteprima, condivisione, salvataggio

    suspend fun loadMesh(id: String): Mesh? = withContext(Dispatchers.IO) {
        store.file(id, "preview.bin").takeIf { it.exists() }?.let { runCatching { Mesh.load(it) }.getOrNull() }
    }

    private fun safeName(j: Job) = j.name.replace(Regex("[^\\w\\- ]"), "").trim().replace(' ', '_').ifBlank { "modello" }

    fun shareIntent(id: String, ext: String): Intent? {
        val j = jobs[id] ?: return null
        val src = store.file(id, "modello.$ext").takeIf { it.exists() } ?: return null
        val named = store.file(id, "${safeName(j)}.$ext")
        src.copyTo(named, overwrite = true)
        val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", named)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = if (ext == "3mf") "model/3mf" else "model/stl"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(send, "Invia ${ext.uppercase()} a…")
    }

    /** Condivide un file qualsiasi del modello (con il nome del modello). */
    fun shareFile(id: String, file: File, mime: String, title: String): Intent? {
        val j = jobs[id] ?: return null
        if (!file.exists()) return null
        val named = store.file(id, "${safeName(j)}${file.name.substringAfter("modello").let { if (it == file.name) "_" + file.name else it }}")
        file.copyTo(named, overwrite = true)
        val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", named)
        return Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = mime; putExtra(Intent.EXTRA_STREAM, uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }, title)
    }

    fun hasDiagnostics(id: String) = store.file(id, "diagnosi").listFiles()?.isNotEmpty() == true

    /** Tutti i file della cartella «diagnosi» in un solo zip, da mandare al PC (Drive, Telegram, mail). */
    fun shareDiagnostics(id: String): Intent? {
        val j = jobs[id] ?: return null
        val files = store.file(id, "diagnosi").listFiles()?.filter { it.isFile }?.sortedBy { it.name } ?: return null
        if (files.isEmpty()) return null
        // nella cache (la ripulisce il sistema), non nella cartella del modello
        val zip = File(File(ctx.cacheDir, "condivisi").apply { mkdirs() }, "${safeName(j)}_diagnosi_$id.zip")
        java.util.zip.ZipOutputStream(zip.outputStream().buffered()).use { z ->
            files.forEach { f -> z.putNextEntry(java.util.zip.ZipEntry(f.name)); f.inputStream().use { it.copyTo(z) }; z.closeEntry() }
        }
        val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", zip)
        return Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "application/zip"; putExtra(Intent.EXTRA_STREAM, uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }, "Invia la diagnosi dello scontorno a…")
    }

    var exportBusy by mutableStateOf(false)

    /**
     * Salva la trasformazione mm di stampa → coordinate modello (affine: orientamento, scala, appoggio), ricavata da
     * toPrint su quattro punti e invertita. Senza questo file l'esportazione GLB usa i colori dei vertici come prima.
     */
    /** Da mm di stampa a coordinate del modello (inversa della trasformazione affine [toPrint]). */
    private fun printToWorld(toPrint: (FloatArray) -> FloatArray): (FloatArray) -> FloatArray {
        val o = toPrint(floatArrayOf(0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f))
        val m = DoubleArray(9)
        for (c in 0..2) for (r in 0..2) m[r * 3 + c] = (o[(c + 1) * 3 + r] - o[r]).toDouble()
        val det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
        require(kotlin.math.abs(det) > 1e-12) { "trasformazione degenere" }
        val inv = floatArrayOf(
            ((m[4] * m[8] - m[5] * m[7]) / det).toFloat(), ((m[2] * m[7] - m[1] * m[8]) / det).toFloat(), ((m[1] * m[5] - m[2] * m[4]) / det).toFloat(),
            ((m[5] * m[6] - m[3] * m[8]) / det).toFloat(), ((m[0] * m[8] - m[2] * m[6]) / det).toFloat(), ((m[2] * m[3] - m[0] * m[5]) / det).toFloat(),
            ((m[3] * m[7] - m[4] * m[6]) / det).toFloat(), ((m[1] * m[6] - m[0] * m[7]) / det).toFloat(), ((m[0] * m[4] - m[1] * m[3]) / det).toFloat())
        return { mm ->
            val w = FloatArray(mm.size)
            for (v in 0 until mm.size / 3) {
                val x = mm[v * 3] - o[0]; val y = mm[v * 3 + 1] - o[1]; val z = mm[v * 3 + 2] - o[2]
                for (r in 0..2) w[v * 3 + r] = inv[r * 3] * x + inv[r * 3 + 1] * y + inv[r * 3 + 2] * z
            }
            w
        }
    }

    /** Triangoli dei capelli del modello finito (vedi [HairSplit]), null se la foto non mostra capelli. */
    private fun hairLabels(pc: PhotoColor, toPrint: (FloatArray) -> FloatArray, mesh: Mesh): HairSplit.Out? {
        val world = printToWorld(toPrint)(mesh.pos)
        val mp = pc.mainPixels(world) ?: return null
        try {
            val mask = HairSegmenter.mask(ctx, mp.image) ?: return null
            return HairSplit.label(mesh.idx, mesh.vCount, mp.x, mp.y, mp.vis, mp.back, mask, mp.image.width, mp.image.height)
        } finally { mp.image.recycle() }
    }

    /** capelli.bin: impronta del modello + un byte per triangolo (1 = capelli), per i 3MF esportati dopo. */
    private fun saveHair(dir: File, mesh: Mesh, tri: BooleanArray) {
        val head = (meshPrint(mesh) + "\n").toByteArray()
        File(dir, "capelli.bin").outputStream().use { o -> o.write(head); o.write(ByteArray(tri.size) { if (tri[it]) 1 else 0 }) }
    }

    /** Capelli salvati per questo modello, se il modello non è cambiato da allora (Correggi riscrive tutto). */
    private fun loadHair(id: String, m: Mesh): BooleanArray? {
        val b = runCatching { store.file(id, "capelli.bin").takeIf { it.exists() }?.readBytes() }.getOrNull() ?: return null
        val nl = b.indexOf('\n'.code.toByte()); if (nl < 0) return null
        if (String(b, 0, nl) != meshPrint(m) || b.size - nl - 1 != m.tCount) return null
        return BooleanArray(m.tCount) { b[nl + 1 + it].toInt() != 0 }
    }

    private fun saveTexTransform(dir: File, toPrint: (FloatArray) -> FloatArray, n: Int, sgMode: Boolean, mesh: Mesh, straight: Boolean) {
        val o = toPrint(floatArrayOf(0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f))
        // colonne della matrice avanti
        val m = DoubleArray(9)
        for (c in 0..2) for (r in 0..2) m[r * 3 + c] = (o[(c + 1) * 3 + r] - o[r]).toDouble()
        val det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
        require(kotlin.math.abs(det) > 1e-12) { "trasformazione degenere" }
        val inv = doubleArrayOf(
            (m[4] * m[8] - m[5] * m[7]) / det, (m[2] * m[7] - m[1] * m[8]) / det, (m[1] * m[5] - m[2] * m[4]) / det,
            (m[5] * m[6] - m[3] * m[8]) / det, (m[0] * m[8] - m[2] * m[6]) / det, (m[2] * m[3] - m[0] * m[5]) / det,
            (m[3] * m[7] - m[4] * m[6]) / det, (m[1] * m[6] - m[0] * m[7]) / det, (m[0] * m[4] - m[1] * m[3]) / det)
        val js = JSONObject().put("n", n).put("sg", sgMode).put("impronta", meshPrint(mesh)).put("dritta", straight)
            .put("inv", JSONArray(inv.toList())).put("o", JSONArray(listOf(o[0].toDouble(), o[1].toDouble(), o[2].toDouble())))
        File(dir, "texfoto.json").writeText(js.toString())
    }

    /** Impronta del modello (vertici e ingombro): cambia se il modello viene corretto dopo la generazione. */
    private fun meshPrint(m: Mesh): String {
        val (mn, mx) = m.bounds()
        return "${m.vCount}:" + (mn + mx).joinToString(",") { "%.3f".format(java.util.Locale.ROOT, it) }
    }

    /**
     * Per la texture del GLB: funzione (punti in mm, colori di base) → colori presi pixel per pixel dalle foto vere.
     * null se il lavoro non ha le foto o la trasformazione (lavori vecchi), o se nessuna foto si allinea.
     */
    private fun photoTexelColor(id: String, full: Mesh, show: (String) -> Unit): ((FloatArray, FloatArray) -> FloatArray)? {
        val dir = store.dir(id)
        val tf = File(dir, "texfoto.json").takeIf { it.exists() } ?: return null
        val col = full.col ?: return null
        val js = JSONObject(tf.readText())
        // «Correggi» (quota, base, orientamento) riscrive il modello: la trasformazione salvata non vale più
        if (js.optString("impronta") != meshPrint(full)) return null
        val inv = FloatArray(9) { js.getJSONArray("inv").getDouble(it).toFloat() }
        val o = FloatArray(3) { js.getJSONArray("o").getDouble(it).toFloat() }
        val toWorld: (FloatArray) -> FloatArray = { mm ->
            val w = FloatArray(mm.size)
            for (v in 0 until mm.size / 3) {
                val x = mm[v * 3] - o[0]; val y = mm[v * 3 + 1] - o[1]; val z = mm[v * 3 + 2] - o[2]
                for (r in 0..2) w[v * 3 + r] = inv[r * 3] * x + inv[r * 3 + 1] * y + inv[r * 3 + 2] * z
            }
            w
        }
        show("Allineo le foto per la texture…")
        val pc = photoColorizer(dir, js.getInt("n"), js.optBoolean("sg")) ?: return null
        val world = toWorld(full.pos)
        pc.prime(world, col)
        if (js.optBoolean("dritta")) pc.straighten()
        // stessa vista fine del modello: con le normali già calcolate, se ci sono
        runCatching {
            val f = File(dir, "normali.bin")
            if (f.exists()) pc.refineMain(world, it.nik.foto3d.mesh.Sculpt.vertexNormals(Mesh(world, full.idx)), NormalMap.unpack(TripoEngine.loadFloats(f)))
        }
        val sampler = pc.texelSampler(world, col) ?: return null
        return { mm, base -> sampler(toWorld(mm), base) }
    }

    /**
     * Esporta: «leggero» (facce a scelta, STL+3MF), oppure OBJ / PLY con i colori per Blender, ZBrush, giochi.
     * Poi apre la condivisione. faces = null → mesh completa.
     */
    fun export(id: String, format: String, faces: Int?, open: (Intent) -> Unit) {
        val j = jobs[id] ?: return
        exportBusy = true
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val full = Mesh.load((if (format == "glb") plainFile(id) else null) ?: store.file(id, "preview.bin"))
                if (whiteFinish) full.col = FloatArray(full.pos.size) { WHITE }
                val m = if (faces != null) Light.decimate(full, faces) else full
                if (format == "glb") {
                    // texture dal modello pieno: il leggero tiene il dettaglio del colore, e si vede colorato ovunque
                    val size = if (m.tCount <= 60_000) 2048 else 4096
                    // ogni pixel della texture dal suo pixel della foto (piena risoluzione), dove le foto lo vedono
                    val fromPhoto = if (whiteFinish || !photoColors) null
                        else runCatching { photoTexelColor(id, full) { s -> viewModelScope.launch(Dispatchers.Main) { toast = s } } }.getOrNull()
                    val at = Textured.bake(m, full, size, fromPhoto)
                    val png = java.io.ByteArrayOutputStream().also { bo ->
                        Bitmap.createBitmap(at.argb, size, size, Bitmap.Config.ARGB_8888).compress(Bitmap.CompressFormat.PNG, 100, bo)
                    }.toByteArray()
                    val f = store.file(id, "modello${if (faces != null) "_${faces / 1000}k" else ""}${if (whiteFinish) "_bianco" else ""}.glb")
                    // occhi, naso e bocca veri anche qui: la pelle nuova prende i colori dalla foto, come la texture
                    val eyes = if (realFaces && !whiteFinish) runCatching { layered(m, mainPhotoOf(id), fromPhoto) { s -> viewModelScope.launch(Dispatchers.Main) { toast = s } } }.getOrNull() else null
                    if (eyes != null) LayeredGlb.write(eyes, f, j.name, at, png, ::jpeg) else Textured.writeGlb(m, at, png, f, j.name)
                    val intent = shareFile(id, f, "model/gltf-binary", "Invia GLB con texture (${m.tCount / 1000}k facce) a…")
                    withContext(Dispatchers.Main) { exportBusy = false; intent?.let(open) }
                    return@launch
                }
                val tag = if (faces != null) "_${faces / 1000}k" else ""
                val f = store.file(id, "modello$tag${if (whiteFinish && format in setOf("obj", "ply")) "_bianco" else ""}.$format")
                when (format) {
                    "stl" -> MeshIO.writeStl(m, f)
                    "3mf" -> MeshIO.write3mf(m, f, j.name, if (m === full) loadHair(id, full) else null)
                    "obj" -> Light.writeObj(m, f, j.name)
                    "ply" -> Light.writePly(m, f)
                }
                val mime = mapOf("stl" to "model/stl", "3mf" to "model/3mf", "obj" to "model/obj", "ply" to "application/octet-stream")[format]!!
                val intent = shareFile(id, f, mime, "Invia ${format.uppercase()}${if (faces != null) " leggero (${m.tCount / 1000}k facce)" else ""} a…")
                withContext(Dispatchers.Main) { exportBusy = false; intent?.let(open) }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) { exportBusy = false; toast = "Esportazione non riuscita: ${e.message}" }
            }
        }
    }

    // ------------------------------------------------------------------ miglioratore di mesh (offline, tipo «remesh» di Meshy)
    var fixSrc by mutableStateOf<Uri?>(null)
        private set
    var fixName by mutableStateOf("")
        private set
    var fixRes by mutableStateOf(prefs.getInt("fixRes", 192))
        private set
    fun updateFixRes(v: Int) { fixRes = v; prefs.edit().putInt("fixRes", v).apply() }
    var fixSmooth by mutableStateOf(prefs.getInt("fixSmooth", 0))
        private set
    fun updateFixSmooth(v: Int) { fixSmooth = v; prefs.edit().putInt("fixSmooth", v).apply() }
    var fixRemesh by mutableStateOf(prefs.getBoolean("fixRemesh", true))
        private set
    fun updateFixRemesh(v: Boolean) { fixRemesh = v; prefs.edit().putBoolean("fixRemesh", v).apply() }
    var fixIslands by mutableStateOf(prefs.getBoolean("fixIslands", true))
        private set
    fun updateFixIslands(v: Boolean) { fixIslands = v; prefs.edit().putBoolean("fixIslands", v).apply() }
    /** Triangoli finali (0 = tutti quelli della griglia). */
    var fixTarget by mutableStateOf(prefs.getInt("fixTarget", 0))
        private set
    fun updateFixTarget(v: Int) { fixTarget = v; prefs.edit().putInt("fixTarget", v).apply() }

    /** Apre il miglioratore già caricato con il modello di un lavoro (con i colori, se ci sono). */
    fun fixFromJob(id: String) {
        val j = jobs[id] ?: return
        val f = listOf("preview.bin", "modello.stl").map { store.file(id, it) }.firstOrNull { it.exists() } ?: run {
            toast = "Questo lavoro non ha ancora un modello"; return
        }
        fixSrc = Uri.fromFile(f); fixOut = null; fixNotes = emptyList(); fixStep = ""
        fixName = "${safeName(j)}.${if (f.extension == "bin") "stl" else f.extension}"
        // la foto del lavoro è già pronta per il confronto
        cmpReset(store.file(id, "input_0.jpg").takeIf { it.exists() }?.let { Uri.fromFile(it) })
        screen = Screen.MeshFix
        fixAnalyze()
    }
    var fixBusy by mutableStateOf<Float?>(null)
    var fixStep by mutableStateOf("")
    var fixNotes by mutableStateOf<List<String>>(emptyList())
    /** Cartella con i risultati dell'ultima passata (STL, 3MF, GLB, OBJ). */
    var fixOut by mutableStateOf<File?>(null)
        private set

    fun fixPick(uri: Uri) {
        fixSrc = uri; fixOut = null; fixNotes = emptyList(); fixStep = ""
        fixName = runCatching {
            ctx.contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull() ?: uri.lastPathSegment?.substringAfterLast('/') ?: "modello"
        cmpReset(null)
        fixAnalyze()
    }

    // ------------------------------------------------------------------ Clean Studio: diagnosi, prima/dopo, differenze
    /** Buchi da chiudere nella riparazione mirata (senza rifare la superficie). */
    var fixHoles by mutableStateOf(prefs.getInt("fixHoles", MeshRepair.HOLES_SMALL))
        private set
    fun updateFixHoles(v: Int) { fixHoles = v; prefs.edit().putInt("fixHoles", v).apply() }
    /** Diagnosi del file scelto e della mesh pulita. */
    var fixCheckIn by mutableStateOf<List<String>>(emptyList())
        private set
    var fixCheckOut by mutableStateOf<List<String>>(emptyList())
        private set
    var fixProblemsIn by mutableStateOf(-1)
        private set
    var fixDevLines by mutableStateOf<List<String>>(emptyList())
        private set
    var fixAnalyzing by mutableStateOf(false)
        private set
    /** Visore: 0 = prima, 1 = dopo, 2 = mappa delle differenze. */
    var fixView by mutableStateOf(0)
    /** Cambia quando cambiano le mesh caricate (il visore si ricarica). */
    var fixMeshVersion by mutableStateOf(0)
        private set
    private var fixInMesh: Mesh? = null
    private var fixOutMesh: Mesh? = null
    private var fixHeat: FloatArray? = null
    val fixHasOut get() = fixMeshVersion >= 0 && fixOutMesh != null

    /** La mesh da mostrare nel visore di Clean Studio. */
    fun fixShown(): Mesh? {
        fixMeshVersion  // letto: il visore si aggiorna quando cambia
        return when (fixView) {
            0 -> fixInMesh
            1 -> fixOutMesh ?: fixInMesh
            else -> fixOutMesh?.let { m -> fixHeat?.let { Mesh(m.pos, m.idx, it) } } ?: fixInMesh
        }
    }

    /** Legge il file appena scelto e fa la diagnosi (in sottofondo). */
    private fun fixAnalyze() {
        val uri = fixSrc ?: return
        val name = fixName
        fixInMesh = null; fixOutMesh = null; fixHeat = null
        fixCheckIn = emptyList(); fixCheckOut = emptyList(); fixDevLines = emptyList(); fixProblemsIn = -1
        fixView = 0; fixMeshVersion++
        fixAnalyzing = true; fixStep = "Leggo e controllo il file…"
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val m = withContext(Dispatchers.IO) { fixRead(uri, name) }
                val r = MeshCheck.analyze(m)
                withContext(Dispatchers.Main) {
                    if (fixSrc != uri) return@withContext
                    fixInMesh = m; fixCheckIn = r.lines(); fixProblemsIn = r.problems
                    fixAnalyzing = false; fixStep = ""; fixMeshVersion++
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) {
                    fixAnalyzing = false
                    fixStep = if (e is OutOfMemoryError) "File troppo grande per la memoria del telefono" else "Non riesco a leggere il file: ${e.message}"
                }
            }
        }
    }

    /** Legge il file scelto (STL, OBJ, PLY, GLB/glTF in zip, 3MF). */
    private fun fixRead(uri: Uri, name: String): Mesh {
        // modello di un lavoro: la mesh interna, con i colori
        if (uri.scheme == "file" && uri.path?.endsWith(".bin") == true) return Mesh.load(File(uri.path!!))
        val bytes = ctx.contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: throw java.io.IOException("Non riesco ad aprire il file")
        val low = name.lowercase()
        return when {
            low.endsWith(".glb") || low.endsWith(".gltf") || low.endsWith(".zip") ||
                (bytes.size > 4 && bytes[0] == 'g'.code.toByte() && bytes[1] == 'l'.code.toByte() && bytes[2] == 'T'.code.toByte()) ->
                Gltf.read(bytes, { b ->
                    val o = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
                    android.graphics.BitmapFactory.decodeByteArray(b, 0, b.size, o)
                    var sm = 1; while (maxOf(o.outWidth, o.outHeight) / sm > 1024) sm *= 2
                    android.graphics.BitmapFactory.decodeByteArray(b, 0, b.size, android.graphics.BitmapFactory.Options().apply { inSampleSize = sm })
                        ?.let { bmp -> IntArray(bmp.width * bmp.height).also { px -> bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height) }
                            .let { px -> Triple(bmp.width, bmp.height, px) } }
                })
            low.endsWith(".3mf") -> Library.import(name, bytes.inputStream())
            else -> MeshRead.read(bytes, name)
        }
    }

    fun fixRun() {
        val uri = fixSrc ?: return
        if (fixBusy != null) return
        val name = fixName
        // fixSmooth: 0 = fedele, 1..6 = Taubin, -1/-2 = pulita tenendo gli spigoli (leggera/forte)
        val opts = MeshImprove.Options(
            res = fixRes, minIslandPct = if (fixIslands) 1f else 0f, remesh = fixRemesh, smooth = maxOf(fixSmooth, 0), sharpen = true,
            denoise = if (fixSmooth < 0) -fixSmooth else 0, targetTris = fixTarget, holes = fixHoles)
        fixBusy = 0f; fixStep = "Leggo il file…"; fixNotes = emptyList(); fixOut = null
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val t0 = System.currentTimeMillis()
                val input = fixInMesh ?: withContext(Dispatchers.IO) { fixRead(uri, name) }
                // memoria: griglia (campo + voti) e un margine per le mesh grandi
                val needMb = opts.res.toLong() * opts.res * opts.res * 6 / 1_000_000 + input.tCount.toLong() * 60 / 1_000_000
                awaitMemory(needMb, "") { msg -> viewModelScope.launch(Dispatchers.Main) { fixStep = msg } }
                val res = MeshImprove.run(input, opts) { st, p ->
                    viewModelScope.launch(Dispatchers.Main) { fixStep = st; fixBusy = p * 0.85f }
                }
                // diagnosi del risultato e quanto è cambiata la forma (mappa a colori)
                withContext(Dispatchers.Main) { fixStep = "Misuro quanto è cambiata la forma…"; fixBusy = 0.88f }
                val check = MeshCheck.analyze(res.mesh)
                val dev = MeshDeviation.compare(input, res.mesh)
                val heat = MeshDeviation.heat(dev.perVertex, dev.scale)
                withContext(Dispatchers.Main) { fixStep = "Salvo i file…" }
                val base = name.substringBeforeLast('.').replace(Regex("[^\\p{L}\\p{N} _-]"), "_").take(40).ifBlank { "modello" } + "_migliorata"
                val dir = File(ctx.filesDir, "migliorate/" + System.currentTimeMillis()).apply { mkdirs() }
                val m = res.mesh
                MeshIO.writeStl(m, File(dir, "$base.stl"))
                runCatching { MeshIO.write3mf(m, File(dir, "$base.3mf"), base) }
                val eyes = colorGlb(m, File(dir, "$base.glb"), base, cmpPhoto) { st -> viewModelScope.launch(Dispatchers.Main) { fixStep = st } }
                runCatching { ScanExport.writeObj(m, File(dir, "$base.obj")) }
                val secs = ((System.currentTimeMillis() - t0) / 1000).toInt()
                withContext(Dispatchers.Main) {
                    fixOut = dir; fixBusy = null
                    fixNotes = res.notes + listOfNotNull(eyes)
                    fixInMesh = input; fixOutMesh = m; fixHeat = heat
                    fixCheckOut = check.lines(); fixDevLines = dev.lines()
                    fixView = 1; fixMeshVersion++
                    fixStep = "Fatto in ${fmtTime(secs)}"
                    if (cmpRes != null) cmpRefresh()
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) {
                    fixBusy = null
                    fixStep = if (e is OutOfMemoryError) "Memoria insufficiente: scegli un dettaglio più basso" else "Errore: ${e.message}"
                }
            }
        }
    }

    /** Il GLB del modello pulito: se c'è un viso, occhi, naso e bocca veri si rimettono sulla superficie nuova. Ritorna cosa ha fatto. */
    private fun colorGlb(m: Mesh, f: File, name: String, photo: Uri?, show: (String) -> Unit): String? {
        val r = if (realFaces) runCatching { layered(m, photo?.let { runCatching { Segmenter.decode(ctx, it, 2048) }.getOrNull() }, show = show) }.getOrNull() else null
        if (r != null && runCatching { LayeredGlb.write(r, f, name, encode = ::jpeg) }.isSuccess) return "Nel GLB: ${r.note!!.replaceFirstChar { it.lowercase() }}."
        runCatching { ScanExport.writeGlb(m, f) }
        return null
    }

    // ------------------------------------------------------------------ Statua: forma pulita e definita
    var stSrc by mutableStateOf<Uri?>(null)
        private set
    var stName by mutableStateOf("")
        private set
    /** 0 = leggera, 1 = media, 2 = forte */
    var stLevel by mutableStateOf(prefs.getInt("stLevel", 1))
        private set
    fun updateStLevel(v: Int) { stLevel = v; prefs.edit().putInt("stLevel", v).apply() }
    /** Pulizia: 0 = fine (tiene di più), 1 = media, 2 = forte (via anche le pieghe piccole) */
    var stClean by mutableStateOf(prefs.getInt("stClean", 1))
        private set
    fun updateStClean(v: Int) { stClean = v; prefs.edit().putInt("stClean", v).apply() }
    var stRes by mutableStateOf(prefs.getInt("stRes", 256))
        private set
    fun updateStRes(v: Int) { stRes = v; prefs.edit().putInt("stRes", v).apply() }
    var stBusy by mutableStateOf<Float?>(null)
        private set
    var stStep by mutableStateOf("")
        private set
    var stNotes by mutableStateOf<List<String>>(emptyList())
        private set
    var stDevLines by mutableStateOf<List<String>>(emptyList())
        private set
    /** Visore: 0 = prima, 1 = dopo, 2 = differenze */
    var stView by mutableStateOf(0)
    var stMeshVersion by mutableStateOf(0)
        private set
    var stOut by mutableStateOf<File?>(null)
        private set
    private var stInMesh: Mesh? = null
    private var stOutMesh: Mesh? = null
    private var stHeat: FloatArray? = null
    val stHasOut get() = stMeshVersion >= 0 && stOutMesh != null

    fun stShown(): Mesh? {
        stMeshVersion
        return when (stView) {
            0 -> stInMesh
            1 -> stOutMesh ?: stInMesh
            else -> stOutMesh?.let { m -> stHeat?.let { Mesh(m.pos, m.idx, it) } } ?: stInMesh
        }
    }

    private var stPhoto: Uri? = null      // la foto del lavoro da cui viene il modello, per gli occhi
    private fun stLoad(uri: Uri, name: String, photo: Uri? = null) {
        stPhoto = photo; stSrc = uri; stName = name; stOut = null; stNotes = emptyList(); stDevLines = emptyList()
        stInMesh = null; stOutMesh = null; stHeat = null; stView = 0; stMeshVersion++
        stStep = "Leggo il file…"
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val m = withContext(Dispatchers.IO) { fixRead(uri, name) }
                withContext(Dispatchers.Main) {
                    if (stSrc != uri) return@withContext
                    stInMesh = m; stMeshVersion++
                    stStep = "${"%,d".format(m.tCount)} triangoli: scegli quanto e premi «Fai la statua»."
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) {
                    stStep = if (e is OutOfMemoryError) "File troppo grande per la memoria del telefono" else "Non riesco a leggere il file: ${e.message}"
                }
            }
        }
    }

    fun stPick(uri: Uri) {
        val name = runCatching {
            ctx.contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull() ?: uri.lastPathSegment?.substringAfterLast('/') ?: "modello"
        stLoad(uri, name)
    }

    /** Apre la Statua con il modello di un lavoro. */
    fun stFromJob(id: String) {
        val j = jobs[id] ?: return
        val f = listOf("preview.bin", "modello.stl").map { store.file(id, it) }.firstOrNull { it.exists() } ?: run {
            toast = "Questo lavoro non ha ancora un modello"; return
        }
        screen = Screen.Statue
        stLoad(Uri.fromFile(f), "${safeName(j)}.${if (f.extension == "bin") "stl" else f.extension}", store.file(id, "input_0.jpg").takeIf { it.exists() }?.let { Uri.fromFile(it) })
    }

    fun stRun() {
        val uri = stSrc ?: return
        if (stBusy != null) return
        val name = stName
        val base = when (stLevel) { 0 -> Statue.Options.LEGGERA; 2 -> Statue.Options.FORTE; else -> Statue.Options.MEDIA }
        val o = Statue.Options(res = stRes, pulizia = when (stClean) { 0 -> 0.008f; 2 -> 0.018f; else -> 0.012f },
            scala = base.scala, definizione = base.definizione, piani = base.piani, pieghe = base.pieghe)
        stBusy = 0f; stStep = "Preparo…"; stNotes = emptyList(); stOut = null
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val t0 = System.currentTimeMillis()
                val input = stInMesh ?: withContext(Dispatchers.IO) { fixRead(uri, name) }
                val needMb = o.res.toLong() * o.res * o.res * 6 / 1_000_000 + input.tCount.toLong() * 80 / 1_000_000
                awaitMemory(needMb, "") { msg -> viewModelScope.launch(Dispatchers.Main) { stStep = msg } }
                val res = Statue.run(input, o) { st, p -> viewModelScope.launch(Dispatchers.Main) { stStep = st; stBusy = p * 0.85f } }
                withContext(Dispatchers.Main) { stStep = "Misuro quanto è cambiata la forma…"; stBusy = 0.88f }
                val dev = MeshDeviation.compare(input, res.mesh)
                val heat = MeshDeviation.heat(dev.perVertex, dev.scale)
                withContext(Dispatchers.Main) { stStep = "Salvo i file…" }
                val fileBase = name.substringBeforeLast('.').replace(Regex("[^\\p{L}\\p{N} _-]"), "_").take(40).ifBlank { "modello" } + "_statua"
                val dir = File(ctx.filesDir, "statue/" + System.currentTimeMillis()).apply { mkdirs() }
                val m = res.mesh
                MeshIO.writeStl(m, File(dir, "$fileBase.stl"))
                runCatching { MeshIO.write3mf(m, File(dir, "$fileBase.3mf"), fileBase) }
                val eyes = colorGlb(m, File(dir, "$fileBase.glb"), fileBase, stPhoto) { st -> viewModelScope.launch(Dispatchers.Main) { stStep = st } }
                runCatching { ScanExport.writeObj(m, File(dir, "$fileBase.obj")) }
                val secs = ((System.currentTimeMillis() - t0) / 1000).toInt()
                withContext(Dispatchers.Main) {
                    stOut = dir; stBusy = null; stNotes = res.notes + listOfNotNull(eyes)
                    stInMesh = input; stOutMesh = m; stHeat = heat; stDevLines = dev.lines()
                    stView = 1; stMeshVersion++
                    stStep = "Fatto in ${fmtTime(secs)}" + if (!res.watertight) " · attenzione: superficie non chiusa" else ""
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) {
                    stBusy = null
                    stStep = if (e is OutOfMemoryError) "Memoria insufficiente: scegli un dettaglio più basso" else "Errore: ${e.message}"
                }
            }
        }
    }

    fun stFile(ext: String): File? = stOut?.listFiles()?.firstOrNull { it.extension.equals(ext, true) }

    fun stShare(ext: String): Intent? {
        val f = stFile(ext) ?: return null
        val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", f)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = when (ext) { "3mf" -> "model/3mf"; "glb" -> "model/gltf-binary"; "obj" -> "model/obj"; else -> "model/stl" }
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(send, "Invia ${ext.uppercase()} a…")
    }

    fun stSave() {
        val dir = stOut ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val saved = ArrayList<String>()
            for (f in dir.listFiles().orEmpty().sortedBy { it.extension }) {
                val cv = ContentValues().apply {
                    put(MediaStore.Downloads.DISPLAY_NAME, f.name)
                    put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                    put(MediaStore.Downloads.RELATIVE_PATH, "Download/Foto3D/Statue")
                }
                runCatching {
                    val u = ctx.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv) ?: return@runCatching
                    ctx.contentResolver.openOutputStream(u)?.use { out -> f.inputStream().use { it.copyTo(out) } }
                    saved.add(f.extension.uppercase())
                }
            }
            withContext(Dispatchers.Main) {
                toast = if (saved.isEmpty()) "Salvataggio non riuscito" else "Salvati in Download/Foto3D/Statue: ${saved.joinToString()}"
            }
        }
    }

    // ------------------------------------------------------------------ Clean Studio: confronto con la foto
    var cmpPhoto by mutableStateOf<Uri?>(null)
        private set
    var cmpBusy by mutableStateOf<Float?>(null)
        private set
    var cmpStep by mutableStateOf("")
        private set
    /** Foto (soggetto su fondo scuro), modello ombreggiato nella stessa posa, mappa delle differenze. */
    var cmpRef by mutableStateOf<ImageBitmap?>(null)
        private set
    var cmpModel by mutableStateOf<ImageBitmap?>(null)
        private set
    var cmpDiff by mutableStateOf<ImageBitmap?>(null)
        private set
    var cmpLines by mutableStateOf<List<String>>(emptyList())
        private set
    /** Quale mesh si sovrappone: 0 = originale, 1 = pulita. */
    var cmpWhich by mutableStateOf(1)
        private set
    private var cmpRes: Pair<IntArray, IntArray>? = null   // pixel del soggetto (ARGB) e lato w, h
    private var cmpPose: PhotoMatch.Pose? = null

    private fun cmpReset(photo: Uri?) {
        cmpPhoto = photo; cmpRes = null; cmpPose = null
        cmpRef = null; cmpModel = null; cmpDiff = null; cmpLines = emptyList(); cmpStep = ""
    }

    /** Sceglie la foto di riferimento: scontorno del soggetto e ricerca automatica della posa. */
    fun cmpPick(uri: Uri) { cmpReset(uri); cmpRun(true) }

    fun cmpUseWhich(i: Int) { if (cmpWhich == i) return; cmpWhich = i; if (cmpRes != null) cmpRefresh() }

    /** Ritocco a mano della posa (gradi); [flip] gira di 180°, [nextUp] cambia l'asse che sta in alto. */
    fun cmpNudge(dYaw: Float, dPitch: Float, nextUp: Boolean = false) {
        val p = cmpPose ?: return
        cmpPose = PhotoMatch.Pose(if (nextUp) (p.up + 1) % 6 else p.up, ((p.yaw + dYaw) % 360f + 360f) % 360f, (p.pitch + dPitch).coerceIn(-85f, 85f))
        cmpRefresh()
    }

    fun cmpAuto() { if (cmpPhoto != null) { cmpPose = null; cmpRun(true) } }

    private fun cmpRefresh() = cmpRun(false)

    private fun cmpRun(fit: Boolean) {
        val uri = cmpPhoto ?: return
        val inMesh = fixInMesh ?: run { cmpStep = "Prima scegli il file 3D"; return }
        if (cmpBusy != null) return
        cmpBusy = 0f; cmpStep = if (cmpRes == null) "Scontorno il soggetto della foto…" else "Disegno il confronto…"
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val sub = cmpRes ?: run {
                    val photo = if (uri.scheme == "file") Segmenter.decode(File(uri.path!!), 1280) else Segmenter.decode(ctx, uri, 1280)
                    val all = Segmenter.subjects(photo).all ?: throw IllegalStateException("Nella foto non trovo un soggetto da confrontare")
                    val k = 640f / maxOf(all.width, all.height)
                    val b = if (k < 1f) Bitmap.createScaledBitmap(all, (all.width * k).toInt().coerceAtLeast(1), (all.height * k).toInt().coerceAtLeast(1), true) else all
                    val px = IntArray(b.width * b.height); b.getPixels(px, 0, b.width, 0, 0, b.width, b.height)
                    (px to intArrayOf(b.width, b.height)).also { cmpRes = it }
                }
                val (px, wh) = sub
                val w = wh[0]; val h = wh[1]
                val out = fixOutMesh
                val known = cmpPose
                val pose: PhotoMatch.Pose = if (!fit && known != null) known else {
                    withContext(Dispatchers.Main) { cmpStep = "Cerco la posa in cui il modello combacia con la foto…"; cmpBusy = 0.1f }
                    val mask = PhotoMatch.Mask(w, h, BooleanArray(w * h) { (px[it] ushr 24) > 127 })
                    PhotoMatch.fit(inMesh, mask) { p -> viewModelScope.launch(Dispatchers.Main) { cmpBusy = 0.1f + 0.75f * p } }.pose
                        .also { cmpPose = it }
                }
                withContext(Dispatchers.Main) { cmpStep = "Disegno il confronto…"; cmpBusy = 0.9f }
                val cIn = PhotoMatch.compare(inMesh, pose, px, w, h)
                val cOut = out?.let { PhotoMatch.compare(it, pose, px, w, h) }
                val shown = if (cmpWhich == 1 && cOut != null) cOut else cIn
                fun bmp(a: IntArray) = Bitmap.createBitmap(a, w, h, Bitmap.Config.ARGB_8888).asImageBitmap()
                // foto su fondo scuro, come la mappa delle differenze
                val ref = IntArray(w * h) {
                    val c = px[it]; val a = (c ushr 24) / 255f
                    fun ch(sh: Int) = (((c shr sh) and 255) * a + 34f * (1 - a)).toInt().coerceIn(0, 255)
                    (0xFF shl 24) or (ch(16) shl 16) or (ch(8) shl 8) or ch(0)
                }
                fun pc(x: Float) = "%.1f%%".format(Locale.ITALY, x * 100f)
                fun line(t: String, c: PhotoMatch.Compare) = "$t: combacia ${pc(c.iou)} · manca ${pc(c.missing)} · in più ${pc(c.extra)}"
                val lines = ArrayList<String>()
                lines.add(line("Originale", cIn))
                if (cOut != null) {
                    lines.add(line("Pulita", cOut))
                    val d = (cOut.iou - cIn.iou) * 100f
                    lines.add(when {
                        d > 0.3f -> "La pulizia avvicina il modello alla foto (+%.1f punti).".format(Locale.ITALY, d)
                        d < -0.3f -> "La pulizia allontana il modello dalla foto (%.1f punti): prova un'impostazione più fedele.".format(Locale.ITALY, d)
                        else -> "La pulizia non cambia la sagoma rispetto alla foto."
                    })
                }
                lines.add("Posa: asse ${listOf("+Z", "+Y", "−Z", "−Y", "+X", "−X")[pose.up]} in alto, giro %.0f°, inclinazione %.0f°".format(Locale.ITALY, pose.yaw, pose.pitch))
                withContext(Dispatchers.Main) {
                    if (cmpPhoto != uri) return@withContext
                    cmpRef = bmp(ref); cmpModel = bmp(shown.model); cmpDiff = bmp(shown.diff)
                    cmpLines = lines; cmpBusy = null; cmpStep = ""
                }
            } catch (e: Throwable) {
                withContext(Dispatchers.Main) {
                    cmpBusy = null
                    cmpStep = if (e is OutOfMemoryError) "Memoria insufficiente per il confronto" else "Confronto non riuscito: ${e.message}"
                }
            }
        }
    }

    fun fixFile(ext: String): File? = fixOut?.listFiles()?.firstOrNull { it.extension.equals(ext, true) }

    fun fixShare(ext: String): Intent? {
        val f = fixFile(ext) ?: return null
        val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", f)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = when (ext) { "3mf" -> "model/3mf"; "glb" -> "model/gltf-binary"; "obj" -> "model/obj"; else -> "model/stl" }
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(send, "Invia ${ext.uppercase()} a…")
    }

    fun fixSave() {
        val dir = fixOut ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val saved = ArrayList<String>()
            for (f in dir.listFiles().orEmpty().sortedBy { it.extension }) {
                val cv = ContentValues().apply {
                    put(MediaStore.Downloads.DISPLAY_NAME, f.name)
                    put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                    put(MediaStore.Downloads.RELATIVE_PATH, "Download/Foto3D/Migliorate")
                }
                runCatching {
                    val u = ctx.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv) ?: return@runCatching
                    ctx.contentResolver.openOutputStream(u)?.use { out -> f.inputStream().use { it.copyTo(out) } }
                    saved.add(f.extension.uppercase())
                }
            }
            withContext(Dispatchers.Main) {
                toast = if (saved.isEmpty()) "Salvataggio non riuscito" else "Salvati in Download/Foto3D/Migliorate: ${saved.joinToString()}"
            }
        }
    }

    fun saveToDownloads(id: String) {
        val j = jobs[id] ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val saved = ArrayList<String>()
            for (ext in listOf("3mf", "stl")) {
                val src = store.file(id, "modello.$ext").takeIf { it.exists() } ?: continue
                val name = "${safeName(j)}.$ext"
                val cv = ContentValues().apply {
                    put(MediaStore.Downloads.DISPLAY_NAME, name)
                    put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                    put(MediaStore.Downloads.RELATIVE_PATH, "Download/Foto3D")
                }
                runCatching {
                    val uri = ctx.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv) ?: return@runCatching
                    ctx.contentResolver.openOutputStream(uri)?.use { out -> src.inputStream().use { it.copyTo(out) } }
                    saved.add(name)
                }
            }
            withContext(Dispatchers.Main) {
                toast = if (saved.isEmpty()) "Salvataggio non riuscito" else "Salvati in Download/Foto3D: ${saved.joinToString()}"
            }
        }
    }

    companion object {
        /** griglia di ogni testa generata a parte (8·m + 1): rimpicciolita, la sua cella sta sotto quella del gruppo */
        const val HEAD_RES = 193
        /** Il modello a colori nel risultato del server (post.finish). */
        private const val SKIN = "modello_colori.glb"
        /** Modello a colori con occhi, naso e bocca veri, fatto dal telefono. */
        private const val FACES = "modello_viso"
        private const val PLAIN = "senza_viso.bin"          // il modello prima di fonderci occhi, naso e bocca
        /** Bianco PLA: non 1.0, altrimenti in luce piena il modello «brucia» e non si leggono i dettagli. */
        const val WHITE = 0.93f
        /** Prefisso del formato originale nella descrizione EXIF della copia JPEG. */
        private const val SRC_PREFIX = "Foto3D origine "
        /** ISO: nell'EXIF 2.3 si chiama PhotographicSensitivity, ma il tag (0x8827) e il nome nell'ExifInterface di Android restano questi. */
        private const val ISO_TAG = "ISOSpeedRatings"
        /** Dati dello scatto copiati dall'originale: servono a leggere il rapporto (rumore, flash). */
        private val SHOT_TAGS = arrayOf(
            ISO_TAG, android.media.ExifInterface.TAG_EXPOSURE_TIME,
            android.media.ExifInterface.TAG_F_NUMBER, android.media.ExifInterface.TAG_FLASH)
        /** Tempo che manca arrotondato (a 10 s sotto i 2 minuti, poi al minuto): non balla a ogni aggiornamento. */
        fun roundEta(s: Int) = if (s < 120) ((s + 9) / 10) * 10 else ((s + 59) / 60) * 60
        fun fmtTime(s: Int) = if (s < 60) "$s s" else "${s / 60} min ${(s % 60).toString().padStart(2, '0')} s"
    }
}
