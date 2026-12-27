package it.nik.foto3d

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.lifecycle.ViewModelProvider
import androidx.core.content.IntentCompat
import it.nik.foto3d.ui.App
import it.nik.foto3d.ui.Foto3DTheme

class MainActivity : ComponentActivity() {
    // un solo ViewModel per tutto il processo (vedi Foto3DApp): il calcolo sopravvive alla schermata
    private val vm: AppViewModel by lazy {
        ViewModelProvider(application as Foto3DApp, ViewModelProvider.AndroidViewModelFactory.getInstance(application))[AppViewModel::class.java]
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // se l'app si chiude per un errore, il dettaglio resta in un file e si vede al prossimo avvio (Opzioni)
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        if (prev !is CrashLog) Thread.setDefaultUncaughtExceptionHandler(CrashLog(filesDir, prev))
        enableEdgeToEdge()
        if (savedInstanceState == null) handleShare(intent)
        // notifica con l'avanzamento quando l'app è in secondo piano (Android 13+ chiede il permesso; una volta sola)
        if (android.os.Build.VERSION.SDK_INT >= 33) {
            val p = getSharedPreferences("notif", MODE_PRIVATE)
            if (!p.getBoolean("chiesto", false) &&
                checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
                p.edit().putBoolean("chiesto", true).apply()
                requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 41)
            }
        }
        setContent { Foto3DTheme { App(vm) } }
    }

    override fun onStart() { super.onStart(); inVista = true }
    override fun onStop() { inVista = false; super.onStop() }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleShare(intent)
    }

    /** Foto condivise dalla galleria con "Condividi -> Foto3D"; file 3D (Apri con / Condividi) → visore. */
    private fun handleShare(i: Intent?) {
        // dalla notifica «pronto»: il lavoro finito
        i?.getStringExtra(ComputeService.EXTRA_JOB)?.let { id -> if (vm.jobs.containsKey(id)) vm.screen = Screen.Detail(id); return }
        // da ALIAJ: «Apri nel Banco» su un disegno preciso
        if (i?.action == AZIONE_BANCO) {
            vm.openBanco(i.getStringExtra("disegno")?.takeIf { d -> d.matches(Regex("[\\w-]{1,64}")) })
            return
        }
        val single: Uri? = when (i?.action) {
            Intent.ACTION_VIEW -> i.data
            Intent.ACTION_SEND -> IntentCompat.getParcelableExtra(i, Intent.EXTRA_STREAM, Uri::class.java)
            else -> null
        }
        if (single != null) {
            val type = i?.type ?: contentResolver.getType(single) ?: ""
            val nome = displayName(single)
            // disegni e pezzi CAD si aprono nel Banco, le mesh nel visore
            if (nome.substringAfterLast('.', "").lowercase() in setOf("dxf", "step", "stp")) { vm.openBancoFile(single, nome); return }
            if (i?.action == Intent.ACTION_VIEW || !type.startsWith("image/")) {
                vm.openViewer(single, nome)
                return
            }
        }
        val uris: List<Uri> = when (i?.action) {
            Intent.ACTION_SEND -> listOfNotNull(IntentCompat.getParcelableExtra(i, Intent.EXTRA_STREAM, Uri::class.java))
            Intent.ACTION_SEND_MULTIPLE -> IntentCompat.getParcelableArrayListExtra(i, Intent.EXTRA_STREAM, Uri::class.java).orEmpty()
            else -> emptyList()
        }
        if (uris.isNotEmpty()) { vm.pickPhotos(uris); vm.screen = Screen.Home }
    }

    companion object {
        const val AZIONE_BANCO = "it.nik.foto3d.BANCO"
        /** L'app è davanti agli occhi: niente notifica di fine lavoro, si vede già. */
        @Volatile var inVista = false
            private set
    }

    private fun displayName(u: Uri): String {
        var name: String? = null
        runCatching {
            contentResolver.query(u, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) name = c.getString(0)
            }
        }
        return name ?: u.lastPathSegment ?: "modello.stl"
    }
}


/** Scrive l'errore che ha chiuso l'app in files/crash.txt, poi lascia fare ad Android. */
class CrashLog(private val dir: java.io.File, private val next: Thread.UncaughtExceptionHandler?) : Thread.UncaughtExceptionHandler {
    override fun uncaughtException(t: Thread, e: Throwable) {
        runCatching {
            val sw = java.io.StringWriter()
            e.printStackTrace(java.io.PrintWriter(sw))
            java.io.File(dir, "crash.txt").writeText(
                "Foto3D ${it.nik.foto3d.BuildConfig.VERSION_NAME} · ${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL} · Android ${android.os.Build.VERSION.RELEASE}\n" +
                    java.text.SimpleDateFormat("dd/MM/yyyy HH:mm:ss", java.util.Locale.ITALY).format(java.util.Date()) +
                    " · thread ${t.name}\n\n" + sw.toString().take(12000))
        }
        next?.uncaughtException(t, e)
    }
}
