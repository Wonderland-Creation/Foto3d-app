package it.nik.foto3d.engine

import android.app.ActivityManager
import android.content.Context
import android.os.Debug
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Registro della memoria su FILE (diagnosi/memoria.txt del modello): logcat sparisce con il processo quando
 * Android chiude l'app, il file resta. Ogni riga: ora, fase, memoria libera per Android, RSS attuale e di picco
 * del processo, heap nativo. Il file finisce da solo nel «Copia rapporto».
 */
class MemLog(private val file: File, private val ctx: Context) {
    data class Snap(val availMb: Long, val rssMb: Long, val peakMb: Long, val nativeMb: Long)

    fun snap(): Snap {
        val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo(); am.getMemoryInfo(mi)
        val (rss, hwm) = procStatus()
        return Snap(((mi.availMem - mi.threshold) / 1_000_000).coerceAtLeast(0), rss, hwm, Debug.getNativeHeapAllocatedSize() / 1_000_000)
    }

    /** Scrive una riga e la porta subito su disco. Non lancia mai: la diagnosi non deve fermare un calcolo. */
    fun mark(phase: String): Snap? = runCatching {
        val s = snap()
        file.parentFile?.mkdirs()
        val t = SimpleDateFormat("HH:mm:ss", Locale.ITALY).format(Date())
        java.io.FileOutputStream(file, true).use { o ->
            o.write("$t $phase · liberi ${s.availMb} MB · processo ${s.rssMb} MB (picco ${s.peakMb}) · nativo ${s.nativeMb} MB\n".toByteArray())
            o.fd.sync()
        }
        s
    }.getOrNull()

    fun note(text: String) = runCatching {
        file.parentFile?.mkdirs(); file.appendText(text.trimEnd() + "\n")
    }

    companion object {
        /** RSS attuale e di picco (VmRSS, VmHWM) del processo in MB, da /proc/self/status: costa pochissimo. */
        fun procStatus(): Pair<Long, Long> = runCatching {
            var rss = 0L; var hwm = 0L
            File("/proc/self/status").forEachLine { l ->
                fun kb() = l.substringAfter(':').trim().substringBefore(' ').toLongOrNull() ?: 0L
                if (l.startsWith("VmRSS:")) rss = kb() / 1000 else if (l.startsWith("VmHWM:")) hwm = kb() / 1000
            }
            rss to hwm
        }.getOrDefault(0L to 0L)
    }
}
