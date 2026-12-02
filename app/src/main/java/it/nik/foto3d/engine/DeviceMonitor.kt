package it.nik.foto3d.engine

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import android.os.PowerManager
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Stato del telefono che decide se e come calcolare: memoria libera, memoria totale, calore e perché Android ha
 * chiuso l'app l'ultima volta. Tolto da AppViewModel (primo pezzo della divisione del file).
 */
class DeviceMonitor(context: Context) {
    private val ctx = context.applicationContext
    private val am get() = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
    private fun info() = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }

    /**
     * Memoria che il telefono può ancora dare SENZA chiudere app, in MB: la stima di Android meno la sua soglia di
     * sicurezza. Sotto la soglia il sistema (HyperOS in particolare) comincia a chiudere i processi grandi, e il più
     * grande è il nostro: contare anche quella parte faceva partire il 16 bit con «5500 MB liberi» e farsi chiudere a 4,8 GB.
     */
    fun availMb(): Long = info().let { ((it.availMem - it.threshold) / 1_000_000).coerceAtLeast(0) }

    /** RAM fisica del telefono in MB (12 GB → ~11 400: Android ne riserva una parte). */
    fun totalMb(): Long = info().totalMem / 1_000_000

    /** Android segnala memoria quasi finita (sotto la sua soglia di sicurezza). */
    fun lowMemory(): Boolean = info().lowMemory

    /** Il telefono segnala surriscaldamento serio (Android 10+): oltre questo livello taglia la CPU o chiude le app. */
    fun tooHot(): Boolean {
        if (Build.VERSION.SDK_INT < 29) return false
        val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
        return pm.currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE
    }

    private fun lastExit(): ApplicationExitInfo? {
        if (Build.VERSION.SDK_INT < 30) return null
        return runCatching { am.getHistoricalProcessExitReasons(ctx.packageName, 0, 1).firstOrNull() }.getOrNull()
    }

    /** Codice dell'ultima chiusura dell'app (Android 11+), null se non si sa. */
    fun lastExitCode(): Int? = lastExit()?.reason

    /**
     * Perché Android ha chiuso l'app l'ultima volta (Android 11+): memoria esaurita, errore nel motore, ecc.
     * Con la memoria usata in quel momento, che dice se il modello era troppo grande per il telefono.
     */
    fun lastExitReason(): String? {
        val e = lastExit() ?: return null
        return runCatching {
            val what = when (e.reason) {
                ApplicationExitInfo.REASON_LOW_MEMORY -> "memoria esaurita: Android ha chiuso l'app per liberarla"
                ApplicationExitInfo.REASON_CRASH -> "errore dell'app (dettaglio in Opzioni)"
                ApplicationExitInfo.REASON_CRASH_NATIVE -> "errore nel motore IA (codice nativo)"
                ApplicationExitInfo.REASON_ANR -> "l'app non rispondeva"
                ApplicationExitInfo.REASON_SIGNALED -> "chiusa dal sistema (segnale ${e.status}, di solito per memoria)"
                ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "troppe risorse usate (batteria/CPU)"
                ApplicationExitInfo.REASON_USER_REQUESTED -> "chiusa dall'utente o da un aggiornamento"
                ApplicationExitInfo.REASON_USER_STOPPED -> "arresto forzato dalle impostazioni"
                ApplicationExitInfo.REASON_PACKAGE_UPDATED -> "app aggiornata durante il calcolo"
                ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "è caduto un servizio da cui dipendeva"
                else -> "altro (codice ${e.reason})"
            }
            val mem = if (e.pss > 0) " · memoria usata ${e.pss / 1024} MB" else ""
            val desc = e.description?.takeIf { it.isNotBlank() }?.let { " · «$it»" } ?: ""
            val time = SimpleDateFormat("HH:mm", Locale.ITALY).format(Date(e.timestamp))
            "$what$mem$desc (alle $time)"
        }.getOrNull()
    }
}
