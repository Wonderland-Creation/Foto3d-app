package it.nik.foto3d

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat

/**
 * Servizio in primo piano mentre il telefono calcola (modello 3D, immagini): tiene vivo il processo e la CPU
 * accesa anche con l'app in secondo piano o lo schermo spento, e mostra l'avanzamento in una notifica.
 * Non fa calcoli: il lavoro resta nel ViewModel, che vive quanto il processo (vedi Foto3DApp).
 */
class ComputeService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            // «Ferma» dalla notifica: lo gestisce il ViewModel; il servizio si chiude da solo quando non c'è più calcolo
            runCatching { onStop?.invoke() }
            return START_NOT_STICKY
        }
        val text = intent?.getStringExtra(EXTRA_TEXT) ?: "Calcolo in corso…"
        // se Android rifiuta il servizio (permesso, tipo, limiti del produttore) non deve cadere l'app:
        // il calcolo continua come prima (app aperta), solo senza notifica; il motivo resta nel file del crash
        val ok = runCatching {
            val n = build(this, text, -1f)
            if (Build.VERSION.SDK_INT >= 34)
                ServiceCompat.startForeground(this, ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
            else startForeground(ID, n)
        }.onFailure { e ->
            runCatching { java.io.File(filesDir, "servizio.txt").writeText("Servizio in secondo piano rifiutato: $e\n") }
        }.isSuccess
        if (!ok) { running = false; stopSelf(); return START_NOT_STICKY }
        if (wake == null) {
            wake = (getSystemService(POWER_SERVICE) as PowerManager)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Foto3D:calcolo")
                .apply { setReferenceCounted(false); acquire(AWAKE_MS) }
        }
        return START_NOT_STICKY  // se il sistema uccide il processo, il lavoro è perso comunque: non ripartire vuoto
    }

    override fun onDestroy() {
        runCatching { wake?.takeIf { it.isHeld }?.release() }
        wake = null
        super.onDestroy()
    }

    companion object {
        private const val ID = 3001
        private const val CHANNEL = "calcolo"
        private const val DONE = "finiti"
        /** Extra della notifica «pronto»: il lavoro da aprire. */
        const val EXTRA_JOB = "lavoro"
        private const val EXTRA_TEXT = "testo"
        private const val ACTION_STOP = "it.nik.foto3d.FERMA"
        /** Tetto di sicurezza: CPU accesa per 6 ore dall'ultimo avanzamento. */
        private const val AWAKE_MS = 6 * 60 * 60 * 1000L
        @Volatile private var wake: PowerManager.WakeLock? = null
        /** Impostato dal ViewModel: ferma il calcolo in corso (pulsante «Ferma» nella notifica). */
        @Volatile var onStop: (() -> Unit)? = null
        @Volatile private var running = false

        private fun channel(ctx: Context) {
            val nm = ctx.getSystemService(NotificationManager::class.java)
            if (nm.getNotificationChannel(CHANNEL) == null)
                nm.createNotificationChannel(NotificationChannel(CHANNEL, "Calcolo sul telefono", NotificationManager.IMPORTANCE_LOW).apply {
                    description = "Avanzamento di modelli 3D e immagini mentre l'app è in secondo piano"
                    setShowBadge(false)
                })
        }

        private fun build(ctx: Context, text: String, p: Float, since: Long = 0L, stoppable: Boolean = false): Notification {
            channel(ctx)
            val open = PendingIntent.getActivity(ctx, 0,
                Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
            return NotificationCompat.Builder(ctx, CHANNEL)
                .setSmallIcon(R.drawable.ic_notif)
                .setContentTitle("Foto3D sta calcolando")
                .setContentText(text)
                .setStyle(NotificationCompat.BigTextStyle().bigText(text))
                .setOngoing(true).setOnlyAlertOnce(true).setSilent(true)
                .setCategory(NotificationCompat.CATEGORY_PROGRESS)
                .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
                .setContentIntent(open)
                .apply { if (stoppable) addAction(0, "Ferma", PendingIntent.getService(ctx, 1,
                    Intent(ctx, ComputeService::class.java).setAction(ACTION_STOP),
                    PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)) }
                // tempo trascorso che scorre da solo nella notifica, senza aggiornarla ogni secondo
                .apply { if (since > 0) { setWhen(since); setShowWhen(true); setUsesChronometer(true) } }
                .apply { if (p in 0f..1f) setProgress(1000, (p * 1000).toInt(), false) else setProgress(0, 0, true) }
                .build()
        }

        /** Lavoro finito mentre l'app non era davanti: una notifica che suona e che toccata apre il modello. */
        fun finished(ctx: Context, id: String, name: String, ok: Boolean, text: String) {
            val app = ctx.applicationContext
            if (Build.VERSION.SDK_INT >= 33 &&
                ContextCompat.checkSelfPermission(app, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) return
            runCatching {
                val nm = app.getSystemService(NotificationManager::class.java)
                if (nm.getNotificationChannel(DONE) == null)
                    nm.createNotificationChannel(NotificationChannel(DONE, "Modelli pronti", NotificationManager.IMPORTANCE_DEFAULT).apply {
                        description = "Avviso quando un modello 3D è pronto o non è riuscito"
                    })
                val open = PendingIntent.getActivity(app, id.hashCode(),
                    Intent(app, MainActivity::class.java).putExtra(EXTRA_JOB, id)
                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP),
                    PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
                nm.notify(id, ID + 1, NotificationCompat.Builder(app, DONE)
                    .setSmallIcon(R.drawable.ic_notif)
                    .setContentTitle(if (ok) "«$name» è pronto" else "«$name» non è riuscito")
                    .setContentText(text)
                    .setStyle(NotificationCompat.BigTextStyle().bigText(text))
                    .setAutoCancel(true).setContentIntent(open).build())
            }
        }

        /** Avvia (o aggiorna) il servizio e la notifica. p in 0..1, oppure < 0 se non si sa. */
        fun update(ctx: Context, text: String, p: Float, since: Long = 0L, stoppable: Boolean = false) {
            val app = ctx.applicationContext
            if (!running) {
                running = true
                runCatching {
                    ContextCompat.startForegroundService(app, Intent(app, ComputeService::class.java).putExtra(EXTRA_TEXT, text))
                }.onFailure { running = false }
                return
            }
            // ogni avanzamento rinnova le 6 ore: prima un calcolo più lungo si fermava a schermo spento
            runCatching { wake?.acquire(AWAKE_MS) }
            if (Build.VERSION.SDK_INT >= 33 &&
                ContextCompat.checkSelfPermission(app, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) return
            runCatching { app.getSystemService(NotificationManager::class.java).notify(ID, build(app, text, p, since, stoppable)) }
        }

        fun stop(ctx: Context) {
            if (!running) return
            running = false
            runCatching { ctx.applicationContext.stopService(Intent(ctx.applicationContext, ComputeService::class.java)) }
        }
    }
}
