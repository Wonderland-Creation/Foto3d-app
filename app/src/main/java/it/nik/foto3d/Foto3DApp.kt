package it.nik.foto3d

import android.app.Application
import android.content.Context
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner

/**
 * Il ViewModel vive quanto il processo, non quanto la schermata: così un calcolo sul telefono continua
 * anche se l'app va in secondo piano, lo schermo si spegne o la schermata viene ricreata.
 * (Il processo resta vivo grazie al servizio in primo piano ComputeService.)
 */
class Foto3DApp : Application(), ViewModelStoreOwner {
    override val viewModelStore = ViewModelStore()

    override fun attachBaseContext(base: Context) {
        it.nik.foto3d.engine.Rete.spegniStatistiche()  // prima di tutto: ONNX Runtime legge l'interruttore quando si carica
        super.attachBaseContext(base)
    }

    override fun onCreate() {
        super.onCreate()
        it.nik.foto3d.engine.Rete.init(this)
        // scontorno offline (aiuti/isnet_general_use.onnx): riserva quando ML Kit non c'è
        it.nik.foto3d.engine.OfflineSegmenter.init(this)
    }
}
