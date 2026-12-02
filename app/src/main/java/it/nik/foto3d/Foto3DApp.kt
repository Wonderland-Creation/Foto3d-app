package it.nik.foto3d

import android.app.Application
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner

/**
 * Il ViewModel vive quanto il processo, non quanto la schermata: così un calcolo sul telefono continua
 * anche se l'app va in secondo piano, lo schermo si spegne o la schermata viene ricreata.
 * (Il processo resta vivo grazie al servizio in primo piano ComputeService.)
 */
class Foto3DApp : Application(), ViewModelStoreOwner {
    override val viewModelStore = ViewModelStore()
}
