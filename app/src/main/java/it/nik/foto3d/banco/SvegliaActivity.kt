package it.nik.foto3d.banco

import android.app.Activity
import android.os.Bundle

/**
 * Non mostra niente e si chiude subito: serve solo ad avviare Foto3D. Alcuni telefoni (Xiaomi/HyperOS senza
 * «Avvio automatico») non lasciano che un'app ne avvii un'altra attraverso un ContentProvider, ma un'Activity aperta
 * da un'app in primo piano sì. ALIAJ la usa solo quando la porta del Banco non risponde.
 */
class SvegliaActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        finish()
    }
}
