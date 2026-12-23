package it.nik.foto3d

import android.net.Uri
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Il Banco comandato da fuori, su un Android vero: la stessa strada che usa ALIAJ. */
@RunWith(AndroidJUnit4::class)
class BancoProviderTest {
    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private val uri = Uri.parse("content://it.nik.foto3d.banco")

    private fun chiama(metodo: String, x: Bundle.() -> Unit = {}): JSONObject {
        val t0 = System.currentTimeMillis()
        val b = ctx.contentResolver.call(uri, metodo, null, Bundle().apply(x))!!
        Log.i("BancoProva", "$metodo ${System.currentTimeMillis() - t0} ms ${b.getString("errore").orEmpty()}")
        b.getString("errore")?.let { return JSONObject().put("errore", it) }
        return JSONObject(b.getString("json")!!)
    }

    private fun apri(percorso: String) = ctx.contentResolver.openInputStream(Uri.parse("content://it.nik.foto3d.banco/" + Uri.encode(percorso, "/")))!!.use { it.readBytes() }

    @Test fun disegna_modifica_esporta_importa() {
        assertEquals(1, chiama("stato").getInt("versione"))
        val r = chiama("esegui") {
            putBoolean("nuovo", true); putString("nome", "Supporto pompa")
            putString("testo", "piastra 90x60x12 r=6\ncilindro d=30 h=25 z=12\nforo d=10\nfori_angoli m=9 vite=M6\nmateriale alluminio")
        }
        Log.i("BancoProva", r.optString("testo"))
        assertTrue(r.toString(), r.getBoolean("tutto"))
        val id = r.getString("id")
        val png = apri(r.getString("immagine"))
        assertTrue("anteprima PNG", png.size > 2000 && png[1] == 'P'.code.toByte())
        // volume da formula: piastra con angoli R6 + cilindro − foro passante − 4 fori Ø6,6
        val pi = Math.PI
        val atteso = ((90 * 60 - (4 - pi) * 36) * 12 + pi * 225 * 25 - pi * 25 * 37 - 4 * pi * 3.3 * 3.3 * 12) / 1000
        assertEquals(atteso, r.getJSONObject("pezzo").getDouble("volume_cm3"), 0.02)

        val m = chiama("esegui") { putString("doc", id); putString("testo", "foro d=5 x=20 y=0") }
        assertEquals(id, m.getString("id"))
        assertTrue(m.getJSONObject("pezzo").getDouble("volume_cm3") < atteso - 0.2)

        val e = chiama("esporta") { putString("doc", id); putString("formati", "step,stl,pdf,json") }.getJSONArray("file")
        assertEquals(4, e.length())
        val step = (0 until 4).map { e.getJSONObject(it) }.first { it.getString("nome").endsWith(".step") }
        val dati = apri(step.getString("percorso"))
        assertEquals(step.getInt("byte"), dati.size)
        assertTrue(String(dati).startsWith("ISO-10303-21"))

        val f = File(ctx.cacheDir, "prova.step").apply { writeBytes(dati) }
        val i = chiama("importa") {
            putString("nome", "prova.step"); putBoolean("nuovo", true)
            putParcelable("file", ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY))
        }
        assertEquals(m.getJSONObject("pezzo").getDouble("volume_cm3"), i.getJSONObject("pezzo").getDouble("volume_cm3"), 0.02)
        Log.i("BancoProva", "disegno=$id")
    }

    @Test fun errori_leggibili() {
        val r = chiama("esegui") { putBoolean("nuovo", true); putString("testo", "piastra 40x\npiastra 40x40x5") }
        assertTrue(r.toString(), !r.getBoolean("tutto") && r.has("pezzo"))
        assertNotNull(chiama("esegui") { putString("doc", "nonesiste"); putString("testo", "misure") }.optString("errore").takeIf { it.isNotBlank() })
        for (p in listOf("../../files/crash.txt", "..%2F..%2Fshared_prefs/x.xml")) {
            val fuori = runCatching { ctx.contentResolver.openInputStream(Uri.parse("content://it.nik.foto3d.banco/$p"))!!.close() }
            assertTrue("un percorso fuori dalla cartella non si apre: $p", fuori.isFailure)
        }
    }
}
