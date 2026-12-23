package it.nik.foto3d.engine

import com.google.android.gms.tasks.Tasks
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.common.model.RemoteModelManager
import com.google.mlkit.nl.languageid.LanguageIdentification
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.TranslateRemoteModel
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.Translator
import com.google.mlkit.nl.translate.TranslatorOptions
import java.util.concurrent.TimeUnit

/**
 * Testo per il generatore di immagini: il generatore capisce solo l'inglese.
 * - lingua riconosciuta sul telefono (modello incluso nell'app): se è già inglese, resta com'è;
 * - altrimenti traduzione italiano → inglese con ML Kit (modello di ~30 MB scaricato una volta, poi offline);
 * - se la traduzione non è disponibile (prima volta senza internet), il dizionario di base dell'app.
 * Da chiamare fuori dal thread principale.
 */
object PromptTranslator {
    data class Result(val text: String, val how: String)

    private val identifier by lazy { LanguageIdentification.getClient() }
    private val translator: Translator by lazy {
        Translation.getClient(
            TranslatorOptions.Builder()
                .setSourceLanguage(TranslateLanguage.ITALIAN)
                .setTargetLanguage(TranslateLanguage.ENGLISH)
                .build()
        )
    }
    @Volatile private var modelReady = false

    /** Scarica (se manca) il modello di traduzione. true = pronto. Lento solo la prima volta. */
    fun prepare(timeoutSec: Long = 120): Boolean {
        if (modelReady) return true
        // senza rete e senza modello il download resterebbe in attesa fino allo scadere del tempo: si passa subito al dizionario
        val installed = runCatching {
            Tasks.await(RemoteModelManager.getInstance().isModelDownloaded(
                TranslateRemoteModel.Builder(TranslateLanguage.ITALIAN).build()), 10, TimeUnit.SECONDS)
        }.getOrDefault(false)
        if (!installed && !Rete.online) return false
        modelReady = runCatching {
            Tasks.await(translator.downloadModelIfNeeded(DownloadConditions.Builder().build()), timeoutSec, TimeUnit.SECONDS)
            true
        }.getOrDefault(false)
        return modelReady
    }

    fun toEnglish(text: String): Result {
        val t = text.trim()
        if (t.isEmpty()) return Result(t, "")
        val lang = runCatching { Tasks.await(identifier.identifyLanguage(t), 10, TimeUnit.SECONDS) }.getOrDefault("und")
        if (lang == "en") return Result(t, "inglese")
        if (prepare()) {
            val out = runCatching { Tasks.await(translator.translate(t), 20, TimeUnit.SECONDS) }.getOrNull()
            if (!out.isNullOrBlank()) return Result(out.trim(), "tradotto")
        }
        return Result(ImageEngine.toEnglish(t), "dizionario")
    }
}
