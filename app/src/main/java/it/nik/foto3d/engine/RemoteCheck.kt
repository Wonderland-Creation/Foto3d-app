package it.nik.foto3d.engine

/**
 * Controllo del modello che torna dal PC o dal Mac, prima di segnarlo «Pronto».
 *
 * Nasce da un caso vero (Hunyuan3D-2.1, 16/12/2026): il server aveva lavorato 3 ore e restituito una lastra
 * 95,6 × 10,6 × 100 mm, cioè il quadrato dell'immagine estruso, con lo sfondo mai tolto. L'app l'aveva
 * segnato «Pronto». Regola: un risultato che è chiaramente un guasto della pipeline non si spaccia per buono.
 */
object RemoteCheck {
    const val PREFIX = "Risultato scartato"

    /** Sotto questa quota (lato minore / lato maggiore) il modello è una lastra, non una figura. */
    const val FLAT_RATIO = 0.12f

    /** Errori Python che negli avvisi del server vogliono dire «ambiente del motore incompleto». */
    private val missingModule = Regex("""No module named\s+'([\w.]+)'""")
    private val envError = Regex("""ModuleNotFoundError|ImportError""")

    /** null = il modello si tiene; altrimenti il motivo, in parole, per cui è scartato. */
    fun verdict(machine: String, dimsMm: List<Float>, warnings: List<String>): String? {
        val d = dimsMm.filter { it.isFinite() && it > 0f }.sorted()
        if (d.size < 3) return "$PREFIX: il $machine non ha mandato le misure del modello, quindi non si può controllare. «Rifai»."
        // il server misura quanto il modello riempie il suo ingombro: sotto il 2,5% sono piani, non una figura
        warnings.firstOrNull { it.startsWith("Modello degenere") }?.let { w ->
            return "$PREFIX: il $machine ha restituito una forma senza senso (${w.substringAfter(": ")}). " +
                "Il motore ha prodotto numeri sbagliati: «Rifai». Se capita di nuovo, dimmelo."
        }
        // il server conta i pezzi staccati: se il più grande è meno di metà della forma, non è una figura
        warnings.firstOrNull { it.startsWith("Modello a pezzi") }?.let { w ->
            return "$PREFIX: il $machine ha restituito brandelli staccati invece di una figura (${w.substringAfter(": ")}). " +
                "Prova una foto col soggetto di fronte, su uno sfondo diverso e uniforme, ritagliata stretta. " +
                "Per le persone va meglio «Somiglianza». Se ti serve lo stesso, «Tienilo comunque»."
        }
        val ratio = d[0] / d[2]
        if (ratio >= FLAT_RATIO) return null
        val env = warnings.firstNotNullOfOrNull { missingModule.find(it)?.groupValues?.get(1) }
            ?: warnings.firstNotNullOfOrNull { envError.find(it)?.value }
        val shape = dimsMm.joinToString(" × ") { "%.1f".format(it) } + " mm"
        return buildString {
            append("$PREFIX: il $machine ha restituito una lastra piatta ($shape, spessore ${(ratio * 100).toInt()}% del lato), non una figura. ")
            append("Succede quando lo sfondo della foto non viene tolto e il motore ricostruisce il quadrato dell'immagine. ")
            if (env != null) append("Sul $machine manca anche il modulo Python «$env»: l'ambiente del motore è incompleto. ")
            append("Se l'oggetto è davvero piatto, «Tienilo comunque».")
        }
    }
}
