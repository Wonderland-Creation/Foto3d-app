package it.nik.foto3d

/** Scritta sotto un motore del PC/Mac, tutte nello stesso formato: qualità · particolarità · ultimo tempo.
 *  Si decide qui dal nome del motore: le note del config.json di un PC già installato non si aggiornano da sole. */
fun engineNote(label: String, note: String): String {
    val base = when {
        note.startsWith("NON PRONTO") -> return note
        "TripoSR" in label -> "Bozza"
        "TripoSG" in label -> "Dettagliato"
        "Hunyuan" in label -> "Dettagliato · solo forma"
        else -> return note
    }
    val extra = when {
        "foto intera" in label -> "senza scontorno"
        "3 ore" in note -> "sul processore, circa 3 ore"
        "a pezzi" in note -> "scheda video a pezzi"
        else -> null
    }
    val last = Regex("ultimo lavoro [^·]+").find(note)?.value?.trim()
    return listOfNotNull(base, extra, last).joinToString(" · ")
}
