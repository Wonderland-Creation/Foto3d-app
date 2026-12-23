package it.nik.foto3d.engine

/**
 * Soglie della guida della forma, in un posto solo. Il LEGGIMI cita i NOMI di queste costanti, non i numeri:
 * se cambi un valore qui, la documentazione resta giusta.
 * Tutte le soglie sono frazioni 0..1 (0,55 = 55%).
 */
object Thresholds {
    // ---- profondità dalla foto (Depth Anything V2 Small)
    /** Accordo minimo fra profondità stimata e forma del motore per usarla: sotto è rumore (illustrazioni, luce strana). */
    const val DEPTH_MIN_AGREEMENT = 0.55f
    /** Accordo da cui la profondità ha fiducia piena; fra MIN e questo il peso sale in modo lineare. */
    const val DEPTH_FULL_TRUST = 0.85f
    /** Accordo di sagoma minimo perché una foto in più (di lato, di schiena) corregga la forma. */
    const val EXTRA_VIEW_MIN_IOU = 0.80f

    // ---- testa completa dai punti del viso (HeadFit)
    /** Errore massimo dei punti del viso rispetto alla testa adattata (frazione dell'altezza della testa). */
    const val HEAD_FIT_MAX_ERROR = 0.06f
    /** Quota minima della testa che cade dentro la sagoma della foto per usarla (sotto è un'altra cosa). */
    const val HEAD_MIN_INSIDE = 0.60f
    /** Da qui la testa è «usata con discreta confidenza». */
    const val HEAD_GOOD_INSIDE = 0.75f
    /** Da qui la testa si usa intera, senza ritaglio sulla sagoma («dettaglio alto»). */
    const val HEAD_FULL_INSIDE = 0.85f
    /** Forza con cui la testa adattata riempie nuca e lati. */
    const val HEAD_STRENGTH = 0.85f

    // ---- rilievo dalle normali
    /**
     * Quanto fidarsi delle normali della foto (0..1) da quanto la sagoma combacia ([iou], con la vista vera). Al banco: sopra il 93%
     * il rilievo migliora sempre la superficie, attorno al 91% non cambia, all'86% (bilanciere) la peggiora.
     */
    fun reliefTrust(iou: Float): Float = ((iou - 0.86f) / 0.07f).coerceIn(0f, 1f)

    // ---- mani
    /** Quota minima della mano ricostruita che cade nella sagoma; vale anche per separare le dita dalla foto. */
    const val HAND_MIN_INSIDE = 0.85f

    /** Fascia di confidenza della testa, mostrata nelle note del modello. */
    fun headBand(inside: Float): String = when {
        inside >= HEAD_FULL_INSIDE -> "dettaglio alto"
        inside >= HEAD_GOOD_INSIDE -> "discreta confidenza, ritagliata sulla sagoma"
        else -> "da controllare: potrebbe richiedere ritocchi, ritagliata sulla sagoma"
    }
}
