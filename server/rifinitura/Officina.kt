import android.graphics.Bitmap
import it.nik.foto3d.engine.*
import it.nik.foto3d.mesh.*
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale

/**
 * Gli attrezzi dell'app sul PC, con lo stesso codice: Clean Studio (diagnosi, pulizia, differenze, confronto con la foto), Statua, colori dalle
 * foto, pezzo meccanico, somiglianza. Un comando per volta:  java -cp rifinitura.jar Officina <cartella> <comando> [chiave=valore …]
 * Le mesh passano in .bin: vertici, triangoli, colori sì/no (int), poi posizioni, indici e colori; le immagini in .argb: larghezza, altezza, pixel.
 * Su stdout: «@PROG frazione testo» e alla fine «@RIS json».
 */
object Officina {
    private lateinit var dir: File
    private lateinit var o: Map<String, String>
    private fun i(k: String, d: Int) = o[k]?.toFloat()?.toInt() ?: d
    private fun f(k: String, d: Float) = o[k]?.toFloat() ?: d
    private fun si(k: String, d: Boolean) = o[k]?.let { it == "1" || it == "true" || it == "si" } ?: d

    private fun leggi(nome: String): ByteBuffer = ByteBuffer.wrap(File(dir, nome).readBytes()).order(ByteOrder.LITTLE_ENDIAN)
    private fun mesh(nome: String): Mesh {
        val b = leggi(nome); val nv = b.int; val nt = b.int; val c = b.int != 0
        val p = FloatArray(nv * 3).also { b.asFloatBuffer().get(it); b.position(b.position() + nv * 12) }
        val x = IntArray(nt * 3).also { b.asIntBuffer().get(it); b.position(b.position() + nt * 12) }
        return Mesh(p, x, if (c) FloatArray(nv * 3).also { b.asFloatBuffer().get(it) } else null)
    }
    private fun scrivi(m: Mesh, nome: String, col: FloatArray? = m.col) {
        val b = ByteBuffer.allocate(12 + m.pos.size * 4 + m.idx.size * 4 + (col?.size ?: 0) * 4).order(ByteOrder.LITTLE_ENDIAN)
        b.putInt(m.vCount); b.putInt(m.tCount); b.putInt(if (col != null) 1 else 0)
        for (v in m.pos) b.putFloat(v); for (v in m.idx) b.putInt(v); col?.let { for (v in it) b.putFloat(v) }
        File(dir, nome).writeBytes(b.array())
    }
    private fun immagine(nome: String): Bitmap { val b = leggi(nome); val w = b.int; val h = b.int; return Bitmap(w, h, IntArray(w * h).also { b.asIntBuffer().get(it) }) }
    private fun scrivi(px: IntArray, w: Int, h: Int, nome: String) {
        val b = ByteBuffer.allocate(8 + px.size * 4).order(ByteOrder.LITTLE_ENDIAN); b.putInt(w); b.putInt(h); for (v in px) b.putInt(v); File(dir, nome).writeBytes(b.array())
    }

    private fun j(x: Any?): String = when (x) {
        null -> "null"; is Number -> if (x.toDouble().isFinite()) x.toString() else "null"; is Boolean -> x.toString()
        is Map<*, *> -> x.entries.joinToString(",", "{", "}") { j(it.key.toString()) + ":" + j(it.value) }
        is Iterable<*> -> x.joinToString(",", "[", "]") { j(it) }; is FloatArray -> j(x.toList())
        else -> "\"" + x.toString().flatMap { c -> when { c == '"' || c == '\\' -> listOf('\\', c); c == '\n' -> listOf('\\', 'n'); c < ' ' -> listOf(' '); else -> listOf(c) } }.joinToString("") + "\""
    }
    private var ultimo = -1f
    private fun avanza(t: String, p: Float) { if (p - ultimo >= 0.004f || p < ultimo) { ultimo = p; println("@PROG ${"%.3f".format(Locale.ROOT, p)} $t"); System.out.flush() } }

    /** Risultato di una pulizia: mesh nuova, cosa è stato fatto, diagnosi dopo, quanto è cambiata e la mappa a colori. */
    private fun fatto(prima: Mesh, r: MeshImprove.Result): Map<String, Any?> {
        avanza("Misuro quanto è cambiata la forma", 0.9f)
        val dev = MeshDeviation.compare(prima, r.mesh); val c = MeshCheck.analyze(r.mesh)
        scrivi(r.mesh, "dopo.bin"); scrivi(r.mesh, "differenze.bin", MeshDeviation.heat(dev.perVertex, dev.scale))
        return mapOf("note" to r.notes, "diagnosi" to c.lines(), "problemi" to c.problems, "cambio" to dev.lines(), "chiusa" to c.watertight, "triangoli" to r.mesh.tCount)
    }

    private fun esegui(cosa: String): Map<String, Any?> = when (cosa) {
        "diagnosi" -> MeshCheck.analyze(mesh(o["file"] ?: "prima.bin")).let { mapOf("diagnosi" to it.lines(), "problemi" to it.problems, "chiusa" to it.watertight, "triangoli" to it.triangles, "doppi" to it.nonManifoldEdges) }
        "pulisci" -> {
            val m = mesh("prima.bin"); val s = i("superficie", 0)      // come nell'app: 0 fedele, 1..6 levigata, -1/-2 pulita tenendo gli spigoli
            val opz = MeshImprove.Options(res = i("res", 256), minIslandPct = if (si("pezzetti", true)) 1f else 0f, remesh = si("rifai", false), smooth = maxOf(s, 0),
                sharpen = true, denoise = maxOf(-s, 0), targetTris = i("triangoli", 0), holes = i("buchi", MeshRepair.HOLES_SMALL))
            fatto(m, MeshImprove.run(m, opz) { t, p -> avanza(t.trimEnd('…'), p * 0.88f) })
        }
        "statua" -> {
            val m = mesh("prima.bin"); val b = when (i("definizione", 1)) { 0 -> Statue.Options.LEGGERA; 2 -> Statue.Options.FORTE; else -> Statue.Options.MEDIA }
            // «fine»: modelli già dettagliati (Hunyuan, TRELLIS.2, TripoSG). Le scale dell'app sono per le forme grezze di TripoSR e lì farebbero una caricatura
            val fine = si("fine", false)
            val opz = Statue.Options(res = i("res", 256), pulizia = f("k_pulizia", if (fine) floatArrayOf(0.0012f, 0.002f, 0.0035f)[i("pulizia", 1)] else floatArrayOf(0.008f, 0.012f, 0.018f)[i("pulizia", 1)]),
                scala = f("k_scala", if (fine) 0.01f else b.scala), definizione = f("k_def", if (fine) floatArrayOf(0.3f, 0.6f, 1.1f)[i("definizione", 1)] else b.definizione),
                piani = f("k_piani", if (fine) 0.5f else b.piani), pieghe = f("k_pieghe", if (fine) 0.4f else b.pieghe), targetTris = i("triangoli", 0))
            fatto(m, Statue.run(m, opz) { t, p -> avanza(t.trimEnd('…'), p * 0.88f) })
        }
        "confronta" -> confronta()
        "colora" -> colora()
        "meccanico" -> {
            avanza("Misure, filetti e superficie", 0.1f)
            val r = Mechanical.make(immagine("foto_0.argb"), o["mm"]?.toFloatOrNull(), o["asse"] ?: "altezza"); scrivi(r.mesh, "dopo.bin")
            mapOf("note" to r.notes, "chiusa" to MeshCheck.analyze(r.mesh).watertight)
        }
        "somiglianza" -> {
            val b = immagine("foto_0.argb"); val w = b.width; val h = b.height; val px = IntArray(w * h); b.getPixels(px, 0, w, 0, 0, w, h)
            val v = leggi("viso.f32"); val viso = FloatArray(v.remaining() / 4).also { v.asFloatBuffer().get(it) }
            val t = HeadFit.load(File(o.getValue("testa"))) ?: throw IllegalStateException("Manca la testa deformabile (testa.bin)")
            val stile = if (si("mini", false)) Likeness.Style.MINI else Likeness.Style.BUST
            val r = Likeness.build(Likeness.Photo(px, FloatArray(w * h) { (px[it] ushr 24) / 255f }, w, h), viso, t, stile, f("mm", if (stile == Likeness.Style.BUST) 120f else 90f),
                exaggerate = f("accentua", 0f), faceDetail = si("dettaglio", true)) { s, p -> avanza(s.trimEnd('…'), p * 0.95f) }
            scrivi(r.mesh, "dopo.bin"); mapOf("note" to r.notes, "chiusa" to MeshCheck.analyze(r.mesh).watertight)
        }
        "viso" -> {        // naso, bocca, occhi, orecchie e capelli veri dentro al modello da stampare, sul viso riportato alle proporzioni della foto
            val m = mesh("prima.bin"); fun stampo(k: String) = o[k]?.let { f -> { File(f).readBytes() } }
            val foto = File(dir, "foto_0.argb").takeIf { it.exists() }?.let { val b = leggi("foto_0.argb"); val w = b.int; val h = b.int; Pixels(w, h, IntArray(w * h).also { b.asIntBuffer().get(it) }) }
            val attorno = if (stampo("testa") == null || stampo("orecchie") == null && !si("peli", false)) null else LayeredEyes.Around(stampo("orecchie"), if (si("rete", false)) ::capelli else null, si("peli", false), stampo("testa")!!)
            val r = PrintFace.build(m, foto, ::visi, stampo("bocca"), stampo("naso"), si("occhi", true), stampo("forma"), attorno) { t, p -> avanza(t.trimEnd('…'), p) }
            if (r.changed) scrivi(r.mesh, "dopo.bin")
            mapOf("nota" to r.note, "perche" to r.why, "rapporto" to r.report, "nasi" to r.noses, "bocche" to r.mouths, "occhi" to r.eyes, "orecchie" to r.ears, "peli" to r.hairs, "triangoli" to r.mesh.tCount)
        }
        else -> throw IllegalArgumentException("Comando sconosciuto: $cosa")
    }

    /** I visi di un'immagine li trova chi ci ha chiamato: si scrive l'immagine, si aspetta quanti sono, si leggono i punti. */
    private fun visi(p: Pixels): List<FloatArray> {
        scrivi(p.argb, p.w, p.h, "visi.argb"); println("@VISI"); System.out.flush()
        val n = readLine()?.trim()?.toIntOrNull() ?: throw IllegalStateException("Nessuno risponde coi visi"); if (n == 0) return emptyList()
        val b = leggi("visi.f32").asFloatBuffer(); val k = b.remaining() / n; return List(n) { FloatArray(k).also { a -> b.get(a) } }
    }

    /** Allo stesso modo, quanto ogni pixel di un'immagine è capelli (0-1); null se di là la rete non c'è. */
    private fun capelli(p: Pixels): FloatArray? {
        scrivi(p.argb, p.w, p.h, "visi.argb"); println("@CAPELLI"); System.out.flush()
        val n = readLine()?.trim()?.toIntOrNull() ?: throw IllegalStateException("Nessuno risponde coi capelli"); if (n != p.w * p.h) return null
        return FloatArray(n).also { leggi("capelli.f32").asFloatBuffer().get(it) }
    }

    private fun confronta(): Map<String, Any?> {
        val prima = mesh("prima.bin"); val dopo = File(dir, "dopo.bin").takeIf { it.exists() }?.let { mesh("dopo.bin") }
        val b = immagine("foto_0.argb"); val w = b.width; val h = b.height; val px = IntArray(w * h); b.getPixels(px, 0, w, 0, 0, w, h)
        val posa = o["posa"]?.split(",")?.let { PhotoMatch.Pose(it[0].toInt(), it[1].toFloat(), it[2].toFloat()) } ?: run {
            avanza("Cerco la posa in cui il modello combacia con la foto", 0.05f)
            PhotoMatch.fit(prima, PhotoMatch.Mask(w, h, BooleanArray(w * h) { (px[it] ushr 24) > 127 })) { p -> avanza("Cerco la posa in cui il modello combacia con la foto", 0.05f + 0.8f * p) }.pose
        }
        avanza("Disegno il confronto", 0.9f)
        fun pc(x: Float) = "%.1f%%".format(Locale.ITALY, x * 100f)
        fun riga(t: String, c: PhotoMatch.Compare) = "$t: combacia ${pc(c.iou)} · manca ${pc(c.missing)} · in più ${pc(c.extra)}"
        val a = PhotoMatch.compare(prima, posa, px, w, h); val z = dopo?.let { PhotoMatch.compare(it, posa, px, w, h) }
        for ((n, c) in listOf("prima" to a, "dopo" to z)) if (c != null) { scrivi(c.model, w, h, "modello_$n.argb"); scrivi(c.diff, w, h, "scarto_$n.argb") }
        val righe = arrayListOf(riga("Originale", a))
        if (z != null) { righe.add(riga("Dopo", z)); val d = (z.iou - a.iou) * 100f
            righe.add(when { d > 0.3f -> "Ora il modello è più vicino alla foto (+%.1f punti).".format(Locale.ITALY, d)
                d < -0.3f -> "Ora il modello è più lontano dalla foto (%.1f punti): prova un'impostazione più fedele.".format(Locale.ITALY, d); else -> "La sagoma rispetto alla foto non è cambiata." }) }
        righe.add("Posa: asse ${listOf("+Z", "+Y", "−Z", "−Y", "+X", "−X")[posa.up]} in alto, giro %.0f°, inclinazione %.0f°".format(Locale.ITALY, posa.yaw, posa.pitch))
        return mapOf("righe" to righe, "posa" to listOf(posa.up, posa.yaw, posa.pitch), "combacia" to (z ?: a).iou, "prima" to a.iou)
    }

    /**
     * Dove nessuna foto vede, il colore arriva lungo la superficie dalle parti viste più vicine: la nuca prende i capelli, il dietro del braccio la
     * pelle. L'app lascia grigio e ripete il davanti in trasparenza, che su un modello da guardare intero si vede.
     * Quello che guarda dietro prende solo dai fianchi, dove la superficie gira: se no la schiena di chi tiene un mazzo di fiori viene verde.
     */
    private fun completa(m: Mesh, pc: PhotoColor): FloatArray {
        val nv = m.vCount; val nero = pc.apply(m.pos, FloatArray(nv * 3)); val bianco = pc.apply(m.pos, FloatArray(nv * 3) { 1f })
        val visto = FloatArray(nv) { 1f - (bianco[it * 3] - nero[it * 3]) }           // quanto il colore viene da una foto
        val adj = Sculpt.adjacency(m); val nor = m.normals(); val g = Math.toRadians((pc.mainView()?.get(0) ?: -90f).toDouble()); val dx = Math.cos(g).toFloat(); val dy = Math.sin(g).toFloat()
        val verso = FloatArray(nv) { nor[it * 3] * dx + nor[it * 3 + 1] * dy }         // 1 = guarda la foto principale, -1 = le dà le spalle
        val c = FloatArray(nv * 3); val fermo = BooleanArray(nv) { visto[it] > 0.75f }; val preso = BooleanArray(nv); val ordine = IntArray(nv); var fatti = 0
        // sul contorno la foto vede di taglio e pesa poco, ma è proprio da lì che il colore gira dietro
        val fianco = BooleanArray(nv) { visto[it] > 0.12f && verso[it] < 0.55f }
        for (v in 0 until nv) if (fermo[v] || fianco[v]) { for (k in 0..2) c[v * 3 + k] = nero[v * 3 + k] / visto[v]; preso[v] = true }
        if (fermo.none { it }) return FloatArray(nv * 3) { 0.72f }
        /** Dai semi, un anello alla volta, sui vertici che [dove] accetta. */
        fun spandi(semi: (Int) -> Boolean, dove: (Int) -> Boolean) {
            val coda = IntArray(nv); var n = 0; for (v in 0 until nv) if (preso[v] && semi(v)) coda[n++] = v
            var t = 0
            while (t < n) { val v = coda[t++]; for (q in adj.vStart[v] until adj.vStart[v + 1]) { val w = adj.vNb[q]
                if (!preso[w] && dove(w)) { preso[w] = true; for (k in 0..2) c[w * 3 + k] = c[v * 3 + k]; coda[n++] = w; ordine[fatti++] = w } } }
        }
        spandi({ fianco[it] }, { verso[it] < 0f })
        val dietro = BooleanArray(nv) { preso[it] && !fermo[it] && !fianco[it] }; spandi({ fermo[it] }, { verso[it] >= 0f }); spandi({ true }, { true })
        for (v in 0 until nv) if (!preso[v]) for (k in 0..2) c[v * 3 + k] = 0.72f      // pezzi staccati che nessuna foto vede
        for (giro in 0 until 240) for (i0 in 0 until fatti) { val v = ordine[if (giro % 2 == 0) i0 else fatti - 1 - i0]   // …poi si sfuma, senza mescolare davanti e dietro
            var n = 0; var r = 0f; var ve = 0f; var bl = 0f
            for (q in adj.vStart[v] until adj.vStart[v + 1]) { val w = adj.vNb[q]
                if (dietro[v] && !fianco[w] && !dietro[w]) continue
                r += c[w * 3]; ve += c[w * 3 + 1]; bl += c[w * 3 + 2]; n++ }
            if (n > 0) { c[v * 3] += 1.6f * (r / n - c[v * 3]); c[v * 3 + 1] += 1.6f * (ve / n - c[v * 3 + 1]); c[v * 3 + 2] += 1.6f * (bl / n - c[v * 3 + 2]) } }
        for (k in c.indices) c[k] = c[k].coerceIn(0f, 1f)
        return c
    }

    /** I triangoli messi in fila per vicinanza: nell'atlante chi sta accanto ha quasi lo stesso colore, e una sbavatura di un pixel non si vede. */
    private fun vicini(m: Mesh): Mesh {
        val (a, b) = m.bounds(); val chiave = LongArray(m.tCount) { t -> var k = 0L
            for (ax in 0..2) { val x = (m.pos[m.idx[t * 3] * 3 + ax] + m.pos[m.idx[t * 3 + 1] * 3 + ax] + m.pos[m.idx[t * 3 + 2] * 3 + ax]) / 3
                val q = ((x - a[ax]) / (b[ax] - a[ax] + 1e-9f) * 511).toLong().coerceIn(0, 511); for (bit in 0 until 9) k = k or (((q shr bit) and 1L) shl (bit * 3 + ax)) }
            (k shl 32) or t.toLong() }
        chiave.sort(); val idx = IntArray(m.idx.size); for (i in chiave.indices) { val t = (chiave[i] and 0xFFFFFFFFL).toInt(); for (k in 0..2) idx[i * 3 + k] = m.idx[t * 3 + k] }
        return Mesh(m.pos, idx, m.col)
    }

    /** Colori da una o più foto: foto_0 è la principale, viste = 0 non so, 1 sinistra, 2 destra, 3 dietro. Mesh con Z in alto, centrata, raggio 1. */
    private fun colora(): Map<String, Any?> {
        // con le teste rifatte i triangoli passano il milione: per i colori ne bastano 400 mila, e il PC ha 8 GB
        val m = MeshImprove.weld(mesh("prima.bin")).let { if (it.tCount > 600_000) Decimate.run(it, 400_000).mesh else it }; val quanti = i("triangoli", 120_000)
        val viste = (o["viste"] ?: "0").split(",").map { it.toInt() }
        avanza("Allineo le foto al modello", 0.05f)
        val stimati = m.col != null; var base = m.col ?: FloatArray(m.pos.size) { 0.72f }
        val foto = viste.mapIndexed { k, t -> val b = immagine("foto_$k.argb"); PhotoColor.Photo(b, Segmenter.prepare(b), 1f, isMain = k == 0, tag = t) }
        val pc = PhotoColor(foto, 2.5f * 2f / 256, si("ombre", true), mainAngles = (0 until 8).toList(), estimatedBase = stimati, fillBack = false)
        pc.triangles = m.idx; pc.border = i("contorno", if (stimati) 5 else 0)      // senza colori del motore non c'è di che riempire: i vicini sfocherebbero
        File(dir, "occhi.f32").takeIf { it.isFile }?.let { f -> val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); pc.eyes = FloatArray(b.remaining()).also { b.get(it) } }
        pc.prime(m.pos, base) { a, n -> avanza("Allineo la foto ${minOf(a + 1, n)} di $n", 0.05f + 0.35f * a / n) }
        if (pc.fittedCount == 0) throw IllegalStateException("Nessuna foto combacia con il modello: i colori non si possono prendere.")
        val fits = pc.allFits().associate { foto.indexOf(it.photo) to it }
        if (si("mappa", false)) {   // solo dove cade ogni vertice nella foto principale: il server ci aggancia i punti dei visi
            val q = pc.mainPixels(m.pos, 1 shl 20) ?: throw IllegalStateException("La foto principale non combacia con il modello")
            val b = ByteBuffer.allocate(m.vCount * 24).order(ByteOrder.LITTLE_ENDIAN)
            for (v in 0 until m.vCount) { for (k in 0..2) b.putFloat(m.pos[v * 3 + k]); b.putFloat(q.x[v]); b.putFloat(q.y[v]); b.putFloat(q.vis[v]) }
            File(dir, "mappa.f32").writeBytes(b.array())
            return mapOf("davanti" to pc.mainView()?.toList())
        }
        avanza("Coloro", 0.45f)
        if (!stimati) base = completa(m, pc)
        m.col = pc.apply(m.pos, base)
        avanza("Preparo la pelle del modello", 0.48f)
        val leggera = vicini(if (m.tCount > quanti) Decimate.run(m, quanti).mesh else m)
        val lato = i("lato", 4096); val s = pc.texelSampler(m.pos, base)
        val at = Textured.bake(leggera, m, lato, s) { p -> avanza("Coloro ogni punto alla definizione della foto", 0.5f + 0.45f * p) }
        scrivi(at.argb, lato, lato, "pelle.argb")
        scrivi(leggera, "leggera.bin", null)
        File(dir, "uv.f32").writeBytes(ByteBuffer.allocate(at.uv.size * 4).order(ByteOrder.LITTLE_ENDIAN).also { b -> for (v in at.uv) b.putFloat(v) }.array())
        val nomi = listOf("foto", "sinistra", "destra", "dietro")
        return mapOf("usate" to fits.size, "foto" to viste.indices.map { k -> mapOf("vista" to nomi[viste[k]], "usata" to (k in fits), "combacia" to fits[k]?.bestIou) },
            "davanti" to pc.mainView()?.toList())
    }

    @JvmStatic fun main(a: Array<String>) {
        val fuori = System.out; System.setOut(java.io.PrintStream(java.io.FileOutputStream(java.io.FileDescriptor.out), true, "UTF-8"))
        dir = File(a[0]); o = a.drop(2).associate { it.substringBefore('=') to it.substringAfter('=') }
        try { println("@RIS " + j(esegui(a[1]))) }
        catch (e: OutOfMemoryError) { println("@RIS " + j(mapOf("errore" to "Memoria insufficiente: scegli un dettaglio più basso"))) }
        catch (e: Throwable) { e.printStackTrace(); println("@RIS " + j(mapOf("errore" to (e.message ?: e.javaClass.simpleName)))) }
        System.out.flush(); fuori.flush()
    }
}
