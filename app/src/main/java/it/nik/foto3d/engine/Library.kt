package it.nik.foto3d.engine

import android.content.Context
import android.graphics.Bitmap
import it.nik.foto3d.mesh.Mesh
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import java.util.zip.ZipInputStream
import kotlin.math.max

/**
 * Libreria di modelli veri (tuoi, scaricati, o generati dall'app) da cui attingere invece di inventare.
 * Per ogni modello si salvano le viste attorno (formato 2: 24 viste = 8 azimut × 3 alzi): la SAGOMA 96×96, la
 * PROFONDITÀ 32×32 e, se TripoSG è installato, l'«impronta» del suo lettore d'immagine (DINOv2, 1024 numeri).
 * I modelli descritti col formato 1 (8 viste, sagoma 48) restano usabili finché non rifai le impronte.
 * Una foto si confronta con tutte le viste (LibMatch): sagoma + contenuto, poi contorno, profondità e angolo fine.
 */
class Library(ctx: Context) {
    val dir = File(ctx.filesDir, "libreria").apply { mkdirs() }

    /**
     * fmt = formato delle impronte (1 o 2); enc = lettore usato per l'impronta (null = senza impronta di contenuto);
     * info = scheda della libreria pronta (simmetria, misura reale, sottofamiglia, pesi delle famiglie), se c'è.
     */
    data class Item(val id: String, val name: String, val family: String, val created: Long, val source: String,
                    val sizeMm: FloatArray, val hasDino: Boolean, val fmt: Int = LibMatch.DESC_VERSION,
                    val enc: String? = null, val info: JSONObject? = null) {
        val format get() = LibMatch.Format.of(fmt)
        /** Impronte da rifare: formato vecchio, o impronta mancante / di un lettore diverso da quello installato. */
        fun stale(encNow: String?) = fmt < LibMatch.DESC_VERSION || (encNow != null && enc != encNow)
        val symmetry: String? get() = info?.optJSONObject("sym")?.optString("t")?.takeIf { it.isNotBlank() }
    }

    /**
     * Risultato: vista migliore (indice), azimut fine e alzo stimati, se la foto è specchiata rispetto al modello,
     * punteggio finale 0..1 e le sue parti. weak = sotto la soglia di fiducia.
     */
    data class Match(val item: Item, val score: Float, val view: Int, val silIou: Float, val dino: Float?, val aspect: Float,
                     val azimuth: Float = view * 45f, val elevation: Float = 12f, val mirrored: Boolean = false,
                     val contour: Float? = null) {
        val weak get() = score < LibMatch.weakAt(dino != null)
        val good get() = score >= LibMatch.goodAt(dino != null)
        val trust get() = when { good -> "affidabile"; weak -> "debole"; else -> "discreta" }
    }

    fun itemDir(id: String) = File(dir, id)
    fun model(id: String) = File(itemDir(id), "model.bin")
    fun thumb(id: String) = File(itemDir(id), "thumb.png")

    fun all(): List<Item> = (dir.listFiles() ?: emptyArray()).mapNotNull { d ->
        runCatching {
            val o = JSONObject(File(d, "item.json").readText())
            val s = o.optJSONArray("size")
            val fmt = o.optInt("fmt", if (File(d, "sil.bin").length() == LibMatch.Format.V2.let { it.views.toLong() * it.sil * it.sil }) 2 else 1)
            Item(d.name, o.optString("name"), o.optString("family", "Oggetti"), o.optLong("created"), o.optString("source"),
                FloatArray(3) { s?.optDouble(it, 0.0)?.toFloat() ?: 0f }, File(d, "dino.bin").exists(), fmt,
                o.optString("enc").takeIf { it.isNotBlank() && File(d, "dino.bin").exists() }, o.optJSONObject("info"))
        }.getOrNull()
    }.sortedByDescending { it.created }

    fun delete(id: String) = itemDir(id).deleteRecursively()

    fun rename(id: String, name: String, family: String) {
        val f = File(itemDir(id), "item.json")
        val o = JSONObject(f.readText()).put("name", name).put("family", family)
        f.writeText(o.toString())
    }

    /** Aggiunge un modello (in mm, Z su). sg = per l'impronta (facoltativo). */
    fun add(mesh: Mesh, name: String, family: String, source: String, sg: TripoSgEngine?): Item {
        val id = UUID.randomUUID().toString().replace("-", "").take(12)
        val d = itemDir(id).apply { mkdirs() }
        mesh.save(File(d, "model.bin"))
        val ext = mesh.extents()
        File(d, "item.json").writeText(JSONObject().put("name", name).put("family", family).put("created", System.currentTimeMillis())
            .put("source", source).put("size", org.json.JSONArray(ext.toList())).toString())
        describe(id, mesh, sg)
        return all().first { it.id == id }
    }

    /**
     * Modello già descritto altrove (libreria pronta): si salvano mesh, sagome, profondità, impronte e anteprima così
     * come sono, senza rifare le viste sul telefono. fmt = formato della libreria pronta, enc = suo lettore.
     */
    fun addPrepared(meshBytes: ByteArray, name: String, family: String, source: String, size: FloatArray,
                    d: Catalog.Descriptors, thumbJpeg: ByteArray?, fmt: Int, enc: String?, info: JSONObject?): Item {
        val id = UUID.randomUUID().toString().replace("-", "").take(12)
        val dd = itemDir(id).apply { mkdirs() }
        File(dd, "model.bin").writeBytes(meshBytes)
        File(dd, "sil.bin").writeBytes(d.sil)
        File(dd, "aspect.bin").writeBytes(d.aspect)
        d.depth?.let { File(dd, "depth.bin").writeBytes(it) }
        d.dino?.let { File(dd, "dino.bin").writeBytes(it) }
        thumbJpeg?.let { j ->
            android.graphics.BitmapFactory.decodeByteArray(j, 0, j.size)?.compress(File(dd, "thumb.png"))
        }
        val o = JSONObject().put("name", name).put("family", family).put("created", System.currentTimeMillis())
            .put("source", source).put("size", org.json.JSONArray(size.toList())).put("fmt", fmt)
        if (enc != null && d.dino != null) o.put("enc", enc)
        if (info != null) o.put("info", info)
        File(dd, "item.json").writeText(o.toString())
        return all().first { it.id == id }
    }

    /** Viste, sagome, profondità e impronte nel formato attuale (si rifanno dopo aver installato o aggiornato TripoSG). */
    fun describe(id: String, mesh: Mesh = Mesh.load(model(id)), sg: TripoSgEngine?) {
        val d = itemDir(id)
        val fmt = LibMatch.Format.V2
        val norm = LibMatch.normalized(mesh)
        val n = fmt.sil * fmt.sil; val nd = fmt.depth * fmt.depth
        val sils = ByteArray(fmt.views * n)
        val depths = ByteArray(fmt.views * nd)
        val aspects = FloatArray(fmt.views)
        val eng = sg?.takeIf { it.ready }
        val pxs = ArrayList<FloatArray>(fmt.views)
        for (v in 0 until fmt.views) {
            val img = LibMatch.render(norm, fmt.azOf(v), fmt.elOf(v), LibMatch.RENDER)
            if (v == fmt.thumbView) thumbFrom(img).compress(File(d, "thumb.png"))
            val (sil, asp) = LibMatch.silhouette(img.alpha, img.size, img.size, fmt.sil)
            System.arraycopy(sil, 0, sils, v * n, n)
            System.arraycopy(LibMatch.depthMap(img.depth, img.alpha, img.size, img.size, img.size, fmt.depth), 0, depths, v * nd, nd)
            aspects[v] = asp
            if (eng != null) pxs.add(eng.pixels(img.whiteRgb(), img.size))
        }
        // tutte le viste con il lettore aperto una volta sola (1,2 GB): prima si riapriva per ognuna delle 24
        val emb = eng?.let { e -> runCatching { e.embeddings(pxs) }.getOrNull() }
        File(d, "sil.bin").writeBytes(sils)
        File(d, "depth.bin").writeBytes(depths)
        val ab = ByteBuffer.allocate(fmt.views * 4).order(ByteOrder.LITTLE_ENDIAN); aspects.forEach { ab.putFloat(it) }
        File(d, "aspect.bin").writeBytes(ab.array())
        val f = File(d, "item.json"); val o = JSONObject(f.readText()).put("fmt", LibMatch.DESC_VERSION)
        if (emb != null && emb.size == fmt.views) {
            val bb = ByteBuffer.allocate(fmt.views * DIM * 4).order(ByteOrder.LITTLE_ENDIAN)
            emb.forEach { e -> e.forEach { bb.putFloat(it) } }
            File(d, "dino.bin").writeBytes(bb.array())
            o.put("enc", encoderTag(eng))
        } else {
            File(d, "dino.bin").delete(); o.remove("enc")
        }
        f.writeText(o.toString())
    }

    /** Sagome, rapporto e impronta della foto (soggetto già scontornato): si calcolano una volta per tutte le librerie. */
    fun query(fg: Bitmap, sg: TripoSgEngine?, depth: DepthEngine? = null): LibMatch.Query {
        val w = fg.width; val h = fg.height
        val px = IntArray(w * h); fg.getPixels(px, 0, w, 0, 0, w, h)
        val alpha = FloatArray(w * h) { (px[it] ushr 24) / 255f }
        val qDino = if (sg != null && sg.ready) runCatching {
            val prep = Segmenter.fromForeground(fg, 256, 1f / 1.2f, 255)
            sg.embeddings(listOf(sg.pixels(prep.input, 256)))[0]
        }.getOrNull() else null
        val qDepth = if (depth != null && depth.ready) runCatching { depthQuery(px, alpha, w, h, depth) }.getOrNull() else null
        return LibMatch.Query(alpha, w, h, qDino, qDepth)
    }

    /**
     * Profondità della foto (Depth Anything) per il confronto con le mappe della libreria: soggetto ritagliato in un
     * quadrato su fondo bianco, stima, poi la stessa mappa 32×32 delle viste (la scala non conta: si confronta la forma).
     */
    private fun depthQuery(px: IntArray, alpha: FloatArray, w: Int, h: Int, depth: DepthEngine): ByteArray? {
        val b = LibMatch.cropBox(alpha, w, h) ?: return null
        val s = depth.side
        val img = IntArray(s * s); val a = FloatArray(s * s)
        for (j in 0 until s) for (i in 0 until s) {
            val x = (b[0] + (i + 0.5f) * b[2] / s).toInt(); val y = (b[1] + (j + 0.5f) * b[2] / s).toInt()
            val inside = x in 0 until w && y in 0 until h
            val al = if (inside) alpha[y * w + x] else 0f
            a[j * s + i] = al
            img[j * s + i] = if (al > 0.5f) (px[y * w + x] or (0xFF shl 24)) else -1
        }
        val d = depth.estimate(listOf(Bitmap.createBitmap(img, s, s, Bitmap.Config.ARGB_8888)))[0]
        return LibMatch.depthMap(d.d, a, s, s, s, LibMatch.Format.V2.depth)
    }

    /** I modelli più simili alla foto (soggetto già scontornato). */
    fun search(fg: Bitmap, sg: TripoSgEngine?, top: Int = 3): List<Match> = search(query(fg, sg), top)

    /** Ricerca in due passi (vedi LibMatch). only = solo questi modelli. */
    fun search(q: LibMatch.Query, top: Int = 3, only: Set<String>? = null): List<Match> {
        val items = all().filter { only == null || it.id in only }
        if (items.isEmpty()) return emptyList()
        val out = ArrayList<Match>()
        for (itm in items) {
            val fmt = itm.format
            val raw = runCatching { File(itemDir(itm.id), "sil.bin").readBytes() }.getOrNull() ?: continue
            val n = fmt.sil * fmt.sil
            if (raw.size != fmt.views * n) continue
            val bits = LongArray(fmt.views * fmt.words)
            for (v in 0 until fmt.views) LibMatch.pack(raw.copyOfRange(v * n, (v + 1) * n)).copyInto(bits, v * fmt.words)
            val asp = runCatching { ByteBuffer.wrap(File(itemDir(itm.id), "aspect.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer() }.getOrNull()
            val dino = if (q.dino != null && itm.hasDino) runCatching {
                ByteBuffer.wrap(File(itemDir(itm.id), "dino.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            }.getOrNull()?.takeIf { it.remaining() == fmt.views * DIM } else null
            val depth = if (fmt.depth > 0) File(itemDir(itm.id), "depth.bin").takeIf { it.exists() }?.readBytes() else null
            val sq = q.sil(fmt.sil)
            val s1 = FloatArray(fmt.views); val cosv = arrayOfNulls<Float>(fmt.views)
            for (v in 0 until fmt.views) {
                val iou = max(LibMatch.iou(sq.bits, sq.count, bits, v * fmt.words, fmt.words),
                    LibMatch.iou(sq.bitsM, sq.countM, bits, v * fmt.words, fmt.words))
                if (dino != null) { var s = 0f; for (k in 0 until DIM) s += q.dino!![k] * dino.get(v * DIM + k); cosv[v] = s }
                s1[v] = LibMatch.stage1(iou, cosv[v])
            }
            val best = s1.indices.maxByOrNull { s1[it] } ?: continue
            val e = best / fmt.azCount
            val ring = FloatArray(fmt.azCount) { s1[e * fmt.azCount + it] }
            val f = LibMatch.refine(q, fmt, best, ring, bits, best * fmt.words, cosv[best], depth, best * fmt.depth * fmt.depth)
            out.add(Match(itm, f.score, best, f.iou, f.dino, q.aspect / max(1e-3f, asp?.get(best) ?: 1f),
                f.azimuth, f.elevation, f.mirrored, f.contour))
        }
        return out.sortedByDescending { it.score }.take(top)
    }

    // ------------------------------------------------------------------ importazione file
    companion object {
        const val DIM = LibMatch.DIM
        val FAMILIES = listOf("Umano", "Oggetti", "Meccanica", "Veicoli", "Natura", "Altro")

        /** Identità del lettore d'immagine (stessa regola di export_library.encoder_tag). */
        fun encoderTag(sg: TripoSgEngine?): String? {
            if (sg == null || !sg.ready) return null
            val m = sg.meta ?: return null
            val size = m.optJSONObject("image")?.optJSONArray("size")?.optInt(0, 224) ?: 224
            return "dinov2-$size-${m.optInt("encoder_version", 1)}"
        }

        /** STL (binario o testo), OBJ, 3MF → mesh. */
        fun import(name: String, input: InputStream): Mesh {
            val bytes = input.readBytes()
            val low = name.lowercase()
            return when {
                low.endsWith(".obj") -> readObj(String(bytes))
                low.endsWith(".3mf") -> read3mf(bytes)
                else -> readStl(bytes)
            }
        }

        private fun readStl(b: ByteArray): Mesh {
            if (b.size >= 84) {
                val nt = ByteBuffer.wrap(b, 80, 4).order(ByteOrder.LITTLE_ENDIAN).int
                if (nt > 0 && 84L + nt * 50L == b.size.toLong()) {
                    val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
                    val pos = FloatArray(nt * 9)
                    for (t in 0 until nt) { bb.position(84 + t * 50 + 12); for (q in 0 until 9) pos[t * 9 + q] = bb.float }
                    return weld(pos)
                }
            }
            // testo: «vertex x y z»
            val v = ArrayList<Float>()
            String(b).lineSequence().forEach { l ->
                val t = l.trim()
                if (t.startsWith("vertex")) t.split(Regex("\\s+")).drop(1).take(3).forEach { v.add(it.toFloat()) }
            }
            require(v.size >= 9) { "STL non riconosciuto" }
            return weld(v.toFloatArray())
        }

        private fun readObj(s: String): Mesh {
            val v = ArrayList<Float>(); val f = ArrayList<Int>()
            s.lineSequence().forEach { l ->
                val t = l.trim().split(Regex("\\s+"))
                when (t.firstOrNull()) {
                    "v" -> if (t.size >= 4) { v.add(t[1].toFloat()); v.add(t[2].toFloat()); v.add(t[3].toFloat()) }
                    "f" -> {
                        val ids = t.drop(1).map { it.substringBefore('/').toInt().let { i -> if (i < 0) v.size / 3 + i else i - 1 } }
                        for (k in 1 until ids.size - 1) { f.add(ids[0]); f.add(ids[k]); f.add(ids[k + 1]) }
                    }
                }
            }
            require(f.isNotEmpty()) { "OBJ senza facce" }
            return Mesh(v.toFloatArray(), f.toIntArray())
        }

        private fun read3mf(b: ByteArray): Mesh {
            val v = ArrayList<Float>(); val f = ArrayList<Int>()
            ZipInputStream(b.inputStream()).use { z ->
                while (true) {
                    val e = z.nextEntry ?: break
                    if (!e.name.endsWith(".model")) continue
                    val xml = String(z.readBytes())
                    val base = v.size / 3
                    Regex("<vertex\\s+x=\"([^\"]+)\"\\s+y=\"([^\"]+)\"\\s+z=\"([^\"]+)\"").findAll(xml).forEach { m ->
                        v.add(m.groupValues[1].toFloat()); v.add(m.groupValues[2].toFloat()); v.add(m.groupValues[3].toFloat())
                    }
                    Regex("<triangle\\s+v1=\"(\\d+)\"\\s+v2=\"(\\d+)\"\\s+v3=\"(\\d+)\"").findAll(xml).forEach { m ->
                        for (g in 1..3) f.add(base + m.groupValues[g].toInt())
                    }
                }
            }
            require(f.isNotEmpty()) { "3MF senza triangoli" }
            return Mesh(v.toFloatArray(), f.toIntArray())
        }

        /** Vertici uguali uniti (gli STL ripetono ogni vertice per ogni triangolo). */
        private fun weld(tri: FloatArray): Mesh {
            val map = HashMap<Long, Int>(); val pos = ArrayList<Float>(); val idx = IntArray(tri.size / 3)
            for (i in 0 until tri.size / 3) {
                val x = tri[i * 3]; val y = tri[i * 3 + 1]; val z = tri[i * 3 + 2]
                val key = ((x * 1000).toLong() * 73856093L) xor ((y * 1000).toLong() * 19349663L) xor ((z * 1000).toLong() * 83492791L)
                idx[i] = map.getOrPut(key) { pos.add(x); pos.add(y); pos.add(z); pos.size / 3 - 1 }
            }
            return Mesh(pos.toFloatArray(), idx)
        }

        private fun thumbFrom(img: LibMatch.Img): Bitmap {
            val size = img.size
            val p = IntArray(size * size) { q ->
                if (img.alpha[q] <= 0f) 0 else {
                    val r = (img.rgb[q * 3] * 255).toInt(); val g = (img.rgb[q * 3 + 1] * 255).toInt(); val b = (img.rgb[q * 3 + 2] * 255).toInt()
                    (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
            return Bitmap.createBitmap(p, size, size, Bitmap.Config.ARGB_8888)
        }

        internal fun Bitmap.compress(f: File) = f.outputStream().use { compress(Bitmap.CompressFormat.PNG, 100, it) }
    }
}
