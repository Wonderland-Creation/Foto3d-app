package it.nik.foto3d.engine

import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.zip.GZIPInputStream
import kotlin.math.max

/**
 * «Libreria pronta»: migliaia di modelli veri con licenza libera (Google Scanned Objects, Objaverse CC0/CC-BY),
 * già controllati, messi in posa standard e descritti su GitHub come fa l'app. Sul telefono sta solo l'indice
 * (decine di MB); il modello 3D vero si scarica quando lo scegli e diventa un modello della tua libreria.
 * Formati 1 e 2: vedi tools/export_library.py e LibMatch.
 */
class Catalog(val dir: File) {
    class Entry(val n: Int, val key: String, val name: String, val family: String, val license: String, val author: String,
                val url: String, val size: FloatArray, val part: Int, val off: Long, val len: Int, val thumbOff: Long, val thumbLen: Int,
                val info: JSONObject?)

    class Hit(val entry: Entry, val score: Float, val view: Int, val iou: Float, val dino: Float?, val aspect: Float,
              val azimuth: Float, val elevation: Float, val mirrored: Boolean, val contour: Float)

    /** Sagome (0/1 per pixel), rapporti, profondità e impronte (float) di un modello, come li salva la tua libreria. */
    class Descriptors(val sil: ByteArray, val aspect: ByteArray, val depth: ByteArray?, val dino: ByteArray?)

    /** sil: sagome a bit lette dal file mappato in memoria (centinaia di MB col formato 2: non si caricano nell'heap). */
    /**
     * dino: impronte quantizzate (dDim numeri per vista). Pacchetto 3: dDim = 256 componenti principali; allora
     * pcaMean (1024) e pcaComp (256 × 1024, righe) danno coseno(q, x) ≈ q·media + (C q)·z.
     */
    private class Data(val meta: JSONObject, val fmt: LibMatch.Format, val entries: List<Entry>, val sil: java.nio.LongBuffer,
                       val aspect: FloatArray, val depth: MappedByteBuffer?, val dino: MappedByteBuffer?, val dscale: FloatArray?,
                       val dDim: Int, val pcaMean: FloatArray?, val pcaComp: FloatArray?)

    @Volatile private var data: Data? = null

    val installed: Boolean get() = File(dir, "index.json").exists() && File(dir, "sil.bin").exists()
    val count: Int get() = load()?.entries?.size ?: 0
    val version: Long get() = load()?.meta?.optLong("version", 0) ?: 0
    val formatVersion: Int get() = load()?.meta?.optInt("format", 1) ?: 0
    val hasDino: Boolean get() = load()?.dino != null
    val encoder: String? get() = load()?.meta?.optString("encoder")?.takeIf { it.isNotBlank() && it != "null" }

    fun invalidate() { data = null }

    private fun map(f: File): MappedByteBuffer = RandomAccessFile(f, "r").use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, f.length()) }

    private fun load(): Data? {
        data?.let { return it }
        if (!installed) return null
        return synchronized(this) {
            data ?: runCatching {
                val meta = JSONObject(File(dir, "index.json").readText())
                val fmt = LibMatch.Format.of(meta.optInt("format", 1))
                require(meta.optInt("views", fmt.views) == fmt.views && meta.optInt("sil", fmt.sil) == fmt.sil) { "formato sconosciuto" }
                val arr = meta.getJSONArray("items")
                val list = ArrayList<Entry>(arr.length())
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val s = o.optJSONArray("size")
                    val info = JSONObject()
                    for (k in listOf("sym", "q", "fam", "sub", "real", "sizeSrc")) if (o.has(k)) info.put(k, o.get(k))
                    list.add(Entry(i, o.optString("key"), o.optString("name"), o.optString("family", "Oggetti"), o.optString("license"),
                        o.optString("author"), o.optString("url"), FloatArray(3) { s?.optDouble(it, 0.0)?.toFloat() ?: 0f },
                        o.optInt("m", 0), o.getLong("o"), o.getInt("b"), o.optLong("to", -1), o.optInt("tb", 0),
                        info.takeIf { it.length() > 0 }))
                }
                val n = list.size
                val silBytes = fmt.sil * fmt.sil / 8
                val sf0 = File(dir, "sil.bin")
                require(sf0.length() == n.toLong() * fmt.views * silBytes) { "sagome incomplete" }
                val sil = map(sf0).order(ByteOrder.LITTLE_ENDIAN).asLongBuffer()
                val ab = File(dir, "aspect.bin").readBytes()
                val asp = FloatArray(n * fmt.views).also { ByteBuffer.wrap(ab).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
                val dpf = File(dir, "depth.bin")
                val depth = if (fmt.depth > 0 && dpf.length() == n.toLong() * fmt.views * fmt.depth * fmt.depth) map(dpf) else null
                val df = File(dir, "dino.bin"); val sf = File(dir, "dscale.bin")
                val dDim = meta.optJSONObject("pca")?.optInt("dim", LibMatch.DIM) ?: LibMatch.DIM
                var pMean: FloatArray? = null; var pComp: FloatArray? = null
                if (dDim != LibMatch.DIM) {
                    val pf = File(dir, "pca.bin")
                    require(pf.length() == (LibMatch.DIM + dDim.toLong() * LibMatch.DIM) * 4) { "pca.bin incompleto" }
                    val fb = ByteBuffer.wrap(pf.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    pMean = FloatArray(LibMatch.DIM).also { fb.get(it) }
                    pComp = FloatArray(dDim * LibMatch.DIM).also { fb.get(it) }
                }
                var dino: MappedByteBuffer? = null; var dsc: FloatArray? = null
                if (meta.optBoolean("dino") && df.length() == n.toLong() * fmt.views * dDim && sf.length() == n.toLong() * fmt.views * 4) {
                    dino = map(df)
                    dsc = FloatArray(n * fmt.views).also { ByteBuffer.wrap(sf.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
                }
                Data(meta, fmt, list, sil, asp, depth, dino, dsc, dDim, pMean, pComp)
            }.getOrNull().also { data = it }
        }
    }

    /**
     * I più simili alla foto, in due passi (LibMatch): passo 1 su tutto (sagoma anche specchiata + contenuto),
     * passo 2 sui migliori (contorno, profondità, angolo fine). family = solo quella famiglia.
     */
    fun search(q: LibMatch.Query, top: Int = 6, family: String? = null): List<Hit> {
        val d = load() ?: return emptyList()
        val fmt = d.fmt
        val sq = q.sil(fmt.sil)
        val dim = d.dDim
        // impronta della foto nello spazio delle impronte della libreria (ridotto, se c'è la PCA)
        var qBase = 0f
        val qq: Pair<ByteArray, Float>? = if (q.dino != null && d.dino != null && d.dscale != null) {
            if (d.pcaMean != null && d.pcaComp != null) {
                val v = q.dino!!
                for (k in 0 until LibMatch.DIM) qBase += v[k] * d.pcaMean[k]
                val p = FloatArray(dim) { r -> var t = 0f; val o = r * LibMatch.DIM; for (k in 0 until LibMatch.DIM) t += d.pcaComp[o + k] * v[k]; t }
                LibMatch.quantize(p)
            } else q.dinoQ
        } else null
        val row = ByteArray(dim)
        class Cand(val e: Entry, val v: Int, val s1: Float, val ring: FloatArray, val cos: Float?)
        val keep = max(top * 5, 24)
        val best = java.util.PriorityQueue<Cand>(compareBy { it.s1 })
        val s1 = FloatArray(fmt.views); val cosv = arrayOfNulls<Float>(fmt.views)
        val block = LongArray(fmt.views * fmt.words)  // le sagome di un modello, copiate dal file mappato
        for (e in d.entries) {
            if (family != null && e.family != family) continue
            readSil(d, e.n, block)
            for (v in 0 until fmt.views) {
                val base = v * fmt.words
                val iou = max(LibMatch.iou(sq.bits, sq.count, block, base, fmt.words), LibMatch.iou(sq.bitsM, sq.countM, block, base, fmt.words))
                var c: Float? = null
                if (qq != null) {
                    val dd = d.dino!!; val qv = qq.first
                    synchronized(dd) { dd.position((e.n * fmt.views + v) * dim); dd.get(row) }
                    var s = 0
                    for (k in 0 until dim) s += qv[k] * row[k]
                    c = qBase + s * qq.second * d.dscale!![e.n * fmt.views + v]
                }
                cosv[v] = c; s1[v] = LibMatch.stage1(iou, c)
            }
            var bv = 0
            for (v in 1 until fmt.views) if (s1[v] > s1[bv]) bv = v
            if (best.size >= keep && s1[bv] <= best.peek()!!.s1) continue
            val ring = FloatArray(fmt.azCount) { s1[(bv / fmt.azCount) * fmt.azCount + it] }
            best.add(Cand(e, bv, s1[bv], ring, cosv[bv]))
            if (best.size > keep) best.poll()
        }
        val nd = fmt.depth * fmt.depth
        val depthRow = if (d.depth != null && q.depth != null) ByteArray(nd) else null
        return best.map { c ->
            val dep = depthRow?.also { r -> synchronized(d.depth!!) { d.depth.position((c.e.n * fmt.views + c.v) * nd); d.depth.get(r) } }
            val bl = LongArray(fmt.views * fmt.words).also { readSil(d, c.e.n, it) }
            val f = LibMatch.refine(q, fmt, c.v, c.ring, bl, c.v * fmt.words, c.cos, dep?.copyOf(), 0)
            Hit(c.e, f.score, c.v, f.iou, f.dino, q.aspect / max(1e-3f, d.aspect[c.e.n * fmt.views + c.v]),
                f.azimuth, f.elevation, f.mirrored, f.contour)
        }.sortedByDescending { it.score }.take(top)
    }

    private fun readSil(d: Data, n: Int, out: LongArray) {
        synchronized(d.sil) { d.sil.position(n * d.fmt.views * d.fmt.words); d.sil.get(out) }
    }

    fun entry(n: Int): Entry? = load()?.entries?.getOrNull(n)

    /** Anteprima JPEG (dal file locale delle anteprime). */
    fun thumbBytes(e: Entry): ByteArray? {
        if (e.thumbOff < 0 || e.thumbLen <= 0) return null
        val f = File(dir, "anteprime.bin"); if (!f.exists()) return null
        return RandomAccessFile(f, "r").use { r -> r.seek(e.thumbOff); ByteArray(e.thumbLen).also { r.readFully(it) } }
    }

    /** Sagome, rapporti, profondità e impronte di un modello, nel formato dei file della libreria. */
    fun descriptors(e: Entry): Descriptors {
        val d = load() ?: throw IllegalStateException("indice non caricato")
        val fmt = d.fmt
        val n = fmt.sil * fmt.sil
        val sil = ByteArray(fmt.views * n)
        val bl = LongArray(fmt.views * fmt.words).also { readSil(d, e.n, it) }
        for (v in 0 until fmt.views) LibMatch.unpack(bl, v * fmt.words, n).copyInto(sil, v * n)
        val ab = ByteBuffer.allocate(fmt.views * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in 0 until fmt.views) ab.putFloat(d.aspect[e.n * fmt.views + v])
        val nd = fmt.depth * fmt.depth
        val depth = d.depth?.let { m -> ByteArray(fmt.views * nd).also { r -> synchronized(m) { m.position(e.n * fmt.views * nd); m.get(r) } } }
        val dino = if (d.dino != null && d.dscale != null) {
            val dim = d.dDim
            val bb = ByteBuffer.allocate(fmt.views * LibMatch.DIM * 4).order(ByteOrder.LITTLE_ENDIAN)
            val row = ByteArray(dim)
            val full = FloatArray(LibMatch.DIM)
            for (v in 0 until fmt.views) {
                synchronized(d.dino) { d.dino.position((e.n * fmt.views + v) * dim); d.dino.get(row) }
                val sc = d.dscale[e.n * fmt.views + v]
                if (d.pcaMean != null && d.pcaComp != null) {
                    // ricostruita: media + Cᵀ z, poi normalizzata (come le impronte calcolate dal telefono)
                    d.pcaMean.copyInto(full)
                    for (r in 0 until dim) { val z = row[r] * sc; val o = r * LibMatch.DIM; for (k in 0 until LibMatch.DIM) full[k] += d.pcaComp[o + k] * z }
                    var nn = 0f; for (x in full) nn += x * x
                    val inv = 1f / kotlin.math.sqrt(nn).coerceAtLeast(1e-6f)
                    for (k in 0 until LibMatch.DIM) bb.putFloat(full[k] * inv)
                } else for (k in 0 until LibMatch.DIM) bb.putFloat(row[k] * sc)
            }
            bb.array()
        } else null
        return Descriptors(sil, ab.array(), depth, dino)
    }

    /**
     * Scarica UN modello dal file grande della release, solo i suoi byte (richiesta «Range»); se il server
     * manda tutto il file, si salta fino al punto giusto. Torna la mesh nel formato di Mesh.save.
     */
    fun fetchModel(baseUrl: String, e: Entry): ByteArray {
        val url = baseUrl.trim().trimEnd('/') + "/modelli_${e.part}.bin"
        val client = okhttp3.OkHttpClient.Builder().connectTimeout(15, java.util.concurrent.TimeUnit.SECONDS)
            .readTimeout(3, java.util.concurrent.TimeUnit.MINUTES).build()
        val req = okhttp3.Request.Builder().url(url).header("Range", "bytes=${e.off}-${e.off + e.len - 1}").build()
        client.newCall(req).execute().use { r ->
            if (!r.isSuccessful) throw java.io.IOException("Errore ${r.code} scaricando il modello")
            val ins = r.body?.byteStream() ?: throw java.io.IOException("Risposta vuota")
            if (r.code != 206) {
                var skip = e.off
                while (skip > 0) { val k = ins.skip(skip); if (k > 0) skip -= k else { if (ins.read() < 0) throw java.io.IOException("file troncato"); skip-- } }
            }
            val raw = ByteArray(e.len)
            var o = 0
            while (o < e.len) { val k = ins.read(raw, o, e.len - o); if (k < 0) throw java.io.IOException("file troncato"); o += k }
            return inflate(raw.inputStream())
        }
    }

    /** Mesh del modello (formato Mesh.save) da un flusso compresso: quello scaricato dalla release. */
    fun inflate(gz: InputStream): ByteArray = GZIPInputStream(gz).use { it.readBytes() }

    companion object {
        /**
         * File da scaricare per la ricerca (i modelli si prendono uno per volta). I «.gz» (pacchetto 3) si
         * scompattano subito col nome senza «.gz».
         */
        val INDEX_FILES = listOf("index.json", "sil.bin", "sil.bin.gz", "aspect.bin", "depth.bin", "depth.bin.gz",
            "dino.bin", "dino.bin.gz", "dscale.bin", "pca.bin", "anteprime.bin", "testa.bin")
    }
}
