package it.nik.foto3d.engine

import it.nik.foto3d.mesh.FloatList
import it.nik.foto3d.mesh.IntList
import it.nik.foto3d.mesh.Mesh
import it.nik.foto3d.mesh.Skin
import it.nik.foto3d.mesh.toScreen
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import java.util.zip.ZipInputStream
import kotlin.math.pow

/**
 * Lettore glTF 2.0: .glb, oppure .gltf con i suoi file in uno .zip (come li dà Sketchfab).
 * Triangoli di tutti i nodi con le loro trasformazioni; colori: COLOR_0, altrimenti la texture base campionata
 * ai vertici, altrimenti il colore del materiale. Uscita in mm-come-nel-file con Z su (glTF ha Y su, davanti +Z).
 * Non gestisce la compressione Draco/Meshopt (pochissimi modelli Sketchfab la usano): in quel caso errore chiaro.
 */
object Gltf {
    /**
     * decodeImage: byte di un PNG/JPEG → (larghezza, altezza, pixel ARGB) oppure null.
     * [skin], se c'è, si riempie con le coordinate della texture e le immagini, per leggere i colori anche dentro i triangoli.
     */
    fun read(bytes: ByteArray, decodeImage: (ByteArray) -> Triple<Int, Int, IntArray>?, maxTriangles: Int = 3_000_000, skin: Skin? = null): Mesh {
        val files = HashMap<String, ByteArray>()
        val json: JSONObject
        var glbBin: ByteArray? = null
        if (bytes.size >= 12 && le(bytes, 0) == 0x46546C67) {  // «glTF»
            var o = 12; var js: String? = null
            while (o + 8 <= bytes.size) {
                val len = le(bytes, o); val type = le(bytes, o + 4)
                val chunk = bytes.copyOfRange(o + 8, o + 8 + len)
                if (type == 0x4E4F534A) js = String(chunk, Charsets.UTF_8) else if (type == 0x004E4942) glbBin = chunk
                o += 8 + len
            }
            json = JSONObject(js ?: throw IllegalArgumentException("GLB senza JSON"))
        } else if (bytes.size > 4 && bytes[0] == 'P'.code.toByte() && bytes[1] == 'K'.code.toByte()) {
            ZipInputStream(ByteArrayInputStream(bytes)).use { z ->
                while (true) { val e = z.nextEntry ?: break; if (!e.isDirectory) files[e.name.replace('\\', '/')] = z.readBytes() }
            }
            val g = files.keys.filter { it.endsWith(".gltf", true) }.minByOrNull { it.count { c -> c == '/' } }
            if (g == null) {
                val glb = files.keys.firstOrNull { it.endsWith(".glb", true) } ?: throw IllegalArgumentException("zip senza .gltf/.glb")
                return read(files[glb]!!, decodeImage, maxTriangles, skin)
            }
            json = JSONObject(String(files[g]!!, Charsets.UTF_8))
            val base = g.substringBeforeLast('/', "")
            if (base.isNotEmpty()) {  // percorsi relativi al .gltf
                for (k in files.keys.toList()) if (k.startsWith("$base/")) files[k.removePrefix("$base/")] = files[k]!!
            }
        } else json = JSONObject(String(bytes, Charsets.UTF_8))

        val ext = json.optJSONArray("extensionsRequired")
        if (ext != null) for (i in 0 until ext.length()) {
            val n = ext.getString(i)
            if (n.contains("draco", true) || n.contains("meshopt", true)) throw IllegalArgumentException("modello compresso ($n): non supportato")
        }
        val buffers = json.optJSONArray("buffers") ?: JSONArray()
        val bufData = Array(buffers.length()) { i ->
            val b = buffers.getJSONObject(i); val uri = b.optString("uri", "")
            when {
                uri.isEmpty() -> glbBin ?: ByteArray(0)
                uri.startsWith("data:") -> Base64.getDecoder().decode(uri.substringAfter(","))
                else -> files[java.net.URLDecoder.decode(uri, "UTF-8")] ?: files[uri] ?: throw IllegalArgumentException("manca $uri")
            }
        }
        val views = json.optJSONArray("bufferViews") ?: JSONArray()
        val accs = json.optJSONArray("accessors") ?: JSONArray()

        fun viewBytes(vi: Int): Triple<ByteArray, Int, Int> {
            val v = views.getJSONObject(vi)
            return Triple(bufData[v.optInt("buffer", 0)], v.optInt("byteOffset", 0), v.optInt("byteStride", 0))
        }

        /** Accessore → float (normalizzati se serve), comps valori per elemento. */
        fun floats(ai: Int): Pair<FloatArray, Int> {
            val a = accs.getJSONObject(ai)
            val count = a.getInt("count")
            val comps = when (a.getString("type")) { "SCALAR" -> 1; "VEC2" -> 2; "VEC3" -> 3; "VEC4" -> 4; "MAT4" -> 16; else -> 1 }
            val ct = a.getInt("componentType"); val norm = a.optBoolean("normalized", false)
            val size = when (ct) { 5120, 5121 -> 1; 5122, 5123 -> 2; else -> 4 }
            val out = FloatArray(count * comps)
            if (!a.has("bufferView")) return out to comps
            val (buf, vo, stride0) = viewBytes(a.getInt("bufferView"))
            val stride = if (stride0 > 0) stride0 else comps * size
            val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
            val start = vo + a.optInt("byteOffset", 0)
            for (i in 0 until count) for (c in 0 until comps) {
                val p = start + i * stride + c * size
                out[i * comps + c] = when (ct) {
                    5126 -> bb.getFloat(p)
                    5121 -> (buf[p].toInt() and 0xFF).let { if (norm) it / 255f else it.toFloat() }
                    5120 -> buf[p].toInt().let { if (norm) max(it / 127f, -1f) else it.toFloat() }
                    5123 -> (bb.getShort(p).toInt() and 0xFFFF).let { if (norm) it / 65535f else it.toFloat() }
                    5122 -> bb.getShort(p).toInt().let { if (norm) max(it / 32767f, -1f) else it.toFloat() }
                    5125 -> (bb.getInt(p).toLong() and 0xFFFFFFFFL).toFloat()
                    else -> 0f
                }
            }
            return out to comps
        }

        fun ints(ai: Int): IntArray {
            val a = accs.getJSONObject(ai)
            val count = a.getInt("count"); val ct = a.getInt("componentType")
            val (buf, vo, _) = viewBytes(a.getInt("bufferView"))
            val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
            val start = vo + a.optInt("byteOffset", 0)
            return IntArray(count) { i ->
                when (ct) { 5121 -> buf[start + i].toInt() and 0xFF; 5123 -> bb.getShort(start + i * 2).toInt() and 0xFFFF; else -> bb.getInt(start + i * 4) }
            }
        }

        // texture base dei materiali (campionate ai vertici)
        val images = json.optJSONArray("images") ?: JSONArray()
        val textures = json.optJSONArray("textures") ?: JSONArray()
        val imgCache = HashMap<Int, Triple<Int, Int, IntArray>?>()
        fun image(ti: Int): Triple<Int, Int, IntArray>? {
            val src = textures.optJSONObject(ti)?.optInt("source", -1) ?: -1
            if (src < 0) return null
            return imgCache.getOrPut(src) {
                runCatching {
                    val im = images.getJSONObject(src)
                    val data = when {
                        im.has("bufferView") -> viewBytes(im.getInt("bufferView")).let { (b, o, _) ->
                            b.copyOfRange(o, o + views.getJSONObject(im.getInt("bufferView")).getInt("byteLength")) }
                        im.optString("uri").startsWith("data:") -> Base64.getDecoder().decode(im.getString("uri").substringAfter(","))
                        else -> im.optString("uri").let { u -> files[java.net.URLDecoder.decode(u, "UTF-8")] ?: files[u] }
                    }
                    data?.let(decodeImage)
                }.getOrNull()
            }
        }
        val materials = json.optJSONArray("materials") ?: JSONArray()
        // colori dei punti e del materiale sono luce (lineari): qui servono come si vedono. I GLB scritti dall'app fino al 28/12/2026 li avevano già così
        val old = json.optJSONObject("asset")?.optString("generator") == "Foto3D scanner"
        fun seen(v: Float) = if (old) v else toScreen(v)

        val pos = FloatList(1 shl 14); val col = FloatList(1 shl 14); val idx = IntList(1 shl 14)
        val meshes = json.optJSONArray("meshes") ?: JSONArray()
        val nodes = json.optJSONArray("nodes") ?: JSONArray()

        // qui tutto diventa una superficie sola e opaca: un vetro coprirebbe quello che ha dietro
        fun glass(p: JSONObject) = (materials.optJSONObject(p.optInt("material", -1))?.optJSONObject("extensions")
            ?.optJSONObject("KHR_materials_transmission")?.optDouble("transmissionFactor", 0.0) ?: 0.0) > 0.5
        val solid = (0 until meshes.length()).any { i ->
            meshes.getJSONObject(i).optJSONArray("primitives")?.let { ps -> (0 until ps.length()).any { !glass(ps.getJSONObject(it)) } } == true }

        fun addMesh(mi: Int, m: FloatArray) {
            val prims = meshes.getJSONObject(mi).optJSONArray("primitives") ?: return
            for (pi in 0 until prims.length()) {
                val p = prims.getJSONObject(pi)
                if (p.optInt("mode", 4) != 4) continue
                val at = p.getJSONObject("attributes")
                if (!at.has("POSITION") || (solid && glass(p))) continue
                val (pp, _) = floats(at.getInt("POSITION"))
                val nv = pp.size / 3
                val base = pos.size / 3
                // colore: texture × COLOR_0 × fattore del materiale, quello che c'è
                val mat = materials.optJSONObject(p.optInt("material", -1))?.optJSONObject("pbrMetallicRoughness")
                // senza fattore lo standard dice 1; il grigio chiaro è solo per chi non ha né colori né texture
                val bare = if (at.has("COLOR_0") || mat?.has("baseColorTexture") == true) 1f else 0.78f
                val fac = mat?.optJSONArray("baseColorFactor")?.let { a -> FloatArray(3) { a.optDouble(it, 1.0).toFloat() } } ?: floatArrayOf(bare, bare, bare)
                val vc: FloatArray? = if (at.has("COLOR_0")) floats(at.getInt("COLOR_0")).let { (c, k) -> FloatArray(nv * 3) { c[(it / 3) * k + it % 3] * fac[it % 3] } } else null
                val tex = mat?.optJSONObject("baseColorTexture")
                val uvSet = tex?.optInt("texCoord", 0) ?: 0
                val img = if (tex != null && at.has("TEXCOORD_$uvSet")) image(tex.getInt("index")) else null
                val uv = if (img != null) floats(at.getInt("TEXCOORD_$uvSet")).first else null
                val skinTex = if (skin != null && img != null && uv != null) { skin.tex.add(Skin.Tex(img.first, img.second, img.third, fac)); skin.tex.size - 1 } else -1
                if (skin != null) for (v in 0 until nv * 2) skin.uv.add(uv?.get(v) ?: 0f)
                for (v in 0 until nv) {
                    val x = pp[v * 3]; val y = pp[v * 3 + 1]; val z = pp[v * 3 + 2]
                    val tx = m[0] * x + m[4] * y + m[8] * z + m[12]
                    val ty = m[1] * x + m[5] * y + m[9] * z + m[13]
                    val tz = m[2] * x + m[6] * y + m[10] * z + m[14]
                    pos.add(tx); pos.add(-tz); pos.add(ty)  // Y su → Z su, davanti +Z → −Y
                    if (img != null && uv != null) {
                        val (w, h, px) = img
                        val u = uv[v * 2] - kotlin.math.floor(uv[v * 2]); val vv = uv[v * 2 + 1] - kotlin.math.floor(uv[v * 2 + 1])
                        val c = px[((vv * h).toInt().coerceIn(0, h - 1)) * w + (u * w).toInt().coerceIn(0, w - 1)]
                        // i colori dei punti sono luce (lineari), quelli della texture sono già dello schermo
                        fun shade(k: Int) = if (vc == null) fac[k] else fac[k] * (vc[v * 3 + k] / max(fac[k], 1e-6f)).coerceIn(0f, 1f).pow(1f / 2.2f)
                        col.add(((c shr 16) and 255) / 255f * shade(0)); col.add(((c shr 8) and 255) / 255f * shade(1)); col.add((c and 255) / 255f * shade(2))
                    } else if (vc != null) { for (c in 0..2) col.add(seen(vc[v * 3 + c])) }
                    else if (mat?.has("baseColorFactor") == true) { for (c in 0..2) col.add(seen(fac[c])) }
                    else { col.add(fac[0]); col.add(fac[1]); col.add(fac[2]) }
                }
                val ii = if (p.has("indices")) ints(p.getInt("indices")) else IntArray(nv) { it }
                // trasformazione con determinante negativo: si inverte l'ordine per tenere le facce verso fuori
                val det = m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2])
                for (t in 0 until ii.size / 3) {
                    val a = ii[t * 3]; val b = ii[t * 3 + 1]; val c = ii[t * 3 + 2]
                    if (a >= nv || b >= nv || c >= nv) continue
                    if (det < 0) { idx.add(base + a); idx.add(base + c); idx.add(base + b) } else { idx.add(base + a); idx.add(base + b); idx.add(base + c) }
                    skin?.tri?.add(skinTex)
                }
                if (idx.size / 3 > maxTriangles) throw IllegalArgumentException("modello troppo pesante (oltre ${maxTriangles / 1_000_000} milioni di triangoli)")
            }
        }

        fun local(n: JSONObject): FloatArray {
            n.optJSONArray("matrix")?.let { a -> if (a.length() == 16) return FloatArray(16) { a.getDouble(it).toFloat() } }
            val t = n.optJSONArray("translation"); val r = n.optJSONArray("rotation"); val s = n.optJSONArray("scale")
            val tx = t?.optDouble(0, 0.0)?.toFloat() ?: 0f; val ty = t?.optDouble(1, 0.0)?.toFloat() ?: 0f; val tz = t?.optDouble(2, 0.0)?.toFloat() ?: 0f
            val qx = r?.optDouble(0, 0.0)?.toFloat() ?: 0f; val qy = r?.optDouble(1, 0.0)?.toFloat() ?: 0f
            val qz = r?.optDouble(2, 0.0)?.toFloat() ?: 0f; val qw = r?.optDouble(3, 1.0)?.toFloat() ?: 1f
            val sx = s?.optDouble(0, 1.0)?.toFloat() ?: 1f; val sy = s?.optDouble(1, 1.0)?.toFloat() ?: 1f; val sz = s?.optDouble(2, 1.0)?.toFloat() ?: 1f
            // colonna per colonna (come glTF): R·S, poi la traslazione
            return floatArrayOf(
                (1 - 2 * (qy * qy + qz * qz)) * sx, (2 * (qx * qy + qz * qw)) * sx, (2 * (qx * qz - qy * qw)) * sx, 0f,
                (2 * (qx * qy - qz * qw)) * sy, (1 - 2 * (qx * qx + qz * qz)) * sy, (2 * (qy * qz + qx * qw)) * sy, 0f,
                (2 * (qx * qz + qy * qw)) * sz, (2 * (qy * qz - qx * qw)) * sz, (1 - 2 * (qx * qx + qy * qy)) * sz, 0f,
                tx, ty, tz, 1f)
        }

        fun mul(a: FloatArray, b: FloatArray) = FloatArray(16) { k -> val c = k / 4; val r = k % 4; (0..3).sumOf { (a[it * 4 + r] * b[c * 4 + it]).toDouble() }.toFloat() }

        fun visit(ni: Int, parent: FloatArray, depth: Int) {
            if (depth > 64) return
            val n = nodes.getJSONObject(ni)
            // occhi a strati (server/occhi.py): in una superficie sola non possono stare, al loro posto torna la pelle di prima (qui sotto)
            if (n.optJSONObject("extras")?.optString("foto3d") == "occhi") return
            val m = mul(parent, local(n))
            if (n.has("mesh")) addMesh(n.getInt("mesh"), m)
            n.optJSONArray("children")?.let { c -> for (i in 0 until c.length()) visit(c.getInt(i), m, depth + 1) }
        }

        val id = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
        val scenes = json.optJSONArray("scenes")
        val roots = scenes?.optJSONObject(json.optInt("scene", 0))?.optJSONArray("nodes")
        if (roots != null) for (i in 0 until roots.length()) visit(roots.getInt(i), id, 0)
        else if (nodes.length() > 0) {
            val child = HashSet<Int>()
            for (i in 0 until nodes.length()) nodes.getJSONObject(i).optJSONArray("children")?.let { c -> for (k in 0 until c.length()) child.add(c.getInt(k)) }
            for (i in 0 until nodes.length()) if (i !in child) visit(i, id, 0)
        } else for (mi in 0 until meshes.length()) addMesh(mi, id)
        for (mi in 0 until meshes.length()) {
            val x = meshes.getJSONObject(mi).optJSONObject("extras") ?: continue
            // «solo colori» (server/occhi.py): gli occhi dov'erano prima della fisionomia. Servono a chi legge i colori ([skin]); come superficie sarebbe un doppione
            if (x.optString("solo") == "colori" && skin == null) continue
            if (x.optString("foto3d") == "prima") addMesh(mi, x.optJSONArray("matrice")?.let { a -> FloatArray(16) { a.getDouble(it).toFloat() } } ?: id)
        }
        require(idx.size > 0) { "glTF senza triangoli" }
        return Mesh(pos.toArray(), idx.toArray(), col.toArray())
    }

    private fun le(b: ByteArray, o: Int) = (b[o].toInt() and 255) or ((b[o + 1].toInt() and 255) shl 8) or
        ((b[o + 2].toInt() and 255) shl 16) or ((b[o + 3].toInt() and 255) shl 24)

    private fun max(a: Float, b: Float) = if (a > b) a else b
}
