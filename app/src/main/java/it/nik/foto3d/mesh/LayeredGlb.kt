package it.nik.foto3d.mesh

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Il modello con gli occhi a strati in un GLB (glTF 2.0): metri, Y in su. I pezzi nuovi sono nodi segnati con extras.foto3d = "occhi"; la pelle che è stata
 * tolta resta in una mesh che nessun nodo mostra (extras.foto3d = "prima"), così Clean Studio e gli altri attrezzi, qui e sul PC, ritrovano il modello intero.
 */
object LayeredGlb {
    private class Sink(val o: OutputStream) {
        val b: ByteBuffer = ByteBuffer.allocate(1 shl 16).order(ByteOrder.LITTLE_ENDIAN)
        fun room(n: Int) { if (b.remaining() < n) flush() }
        fun flush() { o.write(b.array(), 0, b.position()); b.clear() }
        fun f(v: Float) { room(4); b.putFloat(if (v.isFinite()) v else 0f) }
        fun i(v: Int) { room(4); b.putInt(v) }
        /** Luce 0-1 in 16 bit: con 8 le ombre verrebbero a gradini. */
        fun u16(v: Float) { room(2); b.putShort((v.coerceIn(0f, 1f) * 65535f + .5f).toInt().toShort()) }
        fun bytes(a: ByteArray) { flush(); o.write(a) }
    }

    private fun js(v: Any?): String = when (v) {
        null -> "null"
        is Map<*, *> -> v.entries.joinToString(",", "{", "}") { "\"${it.key}\":${js(it.value)}" }
        is List<*> -> v.joinToString(",", "[", "]") { js(it) }
        is String -> "\"" + v.replace("\\", "\\\\").replace("\"", "\\\"").filter { it >= ' ' } + "\""
        else -> v.toString()
    }

    /** [atlas] e [png] = la texture del modello (Textured.bake), altrimenti colori per vertice. [encode] = immagine → JPEG o PNG. */
    fun write(r: LayeredEyes.Result, f: File, name: String, atlas: Textured.Atlas? = null, png: ByteArray? = null, encode: (Pixels) -> ByteArray) {
        val m = r.mesh; val nt = m.tCount
        val views = ArrayList<Map<String, Any>>(); val writers = ArrayList<(Sink) -> Unit>(); val acc = ArrayList<Map<String, Any>>(); var off = 0
        val images = ArrayList<Any>(); val textures = ArrayList<Any>(); val mats = ArrayList<Any>(); val used = java.util.TreeSet<String>()
        fun view(len: Int, target: Int, w: (Sink) -> Unit): Int {
            val pad = (4 - len % 4) % 4
            views.add(if (target > 0) mapOf("buffer" to 0, "byteOffset" to off, "byteLength" to len, "target" to target) else mapOf("buffer" to 0, "byteOffset" to off, "byteLength" to len))
            writers.add { s -> w(s); repeat(pad) { s.room(1); s.b.put(0) } }
            off += len + pad
            return views.size - 1
        }
        fun vec(n: Int, k: Int, limits: Boolean = false, at: (Int) -> Float): Int {
            val a = LinkedHashMap<String, Any>()
            a["bufferView"] = view(n * k * 4, 34962) { s -> for (i in 0 until n * k) s.f(at(i)) }
            a["componentType"] = 5126; a["count"] = n; a["type"] = "VEC$k"
            if (limits) {
                val lo = FloatArray(k) { Float.MAX_VALUE }; val hi = FloatArray(k) { -Float.MAX_VALUE }
                for (i in 0 until n * k) { val v = at(i); if (v < lo[i % k]) lo[i % k] = v; if (v > hi[i % k]) hi[i % k] = v }
                a["min"] = lo.toList(); a["max"] = hi.toList()
            }
            acc.add(a); return acc.size - 1
        }
        fun light(n: Int, at: (Int) -> Float): Int {
            acc.add(mapOf("bufferView" to view(n * 8, 34962) { s -> for (i in 0 until n) { for (c in 0..2) s.u16(at(i * 3 + c)); s.u16(1f) } }, "componentType" to 5123, "normalized" to true, "count" to n, "type" to "VEC4"))
            return acc.size - 1
        }
        /** Normali lunghe 1, come vuole il formato: i triangoli piatti ne lasciano qualcuna nulla. */
        fun normals(n: Int, at: (Int, Int) -> Float): Int {
            acc.add(mapOf("bufferView" to view(n * 12, 34962) { s ->
                for (i in 0 until n) {
                    val x = at(i, 0); val y = at(i, 1); val z = at(i, 2); val l = kotlin.math.sqrt(x * x + y * y + z * z)
                    if (l > 1e-6f && l.isFinite()) { s.f(x / l); s.f(y / l); s.f(z / l) } else { s.f(0f); s.f(0f); s.f(1f) }
                }
            }, "componentType" to 5126, "count" to n, "type" to "VEC3")); return acc.size - 1
        }
        fun index(n: Int, w: (Sink) -> Unit): Int { acc.add(mapOf("bufferView" to view(n * 4, 34963, w), "componentType" to 5125, "count" to n, "type" to "SCALAR")); return acc.size - 1 }
        fun texture(data: ByteArray): Map<String, Any> {
            images.add(mapOf("bufferView" to view(data.size, 0) { it.bytes(data) }, "mimeType" to if (data[0] == 0x89.toByte()) "image/png" else "image/jpeg"))
            textures.add(mapOf("source" to images.size - 1, "sampler" to 0)); return mapOf("index" to textures.size - 1)
        }
        val known = HashMap<EyeMaterial, Int>()
        fun material(e: EyeMaterial) = known.getOrPut(e) {
            val p = linkedMapOf<String, Any>("baseColorFactor" to listOf(e.r, e.g, e.b, e.alpha), "metallicFactor" to 0, "roughnessFactor" to e.rough)
            if (e.tex != null) p["baseColorTexture"] = texture(encode(e.tex))
            val wet = e.wet?.let { texture(encode(it)) }; if (wet != null) p["metallicRoughnessTexture"] = wet
            val x = LinkedHashMap<String, Any>()
            if (e.glass > 0) { x["KHR_materials_transmission"] = mapOf("transmissionFactor" to 1); x["KHR_materials_ior"] = mapOf("ior" to e.glass) }
            if (e.shine < 1) x["KHR_materials_specular"] = mapOf("specularFactor" to e.shine)
            if (e.dark) x["KHR_materials_unlit"] = emptyMap<String, Any>()
            used.addAll(x.keys)
            val o = linkedMapOf<String, Any>("name" to e.name, "pbrMetallicRoughness" to p)
            if (e.bump != null) o["normalTexture"] = texture(encode(e.bump))
            if (wet != null && e.shady) o["occlusionTexture"] = wet
            if (e.twoSided) o["doubleSided"] = true
            if (e.alpha < 1) o["alphaMode"] = "BLEND"
            if (x.isNotEmpty()) o["extensions"] = x
            mats.add(o); mats.size - 1
        }

        // ---- il modello di prima, senza la pelle rifatta
        val nor = m.normals(); val col = m.col; val at = LinkedHashMap<String, Any>()
        fun up(a: FloatArray, i: Int, c: Int) = when (c) { 0 -> a[i * 3]; 1 -> a[i * 3 + 2]; else -> -a[i * 3 + 1] }
        val soup = atlas != null && png != null
        val nv = if (soup) nt * 3 else m.vCount
        fun vert(i: Int) = if (soup) m.idx[i] else i
        at["POSITION"] = vec(nv, 3, true) { up(m.pos, vert(it / 3), it % 3) / 1000f }
        at["NORMAL"] = normals(nv) { i, c -> up(nor, vert(i), c) }
        if (soup) at["TEXCOORD_0"] = vec(nv, 2) { atlas!!.uv[it] } else if (col != null) at["COLOR_0"] = light(nv) { toLight(col[it]) }
        fun part(on: Boolean): Int {
            var n = 0; for (t in 0 until nt) if (r.gone[t] == on) n++
            return index(n * 3) { s -> for (t in 0 until nt) if (r.gone[t] == on) for (k in 0..2) s.i(if (soup) t * 3 + k else m.idx[t * 3 + k]) }
        }
        val base = linkedMapOf<String, Any>("baseColorFactor" to if (soup || col != null) listOf(1, 1, 1, 1) else listOf(.6, .6, .6, 1), "metallicFactor" to 0, "roughnessFactor" to LayeredEyes.SKIN_ROUGH)
        if (soup) base["baseColorTexture"] = texture(png!!)
        mats.add(mapOf("name" to "Pelle", "pbrMetallicRoughness" to base, "doubleSided" to true))
        val meshes = ArrayList<Any>(); val nodes = ArrayList<LinkedHashMap<String, Any>>(); val roots = arrayListOf(0)
        meshes.add(mapOf("name" to name, "primitives" to listOf(mapOf("attributes" to at, "indices" to part(false), "material" to 0))))
        nodes.add(linkedMapOf("name" to name, "mesh" to 0))

        // ---- i pezzi
        val node = HashMap<EyePiece, Int>()
        for (p in r.pieces) {
            val c = p.center ?: p.on?.center ?: FloatArray(3); val n = p.v.size / 3
            val a = linkedMapOf<String, Any>("POSITION" to vec(n, 3, true) { (p.v[it] - c[it % 3]) / 1000f }, "NORMAL" to normals(n) { i, k -> p.nor[i * 3 + k] })
            if (p.uv != null) a["TEXCOORD_0"] = vec(n, 2) { p.uv[it] }
            if (p.col != null) a["COLOR_0"] = light(n) { p.col[it] }
            val pi = index(p.f.size) { s -> for (x in p.f) s.i(x) }
            meshes.add(mapOf("name" to p.name, "primitives" to listOf(mapOf("attributes" to a, "indices" to pi, "material" to material(p.mat)))))
            val o = linkedMapOf<String, Any>("name" to p.name, "mesh" to meshes.size - 1, "extras" to mapOf("foto3d" to "occhi"))
            if (p.center != null) o["translation"] = c.map { it / 1000f }
            nodes.add(o); node[p] = nodes.size - 1
            val dad = p.on?.let { node[it] }
            if (dad == null) roots.add(nodes.size - 1)
            else { @Suppress("UNCHECKED_CAST") (nodes[dad].getOrPut("children") { ArrayList<Int>() } as ArrayList<Int>).add(nodes.size - 1) }
        }
        if (r.gone.any { it }) meshes.add(mapOf("name" to "Pelle di prima", "primitives" to listOf(mapOf("attributes" to at, "indices" to part(true), "material" to 0)),
            "extras" to mapOf("foto3d" to "prima", "matrice" to List(16) { if (it % 5 == 0) 1 else 0 })))

        val json = linkedMapOf<String, Any>("asset" to mapOf("version" to "2.0", "generator" to "Foto3D"), "scene" to 0, "scenes" to listOf(mapOf("nodes" to roots) + (if (r.cards.isEmpty()) emptyMap() else mapOf("extras" to mapOf("foto3d_viso" to r.cards)))), "nodes" to nodes, "meshes" to meshes,
            "materials" to mats, "accessors" to acc, "bufferViews" to views, "buffers" to listOf(mapOf("byteLength" to off)))
        if (images.isNotEmpty()) { json["images"] = images; json["textures"] = textures; json["samplers"] = listOf(mapOf("magFilter" to 9729, "minFilter" to 9987, "wrapS" to 33071, "wrapT" to 33071)) }
        if (used.isNotEmpty()) json["extensionsUsed"] = used.toList()
        val jb = js(json).toByteArray(Charsets.UTF_8); val pad = (4 - jb.size % 4) % 4
        // prima in un file a parte: uno già aperto nel visore non si rovina a metà
        val tmp = File(f.path + ".tmp")
        BufferedOutputStream(FileOutputStream(tmp), 1 shl 18).use { o ->
            val s = Sink(o)
            for (x in intArrayOf(0x46546C67, 2, 28 + jb.size + pad + off, jb.size + pad, 0x4E4F534A)) s.i(x)
            s.bytes(jb); repeat(pad) { s.room(1); s.b.put(0x20) }
            s.i(off); s.i(0x004E4942)
            for (w in writers) w(s)
            s.flush()
        }
        if (!tmp.renameTo(f)) { f.delete(); if (!tmp.renameTo(f)) throw java.io.IOException("non riesco a scrivere ${f.name}") }
    }
}
