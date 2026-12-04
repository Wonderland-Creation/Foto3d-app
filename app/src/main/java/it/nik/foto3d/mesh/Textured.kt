package it.nik.foto3d.mesh

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Colore su texture (Kotlin puro): ogni coppia di triangoli prende un quadratino di un'immagine (atlante), e i
 * pixel si colorano dal modello completo. Così un modello leggero (poche facce) tiene il dettaglio del colore del
 * modello pieno, e si vede colorato anche nei visualizzatori che ignorano i colori sui vertici (Windows, Android,
 * siti web): il GLB con texture è il formato che leggono tutti.
 */
object Textured {
    class Atlas(val size: Int, val uv: FloatArray /* 6 per triangolo, 0..1, v verso il basso */, val argb: IntArray)

    /** Colori presi dai vertici del modello pieno più vicini (griglia di ricerca). */
    private class Lookup(val m: Mesh) {
        val cell: Float
        val map = HashMap<Long, IntArrayList>()
        init {
            var s = 0.0; val k = min(m.tCount, 5000)
            for (t in 0 until k) {
                val a = m.idx[t * 3]; val b = m.idx[t * 3 + 1]
                val dx = m.pos[a * 3] - m.pos[b * 3]; val dy = m.pos[a * 3 + 1] - m.pos[b * 3 + 1]; val dz = m.pos[a * 3 + 2] - m.pos[b * 3 + 2]
                s += sqrt((dx * dx + dy * dy + dz * dz).toDouble())
            }
            cell = max(1e-6f, (s / max(1, k)).toFloat() * 1.5f)
            for (v in 0 until m.vCount) map.getOrPut(key(m.pos[v * 3], m.pos[v * 3 + 1], m.pos[v * 3 + 2])) { IntArrayList() }.add(v)
        }
        fun key(x: Float, y: Float, z: Float): Long {
            val i = floor(x / cell).toLong(); val j = floor(y / cell).toLong(); val k = floor(z / cell).toLong()
            return ((i + 1_000_000) shl 42) or ((j + 1_000_000) shl 21) or (k + 1_000_000)
        }
        fun color(x: Float, y: Float, z: Float, out: FloatArray): Boolean {
            val c = m.col ?: return false
            val i0 = floor(x / cell).toLong(); val j0 = floor(y / cell).toLong(); val k0 = floor(z / cell).toLong()
            var best = Float.MAX_VALUE; var bv = -1
            for (di in -1L..1L) for (dj in -1L..1L) for (dk in -1L..1L) {
                val key = ((i0 + di + 1_000_000) shl 42) or ((j0 + dj + 1_000_000) shl 21) or (k0 + dk + 1_000_000)
                val l = map[key] ?: continue
                for (q in 0 until l.size) {
                    val v = l[q]
                    val dx = m.pos[v * 3] - x; val dy = m.pos[v * 3 + 1] - y; val dz = m.pos[v * 3 + 2] - z
                    val d = dx * dx + dy * dy + dz * dz
                    if (d < best) { best = d; bv = v }
                }
            }
            if (bv < 0) return false
            out[0] = c[bv * 3]; out[1] = c[bv * 3 + 1]; out[2] = c[bv * 3 + 2]
            return true
        }
    }

    private class IntArrayList { var a = IntArray(4); var size = 0
        fun add(v: Int) { if (size == a.size) a = a.copyOf(size * 2); a[size++] = v }
        operator fun get(i: Int) = a[i] }

    /**
     * Atlante per «light» coi colori di «full» (o di light stesso, se full non ha colori). size = lato dell'immagine.
     * Coppie di triangoli in quadratini: il primo nella metà in basso a sinistra, il secondo in alto a destra.
     */
    fun bake(light: Mesh, full: Mesh?, size: Int = 2048,
             /** colori per punti qualsiasi (punti in mm, colori di base) → colori: per prendere ogni pixel dalla foto vera */
             texelColor: ((FloatArray, FloatArray) -> FloatArray)? = null,
             progress: (Float) -> Unit = {}): Atlas {
        val t = light.tCount
        val cells = (t + 1) / 2
        val per = ceil(sqrt(cells.toDouble())).toInt().coerceAtLeast(1)
        val cpx = size.toFloat() / per
        val pad = 0.9f
        val uv = FloatArray(t * 6)
        val img = IntArray(size * size)
        val filled = BooleanArray(size * size)
        val look = full?.takeIf { it.col != null }?.let { Lookup(it) }
        val col = FloatArray(3)
        // con texelColor i pixel si raccolgono a blocchi (punto + colore di base) e si colorano insieme
        val CH = 1 shl 17
        val bq = if (texelColor != null) IntArray(CH) else null
        val bp = if (texelColor != null) FloatArray(CH * 3) else null
        val bc = if (texelColor != null) FloatArray(CH * 3) else null
        var bn = 0
        fun flush() {
            if (bn == 0 || texelColor == null || bq == null || bp == null || bc == null) return
            val got = runCatching { texelColor(bp.copyOf(bn * 3), bc.copyOf(bn * 3)) }.getOrNull()
            val src = if (got != null && got.size == bn * 3) got else bc
            for (i in 0 until bn) img[bq[i]] = (0xFF shl 24) or (ch8(src[i * 3]) shl 16) or (ch8(src[i * 3 + 1]) shl 8) or ch8(src[i * 3 + 2])
            bn = 0
        }
        for (tri in 0 until t) {
            if (tri % 8192 == 0) progress(tri.toFloat() / t)
            val c = tri / 2; val second = tri % 2 == 1
            val ox = (c % per) * cpx; val oy = (c / per) * cpx
            val a = pad; val b = cpx - pad
            // angoli del triangolo nel quadratino (pixel)
            val px = if (!second) floatArrayOf(ox + a, ox + b - 1f, ox + a) else floatArrayOf(ox + b, ox + a + 1f, ox + b)
            val py = if (!second) floatArrayOf(oy + a, oy + a, oy + b - 1f) else floatArrayOf(oy + b, oy + b, oy + a + 1f)
            for (k in 0..2) { uv[tri * 6 + k * 2] = px[k] / size; uv[tri * 6 + k * 2 + 1] = py[k] / size }
            val i0 = light.idx[tri * 3]; val i1 = light.idx[tri * 3 + 1]; val i2 = light.idx[tri * 3 + 2]
            val x0 = floor(minOf(px[0], px[1], px[2]) - 1).toInt().coerceAtLeast(0); val x1 = ceil(maxOf(px[0], px[1], px[2]) + 1).toInt().coerceAtMost(size - 1)
            val y0 = floor(minOf(py[0], py[1], py[2]) - 1).toInt().coerceAtLeast(0); val y1 = ceil(maxOf(py[0], py[1], py[2]) + 1).toInt().coerceAtMost(size - 1)
            val den = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
            if (kotlin.math.abs(den) < 1e-9f) continue
            for (y in y0..y1) for (x in x0..x1) {
                val fx = x + 0.5f; val fy = y + 0.5f
                var w0 = ((py[1] - py[2]) * (fx - px[2]) + (px[2] - px[1]) * (fy - py[2])) / den
                var w1 = ((py[2] - py[0]) * (fx - px[2]) + (px[0] - px[2]) * (fy - py[2])) / den
                var w2 = 1 - w0 - w1
                // un pixel di bordo in più (contro le cuciture): punto riportato dentro il triangolo
                val tol = 1.2f / cpx
                if (w0 < -tol || w1 < -tol || w2 < -tol) continue
                val q = y * size + x
                val inside = w0 >= 0 && w1 >= 0 && w2 >= 0
                if (filled[q] && !inside) continue
                w0 = max(w0, 0f); w1 = max(w1, 0f); w2 = max(w2, 0f); val s = w0 + w1 + w2; w0 /= s; w1 /= s; w2 /= s
                val X = w0 * light.pos[i0 * 3] + w1 * light.pos[i1 * 3] + w2 * light.pos[i2 * 3]
                val Y = w0 * light.pos[i0 * 3 + 1] + w1 * light.pos[i1 * 3 + 1] + w2 * light.pos[i2 * 3 + 1]
                val Z = w0 * light.pos[i0 * 3 + 2] + w1 * light.pos[i1 * 3 + 2] + w2 * light.pos[i2 * 3 + 2]
                if (look == null || !look.color(X, Y, Z, col)) {
                    val lc = light.col
                    if (lc != null) for (ch in 0..2) col[ch] = w0 * lc[i0 * 3 + ch] + w1 * lc[i1 * 3 + ch] + w2 * lc[i2 * 3 + ch]
                    else { col[0] = 0.78f; col[1] = 0.78f; col[2] = 0.78f }
                }
                if (bq != null && bp != null && bc != null) {
                    bq[bn] = q; bp[bn * 3] = X; bp[bn * 3 + 1] = Y; bp[bn * 3 + 2] = Z
                    bc[bn * 3] = col[0]; bc[bn * 3 + 1] = col[1]; bc[bn * 3 + 2] = col[2]
                    if (++bn == CH) flush()
                } else img[q] = (0xFF shl 24) or (ch8(col[0]) shl 16) or (ch8(col[1]) shl 8) or ch8(col[2])
                filled[q] = true
            }
        }
        flush()
        progress(1f)
        return Atlas(size, uv, img)
    }

    private fun ch8(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()

    /**
     * GLB (glTF 2.0 binario): triangoli con normali piatte e coordinate della texture, materiale con la texture PNG.
     * Unità: metri, Y in su (come vuole glTF): il modello in mm con Z in su si converte.
     */
    fun writeGlb(m: Mesh, atlas: Atlas, png: ByteArray, f: File, name: String) {
        val t = m.tCount; val nv = t * 3
        val pos = FloatArray(nv * 3); val nor = FloatArray(nv * 3); val tex = FloatArray(nv * 2)
        val mn = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE); val mx = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
        for (tri in 0 until t) {
            val p = Array(3) { k -> val v = m.idx[tri * 3 + k]; floatArrayOf(m.pos[v * 3] / 1000f, m.pos[v * 3 + 2] / 1000f, -m.pos[v * 3 + 1] / 1000f) }
            val ux = p[1][0] - p[0][0]; val uy = p[1][1] - p[0][1]; val uz = p[1][2] - p[0][2]
            val vx = p[2][0] - p[0][0]; val vy = p[2][1] - p[0][1]; val vz = p[2][2] - p[0][2]
            var cx = uy * vz - uz * vy; var cy = uz * vx - ux * vz; var cz = ux * vy - uy * vx
            val l = sqrt(cx * cx + cy * cy + cz * cz)
            if (l > 0f) { cx /= l; cy /= l; cz /= l } else { cx = 0f; cy = 1f; cz = 0f }
            for (k in 0..2) {
                val o = tri * 3 + k
                for (c in 0..2) { pos[o * 3 + c] = p[k][c]; mn[c] = min(mn[c], p[k][c]); mx[c] = max(mx[c], p[k][c]) }
                nor[o * 3] = cx; nor[o * 3 + 1] = cy; nor[o * 3 + 2] = cz
                tex[o * 2] = atlas.uv[tri * 6 + k * 2]; tex[o * 2 + 1] = atlas.uv[tri * 6 + k * 2 + 1]
            }
        }
        fun pad4(n: Int) = (n + 3) / 4 * 4
        val lp = nv * 12; val ln = nv * 12; val lt = nv * 8; val li = pad4(png.size)
        val bin = ByteBuffer.allocate(lp + ln + lt + li).order(ByteOrder.LITTLE_ENDIAN)
        pos.forEach { bin.putFloat(it) }; nor.forEach { bin.putFloat(it) }; tex.forEach { bin.putFloat(it) }
        bin.put(png); while (bin.position() < bin.capacity()) bin.put(0)
        fun arr(a: FloatArray) = a.joinToString(",", "[", "]") { "%.6f".format(java.util.Locale.ROOT, it) }
        val safe = name.replace("\\", "").replace("\"", "'")
        val json = """{"asset":{"version":"2.0","generator":"Foto3D"},"scene":0,"scenes":[{"nodes":[0]}],""" +
            """"nodes":[{"mesh":0,"name":"$safe"}],""" +
            """"meshes":[{"name":"$safe","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"material":0}]}],""" +
            """"materials":[{"name":"foto","pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicFactor":0.0,"roughnessFactor":0.9},"doubleSided":false}],""" +
            """"textures":[{"source":0,"sampler":0}],"samplers":[{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}],""" +
            """"images":[{"bufferView":3,"mimeType":"image/png"}],""" +
            """"buffers":[{"byteLength":${bin.capacity()}}],""" +
            """"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":$lp,"target":34962},{"buffer":0,"byteOffset":$lp,"byteLength":$ln,"target":34962},""" +
            """{"buffer":0,"byteOffset":${lp + ln},"byteLength":$lt,"target":34962},{"buffer":0,"byteOffset":${lp + ln + lt},"byteLength":${png.size}}],""" +
            """"accessors":[{"bufferView":0,"componentType":5126,"count":$nv,"type":"VEC3","min":${arr(mn)},"max":${arr(mx)}},""" +
            """{"bufferView":1,"componentType":5126,"count":$nv,"type":"VEC3"},{"bufferView":2,"componentType":5126,"count":$nv,"type":"VEC2"}]}"""
        val jb = json.toByteArray(Charsets.UTF_8)
        val jl = pad4(jb.size)
        val total = 12 + 8 + jl + 8 + bin.capacity()
        val out = ByteBuffer.allocate(total).order(ByteOrder.LITTLE_ENDIAN)
        out.putInt(0x46546C67); out.putInt(2); out.putInt(total)
        out.putInt(jl); out.putInt(0x4E4F534A); out.put(jb); repeat(jl - jb.size) { out.put(0x20) }
        out.putInt(bin.capacity()); out.putInt(0x004E4942); out.put(bin.array())
        f.writeBytes(out.array())
    }
}
