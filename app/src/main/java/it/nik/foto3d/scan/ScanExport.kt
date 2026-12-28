package it.nik.foto3d.scan

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import it.nik.foto3d.mesh.Mesh
import it.nik.foto3d.mesh.MeshIO
import it.nik.foto3d.mesh.SurfaceNets
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Dalla scansione ai file: superficie dalla fusione (chiusa), pezzetti staccati tolti, colori dalle foto chiave
 * (per ogni vertice la foto che lo vede più di fronte), poi in millimetri con Z in alto e base a quota 0.
 * Scrive scan.ply (con colori), scan.stl e, per la fotogrammetria densa (anche su PC), le pose delle foto
 * in formato COLMAP (sparse/0/cameras.txt, images.txt, points3D.txt vuoto) + poses.json.
 */
object ScanExport {
    class Result(val ply: File?, val stl: File?, val triangles: Int, val sizeMm: FloatArray?, val frames: Int,
                 /** Rifinitura multivista (coerenza fra le foto), null se non fatta. */
                 val mvs: MvsRefine.Out? = null)

    fun run(fusion: Fusion?, kfs: List<Keyframe>, out: File, progress: (String, Float) -> Unit): Result {
        out.mkdirs()
        progress("Salvo le pose delle foto…", 0.02f)
        writePoses(kfs, out)
        if (fusion == null || fusion.frames == 0) return Result(null, null, 0, null, kfs.size)
        progress("Superficie dal volume…", 0.1f)
        val n = fusion.n
        // campo chiuso scritto nel volume stesso: niente copia (il volume a fine scansione non serve più)
        val g = SurfaceNets.build(fusion.finalFieldInPlace(), n) { progress("Superficie dal volume…", 0.1f + 0.3f * it) }
        val vs = fusion.voxel; val mn = fusion.min
        // unità di griglia → metri nel mondo di ARCore (centro del voxel), nello stesso array
        val pw = g.pos
        for (i in 0 until g.vCount) for (a in 0..2) pw[i * 3 + a] = mn[a] + (pw[i * 3 + a] + 0.5f) * vs
        progress("Tolgo i pezzetti staccati…", 0.45f)
        val m = keepMain(g)
        if (m.tCount == 0) return Result(null, null, 0, null, kfs.size)
        // dettaglio misurato confrontando le foto fra loro (pose di ARCore già note), prima dei colori
        val mvs = multiView(m, kfs, out, vs) { progress("Dettaglio dal confronto fra le foto…", 0.47f + 0.08f * it) }
        progress("Colori dalle foto…", 0.55f)
        m.col = colors(m, kfs, out) { progress("Colori dalle foto…", 0.55f + 0.35f * it) }
        // metri, Y in alto (ARCore) → millimetri, Z in alto; centrato in XY, base a 0
        val mm = m.pos   // in loco: una copia in meno di tutti i vertici
        for (i in 0 until m.vCount) {
            val x = mm[i * 3]; val y = mm[i * 3 + 1]; val z = mm[i * 3 + 2]
            mm[i * 3] = x * 1000f
            mm[i * 3 + 1] = -z * 1000f
            mm[i * 3 + 2] = y * 1000f
        }
        val res = Mesh(mm, m.idx, m.col)
        val (lo, hi) = res.bounds()
        val ox = (lo[0] + hi[0]) / 2; val oy = (lo[1] + hi[1]) / 2; val oz = lo[2]
        for (i in 0 until res.vCount) { mm[i * 3] -= ox; mm[i * 3 + 1] -= oy; mm[i * 3 + 2] -= oz }
        progress("Salvo i file…", 0.93f)
        val ply = File(out, "scan.ply"); writePly(res, ply)
        val stl = File(out, "scan.stl"); MeshIO.writeStl(res, stl)
        // formati che aprono quasi tutti i visori: GLB (colori, standard su Android/Windows), OBJ, 3MF (Bambu/Orca)
        runCatching { writeGlb(res, File(out, "scan.glb")) }
        runCatching { writeObj(res, File(out, "scan.obj")) }
        runCatching { MeshIO.write3mf(res, File(out, "scan.3mf"), "Scansione Foto3D") }
        File(out, "scan.json").writeText(JSONObject().put("voxel_mm", vs * 1000).put("box_mm", fusion.size * 1000)
            .put("frames_fused", fusion.frames).put("keyframes", kfs.size).put("triangles", res.tCount)
            .put("size_mm", JSONArray(res.extents().map { it.toDouble() }))
            .put("mvs", if (mvs == null) JSONObject.NULL else JSONObject().put("applicata", mvs.applied)
                .put("vertici_misurati", mvs.accepted.toDouble()).put("spostamento_medio_mm", mvs.meanShiftMm.toDouble())
                .put("correzione_pose_px", mvs.viewShiftPx.toDouble())
                .put("coerenza_prima", mvs.scoreBefore.toDouble()).put("coerenza_dopo", mvs.scoreAfter.toDouble()))
            .toString())
        return Result(ply, stl, res.tCount, res.extents(), kfs.size, mvs)
    }

    /**
     * Rifinitura multivista ([MvsRefine]) con le foto chiave in grigio a piena risoluzione: fino a 48 foto
     * distribuite su tutta la scansione. Se qualcosa va storto (memoria compresa) la mesh resta com'era.
     */
    private fun multiView(m: Mesh, kfs: List<Keyframe>, out: File, voxel: Float, progress: (Float) -> Unit): MvsRefine.Out? {
        val backup = m.pos.copyOf()
        return try {
            val views = loadViews(kfs, out)
            if (views.size < 3) null else MvsRefine.run(m, views, voxel, progress = progress)
        } catch (e: Throwable) {
            System.arraycopy(backup, 0, m.pos, 0, backup.size)
            if (e is InterruptedException) throw e
            null
        }
    }

    /**
     * Foto chiave in scala di grigi a piena risoluzione, fino a [maxFrames] distribuite su tutta la scansione,
     * con gli intrinseci portati alla foto decodificata. Per la fotogrammetria densa e la rifinitura multivista.
     */
    fun loadViews(kfs: List<Keyframe>, out: File, maxFrames: Int = 48): List<MvsRefine.View> {
        val avail = kfs.filter { File(out, "frames/${it.file}").exists() }
        val use = if (avail.size <= maxFrames) avail else List(maxFrames) { avail[(it * avail.size) / maxFrames] }
        return use.mapNotNull { k ->
            val bmp = runCatching { BitmapFactory.decodeFile(File(out, "frames/${k.file}").path) }.getOrNull() ?: return@mapNotNull null
            try {
                val w = bmp.width; val h = bmp.height
                val px = IntArray(w * h); bmp.getPixels(px, 0, w, 0, 0, w, h)
                val g = ByteArray(w * h)
                for (i in px.indices) {
                    val c = px[i]
                    g[i] = ((((c shr 16) and 0xFF) * 77 + ((c shr 8) and 0xFF) * 150 + (c and 0xFF) * 29) shr 8).toByte()
                }
                // intrinseci della foto chiave riferiti a k.w × k.h: portati alla foto decodificata
                val sx = w.toFloat() / k.w; val sy = h.toFloat() / k.h
                MvsRefine.View(g, w, h, k.fx * sx, k.fy * sy, k.cx * sx, k.cy * sy, k.pose)
            } finally { bmp.recycle() }
        }
    }

    /** Tiene i pezzi grandi (≥ 8% del più grande): via polvere, riflessi e briciole del piano. */
    private fun keepMain(m: Mesh): Mesh {
        val nv = m.vCount
        val parent = IntArray(nv) { it }
        fun find(a: Int): Int { var x = a; while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x] }; return x }
        for (t in 0 until m.tCount) {
            val a = find(m.idx[t * 3]); val b = find(m.idx[t * 3 + 1]); val c = find(m.idx[t * 3 + 2])
            parent[b] = a; parent[find(c)] = a
        }
        val size = HashMap<Int, Int>()
        for (t in 0 until m.tCount) { val r = find(m.idx[t * 3]); size[r] = (size[r] ?: 0) + 1 }
        val big = size.values.maxOrNull() ?: return m
        val keep = size.filterValues { it >= big * 0.08f }.keys
        if (keep.size == size.size) return m   // niente da togliere: nessuna copia
        // array primitivi a misura esatta (con ArrayList<Float> ogni numero diventa un oggetto: ~5 volte la memoria)
        val keepT = BooleanArray(m.tCount) { find(m.idx[it * 3]) in keep }
        val remap = parent   // la union-find non serve più: si riusa come tabella di rimappatura
        java.util.Arrays.fill(remap, -1)
        var nvNew = 0; var ntNew = 0
        for (t in 0 until m.tCount) if (keepT[t]) {
            ntNew++
            for (k in 0..2) { val v = m.idx[t * 3 + k]; if (remap[v] < 0) remap[v] = nvNew++ }
        }
        val pos = FloatArray(nvNew * 3)
        for (v in 0 until nv) { val r = remap[v]; if (r >= 0) System.arraycopy(m.pos, v * 3, pos, r * 3, 3) }
        val idx = IntArray(ntNew * 3)
        var c = 0
        for (t in 0 until m.tCount) if (keepT[t]) for (k in 0..2) idx[c++] = remap[m.idx[t * 3 + k]]
        return Mesh(pos, idx)
    }

    /**
     * Colore per vertice: fra le foto chiave in cui il vertice cade dentro l'immagine e davanti alla camera,
     * quella che lo vede più di fronte (normale verso la camera) e più da vicino.
     */
    private fun colors(m: Mesh, kfs: List<Keyframe>, out: File, progress: (Float) -> Unit): FloatArray? {
        if (kfs.isEmpty()) return null
        // al massimo ~90 foto, ridotte a metà: bastano per i colori e la memoria resta bassa
        val use = if (kfs.size <= 90) kfs else kfs.sortedByDescending { it.sharp }.take(90)
        val bmps = use.map { k ->
            runCatching {
                BitmapFactory.decodeFile(File(out, "frames/${k.file}").path, BitmapFactory.Options().apply {
                    inSampleSize = 2; inPreferredConfig = Bitmap.Config.RGB_565   // metà memoria, colori più che sufficienti
                })
            }.getOrNull()
        }
        val nrm = m.normals()
        val col = FloatArray(m.vCount * 3) { 0.7f }
        // camera → mondo inversa: R^T e origine
        for (v in 0 until m.vCount) {
            if (v % 20000 == 0) progress(v.toFloat() / m.vCount)
            val px = m.pos[v * 3]; val py = m.pos[v * 3 + 1]; val pz = m.pos[v * 3 + 2]
            val nx = nrm[v * 3]; val ny = nrm[v * 3 + 1]; val nz = nrm[v * 3 + 2]
            var best = -1; var bestS = 0.15f; var bu = 0f; var bv = 0f
            for ((q, k) in use.withIndex()) {
                val bm = bmps[q] ?: continue
                val p = k.pose
                val dx = px - p[12]; val dy = py - p[13]; val dz = pz - p[14]
                // nel sistema della camera (OpenGL): x = R^T·d
                val xc = p[0] * dx + p[1] * dy + p[2] * dz
                val yc = p[4] * dx + p[5] * dy + p[6] * dz
                val zc = p[8] * dx + p[9] * dy + p[10] * dz
                if (zc > -0.05f) continue
                val depth = -zc
                val u = k.fx * xc / depth + k.cx
                val vv = k.cy - k.fy * yc / depth
                if (u < 2 || vv < 2 || u > k.w - 3 || vv > k.h - 3) continue
                val l = sqrt(dx * dx + dy * dy + dz * dz)
                val facing = -(nx * dx + ny * dy + nz * dz) / l
                val score = facing / (0.6f + depth)
                if (score > bestS) { bestS = score; best = q; bu = u; bv = vv }
            }
            if (best >= 0) {
                val bm = bmps[best]!!
                val sx = bm.width.toFloat() / use[best].w; val sy = bm.height.toFloat() / use[best].h
                val c = bm.getPixel((bu * sx).toInt().coerceIn(0, bm.width - 1), (bv * sy).toInt().coerceIn(0, bm.height - 1))
                col[v * 3] = ((c shr 16) and 0xFF) / 255f; col[v * 3 + 1] = ((c shr 8) and 0xFF) / 255f; col[v * 3 + 2] = (c and 0xFF) / 255f
            }
        }
        bmps.forEach { it?.recycle() }
        return col
    }

    internal fun writePly(m: Mesh, f: File) {
        val c = m.col
        BufferedOutputStream(FileOutputStream(f), 1 shl 20).use { o ->
            val head = "ply\nformat binary_little_endian 1.0\ncomment Foto3D scanner (mm)\nelement vertex ${m.vCount}\n" +
                "property float x\nproperty float y\nproperty float z\n" +
                (if (c != null) "property uchar red\nproperty uchar green\nproperty uchar blue\n" else "") +
                "element face ${m.tCount}\nproperty list uchar int vertex_indices\nend_header\n"
            o.write(head.toByteArray(Charsets.US_ASCII))
            val vb = ByteBuffer.allocate(15).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until m.vCount) {
                vb.clear()
                vb.putFloat(m.pos[i * 3]); vb.putFloat(m.pos[i * 3 + 1]); vb.putFloat(m.pos[i * 3 + 2])
                if (c != null) for (a in 0..2) vb.put((c[i * 3 + a] * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
                o.write(vb.array(), 0, vb.position())
            }
            val fb = ByteBuffer.allocate(13).order(ByteOrder.LITTLE_ENDIAN)
            for (t in 0 until m.tCount) {
                fb.clear(); fb.put(3.toByte()); fb.putInt(m.idx[t * 3]); fb.putInt(m.idx[t * 3 + 1]); fb.putInt(m.idx[t * 3 + 2])
                o.write(fb.array(), 0, 13)
            }
        }
    }

    /**
     * GLB (glTF 2.0 binario) con colori per vertice e normali: metri, Y in alto come vuole lo standard,
     * così si apre giusto nel visore 3D di Android/Windows, Blender, Bambu Studio e nei visori web.
     */
    internal fun writeGlb(m: Mesh, f: File) {
        val nv = m.vCount; val nt = m.tCount
        val c = m.col
        val nrm = m.normals()
        // limiti in metri (Y in alto) per l'accessor; i dati si scrivono poi a flusso, senza un buffer grande in memoria
        val lo = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE)
        val hi = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
        val tmp = FloatArray(3)
        fun toM(i: Int) { tmp[0] = m.pos[i * 3] / 1000f; tmp[1] = m.pos[i * 3 + 2] / 1000f; tmp[2] = -m.pos[i * 3 + 1] / 1000f }
        for (i in 0 until nv) { toM(i); for (k in 0..2) { val v = tmp[k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v } }
        val posB = nv * 12; val norB = nv * 12; val colB = if (c != null) nv * 8 else 0; val idxB = nt * 12
        val binLen = posB + norB + colB + idxB  // tutti multipli di 4
        fun r(v: Float) = "%.6f".format(java.util.Locale.ROOT, v)
        val views = StringBuilder()
        var off = 0
        fun view(len: Int, target: Int, stride: Int = 0): String {
            val s = "{\"buffer\":0,\"byteOffset\":$off,\"byteLength\":$len,\"target\":$target" + (if (stride > 0) ",\"byteStride\":$stride" else "") + "}"
            off += len; return s
        }
        val vList = mutableListOf(view(posB, 34962, 12), view(norB, 34962, 12))
        if (c != null) vList.add(view(colB, 34962, 8))
        vList.add(view(idxB, 34963))
        views.append(vList.joinToString(","))
        val acc = mutableListOf(
            "{\"bufferView\":0,\"componentType\":5126,\"count\":$nv,\"type\":\"VEC3\",\"min\":[${r(lo[0])},${r(lo[1])},${r(lo[2])}],\"max\":[${r(hi[0])},${r(hi[1])},${r(hi[2])}]}",
            "{\"bufferView\":1,\"componentType\":5126,\"count\":$nv,\"type\":\"VEC3\"}")
        if (c != null) acc.add("{\"bufferView\":2,\"componentType\":5123,\"normalized\":true,\"count\":$nv,\"type\":\"VEC4\"}")
        val iAcc = acc.size
        acc.add("{\"bufferView\":${vList.size - 1},\"componentType\":5125,\"count\":${nt * 3},\"type\":\"SCALAR\"}")
        val attrs = "\"POSITION\":0,\"NORMAL\":1" + (if (c != null) ",\"COLOR_0\":2" else "")
        val json = "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Foto3D\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}]," +
            "\"nodes\":[{\"mesh\":0,\"name\":\"Scansione\"}]," +
            "\"meshes\":[{\"primitives\":[{\"attributes\":{$attrs},\"indices\":$iAcc,\"material\":0,\"mode\":4}]}]," +
            "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,1],\"metallicFactor\":0,\"roughnessFactor\":0.9},\"doubleSided\":true}]," +
            "\"accessors\":[${acc.joinToString(",")}],\"bufferViews\":[$views],\"buffers\":[{\"byteLength\":$binLen}]}"
        var jb = json.toByteArray(Charsets.UTF_8)
        val pad = (4 - jb.size % 4) % 4
        jb = jb + ByteArray(pad) { 0x20 }
        val total = 12 + 8 + jb.size + 8 + binLen
        BufferedOutputStream(FileOutputStream(f), 1 shl 20).use { o ->
            val h = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            h.putInt(0x46546C67); h.putInt(2); h.putInt(total); h.putInt(jb.size); h.putInt(0x4E4F534A)
            o.write(h.array()); o.write(jb)
            val h2 = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN); h2.putInt(binLen); h2.putInt(0x004E4942)
            o.write(h2.array())
            val b = ByteBuffer.allocate(1 shl 16).order(ByteOrder.LITTLE_ENDIAN)
            fun room(n: Int) { if (b.remaining() < n) { o.write(b.array(), 0, b.position()); b.clear() } }
            for (i in 0 until nv) { toM(i); room(12); b.putFloat(tmp[0]); b.putFloat(tmp[1]); b.putFloat(tmp[2]) }
            for (i in 0 until nv) {
                // mm Z in alto → m Y in alto (rotazione propria: il verso dei triangoli resta giusto)
                val a = nrm[i * 3]; val bb = nrm[i * 3 + 2]; val d = -nrm[i * 3 + 1]
                val l = sqrt(a * a + bb * bb + d * d).takeIf { it > 1e-12f } ?: 1f
                room(12); b.putFloat(a / l); b.putFloat(bb / l); b.putFloat(d / l)
            }
            if (c != null) for (i in 0 until nv) {
                // lo standard vuole luce, non colore dello schermo: scritti com'erano, nei visori uscivano sbiaditi. In 16 bit, sennò le ombre vengono a gradini
                room(8)
                for (a in 0..2) b.putShort((it.nik.foto3d.mesh.toLight(c[i * 3 + a].coerceIn(0f, 1f)) * 65535f + 0.5f).toInt().toShort()); b.putShort(-1)
            }
            for (v in m.idx) { room(4); b.putInt(v) }
            o.write(b.array(), 0, b.position())
        }
    }

    /** OBJ in mm (Z in alto) con colori per vertice («v x y z r g b», letti da MeshLab/Blender, ignorati dagli altri). */
    internal fun writeObj(m: Mesh, f: File) {
        val c = m.col
        f.bufferedWriter(Charsets.US_ASCII, 1 shl 20).use { w ->
            w.write("# Foto3D scanner, unita mm, Z in alto\no Scansione\n")
            val loc = java.util.Locale.ROOT
            for (i in 0 until m.vCount) {
                w.write(String.format(loc, "v %.3f %.3f %.3f", m.pos[i * 3], m.pos[i * 3 + 1], m.pos[i * 3 + 2]))
                if (c != null) w.write(String.format(loc, " %.3f %.3f %.3f", c[i * 3], c[i * 3 + 1], c[i * 3 + 2]))
                w.write("\n")
            }
            for (t in 0 until m.tCount) w.write("f ${m.idx[t * 3] + 1} ${m.idx[t * 3 + 1] + 1} ${m.idx[t * 3 + 2] + 1}\n")
        }
    }

    /**
     * Pose delle foto: poses.json (convenzione ARCore/OpenGL, metri) e COLMAP (camera che guarda +Z, Y in basso,
     * mondo→camera), così una fotogrammetria densa (COLMAP, OpenMVS, Meshroom) parte da pose già in scala vera.
     */
    private fun writePoses(kfs: List<Keyframe>, out: File) {
        val arr = JSONArray()
        val sparse = File(out, "colmap/sparse/0").also { it.mkdirs() }
        val cams = StringBuilder("# Camera list: CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        val imgs = StringBuilder("# Image list: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        kfs.forEachIndexed { i, k ->
            arr.put(JSONObject().put("file", "frames/${k.file}").put("pose_gl_cam_to_world", JSONArray(k.pose.map { it.toDouble() }))
                .put("fx", k.fx.toDouble()).put("fy", k.fy.toDouble()).put("cx", k.cx.toDouble()).put("cy", k.cy.toDouble())
                .put("w", k.w).put("h", k.h).put("sharpness", k.sharp.toDouble()))
            val p = k.pose
            // R (camera→mondo, OpenGL) per colonne: colonna j = p[4j..4j+2]. COLMAP: R_cw = F·Rᵀ, t = -F·Rᵀ·o, F = diag(1,-1,-1)
            val r = Array(3) { a -> FloatArray(3) { b -> p[a * 4 + b] } }  // r[a] = colonna a di R = riga a di Rᵀ
            val rcw = Array(3) { a -> val s = if (a == 0) 1f else -1f; FloatArray(3) { b -> s * r[a][b] } }
            val o = floatArrayOf(p[12], p[13], p[14])
            val t = FloatArray(3) { a -> -(rcw[a][0] * o[0] + rcw[a][1] * o[1] + rcw[a][2] * o[2]) }
            val q = quat(rcw)
            cams.append("${i + 1} PINHOLE ${k.w} ${k.h} ${k.fx} ${k.fy} ${k.cx} ${k.cy}\n")
            imgs.append("${i + 1} ${q[0]} ${q[1]} ${q[2]} ${q[3]} ${t[0]} ${t[1]} ${t[2]} ${i + 1} ${k.file}\n\n")
        }
        File(out, "poses.json").writeText(JSONObject().put("units", "m").put("up", "+Y").put("frames", arr).toString())
        File(sparse, "cameras.txt").writeText(cams.toString())
        File(sparse, "images.txt").writeText(imgs.toString())
        File(sparse, "points3D.txt").writeText("# vuoto: i punti li ricostruisce COLMAP (point_triangulator) dalle pose fisse\n")
    }

    /** Matrice di rotazione (righe) → quaternione (w, x, y, z). */
    private fun quat(m: Array<FloatArray>): FloatArray {
        val tr = m[0][0] + m[1][1] + m[2][2]
        return if (tr > 0) {
            val s = sqrt(tr + 1f) * 2f
            floatArrayOf(0.25f * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
        } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
            val s = sqrt(1f + m[0][0] - m[1][1] - m[2][2]) * 2f
            floatArrayOf((m[2][1] - m[1][2]) / s, 0.25f * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
        } else if (m[1][1] > m[2][2]) {
            val s = sqrt(1f + m[1][1] - m[0][0] - m[2][2]) * 2f
            floatArrayOf((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25f * s, (m[1][2] + m[2][1]) / s)
        } else {
            val s = sqrt(1f + m[2][2] - m[0][0] - m[1][1]) * 2f
            floatArrayOf((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25f * s)
        }
    }
}
