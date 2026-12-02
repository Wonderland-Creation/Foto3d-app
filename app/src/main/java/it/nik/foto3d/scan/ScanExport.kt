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
    class Result(val ply: File?, val stl: File?, val triangles: Int, val sizeMm: FloatArray?, val frames: Int)

    fun run(fusion: Fusion?, kfs: List<Keyframe>, out: File, progress: (String, Float) -> Unit): Result {
        out.mkdirs()
        progress("Salvo le pose delle foto…", 0.02f)
        writePoses(kfs, out)
        if (fusion == null || fusion.frames == 0) return Result(null, null, 0, null, kfs.size)
        progress("Superficie dal volume…", 0.1f)
        val n = fusion.n
        val g = SurfaceNets.build(fusion.finalField(), n) { progress("Superficie dal volume…", 0.1f + 0.3f * it) }
        val vs = fusion.voxel; val mn = fusion.min
        // unità di griglia → metri nel mondo di ARCore (centro del voxel)
        val pw = FloatArray(g.pos.size)
        for (i in 0 until g.vCount) for (a in 0..2) pw[i * 3 + a] = mn[a] + (g.pos[i * 3 + a] + 0.5f) * vs
        progress("Tolgo i pezzetti staccati…", 0.45f)
        val m = keepMain(Mesh(pw, g.idx))
        if (m.tCount == 0) return Result(null, null, 0, null, kfs.size)
        progress("Colori dalle foto…", 0.55f)
        m.col = colors(m, kfs, out) { progress("Colori dalle foto…", 0.55f + 0.35f * it) }
        // metri, Y in alto (ARCore) → millimetri, Z in alto; centrato in XY, base a 0
        val mm = FloatArray(m.pos.size)
        for (i in 0 until m.vCount) {
            mm[i * 3] = m.pos[i * 3] * 1000f
            mm[i * 3 + 1] = -m.pos[i * 3 + 2] * 1000f
            mm[i * 3 + 2] = m.pos[i * 3 + 1] * 1000f
        }
        val res = Mesh(mm, m.idx, m.col)
        val (lo, hi) = res.bounds()
        val ox = (lo[0] + hi[0]) / 2; val oy = (lo[1] + hi[1]) / 2; val oz = lo[2]
        for (i in 0 until res.vCount) { mm[i * 3] -= ox; mm[i * 3 + 1] -= oy; mm[i * 3 + 2] -= oz }
        progress("Salvo i file…", 0.93f)
        val ply = File(out, "scan.ply"); writePly(res, ply)
        val stl = File(out, "scan.stl"); MeshIO.writeStl(res, stl)
        File(out, "scan.json").writeText(JSONObject().put("voxel_mm", vs * 1000).put("box_mm", fusion.size * 1000)
            .put("frames_fused", fusion.frames).put("keyframes", kfs.size).put("triangles", res.tCount)
            .put("size_mm", JSONArray(res.extents().map { it.toDouble() })).toString())
        return Result(ply, stl, res.tCount, res.extents(), kfs.size)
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
        val remap = IntArray(nv) { -1 }
        val pos = ArrayList<Float>(); val idx = ArrayList<Int>()
        for (t in 0 until m.tCount) {
            if (find(m.idx[t * 3]) !in keep) continue
            for (k in 0..2) {
                val v = m.idx[t * 3 + k]
                if (remap[v] < 0) { remap[v] = pos.size / 3; pos.add(m.pos[v * 3]); pos.add(m.pos[v * 3 + 1]); pos.add(m.pos[v * 3 + 2]) }
                idx.add(remap[v])
            }
        }
        return Mesh(pos.toFloatArray(), idx.toIntArray())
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
                BitmapFactory.decodeFile(File(out, "frames/${k.file}").path, BitmapFactory.Options().apply { inSampleSize = 2 })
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

    private fun writePly(m: Mesh, f: File) {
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
