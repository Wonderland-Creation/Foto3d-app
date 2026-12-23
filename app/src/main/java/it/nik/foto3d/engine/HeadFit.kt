package it.nik.foto3d.engine

import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Testa completa dai punti del viso (Kotlin puro). La libreria pronta porta testa.bin: la testa di MakeHuman (CC0)
 * con 37 forme (larghezza, altezza, mento, naso, orecchie, donna/uomo, età…) e i vertici che corrispondono ai punti
 * di MediaPipe. Qui la testa si adatta ai punti 3D del viso della foto (posizione, rotazione, scala e forme), poi
 * riempie il retro e i lati nascosti dove il motore li ha fatti piatti o bucati. Si aggiunge soltanto volume, mai si
 * toglie: capelli, cappelli e acconciature del motore restano.
 */
object HeadFit {
    /** Testa deformabile: posizioni base (mm, Z su, davanti −Y), triangoli, forme (k × n·3, mm), punti ↔ vertici. */
    class Template(val n: Int, val p0: FloatArray, val tri: IntArray, val shapes: Array<FloatArray>, val names: List<String>,
                   val lmMp: IntArray, val lmV: IntArray)

    /** Testa messa nello spazio del volume: vertici, triangoli, pesi delle forme, errore medio (frazione dell'altezza). */
    class Fit(val v: FloatArray, val tri: IntArray, val weights: FloatArray, val names: List<String>, val err: Float,
              val height: Float, val mirrored: Boolean, val pose: Pose? = null,
              /** distanza media dei punti fitti del viso dalla testa (frazione dell'altezza), se usati */
              val denseErr: Float = -1f, val densePoints: Int = 0) {
        fun topShapes(k: Int = 4): List<Pair<String, Float>> =
            weights.indices.sortedByDescending { abs(weights[it]) }.take(k).filter { abs(weights[it]) >= 0.05f }.map { names[it] to weights[it] }
    }

    fun load(f: File): Template? = runCatching {
        if (!f.exists()) return null
        val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4); b.get(magic)
        if (String(magic) != "FD3H") return null
        val jl = b.int
        val js = ByteArray(jl); b.get(js)
        val h = JSONObject(String(js, Charsets.UTF_8))
        val n = h.getInt("n"); val t = h.getInt("t"); val k = h.getInt("k")
        val p0 = FloatArray(n * 3) { b.float }
        val tri = IntArray(t * 3) { b.int }
        val shapes = Array(k) { FloatArray(n * 3) { b.short / 100f } }
        val lm = h.getJSONArray("landmarks")
        val names = h.getJSONArray("targets").let { a -> List(a.length()) { a.getString(it).substringAfterLast('/').removeSuffix(".target") } }
        Template(n, p0, tri, shapes, names, IntArray(lm.length()) { lm.getJSONArray(it).getInt(0) },
            IntArray(lm.length()) { lm.getJSONArray(it).getInt(1) })
    }.getOrNull()

    // ------------------------------------------------------------------ adattamento ai punti
    /**
     * Adatta la testa ai punti: alterna posa (scala, rotazione, spostamento: metodo di Horn) e forme (minimi quadrati
     * con freno, pesi fra −1 e 1). Prova anche la testa specchiata (il verso degli assi della foto non è noto) e tiene
     * la migliore. target = punto MediaPipe → (x, y, z) nello spazio del volume.
     */
    fun fit(t: Template, target: Map<Int, FloatArray>, iters: Int = 10, ridge: Float = 0.15f): Fit? {
        val use = t.lmMp.indices.filter { target.containsKey(t.lmMp[it]) }
        if (use.size < 8) return null
        val a = fitOnce(t, target, use, iters, ridge, false)
        val b = fitOnce(t, target, use, iters, ridge, true)
        return if (a.err <= b.err) a else b
    }

    private fun fitOnce(t: Template, target: Map<Int, FloatArray>, use: List<Int>, iters: Int, ridge: Float, mirror: Boolean): Fit {
        val L = use.size; val K = t.shapes.size
        val sx = if (mirror) -1f else 1f
        val Q = FloatArray(L * 3)
        use.forEachIndexed { j, i -> val p = target[t.lmMp[i]]!!; Q[j * 3] = p[0]; Q[j * 3 + 1] = p[1]; Q[j * 3 + 2] = p[2] }
        // matrice delle forme ai punti (3L × K), nel verso scelto
        val A = Array(K) { k -> FloatArray(L * 3).also { col ->
            use.forEachIndexed { j, i -> val v = t.lmV[i]; col[j * 3] = sx * t.shapes[k][v * 3]; col[j * 3 + 1] = t.shapes[k][v * 3 + 1]; col[j * 3 + 2] = t.shapes[k][v * 3 + 2] }
        } }
        val B = FloatArray(L * 3).also { o -> use.forEachIndexed { j, i -> val v = t.lmV[i]; o[j * 3] = sx * t.p0[v * 3]; o[j * 3 + 1] = t.p0[v * 3 + 1]; o[j * 3 + 2] = t.p0[v * 3 + 2] } }
        val w = FloatArray(K)
        var pose = Pose(1f, floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f), FloatArray(3))
        // AᵀA con freno: costante (le forme non cambiano)
        val ata = Array(K) { a -> DoubleArray(K) { b -> dot(A[a], A[b]) } }
        val tr = (0 until K).sumOf { ata[it][it] } / K
        for (k in 0 until K) ata[k][k] += ridge * tr
        repeat(iters) {
            val S = FloatArray(L * 3) { q -> var s = B[q]; for (k in 0 until K) s += w[k] * A[k][q]; s }
            pose = horn(S, Q, L)
            // punti della foto riportati nello spazio della testa: Rᵀ(q − t)/s − base
            val r = FloatArray(L * 3)
            for (j in 0 until L) {
                val qx = Q[j * 3] - pose.t[0]; val qy = Q[j * 3 + 1] - pose.t[1]; val qz = Q[j * 3 + 2] - pose.t[2]
                for (c in 0..2) r[j * 3 + c] = (pose.R[c] * qx + pose.R[3 + c] * qy + pose.R[6 + c] * qz) / pose.s - B[j * 3 + c]
            }
            val atr = DoubleArray(K) { dot(A[it], r) }
            val sol = solve(ata, atr)
            for (k in 0 until K) w[k] = sol[k].toFloat().coerceIn(-1f, 1f)
        }
        // errore finale e testa intera nello spazio del volume
        val S = FloatArray(L * 3) { q -> var s = B[q]; for (k in 0 until K) s += w[k] * A[k][q]; s }
        var e2 = 0.0
        for (j in 0 until L) {
            val p = pose.apply(S[j * 3], S[j * 3 + 1], S[j * 3 + 2])
            e2 += (0..2).sumOf { c -> ((p[c] - Q[j * 3 + c]) * (p[c] - Q[j * 3 + c])).toDouble() }
        }
        val V = FloatArray(t.n * 3)
        var zMin = Float.MAX_VALUE; var zMax = -Float.MAX_VALUE
        for (v in 0 until t.n) {
            var x = t.p0[v * 3]; var y = t.p0[v * 3 + 1]; var z = t.p0[v * 3 + 2]
            for (k in 0 until K) { val d = t.shapes[k]; x += w[k] * d[v * 3]; y += w[k] * d[v * 3 + 1]; z += w[k] * d[v * 3 + 2] }
            val p = pose.apply(sx * x, y, z)
            V[v * 3] = p[0]; V[v * 3 + 1] = p[1]; V[v * 3 + 2] = p[2]
            zMin = min(zMin, z); zMax = max(zMax, z)
        }
        // specchiata: il verso dei triangoli si inverte
        val tri = if (!mirror) t.tri else IntArray(t.tri.size) { q -> t.tri[q - q % 3 + (if (q % 3 == 1) 2 else if (q % 3 == 2) 1 else 0)] }
        val height = (zMax - zMin) * pose.s
        return Fit(V, tri, w, t.names, (sqrt(e2 / L) / max(1e-6f, height)).toFloat(), height, mirror, pose)
    }

    // ------------------------------------------------------------------ rifinitura con tutti i punti del viso
    /**
     * Dopo l'adattamento sui 21 punti con corrispondenza fissa, usa tutti i ~468 punti di MediaPipe: ogni punto si
     * aggancia al vertice più vicino del davanti della testa (ICP), e posa e forme si risolvono di nuovo con i 21
     * punti che pesano di più (sono sicuri). Così larghezza, mento, mascella, zigomi e naso seguono il viso vero e
     * la parte nascosta (retro, lati) viene più giusta. Si tiene solo se migliora senza rovinare i 21 punti.
     */
    fun refineDense(t: Template, f0: Fit, target: Map<Int, FloatArray>, rounds: Int = 5, ridge: Float = 0.15f): Fit? {
        val pose0 = f0.pose ?: return null
        val dense = target.entries.filter { it.key < 468 }
        if (dense.size < 200) return null
        val use = t.lmMp.indices.filter { target.containsKey(t.lmMp[it]) }
        if (use.size < 8) return null
        val K = t.shapes.size
        val sx = if (f0.mirrored) -1f else 1f
        var w = f0.weights.copyOf(); var pose = pose0
        val lmQ = FloatArray(use.size * 3).also { o -> use.forEachIndexed { j, i -> val p = target[t.lmMp[i]]!!; o[j * 3] = p[0]; o[j * 3 + 1] = p[1]; o[j * 3 + 2] = p[2] } }
        val lmV = IntArray(use.size) { t.lmV[use[it]] }
        var lastDense = Float.MAX_VALUE; var lastPairs = 0
        fun headVerts(w: FloatArray) = FloatArray(t.n * 3).also { H ->
            for (v in 0 until t.n) {
                var x = t.p0[v * 3]; var y = t.p0[v * 3 + 1]; var z = t.p0[v * 3 + 2]
                for (k in 0 until K) { val d = t.shapes[k]; if (w[k] != 0f) { x += w[k] * d[v * 3]; y += w[k] * d[v * 3 + 1]; z += w[k] * d[v * 3 + 2] } }
                H[v * 3] = sx * x; H[v * 3 + 1] = y; H[v * 3 + 2] = z
            }
        }
        repeat(rounds) {
            val H = headVerts(w)
            // vertici del davanti: dentro il riquadro dei 21 punti (allargato) e nella metà anteriore (−Y)
            var x0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var z0 = Float.MAX_VALUE; var z1 = -Float.MAX_VALUE
            for (v in lmV) { x0 = min(x0, H[v * 3]); x1 = max(x1, H[v * 3]); z0 = min(z0, H[v * 3 + 2]); z1 = max(z1, H[v * 3 + 2]) }
            val gx = (x1 - x0) * 0.2f; val gz = (z1 - z0) * 0.2f
            var yMean = 0.0; for (v in 0 until t.n) yMean += H[v * 3 + 1]; yMean /= t.n
            val cand = (0 until t.n).filter { v ->
                H[v * 3] in (x0 - gx)..(x1 + gx) && H[v * 3 + 2] in (z0 - gz)..(z1 + gz) && H[v * 3 + 1] < yMean
            }
            if (cand.size < 50) return null
            val height = (z1 - z0).coerceAtLeast(1e-6f)
            val maxD2 = (height * 0.06f).let { it * it }
            // punti del viso nello spazio della testa
            val pv = ArrayList<Int>(); val pq = ArrayList<FloatArray>(); var dsum = 0.0
            for ((_, q) in dense) {
                val qx = q[0] - pose.t[0]; val qy = q[1] - pose.t[1]; val qz = q[2] - pose.t[2]
                val hx = (pose.R[0] * qx + pose.R[3] * qy + pose.R[6] * qz) / pose.s
                val hy = (pose.R[1] * qx + pose.R[4] * qy + pose.R[7] * qz) / pose.s
                val hz = (pose.R[2] * qx + pose.R[5] * qy + pose.R[8] * qz) / pose.s
                var best = Float.MAX_VALUE; var bv = -1
                for (v in cand) {
                    val dx = H[v * 3] - hx; val dy = H[v * 3 + 1] - hy; val dz = H[v * 3 + 2] - hz
                    val d2 = dx * dx + dy * dy + dz * dz
                    if (d2 < best) { best = d2; bv = v }
                }
                if (bv >= 0 && best < maxD2) { pv.add(bv); pq.add(q); dsum += sqrt(best) }
            }
            if (pv.size < 120) return null
            lastDense = (dsum / pv.size / height).toFloat(); lastPairs = pv.size
            // insieme dei vincoli: i 21 punti valgono quanto ~1/3 dei punti densi (ripetuti), poi i punti densi
            val rep = max(1, pv.size / (3 * use.size))
            val L = use.size * rep + pv.size
            val vIdx = IntArray(L); val Q = FloatArray(L * 3)
            var j = 0
            repeat(rep) { for (k in use.indices) { vIdx[j] = lmV[k]; System.arraycopy(lmQ, k * 3, Q, j * 3, 3); j++ } }
            for (k in pv.indices) { vIdx[j] = pv[k]; val q = pq[k]; Q[j * 3] = q[0]; Q[j * 3 + 1] = q[1]; Q[j * 3 + 2] = q[2]; j++ }
            val sol = solveShape(t, vIdx, Q, sx, w, 3, ridge)
            w = sol.first; pose = sol.second
        }
        // testa intera e errore sui 21 punti con le nuove forme
        val H = headVerts(w)
        var e2 = 0.0
        for (k in use.indices) {
            val v = lmV[k]; val p = pose.apply(H[v * 3], H[v * 3 + 1], H[v * 3 + 2])
            for (c in 0..2) { val d = p[c] - lmQ[k * 3 + c]; e2 += (d * d).toDouble() }
        }
        val V = FloatArray(t.n * 3)
        var zMin = Float.MAX_VALUE; var zMax = -Float.MAX_VALUE
        for (v in 0 until t.n) {
            val p = pose.apply(H[v * 3], H[v * 3 + 1], H[v * 3 + 2])
            V[v * 3] = p[0]; V[v * 3 + 1] = p[1]; V[v * 3 + 2] = p[2]
            zMin = min(zMin, H[v * 3 + 2]); zMax = max(zMax, H[v * 3 + 2])
        }
        val height = (zMax - zMin) * pose.s
        val err = (sqrt(e2 / use.size) / max(1e-6f, height)).toFloat()
        // i 21 punti sicuri non devono peggiorare più del 20% (o oltre la soglia d'uso)
        if (err > max(f0.err * 1.2f, f0.err + 0.005f) || err > 0.06f) return null
        return Fit(V, f0.tri, w, t.names, err, height, f0.mirrored, pose, lastDense, lastPairs)
    }

    /**
     * Dettaglio del viso oltre le 37 forme ([FaceWarp]): i ~468 punti del viso tirano il davanti della testa già
     * adattata, con una deformazione liscia. Davanti = −Y (testa vista dalla foto, come in [Likeness]). Si tiene solo
     * se avvicina i punti e non peggiora i 21 punti sicuri. strength 0..1.
     */
    fun detail(t: Template, f: Fit, target: Map<Int, FloatArray>, strength: Float = 1f): Fit? {
        val n = f.v.size / 3
        val dense = target.entries.filter { it.key < 468 }.map { it.value }
        if (dense.size < 200) return null
        var x0 = Float.MAX_VALUE; var x1 = -Float.MAX_VALUE; var z0 = Float.MAX_VALUE; var z1 = -Float.MAX_VALUE
        for (v in t.lmV) { x0 = min(x0, f.v[v * 3]); x1 = max(x1, f.v[v * 3]); z0 = min(z0, f.v[v * 3 + 2]); z1 = max(z1, f.v[v * 3 + 2]) }
        val gx = (x1 - x0) * 0.25f; val gz = (z1 - z0) * 0.25f
        var yMean = 0.0; for (v in 0 until n) yMean += f.v[v * 3 + 1]; yMean /= n
        val front = BooleanArray(n) { v ->
            f.v[v * 3] in (x0 - gx)..(x1 + gx) && f.v[v * 3 + 2] in (z0 - gz)..(z1 + gz) && f.v[v * 3 + 1] < yMean
        }
        val res = FaceWarp.warp(f.v, f.tri, dense, front, f.height, strength) ?: return null
        if (res.after > res.before * 0.9f) return null
        // i 21 punti con corrispondenza fissa non devono peggiorare
        fun lmErr(V: FloatArray): Double {
            var e = 0.0; var k = 0
            for (i in t.lmMp.indices) { val q = target[t.lmMp[i]] ?: continue; val v = t.lmV[i]
                val dx = V[v * 3] - q[0]; val dy = V[v * 3 + 1] - q[1]; val dz = V[v * 3 + 2] - q[2]; e += sqrt(dx * dx + dy * dy + dz * dz); k++ }
            return if (k == 0) 0.0 else e / k
        }
        if (lmErr(res.v) > lmErr(f.v) * 1.1 + 0.002 * f.height) return null
        return Fit(res.v, f.tri, f.weights, f.names, f.err, f.height, f.mirrored, f.pose, res.after, res.pairs)
    }

    /** Testa media (pesi delle forme a zero) nella stessa posa della testa adattata, per [FaceWarp.exaggerate]. */
    fun meanHead(t: Template, f: Fit): FloatArray? {
        val pose = f.pose ?: return null
        val sx = if (f.mirrored) -1f else 1f
        return FloatArray(t.n * 3).also { out ->
            for (v in 0 until t.n) {
                val p = pose.apply(sx * t.p0[v * 3], t.p0[v * 3 + 1], t.p0[v * 3 + 2])
                out[v * 3] = p[0]; out[v * 3 + 1] = p[1]; out[v * 3 + 2] = p[2]
            }
        }
    }

    /** Posa (Horn) e forme (minimi quadrati con freno) per vertici e punti dati; parte dai pesi w0. */
    private fun solveShape(t: Template, vIdx: IntArray, Q: FloatArray, sx: Float, w0: FloatArray, iters: Int, ridge: Float): Pair<FloatArray, Pose> {
        val L = vIdx.size; val K = t.shapes.size
        val A = Array(K) { k -> FloatArray(L * 3).also { col ->
            for (j in 0 until L) { val v = vIdx[j]; col[j * 3] = sx * t.shapes[k][v * 3]; col[j * 3 + 1] = t.shapes[k][v * 3 + 1]; col[j * 3 + 2] = t.shapes[k][v * 3 + 2] }
        } }
        val B = FloatArray(L * 3).also { o -> for (j in 0 until L) { val v = vIdx[j]; o[j * 3] = sx * t.p0[v * 3]; o[j * 3 + 1] = t.p0[v * 3 + 1]; o[j * 3 + 2] = t.p0[v * 3 + 2] } }
        val ata = Array(K) { a -> DoubleArray(K) { b -> dot(A[a], A[b]) } }
        val tr = (0 until K).sumOf { ata[it][it] } / K
        for (k in 0 until K) ata[k][k] += ridge * tr
        val w = w0.copyOf()
        var pose = Pose(1f, floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f), FloatArray(3))
        repeat(iters) {
            val S = FloatArray(L * 3) { q -> var s = B[q]; for (k in 0 until K) s += w[k] * A[k][q]; s }
            pose = horn(S, Q, L)
            val r = FloatArray(L * 3)
            for (j in 0 until L) {
                val qx = Q[j * 3] - pose.t[0]; val qy = Q[j * 3 + 1] - pose.t[1]; val qz = Q[j * 3 + 2] - pose.t[2]
                for (c in 0..2) r[j * 3 + c] = (pose.R[c] * qx + pose.R[3 + c] * qy + pose.R[6 + c] * qz) / pose.s - B[j * 3 + c]
            }
            val sol = solve(ata, DoubleArray(K) { dot(A[it], r) })
            for (k in 0 until K) w[k] = sol[k].toFloat().coerceIn(-1f, 1f)
        }
        val S = FloatArray(L * 3) { q -> var s = B[q]; for (k in 0 until K) s += w[k] * A[k][q]; s }
        return w to horn(S, Q, L)
    }

    class Pose(val s: Float, val R: FloatArray, val t: FloatArray) {
        fun apply(x: Float, y: Float, z: Float) = floatArrayOf(
            s * (R[0] * x + R[1] * y + R[2] * z) + t[0], s * (R[3] * x + R[4] * y + R[5] * z) + t[1], s * (R[6] * x + R[7] * y + R[8] * z) + t[2])
    }

    /** Similitudine che porta P su Q (minimi quadrati), metodo dei quaternioni di Horn. */
    fun horn(P: FloatArray, Q: FloatArray, L: Int): Pose {
        val cp = DoubleArray(3); val cq = DoubleArray(3)
        for (j in 0 until L) for (c in 0..2) { cp[c] += P[j * 3 + c].toDouble() / L; cq[c] += Q[j * 3 + c].toDouble() / L }
        val M = Array(3) { DoubleArray(3) }
        var sp = 0.0; var sq = 0.0
        for (j in 0 until L) {
            val a = DoubleArray(3) { P[j * 3 + it] - cp[it] }; val b = DoubleArray(3) { Q[j * 3 + it] - cq[it] }
            for (r in 0..2) for (c in 0..2) M[r][c] += a[r] * b[c]
            sp += a.sumOf { it * it }; sq += b.sumOf { it * it }
        }
        val (sxx, sxy, sxz) = Triple(M[0][0], M[0][1], M[0][2])
        val (syx, syy, syz) = Triple(M[1][0], M[1][1], M[1][2])
        val (szx, szy, szz) = Triple(M[2][0], M[2][1], M[2][2])
        val N = arrayOf(
            doubleArrayOf(sxx + syy + szz, syz - szy, szx - sxz, sxy - syx),
            doubleArrayOf(syz - szy, sxx - syy - szz, sxy + syx, szx + sxz),
            doubleArrayOf(szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy),
            doubleArrayOf(sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz))
        val q = topEigen(N)
        val (w, x, y, z) = listOf(q[0], q[1], q[2], q[3])
        val R = doubleArrayOf(
            w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z)
        val s = if (sp > 0) sqrt(sq / sp) else 1.0
        val t = DoubleArray(3) { r -> cq[r] - s * (R[r * 3] * cp[0] + R[r * 3 + 1] * cp[1] + R[r * 3 + 2] * cp[2]) }
        return Pose(s.toFloat(), FloatArray(9) { R[it].toFloat() }, FloatArray(3) { t[it].toFloat() })
    }

    /** Autovettore dell'autovalore più grande di una matrice simmetrica 4×4 (Jacobi). */
    private fun topEigen(A0: Array<DoubleArray>): DoubleArray {
        val A = Array(4) { A0[it].copyOf() }
        val V = Array(4) { r -> DoubleArray(4) { c -> if (r == c) 1.0 else 0.0 } }
        repeat(50) {
            var off = 0.0
            for (p in 0 until 4) for (q in p + 1 until 4) off += A[p][q] * A[p][q]
            if (off < 1e-20) return@repeat
            for (p in 0 until 4) for (q in p + 1 until 4) {
                if (abs(A[p][q]) < 1e-30) continue
                val th = (A[q][q] - A[p][p]) / (2 * A[p][q])
                val tt = (if (th >= 0) 1.0 else -1.0) / (abs(th) + sqrt(th * th + 1))
                val c = 1 / sqrt(tt * tt + 1); val s = tt * c
                for (k in 0 until 4) { val akp = A[k][p]; val akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq }
                for (k in 0 until 4) { val apk = A[p][k]; val aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk }
                for (k in 0 until 4) { val vkp = V[k][p]; val vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq }
            }
        }
        val best = (0 until 4).maxByOrNull { A[it][it] }!!
        return DoubleArray(4) { V[it][best] }
    }

    private fun dot(a: FloatArray, b: FloatArray): Double { var s = 0.0; for (i in a.indices) s += a[i].toDouble() * b[i]; return s }

    /** Sistema lineare piccolo (eliminazione di Gauss con pivot). */
    private fun solve(A0: Array<DoubleArray>, b0: DoubleArray): DoubleArray {
        val n = b0.size; val A = Array(n) { A0[it].copyOf() }; val b = b0.copyOf()
        for (c in 0 until n) {
            val p = (c until n).maxByOrNull { abs(A[it][c]) }!!
            if (abs(A[p][c]) < 1e-12) continue
            if (p != c) { val tA = A[p]; A[p] = A[c]; A[c] = tA; val tb = b[p]; b[p] = b[c]; b[c] = tb }
            for (r in c + 1 until n) { val f = A[r][c] / A[c][c]; if (f == 0.0) continue; for (k in c until n) A[r][k] -= f * A[c][k]; b[r] -= f * b[c] }
        }
        val x = DoubleArray(n)
        for (r in n - 1 downTo 0) {
            if (abs(A[r][r]) < 1e-12) { x[r] = 0.0; continue }
            var s = b[r]; for (k in r + 1 until n) s -= A[r][k] * x[k]; x[r] = s / A[r][r]
        }
        return x
    }

    // ------------------------------------------------------------------ dalla foto al volume
    /**
     * Punti del viso (immagine preparata: u, v, z in pixel, piccolo = vicino) → spazio del volume. La profondità si
     * fissa sulla punta del naso: il davanti del volume lungo il suo raggio. null se il raggio non incontra il volume.
     */
    fun place(pts: FloatArray, view: ShapeGuide.View, field: FloatArray, n: Int, thr: Float, r: Float): Map<Int, FloatArray>? {
        if (pts.size < 468 * 3) return null
        val len = sqrt(view.dx * view.dx + view.dy * view.dy)
        val dx = view.dx / len; val dy = view.dy / len
        fun hOf(u: Float) = (u - view.bu) / view.au
        fun zOf(v: Float) = (v - view.bv) / view.av
        val cell = 2f * r / (n - 1)
        fun frontAt(u: Float, v: Float): Float? {
            val h = hOf(u); val z = zOf(v)
            var d = r * 1.8f
            while (d > -r * 1.8f) {
                val x = d * dx + h * view.hx; val y = d * dy + h * view.hy
                val ix = (x + r) / cell; val iy = (y + r) / cell; val iz = (z + r) / cell
                if (ix in 0f..(n - 1f) && iy in 0f..(n - 1f) && iz in 0f..(n - 1f) && ShapeGuide.trilinear(field, n, ix, iy, iz) > thr) return d
                d -= cell * 0.5f
            }
            return null
        }
        val f = frontAt(pts[3], pts[4]) ?: return null   // punto 1 = punta del naso
        val zRef = pts[5]
        val out = HashMap<Int, FloatArray>()
        // tutti i punti del viso (non solo i 21 con corrispondenza fissa): servono alla rifinitura densa
        for (j in 0 until min(468, pts.size / 3)) {
            val d = f - (pts[j * 3 + 2] - zRef) * view.unit
            val h = hOf(pts[j * 3])
            out[j] = floatArrayOf(d * dx + h * view.hx, d * dy + h * view.hy, zOf(pts[j * 3 + 1]))
        }
        return out
    }

    /** I punti di MediaPipe che hanno un vertice nella testa (stessi di export_parts.py). */
    val LANDMARKS = intArrayOf(1, 2, 10, 13, 14, 33, 61, 98, 105, 133, 152, 168, 172, 234, 263, 291, 327, 334, 362, 397, 454)

    /** Frazione della testa (vista dalla foto) che cade dentro la sagoma. */
    fun agreement(fit: Fit, view: ShapeGuide.View, mask: FloatArray): Float {
        var inside = 0; var tot = 0
        val size = view.size
        val step = max(1, fit.v.size / 3 / 1500)
        var v = 0
        while (v < fit.v.size / 3) {
            val u = view.u(fit.v[v * 3], fit.v[v * 3 + 1]).toInt(); val vv = view.v(fit.v[v * 3 + 2]).toInt()
            tot++
            if (u in 0 until size && vv in 0 until size && mask[vv * size + u] > 0.5f) inside++
            v += step
        }
        return if (tot == 0) 0f else inside.toFloat() / tot
    }

    // ------------------------------------------------------------------ nel volume
    /**
     * Distanza con segno dalla testa (negativa dentro): triangoli in secchi, segno dalla normale del triangolo più
     * vicino. Solo entro «reach»: oltre torna +reach.
     */
    class Sdf(val fit: Fit, val reach: Float) {
        private val V = fit.v; private val T = fit.tri
        val lo = FloatArray(3) { c -> (0 until V.size / 3).minOf { V[it * 3 + c] } - reach }
        val hi = FloatArray(3) { c -> (0 until V.size / 3).maxOf { V[it * 3 + c] } + reach }
        private val bs = max(reach, (hi[0] - lo[0]) / 24f)
        private val nb = IntArray(3) { c -> ((hi[c] - lo[c]) / bs).toInt() + 1 }
        private val buckets = HashMap<Int, MutableList<Int>>()
        private val nrm = FloatArray(T.size)  // normale per triangolo (x, y, z)
        init {
            for (f in 0 until T.size / 3) {
                val a = T[f * 3]; val b = T[f * 3 + 1]; val c = T[f * 3 + 2]
                val ux = V[b * 3] - V[a * 3]; val uy = V[b * 3 + 1] - V[a * 3 + 1]; val uz = V[b * 3 + 2] - V[a * 3 + 2]
                val vx = V[c * 3] - V[a * 3]; val vy = V[c * 3 + 1] - V[a * 3 + 1]; val vz = V[c * 3 + 2] - V[a * 3 + 2]
                val nx = uy * vz - uz * vy; val ny = uz * vx - ux * vz; val nz = ux * vy - uy * vx
                val l = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-12f)
                nrm[f * 3] = nx / l; nrm[f * 3 + 1] = ny / l; nrm[f * 3 + 2] = nz / l
                val b0 = IntArray(3); val b1 = IntArray(3)
                for (k in 0..2) {
                    val mn = min(V[a * 3 + k], min(V[b * 3 + k], V[c * 3 + k])); val mx = max(V[a * 3 + k], max(V[b * 3 + k], V[c * 3 + k]))
                    b0[k] = ((mn - lo[k]) / bs).toInt().coerceIn(0, nb[k] - 1); b1[k] = ((mx - lo[k]) / bs).toInt().coerceIn(0, nb[k] - 1)
                }
                for (i in b0[0]..b1[0]) for (j in b0[1]..b1[1]) for (k in b0[2]..b1[2]) buckets.getOrPut(i + nb[0] * (j + nb[1] * k)) { ArrayList() }.add(f)
            }
        }

        fun at(x: Float, y: Float, z: Float): Float {
            if (x < lo[0] || y < lo[1] || z < lo[2] || x > hi[0] || y > hi[1] || z > hi[2]) return reach
            val i0 = ((x - reach - lo[0]) / bs).toInt().coerceIn(0, nb[0] - 1); val i1 = ((x + reach - lo[0]) / bs).toInt().coerceIn(0, nb[0] - 1)
            val j0 = ((y - reach - lo[1]) / bs).toInt().coerceIn(0, nb[1] - 1); val j1 = ((y + reach - lo[1]) / bs).toInt().coerceIn(0, nb[1] - 1)
            val k0 = ((z - reach - lo[2]) / bs).toInt().coerceIn(0, nb[2] - 1); val k1 = ((z + reach - lo[2]) / bs).toInt().coerceIn(0, nb[2] - 1)
            var best = reach * reach; var bf = -1; val cp = FloatArray(3); val bp = FloatArray(3)
            for (i in i0..i1) for (j in j0..j1) for (k in k0..k1) {
                val l = buckets[i + nb[0] * (j + nb[1] * k)] ?: continue
                for (f in l) {
                    val d = closest(f, x, y, z, cp)
                    if (d < best) { best = d; bf = f; bp[0] = cp[0]; bp[1] = cp[1]; bp[2] = cp[2] }
                }
            }
            if (bf < 0) return reach
            val dist = sqrt(best)
            val side = (x - bp[0]) * nrm[bf * 3] + (y - bp[1]) * nrm[bf * 3 + 1] + (z - bp[2]) * nrm[bf * 3 + 2]
            return if (side < 0) -dist else dist
        }

        /** Punto del triangolo f più vicino a p (Ericson), torna la distanza al quadrato. */
        private fun closest(f: Int, px: Float, py: Float, pz: Float, out: FloatArray): Float {
            val a = T[f * 3] * 3; val b = T[f * 3 + 1] * 3; val c = T[f * 3 + 2] * 3
            val abx = V[b] - V[a]; val aby = V[b + 1] - V[a + 1]; val abz = V[b + 2] - V[a + 2]
            val acx = V[c] - V[a]; val acy = V[c + 1] - V[a + 1]; val acz = V[c + 2] - V[a + 2]
            val apx = px - V[a]; val apy = py - V[a + 1]; val apz = pz - V[a + 2]
            val d1 = abx * apx + aby * apy + abz * apz; val d2 = acx * apx + acy * apy + acz * apz
            fun set(x: Float, y: Float, z: Float): Float { out[0] = x; out[1] = y; out[2] = z; return (px - x) * (px - x) + (py - y) * (py - y) + (pz - z) * (pz - z) }
            if (d1 <= 0 && d2 <= 0) return set(V[a], V[a + 1], V[a + 2])
            val bpx = px - V[b]; val bpy = py - V[b + 1]; val bpz = pz - V[b + 2]
            val d3 = abx * bpx + aby * bpy + abz * bpz; val d4 = acx * bpx + acy * bpy + acz * bpz
            if (d3 >= 0 && d4 <= d3) return set(V[b], V[b + 1], V[b + 2])
            val vc = d1 * d4 - d3 * d2
            if (vc <= 0 && d1 >= 0 && d3 <= 0) { val v = d1 / (d1 - d3); return set(V[a] + v * abx, V[a + 1] + v * aby, V[a + 2] + v * abz) }
            val cpx = px - V[c]; val cpy = py - V[c + 1]; val cpz = pz - V[c + 2]
            val d5 = abx * cpx + aby * cpy + abz * cpz; val d6 = acx * cpx + acy * cpy + acz * cpz
            if (d6 >= 0 && d5 <= d6) return set(V[c], V[c + 1], V[c + 2])
            val vb = d5 * d2 - d1 * d6
            if (vb <= 0 && d2 >= 0 && d6 <= 0) { val w = d2 / (d2 - d6); return set(V[a] + w * acx, V[a + 1] + w * acy, V[a + 2] + w * acz) }
            val va = d3 * d6 - d5 * d4
            if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
                val w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                return set(V[b] + w * (V[c] - V[b]), V[b + 1] + w * (V[c + 1] - V[b + 1]), V[b + 2] + w * (V[c + 2] - V[b + 2]))
            }
            val den = 1f / (va + vb + vc); val v = vb * den; val w = vc * den
            return set(V[a] + abx * v + acx * w, V[a + 1] + aby * v + acy * w, V[a + 2] + abz * v + acz * w)
        }
    }

    /**
     * Distanza con segno su una griglia rada (m³) attorno alla testa: il segno dal conteggio degli attraversamenti
     * lungo la verticale (la testa è aperta solo sotto, al collo, e agli occhi, che guardano avanti), il valore dal
     * triangolo più vicino, fermato a ±reach. Si calcola una volta, poi si legge per interpolazione.
     */
    class Grid(val sdf: Sdf, val m: Int = 64) {
        val lo = sdf.lo; val hi = sdf.hi
        val st = FloatArray(3) { (hi[it] - lo[it]) / (m - 1) }
        val g = FloatArray(m * m * m)
        init {
            val V = sdf.fit.v; val T = sdf.fit.tri
            // triangoli per colonna (i, j) della griglia
            val cols = Array(m * m) { ArrayList<Int>(4) }
            for (f in 0 until T.size / 3) {
                val a = T[f * 3] * 3; val b = T[f * 3 + 1] * 3; val c = T[f * 3 + 2] * 3
                val i0 = ((min(V[a], min(V[b], V[c])) - lo[0]) / st[0]).toInt().coerceIn(0, m - 1)
                val i1 = (((max(V[a], max(V[b], V[c])) - lo[0]) / st[0]).toInt() + 1).coerceIn(0, m - 1)
                val j0 = ((min(V[a + 1], min(V[b + 1], V[c + 1])) - lo[1]) / st[1]).toInt().coerceIn(0, m - 1)
                val j1 = (((max(V[a + 1], max(V[b + 1], V[c + 1])) - lo[1]) / st[1]).toInt() + 1).coerceIn(0, m - 1)
                for (j in j0..j1) for (i in i0..i1) cols[i + m * j].add(f)
            }
            val zs = ArrayList<Float>()
            for (j in 0 until m) for (i in 0 until m) {
                val x = lo[0] + i * st[0]; val y = lo[1] + j * st[1]
                // un filo fuori griglia: proprio sullo spigolo fra due triangoli il conto degli attraversamenti sbaglia
                val x1 = x + st[0] * 0.0137f; val y1 = y + st[1] * 0.0211f
                zs.clear()
                for (f in cols[i + m * j]) {
                    val a = T[f * 3] * 3; val b = T[f * 3 + 1] * 3; val c = T[f * 3 + 2] * 3
                    // baricentriche nel piano XY
                    val d = (V[b + 1] - V[c + 1]) * (V[a] - V[c]) + (V[c] - V[b]) * (V[a + 1] - V[c + 1])
                    if (abs(d) < 1e-20f) continue
                    val l1 = ((V[b + 1] - V[c + 1]) * (x1 - V[c]) + (V[c] - V[b]) * (y1 - V[c + 1])) / d
                    val l2 = ((V[c + 1] - V[a + 1]) * (x1 - V[c]) + (V[a] - V[c]) * (y1 - V[c + 1])) / d
                    val l3 = 1 - l1 - l2
                    if (l1 < 0 || l2 < 0 || l3 < 0) continue
                    zs.add(l1 * V[a + 2] + l2 * V[b + 2] + l3 * V[c + 2])
                }
                zs.sort()
                for (k in 0 until m) {
                    val z = lo[2] + k * st[2]
                    var above = 0; for (zz in zs) if (zz > z) above++
                    val dist = abs(sdf.at(x, y, z))
                    g[i + m * (j + m * k)] = if (above % 2 == 1) -dist else dist
                }
            }
        }

        fun at(x: Float, y: Float, z: Float): Float {
            val fx = (x - lo[0]) / st[0]; val fy = (y - lo[1]) / st[1]; val fz = (z - lo[2]) / st[2]
            if (fx < 0 || fy < 0 || fz < 0 || fx > m - 1 || fy > m - 1 || fz > m - 1) return sdf.reach
            return ShapeGuide.trilinear(g, m, fx, fy, fz)
        }
    }

    /**
     * La testa adattata fusa nel volume del motore. Riempie senza lasciare vuoti tutto quello che sta fra la superficie davanti
     * del motore e la nuca (prima si aggiungeva solo la metà dietro: se il motore aveva fatto il viso sottile come una maschera,
     * dietro restava una seconda testa staccata). Non passa mai davanti a quello che la foto vede e, dentro la foto, non esce
     * dalla sagoma; fuori dal bordo della foto, dove la testa è tagliata, la completa. Sotto la nuca il collo prosegue in giù
     * rientrando in avanti, finché sparisce dentro la schiena: il taglio del modello non si vede mai.
     */
    class Guide(val grid: Grid, private val view: ShapeGuide.View, private val dx: Float, private val dy: Float, private val k: Float,
                private val thr: Float, private val mask: FloatArray?, private val inPhoto: ((Float, Float) -> Boolean)?,
                private val ras: ShapeGuide.Raster, private val front: FloatArray, private val dCenter: Float,
                /** asse della testa (su); lungo l'asse: la nuca e il fondo del collo del modello */
                private val axis: FloatArray, val aNape: Float, private val aLow: Float,
                /** quanto può proseguire il collo sotto il modello: fin dove entra nella schiena, o finisce il soggetto */
                private val lowMax: Float, private val round: Float,
                /** profondità della testa del motore rispetto a quella adattata ([depthRatio]) */
                val deep: Float, private val inset: Float) {

        fun along(x: Float, y: Float, z: Float) = x * axis[0] + y * axis[1] + z * axis[2]

        /** Distanza dalla testa da aggiungere in questo punto (negativa dentro), +reach dove non si aggiunge niente. */
        fun dist(x: Float, y: Float, z: Float): Float {
            val far = grid.sdf.reach
            val a = along(x, y, z)
            // sotto il fondo del modello il collo continua uguale, e dalla nuca in giù scivola in avanti
            val low = max(0f, aLow - a); if (low > lowMax) return far
            val fw = max(0f, aNape - a) / NECK_SLOPE
            var s = grid.at(x + axis[0] * low - dx * fw, y + axis[1] * low - dy * fw, z + axis[2] * low) + inset
            if (s >= far) return far
            val u = view.u(x, y); val v = view.v(z); val d = x * dx + y * dy
            val ui = u.toInt(); val vi = v.toInt()
            if (mask == null || (ui in 0 until view.size && vi in 0 until view.size && mask[vi * view.size + ui] > 0.5f)) {
                // mai davanti a quello che la foto vede; senza superficie del motore, solo dietro il centro della testa
                val f = ras.sample(front, u, v)
                s = max(s, if (f.isNaN()) d - dCenter else d - f + round * 0.5f)
            } else if (low > 0f || inPhoto == null || inPhoto.invoke(u, v)) return far   // la foto lì vede lo sfondo, o è solo collo inventato
            return min(s, far)
        }

        fun value(x: Float, y: Float, z: Float, orig: Float) = join(dist(x, y, z), orig, grid.sdf.reach, round, k, thr)
    }

    /** Quanto scende il collo per ogni passo in avanti, sotto la nuca. */
    private const val NECK_SLOPE = 1.6f

    /** Unione fra una forma da aggiungere (distanza h) e il valore del motore, raccordata su [round]. */
    private fun join(h: Float, orig: Float, far: Float, round: Float, k: Float, thr: Float): Float {
        if (h >= far) return orig
        val o = ((thr - orig) / k).coerceIn(-far, far)
        if (h >= o + round) return orig
        val m = max(round - abs(o - h), 0f) / round
        return max(orig, thr - (min(o, h) - m * m * round * 0.25f) * k)
    }

    /**
     * La testa adattata dentro la sagoma della foto: dove la supera (la cima, i lati) si stringe, invece di essere tagliata
     * in piano. Non si allarga mai: i capelli li fa il motore. Se in alto la foto finisce prima della testa, la cima resta com'è.
     */
    fun inside(fit: Fit, view: ShapeGuide.View, mask: FloatArray, inPhoto: ((Float, Float) -> Boolean)?, zEyes: Float): Fit {
        val V = fit.v.copyOf(); val nv = V.size / 3; val size = view.size
        val hl = view.hx * view.hx + view.hy * view.hy
        fun on(u: Int, v: Int) = u in 0 until size && v in 0 until size && mask[v * size + u] > 0.5f
        fun photo(u: Float, v: Float) = inPhoto?.invoke(u, v) ?: true
        // la cima
        val up = (0 until nv).filter { V[it * 3 + 2] > zEyes }
        if (up.size < 20) return fit
        val zt = up.maxOf { V[it * 3 + 2] }
        val us = up.map { view.u(V[it * 3], V[it * 3 + 1]) }; val uc = (us.min() + us.max()) / 2; val hw = (us.max() - us.min()) / 2
        var top = view.v(zEyes).toInt(); var cut = false
        for (u in (uc - hw * 0.4f).toInt()..(uc + hw * 0.4f).toInt()) {
            var v = view.v(zEyes).toInt(); if (!on(u, v)) continue
            while (on(u, v - 1)) v--
            if (!photo(u.toFloat(), v - 1f)) cut = true
            top = min(top, v)
        }
        val zTop = (top - view.bv) / view.av
        val sz = if (cut || zTop <= zEyes) 1f else ((zTop - zEyes) / (zt - zEyes)).coerceIn(0.6f, 1f)
        if (sz < 1f) for (v in up) V[v * 3 + 2] = zEyes + (V[v * 3 + 2] - zEyes) * sz
        // i lati, riga per riga: quanto sporge dalla sagoma a sinistra e a destra del centro
        val v0 = (0 until nv).minOf { view.v(V[it * 3 + 2]) }; val v1 = (0 until nv).maxOf { view.v(V[it * 3 + 2]) }
        val rows = (v1 - v0).toInt() / 2 + 2
        val ext = Array(2) { FloatArray(rows) }
        fun row(v: Int) = ((view.v(V[v * 3 + 2]) - v0) / 2f).toInt().coerceIn(0, rows - 1)
        for (v in 0 until nv) { val e = view.u(V[v * 3], V[v * 3 + 1]) - uc; val q = row(v); if (e < 0) ext[0][q] = max(ext[0][q], -e) else ext[1][q] = max(ext[1][q], e) }
        val f = Array(2) { sd -> FloatArray(rows) { q ->
            val vv = (v0 + q * 2f).toInt(); val e = ext[sd][q]; val dir = if (sd == 0) -1 else 1
            if (e < 2f || !on(uc.toInt(), vv)) 1f else {
                var u = uc.toInt(); while (on(u + dir, vv) && abs(u - uc) < e) u += dir
                if (!photo(u + dir.toFloat(), vv.toFloat())) 1f else (abs(u - uc) / e).coerceIn(0.55f, 1f)
            }
        } }
        val rad = max(1, rows / 14)
        for (sd in 0..1) {
            val lo = FloatArray(rows) { q -> var m = 1f; for (w in max(0, q - rad / 2)..min(rows - 1, q + rad / 2)) m = min(m, f[sd][w]); m }
            for (q in 0 until rows) { var t = 0f; var c = 0; for (w in max(0, q - rad)..min(rows - 1, q + rad)) { t += lo[w]; c++ }; f[sd][q] = t / c }
        }
        for (v in 0 until nv) {
            val e = view.u(V[v * 3], V[v * 3 + 1]) - uc; val dh = e * (f[if (e < 0) 0 else 1][row(v)] - 1f) / view.au
            V[v * 3] += dh * view.hx / hl; V[v * 3 + 1] += dh * view.hy / hl
        }
        return Fit(V, fit.tri, fit.weights, fit.names, fit.err, fit.height, fit.mirrored, fit.pose, fit.denseErr, fit.densePoints)
    }

    /** Sotto questa quota di profondità la testa del motore è una maschera e la nuca la dà tutta la testa adattata. */
    const val DEEP_ENOUGH = 0.75f

    /**
     * Quanto è profonda la testa del motore rispetto a quella adattata (mediana sulla nuca, dalla punta del naso): circa 1 =
     * uguale, 0,3 = una maschera. Dal viso visto di fronte la profondità vera non si sa: se il motore ha fatto una testa tonda,
     * anche se un po' meno profonda, è buona la sua, e quella adattata si schiaccia su di lei ([flatten]) e chiude solo i buchi.
     */
    fun depthRatio(fit: Fit, view: ShapeGuide.View, back: FloatArray, size: Int): Float {
        val len = sqrt(view.dx * view.dx + view.dy * view.dy); val dx = view.dx / len; val dy = view.dy / len
        val V = fit.v; val T = fit.tri; val nv = V.size / 3
        val ax = fit.pose?.R?.let { floatArrayOf(it[2], it[5], it[8]) } ?: floatArrayOf(0f, 0f, 1f)
        val nose = (0 until nv).maxOf { V[it * 3] * dx + V[it * 3 + 1] * dy }
        val base = (0 until nv).minOf { V[it * 3] * ax[0] + V[it * 3 + 1] * ax[1] + V[it * 3 + 2] * ax[2] }
        // la nuca: il punto più dietro in ogni quadretto della foto, senza i bordi (lì la testa gira e la profondità non dice niente)
        val q = max(2, size / 96); val m = size / q + 1; val far = FloatArray(m * m) { Float.NaN }
        var u0 = Float.MAX_VALUE; var u1 = -Float.MAX_VALUE
        val up = BooleanArray(nv) { V[it * 3] * ax[0] + V[it * 3 + 1] * ax[1] + V[it * 3 + 2] * ax[2] > base + fit.height * 0.35f }
        for (v in 0 until nv) if (up[v]) { val u = view.u(V[v * 3], V[v * 3 + 1]); u0 = min(u0, u); u1 = max(u1, u) }
        for (f in 0 until T.size / 3) {
            val a = T[f * 3]; val b = T[f * 3 + 1]; val c = T[f * 3 + 2]; if (!up[a] || !up[b] || !up[c]) continue
            val x = (V[a * 3] + V[b * 3] + V[c * 3]) / 3; val y = (V[a * 3 + 1] + V[b * 3 + 1] + V[c * 3 + 1]) / 3; val z = (V[a * 3 + 2] + V[b * 3 + 2] + V[c * 3 + 2]) / 3
            val u = view.u(x, y); if (abs(u - (u0 + u1) / 2) > (u1 - u0) * 0.35f) continue
            val i = u.toInt() / q; val j = view.v(z).toInt() / q; if (u < 0f || i !in 0 until m || j !in 0 until m) continue
            val d = x * dx + y * dy
            if (far[j * m + i].isNaN() || d < far[j * m + i]) far[j * m + i] = d
        }
        val l = ArrayList<Float>()
        for (j in 0 until m) for (i in 0 until m) {
            val d = nose - far[j * m + i]; if (d.isNaN() || d < fit.height * 0.2f) continue
            val e = back[(j * q + q / 2).coerceAtMost(size - 1) * size + (i * q + q / 2).coerceAtMost(size - 1)]
            if (!e.isNaN()) l.add((nose - e) / d)
        }
        if (l.size < 12) return 0f
        l.sort(); return l[l.size / 2]
    }

    /** La testa adattata con la profondità moltiplicata per [k], ferma sulla punta del naso. */
    fun flatten(fit: Fit, view: ShapeGuide.View, k: Float): Fit {
        val len = sqrt(view.dx * view.dx + view.dy * view.dy); val dx = view.dx / len; val dy = view.dy / len
        val V = fit.v.copyOf(); val nv = V.size / 3
        val nose = (0 until nv).maxOf { V[it * 3] * dx + V[it * 3 + 1] * dy }
        for (v in 0 until nv) { val m = (nose - (V[v * 3] * dx + V[v * 3 + 1] * dy)) * (1f - k); V[v * 3] += m * dx; V[v * 3 + 1] += m * dy }
        return Fit(V, fit.tri, fit.weights, fit.names, fit.err, fit.height, fit.mirrored, fit.pose, fit.denseErr, fit.densePoints)
    }

    /**
     * Prepara la fusione. [field] è il volume com'è adesso: da lì il davanti, che non si supera.
     * [inPhoto] (u, v dell'immagine preparata) = dentro la foto vera: fuori, dove il bordo taglia la testa, decide la testa adattata.
     */
    fun guide(fit0: Fit, view: ShapeGuide.View, field: FloatArray, n: Int, r: Float, k: Float, thr: Float,
              mask: FloatArray? = null,
              /** di quanto stare sotto la superficie (frazione dell'altezza): riempie solo l'interno, i capelli del motore restano */
              inset: Float = 0f, inPhoto: ((Float, Float) -> Boolean)? = null): Guide {
        val len = sqrt(view.dx * view.dx + view.dy * view.dy)
        val dx = view.dx / len; val dy = view.dy / len
        val ras = ShapeGuide.Raster(view.size, 1); val N = ras.n
        var (front, back) = ShapeGuide.surfaces(field, n, thr, r, view, ras)
        val deep = depthRatio(fit0, view, back, N)
        val fit = if (deep in DEEP_ENOUGH..1f) flatten(fit0, view, deep) else fit0
        val V = fit.v; val cell = 2f * r / (n - 1); val nv = V.size / 3
        val ax = fit.pose?.R?.let { floatArrayOf(it[2], it[5], it[8]) } ?: floatArrayOf(0f, 0f, 1f)
        val al = FloatArray(nv) { V[it * 3] * ax[0] + V[it * 3 + 1] * ax[1] + V[it * 3 + 2] * ax[2] }
        val dp = FloatArray(nv) { V[it * 3] * dx + V[it * 3 + 1] * dy }
        val dMin = dp.min(); val dMax = dp.max()
        // il collo del modello è tagliato in obliquo: conta il punto più alto del taglio, così la sezione è sempre piena
        val base = al.min(); val aLow = base + fit.height * 0.1f; val aNape = base + fit.height * 0.24f
        // si scende lungo il collo finché la schiena del motore non sta dietro di lui: da lì in giù non serve più
        val ring = (0 until nv).filter { abs(al[it] - aLow) < fit.height * 0.03f }
        var lowMax = 0f
        if (ring.size >= 6) {
            val z0 = ring.map { V[it * 3 + 2] }.average().toFloat(); val d0 = ring.minOf { dp[it] }
            val us = ring.map { view.u(V[it * 3], V[it * 3 + 1]) }; val u0 = us.min(); val u1 = us.max()
            while (lowMax < fit.height * 0.6f) {
                val v = view.v(z0 - lowMax * ax[2]).toInt(); if (v !in 0 until N) break
                val row = ((u0 * 3 + u1) / 4).toInt()..((u0 + u1 * 3) / 4).toInt()
                val b = row.filter { it in 0 until N }.map { back[v * N + it] }.filter { !it.isNaN() }.sorted()
                if (b.size < 3 || b[b.size / 2] <= d0 + (aNape - aLow + lowMax) / NECK_SLOPE) break
                lowMax += cell
            }
        }
        // dentro la sagoma il motore può mancare di qualche pixel: vale il davanti più vicino, poi si liscia (se no resta un pettine)
        if (mask != null) repeat(8) {
            val o = front.copyOf()
            for (j in 1 until N - 1) for (i in 1 until N - 1) { val q = j * N + i
                if (front[q].isNaN() && mask[q] > 0.5f) { var m = Float.NaN; for (w in intArrayOf(q - 1, q + 1, q - N, q + N)) if (!front[w].isNaN() && (m.isNaN() || front[w] < m)) m = front[w]; o[q] = m } }
            front = o
        }
        front = ShapeGuide.blur(front, N, 2)
        return Guide(Grid(Sdf(fit, fit.height * 0.08f)), view, dx, dy, k, thr, mask, inPhoto, ras, front, (dMin + dMax) / 2f,
            ax, aNape, aLow, lowMax, 3f * cell, deep, inset * fit.height)
    }

    /**
     * Calotta: se il bordo alto della foto taglia la testa (capelli, fronte), il motore chiude in piano, come segata. Qui la
     * sezione al taglio, capelli compresi, sale e si stringe con il profilo della testa adattata, più lo spessore dei capelli.
     */
    class Crown(private val n: Int, private val r: Float, private val k: Float, private val thr: Float, val zCut: Float, private val zTop: Float,
                private val cx: Float, private val cy: Float, private val profile: FloatArray, private val sec: FloatArray, private val far: Float) {
        private val cell = 2f * r / (n - 1)
        val lo = zCut; val hi = zTop + far
        fun dist(x: Float, y: Float, z: Float): Float {
            if (z < zCut - cell || z > hi) return far
            val t = ((z - zCut) / (zTop - zCut)).coerceIn(0f, 1f) * (profile.size - 1); val i = min(t.toInt(), profile.size - 2)
            val q = profile[i] + (profile[i + 1] - profile[i]) * (t - i)
            if (q < 0.06f) return far
            val px = (cx + (x - cx) / q + r) / cell; val py = (cy + (y - cy) / q + r) / cell
            if (px < 0f || py < 0f || px > n - 1f || py > n - 1f) return far
            return min(far, max(ShapeGuide.bilinear(sec, n, px, py) * q, z - zTop))
        }
        // continua la superficie che c'è già: niente raccordo, che farebbe un gradino sul taglio
        fun value(x: Float, y: Float, z: Float, orig: Float): Float { val h = dist(x, y, z); return if (h >= far) orig else max(orig, thr - h * k) }
    }

    /** La calotta di questa testa ([g] già fusa in [field]), o null se la foto non la taglia in alto. [zEyes] = quota degli occhi: più in basso il taglio non è una calotta. */
    fun crown(fit: Fit, g: Guide, view: ShapeGuide.View, field: FloatArray, n: Int, r: Float, k: Float, thr: Float, mask: FloatArray,
              inPhoto: (Float, Float) -> Boolean, zEyes: Float): Crown? {
        val V = fit.v; val nv = V.size / 3; val cell = 2f * r / (n - 1)
        val zt = (0 until nv).maxOf { V[it * 3 + 2] }
        val top = (0 until nv).filter { V[it * 3 + 2] > zEyes }
        if (top.size < 20) return null
        val uc = top.map { view.u(V[it * 3], V[it * 3 + 1]) }.average().toFloat()
        // si sale dagli occhi: dove finisce la foto il soggetto deve esserci ancora
        var v = view.v(zEyes); val stop = view.v(zt); var last = v
        if (!inPhoto(uc, v)) return null
        while (v > stop && inPhoto(uc, v)) { last = v; v -= 0.5f }
        if (v <= stop) return null
        val ui = uc.toInt(); val vi = last.toInt() + 1
        if (ui !in 0 until view.size || vi !in 0 until view.size || mask[vi * view.size + ui] <= 0.5f) return null
        val kc = (((last - view.bv) / view.av + r) / cell).toInt() - 4   // sotto lo spigolo del taglio, già arrotondato
        if (kc !in 1 until n - 4) return null
        val zc = -r + kc * cell
        if (zt - zc < 4 * cell) return null
        fun area(z: Float): Pair<Int, FloatArray> {
            var c = 0; var sx = 0.0; var sy = 0.0
            for (j in 0 until n) for (i in 0 until n) if (g.grid.at(-r + i * cell, -r + j * cell, z) < 0f) { c++; sx += i; sy += j }
            return c to floatArrayOf((-r + sx / max(1, c) * cell).toFloat(), (-r + sy / max(1, c) * cell).toFloat())
        }
        val (a0, c0) = area(zc); if (a0 < 50) return null
        val r0 = sqrt(a0 / Math.PI.toFloat()) * cell
        // la sezione: le celle piene collegate alla testa, fino a poco oltre (braccia e altre persone restano fuori)
        val on = BooleanArray(n * n); val st = ArrayDeque<Int>()
        fun ok(i: Int, j: Int) = (0..2).any { field[i + n * (j + n * (kc + it))] > thr } && g.grid.sdf.at(-r + i * cell, -r + j * cell, zc).let { d ->
            d < g.grid.sdf.reach || kotlin.math.hypot(-r + i * cell - c0[0], -r + j * cell - c0[1]) < r0 * 1.7f }
        for (j in 1 until n - 1) for (i in 1 until n - 1) if (!on[j * n + i] && g.grid.at(-r + i * cell, -r + j * cell, zc) < 0f && ok(i, j)) { on[j * n + i] = true; st.add(j * n + i) }
        while (st.isNotEmpty()) { val q = st.removeLast(); val i = q % n; val j = q / n
            for ((a, b) in arrayOf(i - 1 to j, i + 1 to j, i to j - 1, i to j + 1)) if (a in 1 until n - 1 && b in 1 until n - 1 && !on[b * n + a] && ok(a, b)) { on[b * n + a] = true; st.add(b * n + a) } }
        val cnt = on.count { it }; if (cnt < a0 / 3) return null
        val far = g.grid.sdf.reach
        val din = ShapeGuide.insideDistance(on, n); val dout = ShapeGuide.insideDistance(BooleanArray(n * n) { !on[it] }, n)
        val sec = ShapeGuide.blur(FloatArray(n * n) { (if (on[it]) 0.5f - din[it] else dout[it] - 0.5f) * cell }, n, 2)
        var sx = 0.0; var sy = 0.0; for (q in on.indices) if (on[q]) { sx += q % n; sy += q / n }
        val hair = (sqrt(cnt / Math.PI.toFloat()) * cell - r0).coerceIn(0f, r0 * 0.4f)
        val prof = FloatArray(33) { i -> sqrt(area(zc + (zt - zc) * i / 32f).first.toFloat() / a0) }
        prof[32] = 0f
        // il cranio spesso finisce appena sopra il taglio: con i capelli la cima è comunque una cupola, non un coperchio
        return Crown(n, r, k, thr, zc, max(zt + hair, zc + 0.45f * sqrt(cnt / Math.PI.toFloat()) * cell), (-r + sx / cnt * cell).toFloat(), (-r + sy / cnt * cell).toFloat(), prof, sec, far)
    }

    /** Scrive la calotta nel volume (sul posto). Torna le celle aggiunte. */
    fun apply(field: FloatArray, n: Int, r: Float, c: Crown, thr: Float): Int {
        val cell = 2f * r / (n - 1); var added = 0
        for (kk in ((c.lo + r) / cell).toInt().coerceAtLeast(0)..((c.hi + r) / cell + 1).toInt().coerceAtMost(n - 1)) for (j in 0 until n) for (i in 0 until n) {
            val q = i + n * (j + n * kk); val v = c.value(-r + i * cell, -r + j * cell, -r + kk * cell, field[q])
            if (v > thr && field[q] <= thr) added++
            field[q] = v
        }
        return added
    }

    /**
     * Quanta testa manca al motore (0..1): la parte della testa adattata, dal mento in su, che nel volume è vuota.
     * Se è poca la testa del motore è già intera e va lasciata stare, con i suoi capelli e il suo cappello.
     */
    fun missing(field: FloatArray, n: Int, r: Float, thr: Float, g: Guide): Float {
        val cell = 2f * r / (n - 1); var tot = 0; var gone = 0
        range(g, n, r) { i, j, kk ->
            val x = -r + i * cell; val y = -r + j * cell; val z = -r + kk * cell
            if ((i + j + kk) % 2 == 0 && g.along(x, y, z) > g.aNape && g.dist(x, y, z) < 0f) { tot++; if (field[i + n * (j + n * kk)] <= thr) gone++ }
        }
        return if (tot < 50) 0f else gone.toFloat() / tot
    }

    /** Celle del volume attorno alla testa adattata. */
    private inline fun range(g: Guide, n: Int, r: Float, f: (Int, Int, Int) -> Unit) {
        val cell = 2f * r / (n - 1)
        val a = IntArray(3) { ((g.grid.lo[it] + r) / cell).toInt().coerceIn(0, n - 1) }
        val b = IntArray(3) { ((g.grid.hi[it] + r) / cell + 1).toInt().coerceIn(0, n - 1) }
        a[2] = 0   // il collo prosegue sotto il modello finché non sparisce nella schiena
        for (kk in a[2]..b[2]) for (j in a[1]..b[1]) for (i in a[0]..b[0]) f(i, j, kk)
    }

    /** Scrive la testa nel volume (sul posto). Torna le celle aggiunte. */
    fun apply(field: FloatArray, n: Int, r: Float, g: Guide, thr: Float): Int {
        val cell = 2f * r / (n - 1); var added = 0
        range(g, n, r) { i, j, kk ->
            val q = i + n * (j + n * kk)
            val v = g.value(-r + i * cell, -r + j * cell, -r + kk * cell, field[q])
            if (v > thr && field[q] <= thr) added++
            field[q] = v
        }
        return added
    }
}
