package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * «Scalpello»: il passaggio che va dallo sbozzo alla superficie rifinita.
 *
 * 1. [fieldNormals]: le normali vere, chieste al modello (gradiente del campo dentro/fuori) e non ricavate dai
 *    triangoli, che dopo la griglia sono sempre un po' smussati.
 * 2. [sharpen]: come il Dual Contouring. Ogni vertice va nel punto che sta meglio su TUTTI i piani tangenti suoi e
 *    dei vicini (minimi quadrati, «QEF»). Su una faccia piana i piani coincidono e il vertice non si muove; su uno
 *    spigolo i piani si incrociano e il vertice va sullo spigolo vivo; su un angolo va sull'angolo. Il modello
 *    neurale da solo arrotonda gli spigoli: qui si ricostruiscono estendendo le facce finché si incontrano.
 * 3. [shadeDetail]: il dettaglio dalla foto. Si stima la luce della foto (armoniche sferiche del primo ordine)
 *    sulle normali attuali; dove la foto è più chiara o più scura di come sarebbe la superficie con quella luce,
 *    la superficie lì è inclinata diversamente. Si correggono le normali (solo la parte «fine» della differenza:
 *    quella lenta è colore del materiale, non forma) e si spostano i vertici finché i triangoli seguono le normali
 *    corrette. Pieghe, incisioni e lineamenti che il motore non ha visto tornano dalla foto vera.
 *
 * Tutte le coordinate della mesh sono in celle di griglia; [toWorld] le porta nelle coordinate del modello.
 */
object Sculpt {

    class Adjacency(val vStart: IntArray, val vNb: IntArray, val fStart: IntArray, val vFace: IntArray)

    /** Vicini (unici) e triangoli di ogni vertice, in forma compatta. */
    fun adjacency(m: Mesh): Adjacency {
        val nv = m.vCount; val nt = m.tCount
        val fCnt = IntArray(nv + 1)
        for (t in m.idx) fCnt[t + 1]++
        for (i in 1..nv) fCnt[i] += fCnt[i - 1]
        val vFace = IntArray(fCnt[nv]); val fill = fCnt.copyOf()
        for (t in 0 until nt) for (e in 0..2) { val v = m.idx[t * 3 + e]; vFace[fill[v]++] = t }
        // vicini: dai triangoli del vertice, senza doppioni
        val nbStart = IntArray(nv + 1)
        val tmp = IntArray(64)
        val nbList = IntList(nt * 6)
        for (v in 0 until nv) {
            var c = 0
            for (q in fCnt[v] until fCnt[v + 1]) {
                val t = vFace[q]
                for (e in 0..2) {
                    val u = m.idx[t * 3 + e]
                    if (u == v) continue
                    var dup = false
                    for (z in 0 until c) if (tmp[z] == u) { dup = true; break }
                    if (!dup && c < tmp.size) tmp[c++] = u
                }
            }
            for (z in 0 until c) nbList.add(tmp[z])
            nbStart[v + 1] = nbStart[v] + c
        }
        return Adjacency(nbStart, nbList.toArray(), fCnt, vFace)
    }

    /**
     * Normali (verso fuori, unitarie) dal gradiente del campo: 4 interrogazioni per vertice (differenze su un
     * tetraedro). field restituisce valori positivi dentro, quindi fuori = −gradiente. Dove il campo è piatto
     * (gradiente nullo) si tiene la normale dei triangoli.
     */
    fun fieldNormals(m: Mesh, toWorld: (Float) -> Float, cell: Float, field: (FloatArray) -> FloatArray,
                     gradMag: FloatArray? = null, progress: (Float) -> Unit = {}): FloatArray {
        val nv = m.vCount
        val out = m.normals()
        val dirs = floatArrayOf(1f, 1f, 1f, 1f, -1f, -1f, -1f, 1f, -1f, -1f, -1f, 1f)
        val h = 0.3f * cell / sqrt(3f)  // passo corto: vicino a uno spigolo non si mescolano le due facce
        val batch = 40000
        var v0 = 0
        while (v0 < nv) {
            val v1 = min(nv, v0 + batch)
            val pts = FloatArray((v1 - v0) * 12)
            for (v in v0 until v1) for (d in 0..3) for (a in 0..2)
                pts[((v - v0) * 4 + d) * 3 + a] = toWorld(m.pos[v * 3 + a]) + h * dirs[d * 3 + a]
            val f = field(pts)
            for (v in v0 until v1) {
                var gx = 0f; var gy = 0f; var gz = 0f
                for (d in 0..3) { val s = f[(v - v0) * 4 + d]; gx += s * dirs[d * 3]; gy += s * dirs[d * 3 + 1]; gz += s * dirs[d * 3 + 2] }
                val l = sqrt(gx * gx + gy * gy + gz * gz)
                // |gradiente| in unità del campo per unità del modello (le 4 differenze sommate valgono 4·h·g)
                gradMag?.set(v, l / (4f * h))
                if (l > 1e-9f && l.isFinite()) {
                    val nx = -gx / l; val ny = -gy / l; val nz = -gz / l
                    // il gradiente può sbagliare verso in parti sottilissime: se contraddice i triangoli si tiene quella
                    if (nx * out[v * 3] + ny * out[v * 3 + 1] + nz * out[v * 3 + 2] > -0.2f) {
                        out[v * 3] = nx; out[v * 3 + 1] = ny; out[v * 3 + 2] = nz
                    }
                }
            }
            progress(v1.toFloat() / nv)
            v0 = v1
        }
        return out
    }

    /**
     * Spigoli vivi (QEF per vertice sui piani tangenti suoi e dei vicini). maxMove = spostamento massimo in celle.
     * Ritorna quanti vertici sono finiti su uno spigolo o un angolo.
     */
    fun sharpen(m: Mesh, nor: FloatArray, adj: Adjacency, fixed: BooleanArray, maxMove: Float = 0.9f,
                check: ((FloatArray) -> FloatArray)? = null, toWorld: ((Float) -> Float)? = null, cell: Float = 1f,
                gradMag: FloatArray? = null, limit: Float = 0.3f): Int {
        val nv = m.vCount
        val np = FloatArray(m.pos.size)
        var features = 0
        for (v in 0 until nv) {
            val px = m.pos[v * 3]; val py = m.pos[v * 3 + 1]; val pz = m.pos[v * 3 + 2]
            if (fixed[v]) { np[v * 3] = px; np[v * 3 + 1] = py; np[v * 3 + 2] = pz; continue }
            val nvx = nor[v * 3]; val nvy = nor[v * 3 + 1]; val nvz = nor[v * 3 + 2]
            // A = Σ w n nᵀ, b = Σ w n (n·p), in coordinate relative al vertice (numeri piccoli, niente errori)
            var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a11 = 0.0; var a12 = 0.0; var a22 = 0.0
            var b0 = 0.0; var b1 = 0.0; var b2 = 0.0
            var wsum = 0.0
            var minDot = 1f
            fun plane(qx: Float, qy: Float, qz: Float, nx: Float, ny: Float, nz: Float, w: Double) {
                val d = (nx * qx + ny * qy + nz * qz).toDouble()
                a00 += w * nx * nx; a01 += w * nx * ny; a02 += w * nx * nz
                a11 += w * ny * ny; a12 += w * ny * nz; a22 += w * nz * nz
                b0 += w * nx * d; b1 += w * ny * d; b2 += w * nz * d
                wsum += w
            }
            plane(0f, 0f, 0f, nvx, nvy, nvz, 2.0)
            for (q in adj.vStart[v] until adj.vStart[v + 1]) {
                val u = adj.vNb[q]
                val nx = nor[u * 3]; val ny = nor[u * 3 + 1]; val nz = nor[u * 3 + 2]
                val dot = nx * nvx + ny * nvy + nz * nvz
                if (dot < -0.2f) continue  // dall'altra parte di una parete sottile: non è lo stesso lato
                minDot = min(minDot, dot)
                plane(m.pos[u * 3] - px, m.pos[u * 3 + 1] - py, m.pos[u * 3 + 2] - pz, nx, ny, nz, 1.0)
            }
            // regolarizzazione verso la posizione attuale: lungo le direzioni libere (in piano) il vertice resta lì
            val lam = 0.04 * wsum
            a00 += lam; a11 += lam; a22 += lam
            val x = solve3(a00, a01, a02, a11, a12, a22, b0, b1, b2)
            var dx = x[0].toFloat(); var dy = x[1].toFloat(); var dz = x[2].toFloat()
            val l = sqrt(dx * dx + dy * dy + dz * dz)
            if (!l.isFinite()) { dx = 0f; dy = 0f; dz = 0f } else if (l > maxMove) { val s = maxMove / l; dx *= s; dy *= s; dz *= s }
            np[v * 3] = px + dx; np[v * 3 + 1] = py + dy; np[v * 3 + 2] = pz + dz
            if (minDot < 0.85f) features++
        }
        // controllo col modello: un vertice non deve finire lontano dalla superficie vera (più di limit celle).
        // Sui modelli che arrotondano gli spigoli serve un po' di margine fuori; oltre è un errore delle normali.
        if (check != null && toWorld != null && gradMag != null) {
            val batch = 60000
            var v0 = 0
            while (v0 < nv) {
                val v1 = min(nv, v0 + batch)
                val pts = FloatArray((v1 - v0) * 3) { toWorld(np[v0 * 3 + it]) }
                val f = check(pts)
                for (v in v0 until v1) {
                    val g = gradMag[v]
                    if (!(g > 1e-9f)) continue
                    val d = abs(f[v - v0]) / g / cell  // distanza stimata dalla superficie, in celle
                    if (!d.isFinite() || d <= limit) continue
                    val k = limit / d
                    for (a in 0..2) np[v * 3 + a] = m.pos[v * 3 + a] + k * (np[v * 3 + a] - m.pos[v * 3 + a])
                }
                v0 = v1
            }
        }
        System.arraycopy(np, 0, m.pos, 0, np.size)
        return features
    }

    /** Sistema 3×3 simmetrico (definito positivo grazie alla regolarizzazione), regola di Cramer in doppia precisione. */
    private fun solve3(a00: Double, a01: Double, a02: Double, a11: Double, a12: Double, a22: Double,
                       b0: Double, b1: Double, b2: Double): DoubleArray {
        val c00 = a11 * a22 - a12 * a12
        val c01 = a02 * a12 - a01 * a22
        val c02 = a01 * a12 - a02 * a11
        val det = a00 * c00 + a01 * c01 + a02 * c02
        if (abs(det) < 1e-14) return doubleArrayOf(0.0, 0.0, 0.0)
        val c11 = a00 * a22 - a02 * a02
        val c12 = a01 * a02 - a00 * a12
        val c22 = a00 * a11 - a01 * a01
        return doubleArrayOf(
            (c00 * b0 + c01 * b1 + c02 * b2) / det,
            (c01 * b0 + c11 * b1 + c12 * b2) / det,
            (c02 * b0 + c12 * b1 + c22 * b2) / det,
        )
    }

    /** Esito del dettaglio dalla foto, per il rapporto di prova. */
    class ShadeReport(val used: Boolean, val vertices: Int, val lightStrength: Float, val note: String)

    /**
     * Dettaglio dalla foto (shape-from-shading leggero). lum = luminosità 0..1 della foto principale per vertice,
     * vis = quanto il vertice è visto bene da quella foto (0..1). strength 0..1. maxDisp = spostamento massimo in
     * celle rispetto alla superficie di partenza (il dettaglio aggiunge rilievo, non cambia la forma).
     */
    fun shadeDetail(m: Mesh, nor: FloatArray, adj: Adjacency, fixed: BooleanArray,
                    lum: FloatArray, vis: FloatArray, strength: Float, maxDisp: Float = 0.6f,
                    iterations: Int = 40): ShadeReport {
        val nv = m.vCount
        val use = BooleanArray(nv) { vis[it] > 0.25f && !fixed[it] && lum[it].isFinite() }
        val cnt = use.count { it }
        if (cnt < 500) return ShadeReport(false, cnt, 0f, "poche parti visibili nella foto")

        // 1. luce della foto: I ≈ c0 + c·n (albedo media inclusa), due passi pesati per ignorare i punti strani
        val c = DoubleArray(4)
        val wRob = FloatArray(nv) { if (use[it]) vis[it] else 0f }
        repeat(3) { pass ->
            val A = Array(4) { DoubleArray(4) }; val b = DoubleArray(4)
            for (v in 0 until nv) {
                val w = wRob[v].toDouble(); if (w <= 0.0) continue
                val f = doubleArrayOf(1.0, nor[v * 3].toDouble(), nor[v * 3 + 1].toDouble(), nor[v * 3 + 2].toDouble())
                for (i in 0..3) { b[i] += w * f[i] * lum[v]; for (j in 0..3) A[i][j] += w * f[i] * f[j] }
            }
            for (i in 0..3) A[i][i] += 1e-6
            val sol = solve4(A, b) ?: return ShadeReport(false, cnt, 0f, "luce non stimabile")
            System.arraycopy(sol, 0, c, 0, 4)
            if (pass < 2) {
                // Huber: i punti molto lontani dalla previsione (riflessi, scritte) pesano meno
                var mad = 0.0; var k = 0
                for (v in 0 until nv) if (use[v]) { mad += abs(lum[v] - pred(c, nor, v)); k++ }
                val s = max(mad / max(k, 1) * 1.5, 0.01)
                for (v in 0 until nv) if (use[v]) {
                    val r = abs(lum[v] - pred(c, nor, v))
                    wRob[v] = vis[v] * (if (r <= s) 1f else (s / r).toFloat())
                }
            }
        }
        val lx = c[1].toFloat(); val ly = c[2].toFloat(); val lz = c[3].toFloat()
        val lLen = sqrt(lx * lx + ly * ly + lz * lz)
        // foto con luce del tutto piatta: le ombre non dicono niente sulla forma
        if (lLen < 0.04f) return ShadeReport(false, cnt, lLen, "luce della foto troppo piatta")

        // 2. differenza fra foto e superficie illuminata, poi solo la parte fine (la parte lenta è colore)
        val res = FloatArray(nv) { v -> if (use[v]) lum[v] - pred(c, nor, v).toFloat() else 0f }
        val low = smoothOnVisible(res, use, adj, 40)
        val hp = FloatArray(nv) { v -> if (use[v]) res[v] - low[v] else 0f }
        // salti netti di colore (bordi di disegni, scritte) non sono forma: si attenuano le differenze enormi
        var spread = 0.0; for (v in 0 until nv) if (use[v]) spread += abs(hp[v]); spread /= cnt
        val cap = (spread * 3).toFloat().coerceAtLeast(1e-3f)

        // 3. normali corrette: dI/dn = c, si inclina la normale lungo la parte di c tangente alla superficie
        val tn = FloatArray(nv * 3)
        for (v in 0 until nv) {
            val nx = nor[v * 3]; val ny = nor[v * 3 + 1]; val nz = nor[v * 3 + 2]
            var ox = nx; var oy = ny; var oz = nz
            if (use[v]) {
                val d = lx * nx + ly * ny + lz * nz
                val tx = lx - d * nx; val ty = ly - d * ny; val tz = lz - d * nz
                val t2 = tx * tx + ty * ty + tz * tz
                if (t2 > 1e-4f * lLen * lLen) {
                    val r = hp[v].coerceIn(-cap, cap)
                    var k = strength * vis[v] * r / (t2 + 0.05f * lLen * lLen)
                    k = k.coerceIn(-0.45f, 0.45f)
                    ox += k * tx; oy += k * ty; oz += k * tz
                }
            }
            val l = sqrt(ox * ox + oy * oy + oz * oz)
            tn[v * 3] = ox / l; tn[v * 3 + 1] = oy / l; tn[v * 3 + 2] = oz / l
        }
        // un filo di levigatura sulle normali corrette: niente puntinato da rumore della foto
        val tnS = smoothNormals(tn, use, adj, 1)

        // 4. i vertici seguono le normali: aggiornamento per triangoli (Sun et al.), solo lungo la normale di partenza
        val nt = m.tCount
        val start = m.pos.copyOf()
        val ft = FloatArray(nt * 3)
        for (t in 0 until nt) {
            var x = 0f; var y = 0f; var z = 0f; var any = false
            for (e in 0..2) { val v = m.idx[t * 3 + e]; x += tnS[v * 3]; y += tnS[v * 3 + 1]; z += tnS[v * 3 + 2]; if (use[v]) any = true }
            if (!any) { ft[t * 3] = Float.NaN; continue }
            val l = sqrt(x * x + y * y + z * z)
            ft[t * 3] = x / l; ft[t * 3 + 1] = y / l; ft[t * 3 + 2] = z / l
        }
        val np = FloatArray(m.pos.size)
        repeat(iterations) {
            System.arraycopy(m.pos, 0, np, 0, np.size)
            for (v in 0 until nv) {
                if (!use[v]) continue
                var dx = 0f; var dy = 0f; var dz = 0f; var k = 0
                val px = m.pos[v * 3]; val py = m.pos[v * 3 + 1]; val pz = m.pos[v * 3 + 2]
                for (q in adj.fStart[v] until adj.fStart[v + 1]) {
                    val t = adj.vFace[q]
                    if (ft[t * 3].isNaN()) continue
                    val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val cc = m.idx[t * 3 + 2] * 3
                    val cx = (m.pos[a] + m.pos[b] + m.pos[cc]) / 3f - px
                    val cy = (m.pos[a + 1] + m.pos[b + 1] + m.pos[cc + 1]) / 3f - py
                    val cz = (m.pos[a + 2] + m.pos[b + 2] + m.pos[cc + 2]) / 3f - pz
                    val fx = ft[t * 3]; val fy = ft[t * 3 + 1]; val fz = ft[t * 3 + 2]
                    val s = fx * cx + fy * cy + fz * cz
                    dx += s * fx; dy += s * fy; dz += s * fz; k++
                }
                if (k == 0) continue
                dx /= k; dy /= k; dz /= k
                // solo lungo la normale di partenza: niente scivolamenti dei vertici sulla superficie
                val nx = nor[v * 3]; val ny = nor[v * 3 + 1]; val nz = nor[v * 3 + 2]
                val along = dx * nx + dy * ny + dz * nz
                var ex = np[v * 3] + along * nx - start[v * 3]
                var ey = np[v * 3 + 1] + along * ny - start[v * 3 + 1]
                var ez = np[v * 3 + 2] + along * nz - start[v * 3 + 2]
                val l = sqrt(ex * ex + ey * ey + ez * ez)
                if (l > maxDisp) { val sc = maxDisp / l; ex *= sc; ey *= sc; ez *= sc }
                np[v * 3] = start[v * 3] + ex; np[v * 3 + 1] = start[v * 3 + 1] + ey; np[v * 3 + 2] = start[v * 3 + 2] + ez
            }
            System.arraycopy(np, 0, m.pos, 0, np.size)
        }
        return ShadeReport(true, cnt, lLen, "")
    }

    private fun pred(c: DoubleArray, nor: FloatArray, v: Int) =
        c[0] + c[1] * nor[v * 3] + c[2] * nor[v * 3 + 1] + c[3] * nor[v * 3 + 2]

    private fun smoothOnVisible(a: FloatArray, use: BooleanArray, adj: Adjacency, iters: Int): FloatArray {
        var cur = a.copyOf(); val nxt = FloatArray(a.size)
        repeat(iters) {
            for (v in a.indices) {
                if (!use[v]) { nxt[v] = cur[v]; continue }
                var s = cur[v]; var k = 1
                for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; if (use[u]) { s += cur[u]; k++ } }
                nxt[v] = s / k
            }
            cur = nxt.copyOf()
        }
        return cur
    }

    private fun smoothNormals(n: FloatArray, use: BooleanArray, adj: Adjacency, iters: Int): FloatArray {
        var cur = n.copyOf()
        repeat(iters) {
            val nxt = cur.copyOf()
            for (v in use.indices) {
                if (!use[v]) continue
                var x = cur[v * 3] * 2; var y = cur[v * 3 + 1] * 2; var z = cur[v * 3 + 2] * 2
                for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; x += cur[u * 3]; y += cur[u * 3 + 1]; z += cur[u * 3 + 2] }
                val l = sqrt(x * x + y * y + z * z)
                if (l > 1e-9f) { nxt[v * 3] = x / l; nxt[v * 3 + 1] = y / l; nxt[v * 3 + 2] = z / l }
            }
            cur = nxt
        }
        return cur
    }

    /** Eliminazione di Gauss con pivot, 4×4. */
    private fun solve4(A: Array<DoubleArray>, b: DoubleArray): DoubleArray? {
        val n = 4
        val m = Array(n) { i -> DoubleArray(n + 1) { j -> if (j < n) A[i][j] else b[i] } }
        for (col in 0 until n) {
            var piv = col
            for (r in col + 1 until n) if (abs(m[r][col]) > abs(m[piv][col])) piv = r
            if (abs(m[piv][col]) < 1e-12) return null
            val t = m[col]; m[col] = m[piv]; m[piv] = t
            for (r in 0 until n) if (r != col) {
                val f = m[r][col] / m[col][col]
                for (j in col..n) m[r][j] -= f * m[col][j]
            }
        }
        return DoubleArray(n) { m[it][n] / m[it][it] }
    }
}
