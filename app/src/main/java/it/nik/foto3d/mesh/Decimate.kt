package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Semplificazione a quadriche (Garland & Heckbert, QEM): porta la mesh a un numero di triangoli scelto togliendo
 * prima quelli che non servono. Sulle parti piatte o poco curve i triangoli si fondono quasi senza errore; dove c'è
 * dettaglio (spigoli, lineamenti, pieghe) l'errore crescerebbe subito e lì i triangoli restano. È il «numero di
 * poligoni a scelta» di Meshy, al posto della griglia uniforme che spende lo stesso numero di triangoli ovunque.
 *
 * Garanzie: ogni fusione mantiene la mesh una superficie regolare (condizione del «link»: niente spigoli con tre
 * facce, niente facce doppie), non capovolge triangoli e non tocca i bordi aperti. Una mesh chiusa resta chiusa.
 * I colori dei vertici seguono il punto nuovo lungo lo spigolo.
 */
object Decimate {
    class Result(val mesh: Mesh, val trianglesIn: Int, val collapses: Int)

    fun run(m: Mesh, targetTris: Int, progress: (Float) -> Unit = {}): Result {
        val nt0 = m.tCount
        if (targetTris <= 0 || nt0 <= targetTris) return Result(m, nt0, 0)
        val nv = m.vCount
        val p = m.pos.copyOf()
        val col = m.col?.copyOf()
        val tri = m.idx.copyOf()
        val faceAlive = BooleanArray(nt0) { true }
        val vAlive = BooleanArray(nv) { true }
        val stamp = IntArray(nv)

        // ---- facce di ogni vertice (liste che crescono)
        val vfn = IntArray(nv)
        for (v in tri) vfn[v]++
        val vf = Array(nv) { IntArray(maxOf(vfn[it], 1)) }
        vfn.fill(0)
        for (t in 0 until nt0) for (k in 0..2) { val v = tri[t * 3 + k]; vf[v][vfn[v]++] = t }

        // ---- bordi aperti: i loro vertici non si toccano
        val boundary = BooleanArray(nv)
        if (true) {
            val count = HashMap<Long, Int>(nt0 * 2)
            for (t in 0 until nt0) for (e in 0..2) {
                val a = tri[t * 3 + e]; val b = tri[t * 3 + (e + 1) % 3]
                val key = minOf(a, b).toLong() shl 32 or maxOf(a, b).toLong()
                count[key] = (count[key] ?: 0) + 1
            }
            for ((key, c) in count) if (c != 2) { boundary[(key ushr 32).toInt()] = true; boundary[(key and 0xffffffffL).toInt()] = true }
        }

        // ---- quadriche: somma dei piani delle facce, pesati per area (10 numeri: matrice 4×4 simmetrica)
        val q = DoubleArray(nv * 10)
        for (t in 0 until nt0) {
            val a = tri[t * 3]; val b = tri[t * 3 + 1]; val c = tri[t * 3 + 2]
            val ux = (p[b * 3] - p[a * 3]).toDouble(); val uy = (p[b * 3 + 1] - p[a * 3 + 1]).toDouble(); val uz = (p[b * 3 + 2] - p[a * 3 + 2]).toDouble()
            val vx = (p[c * 3] - p[a * 3]).toDouble(); val vy = (p[c * 3 + 1] - p[a * 3 + 1]).toDouble(); val vz = (p[c * 3 + 2] - p[a * 3 + 2]).toDouble()
            var nx = uy * vz - uz * vy; var ny = uz * vx - ux * vz; var nz = ux * vy - uy * vx
            val l = sqrt(nx * nx + ny * ny + nz * nz)
            if (l <= 0.0) continue
            val w = l * 0.5   // area
            nx /= l; ny /= l; nz /= l
            val d = -(nx * p[a * 3] + ny * p[a * 3 + 1] + nz * p[a * 3 + 2])
            for (v in intArrayOf(a, b, c)) {
                val o = v * 10
                q[o] += w * nx * nx; q[o + 1] += w * nx * ny; q[o + 2] += w * nx * nz; q[o + 3] += w * nx * d
                q[o + 4] += w * ny * ny; q[o + 5] += w * ny * nz; q[o + 6] += w * ny * d
                q[o + 7] += w * nz * nz; q[o + 8] += w * nz * d; q[o + 9] += w * d * d
            }
        }

        val heap = EdgeHeap(nt0 * 2)
        val opt = DoubleArray(4)   // x, y, z, t lungo lo spigolo
        val o = DoubleArray(10)    // quadrica della coppia (riusata: niente allocazioni per spigolo)

        /** Punto migliore per fondere u e v, e il suo errore. */
        fun evaluate(u: Int, v: Int): Double {
            for (k in 0 until 10) o[k] = q[u * 10 + k] + q[v * 10 + k]
            fun err(x: Double, y: Double, z: Double) =
                o[0] * x * x + 2 * o[1] * x * y + 2 * o[2] * x * z + 2 * o[3] * x +
                    o[4] * y * y + 2 * o[5] * y * z + 2 * o[6] * y +
                    o[7] * z * z + 2 * o[8] * z + o[9]
            val ax = p[u * 3].toDouble(); val ay = p[u * 3 + 1].toDouble(); val az = p[u * 3 + 2].toDouble()
            val bx = p[v * 3].toDouble(); val by = p[v * 3 + 1].toDouble(); val bz = p[v * 3 + 2].toDouble()
            val ex = bx - ax; val ey = by - ay; val ez = bz - az
            val len2 = ex * ex + ey * ey + ez * ez
            // sistema 3×3: A x = -b
            val a00 = o[0]; val a01 = o[1]; val a02 = o[2]; val a11 = o[4]; val a12 = o[5]; val a22 = o[7]
            val c00 = a11 * a22 - a12 * a12; val c01 = a02 * a12 - a01 * a22; val c02 = a01 * a12 - a02 * a11
            val det = a00 * c00 + a01 * c01 + a02 * c02
            val scale = abs(a00) + abs(a11) + abs(a22)
            var best = Double.MAX_VALUE
            if (scale > 0 && abs(det) > 1e-9 * scale * scale * scale) {
                val c11 = a00 * a22 - a02 * a02; val c12 = a01 * a02 - a00 * a12; val c22 = a00 * a11 - a01 * a01
                val r0 = -o[3]; val r1 = -o[6]; val r2 = -o[8]
                val x = (c00 * r0 + c01 * r1 + c02 * r2) / det
                val y = (c01 * r0 + c11 * r1 + c12 * r2) / det
                val z = (c02 * r0 + c12 * r1 + c22 * r2) / det
                // il punto ottimo deve restare vicino allo spigolo, altrimenti è instabile
                val t = if (len2 > 0) ((x - ax) * ex + (y - ay) * ey + (z - az) * ez) / len2 else 0.5
                val tc = t.coerceIn(0.0, 1.0)
                val dx = x - (ax + ex * tc); val dy = y - (ay + ey * tc); val dz = z - (az + ez * tc)
                if (dx * dx + dy * dy + dz * dz <= 4 * len2) {
                    best = err(x, y, z); opt[0] = x; opt[1] = y; opt[2] = z; opt[3] = tc
                }
            }
            for (t in doubleArrayOf(0.0, 0.5, 1.0)) {
                val x = ax + ex * t; val y = ay + ey * t; val z = az + ez * t
                val e = err(x, y, z)
                if (e < best) { best = e; opt[0] = x; opt[1] = y; opt[2] = z; opt[3] = t }
            }
            return maxOf(best, 0.0)
        }

        fun push(u: Int, v: Int) {
            if (boundary[u] || boundary[v]) return
            heap.push(evaluate(u, v), u, v, stamp[u], stamp[v])
        }

        for (t in 0 until nt0) for (e in 0..2) {
            val a = tri[t * 3 + e]; val b = tri[t * 3 + (e + 1) % 3]
            if (a < b) push(a, b)
        }

        // ---- appoggi per i controlli
        val mark = IntArray(nv); var token = 0
        val nbU = IntList(32)

        fun faceHas(f: Int, v: Int) = tri[f * 3] == v || tri[f * 3 + 1] == v || tri[f * 3 + 2] == v

        /** Le facce attorno a [v] che non contengono [other] restano dritte se [v] va in (x, y, z)? */
        fun noFlip(v: Int, other: Int, x: Double, y: Double, z: Double): Boolean {
            val list = vf[v]
            for (i in 0 until vfn[v]) {
                val f = list[i]
                if (!faceAlive[f] || faceHas(f, other)) continue
                var k = 0; while (tri[f * 3 + k] != v) k++
                val b = tri[f * 3 + (k + 1) % 3]; val c = tri[f * 3 + (k + 2) % 3]
                val px = p[v * 3].toDouble(); val py = p[v * 3 + 1].toDouble(); val pz = p[v * 3 + 2].toDouble()
                val bx = p[b * 3].toDouble(); val by = p[b * 3 + 1].toDouble(); val bz = p[b * 3 + 2].toDouble()
                val cx = p[c * 3].toDouble(); val cy = p[c * 3 + 1].toDouble(); val cz = p[c * 3 + 2].toDouble()
                // normale prima
                var ux = bx - px; var uy = by - py; var uz = bz - pz
                var wx = cx - px; var wy = cy - py; var wz = cz - pz
                val n0x = uy * wz - uz * wy; val n0y = uz * wx - ux * wz; val n0z = ux * wy - uy * wx
                // normale dopo
                ux = bx - x; uy = by - y; uz = bz - z
                wx = cx - x; wy = cy - y; wz = cz - z
                val n1x = uy * wz - uz * wy; val n1y = uz * wx - ux * wz; val n1z = ux * wy - uy * wx
                val l0 = sqrt(n0x * n0x + n0y * n0y + n0z * n0z); val l1 = sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
                if (l1 <= 1e-12 * (1 + l0)) return false                      // triangolo schiacciato
                if (l0 > 0 && (n0x * n1x + n0y * n1y + n0z * n1z) / (l0 * l1) < 0.2) return false   // capovolto o quasi
            }
            return true
        }

        var alive = nt0
        var collapses = 0
        var lastReport = 0
        while (alive > targetTris && alive > 8 && heap.size > 0) {
            heap.pop()
            val u0 = heap.topU; val v0 = heap.topV
            if (!vAlive[u0] || !vAlive[v0] || stamp[u0] != heap.topSu || stamp[v0] != heap.topSv) continue

            // facce sullo spigolo e vicini comuni (condizione del link)
            token++
            var shared = 0
            for (i in 0 until vfn[u0]) {
                val f = vf[u0][i]; if (!faceAlive[f]) continue
                if (faceHas(f, v0)) shared++
                for (k in 0..2) mark[tri[f * 3 + k]] = token
            }
            if (shared != 2) continue
            var common = 0
            token++
            val tokV = token
            for (i in 0 until vfn[v0]) {
                val f = vf[v0][i]; if (!faceAlive[f]) continue
                for (k in 0..2) {
                    val w = tri[f * 3 + k]
                    if (w == u0 || w == v0) continue
                    if (mark[w] == tokV - 1) { common++; mark[w] = tokV }   // contato una volta sola
                }
            }
            if (common != 2) continue

            evaluate(u0, v0)
            val x = opt[0]; val y = opt[1]; val z = opt[2]; val t = opt[3]
            if (!noFlip(u0, v0, x, y, z) || !noFlip(v0, u0, x, y, z)) continue

            // ---- fusione: v0 entra in u0
            val u = u0; val v = v0
            p[u * 3] = x.toFloat(); p[u * 3 + 1] = y.toFloat(); p[u * 3 + 2] = z.toFloat()
            if (col != null) for (ch in 0..2) col[u * 3 + ch] = (col[u * 3 + ch] * (1 - t) + col[v * 3 + ch] * t).toFloat()
            for (k in 0 until 10) q[u * 10 + k] += q[v * 10 + k]
            for (i in 0 until vfn[v]) {
                val f = vf[v][i]; if (!faceAlive[f]) continue
                if (faceHas(f, u)) { faceAlive[f] = false; alive--; continue }
                for (k in 0..2) if (tri[f * 3 + k] == v) tri[f * 3 + k] = u
                if (vfn[u] == vf[u].size) vf[u] = vf[u].copyOf(vf[u].size * 2)
                vf[u][vfn[u]++] = f
            }
            vAlive[v] = false; vf[v] = IntArray(1); vfn[v] = 0
            // compatta la lista di u (via le facce morte)
            var w = 0
            for (i in 0 until vfn[u]) { val f = vf[u][i]; if (faceAlive[f]) vf[u][w++] = f }
            vfn[u] = w
            stamp[u]++
            collapses++

            // nuovi spigoli attorno a u
            token++
            nbU.clear()
            for (i in 0 until vfn[u]) {
                val f = vf[u][i]
                for (k in 0..2) { val n = tri[f * 3 + k]; if (n != u && mark[n] != token) { mark[n] = token; nbU.add(n) } }
            }
            for (i in 0 until nbU.size) push(u, nbU[i])

            val done = nt0 - alive
            if (done - lastReport > 20_000) { lastReport = done; progress(done.toFloat() / (nt0 - targetTris)) }
        }

        // ---- mesh compatta
        val remap = IntArray(nv) { -1 }
        val outIdx = IntArray(alive * 3)
        var nOut = 0; var ti = 0
        for (f in 0 until nt0) {
            if (!faceAlive[f]) continue
            for (k in 0..2) {
                val v = tri[f * 3 + k]
                if (remap[v] < 0) remap[v] = nOut++
                outIdx[ti++] = remap[v]
            }
        }
        val outPos = FloatArray(nOut * 3)
        val outCol = col?.let { FloatArray(nOut * 3) }
        for (v in 0 until nv) {
            val r = remap[v]; if (r < 0) continue
            for (a in 0..2) outPos[r * 3 + a] = p[v * 3 + a]
            if (outCol != null && col != null) for (a in 0..2) outCol[r * 3 + a] = col[v * 3 + a]
        }
        progress(1f)
        return Result(Mesh(outPos, outIdx.copyOf(ti), outCol), nt0, collapses)
    }

    /** Coda a priorità (minimo in cima) senza un oggetto per elemento. */
    private class EdgeHeap(cap: Int) {
        private var cost = DoubleArray(maxOf(cap, 16))
        private var eu = IntArray(cost.size); private var ev = IntArray(cost.size)
        private var su = IntArray(cost.size); private var sv = IntArray(cost.size)
        var size = 0; private set
        var topU = 0; var topV = 0; var topSu = 0; var topSv = 0

        fun push(c: Double, u: Int, v: Int, a: Int, b: Int) {
            if (size == cost.size) {
                val n = size * 2
                cost = cost.copyOf(n); eu = eu.copyOf(n); ev = ev.copyOf(n); su = su.copyOf(n); sv = sv.copyOf(n)
            }
            var i = size++
            while (i > 0) {
                val parent = (i - 1) / 2
                if (cost[parent] <= c) break
                move(parent, i); i = parent
            }
            cost[i] = c; eu[i] = u; ev[i] = v; su[i] = a; sv[i] = b
        }

        /** Toglie il minimo e lo mette in topU/topV/topSu/topSv. */
        fun pop() {
            topU = eu[0]; topV = ev[0]; topSu = su[0]; topSv = sv[0]
            size--
            if (size == 0) return
            val c = cost[size]; val u = eu[size]; val v = ev[size]; val a = su[size]; val b = sv[size]
            var i = 0
            while (true) {
                var ch = i * 2 + 1
                if (ch >= size) break
                if (ch + 1 < size && cost[ch + 1] < cost[ch]) ch++
                if (cost[ch] >= c) break
                move(ch, i); i = ch
            }
            cost[i] = c; eu[i] = u; ev[i] = v; su[i] = a; sv[i] = b
        }

        private fun move(from: Int, to: Int) {
            cost[to] = cost[from]; eu[to] = eu[from]; ev[to] = ev[from]; su[to] = su[from]; sv[to] = sv[from]
        }
    }
}
