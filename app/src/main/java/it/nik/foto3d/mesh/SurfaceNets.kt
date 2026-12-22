package it.nik.foto3d.mesh

/**
 * Naive Surface Nets: da un campo scalare su griglia n³ (dentro = valore > 0) a mesh triangolare.
 * Un vertice per cella attraversata dalla superficie, un quad per ogni spigolo di griglia che cambia segno.
 * Con i bordi della griglia sempre "fuori" la mesh risulta chiusa (watertight).
 * Indice campo: i + n*(j + n*k)   (i = x, j = y, k = z). Coordinate in uscita: unità di griglia.
 */
object SurfaceNets {

    fun build(f: FloatArray, n: Int, progress: (Float) -> Unit = {}): Mesh {
        val m = n - 1
        val cellVert = IntArray(m * m * m) { -1 }
        val verts = FloatList(1 shl 16)

        // offset degli 8 angoli (bit0 = x, bit1 = y, bit2 = z) e dei 12 spigoli del cubo
        val cornerOff = IntArray(8) { c -> (c and 1) + n * (((c shr 1) and 1) + n * ((c shr 2) and 1)) }
        val edges = ArrayList<IntArray>(12)
        for (c in 0 until 8) for (bit in intArrayOf(1, 2, 4)) if (c and bit == 0) edges.add(intArrayOf(c, c or bit))

        val v = FloatArray(8)
        for (k in 0 until m) {
            if (k % 8 == 0) progress(k.toFloat() / m * 0.6f)
            for (j in 0 until m) for (i in 0 until m) {
                val base = i + n * (j + n * k)
                var mask = 0
                for (c in 0 until 8) { v[c] = f[base + cornerOff[c]]; if (v[c] > 0f) mask = mask or (1 shl c) }
                if (mask == 0 || mask == 255) continue
                var sx = 0f; var sy = 0f; var sz = 0f; var cnt = 0
                for (e in edges) {
                    val a = e[0]; val b = e[1]
                    val ia = v[a] > 0f; val ib = v[b] > 0f
                    if (ia == ib) continue
                    val t = v[a] / (v[a] - v[b])
                    val ax = (a and 1).toFloat(); val ay = ((a shr 1) and 1).toFloat(); val az = ((a shr 2) and 1).toFloat()
                    val bx = (b and 1).toFloat(); val by = ((b shr 1) and 1).toFloat(); val bz = ((b shr 2) and 1).toFloat()
                    sx += ax + t * (bx - ax); sy += ay + t * (by - ay); sz += az + t * (bz - az); cnt++
                }
                cellVert[i + m * (j + m * k)] = verts.size / 3
                verts.add(i + sx / cnt); verts.add(j + sy / cnt); verts.add(k + sz / cnt)
            }
        }

        val tris = IntList(verts.size * 2)
        val stride = intArrayOf(1, n, n * n)
        val c = IntArray(3)
        for (k in 0 until n) {
            if (k % 8 == 0) progress(0.6f + k.toFloat() / n * 0.4f)
            for (j in 0 until n) for (i in 0 until n) {
                val p = i + n * (j + n * k)
                c[0] = i; c[1] = j; c[2] = k
                val inside0 = f[p] > 0f
                for (a in 0..2) {
                    if (c[a] >= n - 1) continue
                    val inside1 = f[p + stride[a]] > 0f
                    if (inside0 == inside1) continue
                    val b = (a + 1) % 3; val d = (a + 2) % 3
                    if (c[b] < 1 || c[d] < 1 || c[b] > m - 1 || c[d] > m - 1) continue
                    // 4 celle attorno allo spigolo, in senso antiorario visto da +a
                    val q0 = cell(c, a, b, d, 0, 0, m, cellVert)
                    val q1 = cell(c, a, b, d, -1, 0, m, cellVert)
                    val q2 = cell(c, a, b, d, -1, -1, m, cellVert)
                    val q3 = cell(c, a, b, d, 0, -1, m, cellVert)
                    if (q0 < 0 || q1 < 0 || q2 < 0 || q3 < 0) continue
                    if (inside0) { // superficie con normale verso +a
                        tris.add(q0); tris.add(q1); tris.add(q2); tris.add(q0); tris.add(q2); tris.add(q3)
                    } else {
                        tris.add(q0); tris.add(q2); tris.add(q1); tris.add(q0); tris.add(q3); tris.add(q2)
                    }
                }
            }
        }
        progress(1f)
        return Mesh(verts.toArray(), tris.toArray())
    }

    private fun cell(c: IntArray, a: Int, b: Int, d: Int, ob: Int, od: Int, m: Int, cv: IntArray): Int {
        val x = IntArray(3)
        x[a] = c[a]; x[b] = c[b] + ob; x[d] = c[d] + od
        return cv[x[0] + m * (x[1] + m * x[2])]
    }
}

class FloatList(cap: Int) {
    private var a = FloatArray(cap)
    var size = 0; private set
    fun add(v: Float) { if (size == a.size) a = a.copyOf(a.size * 2); a[size++] = v }
    operator fun get(i: Int) = a[i]
    operator fun set(i: Int, v: Float) { a[i] = v }
    fun toArray(): FloatArray = a.copyOf(size)
}

class IntList(cap: Int) {
    private var a = IntArray(maxOf(cap, 16))
    var size = 0; private set
    fun add(v: Int) { if (size == a.size) a = a.copyOf(a.size * 2); a[size++] = v }
    fun clear() { size = 0 }
    fun pop(): Int = a[--size]
    operator fun get(i: Int) = a[i]
    operator fun set(i: Int, v: Int) { a[i] = v }
    fun toArray(): IntArray = a.copyOf(size)
}
