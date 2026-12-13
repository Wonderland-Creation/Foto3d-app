package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Miglioratore di mesh, tutto sul telefono e offline (l'equivalente del «remesh» di Meshy, senza servizi esterni).
 * Prende una mesh qualsiasi (scansione, modello IA, file scaricato) e la rifà pulita:
 *  1. saldatura dei vertici doppi e via i triangoli degeneri;
 *  2. via i pezzetti staccati (polvere della scansione, frammenti);
 *  3. rifacimento della superficie su una griglia regolare: distanza dalla mesh vecchia + dentro/fuori deciso con
 *     tre raggi per punto (x, y, z, a maggioranza: regge anche le mesh con qualche buco) → Surface Nets.
 *     Risultato: chiusa (stampabile), senza autointersezioni, triangoli regolari, buchi piccoli chiusi;
 *  4. «fedele»: ogni vertice nuovo torna sul punto più vicino della mesh vecchia e gli spigoli vivi si ricostruiscono
 *     dalle normali vere (lo stesso scalpello del generatore). Oppure «levigata»: Taubin, che non restringe;
 *  5. colori ripresi dalla mesh vecchia (se li ha).
 * Tutto puro Kotlin: si prova nei test.
 */
object MeshImprove {
    class Options(
        /** punti della griglia per lato (più = più dettaglio e più triangoli) */
        val res: Int = 192,
        /** pezzi staccati più piccoli di questa percentuale dei triangoli si tolgono (0 = tieni tutto) */
        val minIslandPct: Float = 1f,
        /** rifai la superficie (chiusa, regolare); false = solo pulizia e levigatura sulla mesh com'è */
        val remesh: Boolean = true,
        /** passate di levigatura (0 = fedele: vertici sulla superficie vecchia e spigoli vivi) */
        val smooth: Int = 0,
        /** spigoli vivi ricostruiti (solo con smooth = 0) */
        val sharpen: Boolean = true,
        /** pulizia che tiene gli spigoli (filtro bilaterale): 0 = no, 1 = leggera, 2 = forte. Prende il posto di sharpen */
        val denoise: Int = 0,
        /** triangoli finali (semplificazione a quadriche: meno dove è piatto, di più dove c'è dettaglio); 0 = tutti */
        val targetTris: Int = 0,
        /** solo senza [remesh]: quali buchi chiudere con le toppe ([MeshRepair.HOLES_NONE] / SMALL / ALL) */
        val holes: Int = MeshRepair.HOLES_SMALL,
    )

    class Result(val mesh: Mesh, val notes: List<String>, val trianglesIn: Int, val watertight: Boolean)

    fun run(input: Mesh, o: Options, progress: (String, Float) -> Unit = { _, _ -> }): Result {
        val notes = ArrayList<String>()
        if (!o.remesh) {
            // riparazione mirata: i triangoli originali restano, si correggono solo i difetti (MeshRepair)
            val r = MeshRepair.run(input, MeshRepair.Options(minIslandPct = o.minIslandPct, holes = o.holes)) { st, p -> progress(st, p * 0.6f) }
            var m = r.mesh
            notes.addAll(r.notes)
            if (o.smooth > 0) {
                Printable.taubin(m, o.smooth * 2, BooleanArray(m.vCount), 0)
                notes.add("Levigata con ${o.smooth * 2} passate di Taubin (non restringe il pezzo).")
            }
            if (o.denoise > 0) {
                progress("Pulisco la superficie (spigoli tenuti)…", 0.7f)
                Denoise.run(m, if (o.denoise >= 2) Denoise.Options.STRONG else Denoise.Options.LIGHT)
                notes.add("Pulita la superficie tenendo gli spigoli.")
            }
            m = decimate(m, o, notes, progress)
            if (notes.isEmpty()) notes.add("Nessun difetto da correggere: la mesh era già a posto.")
            progress("Fatto", 1f)
            return Result(m, notes, input.tCount, MeshCheck.analyze(m).watertight)
        }
        progress("Saldo i vertici…", 0.02f)
        var m = weld(input)
        val merged = input.vCount - m.vCount
        if (merged > 0 && input.vCount > 0) notes.add("Saldati ${"%,d".format(merged)} vertici doppi.")
        if (m.tCount == 0) throw IllegalStateException("La mesh non ha triangoli validi.")
        if (o.minIslandPct > 0f) {
            progress("Tolgo i pezzi staccati…", 0.06f)
            val (k, removed) = keepIslands(m, o.minIslandPct)
            m = k
            if (removed > 0) notes.add("Tolti $removed pezzi staccati.")
        }

        // ---- griglia: cubo attorno al pezzo con 3 celle di margine
        val n = o.res.coerceIn(48, 384)
        val (mn, mx) = m.bounds()
        val ext = max(mx[0] - mn[0], max(mx[1] - mn[1], mx[2] - mn[2]))
        require(ext > 0f) { "Mesh piatta o vuota" }
        val h = ext / (n - 7)
        val org = FloatArray(3) { (mn[it] + mx[it]) / 2f - h * (n - 1) / 2f }
        // mesh vecchia in unità di griglia
        val gp = FloatArray(m.pos.size) { (m.pos[it] - org[it % 3]) / h }
        val nt = m.tCount
        val idx = m.idx

        // ---- distanza (senza segno) entro una fascia di 3 celle
        progress("Misuro le distanze…", 0.1f)
        val nn = n * n * n
        val g = FloatArray(nn) { BAND }
        val cp = FloatArray(6)
        for (t in 0 until nt) {
            if (t % 4096 == 0) progress("Misuro le distanze…", 0.1f + 0.3f * t / nt)
            val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
            val i0 = max(0, floor(min(gp[a], min(gp[b], gp[c])) - BAND).toInt()); val i1 = min(n - 1, ceil(max(gp[a], max(gp[b], gp[c])) + BAND).toInt())
            val j0 = max(0, floor(min(gp[a + 1], min(gp[b + 1], gp[c + 1])) - BAND).toInt()); val j1 = min(n - 1, ceil(max(gp[a + 1], max(gp[b + 1], gp[c + 1])) + BAND).toInt())
            val k0 = max(0, floor(min(gp[a + 2], min(gp[b + 2], gp[c + 2])) - BAND).toInt()); val k1 = min(n - 1, ceil(max(gp[a + 2], max(gp[b + 2], gp[c + 2])) + BAND).toInt())
            // piano del triangolo: un punto lontano dal piano più della distanza già nota non serve calcolarlo
            val ux = gp[b] - gp[a]; val uy = gp[b + 1] - gp[a + 1]; val uz = gp[b + 2] - gp[a + 2]
            val vx = gp[c] - gp[a]; val vy = gp[c + 1] - gp[a + 1]; val vz = gp[c + 2] - gp[a + 2]
            var pnx = uy * vz - uz * vy; var pny = uz * vx - ux * vz; var pnz = ux * vy - uy * vx
            val pl = sqrt(pnx * pnx + pny * pny + pnz * pnz)
            if (pl > 0f) { pnx /= pl; pny /= pl; pnz /= pl }
            val off = pnx * gp[a] + pny * gp[a + 1] + pnz * gp[a + 2]
            for (k in k0..k1) for (j in j0..j1) for (i in i0..i1) {
                val q = i + n * (j + n * k)
                if (pl > 0f && abs(pnx * i + pny * j + pnz * k - off) >= g[q]) continue
                val d2 = closest(i.toFloat(), j.toFloat(), k.toFloat(), gp, a, b, c, cp)
                if (d2 < g[q] * g[q]) g[q] = sqrt(d2)
            }
        }

        // ---- dentro/fuori: raggi lungo x, y, z (parità degli attraversamenti), a maggioranza
        val votes = ByteArray(nn)
        for (axis in 0..2) {
            progress("Capisco cosa è dentro…", 0.4f + 0.2f * axis / 3)
            rayVotes(gp, idx, n, axis, votes)
        }
        var inside = 0
        for (q in 0 until nn) {
            val d = g[q]
            val inn = votes[q] >= 2
            if (inn) inside++
            g[q] = if (inn) d else -d
        }
        if (inside == 0) throw IllegalStateException("Non trovo un interno: la mesh è troppo aperta (una superficie sola, non un solido).")
        Printable.forEachBorder(n) { g[it] = -BAND }
        if (o.minIslandPct > 0f) Printable.keepMainBodies(g, n)

        // ---- superficie nuova
        progress("Rifaccio la superficie…", 0.62f)
        val sm = SurfaceNets.build(g, n) { progress("Rifaccio la superficie…", 0.62f + it * 0.15f) }
        if (sm.tCount == 0) throw IllegalStateException("Superficie vuota dopo il rifacimento.")
        val fixed = BooleanArray(sm.vCount)
        Printable.taubin(sm, 2, fixed, 0)   // via la scalettatura della griglia

        // ---- ritorno sulla superficie vecchia (fedele) e colori
        progress("Riporto i punti sulla superficie originale…", 0.8f)
        val hash = TriHash(gp, idx, n, 2f)
        val nor = FloatArray(sm.pos.size)
        val col = if (input.col != null && m.col != null) FloatArray(sm.pos.size) else null
        val mc = m.col
        val got = BooleanArray(sm.vCount)
        for (v in 0 until sm.vCount) {
            val px = sm.pos[v * 3]; val py = sm.pos[v * 3 + 1]; val pz = sm.pos[v * 3 + 2]
            val t = hash.nearest(px, py, pz, 2.5f, cp)
            if (t < 0) continue
            got[v] = true
            if (o.smooth == 0) { sm.pos[v * 3] = cp[0]; sm.pos[v * 3 + 1] = cp[1]; sm.pos[v * 3 + 2] = cp[2] }
            triNormal(gp, idx, t, nor, v)
            if (col != null && mc != null) {
                val a = idx[t * 3]; val b = idx[t * 3 + 1]; val c = idx[t * 3 + 2]
                for (ch in 0..2) col[v * 3 + ch] = cp[3] * mc[a * 3 + ch] + cp[4] * mc[b * 3 + ch] + cp[5] * mc[c * 3 + ch]
            }
        }
        val missing = got.count { !it }
        if (missing > 0) {
            // punti nati in un buco chiuso: normale della mesh nuova, posizione com'è
            val nn2 = sm.normals()
            for (v in 0 until sm.vCount) if (!got[v]) for (a in 0..2) nor[v * 3 + a] = nn2[v * 3 + a]
            notes.add("Chiusi i buchi della mesh originale.")
        }
        if (o.denoise > 0) {
            progress("Pulisco la superficie (spigoli tenuti)…", 0.88f)
            Denoise.run(sm, if (o.denoise >= 2) Denoise.Options.STRONG else Denoise.Options.LIGHT)
            notes.add("Pulita la superficie tenendo gli spigoli (via la «buccia d'arancia»).")
        } else if (o.smooth == 0 && o.sharpen) {
            progress("Spigoli vivi…", 0.9f)
            val f = Sculpt.sharpen(sm, nor, Sculpt.adjacency(sm), fixed, 0.9f)
            if (f > 0) notes.add("Ricostruiti gli spigoli vivi (${"%,d".format(f)} punti).")
        } else if (o.smooth > 0) {
            Printable.taubin(sm, o.smooth * 2, fixed, 0)
            notes.add("Levigata con ${o.smooth * 2} passate di Taubin (non restringe il pezzo).")
        }
        // ---- di nuovo in unità vere
        val out = FloatArray(sm.pos.size) { sm.pos[it] * h + org[it % 3] }
        notes.add("Superficie rifatta chiusa: ${"%,d".format(sm.tCount)} triangoli (prima ${"%,d".format(input.tCount)}), " +
            "passo della griglia %.2f.".format(h))
        val fin = decimate(Mesh(out, sm.idx, col), o, notes, progress)
        progress("Fatto", 1f)
        return Result(fin, notes, input.tCount, true)
    }

    private fun decimate(m: Mesh, o: Options, notes: MutableList<String>, progress: (String, Float) -> Unit): Mesh {
        if (o.targetTris <= 0 || m.tCount <= o.targetTris) return m
        progress("Riduco i triangoli dove non servono…", 0.92f)
        val r = Decimate.run(m, o.targetTris) { progress("Riduco i triangoli dove non servono…", 0.92f + it * 0.07f) }
        notes.add("Ridotti i triangoli da ${"%,d".format(r.trianglesIn)} a ${"%,d".format(r.mesh.tCount)}: " +
            "tolti sulle parti piatte, tenuti dove c'è dettaglio.")
        return r.mesh
    }

    private const val BAND = 3f

    // ------------------------------------------------------------------ pulizia
    /** Vertici nella stessa posizione (entro un milionesimo dell'ingombro) diventano uno; via i triangoli degeneri. */
    fun weld(m: Mesh): Mesh {
        val (mn, mx) = m.bounds()
        val ext = max(mx[0] - mn[0], max(mx[1] - mn[1], mx[2] - mn[2])).coerceAtLeast(1e-9f)
        val q = ext * 1e-6f
        val map = HashMap<Long, Int>(m.vCount)
        val remap = IntArray(m.vCount)
        val pos = FloatList(m.pos.size); val col = m.col?.let { FloatList(it.size) }
        for (v in 0 until m.vCount) {
            val x = Math.round((m.pos[v * 3] - mn[0]) / q); val y = Math.round((m.pos[v * 3 + 1] - mn[1]) / q); val z = Math.round((m.pos[v * 3 + 2] - mn[2]) / q)
            val key = (x.toLong() and 0x1FFFFF) or ((y.toLong() and 0x1FFFFF) shl 21) or ((z.toLong() and 0x1FFFFF) shl 42)
            val e = map[key]
            if (e != null) { remap[v] = e; continue }
            val ni = pos.size / 3
            map[key] = ni; remap[v] = ni
            for (a in 0..2) pos.add(m.pos[v * 3 + a])
            if (col != null) for (a in 0..2) col.add(m.col!![v * 3 + a])
        }
        val idx = IntList(m.idx.size)
        for (t in 0 until m.tCount) {
            val a = remap[m.idx[t * 3]]; val b = remap[m.idx[t * 3 + 1]]; val c = remap[m.idx[t * 3 + 2]]
            if (a == b || b == c || a == c) continue
            idx.add(a); idx.add(b); idx.add(c)
        }
        return Mesh(pos.toArray(), idx.toArray(), col?.toArray())
    }

    /** Tiene i pezzi con almeno pct% dei triangoli (e sempre il più grande). Ritorna la mesh e quanti pezzi ha tolto. */
    fun keepIslands(m: Mesh, pct: Float): Pair<Mesh, Int> {
        val parent = IntArray(m.vCount) { it }
        fun find(a: Int): Int { var x = a; while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x] }; return x }
        for (t in 0 until m.tCount) {
            val a = find(m.idx[t * 3]); val b = find(m.idx[t * 3 + 1]); val c = find(m.idx[t * 3 + 2])
            parent[b] = a; parent[find(c)] = a
        }
        val cnt = HashMap<Int, Int>()
        for (t in 0 until m.tCount) { val r = find(m.idx[t * 3]); cnt[r] = (cnt[r] ?: 0) + 1 }
        val biggest = cnt.maxByOrNull { it.value }?.key ?: return m to 0
        val lim = m.tCount * pct / 100f
        val keep = cnt.filter { it.key == biggest || it.value >= lim }.keys
        val removed = cnt.size - keep.size
        if (removed == 0) return m to 0
        val idx = IntList(m.idx.size)
        for (t in 0 until m.tCount) if (find(m.idx[t * 3]) in keep) for (q in 0..2) idx.add(m.idx[t * 3 + q])
        return Mesh(m.pos, idx.toArray(), m.col) to removed
    }

    // ------------------------------------------------------------------ dentro / fuori
    /**
     * Per ogni colonna della griglia lungo [axis], i punti in cui il raggio attraversa la mesh; un punto è dentro se
     * prima di lui ci sono attraversamenti dispari. Il raggio è spostato di una frazione irrazionale di cella: niente
     * casi limite su spigoli e vertici che cadono esattamente sulla griglia.
     */
    private fun rayVotes(gp: FloatArray, idx: IntArray, n: Int, axis: Int, votes: ByteArray) {
        val ua = (axis + 1) % 3; val va = (axis + 2) % 3
        val stride = intArrayOf(1, n, n * n)
        val du = 0.0001237f; val dv = 0.0002713f
        val colId = IntList(1 shl 16); val depth = FloatList(1 shl 16)
        val nt = idx.size / 3
        for (t in 0 until nt) {
            val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
            val au = gp[a + ua]; val av = gp[a + va]; val bu = gp[b + ua]; val bv = gp[b + va]; val cu = gp[c + ua]; val cv = gp[c + va]
            val u0 = max(0, ceil(min(au, min(bu, cu)) - du).toInt()); val u1 = min(n - 1, floor(max(au, max(bu, cu)) - du).toInt())
            val v0 = max(0, ceil(min(av, min(bv, cv)) - dv).toInt()); val v1 = min(n - 1, floor(max(av, max(bv, cv)) - dv).toInt())
            if (u0 > u1 || v0 > v1) continue
            val area = (bu - au) * (cv - av) - (bv - av) * (cu - au)
            if (abs(area) < 1e-12f) continue   // triangolo di taglio rispetto al raggio
            for (iv in v0..v1) for (iu in u0..u1) {
                val pu = iu + du; val pv = iv + dv
                val w0 = (bu - pu) * (cv - pv) - (bv - pv) * (cu - pu)
                val w1 = (cu - pu) * (av - pv) - (cv - pv) * (au - pu)
                val w2 = (au - pu) * (bv - pv) - (av - pv) * (bu - pu)
                if (!((w0 >= 0f && w1 >= 0f && w2 >= 0f) || (w0 <= 0f && w1 <= 0f && w2 <= 0f))) continue
                val s = w0 + w1 + w2
                if (s == 0f) continue
                val d = (w0 * gp[a + axis] + w1 * gp[b + axis] + w2 * gp[c + axis]) / s
                colId.add(iu + n * iv); depth.add(d)
            }
        }
        // ordinamento per colonna (conteggio), poi per profondità dentro la colonna
        val cols = n * n
        val start = IntArray(cols + 1)
        for (i in 0 until colId.size) start[colId[i] + 1]++
        for (i in 0 until cols) start[i + 1] += start[i]
        val fill = start.copyOf()
        val d = FloatArray(colId.size)
        for (i in 0 until colId.size) d[fill[colId[i]]++] = depth[i]
        for (col in 0 until cols) {
            val s = start[col]; val e = start[col + 1]
            if (e == s) continue
            java.util.Arrays.sort(d, s, e)
            val iu = col % n; val iv = col / n
            val base = iu * stride[ua] + iv * stride[va]
            val sw = stride[axis]
            var p = s
            for (w in 0 until n) {
                while (p < e && d[p] < w) p++
                if ((p - s) % 2 == 1) {
                    val q = base + w * sw
                    votes[q] = (votes[q] + 1).toByte()
                }
            }
        }
    }

    // ------------------------------------------------------------------ geometria
    /** Normale (unitaria) del triangolo t messa in out[v]. */
    private fun triNormal(gp: FloatArray, idx: IntArray, t: Int, out: FloatArray, v: Int) {
        val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
        val ux = gp[b] - gp[a]; val uy = gp[b + 1] - gp[a + 1]; val uz = gp[b + 2] - gp[a + 2]
        val vx = gp[c] - gp[a]; val vy = gp[c + 1] - gp[a + 1]; val vz = gp[c + 2] - gp[a + 2]
        var nx = uy * vz - uz * vy; var ny = uz * vx - ux * vz; var nz = ux * vy - uy * vx
        val l = sqrt(nx * nx + ny * ny + nz * nz)
        if (l > 0f) { nx /= l; ny /= l; nz /= l }
        out[v * 3] = nx; out[v * 3 + 1] = ny; out[v * 3 + 2] = nz
    }

    /**
     * Punto del triangolo (a, b, c = indici ×3 in p) più vicino a (px, py, pz): out = x, y, z, pesi u, v, w.
     * Ritorna la distanza al quadrato. (Ericson, «Real-Time Collision Detection», 5.1.5.)
     */
    fun closest(px: Float, py: Float, pz: Float, p: FloatArray, a: Int, b: Int, c: Int, out: FloatArray): Float {
        val ax = p[a]; val ay = p[a + 1]; val az = p[a + 2]
        val abx = p[b] - ax; val aby = p[b + 1] - ay; val abz = p[b + 2] - az
        val acx = p[c] - ax; val acy = p[c + 1] - ay; val acz = p[c + 2] - az
        val apx = px - ax; val apy = py - ay; val apz = pz - az
        val d1 = abx * apx + aby * apy + abz * apz; val d2 = acx * apx + acy * apy + acz * apz
        fun set(u: Float, v: Float, w: Float): Float {
            val x = ax + abx * v + acx * w; val y = ay + aby * v + acy * w; val z = az + abz * v + acz * w
            out[0] = x; out[1] = y; out[2] = z; out[3] = u; out[4] = v; out[5] = w
            val dx = px - x; val dy = py - y; val dz = pz - z
            return dx * dx + dy * dy + dz * dz
        }
        if (d1 <= 0f && d2 <= 0f) return set(1f, 0f, 0f)
        val bpx = px - p[b]; val bpy = py - p[b + 1]; val bpz = pz - p[b + 2]
        val d3 = abx * bpx + aby * bpy + abz * bpz; val d4 = acx * bpx + acy * bpy + acz * bpz
        if (d3 >= 0f && d4 <= d3) return set(0f, 1f, 0f)
        val vc = d1 * d4 - d3 * d2
        if (vc <= 0f && d1 >= 0f && d3 <= 0f) { val v = d1 / (d1 - d3); return set(1f - v, v, 0f) }
        val cpx = px - p[c]; val cpy = py - p[c + 1]; val cpz = pz - p[c + 2]
        val d5 = abx * cpx + aby * cpy + abz * cpz; val d6 = acx * cpx + acy * cpy + acz * cpz
        if (d6 >= 0f && d5 <= d6) return set(0f, 0f, 1f)
        val vb = d5 * d2 - d1 * d6
        if (vb <= 0f && d2 >= 0f && d6 <= 0f) { val w = d2 / (d2 - d6); return set(1f - w, 0f, w) }
        val va = d3 * d6 - d5 * d4
        if (va <= 0f && (d4 - d3) >= 0f && (d5 - d6) >= 0f) {
            val w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            // sullo spigolo b-c: punto = b + w (c - b)
            return set(0f, 1f - w, w)
        }
        val den = 1f / (va + vb + vc)
        val v = vb * den; val w = vc * den
        return set(1f - v - w, v, w)
    }

    /** Triangoli divisi in celle cubiche (lato [cell] celle di griglia) per trovare in fretta il più vicino. */
    private class TriHash(val p: FloatArray, val idx: IntArray, n: Int, val cell: Float) {
        val cn = (n / cell).toInt() + 2
        val start: IntArray
        val list: IntArray
        init {
            val nt = idx.size / 3
            val cnt = IntArray(cn * cn * cn + 1)
            fun cells(t: Int, fn: (Int) -> Unit) {
                val a = idx[t * 3] * 3; val b = idx[t * 3 + 1] * 3; val c = idx[t * 3 + 2] * 3
                val i0 = cl(min(p[a], min(p[b], p[c]))); val i1 = cl(max(p[a], max(p[b], p[c])))
                val j0 = cl(min(p[a + 1], min(p[b + 1], p[c + 1]))); val j1 = cl(max(p[a + 1], max(p[b + 1], p[c + 1])))
                val k0 = cl(min(p[a + 2], min(p[b + 2], p[c + 2]))); val k1 = cl(max(p[a + 2], max(p[b + 2], p[c + 2])))
                val big = (i1 - i0 + 1) * (j1 - j0 + 1) * (k1 - k0 + 1) > 27
                val tmp = if (big) FloatArray(6) else null
                for (k in k0..k1) for (j in j0..j1) for (i in i0..i1) {
                    // triangoli grandi: solo le celle che il triangolo tocca davvero (centro entro mezza diagonale)
                    if (tmp != null && MeshImprove.closest((i + 0.5f) * cell, (j + 0.5f) * cell, (k + 0.5f) * cell, p, a, b, c, tmp) >
                        0.76f * cell * cell) continue
                    fn(i + cn * (j + cn * k))
                }
            }
            for (t in 0 until nt) cells(t) { cnt[it + 1]++ }
            for (i in 0 until cn * cn * cn) cnt[i + 1] += cnt[i]
            start = cnt
            list = IntArray(cnt[cn * cn * cn])
            val fill = cnt.copyOf()
            for (t in 0 until nt) cells(t) { list[fill[it]++] = t }
        }
        fun cl(x: Float) = (x / cell).toInt().coerceIn(0, cn - 1)

        /** Triangolo più vicino entro maxD (celle di griglia); out = punto e pesi. -1 se nessuno. */
        fun nearest(x: Float, y: Float, z: Float, maxD: Float, out: FloatArray): Int {
            val r = ceil(maxD / cell).toInt()
            val ci = cl(x); val cj = cl(y); val ck = cl(z)
            var best = -1; var bestD = maxD * maxD
            val tmp = FloatArray(6)
            for (k in max(0, ck - r)..min(cn - 1, ck + r)) for (j in max(0, cj - r)..min(cn - 1, cj + r)) for (i in max(0, ci - r)..min(cn - 1, ci + r)) {
                val c = i + cn * (j + cn * k)
                for (q in start[c] until start[c + 1]) {
                    val t = list[q]
                    val d = MeshImprove.closest(x, y, z, p, idx[t * 3] * 3, idx[t * 3 + 1] * 3, idx[t * 3 + 2] * 3, tmp)
                    if (d < bestD) { bestD = d; best = t; System.arraycopy(tmp, 0, out, 0, 6) }
                }
            }
            return best
        }
    }
}
