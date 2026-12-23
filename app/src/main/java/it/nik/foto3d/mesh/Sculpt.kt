package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * «Scalpello»: il passaggio che va dallo sbozzo alla superficie rifinita.
 *
 * 1. [fieldNormals]: le normali vere, chieste al modello (gradiente del campo dentro/fuori) e non ricavate dai
 *    triangoli, che dopo la griglia sono sempre un po' smussati.
 * 2. [sharpen]: come il Dual Contouring. Ogni vertice va nel punto che sta meglio su TUTTI i piani tangenti suoi e
 *    dei vicini (minimi quadrati, «QEF»). Su una faccia piana i piani coincidono e il vertice non si muove; su uno
 *    spigolo i piani si incrociano e il vertice va sullo spigolo vivo; su un angolo va sull'angolo. Il modello
 *    neurale da solo arrotonda gli spigoli: qui si ricostruiscono estendendo le facce finché si incontrano.
 * 3. [shadeDetail]: il dettaglio dalla foto. Si stimano la luce della foto (armoniche sferiche del primo ordine)
 *    e il colore del materiale (albedo, che non attraversa i cambi di colore); dove la foto è più chiara o più scura
 *    di come sarebbe la superficie con quella luce, la superficie lì è inclinata diversamente. Si correggono le
 *    normali e si trova in un colpo solo (minimi quadrati sugli spigoli) lo spostamento dei vertici che dà quelle
 *    normali. Pieghe, incisioni e lineamenti che il motore non ha visto tornano dalla foto vera, in misura giusta.
 *
 * Tutte le coordinate della mesh sono in celle di griglia; [toWorld] le porta nelle coordinate del modello.
 */
/** Dalla foto, per ogni punto: luminosità 0..1, visibilità 0..1, cromaticità (r, g) indipendente dalla luce o null. */
class ShadeSample(val lum: FloatArray, val vis: FloatArray, val chroma: FloatArray? = null)

/** Normali volute per vertice (assi del modello, unitarie), visibilità 0..1, accordo medio con la mesh e punti usati. */
class NormalSample(val tn: FloatArray, val vis: FloatArray, val agreement: Float, val used: Int)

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

    /**
     * Esito del dettaglio dalla foto, per il rapporto di prova. relief = rilievo medio aggiunto (celle), edges = punti
     * esclusi perché su un cambio di colore (disegni, scritte, cuciture di colore diverso).
     */
    class ShadeReport(val used: Boolean, val vertices: Int, val lightStrength: Float, val note: String,
                      val relief: Float = 0f, val edges: Int = 0)

    /**
     * Dettaglio dalla foto (shape-from-shading). lum = luminosità 0..1 della foto principale per vertice, vis = quanto
     * il vertice è visto bene da quella foto (0..1), chroma = due componenti di colore per vertice (Cb, Cr) o null.
     * strength: 1 = rilievo nella misura che le ombre indicano, sotto 1 più leggero, sopra 1 accentuato.
     * maxDisp = rilievo massimo in celle (limite morbido): il dettaglio aggiunge rilievo, non cambia la forma.
     * exclude = riconosce i cambi di colore e i salti netti di luminosità (disegni, scritte) e non li fa diventare
     * rilievo; spento, ogni variazione di luminosità è letta come ombra (utile su oggetti di un colore solo).
     * denoise = passate di riduzione del rumore sulla luminosità (foto in poca luce, ISO alto): media fra vicini che
     * non attraversa i salti netti, quindi i bordi veri restano. 0 = spento.
     *
     * Rispetto alla prima versione:
     *  - modello moltiplicativo I = albedo · luce(n): l'albedo (colore del materiale) si stima con una media che non
     *    attraversa i cambi di colore e i salti netti di luminosità, quindi strisce, scritte e disegni non diventano
     *    rilievo e il rilievo vero sopravvive anche sopra un disegno;
     *  - i vertici non inseguono più le normali a piccoli passi (arrivavano a 1/5–1/10 del rilievo vero): lo spostamento
     *    lungo la normale si trova in un colpo solo, ai minimi quadrati su tutti gli spigoli della mesh (integrazione
     *    di Poisson schermata, gradiente coniugato). Il rilievo esce nella misura giusta.
     */
    fun shadeDetail(m: Mesh, nor: FloatArray, adj: Adjacency, fixed: BooleanArray,
                    lum: FloatArray, vis: FloatArray, strength: Float, maxDisp: Float = 2.5f,
                    chroma: FloatArray? = null, exclude: Boolean = true, denoise: Int = 0): ShadeReport {
        val nv = m.vCount
        val use = BooleanArray(nv) { vis[it] > 0.25f && !fixed[it] && lum[it].isFinite() && lum[it] > 0.02f }
        val cnt = use.count { it }
        if (cnt < 500) return ShadeReport(false, cnt, 0f, "poche parti visibili nella foto")
        val lumRaw = lum
        @Suppress("NAME_SHADOWING") val lum = if (denoise > 0) denoiseLum(lum, use, adj, denoise) else lum

        // pesi fra vicini: bassi dove cambia il colore (chroma) o dove la luminosità salta di netto (bordo di un disegno)
        val logI = FloatArray(nv) { if (use[it]) ln(lum[it]) else 0f }
        val conf = FloatArray(nv) { if (use[it]) 1f else 0f }      // fiducia del dato: bassa sui bordi di colore
        val wNb = FloatArray(adj.vNb.size)
        var edgeVerts = 0
        for (v in 0 until nv) {
            if (!use[v]) continue
            var minW = 1f
            for (q in adj.vStart[v] until adj.vStart[v + 1]) {
                val u = adj.vNb[q]
                if (!use[u]) continue
                var w = 1f
                if (!exclude) { wNb[q] = w; continue }
                if (chroma != null) {
                    val dc = hypot(chroma[v * 2] - chroma[u * 2], chroma[v * 2 + 1] - chroma[u * 2 + 1]) / CHROMA_SIGMA
                    w *= exp(-dc * dc)
                }
                val dl = (logI[v] - logI[u]) / LOG_JUMP_SIGMA
                w *= exp(-dl * dl)
                wNb[q] = w
                minW = min(minW, w)
            }
            if (minW < 0.3f) { conf[v] = minW / 0.3f; edgeVerts++ }
        }

        // 1. luce della foto e albedo, alternati: I ≈ a(v) · (c0 + c·n)
        val alb = FloatArray(nv) { 1f }
        val c = DoubleArray(4)
        val wRob = FloatArray(nv) { if (use[it]) vis[it] * conf[it] else 0f }
        val ratio = FloatArray(nv)
        for (round in 0 until 3) {
            repeat(2) { pass ->
                val A = Array(4) { DoubleArray(4) }; val b = DoubleArray(4)
                for (v in 0 until nv) {
                    val w = wRob[v].toDouble(); if (w <= 0.0) continue
                    val y = lum[v] / alb[v]
                    val f = doubleArrayOf(1.0, nor[v * 3].toDouble(), nor[v * 3 + 1].toDouble(), nor[v * 3 + 2].toDouble())
                    for (i in 0..3) { b[i] += w * f[i] * y; for (j in 0..3) A[i][j] += w * f[i] * f[j] }
                }
                for (i in 0..3) A[i][i] += 1e-6
                val sol = solve4(A, b) ?: return ShadeReport(false, cnt, 0f, "luce non stimabile")
                System.arraycopy(sol, 0, c, 0, 4)
                if (pass == 0) {
                    // Huber: i punti molto lontani dalla previsione (riflessi, ombre portate) pesano meno
                    var mad = 0.0; var k = 0
                    for (v in 0 until nv) if (use[v]) { mad += abs(lum[v] / alb[v] - pred(c, nor, v)); k++ }
                    val s = max(mad / max(k, 1) * 1.5, 0.01)
                    for (v in 0 until nv) if (use[v]) {
                        val r = abs(lum[v] / alb[v] - pred(c, nor, v))
                        wRob[v] = vis[v] * conf[v] * (if (r <= s) 1f else (s / r).toFloat())
                    }
                }
            }
            // albedo = parte lenta del rapporto foto / luce, mediata solo fra vicini dello stesso colore
            for (v in 0 until nv) ratio[v] = if (use[v]) (lum[v] / pred(c, nor, v).toFloat().coerceAtLeast(0.03f)) else 1f
            val a = screenedSmooth(ratio, use, adj, wNb, ALBEDO_MU)
            var mean = 0.0; var k = 0
            for (v in 0 until nv) if (use[v]) { mean += a[v]; k++ }
            mean /= max(k, 1)
            for (v in 0 until nv) alb[v] = if (use[v]) (a[v] / mean.toFloat()).coerceIn(0.2f, 5f) else 1f
        }
        val lx = c[1].toFloat(); val ly = c[2].toFloat(); val lz = c[3].toFloat()
        val lLen = sqrt(lx * lx + ly * ly + lz * lz)
        // foto con luce del tutto piatta: le ombre non dicono niente sulla forma
        if (lLen < 0.04f) return ShadeReport(false, cnt, lLen, "luce della foto troppo piatta", edges = edgeVerts)

        // 2. differenza fra foto (senza albedo) e superficie illuminata; si tolgono riflessi e valori assurdi
        val res = FloatArray(nv)
        var spread = 0.0
        for (v in 0 until nv) if (use[v]) { res[v] = lum[v] / alb[v] - pred(c, nor, v).toFloat(); spread += abs(res[v]) }
        spread /= cnt
        val cap = (spread * 4).toFloat().coerceAtLeast(1e-3f)
        // riduzione del rumore, seconda metà: quanto del segnale è dettaglio vero e quanto rumore del sensore.
        // La media fra vicini toglie il rumore fine ma lascia macchie lente che sembrano rilievo; si confronta la
        // varianza del residuo della foto originale con quella del rumore (dalle differenze fra vicini, che il dettaglio
        // lento quasi non tocca) e la forza scende in proporzione (guadagno di Wiener). Solo rumore → quasi niente rilievo.
        var gain = 1f
        if (denoise > 0) {
            val raw = FloatArray(nv) { v -> if (use[v]) (lumRaw[v] / alb[v] - pred(c, nor, v).toFloat()).coerceIn(-cap * 2, cap * 2) else 0f }
            val diffs = ArrayList<Float>()
            for (v in 0 until nv) if (use[v]) for (q in adj.vStart[v] until adj.vStart[v + 1]) {
                val u = adj.vNb[q]; if (u > v && use[u]) diffs.add(abs(raw[u] - raw[v]))
            }
            if (diffs.size > 100) {
                diffs.sort()
                val sn = diffs[diffs.size / 2] / 0.954f          // mediana di |N(0, 2σ²)| = 0,954 σ
                var m1 = 0.0; var m2 = 0.0
                for (v in 0 until nv) if (use[v]) { m1 += raw[v]; m2 += raw[v].toDouble() * raw[v] }
                val varRes = (m2 / cnt - (m1 / cnt) * (m1 / cnt)).coerceAtLeast(1e-12)
                gain = (1.0 - sn * sn / varRes).coerceIn(0.0, 1.0).toFloat()
            }
        }

        // 3. normali volute: dI/dn = c, la normale si inclina lungo la parte di c tangente alla superficie
        val tn = FloatArray(nv * 3)
        val ldir = FloatArray(nv * 3)   // direzione (sulla superficie) in cui le ombre dicono la pendenza
        for (v in 0 until nv) {
            val nx = nor[v * 3]; val ny = nor[v * 3 + 1]; val nz = nor[v * 3 + 2]
            var ox = nx; var oy = ny; var oz = nz
            if (use[v]) {
                val d = lx * nx + ly * ny + lz * nz
                val tx = lx - d * nx; val ty = ly - d * ny; val tz = lz - d * nz
                val t2 = tx * tx + ty * ty + tz * tz
                if (t2 > 1e-4f * lLen * lLen) {
                    val tl = sqrt(t2); ldir[v * 3] = tx / tl; ldir[v * 3 + 1] = ty / tl; ldir[v * 3 + 2] = tz / tl
                    val r = res[v].coerceIn(-cap, cap)
                    var k = strength * gain * vis[v] * conf[v] * r / (t2 + 0.02f * lLen * lLen)
                    k = k.coerceIn(-0.7f, 0.7f)
                    ox += k * tx; oy += k * ty; oz += k * tz
                }
            }
            val l = sqrt(ox * ox + oy * oy + oz * oz)
            tn[v * 3] = ox / l; tn[v * 3 + 1] = oy / l; tn[v * 3 + 2] = oz / l
        }

        // 4. spostamento h lungo la normale di partenza, ai minimi quadrati sugli spigoli:
        //    per ogni spigolo u→v la differenza (h_v n_v − h_u n_u)·t deve dare all'arco l'inclinazione voluta t,
        //    cioè (h_v n_v − h_u n_u)·t = −e·(t − n). Più un piccolo «schermo» λ·h² che tiene ferma la forma lenta.
        //    Da una foto sola le ombre dicono la pendenza solo lungo la direzione della luce: gli archi in quella
        //    direzione pesano pieno, quelli di traverso poco (lì la pendenza non è nota e la decide la continuità).
        val h = integrate(m, nor, tn, use, adj, conf, ldir)
        // la parte lenta di h è forma, non dettaglio: si toglie (la forma la decide il motore)
        val hLow = screenedSmooth(h, use, adj, null, LOWPASS_MU)
        var rel = 0.0
        for (v in 0 until nv) {
            if (!use[v]) continue
            val d = h[v] - hLow[v]
            val dd = maxDisp * tanh(d / maxDisp)     // limite morbido
            m.pos[v * 3] += dd * nor[v * 3]; m.pos[v * 3 + 1] += dd * nor[v * 3 + 1]; m.pos[v * 3 + 2] += dd * nor[v * 3 + 2]
            rel += abs(dd)
        }
        return ShadeReport(true, cnt, lLen, "", (rel / cnt).toFloat(), edgeVerts)
    }

    /**
     * «Ponte delle normali» (Unique3D, Hi3DGen): la superficie si sposta lungo la sua normale finché le normali
     * coincidono con quelle stimate dalla rete sulla foto. Integrazione ai minimi quadrati in tutte le direzioni del
     * piano di ogni triangolo (la rete dà la normale intera, non solo la pendenza lungo la luce come le ombre); la
     * parte lenta dello spostamento si toglie (λ ≈ [lowWave] archi): la forma d'insieme resta quella del motore, si
     * aggiunge il dettaglio. Limite morbido maxDisp (celle).
     *
     * [feather] > 0: solo dettaglio, senza cicatrici. La differenza lenta fra le due normali (prospettiva, inclinazione della
     * foto, errori della rete sulla forma grande) si toglie PRIMA di integrare, e verso il bordo della zona vista dalla
     * foto il rilievo cala a zero in [feather] archi invece di fermarsi di colpo.
     */
    fun normalDetail(m: Mesh, nor: FloatArray, adj: Adjacency, fixed: BooleanArray, ns: NormalSample,
                     strength: Float, maxDisp: Float, lowWave: Float = 90f, feather0: Int = 0): ShadeReport {
        val feather = abs(feather0)
        val nv = m.vCount
        val use = BooleanArray(nv) { ns.vis[it] > 0.3f && !fixed[it] }
        val cnt = use.count { it }
        if (cnt < 500) return ShadeReport(false, cnt, 0f, "poche parti visibili nella foto")
        // normale voluta = attuale + strength·(stimata − attuale): con strength < 1 il rilievo è più morbido
        val tn = FloatArray(nv * 3)
        val mu = (2 * Math.PI / lowWave).let { (it * it).toFloat() }
        val slow = if (feather0 > 0) Array(3) { c -> screenedSmooth(FloatArray(nv) { v -> if (use[v]) ns.tn[v * 3 + c] - nor[v * 3 + c] else 0f }, use, adj, null, mu) } else null
        for (v in 0 until nv) {
            val k = if (use[v]) strength * ns.vis[v] else 0f
            var x = nor[v * 3] + k * (ns.tn[v * 3] - nor[v * 3] - (slow?.get(0)?.get(v) ?: 0f))
            var y = nor[v * 3 + 1] + k * (ns.tn[v * 3 + 1] - nor[v * 3 + 1] - (slow?.get(1)?.get(v) ?: 0f))
            var z = nor[v * 3 + 2] + k * (ns.tn[v * 3 + 2] - nor[v * 3 + 2] - (slow?.get(2)?.get(v) ?: 0f))
            val l = sqrt(x * x + y * y + z * z).coerceAtLeast(1e-6f); x /= l; y /= l; z /= l
            tn[v * 3] = x; tn[v * 3 + 1] = y; tn[v * 3 + 2] = z
        }
        val conf = FloatArray(nv) { if (use[it]) ns.vis[it] else 0f }
        val h = integrate(m, nor, tn, use, adj, conf, null)
        val hLow = screenedSmooth(h, use, adj, null, mu)
        val edge = if (feather > 0) rings(use, adj, feather) else null
        var rel = 0.0
        for (v in 0 until nv) {
            if (!use[v]) continue
            var dd = maxDisp * tanh((h[v] - hLow[v]) / maxDisp)
            if (edge != null) { val t = edge[v].toFloat() / feather; dd *= t * t * (3 - 2 * t) }
            m.pos[v * 3] += dd * nor[v * 3]; m.pos[v * 3 + 1] += dd * nor[v * 3 + 1]; m.pos[v * 3 + 2] += dd * nor[v * 3 + 2]
            rel += abs(dd)
        }
        return ShadeReport(true, cnt, ns.agreement, "", (rel / cnt).toFloat())
    }

    /**
     * Rilievo dalle normali senza cicatrici. Come [normalDetail], ma: 1) dove la normale della foto è lontanissima da quella del
     * pezzo (fianchi del naso, bordi che si coprono: lì la foto guarda un'altra cosa) conta poco o niente; 2) il peso sfuma da un
     * vertice all'altro; 3) lo spostamento si calcola anche oltre la zona vista, dove la pendenza voluta è quella che c'è già,
     * così si spegne da solo in [GROW] archi invece di fermarsi al bordo.
     */
    fun normalRelief(m: Mesh, nor: FloatArray, adj: Adjacency, fixed: BooleanArray, ns: NormalSample,
                     strength: Float, maxDisp: Float, lowWave: Float = 120f): ShadeReport {
        val nv = m.vCount
        val cnt = (0 until nv).count { ns.vis[it] > 0.02f && !fixed[it] }
        if (cnt < 500) return ShadeReport(false, cnt, 0f, "poche parti visibili nella foto")
        var w = FloatArray(nv) { v ->
            val dot = ns.tn[v * 3] * nor[v * 3] + ns.tn[v * 3 + 1] * nor[v * 3 + 1] + ns.tn[v * 3 + 2] * nor[v * 3 + 2]
            val t = ((dot - FAR_COS) / (NEAR_COS - FAR_COS)).coerceIn(0f, 1f)
            if (fixed[v]) 0f else ns.vis[v] * t * t * (3 - 2 * t)
        }
        // peso morbido: media coi vicini, ma mai più alto di com'era
        val w0 = w; w = w.copyOf()
        repeat(SOFT) {
            val o = FloatArray(nv)
            for (v in 0 until nv) { var a = w[v]; var k = 1; for (q in adj.vStart[v] until adj.vStart[v + 1]) { a += w[adj.vNb[q]]; k++ }; o[v] = min(w0[v], a / k) }
            w = o
        }
        // zona di lavoro: quel che la foto vede più una fascia attorno
        val use = BooleanArray(nv) { w[it] > 0.02f }
        var front = IntList(1024); for (v in 0 until nv) if (use[v]) front.add(v)
        repeat(GROW) {
            val next = IntList(1024)
            for (v in front.toArray()) for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; if (!use[u] && !fixed[u]) { use[u] = true; next.add(u) } }
            front = next
        }
        val tn = FloatArray(nv * 3)
        for (v in 0 until nv) {
            val k = strength * w[v]
            var x = nor[v * 3] + k * (ns.tn[v * 3] - nor[v * 3]); var y = nor[v * 3 + 1] + k * (ns.tn[v * 3 + 1] - nor[v * 3 + 1]); var z = nor[v * 3 + 2] + k * (ns.tn[v * 3 + 2] - nor[v * 3 + 2])
            val l = sqrt(x * x + y * y + z * z).coerceAtLeast(1e-6f); x /= l; y /= l; z /= l
            tn[v * 3] = x; tn[v * 3 + 1] = y; tn[v * 3 + 2] = z
        }
        val h = integrate(m, nor, tn, use, adj, FloatArray(nv) { if (use[it]) max(0.15f, w[it]) else 0f }, null)
        val mu = (2 * Math.PI / lowWave).let { (it * it).toFloat() }
        val low = screenedSmooth(h, use, adj, null, mu)
        val edge = rings(use, adj, GROW / 2)
        val d = FloatArray(nv * 3); var rel = 0.0
        for (v in 0 until nv) {
            if (!use[v]) continue
            val t = edge[v] / (GROW / 2f)
            val dd = maxDisp * tanh((h[v] - low[v]) / maxDisp) * t * t * (3 - 2 * t)
            for (q in 0..2) d[v * 3 + q] = dd * nor[v * 3 + q]
            if (w[v] > 0.02f) rel += abs(dd)
        }
        val sheet = carryBacks(m, nor, adj, w, d)
        // una carrozzeria: tutta lamiera, gli orli si accavallano e di dettaglio non ce n'è. Meglio la forma del motore
        if (sheet > MAX_SHEET) return ShadeReport(false, cnt, 0f, "pezzo di lamiera sottile (${(sheet * 100).toInt()}% della parte vista)")
        untangle(m, adj, d)
        for (v in 0 until nv) if (!fixed[v]) for (q in 0..2) m.pos[v * 3 + q] += d[v * 3 + q]
        return ShadeReport(true, cnt, ns.agreement, if (sheet > 0.01f) "sottile ${(sheet * 100).toInt()}%" else "", (rel / cnt).toFloat())
    }

    /**
     * Parti sottili (lamiere, orecchie, falde): la faccia che la foto vede si sposta e quella dietro la segue dello stesso
     * vettore. Senza, la faccia davanti spinta in dentro usciva dall'altra parte e la lamiera si rovesciava. [d] = spostamenti
     * (xyz per vertice), cambiati sul posto; [w] = quanto la foto vede ogni vertice. Torna la quota sottile di quel che si vede.
     */
    private fun carryBacks(m: Mesh, nor: FloatArray, adj: Adjacency, w: FloatArray, d: FloatArray): Float {
        val nv = m.vCount
        // vertici per cella della griglia (tabella a liste)
        val size = 1 shl 20; val head = IntArray(size) { -1 }; val next = IntArray(nv)
        fun key(x: Float, y: Float, z: Float) = ((floor(x).toInt() * 73856093) xor (floor(y).toInt() * 19349663) xor (floor(z).toInt() * 83492791)) and (size - 1)
        for (v in 0 until nv) { val k = key(m.pos[v * 3], m.pos[v * 3 + 1], m.pos[v * 3 + 2]); next[v] = head[k]; head[k] = v }
        /** Il vertice della faccia opposta dietro a [v], entro [SHEET] celle; -1 = lì è pieno. */
        fun behind(v: Int): Int {
            val nx = nor[v * 3]; val ny = nor[v * 3 + 1]; val nz = nor[v * 3 + 2]
            var s = 0.5f
            while (s <= SHEET) {
                val px = m.pos[v * 3] - s * nx; val py = m.pos[v * 3 + 1] - s * ny; val pz = m.pos[v * 3 + 2] - s * nz
                var best = -1; var bd = 0.9f
                for (a in -1..1) for (b in -1..1) for (c in -1..1) {
                    var u = head[key(px + a, py + b, pz + c)]
                    while (u >= 0) {
                        if (nor[u * 3] * nx + nor[u * 3 + 1] * ny + nor[u * 3 + 2] * nz < -0.3f) {
                            val ex = m.pos[u * 3] - px; val ey = m.pos[u * 3 + 1] - py; val ez = m.pos[u * 3 + 2] - pz
                            val e = sqrt(ex * ex + ey * ey + ez * ez); if (e < bd) { bd = e; best = u }
                        }
                        u = next[u]
                    }
                }
                if (best >= 0) return best
                s += 0.5f
            }
            return -1
        }
        // chi segue (faccia meno vista) prende lo spostamento medio di chi ha davanti
        val sum = FloatArray(nv * 3); val k = FloatArray(nv); val thin = BooleanArray(nv); var any = false
        var seen = 0; var slim = 0
        for (v in 0 until nv) {
            if (w[v] <= 0.05f) continue
            seen++
            val u = behind(v); if (u < 0) continue
            slim++
            thin[v] = true; thin[u] = true
            if (w[u] >= w[v]) continue
            any = true
            for (q in 0..2) sum[u * 3 + q] += w[v] * d[v * 3 + q]; k[u] += w[v]
        }
        val share = slim.toFloat() / max(1, seen)
        if (!any) return share
        // e chi segue ma non è stato centrato da nessuno guarda quelli vicini
        for (v in 0 until nv) if (!thin[v] && w[v] <= 0.05f && behind(v).let { it >= 0 && w[it] > 0.05f }) thin[v] = true
        repeat(3) {
            val fill = IntList(256)
            for (v in 0 until nv) if (thin[v] && k[v] == 0f && w[v] <= 0.05f) for (q in adj.vStart[v] until adj.vStart[v + 1]) if (k[adj.vNb[q]] > 0f) { fill.add(v); break }
            for (v in fill.toArray()) { var kk = 0f; val a = FloatArray(3)
                for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; if (k[u] > 0f) { kk += 1f; for (c in 0..2) a[c] += sum[u * 3 + c] / k[u] } }
                if (kk > 0f) { for (c in 0..2) sum[v * 3 + c] = a[c] / kk * 1e-3f; k[v] = 1e-3f } }
        }
        for (v in 0 until nv) if (k[v] > 0f) for (q in 0..2) d[v * 3 + q] = sum[v * 3 + q] / k[v]
        // l'orlo fra le due facce si raccorda
        repeat(2) {
            val o = d.copyOf()
            for (v in 0 until nv) if (thin[v]) { var c = 1; val a = floatArrayOf(d[v * 3], d[v * 3 + 1], d[v * 3 + 2])
                for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; c++; for (e in 0..2) a[e] += d[u * 3 + e] }
                for (e in 0..2) o[v * 3 + e] = a[e] / c }
            o.copyInto(d)
        }
        return share
    }

    /** Dove lo spostamento [d] ripiegherebbe la superficie su sé stessa (triangoli che si girano) lo si ammorbidisce coi vicini. */
    private fun untangle(m: Mesh, adj: Adjacency, d: FloatArray) {
        val nv = m.vCount
        fun normal(t: Int, moved: Boolean, o: FloatArray) {
            val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val c = m.idx[t * 3 + 2] * 3; val k = if (moved) 1f else 0f
            val ux = m.pos[b] - m.pos[a] + k * (d[b] - d[a]); val uy = m.pos[b + 1] - m.pos[a + 1] + k * (d[b + 1] - d[a + 1]); val uz = m.pos[b + 2] - m.pos[a + 2] + k * (d[b + 2] - d[a + 2])
            val vx = m.pos[c] - m.pos[a] + k * (d[c] - d[a]); val vy = m.pos[c + 1] - m.pos[a + 1] + k * (d[c + 1] - d[a + 1]); val vz = m.pos[c + 2] - m.pos[a + 2] + k * (d[c + 2] - d[a + 2])
            o[0] = uy * vz - uz * vy; o[1] = uz * vx - ux * vz; o[2] = ux * vy - uy * vx
        }
        val p = FloatArray(3); val q = FloatArray(3)
        repeat(12) {
            val bad = BooleanArray(nv); var cnt = 0
            for (t in 0 until m.tCount) {
                normal(t, false, p); normal(t, true, q)
                val dot = p[0] * q[0] + p[1] * q[1] + p[2] * q[2]
                val l = sqrt((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]))
                if (dot < 0.2f * l) { cnt++; for (e in 0..2) { val v = m.idx[t * 3 + e]; bad[v] = true; for (r in adj.vStart[v] until adj.vStart[v + 1]) bad[adj.vNb[r]] = true } }
            }
            if (cnt == 0) return
            val o = d.copyOf()
            for (v in 0 until nv) if (bad[v]) { val n = adj.vStart[v + 1] - adj.vStart[v]; if (n == 0) continue
                for (e in 0..2) { var s = 0f; for (r in adj.vStart[v] until adj.vStart[v + 1]) s += d[adj.vNb[r] * 3 + e]; o[v * 3 + e] = 0.3f * d[v * 3 + e] + 0.7f * s / n } }
            o.copyInto(d)
        }
    }

    private const val MAX_SHEET = 0.4f    // quota di lamiera oltre la quale il rilievo dalle normali non si fa
    private const val SHEET = 5f          // celle: più sottile di così è una lamiera e le due facce si muovono insieme
    private const val FAR_COS = 0.5f      // oltre 60° di differenza la foto guarda un'altra cosa
    private const val NEAR_COS = 0.85f    // entro 32° è dettaglio vero
    private const val SOFT = 6            // passate per sfumare il peso
    private const val GROW = 40           // archi oltre la zona vista in cui il rilievo si spegne

    /** Quanti archi separano ogni vertice usato dal bordo della zona usata (al massimo [limit]); 0 fuori. */
    private fun rings(use: BooleanArray, adj: Adjacency, limit: Int): IntArray {
        val d = IntArray(use.size) { if (use[it]) limit else 0 }
        var front = IntList(1024)
        for (v in use.indices) if (use[v]) for (q in adj.vStart[v] until adj.vStart[v + 1]) if (!use[adj.vNb[q]]) { d[v] = 0; front.add(v); break }
        for (l in 1 until limit) {
            val next = IntList(1024)
            for (v in front.toArray()) for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; if (d[u] > l) { d[u] = l; next.add(u) } }
            front = next
        }
        return d
    }

    /** Normali per vertice dai triangoli (pesate per area), unitarie. */
    fun vertexNormals(m: Mesh): FloatArray {
        val nor = FloatArray(m.pos.size)
        for (t in 0 until m.tCount) {
            val a = m.idx[t * 3]; val b = m.idx[t * 3 + 1]; val c = m.idx[t * 3 + 2]
            val e1x = m.pos[b * 3] - m.pos[a * 3]; val e1y = m.pos[b * 3 + 1] - m.pos[a * 3 + 1]; val e1z = m.pos[b * 3 + 2] - m.pos[a * 3 + 2]
            val e2x = m.pos[c * 3] - m.pos[a * 3]; val e2y = m.pos[c * 3 + 1] - m.pos[a * 3 + 1]; val e2z = m.pos[c * 3 + 2] - m.pos[a * 3 + 2]
            val nx = e1y * e2z - e1z * e2y; val ny = e1z * e2x - e1x * e2z; val nz = e1x * e2y - e1y * e2x
            for (v in intArrayOf(a, b, c)) { nor[v * 3] += nx; nor[v * 3 + 1] += ny; nor[v * 3 + 2] += nz }
        }
        for (v in 0 until m.vCount) {
            val l = sqrt(nor[v * 3] * nor[v * 3] + nor[v * 3 + 1] * nor[v * 3 + 1] + nor[v * 3 + 2] * nor[v * 3 + 2])
            if (l > 1e-12f) { nor[v * 3] /= l; nor[v * 3 + 1] /= l; nor[v * 3 + 2] /= l }
        }
        return nor
    }

    /**
     * Riduzione del rumore della luminosità sulla mesh: ogni punto prende la media pesata dei vicini, con peso basso
     * dove la luminosità salta di netto (bordi veri, disegni). Il rumore del sensore è fine e casuale e si spegne in
     * poche passate; le ombre della forma sono lente e restano.
     */
    internal fun denoiseLum(lum: FloatArray, use: BooleanArray, adj: Adjacency, passes: Int): FloatArray {
        var a = FloatArray(lum.size) { if (use[it]) ln(lum[it]) else 0f }
        var b = a.copyOf()
        // soglia adattata al rumore della foto: differenza tipica fra vicini (mediana), così un rumore forte si media
        // davvero e i salti netti (bordi, disegni: molto più grandi del rumore) restano fuori dalla media
        val diffs = ArrayList<Float>()
        for (v in lum.indices) if (use[v]) for (q in adj.vStart[v] until adj.vStart[v + 1]) {
            val u = adj.vNb[q]; if (u > v && use[u]) diffs.add(abs(a[u] - a[v]))
        }
        val med = if (diffs.isEmpty()) 0f else { diffs.sort(); diffs[diffs.size / 2] }
        val sigma = max(DENOISE_SIGMA, 2.5f * med)
        repeat(passes) {
            for (v in lum.indices) {
                if (!use[v]) { b[v] = a[v]; continue }
                var s = a[v].toDouble(); var w = 1.0
                for (q in adj.vStart[v] until adj.vStart[v + 1]) {
                    val u = adj.vNb[q]; if (!use[u]) continue
                    val d = (a[u] - a[v]) / sigma
                    val wu = exp(-(d * d).toDouble())
                    s += wu * a[u]; w += wu
                }
                b[v] = (s / w).toFloat()
            }
            val t = a; a = b; b = t
        }
        return FloatArray(lum.size) { if (use[it]) exp(a[it]) else lum[it] }
    }

    /**
     * Integrazione delle normali volute (vedi [shadeDetail], passo 4). Incognita: lo spostamento h di ogni vertice
     * lungo la sua normale. Per ogni triangolo la pendenza di h (gradiente lineare sul triangolo) lungo la direzione
     * della luce deve valere quella che dicono le ombre: −(normale voluta − normale di partenza)·d. Di traverso alla
     * luce le ombre non dicono niente: lì decide una continuità debole (ε·|h_u − h_v|² sugli archi). Uno schermo
     * λ·h² tiene ferma la forma. Gradiente coniugato con precondizionatore di Jacobi.
     * Senza ldir (tutte le direzioni note) ogni triangolo dà la pendenza in due direzioni del suo piano.
     */
    internal fun integrate(m: Mesh, nor: FloatArray, tn: FloatArray, use: BooleanArray, adj: Adjacency, conf: FloatArray,
                           ldir: FloatArray? = null): FloatArray {
        val nv = m.vCount; val nt = m.tCount
        // righe: g0 h_a + g1 h_b + g2 h_c = s, peso w (fino a 2 righe per triangolo)
        val rv = IntList(nt * 6); val rg = FloatArray(nt * 6); val rs = FloatArray(nt * 2); val rw = FloatArray(nt * 2)
        var rows = 0
        val gx = FloatArray(3); val gy = FloatArray(3); val gz = FloatArray(3)
        for (t in 0 until nt) {
            val a = m.idx[t * 3]; val b = m.idx[t * 3 + 1]; val c = m.idx[t * 3 + 2]
            if (!use[a] && !use[b] && !use[c]) continue
            val e1x = m.pos[b * 3] - m.pos[a * 3]; val e1y = m.pos[b * 3 + 1] - m.pos[a * 3 + 1]; val e1z = m.pos[b * 3 + 2] - m.pos[a * 3 + 2]
            val e2x = m.pos[c * 3] - m.pos[a * 3]; val e2y = m.pos[c * 3 + 1] - m.pos[a * 3 + 1]; val e2z = m.pos[c * 3 + 2] - m.pos[a * 3 + 2]
            var nx = e1y * e2z - e1z * e2y; var ny = e1z * e2x - e1x * e2z; var nz = e1x * e2y - e1y * e2x
            val a2 = sqrt(nx * nx + ny * ny + nz * nz)           // doppia area
            if (a2 < 1e-8f) continue
            nx /= a2; ny /= a2; nz /= a2
            // ∇φ_i = N × (lato opposto a i, in verso antiorario) / (2A)
            val vs = intArrayOf(a, b, c)
            for (i in 0..2) {
                val p = vs[(i + 1) % 3]; val q = vs[(i + 2) % 3]
                val ex = m.pos[q * 3] - m.pos[p * 3]; val ey = m.pos[q * 3 + 1] - m.pos[p * 3 + 1]; val ez = m.pos[q * 3 + 2] - m.pos[p * 3 + 2]
                gx[i] = (ny * ez - nz * ey) / a2; gy[i] = (nz * ex - nx * ez) / a2; gz[i] = (nx * ey - ny * ex) / a2
            }
            // inclinazione voluta media del triangolo
            var tx = 0f; var ty = 0f; var tz = 0f; var cf = 0f
            for (v in vs) { tx += tn[v * 3] - nor[v * 3]; ty += tn[v * 3 + 1] - nor[v * 3 + 1]; tz += tn[v * 3 + 2] - nor[v * 3 + 2]; cf += conf[v] }
            tx /= 3; ty /= 3; tz /= 3; cf /= 3
            val w = 0.5f * a2 * max(0.05f, cf)
            fun row(dx: Float, dy: Float, dz: Float) {
                // direzione nel piano del triangolo
                val dn = dx * nx + dy * ny + dz * nz
                var ux = dx - dn * nx; var uy = dy - dn * ny; var uz = dz - dn * nz
                val ul = sqrt(ux * ux + uy * uy + uz * uz); if (ul < 1e-4f) return
                ux /= ul; uy /= ul; uz /= ul
                for (i in 0..2) { rv.add(vs[i]); rg[rows * 3 + i] = gx[i] * ux + gy[i] * uy + gz[i] * uz }
                // la normale si inclina verso −∇h: pendenza voluta = −inclinazione lungo u
                rs[rows] = -(tx * ux + ty * uy + tz * uz); rw[rows] = w
                rows++
            }
            if (ldir != null) {
                var dx = 0f; var dy = 0f; var dz = 0f
                for (v in vs) { dx += ldir[v * 3]; dy += ldir[v * 3 + 1]; dz += ldir[v * 3 + 2] }
                if (dx * dx + dy * dy + dz * dz > 1e-6f) row(dx, dy, dz)
            } else {
                row(e1x, e1y, e1z)
                row(ny * e1z - nz * e1y, nz * e1x - nx * e1z, nx * e1y - ny * e1x)
            }
        }
        var wMean = 0.0; for (r in 0 until rows) wMean += rw[r]; wMean /= max(rows, 1)
        val eps = (SMOOTH * wMean).toFloat(); val lam = (SCREEN * wMean).toFloat()
        val rvA = rv.toArray()
        fun mul(x: FloatArray, out: FloatArray) {
            for (v in 0 until nv) out[v] = if (use[v]) lam * x[v] else 0f
            for (r in 0 until rows) {
                var s = 0f
                for (i in 0..2) { val v = rvA[r * 3 + i]; if (use[v]) s += rg[r * 3 + i] * x[v] }
                s *= rw[r]
                for (i in 0..2) { val v = rvA[r * 3 + i]; if (use[v]) out[v] += rg[r * 3 + i] * s }
            }
            for (v in 0 until nv) {
                if (!use[v]) continue
                var s = 0f
                for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; s += x[v] - (if (use[u]) x[u] else 0f) }
                out[v] += eps * s
            }
        }
        val rhs = FloatArray(nv)
        val diag = FloatArray(nv) { v -> if (use[v]) lam + eps * (adj.vStart[v + 1] - adj.vStart[v]) else 1f }
        for (r in 0 until rows) for (i in 0..2) {
            val v = rvA[r * 3 + i]; if (!use[v]) continue
            rhs[v] += rw[r] * rg[r * 3 + i] * rs[r]; diag[v] += rw[r] * rg[r * 3 + i] * rg[r * 3 + i]
        }
        val x = FloatArray(nv); val r = rhs.copyOf(); val z = FloatArray(nv) { r[it] / diag[it] }; val p = z.copyOf(); val ap = FloatArray(nv)
        var rz = 0.0; for (v in 0 until nv) rz += r[v].toDouble() * z[v]
        val r0 = sqrt(r.sumOf { (it * it).toDouble() }).coerceAtLeast(1e-20)
        for (it in 0 until CG_ITERS) {
            mul(p, ap)
            var pap = 0.0; for (v in 0 until nv) pap += p[v].toDouble() * ap[v]
            if (pap <= 1e-30) break
            val alpha = (rz / pap).toFloat()
            var rr = 0.0
            for (v in 0 until nv) { x[v] += alpha * p[v]; r[v] -= alpha * ap[v]; rr += r[v].toDouble() * r[v] }
            if (sqrt(rr) < 1e-5 * r0) break
            var rzNew = 0.0
            for (v in 0 until nv) { z[v] = r[v] / diag[v]; rzNew += r[v].toDouble() * z[v] }
            val beta = (rzNew / rz).toFloat(); rz = rzNew
            for (v in 0 until nv) p[v] = z[v] + beta * p[v]
        }
        for (v in 0 until nv) if (!use[v] || !x[v].isFinite()) x[v] = 0f
        return x
    }

    // tarature dello shape-from-shading (provate sulla sfera con bozzi e strisce di colore di SculptTest)
    private const val CHROMA_SIGMA = 0.05f      // differenza di colore oltre la quale due vicini sono «altro materiale»
    private const val DENOISE_SIGMA = 0.08f     // soglia minima (log) oltre cui un vicino quasi non entra nella media
    private const val LOG_JUMP_SIGMA = 0.12f    // salto di luminosità fra vicini (log) che è bordo di disegno, non ombra
    // filtri di Poisson schermati: μ = (2π/λ)², λ = lunghezza d'onda (in archi) oltre la quale si considera «lento».
    private const val ALBEDO_MU = 1e-4f         // albedo quasi costante dentro ogni zona dello stesso colore (λ ≈ 600)
    private const val LOWPASS_MU = 0.02f        // rilievo più largo di ~45 archi è forma, non dettaglio: lo decide il motore
    private const val SCREEN = 2e-4             // schermo di Poisson: quanto si tiene ferma la forma
    private const val CG_ITERS = 600
    private const val SMOOTH = 0.02             // continuità debole: decide la pendenza dove le ombre non la dicono

    private fun pred(c: DoubleArray, nor: FloatArray, v: Int) =
        c[0] + c[1] * nor[v * 3] + c[2] * nor[v * 3 + 1] + c[3] * nor[v * 3 + 2]

    /**
     * Filtro passa-basso «schermato»: risolve (μ·I + L_w)·x = μ·a sui vertici use (L_w = laplaciano coi pesi w fra
     * vicini, come adj.vNb; null = tutti 1). Con μ piccolo x è quasi costante dentro ogni zona separata dai bordi.
     * Gradiente coniugato con precondizionatore di Jacobi.
     */
    private fun screenedSmooth(a: FloatArray, use: BooleanArray, adj: Adjacency, w: FloatArray?, mu: Float, iters: Int = 600): FloatArray {
        val n = a.size
        val diag = FloatArray(n) { v ->
            if (!use[v]) 1f else {
                var d = mu
                for (q in adj.vStart[v] until adj.vStart[v + 1]) if (use[adj.vNb[q]]) d += w?.get(q) ?: 1f
                d
            }
        }
        fun mul(x: FloatArray, out: FloatArray) {
            for (v in 0 until n) {
                if (!use[v]) { out[v] = 0f; continue }
                var s = diag[v] * x[v]
                for (q in adj.vStart[v] until adj.vStart[v + 1]) { val u = adj.vNb[q]; if (use[u]) s -= (w?.get(q) ?: 1f) * x[u] }
                out[v] = s
            }
        }
        // si parte dal dato: con μ piccolo la soluzione è vicina alla media, il CG fa il resto
        val x = FloatArray(n) { if (use[it]) a[it] else a[it] }
        val r = FloatArray(n); val ap = FloatArray(n)
        mul(x, ap)
        for (v in 0 until n) r[v] = if (use[v]) mu * a[v] - ap[v] else 0f
        val z = FloatArray(n) { r[it] / diag[it] }; val p = z.copyOf()
        var rz = 0.0; for (v in 0 until n) rz += r[v].toDouble() * z[v]
        var b0 = 0.0; for (v in 0 until n) if (use[v]) b0 += (mu * a[v]).toDouble().let { it * it }
        val tol = 1e-10 * b0.coerceAtLeast(1e-30)
        for (it in 0 until iters) {
            mul(p, ap)
            var pap = 0.0; for (v in 0 until n) pap += p[v].toDouble() * ap[v]
            if (pap <= 1e-30) break
            val alpha = (rz / pap).toFloat()
            var rr = 0.0
            for (v in 0 until n) { x[v] += alpha * p[v]; r[v] -= alpha * ap[v]; rr += r[v].toDouble() * r[v] }
            if (rr < tol) break
            var rzNew = 0.0
            for (v in 0 until n) { z[v] = r[v] / diag[v]; rzNew += r[v].toDouble() * z[v] }
            val beta = (rzNew / rz).toFloat(); rz = rzNew
            for (v in 0 until n) p[v] = z[v] + beta * p[v]
        }
        return x
    }

    /** Media fra vicini visibili, ripetuta; w (per coppia, come adj.vNb) frena la media attraverso i bordi. */
    private fun smoothWeighted(a: FloatArray, use: BooleanArray, adj: Adjacency, w: FloatArray?, iters: Int): FloatArray {
        var cur = a.copyOf(); var nxt = FloatArray(a.size)
        repeat(iters) {
            for (v in a.indices) {
                if (!use[v]) { nxt[v] = cur[v]; continue }
                var s = cur[v]; var k = 1f
                for (q in adj.vStart[v] until adj.vStart[v + 1]) {
                    val u = adj.vNb[q]; if (!use[u]) continue
                    val ww = w?.get(q) ?: 1f
                    s += ww * cur[u]; k += ww
                }
                nxt[v] = s / k
            }
            val t = cur; cur = nxt; nxt = t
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
