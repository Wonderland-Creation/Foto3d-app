package it.nik.foto3d.mesh

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.roundToInt

/** Quale direzione del modello generato diventa "su" (asse Z di stampa). */
enum class Up(val label: String, val axis: Int, val sign: Int) {
    PZ("+Z", 2, 1), NZ("−Z", 2, -1), PY("+Y", 1, 1), NY("−Y", 1, -1), PX("+X", 0, 1), NX("−X", 0, -1);

    /** Rotazione proprie (det = +1): da coordinate del modello a coordinate di stampa. */
    fun map(x: Float, y: Float, z: Float, out: FloatArray) {
        when (this) {
            PZ -> { out[0] = x; out[1] = y; out[2] = z }
            NZ -> { out[0] = x; out[1] = -y; out[2] = -z }
            PY -> { out[0] = x; out[1] = -z; out[2] = y }
            NY -> { out[0] = x; out[1] = z; out[2] = -y }
            PX -> { out[0] = -z; out[1] = y; out[2] = x }
            NX -> { out[0] = z; out[1] = y; out[2] = -x }
        }
    }

    /** Asse del modello che finisce su X, Y, Z di stampa. */
    fun inputAxisOf(outAxis: Int): Int = when (outAxis) {
        2 -> axis
        0 -> if (this == PX || this == NX) 2 else 0
        else -> if (this == PY || this == NY) 2 else 1
    }
}

data class PrintParams(
    val dimMm: Float?,          // quota reale, null = lato più lungo a 80 mm
    val dimAxis: String,        // altezza | larghezza | profondita | max
    val flatBase: Boolean,
    val cutMm: Float,
    val up: Up,
)

data class PrintResult(
    val mesh: Mesh,             // in mm, Z su, appoggiata su z = 0, colori se disponibili
    val dimsMm: FloatArray,
    val volumeCm3: Double,
    val warnings: List<String>,
    /** Da coordinate modello (xyz piatti) a coordinate di stampa: per aggiungere parti rifatte a parte. */
    val toPrint: (FloatArray) -> FloatArray = { it },
    /** Gli stessi vertici di [mesh] in coordinate del modello: per confrontare il pezzo finito con le foto. */
    val world: FloatArray = FloatArray(0),
)

object Printable {
    const val DEFAULT_MAX_MM = 80f
    // molto negativo: i vertici della base cadono esattamente sul piano di taglio
    private const val OUT = -1e6f
    // rilievo dalle normali: larghezza (in archi, con la griglia a 257) oltre la quale decide il motore, un giro per numero. Misurato sul banco
    private val RELIEF_WAVES = floatArrayOf(60f, 30f)

    /**
     * field = densità grezza del modello (n³), thr = soglia superficie, radius = semi-lato del cubo in coordinate modello.
     * colorFn riceve i punti in coordinate modello (xyz piatti) e restituisce rgb per punto.
     */
    /**
     * Toglie fili e aghi: parti spesse 1–2 celle che sporgono dal corpo (tipico: un filo sopra la testa).
     * Apertura morfologica (erosione + dilatazione): quello che sparisce è «sottile». Si toglie un gruppo sottile solo
     * se sporge, cioè se poche delle sue celle toccano il corpo rimasto; i bordi sottili che stanno su tutta la
     * superficie (orecchie, spigoli) toccano il corpo dappertutto e restano. Torna le celle tolte.
     */
    private fun removeSpikes(g: FloatArray, n: Int): Int {
        val N = g.size
        val nb = intArrayOf(1, -1, n, -n, n * n, -n * n)
        fun inner(q: Int): Boolean { val i = q % n; val j = (q / n) % n; val k = q / (n * n); return i in 1 until n - 1 && j in 1 until n - 1 && k in 1 until n - 1 }
        val ero = BooleanArray(N)
        for (q in 0 until N) if (g[q] > 0 && inner(q)) { var all = true; for (d in nb) if (g[q + d] <= 0) { all = false; break }; ero[q] = all }
        val open = BooleanArray(N)
        for (q in 0 until N) if (ero[q]) { open[q] = true; for (d in nb) open[q + d] = true }
        val seen = BooleanArray(N)
        var removed = 0
        val total = g.count { it > 0 }
        var st = IntArray(1 shl 16)
        val comp = ArrayList<Int>()
        for (s0 in 0 until N) {
            if (seen[s0] || g[s0] <= 0 || open[s0]) continue
            comp.clear(); var sp = 0; st[sp++] = s0; seen[s0] = true
            var touching = 0
            while (sp > 0) {
                val q = st[--sp]; comp.add(q)
                if (!inner(q)) continue
                var t = false
                for (d in nb) {
                    val r = q + d
                    if (open[r]) t = true
                    if (!seen[r] && g[r] > 0 && !open[r]) {
                        seen[r] = true
                        if (sp == st.size) st = st.copyOf(st.size * 2)
                        st[sp++] = r
                    }
                }
                if (t) touching++
            }
            // filo/ago: almeno 12 celle, meno di un quarto tocca il corpo. Un pezzo grande non è un filo: è una lamiera o un
            // vestito sottile, e toglierlo lasciava il modello a pezzi (o «Superficie vuota» quando era tutto così)
            if (comp.size >= 12 && comp.size < total / 50 && touching < comp.size / 4) {
                for (q in comp) g[q] = -0.5f
                removed += comp.size
            }
        }
        return removed
    }

    fun build(
        field: FloatArray, n: Int, thr: Float, radius: Float, p: PrintParams,
        colorFn: ((FloatArray) -> FloatArray)?, progress: (String, Float) -> Unit,
        densityFn: ((FloatArray) -> FloatArray)? = null,
        /** «Scalpello»: normali vere dal campo + spigoli vivi (serve densityFn). */
        sculpt: Boolean = false,
        /** Dettaglio dalla foto: dai punti (coordinate modello) luminosità, visibilità e colore per punto, o null. */
        shadeFn: ((FloatArray) -> ShadeSample?)? = null,
        shadeStrength: Float = 0.6f,
        /** Dettaglio dalla foto: disegni e scritte non diventano rilievo. */
        shadeExclude: Boolean = true,
        /** Dettaglio dalla foto: passate di riduzione del rumore (0 = spento). */
        shadeDenoise: Int = 0,
        /** Rilievo dalle normali stimate dalla rete: (punti nel modello, normali della mesh) → normali volute, o null. */
        normalFn: ((FloatArray, FloatArray) -> NormalSample?)? = null,
        normalStrength: Float = 1f,
        /** spostamento massimo del rilievo dalle normali, in mm sul pezzo stampato */
        normalMaxMm: Float = 1.2f,
        /** Chiamata una volta con la superficie rifinita (punti nel modello, normali), prima di rilievo e colori. */
        surfaceFn: ((FloatArray, FloatArray) -> Unit)? = null,
        /** Dopo [surfaceFn] e prima del rilievo: i vertici (punti nel modello) spostati, stessi triangoli, o null. */
        moveFn: ((FloatArray, IntArray) -> FloatArray?)? = null,
        /** Parte riempita da [Shells]: il motore lì direbbe «vuoto», la rifinitura deve sapere che è pieno. */
        solidFn: ((FloatArray) -> BooleanArray)? = null,
    ): PrintResult {
        val warnings = ArrayList<String>()
        val g = FloatArray(field.size) { field[it] - thr }

        // 1. bordi sempre fuori -> superficie chiusa
        forEachBorder(n) { g[it] = minOf(g[it], -1f) }

        // 2. tieni solo i corpi principali, riempi le cavità interne
        progress("Pulizia del volume…", 0f)
        val removed = keepMainBodies(g, n)
        if (removed < 0) throw IllegalStateException("Nessun oggetto riconosciuto nella foto.")
        if (removed > 0) warnings.add("Rimossi $removed frammenti staccati.")
        val spikes = removeSpikes(g, n)
        if (spikes > 0) warnings.add("Tolti fili e punte sottili sporgenti ($spikes celle).")
        val filled = fillCavities(g, n)
        if (filled > 0) warnings.add("Riempite cavità interne chiuse.")

        // 3. ingombro in celle e stima dei mm per cella
        val (bmin, bmax) = occupiedBox(g, n)
        val extOut = FloatArray(3) { (bmax[p.up.inputAxisOf(it)] - bmin[p.up.inputAxisOf(it)] + 1).toFloat() }
        val (target, refCells) = targetAndRef(p, extOut)
        val mmPerCell = target / refCells

        // 4. base piana: tutto ciò che sta sotto il piano di taglio diventa "fuori"
        var baseLevel = Float.NaN
        if (p.flatBase) {
            val a = p.up.axis
            val cutCells = maxOf(1, ceil(p.cutMm / mmPerCell).roundToInt())
            val span = bmax[a] - bmin[a]
            if (cutCells < span / 2) {
                val L = if (p.up.sign > 0) bmin[a] + cutCells else bmax[a] - cutCells
                forEachSample(n) { i, j, k, idx ->
                    val c = when (a) { 0 -> i; 1 -> j; else -> k }
                    if ((p.up.sign > 0 && c < L) || (p.up.sign < 0 && c > L)) g[idx] = OUT
                }
                baseLevel = L.toFloat()
            } else warnings.add("Taglio della base troppo alto per questo oggetto: saltato.")
        }

        // 5. superficie
        progress("Costruzione della superficie…", 0.1f)
        val mesh = SurfaceNets.build(g, n) { progress("Costruzione della superficie…", 0.1f + it * 0.5f) }
        if (mesh.tCount == 0) throw IllegalStateException("Superficie vuota.")

        // 6. base esattamente piana + levigatura (la base resta piana)
        val fixed = BooleanArray(mesh.vCount)
        if (!baseLevel.isNaN()) {
            val a = p.up.axis
            for (v in 0 until mesh.vCount) {
                if (abs(mesh.pos[v * 3 + a] - baseLevel) < 0.15f) { mesh.pos[v * 3 + a] = baseLevel; fixed[v] = true }
            }
        }
        progress("Levigatura…", 0.62f)
        if (densityFn != null) {
            // levigatura leggera per togliere la scalettatura della griglia, poi ogni vertice torna sulla
            // superficie VERA chiedendo al modello la densità lungo la normale: dettagli più fini della griglia
            taubin(mesh, if (sculpt) 2 else 3, fixed, p.up.axis)
            progress("Rifinitura sulla superficie vera…", 0.66f)
            runCatching { refine(mesh, fixed, n, thr, radius, densityFn, p, baseLevel, solidFn, if (solidFn != null) 2.5f * Shells.slope(field, n) else 0f) }
                .onFailure { warnings.add("Rifinitura saltata: ${it.message}") }
            // con lo scalpello niente levigatura finale: cancellerebbe proprio gli spigoli e i dettagli appena ripresi
            if (sculpt) runCatching { sculptPass(mesh, fixed, n, thr, radius, densityFn, shadeFn, shadeStrength, shadeExclude, shadeDenoise, p, baseLevel, warnings, progress, mmPerCell) }
                .onFailure { warnings.add("Scalpello saltato: ${it.message}"); taubin(mesh, 1, fixed, p.up.axis) }
            else taubin(mesh, 1, fixed, p.up.axis)
        } else taubin(mesh, 6, fixed, p.up.axis)

        // 6b. rilievo dalle normali della rete (ponte delle normali): dettaglio vero di viso, pieghe, capelli
        val toW: (Float) -> Float = { c -> -radius + 2f * radius * c / (n - 1) }
        if (surfaceFn != null) runCatching {
            progress("Allineo la foto alla superficie…", 0.72f)
            surfaceFn(FloatArray(mesh.pos.size) { toW(mesh.pos[it]) }, Sculpt.vertexNormals(mesh))
        }.onFailure { warnings.add("Allineamento fine della foto saltato: ${it.message}") }
        if (moveFn != null) runCatching {
            moveFn(FloatArray(mesh.pos.size) { toW(mesh.pos[it]) }, mesh.idx)?.let { w ->
                for (v in 0 until mesh.vCount) if (!fixed[v]) for (a in 0..2) mesh.pos[v * 3 + a] = (w[v * 3 + a] + radius) * (n - 1) / (2f * radius)
            }
        }.onFailure { if (it is kotlin.coroutines.cancellation.CancellationException) throw it; warnings.add("Lineamenti: correzione saltata (${it.message}).") }
        if (normalFn != null) runCatching {
            progress("Rilievo dalle normali della foto…", 0.73f)
            val adj = Sculpt.adjacency(mesh)
            val maxCells = (normalMaxMm / mmPerCell).coerceIn(1.5f, 8f)
            var points = 0; var agree = 0f; var relief = 0f; var note = ""
            // due giri: il primo mette a posto fronte, guance, pieghe larghe; il secondo, sulla superficie già corretta, il dettaglio
            for (wave in RELIEF_WAVES) {
                val nor = Sculpt.vertexNormals(mesh)
                val ns = normalFn(FloatArray(mesh.pos.size) { toW(mesh.pos[it]) }, nor)
                if (ns == null) { note = "la sagoma del modello non combacia abbastanza con la foto"; break }
                if (ns.agreement < 0.5f) { note = "le normali della rete non vanno d'accordo con la forma (accordo ${(ns.agreement * 100).roundToInt()}%)"; break }
                val rep = Sculpt.normalRelief(mesh, nor, adj, fixed, ns, normalStrength, maxCells, wave * n / 257f)
                if (!rep.used) { note = rep.note; break }
                if (points == 0) agree = ns.agreement
                points = rep.vertices; relief += rep.relief * mmPerCell
                // la base resta piana: nessun vertice sotto il piano di taglio
                if (!baseLevel.isNaN()) {
                    val a = p.up.axis
                    for (v in 0 until mesh.vCount) {
                        if (p.up.sign > 0 && mesh.pos[v * 3 + a] < baseLevel) mesh.pos[v * 3 + a] = baseLevel
                        if (p.up.sign < 0 && mesh.pos[v * 3 + a] > baseLevel) mesh.pos[v * 3 + a] = baseLevel
                    }
                }
            }
            warnings.add(if (points > 0) "Rilievo dalle normali della foto (IA) su $points punti, accordo con la forma " +
                "${(agree * 100).roundToInt()}%" + String.format(java.util.Locale.ITALIAN, ", spostamento medio %.2f mm.", relief)
                else "Rilievo dalle normali saltato: $note.")
        }.onFailure { warnings.add("Rilievo dalle normali saltato: ${it.message}") }

        // 7. colori (coordinate modello)
        val world = FloatArray(mesh.pos.size) { -radius + 2f * radius * mesh.pos[it] / (n - 1) }
        if (colorFn != null) {
            progress("Colori…", 0.75f)
            runCatching { mesh.col = colorFn(world) }
        }

        // 8. orientamento, scala in mm, appoggio su z = 0 centrato
        progress("Scala e orientamento…", 0.9f)
        val out = FloatArray(world.size)
        val tmp = FloatArray(3)
        for (v in 0 until mesh.vCount) {
            p.up.map(world[v * 3], world[v * 3 + 1], world[v * 3 + 2], tmp)
            frontToMinusY(p.up, tmp)
            out[v * 3] = tmp[0]; out[v * 3 + 1] = tmp[1]; out[v * 3 + 2] = tmp[2]
        }
        val res = Mesh(out, mesh.idx, mesh.col)
        val ext = res.extents()
        val (tgt, ref) = targetAndRef(p, ext)
        val s = tgt / ref
        val (mn, mx) = res.bounds()
        val cx = (mn[0] + mx[0]) / 2; val cy = (mn[1] + mx[1]) / 2
        for (v in 0 until res.vCount) {
            out[v * 3] = (out[v * 3] - cx) * s
            out[v * 3 + 1] = (out[v * 3 + 1] - cy) * s
            out[v * 3 + 2] = (out[v * 3 + 2] - mn[2]) * s
        }
        if (p.dimMm == null) warnings.add("Nessuna quota indicata: lato più lungo portato a ${DEFAULT_MAX_MM.toInt()} mm.")
        progress("Fatto", 1f)
        val up = p.up; val mz = mn[2]
        val toPrint: (FloatArray) -> FloatArray = { w ->
            val o = FloatArray(w.size); val t = FloatArray(3)
            for (v in 0 until w.size / 3) {
                up.map(w[v * 3], w[v * 3 + 1], w[v * 3 + 2], t)
                frontToMinusY(up, t)
                o[v * 3] = (t[0] - cx) * s; o[v * 3 + 1] = (t[1] - cy) * s; o[v * 3 + 2] = (t[2] - mz) * s
            }
            o
        }
        return PrintResult(res, res.extents(), res.volume() / 1000.0, warnings, toPrint, world)
    }

    private fun targetAndRef(p: PrintParams, extOut: FloatArray): Pair<Float, Float> {
        val dim = p.dimMm
        if (dim == null || dim <= 0f) return DEFAULT_MAX_MM to extOut.max()
        val ref = when (p.dimAxis) {
            "larghezza" -> extOut[0]; "profondita" -> extOut[1]; "altezza" -> extOut[2]; else -> extOut.max()
        }
        return dim to maxOf(ref, 1e-6f)
    }

    // ------------------------------------------------ operazioni sul volume
    internal inline fun forEachSample(n: Int, fn: (Int, Int, Int, Int) -> Unit) {
        var idx = 0
        for (k in 0 until n) for (j in 0 until n) for (i in 0 until n) { fn(i, j, k, idx); idx++ }
    }

    internal inline fun forEachBorder(n: Int, fn: (Int) -> Unit) {
        forEachSample(n) { i, j, k, idx ->
            if (i == 0 || j == 0 || k == 0 || i == n - 1 || j == n - 1 || k == n - 1) fn(idx)
        }
    }

    /**
     * Toglie subito dal volume (sul posto) i frammenti staccati: poche celle vaganti dietro o davanti al soggetto ingannano chi,
     * prima della superficie, legge dove comincia e dove finisce la forma (guida, testa).
     */
    fun dropSpecks(field: FloatArray, n: Int, thr: Float): Int {
        for (q in field.indices) field[q] -= thr
        // anche se la memoria non basta il volume torna com'era
        return try { keepMainBodies(field, n) } finally { for (q in field.indices) field[q] += thr }
    }

    /** Componenti connesse (6-vicini) dei campioni interni: elimina quelle < 2% del totale. Ritorna quante, -1 se vuoto. */
    internal fun keepMainBodies(g: FloatArray, n: Int): Int {
        val label = IntArray(g.size)
        val sizes = ArrayList<Int>()
        val stack = IntArray(g.size)
        for (s in g.indices) {
            if (g[s] <= 0f || label[s] != 0) continue
            val id = sizes.size + 1
            var top = 0; var count = 0
            stack[top++] = s; label[s] = id
            while (top > 0) {
                val p = stack[--top]; count++
                val i = p % n; val j = (p / n) % n; val k = p / (n * n)
                if (i > 0) push(p - 1, id, g, label, stack, top).also { top = it }
                if (i < n - 1) push(p + 1, id, g, label, stack, top).also { top = it }
                if (j > 0) push(p - n, id, g, label, stack, top).also { top = it }
                if (j < n - 1) push(p + n, id, g, label, stack, top).also { top = it }
                if (k > 0) push(p - n * n, id, g, label, stack, top).also { top = it }
                if (k < n - 1) push(p + n * n, id, g, label, stack, top).also { top = it }
            }
            sizes.add(count)
        }
        if (sizes.isEmpty()) return -1
        val total = sizes.sum()
        val keep = BooleanArray(sizes.size + 1) { it > 0 && sizes[it - 1] >= 0.02 * total }
        var removed = 0
        for (id in 1..sizes.size) if (!keep[id]) removed++
        if (removed > 0) for (s in g.indices) if (label[s] > 0 && !keep[label[s]]) g[s] = -1f
        return removed
    }

    private fun push(q: Int, id: Int, g: FloatArray, label: IntArray, stack: IntArray, top: Int): Int {
        if (g[q] > 0f && label[q] == 0) { label[q] = id; stack[top] = q; return top + 1 }
        return top
    }

    /** Ciò che è "fuori" ma non raggiungibile dal bordo è una cavità chiusa: la riempie. */
    private fun fillCavities(g: FloatArray, n: Int): Int {
        val seen = BooleanArray(g.size)
        val stack = IntArray(g.size)
        var top = 0
        forEachBorder(n) { if (g[it] <= 0f && !seen[it]) { seen[it] = true; stack[top++] = it } }
        while (top > 0) {
            val p = stack[--top]
            val i = p % n; val j = (p / n) % n; val k = p / (n * n)
            fun visit(q: Int) { if (!seen[q] && g[q] <= 0f) { seen[q] = true; stack[top++] = q } }
            if (i > 0) visit(p - 1); if (i < n - 1) visit(p + 1)
            if (j > 0) visit(p - n); if (j < n - 1) visit(p + n)
            if (k > 0) visit(p - n * n); if (k < n - 1) visit(p + n * n)
        }
        var filled = 0
        for (s in g.indices) if (g[s] <= 0f && !seen[s]) { g[s] = 1f; filled++ }
        return filled
    }

    private fun occupiedBox(g: FloatArray, n: Int): Pair<IntArray, IntArray> {
        val mn = intArrayOf(n, n, n); val mx = intArrayOf(-1, -1, -1)
        forEachSample(n) { i, j, k, idx ->
            if (g[idx] > 0f) {
                if (i < mn[0]) mn[0] = i; if (i > mx[0]) mx[0] = i
                if (j < mn[1]) mn[1] = j; if (j > mx[1]) mx[1] = j
                if (k < mn[2]) mn[2] = k; if (k > mx[2]) mx[2] = k
            }
        }
        return mn to mx
    }

    /**
     * TripoSR guarda la foto dall'asse +X (destra della foto = +Y): si ruota di 90° attorno a Z così il davanti
     * del modello guarda −Y, come nei modelli del Mac (serve a Componi e ai programmi di stampa).
     * Solo con l'orientamento normale (Z in su); se l'utente ha scelto un altro «su» si lascia com'è.
     */
    private fun frontToMinusY(up: Up, t: FloatArray) {
        if (up != Up.PZ) return
        val x = t[0]; t[0] = t[1]; t[1] = -x
    }

    // ------------------------------------------------ rifinitura sulla superficie vera
    /**
     * Per ogni vertice: densità del modello in 7 punti lungo la normale (±1,5 celle), si trova dove la densità
     * attraversa la soglia più vicino al vertice e lo si sposta lì. Precisione sotto la cella della griglia.
     */
    private fun refine(m: Mesh, fixed: BooleanArray, n: Int, thr: Float, radius: Float,
                       densityFn: (FloatArray) -> FloatArray, p: PrintParams, baseLevel: Float,
                       solidFn: ((FloatArray) -> BooleanArray)? = null, crestMin: Float = 0f) {
        val nv = m.vCount
        val nor = FloatArray(nv * 3)
        for (t in 0 until m.tCount) {
            val a = m.idx[t * 3] * 3; val b = m.idx[t * 3 + 1] * 3; val c = m.idx[t * 3 + 2] * 3
            val ux = m.pos[b] - m.pos[a]; val uy = m.pos[b + 1] - m.pos[a + 1]; val uz = m.pos[b + 2] - m.pos[a + 2]
            val vx = m.pos[c] - m.pos[a]; val vy = m.pos[c + 1] - m.pos[a + 1]; val vz = m.pos[c + 2] - m.pos[a + 2]
            val nx = uy * vz - uz * vy; val ny = uz * vx - ux * vz; val nz = ux * vy - uy * vx
            for (q in intArrayOf(a, b, c)) { nor[q] += nx; nor[q + 1] += ny; nor[q + 2] += nz }
        }
        val offs = floatArrayOf(-1.5f, -1f, -0.5f, 0f, 0.5f, 1f, 1.5f)
        val ns = offs.size
        val scale = 2f * radius / (n - 1)
        val batch = 40000  // vertici per blocco: limita la memoria
        val loose = FloatArray(if (solidFn != null) nv else 0); val top = FloatArray(1)
        /** Cima della cresta attorno al passo [last] (profilo a tenda, passi di mezza cella), se arriva almeno a [low]; o NaN. */
        fun crest(d: FloatArray, base: Int, ns: Int, last: Int, low: Float, top: FloatArray): Float {
            var c = -1
            for (k in maxOf(1, last - 2)..minOf(ns - 2, last + 3)) { val f = d[base + k]
                if (f > low && f >= d[base + k - 1] && f >= d[base + k + 1] && (c < 0 || f > d[base + c])) c = k }
            if (c < 0) return Float.NaN
            val lo = d[base + c - 1]; val hi = d[base + c + 1]; val m = d[base + c] - minOf(lo, hi)
            val t = if (m > 1e-6f) ((hi - lo) / (2f * m)).coerceIn(-0.5f, 0.5f) else 0f
            top[0] = d[base + c] + m * abs(t)
            return offs[c] + 0.5f * t
        }
        var v0 = 0
        while (v0 < nv) {
            val v1 = minOf(nv, v0 + batch)
            val pts = FloatArray((v1 - v0) * ns * 3)
            for (v in v0 until v1) {
                val l = kotlin.math.sqrt(nor[v * 3] * nor[v * 3] + nor[v * 3 + 1] * nor[v * 3 + 1] + nor[v * 3 + 2] * nor[v * 3 + 2])
                if (l > 1e-12f) { nor[v * 3] /= l; nor[v * 3 + 1] /= l; nor[v * 3 + 2] /= l }
                for (k in 0 until ns) {
                    val q = ((v - v0) * ns + k) * 3
                    for (a in 0..2) pts[q + a] = -radius + scale * (m.pos[v * 3 + a] + offs[k] * nor[v * 3 + a])
                }
            }
            val d = densityFn(pts)
            val sol = solidFn?.invoke(pts)
            for (v in v0 until v1) {
                if (fixed[v]) continue
                val base = (v - v0) * ns
                if (sol != null) {
                    // buccia riempita: dal pieno alla parete vera (al massimo una cella e mezza più fuori) è tutto pieno
                    var last = -1
                    for (k in 0 until ns) if (sol[base + k]) last = k
                    if (last >= 0) {
                        var wall = if (d[base + last] > thr) last else -1
                        for (k in last + 1..minOf(ns - 1, last + 3)) if (d[base + k] > thr) wall = k
                        if (wall < 0) {
                            // parete così sottile che il campo non arriva alla soglia: la superficie sta sulla cresta, non sul nodo
                            // pieno più vicino (che farebbe gradini di mezza cella accanto ai punti dove la soglia c'è)
                            val t = crest(d, base, ns, last, thr - crestMin, top)
                            if (!t.isNaN()) for (a in 0..2) m.pos[v * 3 + a] += t * nor[v * 3 + a]
                            // più la cresta è bassa, meno il motore è sicuro di dove passa la parete
                            loose[v] = if (t.isNaN()) 1f else ((thr - top[0]) / crestMin * 1.6f - 0.3f).coerceIn(0f, 1f)
                            continue
                        }
                        for (k in 0..wall) if (d[base + k] <= thr) d[base + k] = thr + 1e-3f
                    }
                }
                var best = Float.NaN
                for (k in 0 until ns - 1) {
                    val f0 = d[base + k] - thr; val f1 = d[base + k + 1] - thr
                    // solo da dentro a fuori: l'altro verso è la faccia interna o un pezzo vicino
                    if (f0 <= 0f || f1 > 0f) continue
                    val t = offs[k] + (offs[k + 1] - offs[k]) * f0 / (f0 - f1)
                    if (best.isNaN() || abs(t) < abs(best)) best = t
                }
                if (best.isNaN()) continue
                for (a in 0..2) m.pos[v * 3 + a] += best * nor[v * 3 + a]
                if (!baseLevel.isNaN()) {  // non scendere sotto il piano della base
                    val a = p.up.axis
                    if (p.up.sign > 0 && m.pos[v * 3 + a] < baseLevel) m.pos[v * 3 + a] = baseLevel
                    if (p.up.sign < 0 && m.pos[v * 3 + a] > baseLevel) m.pos[v * 3 + a] = baseLevel
                }
            }
            v0 = v1
        }
        if (solidFn != null) relax(m, fixed, loose)
    }

    /**
     * Dove la parete di un guscio riempito è troppo debole per dire dove passa ([loose] = 0..1, incertezza), i vertici seguono
     * i vicini sicuri invece di fare grumi: media coi vicini, pesata dall'incertezza.
     */
    private fun relax(m: Mesh, fixed: BooleanArray, loose: FloatArray, rounds: Int = 12) {
        val nv = m.vCount
        val sum = FloatArray(nv * 3); val cnt = IntArray(nv); val w = loose.copyOf()
        // anche chi sta a un passo da un punto incerto si ammorbidisce un po': niente gradino al confine
        for (t in 0 until m.tCount) for (e in 0..2) { val a = m.idx[t * 3 + e]; val b = m.idx[t * 3 + (e + 1) % 3]
            w[a] = maxOf(w[a], 0.4f * loose[b]); w[b] = maxOf(w[b], 0.4f * loose[a]) }
        if (w.none { it > 0f }) return
        repeat(rounds) {
            sum.fill(0f); cnt.fill(0)
            for (t in 0 until m.tCount) for (e in 0..2) { val a = m.idx[t * 3 + e]; val b = m.idx[t * 3 + (e + 1) % 3]
                if (w[a] > 0f) { for (x in 0..2) sum[a * 3 + x] += m.pos[b * 3 + x]; cnt[a]++ }
                if (w[b] > 0f) { for (x in 0..2) sum[b * 3 + x] += m.pos[a * 3 + x]; cnt[b]++ } }
            for (v in 0 until nv) if (cnt[v] > 0 && !fixed[v]) for (x in 0..2) m.pos[v * 3 + x] += 0.6f * w[v] * (sum[v * 3 + x] / cnt[v] - m.pos[v * 3 + x])
        }
    }

    // ------------------------------------------------ scalpello (spigoli vivi + dettaglio dalla foto)
    private fun sculptPass(m: Mesh, fixed: BooleanArray, n: Int, thr: Float, radius: Float, densityFn: (FloatArray) -> FloatArray,
                           shadeFn: ((FloatArray) -> ShadeSample?)?, strength: Float, exclude: Boolean, denoise: Int,
                           p: PrintParams, baseLevel: Float, warnings: MutableList<String>, progress: (String, Float) -> Unit,
                           mmPerCell: Float) {
        val cell = 2f * radius / (n - 1)
        val toW: (Float) -> Float = { c -> -radius + cell * c }
        progress("Scalpello: normali vere dal modello…", 0.67f)
        val gm = FloatArray(m.vCount)
        val nor = Sculpt.fieldNormals(m, toW, cell, densityFn, gm) { progress("Scalpello: normali vere dal modello…", 0.67f + 0.04f * it) }
        val adj = Sculpt.adjacency(m)
        progress("Scalpello: spigoli vivi…", 0.71f)
        val feat = Sculpt.sharpen(m, nor, adj, fixed, check = { pts -> val d = densityFn(pts); for (i in d.indices) d[i] -= thr; d }, toWorld = toW, cell = cell, gradMag = gm)
        if (feat > 0) warnings.add("Scalpello: ripresi spigoli e angoli vivi ($feat punti).")
        if (shadeFn != null && strength > 0f) {
            progress("Scalpello: dettaglio dalla foto…", 0.73f)
            val world = FloatArray(m.pos.size) { toW(m.pos[it]) }
            val lv = shadeFn(world)
            if (lv == null) warnings.add("Dettaglio dalla foto saltato: foto non allineata al modello.")
            else {
                val rep = Sculpt.shadeDetail(m, nor, adj, fixed, lv.lum, lv.vis, strength, chroma = lv.chroma, exclude = exclude, denoise = denoise)
                warnings.add(if (rep.used) "Dettaglio dalla foto: rilievo fine ripreso dalle ombre su ${rep.vertices} punti" +
                    String.format(java.util.Locale.ITALIAN, " (rilievo medio %.2f mm", rep.relief * mmPerCell) +
                    (if (denoise > 0) ", rumore ridotto" else "") +
                    (if (rep.edges > 0) ", ${rep.edges} punti su cambi di colore esclusi)." else ").")
                             else "Dettaglio dalla foto saltato: ${rep.note}.")
            }
        }
        // la base resta piana: nessun vertice sotto il piano di taglio
        if (!baseLevel.isNaN()) {
            val a = p.up.axis
            for (v in 0 until m.vCount) {
                if (p.up.sign > 0 && m.pos[v * 3 + a] < baseLevel) m.pos[v * 3 + a] = baseLevel
                if (p.up.sign < 0 && m.pos[v * 3 + a] > baseLevel) m.pos[v * 3 + a] = baseLevel
            }
        }
    }

    // ------------------------------------------------ levigatura di Taubin (non restringe il pezzo)
    fun taubin(m: Mesh, iterations: Int, fixed: BooleanArray, fixedAxis: Int) {
        val nv = m.vCount
        val deg = IntArray(nv + 1)
        for (t in m.idx) deg[t + 1] += 2
        for (i in 1..nv) deg[i] += deg[i - 1]
        val adj = IntArray(deg[nv]); val fill = deg.copyOf()
        for (t in 0 until m.tCount) {
            val a = m.idx[t * 3]; val b = m.idx[t * 3 + 1]; val c = m.idx[t * 3 + 2]
            adj[fill[a]++] = b; adj[fill[a]++] = c
            adj[fill[b]++] = a; adj[fill[b]++] = c
            adj[fill[c]++] = a; adj[fill[c]++] = b
        }
        val tmp = FloatArray(m.pos.size)
        for (it in 0 until iterations * 2) {
            val f = if (it % 2 == 0) 0.5f else -0.53f
            for (v in 0 until nv) {
                val s = deg[v]; val e = deg[v + 1]
                if (e == s) { for (a in 0..2) tmp[v * 3 + a] = m.pos[v * 3 + a]; continue }
                var x = 0f; var y = 0f; var z = 0f
                for (q in s until e) { val u = adj[q] * 3; x += m.pos[u]; y += m.pos[u + 1]; z += m.pos[u + 2] }
                val k = 1f / (e - s)
                tmp[v * 3] = m.pos[v * 3] + f * (x * k - m.pos[v * 3])
                tmp[v * 3 + 1] = m.pos[v * 3 + 1] + f * (y * k - m.pos[v * 3 + 1])
                tmp[v * 3 + 2] = m.pos[v * 3 + 2] + f * (z * k - m.pos[v * 3 + 2])
                if (fixed[v]) tmp[v * 3 + fixedAxis] = m.pos[v * 3 + fixedAxis]
            }
            System.arraycopy(tmp, 0, m.pos, 0, tmp.size)
        }
    }
}
