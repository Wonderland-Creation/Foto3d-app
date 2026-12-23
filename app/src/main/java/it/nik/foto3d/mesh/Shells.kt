package it.nik.foto3d.mesh

import java.util.BitSet
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Dal guscio al pieno (Kotlin puro).
 *
 * TripoSG spesso non dà un solido ma una buccia vuota: busti aperti sul collo, vestiti, carrozzerie. La parete è spessa
 * meno di una cella della griglia, quindi: 1) la griglia la prende a tratti e la forma va in briciole (che la pulizia poi
 * butta: visi senza fronte, teste senza nuca); 2) anche quando si salva è troppo sottile da stampare.
 *
 *  - [rescue]: dove il campo ha una cresta appena sotto la soglia fra due vuoti, si chiede al motore il valore proprio
 *    sulla cresta: se lì è «dentro», la parete c'è davvero e torna continua.
 *  - [solidify]: l'aria chiusa dentro la buccia diventa materiale. È chiusa se non la si raggiunge da fuori, oppure se ci
 *    si entra solo DA SOTTO, dal fondo dell'oggetto (il taglio di un busto, che la foto non vede) e la parete è sottile. Tazze, vasi e finestre
 *    restano vuoti: lì l'aria entra dall'alto o di lato.
 *  - [thicken]: le lamiere aperte (carrozzerie, vestiti) non hanno un dentro: si ingrossano di quel che basta alla griglia.
 *
 * [g] = campo meno soglia (positivo = dentro), indice i + n (j + n k). Vale per i campi a distanza (TripoSG), non per le
 * densità di TripoSR.
 */
object Shells {
    class Report(val rescued: Int, val asked: Int, val filled: Int, val share: Float, val solid: BitSet?, val sheet: Sheet? = null, val weak: Sheet? = null) {
        /** Quanto le riparazioni hanno alzato il campo nei punti dati: va aggiunto anche a quel che dice il motore. null = niente. */
        fun added(n: Int, r: Float): ((FloatArray) -> FloatArray)? {
            val f = listOfNotNull(weak, sheet).map { added(it, n, r) }
            return if (f.isEmpty()) null else { p -> val o = f[0](p); if (f.size > 1) { val b = f[1](p); for (i in o.indices) o[i] += b[i] }; o }
        }
    }

    /** Campo alzato: peso 0..100 per nodo e quanto si aggiunge dove il peso è pieno. */
    class Sheet(val weight: ByteArray, val gain: Float, val nodes: Int)

    private const val W: Int = 1      // parete (o quasi)
    private const val E: Int = 2      // aria chiusa dentro il suo strato orizzontale
    private const val A: Int = 4      // aria raggiunta da fuori
    private const val D: Int = 8      // aria raggiunta da fuori senza salire nelle zone chiuse
    private const val IN: Int = 16    // da riempire
    private const val SEEN: Int = 32
    private const val T: Int = 64     // parete vera (W = la stessa, ingrossata di [GROW] celle per chiudere i buchini)
    private const val GROW = 2
    private const val THIN = 3        // celle: oltre, un vano aperto sotto è voluto (e la parete si stampa) e resta com'è

    /**
     * Pendenza del campo vicino alla superficie, per cella: mediana sui cambi di segno, ma mai meno di un decimo del valore
     * nel vuoto (il campo di TripoSG satura a circa ±12; nelle pareti sottili i cambi di segno sono piccoli e ingannano).
     */
    fun slope(g: FloatArray, n: Int): Float {
        val s = ArrayList<Float>()
        val step = max(1, g.size / 3_000_000)
        var q = 0
        while (q < g.size - 1 && s.size < 60_000) {
            if (q % n != n - 1 && (g[q] > 0f) != (g[q + 1] > 0f)) s.add(abs(g[q + 1] - g[q]))
            q += step
        }
        val far = floatArrayOf(g[0], g[n - 1], g[g.size - 1], g[g.size - n]).map { abs(it) }.sorted()[1]
        if (s.size < 50) return 0.1f * far     // forma quasi tutta persa: vale la pendenza tipica
        s.sort()
        return max(s[s.size / 2], 0.1f * far)
    }

    /**
     * Pareti più sottili di una cella: nodi appena fuori che sono il massimo fra i due vicini lungo un asse. Il profilo di
     * una parete è una tenda: da tre valori si ricava dove sta la cima e quanto è alta; se può arrivare alla soglia si chiede
     * a [query] (punti nel modello → campo meno soglia) il valore vero lì. Torna (pareti ritrovate, punti chiesti).
     */
    fun rescue(g: FloatArray, n: Int, r: Float, k: Float, maxAsk: Int = 400_000, query: (FloatArray) -> FloatArray): Pair<Int, Int> {
        val st = intArrayOf(1, n, n * n)
        val cell = 2f * r / (n - 1)
        val id = IntList(1 shl 14); val pt = FloatList(1 shl 14)
        for (c in 1 until n - 1) for (b in 1 until n - 1) for (a in 1 until n - 1) {
            val p = a + n * (b + n * c)
            val v = g[p]
            if (v > 0f || v < -1.1f * k) continue
            var best = -Float.MAX_VALUE; var axis = -1; var off = 0f
            for (x in 0..2) {
                val lo = g[p - st[x]]; val hi = g[p + st[x]]
                if (lo > 0f || hi > 0f || lo > v || hi > v) continue
                val m = v - min(lo, hi); if (m < 0.35f * k) continue
                val t = (hi - lo) / (2f * m)
                val top = v + m * abs(t)
                if (top > best) { best = top; axis = x; off = t }
            }
            if (axis < 0 || best < -0.25f * k) continue
            id.add(p)
            pt.add(-r + cell * (a + if (axis == 0) off else 0f)); pt.add(-r + cell * (b + if (axis == 1) off else 0f)); pt.add(-r + cell * (c + if (axis == 2) off else 0f))
            if (id.size >= maxAsk) break
        }
        if (id.size == 0) return 0 to 0
        val ids = id.toArray(); val v = query(pt.toArray())
        var found = 0
        for (q in ids.indices) if (v[q] > 0f) { g[ids[q]] = 0.15f * k; found++ }
        return found to ids.size
    }

    /**
     * Pareti deboli: tratti in cui il campo ha una cresta netta (ai due lati, a due celle, è vuoto pieno) ma la cima resta
     * sotto la soglia, attaccati a pareti vere. Il motore la parete lì la «vede», solo con meno forza: portiere, vetri, cofani e
     * guance uscivano bucati. Si alza il campo attorno alla cresta quanto basta perché la cima superi la soglia; le aperture
     * vere (finestrini, ruote) non hanno cresta e restano aperte. Cambia [g] sul posto; null = niente.
     */
    fun strengthen(g: FloatArray, n: Int, k: Float): Sheet? {
        val N = g.size
        val st = intArrayOf(1, n, n * n)
        val top = WEAK_TOP * k
        val cand = BitSet(N)
        for (c in 2 until n - 2) for (b in 2 until n - 2) for (a in 2 until n - 2) {
            val p = a + n * (b + n * c); val v = g[p]
            if (v > 0.1f * k || v < -WEAK_LOW * k) continue
            for (x in 0..2) if (g[p - st[x]] <= v && g[p + st[x]] <= v && max(g[p - 2 * st[x]], g[p + 2 * st[x]]) < v - WEAK_DROP * k) { cand.set(p); break }
        }
        // l'orlo di un'apertura ha anche lui una cresta che sfuma nel vuoto per una o due celle: si toglie, se no finestrini e
        // passaruota si stringono. Un nodo è sull'orlo quando la parete attorno (vera o debole) sta quasi tutta da una parte
        val all = cand.clone() as BitSet
        repeat(WEAK_PEEL) {
            val edge = IntList(1 shl 12)
            var p = cand.nextSetBit(0)
            while (p >= 0) {
                var cnt = 0; var sx = 0; var sy = 0; var sz = 0
                for (dc in -2..2) for (db in -2..2) for (da in -2..2) { val q = p + da + n * (db + n * dc)
                    if (cand.get(q) || (g[q] > 0.1f * k && g[q] < 1.5f * k)) { cnt++; sx += da; sy += db; sz += dc } }
                if (sx * sx + sy * sy + sz * sz > WEAK_SIDE * WEAK_SIDE * cnt * cnt) edge.add(p)
                p = cand.nextSetBit(p + 1)
            }
            for (q in edge.toArray()) cand.clear(q)
        }
        // quel che resta è il cuore dei tratti deboli: da lì si riprende fino al loro bordo
        repeat(WEAK_PEEL + 1) {
            val more = IntList(1 shl 12)
            var p = cand.nextSetBit(0)
            while (p >= 0) {
                for (dc in -1..1) for (db in -1..1) for (da in -1..1) { val q = p + da + n * (db + n * dc); if (all.get(q) && !cand.get(q)) more.add(q) }
                p = cand.nextSetBit(p + 1)
            }
            for (q in more.toArray()) cand.set(q)
        }
        // solo i tratti attaccati a una parete vera, non i granelli
        val ok = BitSet(N); var nodes = 0
        val stack = IntList(1 shl 12); val seen = BitSet(N)
        var s = cand.nextSetBit(0)
        while (s >= 0) {
            if (!seen.get(s)) {
                val comp = IntList(64); var touch = 0
                stack.clear(); stack.add(s); seen.set(s)
                while (stack.size > 0) {
                    val p = stack.pop(); comp.add(p)
                    for (dc in -1..1) for (db in -1..1) for (da in -1..1) { val q = p + da + n * (db + n * dc)
                        if (g[q] > 0.1f * k) touch++ else if (cand.get(q) && !seen.get(q)) { seen.set(q); stack.add(q) } }
                }
                if (touch >= 4 && comp.size >= 6) { for (p in comp.toArray()) ok.set(p); nodes += comp.size }
            }
            s = cand.nextSetBit(s + 1)
        }
        if (nodes < 60) return null
        // di quanto alzare: media pesata sulle creste vicine (0 dove la parete c'è già), così non fa gradini
        val gain = (WEAK_LOW + WEAK_TOP) * k
        val w = ByteArray(N)
        val done = BitSet(N)
        var c0 = ok.nextSetBit(0)
        while (c0 >= 0) {
            for (dc in -2..2) for (db in -2..2) for (da in -2..2) {
                val p = c0 + da + n * (db + n * dc)
                if (done.get(p)) continue
                done.set(p)
                val x = p % n; val y = (p / n) % n; val z = p / (n * n)
                if (x < 2 || y < 2 || z < 2 || x > n - 3 || y > n - 3 || z > n - 3) continue
                var sw = 0f; var sl = 0f
                for (ec in -2..2) for (eb in -2..2) for (ea in -2..2) {
                    val q = p + ea + n * (eb + n * ec)
                    val l = if (ok.get(q)) top - g[q] else if (g[q] > 0.1f * k) 0f else continue
                    val e = NEAR[ea * ea + eb * eb + ec * ec]
                    sw += e; sl += e * l
                }
                if (sw > 0f) w[p] = (100f * sl / sw / gain).toInt().coerceIn(0, 100).toByte()
            }
            c0 = ok.nextSetBit(c0 + 1)
        }
        for (p in 0 until N) if (w[p] > 0) g[p] += gain * w[p] / 100f
        return Sheet(w, gain, nodes)
    }

    private const val WEAK_LOW = 3.5f     // pendenze sotto la soglia: oltre non è una parete debole, è vuoto
    private const val WEAK_DROP = 2.5f    // quanto deve scendere il campo a due celle, da tutte e due le parti
    private const val WEAK_TOP = 0.5f     // dove portare la cima
    private const val WEAK_PEEL = 3       // giri di pulizia dell'orlo
    private const val WEAK_SIDE = 0.5f    // celle: quanto può essere spostato il baricentro della parete attorno
    private val NEAR = FloatArray(13) { kotlin.math.exp(-it / 1.6f) }

    /**
     * Riempie l'aria chiusa nella buccia. [upAxis] 0..2 e [upSign] dicono dov'è il sopra. [bottom] = quanto in alto può
     * cominciare un'apertura «da sotto» (quota dell'altezza dell'oggetto). Cambia [g] sul posto.
     */
    fun solidify(g: FloatArray, n: Int, k: Float, upAxis: Int, upSign: Int, bottom: Float = 0.25f): Pair<Int, BitSet?> {
        val N = g.size
        val f = ByteArray(N)
        val st = intArrayOf(1, n, n * n)
        val tau = -2f * k
        for (p in 0 until N) if (g[p] > tau) f[p] = (W or T).toByte()
        fun has(p: Int, b: Int) = f[p].toInt() and b != 0
        fun set(p: Int, b: Int) { f[p] = (f[p].toInt() or b).toByte() }
        // la parete può avere buchini di una o due celle: per decidere cos'è chiuso la si ingrossa
        repeat(GROW) {
            for (c in 1 until n - 1) for (b in 1 until n - 1) for (a in 1 until n - 1) {
                val p = a + n * (b + n * c)
                if (!has(p, W) && (has(p - 1, W) || has(p + 1, W) || has(p - n, W) || has(p + n, W) || has(p - n * n, W) || has(p + n * n, W))) set(p, SEEN)
            }
            for (p in 0 until N) if (has(p, SEEN)) f[p] = ((f[p].toInt() or W) and SEEN.inv()).toByte()
        }
        val ua = st[upAxis]; val s1 = st[(upAxis + 1) % 3]; val s2 = st[(upAxis + 2) % 3]

        // aria per strato: quella che non esce di lato è «chiusa nello strato» (passate avanti e indietro, niente pile)
        for (l in 0 until n) {
            val o = l * ua
            fun flat(a: Int, b: Int) = o + a * s1 + b * s2
            for (a in 0 until n) for (b in intArrayOf(0, n - 1)) { if (!has(flat(a, b), W)) set(flat(a, b), SEEN); if (!has(flat(b, a), W)) set(flat(b, a), SEEN) }
            var again = true
            while (again) {
                again = false
                for (a in 1 until n) for (b in 1 until n) { val p = flat(a, b); if (!has(p, W or SEEN) && (has(p - s1, SEEN) || has(p - s2, SEEN))) { set(p, SEEN); again = true } }
                for (a in n - 2 downTo 0) for (b in n - 2 downTo 0) { val p = flat(a, b); if (!has(p, W or SEEN) && (has(p + s1, SEEN) || has(p + s2, SEEN))) { set(p, SEEN); again = true } }
            }
            for (a in 0 until n) for (b in 0 until n) { val p = flat(a, b); if (!has(p, W) && !has(p, SEEN)) set(p, E); f[p] = (f[p].toInt() and SEEN.inv()).toByte() }
        }

        // aria raggiunta dal bordo: A in ogni direzione, D senza salire dentro le zone chiuse dello strato
        fun flood(bit: Int, up: Boolean) {
            for (a in 0 until n) for (b in 0 until n) for (e in intArrayOf(0, n - 1)) for (x in 0..2) {
                val p = e * st[x] + a * st[(x + 1) % 3] + b * st[(x + 2) % 3]; if (!has(p, W)) set(p, bit)
            }
            // da q a p: salendo (p sopra q) in una zona chiusa non si passa, se richiesto
            fun step(p: Int, d: Int, x: Int, sgn: Int): Boolean =
                has(p + sgn * d, bit) && (up || x != upAxis || sgn == upSign || !has(p, E))
            var again = true
            while (again) {
                again = false
                for (c in 1 until n) for (b in 1 until n) for (a in 1 until n) { val p = a + n * (b + n * c)
                    if (!has(p, W or bit) && (step(p, 1, 0, -1) || step(p, n, 1, -1) || step(p, n * n, 2, -1))) { set(p, bit); again = true } }
                for (c in n - 2 downTo 0) for (b in n - 2 downTo 0) for (a in n - 2 downTo 0) { val p = a + n * (b + n * c)
                    if (!has(p, W or bit) && (step(p, 1, 0, 1) || step(p, n, 1, 1) || step(p, n * n, 2, 1))) { set(p, bit); again = true } }
            }
        }
        flood(A, true); flood(D, false)

        // sacche candidate, una per una: chiuse davvero, oppure aperte solo vicino al fondo del loro oggetto
        val stack = IntList(1 shl 14)
        fun level(p: Int): Int { val c = (p / ua) % n; return if (upSign > 0) c else n - 1 - c }
        fun spread(start: Int, ok: (Int) -> Boolean, mark: Int, each: (Int) -> Unit) {
            stack.clear(); stack.add(start); set(start, mark)
            while (stack.size > 0) {
                val p = stack.pop(); each(p)
                for (x in 0..2) { val c = (p / st[x]) % n
                    if (c > 0) { val q = p - st[x]; if (!has(q, mark) && ok(q)) { set(q, mark); stack.add(q) } }
                    if (c < n - 1) { val q = p + st[x]; if (!has(q, mark) && ok(q)) { set(q, mark); stack.add(q) } } }
            }
        }
        // fondo e cima di ogni oggetto (parete + sacche attaccate)
        val pockets = ArrayList<IntArray>()          // un nodo, livello minimo, celle, 1 = chiusa
        val objects = ArrayList<IntArray>()          // livello minimo, livello massimo
        val owner = HashMap<Int, Int>()              // primo nodo della sacca → oggetto
        val seenPocket = BitSet(N)
        for (s in 0 until N) if (has(s, W) && !has(s, SEEN)) {
            var lo = n; var hi = -1; val mine = IntList(16)
            spread(s, { has(it, W) || !has(it, D) }, SEEN) { p ->
                val l = level(p); if (l < lo) lo = l; if (l > hi) hi = l
                if (!has(p, W) && !seenPocket.get(p)) mine.add(p)
            }
            val obj = objects.size; objects.add(intArrayOf(lo, hi))
            for (z in mine.toArray()) {
                if (seenPocket.get(z)) continue
                var low = n; var cnt = 0; var closed = 1
                val st2 = IntList(1 shl 10); st2.add(z); seenPocket.set(z)
                while (st2.size > 0) {
                    val p = st2.pop(); cnt++; val l = level(p); if (l < low) low = l; if (has(p, A)) closed = 0
                    for (x in 0..2) { val c = (p / st[x]) % n
                        for (q in intArrayOf(if (c > 0) p - st[x] else -1, if (c < n - 1) p + st[x] else -1))
                            if (q >= 0 && !seenPocket.get(q) && !has(q, W) && !has(q, D)) { seenPocket.set(q); st2.add(q) } }
                }
                pockets.add(intArrayOf(z, low, cnt, closed)); owner[z] = obj
            }
        }
        /** Spessore tipico (mediana, in celle) della parete attorno a una sacca, dalla sacca verso fuori. */
        fun wall(z: Int): Int {
            val t = IntList(1 shl 10); val seen = BitSet(N); val st3 = IntList(1 shl 10); st3.add(z); seen.set(z)
            while (st3.size > 0) {
                val p = st3.pop()
                for (x in 0..2) for (sg in intArrayOf(-1, 1)) {
                    var c = (p / st[x]) % n + sg; if (c !in 0 until n) continue
                    var q = p + sg * st[x]
                    if (!has(q, W)) { if (!has(q, D) && !seen.get(q)) { seen.set(q); st3.add(q) }; continue }
                    // attraverso la parete finché si esce all'aria (o si rinuncia: parete spessa)
                    var full = 0; var steps = 0; var out = false
                    while (c in 0 until n && steps < 24) { if (!has(q, W)) { out = has(q, D); break }; if (g[q] > 0f) full++; steps++; c += sg; q += sg * st[x] }
                    t.add(if (out) full else 99)
                }
            }
            val a = t.toArray(); if (a.isEmpty()) return 99
            a.sort(); return a[a.size / 2]
        }
        var any = false
        for (pk in pockets) {
            val (lo, hi) = objects[owner[pk[0]]!!].let { it[0] to it[1] }
            if (pk[2] < 8 || (pk[3] == 0 && (pk[1] > lo + bottom * (hi - lo) || wall(pk[0]) > THIN))) continue
            any = true
            spread(pk[0], { !has(it, W) && !has(it, D) }, IN) { }
        }
        if (!any) return 0 to null

        // sotto l'ultimo strato chiuso la parete spesso continua ancora, ma con un'apertura da un lato (l'orlo strappato di un
        // busto): restava vuota e sottile, con un gradino tutto attorno. Il pieno scende con lo stesso contorno, strato per
        // strato, finché almeno metà del bordo è ancora parete
        val down = -upSign * ua
        val comp = IntList(1 shl 12)
        for (h in n - 2 downTo 1) {
            val l = if (upSign > 0) h else n - 1 - h
            val o = l * ua
            for (a in 1 until n - 1) for (b in 1 until n - 1) {
                val s = o + a * s1 + b * s2
                if (has(s, W) || has(s, IN) || !has(s - down, IN)) continue
                comp.clear(); stack.clear(); stack.add(s); set(s, IN); var wallCnt = 0; var airCnt = 0
                while (stack.size > 0) {
                    val p = stack.pop(); comp.add(p)
                    for (d in intArrayOf(s1, -s1, s2, -s2)) { val q = p + d
                        if (has(q, W)) { wallCnt++; continue }
                        if (has(q, IN)) continue
                        val c1 = (q / s1) % n; val c2 = (q / s2) % n
                        if (c1 in 1 until n - 1 && c2 in 1 until n - 1 && has(q - down, IN)) { set(q, IN); stack.add(q); continue }
                        // striscia fra il contorno e una parete che si allarga: si riempie anche quella
                        var k = 1; while (k <= 4 && (q + k * d) in 0 until N && !has(q + (k - 1) * d, W)) k++
                        if (k <= 4 && has(q + (k - 1) * d, W)) { wallCnt++; for (e in 0 until k - 1) { val z = q + e * d; if (!has(z, IN)) { set(z, IN); comp.add(z) } } }
                        else airCnt++
                    }
                }
                if (wallCnt < airCnt) for (p in comp.toArray()) f[p] = (f[p].toInt() and IN.inv()).toByte()
            }
        }

        // la parte ingrossata (non parete vera) torna aria o pieno: va a chi ci arriva prima, da dentro o da fuori
        val out = BitSet(N)
        for (p in 0 until N) if (!has(p, W) && !has(p, IN)) out.set(p)
        fun near(p: Int, ok: (Int) -> Boolean) = ok(p - 1) || ok(p + 1) || ok(p - n) || ok(p + n) || ok(p - n * n) || ok(p + n * n)
        /** Strati alterni di pieno e aria attraverso i nodi [free] ancora di nessuno; a pari distanza vince il pieno. L'aria passa solo dai nodi [air]. */
        fun share(layers: Int, air: (Int) -> Boolean = { true }, free: (Int) -> Boolean) {
            for (layer in 0 until layers) {
                val add = IntList(1 shl 12); val addO = IntList(1 shl 12)
                for (c in 1 until n - 1) for (b in 1 until n - 1) for (a in 1 until n - 1) {
                    val p = a + n * (b + n * c)
                    if (has(p, IN) || out.get(p) || !free(p)) continue
                    if (near(p) { has(it, IN) }) add.add(p) else if (air(p) && near(p) { out.get(it) }) addO.add(p)
                }
                if (add.size == 0 && addO.size == 0) break
                for (p in add.toArray()) set(p, IN)
                for (p in addO.toArray()) out.set(p)
            }
        }
        share(40) { !has(it, T) }
        // la faccia interna della parete: nodi appena fuori più vicini al pieno che all'aria. Fino in fondo: dove la parete si
        // attacca a una parte piena la fascia è larga molte celle, e fermandosi prima restava una crepa lungo tutta l'attaccatura.
        // Un nodo appena sotto la soglia è (quasi) parete: da lì l'aria di fuori non entra
        share(40, { g[it] < -0.5f * k }) { g[it] <= 0f }
        // ma la faccia esterna resta dov'è: il nodo appena fuori, con la parete vera subito dietro, torna aria
        val peel = IntList(1 shl 12)
        for (c in 1 until n - 1) for (b in 1 until n - 1) for (a in 1 until n - 1) {
            val p = a + n * (b + n * c)
            if (g[p] <= 0f && !out.get(p) && st.any { d -> (out.get(p + d) && g[p - d] > 0f) || (out.get(p - d) && g[p + d] > 0f) }) peel.add(p)
        }
        for (p in peel.toArray()) out.set(p)
        var filled = 0
        val solid = BitSet(N)
        // quel che nessuno dei due raggiunge è un buchino chiuso dentro il pieno
        for (p in 0 until N) if (g[p] <= 0f && !out.get(p)) { g[p] = 0.5f * k; solid.set(p); filled++ }
        return filled to solid
    }

    /**
     * Lamiere aperte (carrozzerie, vestiti, foglie) più sottili di due nodi: non c'è un dentro da riempire, ma così come sono
     * la griglia le sbriciola. Il campo è una distanza: alzandolo di [THICKEN] pendenze la superficie si sposta in fuori di
     * altrettante celle da tutte e due le parti, liscia, e la lamiera diventa spessa almeno due celle (~0,7 mm su un pezzo di
     * 8 cm). Dove il pezzo è già pieno non si tocca, con un passaggio graduale. Cambia [g] sul posto; null = niente lamiere.
     */
    fun thicken(g: FloatArray, n: Int, k: Float): Sheet? {
        val N = g.size
        val st = intArrayOf(1, n, n * n)
        // distanza (in passi, fino a 6) dal pieno vero (blocchi 2×2×2 tutti dentro) e dalle creste sottili
        val full = ByteArray(N) { FAR }; val thin = ByteArray(N) { FAR }
        for (c in 0 until n - 1) for (b in 0 until n - 1) for (a in 0 until n - 1) {
            val p = a + n * (b + n * c)
            if (g[p] > 0f && g[p + 1] > 0f && g[p + n] > 0f && g[p + n + 1] > 0f && g[p + n * n] > 0f && g[p + n * n + 1] > 0f && g[p + n * n + n] > 0f && g[p + n * n + n + 1] > 0f)
                for (dc in 0..1) for (db in 0..1) for (da in 0..1) full[p + da + n * (db + n * dc)] = 0
        }
        spreadDistance(full, n)
        var cnt = 0
        for (c in 2 until n - 2) for (b in 2 until n - 2) for (a in 2 until n - 2) {
            val p = a + n * (b + n * c); val v = g[p]
            if (v < -0.7f * k || full[p] < 3) continue
            for (x in 0..2) if (g[p - st[x]] <= v && g[p + st[x]] <= v && g[p - 2 * st[x]] < -0.8f * k && g[p + 2 * st[x]] < -0.8f * k) { thin[p] = 0; cnt++; break }
        }
        if (cnt < 60) return null
        spreadDistance(thin, n)
        val w = ByteArray(N)
        val gain = THICKEN * k
        for (p in 0 until N) {
            if (thin[p] >= 6) continue
            val near = ((6 - thin[p]) / 3f).coerceIn(0f, 1f); val away = ((full[p] - 1) / 4f).coerceIn(0f, 1f)
            val t = near * away; if (t <= 0f) continue
            w[p] = (100 * t * t * (3 - 2 * t)).toInt().toByte()
            g[p] += gain * w[p] / 100f
        }
        return Sheet(w, gain, cnt)
    }

    private const val FAR: Byte = 6
    private const val THICKEN = 0.8f

    /** Da nodi a 0 e tutto il resto a [FAR]: passi minimi (6 vicini) fino a FAR. */
    private fun spreadDistance(d: ByteArray, n: Int) {
        for (l in 0 until FAR - 1) for (c in 1 until n - 1) for (b in 1 until n - 1) for (a in 1 until n - 1) {
            val p = a + n * (b + n * c)
            if (d[p] <= l + 1) continue
            if (d[p - 1].toInt() == l || d[p + 1].toInt() == l || d[p - n].toInt() == l || d[p + n].toInt() == l || d[p - n * n].toInt() == l || d[p + n * n].toInt() == l) d[p] = (l + 1).toByte()
        }
    }

    /** Quanto aggiungere al campo nei punti dati (coordinate del modello): lo stesso spessore anche per la rifinitura. */
    fun added(s: Sheet, n: Int, r: Float): (FloatArray) -> FloatArray = { p ->
        FloatArray(p.size / 3) { q ->
            val x = ((p[q * 3] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
            val y = ((p[q * 3 + 1] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
            val z = ((p[q * 3 + 2] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
            val i = x.toInt(); val j = y.toInt(); val k = z.toInt(); val fx = x - i; val fy = y - j; val fz = z - k
            var t = 0f
            for (dk in 0..1) for (dj in 0..1) for (di in 0..1) { val b = s.weight[i + di + n * (j + dj + n * (k + dk))]
                if (b > 0) t += b * (if (di == 0) 1 - fx else fx) * (if (dj == 0) 1 - fy else fy) * (if (dk == 0) 1 - fz else fz) }
            s.gain * t / 100f
        }
    }

    /** Tutto insieme. [thr] si toglie e si rimette: [field] resta un campo con la sua soglia. null = niente da fare. */
    fun repair(field: FloatArray, n: Int, thr: Float, r: Float, up: Up, query: ((FloatArray) -> FloatArray)?): Report {
        if (thr != 0f) for (i in field.indices) field[i] -= thr
        try {
            val k = slope(field, n)
            if (k <= 0f) return Report(0, 0, 0, 0f, null)
            var inside = 0; for (v in field) if (v > 0f) inside++
            val (found, asked) = if (query != null) rescue(field, n, r, k) { p -> query(p).also { d -> if (thr != 0f) for (i in d.indices) d[i] -= thr } } else 0 to 0
            val (filled, solid) = solidify(field, n, k, up.axis, up.sign)
            val weak = strengthen(field, n, k)     // dopo: nei gusci riempiti la parete ha già il pieno dietro
            val sheet = thicken(field, n, k)
            return Report(found, asked, filled, filled.toFloat() / max(1, inside), solid, sheet, weak)
        } finally { if (thr != 0f) for (i in field.indices) field[i] += thr }
    }

    /** Il punto (coordinate del modello) sta nella parte riempita? (maggioranza pesata degli 8 nodi attorno) */
    fun inSolid(solid: BitSet, n: Int, r: Float): (FloatArray) -> BooleanArray = { p ->
        BooleanArray(p.size / 3) { q ->
            val x = ((p[q * 3] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
            val y = ((p[q * 3 + 1] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
            val z = ((p[q * 3 + 2] + r) / (2 * r) * (n - 1)).coerceIn(0f, n - 1.001f)
            val i = x.toInt(); val j = y.toInt(); val k = z.toInt(); val fx = x - i; val fy = y - j; val fz = z - k
            var s = 0f
            for (dk in 0..1) for (dj in 0..1) for (di in 0..1) if (solid.get(i + di + n * (j + dj + n * (k + dk))))
                s += (if (di == 0) 1 - fx else fx) * (if (dj == 0) 1 - fy else fy) * (if (dk == 0) 1 - fz else fz)
            s > 0.5f
        }
    }
}
