package it.nik.foto3d.engine

import it.nik.foto3d.mesh.Mesh
import it.nik.foto3d.mesh.SurfaceNets
import java.util.stream.IntStream
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * «Somiglianza» (Kotlin puro): invece di ricostruire la foto millimetro per millimetro, si costruisce una figura
 * credibile che le somiglia. Niente motore pesante, niente memoria da 3–6 GB: circa un minuto sul telefono.
 *
 *  1. Testa: la testa deformabile (MakeHuman, 37 forme) adattata ai 478 punti del viso di MediaPipe, in millimetri
 *     veri (scala dalla distanza fra le pupille, ~63 mm). Il viso viene da lì: proporzioni, mento, naso, zigomi.
 *  2. Capelli: zona dei capelli nella foto (né pelle né viso, attaccata alla testa), poi un guscio attorno alla testa
 *     con lo spessore che la sagoma mostra ai lati; i capelli lunghi scendono dietro e sulle spalle.
 *  3. Corpo: busto dalla sagoma della foto (larghezza riga per riga) oppure, per la mini figura, un corpo piccolo
 *     disegnato in proporzione alla testa (testa grande, stile statuina da collezione).
 *  4. Tutto in un unico volume, poi una superficie chiusa e stampabile; colori dalla foto davanti, dietro i colori
 *     medi di pelle, capelli e vestiti.
 */
object Likeness {
    enum class Style { BUST, MINI }

    /** Foto (ARGB) e soggetto (alpha 0..1, stessa misura). */
    class Photo(val px: IntArray, val alpha: FloatArray, val w: Int, val h: Int)

    class Result(val mesh: Mesh, val notes: List<String>, val stats: Map<String, Any>)

    // contorno del viso di MediaPipe (FACE_OVAL), in ordine
    private val OVAL = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
    // guance e fronte: dove si prende il colore della pelle
    private val SKIN = intArrayOf(50, 280, 101, 330, 151, 9, 118, 347)

    private const val IPD_MM = 63f

    /**
     * exaggerate 0..0,6: lineamenti accentuati rispetto al viso medio (stile caricatura leggera; 0 = come la foto).
     * faceDetail: i 468 punti del viso tirano il davanti della testa oltre le 37 forme (spento = solo le forme).
     */
    fun build(ph: Photo, face: FloatArray, tpl: HeadFit.Template, style: Style, heightMm: Float, n: Int = 257,
              exaggerate: Float = 0f, faceDetail: Boolean = true, progress: (String, Float) -> Unit = { _, _ -> }): Result {
        val notes = ArrayList<String>(); val stats = LinkedHashMap<String, Any>()
        val L = face.size / 3
        require(L >= 468) { "servono i punti del viso (468)" }
        fun fx(i: Int) = face[i * 3]
        fun fy(i: Int) = face[i * 3 + 1]
        fun fz(i: Int) = face[i * 3 + 2]

        // ---------------------------------------------------------------- scala e sistema di riferimento
        val (lx, ly) = if (L >= 478) fx(468) to fy(468) else (fx(33) + fx(133)) / 2 to (fy(33) + fy(133)) / 2
        val (rx, ry) = if (L >= 478) fx(473) to fy(473) else (fx(263) + fx(362)) / 2 to (fy(263) + fy(362)) / 2
        val ipd = hypot(rx - lx, ry - ly).coerceAtLeast(4f)
        val k = IPD_MM / ipd                     // mm per pixel della foto
        val cx = (lx + rx) / 2; val cy = (ly + ry) / 2
        // foto → spazio dell'app (mm): X destra, Y profondità (davanti = −Y), Z su
        fun toX(x: Float) = (x - cx) * k
        fun toZ(y: Float) = -(y - cy) * k
        fun toPx(x: Float) = x / k + cx
        fun toPy(z: Float) = cy - z / k
        val target = HashMap<Int, FloatArray>()
        for (i in 0 until min(L, 468)) target[i] = floatArrayOf(toX(fx(i)), fz(i) * k, toZ(fy(i)))

        // ---------------------------------------------------------------- 1. testa
        progress("Testa dai punti del viso…", 0.02f)
        val fit0 = HeadFit.fit(tpl, target) ?: throw IllegalStateException("La testa non si adatta ai punti del viso.")
        val fit1 = runCatching { HeadFit.refineDense(tpl, fit0, target) }.getOrNull() ?: fit0
        stats["errore_punti"] = fit1.err
        if (fit1.err > 0.08f) notes.add("Il viso è molto girato o coperto: la testa somiglia meno (errore ${(fit1.err * 100).toInt()}%).")
        // dettaglio del viso oltre le 37 forme: i 468 punti tirano il davanti della testa (naso, zigomi, bocca veri)
        val fit2 = if (!faceDetail) null else runCatching { HeadFit.detail(tpl, fit1, target) }.getOrNull()
        if (fit2 != null) {
            stats["viso_punti_agganciati"] = fit2.densePoints
            stats["viso_distanza_dopo"] = fit2.denseErr
            notes.add("Viso: dettaglio dai ${fit2.densePoints} punti del viso oltre le forme della testa.")
        }
        val fitD = fit2 ?: fit1
        var V = fitD.v.copyOf()
        if (exaggerate > 0f) HeadFit.meanHead(tpl, fitD)?.let { mean ->
            V = FaceWarp.exaggerate(V, mean, exaggerate)
            stats["lineamenti_accentuati"] = exaggerate
            notes.add("Lineamenti accentuati del ${(exaggerate * 100).toInt()}% rispetto al viso medio.")
        }
        if (style == Style.MINI) smooth(V, fit1.tri, 4, 0.5f)   // stile statuina: lineamenti morbidi
        val head = HeadFit.Fit(V, fit1.tri, fit1.weights, fit1.names, fit1.err, fit1.height, fit1.mirrored)

        var hx0 = Float.MAX_VALUE; var hx1 = -Float.MAX_VALUE; var hy0 = Float.MAX_VALUE; var hy1 = -Float.MAX_VALUE
        var hz1 = -Float.MAX_VALUE
        for (v in 0 until V.size / 3) {
            hx0 = min(hx0, V[v * 3]); hx1 = max(hx1, V[v * 3]); hy0 = min(hy0, V[v * 3 + 1]); hy1 = max(hy1, V[v * 3 + 1])
            hz1 = max(hz1, V[v * 3 + 2])
        }
        val chinZ = target[152]!![2]
        val headH = (hz1 - chinZ).coerceAtLeast(60f)          // dal mento alla cima del cranio
        val headW = hx1 - hx0; val headD = hy1 - hy0
        val hcx = (hx0 + hx1) / 2; val yc = (hy0 + hy1) / 2
        stats["testa_mm"] = listOf(headW.toInt(), headD.toInt(), headH.toInt())

        progress("Testa: volume…", 0.08f)
        val exact = HeadFit.Sdf(head, 0.04f * headH)
        val near = HeadFit.Grid(exact, 64)
        // distanza dalla testa anche lontano (per lo spessore dei capelli): trasformata di distanza su griglia rada,
        // molto più veloce della distanza esatta dai triangoli con un raggio grande
        val far = Dist3.of({ x, y, z -> near.at(x, y, z) < 0f },
            floatArrayOf(hx0 - 0.35f * headH, hy0 - 0.35f * headH, chinZ - 0.7f * headH),
            floatArrayOf(hx1 + 0.35f * headH, hy1 + 0.35f * headH, hz1 + 0.35f * headH), 128).also { it.blur(2) }
        fun headSd(x: Float, y: Float, z: Float): Float {
            val g = near.at(x, y, z)
            return if (abs(g) < 0.03f * headH) exact.at(x, y, z) else g
        }
        // occhi: sfere dietro l'iride, riempiono le orbite della testa (aperte nel modello)
        val eyeR = 12f
        val eyes = if (L >= 478) listOf(468, 473).map { i -> floatArrayOf(toX(fx(i)), fz(i) * k + 0.85f * eyeR, toZ(fy(i))) } else emptyList()

        // ---------------------------------------------------------------- 2. pelle e capelli nella foto
        progress("Capelli e vestiti dalla foto…", 0.14f)
        val W = ph.w; val H = ph.h
        fun pix(x: Int, y: Int) = ph.px[y.coerceIn(0, H - 1) * W + x.coerceIn(0, W - 1)]
        val skin = run {
            val rs = ArrayList<Int>(); val gs = ArrayList<Int>(); val bs = ArrayList<Int>()
            for (i in SKIN) for (dy in -3..3) for (dx in -3..3) {
                val c = pix(fx(i).toInt() + dx, fy(i).toInt() + dy)
                rs.add((c shr 16) and 255); gs.add((c shr 8) and 255); bs.add(c and 255)
            }
            intArrayOf(median(rs), median(gs), median(bs))
        }
        val ovX = FloatArray(OVAL.size) { fx(OVAL[it]) }; val ovY = FloatArray(OVAL.size) { fy(OVAL[it]) }
        var fX0 = Float.MAX_VALUE; var fX1 = -Float.MAX_VALUE; var fY0 = Float.MAX_VALUE
        for (q in OVAL.indices) { fX0 = min(fX0, ovX[q]); fX1 = max(fX1, ovX[q]); fY0 = min(fY0, ovY[q]) }
        val chinY = fy(152)
        val fw = fX1 - fX0; val fh = chinY - fY0
        val faceCx = (fX0 + fX1) / 2
        fun inFace(x: Float, y: Float): Boolean {
            var c = false; var j = OVAL.size - 1
            for (i in OVAL.indices) {
                if ((ovY[i] > y) != (ovY[j] > y) && x < (ovX[j] - ovX[i]) * (y - ovY[i]) / (ovY[j] - ovY[i]) + ovX[i]) c = !c
                j = i
            }
            return c
        }
        fun skinLike(c: Int): Boolean {
            val r = (c shr 16) and 255; val g = (c shr 8) and 255; val b = c and 255
            val s = r + g + b + 1; val ss = skin[0] + skin[1] + skin[2] + 1
            val dc = abs(r.toFloat() / s - skin[0].toFloat() / ss) + abs(g.toFloat() / s - skin[1].toFloat() / ss)
            val dl = abs(s - ss).toFloat() / ss
            return dc < 0.06f && dl < 0.45f
        }
        // zona in cui si cercano i capelli
        val rx0 = (fX0 - 1.1f * fw).toInt().coerceAtLeast(0); val rx1 = (fX1 + 1.1f * fw).toInt().coerceAtMost(W - 1)
        val ry0 = (fY0 - 1.0f * fh).toInt().coerceAtLeast(0); val ry1 = (chinY + 1.7f * fh).toInt().coerceAtMost(H - 1)
        val cand = BooleanArray(W * H)
        for (y in ry0..ry1) for (x in rx0..rx1) {
            val q = y * W + x
            if (ph.alpha[q] < 0.5f) continue
            if (inFace(x.toFloat(), y.toFloat())) continue
            // davanti al collo e al petto i capelli non ci sono quasi mai: lì è vestito o pelle
            if (y > chinY + 0.15f * fh && abs(x - faceCx) < 0.32f * fw) continue
            if (skinLike(ph.px[q])) continue
            cand[q] = true
        }
        // riempimento dai semi sopra la fronte e alle tempie: solo i capelli attaccati alla testa
        val hair = BooleanArray(W * H)
        val stack = IntArray(W * H); var sp = 0
        fun seed(x: Float, y: Float) {
            val xi = x.toInt(); val yi = y.toInt()
            for (dy in -4..4) for (dx in -4..4) {
                val xx = xi + dx; val yy = yi + dy
                if (xx !in 0 until W || yy !in 0 until H) continue
                val q = yy * W + xx
                if (cand[q] && !hair[q]) { hair[q] = true; stack[sp++] = q }
            }
        }
        for (t in 1..6) seed(fx(10), fy(10) - t * 0.06f * fh)
        for (i in intArrayOf(127, 162, 21, 54, 103, 67, 109, 338, 297, 332, 284, 251, 389, 356))
            for (t in 1..3) seed(fx(i) + (fx(i) - faceCx) * 0.08f * t, fy(i) - 0.04f * fh * t)
        val hairTopLimit = chinY + 1.6f * fh
        while (sp > 0) {
            val q = stack[--sp]; val x = q % W; val y = q / W
            for (nb in intArrayOf(q - 1, q + 1, q - W, q + W)) {
                if (nb < 0 || nb >= W * H || hair[nb] || !cand[nb]) continue
                val nx = nb % W; if (abs(nx - x) > 1) continue
                if (nb / W > hairTopLimit) continue
                hair[nb] = true; stack[sp++] = nb
            }
        }
        var hairPx = 0; var hairAbove = 0
        val hr = ArrayList<Int>(); val hg = ArrayList<Int>(); val hb = ArrayList<Int>()
        var hairTopY = H; var hairBottomY = -1
        for (q in hair.indices) if (hair[q]) {
            hairPx++
            val y = q / W
            if (y < chinY) {
                hairAbove++
                if (hairAbove % 7 == 0) { val c = ph.px[q]; hr.add((c shr 16) and 255); hg.add((c shr 8) and 255); hb.add(c and 255) }
            }
            hairTopY = min(hairTopY, y); hairBottomY = max(hairBottomY, y)
        }
        val hasHair = hairAbove > 0.04f * fw * fh
        val hairCol = if (hr.isNotEmpty()) intArrayOf(median(hr), median(hg), median(hb)) else intArrayOf(60, 45, 35)
        stats["capelli"] = hasHair
        if (!hasHair) notes.add("Capelli non riconosciuti nella foto (testa rasata, cappello o sfondo simile): testa senza capelli.")
        // distanza con segno dal bordo dei capelli (pixel, + dentro)
        val hairSd = if (hasHair) signedDistance(hair, W, H) else null
        // per ogni colonna della foto: il capello più basso (per il retro e per i capelli lunghi)
        val lowHair = IntArray(W) { -1 }
        if (hasHair) for (q in hair.indices) if (hair[q]) { val x = q % W; lowHair[x] = max(lowHair[x], q / W) }
        val longHair = hasHair && hairBottomY > chinY + 0.25f * fh
        // capelli lunghi: fra la ciocca più a sinistra e quella più a destra che scendono sotto il mento, dietro la
        // schiena i capelli ci sono anche dove la foto mostra collo o petto (davanti)
        var longX0 = -1; var longX1 = -1; var longLow = -1
        if (longHair) for (x in 0 until W) if (lowHair[x] > chinY + 0.25f * fh) {
            if (longX0 < 0) longX0 = x; longX1 = x; longLow = max(longLow, lowHair[x])
        }
        if (longHair) notes.add("Capelli lunghi: scendono dietro e sulle spalle.")

        // spessore dei capelli: quanto la sagoma sporge dalla testa, ai lati e sopra
        val topThick = if (hasHair) ((fY0 - hairTopY) * k - (hz1 - toZ(fY0))).coerceIn(0.03f * headH, 0.22f * headH) else 0f
        val sideThick = run {
            if (!hasHair) return@run 0f
            var ext = 0f; var cnt = 0
            val y0 = (fY0 + 0.15f * fh).toInt(); val y1 = (fy(1)).toInt()
            for (y in y0..y1 step 2) {
                if (y !in 0 until H) continue
                var xl = -1; var xr = -1
                for (x in rx0..rx1) if (hair[y * W + x]) { if (xl < 0) xl = x; xr = x }
                if (xl < 0) continue
                ext += max(0f, ((faceCx - xl) - (hcx - hx0) / k) * k) + max(0f, ((xr - faceCx) - (hx1 - hcx) / k) * k); cnt += 2
            }
            if (cnt == 0) 0.04f * headH else (ext / cnt).coerceIn(0.03f * headH, 0.25f * headH)
        }
        val hairThick = max(topThick, sideThick) * (if (style == Style.MINI) 1.25f else 1f)
        stats["capelli_spessore_mm"] = hairThick.toInt()

        // ---------------------------------------------------------------- 3. corpo
        // vestiti: colore mediano per riga della foto, sotto il mento (per colorare anche il retro)
        val rowCol = Array(H) { intArrayOf(-1, -1, -1) }
        val rowL = IntArray(H) { -1 }; val rowR = IntArray(H) { -1 }
        for (y in chinY.toInt().coerceIn(0, H - 1) until H) {
            val rs = ArrayList<Int>(); val gs = ArrayList<Int>(); val bs = ArrayList<Int>()
            for (x in 0 until W) {
                val q = y * W + x
                if (ph.alpha[q] < 0.5f) continue
                if (rowL[y] < 0) rowL[y] = x
                rowR[y] = x
                if (!hair[q] && x % 3 == 0) { val c = ph.px[q]; rs.add((c shr 16) and 255); gs.add((c shr 8) and 255); bs.add(c and 255) }
            }
            if (rs.size > 5) rowCol[y] = intArrayOf(median(rs), median(gs), median(bs))
        }
        // riempie le righe senza colore con la più vicina sopra
        var lastC = intArrayOf(skin[0], skin[1], skin[2])
        for (y in 0 until H) { if (rowCol[y][0] < 0) rowCol[y] = lastC else lastC = rowCol[y] }
        val cloth = rowCol[(chinY + 0.8f * fh).toInt().coerceIn(0, H - 1)]

        val neckR = 0.36f * headW    // raggio del collo: ~0,36 della larghezza della testa
        val neckY = yc + 0.12f * headD
        val body: (Float, Float, Float) -> Float
        var zBottom: Float
        if (style == Style.BUST) {
            // larghezza del soggetto riga per riga (in mm), lisciata
            val y0 = (chinY + 0.05f * fh).toInt().coerceIn(0, H - 1)
            var yLast = y0
            for (y in y0 until H) if (rowL[y] >= 0) yLast = y
            val yEnd = min(yLast, (chinY + 2.6f * fh).toInt())
            zBottom = toZ(yEnd.toFloat())
            val rows = yEnd - y0 + 1
            if (rows < 4) throw IllegalStateException("Nella foto non c'è il busto sotto il viso: per il busto serve almeno fino alle spalle.")
            val half = FloatArray(rows); val cen = FloatArray(rows)
            for (r in 0 until rows) {
                val y = y0 + r
                if (rowL[y] < 0) { half[r] = if (r > 0) half[r - 1] else neckR; cen[r] = if (r > 0) cen[r - 1] else hcx; continue }
                half[r] = (rowR[y] - rowL[y]) / 2f * k; cen[r] = toX((rowR[y] + rowL[y]) / 2f)
            }
            val rad = max(1, (0.04f * fh).toInt())
            val hs = FloatArray(rows) { r -> var s = 0f; var c = 0; for (d in -rad..rad) { val rr = r + d; if (rr in 0 until rows) { s += half[rr]; c++ } }; s / c }
            val cs = FloatArray(rows) { r -> var s = 0f; var c = 0; for (d in -rad..rad) { val rr = r + d; if (rr in 0 until rows) { s += cen[rr]; c++ } }; s / c }
            // i capelli lunghi allargano la sagoma: il corpo non può essere più largo delle spalle «vere» stimate
            val maxHalf = 1.45f * headW
            body = { x, y, z ->
                val fr = (toPy(z) - y0)
                if (fr < 0 || fr > rows - 1) -1e9f
                else {
                    val r = fr.toInt().coerceIn(0, rows - 1)
                    val a = hs[r].coerceIn(neckR, maxHalf); val c = cs[r]
                    // profondità del corpo: ~0,55 della larghezza, al massimo poco più della testa
                    val b = min(0.55f * a, 0.62f * headD).coerceAtLeast(neckR)
                    val bc = yc + 0.05f * headD
                    val dx = (x - c) / a; val dy = (y - bc) / b
                    val e = (1f - sqrt(dx * dx + dy * dy)) * min(a, b)
                    min(e, z - zBottom)
                }
            }
            notes.add("Busto dalla sagoma della foto, tagliato piatto in basso.")
        } else {
            // mini figura: corpo piccolo in proporzione alla testa (≈ 2,3 teste di altezza in tutto)
            val U = headH
            val neckTop = chinZ + 0.15f * U; val torsoTop = chinZ - 0.10f * U; val torsoBot = torsoTop - 0.62f * U
            val hip = torsoBot + 0.08f * U; val footZ = hip - 0.52f * U
            zBottom = footZ - 0.06f * U
            val tA = 0.40f * headW; val tB = 0.30f * headW; val bc = yc + 0.05f * headD
            body = { x, y, z ->
                // tronco: ellissoide schiacciato
                val tz = (torsoTop + torsoBot) / 2; val tc = (torsoTop - torsoBot) / 2
                val dx = (x - hcx) / tA; val dy = (y - bc) / tB; val dz = (z - tz) / tc
                var v = (1f - sqrt(dx * dx + dy * dy + dz * dz)) * min(tA, min(tB, tc))
                // collo corto
                v = max(v, capsule(x, y, z, hcx, neckY, torsoTop, hcx, neckY, neckTop, 0.17f * headW))
                // braccia lungo i fianchi, un po' in avanti
                for (s in floatArrayOf(-1f, 1f)) {
                    val sx = hcx + s * (tA * 0.95f)
                    v = max(v, capsule(x, y, z, sx, bc, torsoTop - 0.06f * U, sx + s * 0.06f * headW, bc - 0.08f * headD, torsoBot + 0.02f * U, 0.11f * headW))
                    // gambe e piedi
                    val lx2 = hcx + s * 0.17f * headW
                    v = max(v, capsule(x, y, z, lx2, bc, hip, lx2, bc, footZ, 0.13f * headW))
                    val fdx = (x - lx2) / (0.14f * headW); val fdy = (y - (bc - 0.12f * headD)) / (0.26f * headD); val fdz = (z - footZ) / (0.07f * U)
                    v = max(v, (1f - sqrt(fdx * fdx + fdy * fdy + fdz * fdz)) * 0.07f * U)
                }
                min(v, z - zBottom)
            }
            notes.add("Mini figura: testa grande e corpo piccolo, lineamenti ammorbiditi.")
        }
        // collo che entra nella testa (busto)
        val neck: (Float, Float, Float) -> Float = { x, y, z ->
            if (style == Style.BUST) capsule(x, y, z, hcx, neckY, chinZ + 0.25f * headH, hcx, neckY, chinZ - 0.45f * headH, neckR) else -1e9f
        }

        // ---------------------------------------------------------------- 4. capelli in 3D
        // la mini figura ha un corpo minuscolo: i capelli lunghi si fermano a metà schiena, non diventano un mantello
        val longStop = if (style == Style.MINI) chinZ - 0.45f * headH else -1e9f
        // davanti conta la maschera dei capelli della foto, dietro (che la foto non vede) la copertura stimata;
        // in mezzo, attorno alle orecchie, si passa dall'una all'altra in modo graduale (niente taglio netto)
        val backPlane = yc - 0.1f * headD
        val earZ = toZ(fy(234))
        val cl = max(hairThick, 8f)   // limite della copertura (mm): passaggi graduali, niente gradini
        fun backCover(x: Float, z: Float): Float {
            val xi = toPx(x).toInt()
            if (xi !in 0 until W) return -cl
            val low = lowHair[xi]
            val inHead = abs(x - hcx) < 0.45f * headW
            // colonna senza capelli nella foto ma dentro la testa: il cranio dietro è comunque coperto fino alle orecchie
            if (low < 0) {
                if (xi in longX0..longX1) return (z - (toZ(longLow.toFloat()) + 0.15f * headH)).coerceIn(-cl, cl)
                return if (inHead) (z - earZ).coerceIn(-cl, cl) else -cl
            }
            var lowZ = min(toZ(low.toFloat()), if (inHead) earZ else Float.MAX_VALUE)
            if (xi in longX0..longX1) lowZ = min(lowZ, toZ(longLow.toFloat()) + 0.15f * headH)
            return (z - lowZ).coerceIn(-cl, cl)
        }
        fun frontCover(x: Float, z: Float): Float {
            val sd = hairSd ?: return -cl
            val xi = toPx(x).toInt(); val yi = toPy(z).toInt()
            if (xi !in 0 until W || yi !in 0 until H) return -cl
            return (sd[yi * W + xi] * k).coerceIn(-cl, cl)
        }
        fun hairCover(x: Float, y: Float, z: Float): Float {
            val t = ((y - (backPlane - 0.2f * headD)) / (0.4f * headD)).coerceIn(0f, 1f)
            val w = t * t * (3 - 2 * t)
            if (w <= 0f) return frontCover(x, z)
            if (w >= 1f) return backCover(x, z)
            return frontCover(x, z) * (1 - w) + backCover(x, z) * w
        }
        val hairFn: (Float, Float, Float) -> Float = hair@{ x, y, z ->
            if (!hasHair) return@hair -1e9f
            val hd = far.at(x, y, z)
            val cov = hairCover(x, y, z)
            // vicino al bordo dei capelli (attaccatura, contorno del viso) lo spessore si assottiglia: i capelli si
            // posano sulla testa invece di finire con un gradino a «cappuccio»
            val tf = (cov / (0.8f * hairThick)).coerceIn(0f, 1f)
            val thickEff = hairThick * (0.12f + 0.88f * tf * tf * (3 - 2 * tf))
            var v = min(thickEff - hd, cov + 0.12f * hairThick)
            if (longHair && z < chinZ + 0.2f * headH && z > longStop) {
                // capelli lunghi: una massa arrotondata dietro e attorno al collo (sezione ellittica), fino al capello
                // più basso della foto; si assottiglia scendendo
                val drop = ((chinZ + 0.2f * headH - z) / (headH * 1.2f)).coerceIn(0f, 1f)
                val a = (0.42f * headW + 0.5f * hairThick) * (1f - 0.2f * drop)
                val b = (0.36f * headD) * (1f - 0.5f * drop)
                val ey = yc + 0.2f * headD + 0.2f * headD * drop
                val dx = (x - hcx) / a; val dy = (y - ey) / b
                val ell = (1f - sqrt(dx * dx + dy * dy)) * min(a, b)
                v = smax(v, min(ell, cov), 0.03f * headH)
            }
            v
        }

        // ---------------------------------------------------------------- 5. volume unico
        var zTop = hz1 + hairThick + 2f
        var xMin = hx0 - hairThick; var xMax = hx1 + hairThick
        if (style == Style.BUST) {
            for (y in chinY.toInt().coerceIn(0, H - 1) until H) if (rowL[y] >= 0 && toZ(y.toFloat()) >= zBottom) {
                xMin = min(xMin, toX(rowL[y].toFloat())); xMax = max(xMax, toX(rowR[y].toFloat()))
            }
            xMin = max(xMin, hcx - 1.5f * headW); xMax = min(xMax, hcx + 1.5f * headW)
        }
        if (longHair) for (x in 0 until W) if (lowHair[x] >= 0) { xMin = min(xMin, toX(x.toFloat())); xMax = max(xMax, toX(x.toFloat())) }
        val yMin = hy0 - hairThick - 0.4f * headD; val yMax = hy1 + hairThick + 0.5f * headD
        val ext = max(xMax - xMin, max(yMax - yMin, zTop - zBottom))
        val pad = 3
        val cell = ext / (n - 1 - 2 * pad)
        val lo = floatArrayOf((xMin + xMax) / 2 - cell * (n - 1) / 2, (yMin + yMax) / 2 - cell * (n - 1) / 2, zBottom - pad * cell)
        val field = FloatArray(n * n * n)
        val hBox = floatArrayOf(hx0 - hairThick - 2 * cell, hx1 + hairThick + 2 * cell, hy0 - hairThick - 2 * cell, hy1 + hairThick + 2 * cell,
            chinZ - 0.6f * headH, hz1 + hairThick + 2 * cell)
        progress("Volume (${n}³)…", 0.2f)
        val doneK = java.util.concurrent.atomic.AtomicInteger()
        IntStream.range(0, n).parallel().forEach { kk ->
            val z = lo[2] + kk * cell
            for (j in 0 until n) {
                val y = lo[1] + j * cell
                for (i in 0 until n) {
                    val q = i + n * (j + n * kk)
                    if (i < pad || j < pad || kk < pad || i >= n - pad || j >= n - pad || kk >= n - pad) { field[q] = -cell; continue }
                    val x = lo[0] + i * cell
                    var v = body(x, y, z)
                    v = smax(v, neck(x, y, z), 0.04f * headH)
                    if (x in hBox[0]..hBox[1] && y in hBox[2]..hBox[3] && z in hBox[4]..hBox[5]) {
                        v = smax(v, -headSd(x, y, z), 0.02f * headH)
                        for (e in eyes) v = max(v, eyeR - hypot3(x - e[0], y - e[1], z - e[2]))
                        v = max(v, hairFn(x, y, z))
                    } else if (longHair) v = max(v, hairFn(x, y, z))
                    field[q] = v.coerceIn(-4 * cell, 4 * cell)
                }
            }
            val d = doneK.incrementAndGet()
            if (d % 16 == 0) progress("Volume (${n}³)…", 0.2f + 0.6f * d / n)
        }

        progress("Superficie…", 0.82f)
        val m0 = SurfaceNets.build(field, n)
        if (m0.tCount == 0) throw IllegalStateException("Volume vuoto: la figura non si è formata.")
        val pos = m0.pos
        for (v in 0 until m0.vCount) for (c in 0..2) pos[v * 3 + c] = lo[c] + pos[v * 3 + c] * cell

        // ---------------------------------------------------------------- 6. colori
        progress("Colori…", 0.9f)
        // davanti visibile: per ogni colonna (x, z) la prima cella piena venendo da −Y
        val frontJ = IntArray(n * n) { Int.MAX_VALUE }
        for (kk in 0 until n) for (i in 0 until n) {
            for (j in 0 until n) if (field[i + n * (j + n * kk)] > 0f) { frontJ[i + n * kk] = j; break }
        }
        val col = FloatArray(pos.size)
        val skinF = FloatArray(3) { skin[it] / 255f }; val hairF = FloatArray(3) { hairCol[it] / 255f }
        for (v in 0 until m0.vCount) {
            val x = pos[v * 3]; val y = pos[v * 3 + 1]; val z = pos[v * 3 + 2]
            val i = ((x - lo[0]) / cell).toInt().coerceIn(0, n - 1); val kk = ((z - lo[2]) / cell).toInt().coerceIn(0, n - 1)
            val fj = frontJ[i + n * kk]
            val visible = fj != Int.MAX_VALUE && (y - lo[1]) / cell <= fj + 1.5f
            val px = toPx(x); val py = toPy(z)
            val inPhoto = px >= 0 && py >= 0 && px < W - 1 && py < H - 1 && ph.alpha[py.toInt() * W + px.toInt()] > 0.5f
            // mini figura: il corpo non viene dalla foto, solo testa e capelli prendono i suoi colori
            val miniBody = style == Style.MINI && z < chinZ - 0.05f * headH
            val c: FloatArray = if (miniBody) {
                val legs = z < chinZ - 0.85f * headH
                val hairHere = longHair && hairFn(x, y, z) > body(x, y, z)
                if (hairHere) hairF else FloatArray(3) { (cloth[it] / 255f) * (if (legs) 0.6f else 1f) }
            } else if (visible && inPhoto) bilinear(ph.px, W, H, px, py)
            else {
                val inHead = x in hBox[0]..hBox[1] && y in hBox[2]..hBox[3] && z in hBox[4]..hBox[5]
                val hv = if (inHead) -headSd(x, y, z) else -1e9f
                val hairV = if (inHead || longHair) hairFn(x, y, z) else -1e9f
                when {
                    hairV > hv && hairV > -cell -> hairF
                    hv > -cell -> skinF
                    else -> {
                        val ry = py.toInt().coerceIn(0, H - 1)
                        FloatArray(3) { rowCol[ry][it] / 255f }
                    }
                }
            }
            col[v * 3] = c[0]; col[v * 3 + 1] = c[1]; col[v * 3 + 2] = c[2]
        }

        // ---------------------------------------------------------------- 7. misura e posizione
        val (mn, mx) = Mesh(pos, m0.idx).bounds()
        val s = heightMm / (mx[2] - mn[2]).coerceAtLeast(1e-3f)
        val ox = (mn[0] + mx[0]) / 2; val oy = (mn[1] + mx[1]) / 2
        for (v in 0 until m0.vCount) {
            pos[v * 3] = (pos[v * 3] - ox) * s; pos[v * 3 + 1] = (pos[v * 3 + 1] - oy) * s; pos[v * 3 + 2] = (pos[v * 3 + 2] - mn[2]) * s
        }
        stats["scala"] = s; stats["triangoli"] = m0.tCount; stats["griglia"] = n
        stats["pelle"] = skin.toList(); stats["colore_capelli"] = hairCol.toList(); stats["colore_vestiti"] = cloth.toList()
        progress("Fatto", 1f)
        return Result(Mesh(pos, m0.idx, col), notes, stats)
    }

    // ------------------------------------------------------------------ strumenti
    /** Distanza (mm) da un oggetto su una griglia m³: 0 dentro, cresce fuori (smusso 3-4-5 in due passate). */
    class Dist3(val lo: FloatArray, val st: FloatArray, val m: Int, val d: FloatArray) {
        fun at(x: Float, y: Float, z: Float): Float {
            val fx = (x - lo[0]) / st[0]; val fy = (y - lo[1]) / st[1]; val fz = (z - lo[2]) / st[2]
            if (fx < 0 || fy < 0 || fz < 0 || fx > m - 1 || fy > m - 1 || fz > m - 1) return 1e4f
            return ShapeGuide.trilinear(d, m, fx, fy, fz)
        }

        /** Media 3×3×3 ripetuta: toglie le sfaccettature della distanza a smusso (capelli lisci, non a scalini). */
        fun blur(times: Int) {
            val tmp = FloatArray(d.size)
            repeat(times) {
                for (axis in 0..2) {
                    val stride = when (axis) { 0 -> 1; 1 -> m; else -> m * m }
                    for (q in d.indices) {
                        val c = when (axis) { 0 -> q % m; 1 -> (q / m) % m; else -> q / (m * m) }
                        val a = if (c > 0) d[q - stride] else d[q]; val b = if (c < m - 1) d[q + stride] else d[q]
                        tmp[q] = (a + 2 * d[q] + b) / 4f
                    }
                    System.arraycopy(tmp, 0, d, 0, d.size)
                }
            }
        }

        companion object {
            fun of(inside: (Float, Float, Float) -> Boolean, lo: FloatArray, hi: FloatArray, m: Int): Dist3 {
                val st = FloatArray(3) { (hi[it] - lo[it]) / (m - 1) }
                val d = FloatArray(m * m * m)
                IntStream.range(0, m).parallel().forEach { k ->
                    for (j in 0 until m) for (i in 0 until m)
                        d[i + m * (j + m * k)] = if (inside(lo[0] + i * st[0], lo[1] + j * st[1], lo[2] + k * st[2])) 0f else 1e9f
                }
                // vicini «prima» del punto nell'ordine di scansione, col loro peso (3 faccia, 4 spigolo, 5 angolo)
                val off = ArrayList<IntArray>()
                for (dk in -1..0) for (dj in -1..1) for (di in -1..1) {
                    if (dk == 0 && (dj > 0 || (dj == 0 && di >= 0))) continue
                    val nz = abs(di) + abs(dj) + abs(dk)
                    off.add(intArrayOf(di, dj, dk, when (nz) { 1 -> 3; 2 -> 4; else -> 5 }))
                }
                fun pass(fwd: Boolean) {
                    val sg = if (fwd) 1 else -1
                    for (kk in 0 until m) { val k = if (fwd) kk else m - 1 - kk
                        for (jj in 0 until m) { val j = if (fwd) jj else m - 1 - jj
                            for (ii in 0 until m) { val i = if (fwd) ii else m - 1 - ii
                                val q = i + m * (j + m * k)
                                var v = d[q]; if (v == 0f) continue
                                for (o in off) {
                                    val a = i + sg * o[0]; val b = j + sg * o[1]; val c = k + sg * o[2]
                                    if (a < 0 || b < 0 || c < 0 || a >= m || b >= m || c >= m) continue
                                    val t = d[a + m * (b + m * c)] + o[3]
                                    if (t < v) v = t
                                }
                                d[q] = v
                            }
                        }
                    }
                }
                pass(true); pass(false)
                val unit = (st[0] + st[1] + st[2]) / 9f   // 3 = un passo
                for (q in d.indices) d[q] = min(d[q], 3e8f) * unit
                return Dist3(lo, st, m, d)
            }
        }
    }

    /** Unione morbida (raccordo di raggio r) di due volumi «positivo dentro». */
    fun smax(a: Float, b: Float, r: Float): Float {
        if (a < -1e8f) return b; if (b < -1e8f) return a
        val h = (0.5f + 0.5f * (a - b) / r).coerceIn(0f, 1f)
        return b + (a - b) * h + r * h * (1 - h)
    }

    private fun hypot3(a: Float, b: Float, c: Float) = sqrt(a * a + b * b + c * c)

    /** Capsula fra due punti, raggio r: positivo dentro. */
    fun capsule(x: Float, y: Float, z: Float, ax: Float, ay: Float, az: Float, bx: Float, by: Float, bz: Float, r: Float): Float {
        val ux = bx - ax; val uy = by - ay; val uz = bz - az
        val l2 = (ux * ux + uy * uy + uz * uz).coerceAtLeast(1e-9f)
        val t = (((x - ax) * ux + (y - ay) * uy + (z - az) * uz) / l2).coerceIn(0f, 1f)
        return r - hypot3(x - (ax + t * ux), y - (ay + t * uy), z - (az + t * uz))
    }

    private fun median(a: ArrayList<Int>): Int { if (a.isEmpty()) return 128; a.sort(); return a[a.size / 2] }

    private fun bilinear(px: IntArray, w: Int, h: Int, x: Float, y: Float): FloatArray {
        val x0 = floor(x).toInt().coerceIn(0, w - 2); val y0 = floor(y).toInt().coerceIn(0, h - 2)
        val tx = (x - x0).coerceIn(0f, 1f); val ty = (y - y0).coerceIn(0f, 1f)
        val o = FloatArray(3)
        for ((c, sh) in intArrayOf(16, 8, 0).withIndex()) {
            fun ch(q: Int) = ((px[q] shr sh) and 255) / 255f
            val a = ch(y0 * w + x0) * (1 - tx) + ch(y0 * w + x0 + 1) * tx
            val b = ch((y0 + 1) * w + x0) * (1 - tx) + ch((y0 + 1) * w + x0 + 1) * tx
            o[c] = a * (1 - ty) + b * ty
        }
        return o
    }

    /** Distanza con segno (pixel, + dentro) da una maschera, smusso 3-4 in due passate. */
    fun signedDistance(m: BooleanArray, w: Int, h: Int): FloatArray {
        fun chamfer(inside: Boolean): FloatArray {
            val d = FloatArray(w * h) { if (m[it] == inside) 1e9f else 0f }
            for (y in 0 until h) for (x in 0 until w) {
                val q = y * w + x; if (d[q] == 0f) continue
                var v = d[q]
                if (x > 0) v = min(v, d[q - 1] + 3)
                if (y > 0) { v = min(v, d[q - w] + 3); if (x > 0) v = min(v, d[q - w - 1] + 4); if (x < w - 1) v = min(v, d[q - w + 1] + 4) }
                d[q] = v
            }
            for (y in h - 1 downTo 0) for (x in w - 1 downTo 0) {
                val q = y * w + x; if (d[q] == 0f) continue
                var v = d[q]
                if (x < w - 1) v = min(v, d[q + 1] + 3)
                if (y < h - 1) { v = min(v, d[q + w] + 3); if (x < w - 1) v = min(v, d[q + w + 1] + 4); if (x > 0) v = min(v, d[q + w - 1] + 4) }
                d[q] = v
            }
            return d
        }
        val din = chamfer(true); val dout = chamfer(false)
        return FloatArray(w * h) { q -> (if (m[q]) min(din[q], 3e8f) else -min(dout[q], 3e8f)) / 3f }
    }

    /** Lisciatura di Laplace dei vertici (lineamenti più morbidi per la mini figura). */
    fun smooth(v: FloatArray, tri: IntArray, iters: Int, lambda: Float) {
        val nv = v.size / 3
        val nb = Array(nv) { HashSet<Int>(8) }
        for (t in 0 until tri.size / 3) {
            val a = tri[t * 3]; val b = tri[t * 3 + 1]; val c = tri[t * 3 + 2]
            nb[a].add(b); nb[a].add(c); nb[b].add(a); nb[b].add(c); nb[c].add(a); nb[c].add(b)
        }
        val tmp = FloatArray(v.size)
        repeat(iters) {
            for (i in 0 until nv) {
                val s = nb[i]
                if (s.isEmpty()) { for (c in 0..2) tmp[i * 3 + c] = v[i * 3 + c]; continue }
                for (c in 0..2) {
                    var a = 0f; for (j in s) a += v[j * 3 + c]
                    tmp[i * 3 + c] = v[i * 3 + c] + lambda * (a / s.size - v[i * 3 + c])
                }
            }
            System.arraycopy(tmp, 0, v, 0, v.size)
        }
    }
}
