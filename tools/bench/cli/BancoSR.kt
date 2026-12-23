import it.nik.foto3d.engine.*
import it.nik.foto3d.mesh.*
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * La strada di TripoSR col codice VERO dell'app: volume → allineamento → guida della forma → testa → mani → mesh.
 * Legge la cartella di bench_tripoSR.py e scrive una mesh per ogni ricetta (mesh_<ricetta>.bin), per misurare chi aiuta e chi no.
 *
 *   java … BancoSRKt <cartella> <testa.bin> <ricette separate da virgola>
 *   ricetta = lettere: S sagoma rifilata, L retro da lib.bin (P = peso pieno 0,6), R superficie rifinita (fine.f32), C scalpello, D scalpello con le ombre della foto, G profondità generale (peso 0,6), Z zone fini (viso, mani), K testa resa sottile come una maschera, T testa, M mani, N rilievo dalle normali; «motore» = niente
 */
private fun fl(f: File): FloatArray { val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); return FloatArray(b.remaining()).also { b.get(it) } }
private fun put(f: File, m: Mesh) {
    val b = ByteBuffer.allocate(8 + m.pos.size * 4 + m.idx.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    b.putInt(m.pos.size / 3); b.putInt(m.idx.size / 3); b.asFloatBuffer().put(m.pos); b.position(8 + m.pos.size * 4); b.asIntBuffer().put(m.idx); f.writeBytes(b.array())
}
private fun box(p: FloatArray, grow: Float): FloatArray {
    val xs = p.indices.filter { it % 3 == 0 }.map { p[it] }; val ys = p.indices.filter { it % 3 == 1 }.map { p[it] }
    val cx = (xs.min() + xs.max()) / 2; val cy = (ys.min() + ys.max()) / 2; val hw = (xs.max() - xs.min()) / 2 * grow; val hh = (ys.max() - ys.min()) / 2 * grow
    return floatArrayOf(cx - hw, cy - hh, cx + hw, cy + hh)
}

/** Punti in coordinate della foto intera (da quelle dell'immagine preparata). */
private fun toPhoto(d: File, p: FloatArray): FloatArray { val f = frame(d); return FloatArray(p.size) { i -> when (i % 3) { 0 -> f[0] + p[i] * f[2]; 1 -> f[1] + p[i] * f[2]; else -> p[i] * f[2] } } }
private fun frame(d: File): FloatArray { val k = File(d, "foto.txt").readText().trim().split(" ").map { it.toFloat() }; return floatArrayOf(k[1] - (k[5] - k[3]) / 2, k[2] - (k[5] - k[4]) / 2, k[5] / k[0]) }
private fun list(d: File, kind: String) = (0..5).map { File(d, "${kind}_$it.f32") }.filter { it.exists() }.map { fl(it) }

/** ritagli <cartella>: per ogni viso piccolo la maschera della testa (testa_k.f32, W×H della foto) */
private fun ritagli(d: File) {
    val k = File(d, "foto.txt").readText().trim().split(" ").map { it.toInt() }; val W = k[6]; val H = k[7]
    val faces = list(d, "viso").map { toPhoto(d, it) }; val hands = list(d, "mano").map { toPhoto(d, it) }
    faces.forEachIndexed { h, p ->
        val b = box(p, 1f); val sz = maxOf(b[2] - b[0], b[3] - b[1]) / maxOf(k[3], k[4]); println("viso $h: %.2f del soggetto".format(sz))
        val s = HeadPatch.shape(p, W, H, hands, faces.filter { it !== p })!!
        println("  sagoma: sinistra ${s.left} destra ${s.right}, foto finisce sopra: ${s.tightTop}")
        val o = FloatArray(W * H) { q -> (s.crop(q % W + 0.5f, q / W + 0.5f) / 2f + 0.5f).coerceIn(0f, 1f) }
        File(d, "testa_$h.f32").writeBytes(ByteBuffer.allocate(o.size * 4).order(ByteOrder.LITTLE_ENDIAN).also { it.asFloatBuffer().put(o) }.array())
    }
}

/** innesto <cartella> <testa.bin>: le teste generate a parte (<cartella>_testaK) rimesse nel volume */
private fun align(d: File, g: FloatArray, n: Int, thr: Float, r: Float): PhotoAlign.Cand {
    val m = Printable.build(g, n, thr, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null, progress = { _, _ -> }).world
    val st = maxOf(1, m.size / 3 / 60_000); val sp = FloatArray(((m.size / 3 + st - 1) / st) * 3) { m[(it / 3) * st * 3 + it % 3] }
    val k = File(d, "foto.txt").readText().trim().split(" ").map { it.toInt() }; val f = frame(d); val W = k[6]; val H = k[7]
    val inP: (Float, Float) -> Boolean = { u, v -> val e = 0.012f * maxOf(W, H); val x = f[0] + u * f[2]; val y = f[1] + v * f[2]; x >= e && y >= e && x <= W - 1 - e && y <= H - 1 - e }
    val c = PhotoAlign.candidates(k[0], fl(File(d, "maschera.f32")), inP, sp, listOf(0, 4), tilt = true); val b = c.maxOf { it.iou }
    return c.filter { it.iou >= b - 0.04f }.maxBy { it.view.dx }
}

private fun innesto(d: File, tpl: String) {
    val c = File(d, "campo.txt").readText().trim().split(" "); val nf = c[0].toInt(); val r = c[2].toFloat(); val thr = c[3].toFloat()
    // G0 = griglia del motore come sul telefono (di serie 160), G1 = griglia dopo l'infittimento
    val fine = fl(File(d, "campo.f32")); val e0 = System.getenv("G0")?.toInt() ?: nf; val n = System.getenv("G1")?.toInt() ?: e0
    val g = HeadPatch.regrid(HeadPatch.regrid(fine, nf, e0), e0, n); Printable.dropSpecks(g, n, thr); val g0 = g.copyOf()
    val W = File(d, "foto.txt").readText().trim().split(" "); val faces = list(d, "viso").map { toPhoto(d, it) }; val hands = list(d, "mano").map { toPhoto(d, it) }
    val vb = align(d, g, n, thr, r); val fb = frame(d); println("corpo IoU %.3f".format(vb.flatIou))
    vb.flat.let { v -> File(d, "vista.txt").writeText("${v.dx} ${v.dy} ${v.hx} ${v.hy} ${v.au} ${v.bu} ${v.av} ${v.bv} ${fb[0]} ${fb[1]} ${fb[2]}") }
    val done = ArrayList<Triple<HeadPatch.Placement, FloatArray, Int>>()
    faces.forEachIndexed { h, p ->
        val t = File(d.path + "_testa$h"); if (!File(t, "campo.f32").exists()) return@forEachIndexed
        val nh = File(t, "campo.txt").readText().trim().split(" ")[0].toInt(); val hg = fl(File(t, "campo.f32")); Printable.dropSpecks(hg, nh, thr)
        val s = HeadPatch.shape(p, W[6].toInt(), W[7].toInt(), hands, faces.filterIndexed { i, _ -> i != h })!!
        val vh = align(t, hg, nh, thr, r); val fh = frame(t); val o = File(t, "origine.txt").readText().trim().split(" ").map { it.toFloat() }
        val tk = File(t, "foto.txt").readText().trim().split(" ").map { it.toInt() }
        val head = HeadPatch.Frame(vh.flat, fh[0] + o[0], fh[1] + o[1], fh[2])
        // la testa in creta per MediaPipe (creta.py scrive i punti ritrovati)
        val win = HeadPatch.window(p); val fc = File(t, "creta.png"); val gen = File(t, "creta_punti.f32")
        fun clay(name: String) { val im = java.awt.image.BufferedImage(512, 512, 1); im.setRGB(0, 0, 512, 512, HeadPatch.clay(head, hg, nh, thr, r, win), 0, 512); javax.imageio.ImageIO.write(im, "png", File(t, name)) }
        val t0 = System.currentTimeMillis(); clay("creta.png"); println("creta: ${System.currentTimeMillis() - t0} ms")
        ProcessBuilder("python3", (System.getenv("BANCO") ?: "tools/bench") + "/creta.py", fc.path, gen.path, File(tpl).absoluteFile.parent).inheritIO().start().waitFor()
        val made = if (gen.exists() && System.getenv("SENZA") == null) fl(gen).let { m -> FloatArray(m.size) { i -> val z = win[2] / 512; when (i % 3) { 0 -> win[0] + m[i] * z; 1 -> win[1] + m[i] * z; else -> m[i] * z } } } else null
        val wp = made?.let { HeadPatch.warp(p, it, s.w) }; println("lineamenti: spostati in media di ${wp?.before} larghezze di viso")
        val pl = HeadPatch.place(HeadPatch.Frame(vb.flat, fb[0], fb[1], fb[2]), g0, n, head, hg, nh, thr, r, s, p, wp)
        if (pl == null || !gen.exists()) { println("testa $h: IoU %.3f, scartata".format(vh.flatIou)); return@forEachIndexed }
        // i punti del viso nell'immagine preparata della testa, dagli stessi punti della foto
        val pg = made ?: p; val pp = FloatArray(pg.size) { i -> when (i % 3) { 0 -> (pg[i] - fh[0] - o[0]) / fh[2]; 1 -> (pg[i] - fh[1] - o[1]) / fh[2]; else -> pg[i] / fh[2] } }
        val fill = HeadPatch.fill(HeadFit.load(File(tpl))!!, pp, hg, nh, thr, r, vh.flat, fl(File(t, "maschera.f32"))) { u, v -> val x = fh[0] + u * fh[2]; val y = fh[1] + v * fh[2]; x >= 0 && y >= 0 && x < tk[6] && y < tk[7] }
        val t1 = System.currentTimeMillis(); if (System.getenv("SENZAM") == null) println("lato chiuso: ${HeadPatch.mend(hg, nh, thr, r, head, s)} celle, ${System.currentTimeMillis() - t1} ms")
        println("testa $h: IoU %.3f, riempite %d, scala %.3f, profondità %.3f, celle cambiate %d".format(vh.flatIou, fill, pl.k, pl.shift, HeadPatch.apply(g, n, r, thr, pl, hg, nh))); done.add(Triple(pl, hg, nh))
    }
    // profili: punti in profilo_N.f32 (pixel della foto), capelli in capelli_N.f32 (x0, y0, passo, larghezza, altezza, 0/1)
    val molds = ArrayList<HeadMold.Mold>(); val gs = HandParts.slope(g0, n, thr, r)
    for (h in 0..3) { val pf = File(d, "profilo_$h.f32"); if (!pf.exists()) break
        val hair = File(d, "capelli_$h.f32").takeIf { it.exists() }?.let { f -> val a = fl(f); HeadMold.Mask(a[0], a[1], a[2], a[3].toInt(), a[4].toInt(), BooleanArray(a[3].toInt() * a[4].toInt()) { a[5 + it] > 0.5f }) }
        val t0 = System.currentTimeMillis(); val m = HeadMold.build(HeadFit.load(File(tpl))!!, fl(pf), HeadPatch.Frame(vb.flat, fb[0], fb[1], fb[2]), g0, n, thr, r, hair)
        if (m == null) { println("profilo $h: non adattato"); continue }
        put(File(d, "mesh_stampo.bin"), Mesh(m.fit.v, m.fit.tri))
        println("profilo $h: errore %.3f, cranio ×%.2f, celle %d, %d ms".format(m.fit.err, m.grown, HeadMold.apply(g, n, r, thr, m, gs), System.currentTimeMillis() - t0)); molds.add(m) }
    val cl = 2 * r / (nf - 1)
    val res = Printable.build(g, n, thr, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null, progress = { _, _ -> }, densityFn = { q ->
        var o = FloatArray(q.size / 3) { i -> ShapeGuide.trilinear(fine, nf, (q[i * 3] + r) / cl, (q[i * 3 + 1] + r) / cl, (q[i * 3 + 2] + r) / cl) }
        for ((pl, hg, nh) in done) o = HeadPatch.values(q, o, g, n, r, pl) { p -> val e = FloatArray(3); FloatArray(p.size / 3) { i -> p.copyInto(e, 0, i * 3, i * 3 + 3); HeadPatch.sample(hg, nh, r, e) } }; for (m in molds) o = HeadMold.values(q, o, g, n, r, m); o })
    put(File(d, "mesh_innesto.bin"), Mesh(res.world, res.mesh.idx)); println(res.warnings)
    // com'è nell'app: anche il rilievo dalle normali della foto
    val nm = listOf("moge_b", "sapiens").map { File(d, "normali_$it.f32") }.firstOrNull { it.exists() }?.let { NormalMap.unpack(fl(it)) } ?: return
    val k = W.map { it.toInt() }; val size = k[0]; val mask = fl(File(d, "maschera.f32")); val toP: (Float, Float, FloatArray) -> Unit = { u, v, o -> o[0] = fb[0] + u * fb[2]; o[1] = fb[1] + v * fb[2] }
    val inP: (Float, Float) -> Boolean = { u, v -> val e = 0.012f * maxOf(k[6], k[7]); val x = fb[0] + u * fb[2]; val y = fb[1] + v * fb[2]; x >= e && y >= e && x <= k[6] - 1 - e && y <= k[7] - 1 - e }
    var cur = vb; val cell = 2f * r / (n - 1)
    val dens = { q: FloatArray ->
        var o = FloatArray(q.size / 3) { i -> ShapeGuide.trilinear(fine, nf, (q[i * 3] + r) / cl, (q[i * 3 + 1] + r) / cl, (q[i * 3 + 2] + r) / cl) }
        for ((pl, hg, nh) in done) o = HeadPatch.values(q, o, g, n, r, pl) { p -> val e = FloatArray(3); FloatArray(p.size / 3) { i -> p.copyInto(e, 0, i * 3, i * 3 + 3); HeadPatch.sample(hg, nh, r, e) } }; for (m in molds) o = HeadMold.values(q, o, g, n, r, m); o }
    for (mode in listOf("N", "F")) {
        val r2 = Printable.build(g, n, thr, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null, progress = { _, _ -> }, densityFn = dens,
            surfaceFn = { w, nor -> val st = maxOf(1, w.size / 3 / 60_000); val thin = { x: FloatArray -> FloatArray(((x.size / 3 + st - 1) / st) * 3) { x[(it / 3) * st * 3 + it % 3] } }
                cur = PhotoAlign.refine(listOf(vb), mask, inP, thin(w), thin(nor), nm, toP); val cv = cur.view
                println("vista: inclinazione %.1f° vicinanza %.2f giro %.1f° IoU %.3f".format(Math.toDegrees(cv.pitch.toDouble()), cv.persp, Math.toDegrees(kotlin.math.atan2(cv.dy, cv.dx).toDouble()), cur.iou))
                // di quanti pixel della foto si sposta il viso fra le due viste
                for ((pl, _, _) in done) { val o = FloatArray(3); var sx = 0.0; var sy = 0.0; var c = 0; val tv = cv.toView(w)
                    for (q in 0 until w.size / 3 step 7) { if (pl.map(w[q * 3], w[q * 3 + 1], w[q * 3 + 2], o) < 1f || nor[q * 3] * cv.dx + nor[q * 3 + 1] * cv.dy < 0.5f) continue
                        sx += (cv.u(tv[q * 3], tv[q * 3 + 1]) - vb.flat.u(w[q * 3], w[q * 3 + 1])) * fb[2]; sy += (cv.v(tv[q * 3 + 2]) - vb.flat.v(w[q * 3 + 2])) * fb[2]; c++ }
                    println("il viso si sposta di %.1f, %.1f px".format(sx / c, sy / c)) } },
            normalFn = { w, nor -> NormalAlign.targets(w, nor, if (mode == "F") vb.flat else cur.view, mask, 2.5f * cell, toP, nm, grazing = 0.25f) })
        put(File(d, "mesh_innesto$mode.bin"), Mesh(r2.world, r2.mesh.idx)); println("$mode ${r2.warnings}")
    }
}

fun main(a: Array<String>) {
    if (a[0] == "ritagli") { ritagli(File(a[1])); return }
    // profili <cartella> <capelli.f32> <misura minima> <script che prova i riquadri>: scrive profilo_N.f32
    if (a[0] == "profili") {
        val d = File(a[1]); val h = fl(File(a[2])); val hair = HeadMold.Mask(h[0], h[1], h[2], h[3].toInt(), h[4].toInt(), BooleanArray(h[3].toInt() * h[4].toInt()) { h[5 + it] > 0.5f })
        val known = list(d, "viso").map { toPhoto(d, it) }.map { p -> val b = box(p, 1f); floatArrayOf((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, maxOf(b[2] - b[0], b[3] - b[1])) }
        var c = 0; for (k in 0..3) File(d, "profilo_$k.f32").delete()
        HeadMold.looks(hair, known, a[3].toFloat()).forEachIndexed { i, l ->
            File(d, "prove.txt").writeText(l.joinToString("\n") { "${it.cx} ${it.cy} ${it.side} ${it.deg}" })
            ProcessBuilder("python3", a[4], d.path, File(d, "prove.txt").path, File(d, "prove").path).inheritIO().start().waitFor()
            val hits = l.indices.mapNotNull { q -> File(d, "prove_$q.f32").takeIf { it.exists() }?.let { f -> l[q].back(fl(f), 512).also { f.delete() } } }
            val p = HeadMold.agree(hits); println("chioma $i: ${l.size} prove, ${hits.size} visi, ${if (p == null) "niente" else "profilo trovato"}")
            if (p != null) File(d, "profilo_${c++}.f32").writeBytes(ByteBuffer.allocate(p.size * 4).order(ByteOrder.LITTLE_ENDIAN).also { it.asFloatBuffer().put(p) }.array())
        }
        return
    }
    if (a[0] == "innesto") { innesto(File(a[1]), a[2]); return }
    val d = File(a[0]); val recipes = a[2].split(",")
    val c = File(d, "campo.txt").readText().trim().split(" "); val n = c[0].toInt(); val r = c[2].toFloat(); val thr = c[3].toFloat()
    val raw = fl(File(d, "campo.f32")); var g = raw
    val k = File(d, "foto.txt").readText().trim().split(" ").map { it.toInt() }
    val size = k[0]; val x0 = k[1]; val y0 = k[2]; val cw = k[3]; val ch = k[4]; val side = k[5]; val W = k[6]; val H = k[7]
    val mask = fl(File(d, "maschera.f32"))
    fun px(u: Float) = x0 + u * side / size - (side - cw) / 2f
    fun py(v: Float) = y0 + v * side / size - (side - ch) / 2f
    val inPhoto: (Float, Float) -> Boolean = { u, v -> val m = 0.012f * maxOf(W, H); px(u) >= m && py(v) >= m && px(u) <= W - 1 - m && py(v) <= H - 1 - m }
    val nm = listOf("moge_b", "sapiens").map { File(d, "normali_$it.f32") }.firstOrNull { it.exists() }?.let { NormalMap.unpack(fl(it)) }
    val toPhoto: (Float, Float, FloatArray) -> Unit = { u, v, o -> o[0] = px(u); o[1] = py(v) }
    val fine by lazy { val a0 = fl(File(d, "fine.f32")); val m = Math.round(Math.cbrt(a0.size.toDouble())).toInt(); a0 to m }
    val dens: (FloatArray) -> FloatArray = { p -> val (a0, m) = fine; val cl = 2f * r / (m - 1); FloatArray(p.size / 3) { ShapeGuide.trilinear(a0, m, (p[it * 3] + r) / cl, (p[it * 3 + 1] + r) / cl, (p[it * 3 + 2] + r) / cl) } }
    /** PhotoColor.shading: luminosità, visibilità e colore della foto per ogni punto. */
    fun shade(w: FloatArray, vw: ShapeGuide.View): ShadeSample {
        val rgb = fl(File(d, "rgb.f32")); val m = w.size / 3; val see = vw.toView(w); val gg = 256; val tol = 2.5f * 2f * r / (n - 1)
        val lum = FloatArray(m); val vis = FloatArray(m); val chr = FloatArray(m * 2); val cellOf = IntArray(m); val front = FloatArray(gg * gg) { -Float.MAX_VALUE }
        for (v in 0 until m) { val a0 = (vw.u(see[v * 3], see[v * 3 + 1]) / size * gg).toInt(); val b0 = (vw.v(see[v * 3 + 2]) / size * gg).toInt()
            cellOf[v] = if (a0 in 0 until gg && b0 in 0 until gg) b0 * gg + a0 else -1; if (cellOf[v] >= 0) front[cellOf[v]] = maxOf(front[cellOf[v]], vw.depth(see[v * 3], see[v * 3 + 1])) }
        for (v in 0 until m) { if (cellOf[v] < 0) continue
            val u = vw.u(see[v * 3], see[v * 3 + 1]); val vv = vw.v(see[v * 3 + 2]); val al = mask[vv.toInt().coerceIn(0, size - 1) * size + u.toInt().coerceIn(0, size - 1)]
            val t = (1f - (front[cellOf[v]] - vw.depth(see[v * 3], see[v * 3 + 1])) / tol).coerceIn(0f, 1f); vis[v] = t * t * (3 - 2 * t) * ((al - 0.6f) * 2.5f).coerceIn(0f, 1f); if (vis[v] <= 0f) continue
            val X = (px(u) - 0.5f).coerceIn(0f, W - 1.01f); val Y = (py(vv) - 0.5f).coerceIn(0f, H - 1.01f); val i = X.toInt(); val j = Y.toInt(); val fx = X - i; val fy = Y - j
            val c3 = FloatArray(3) { c -> val q = { a: Int, b: Int -> rgb[(b * W + a) * 3 + c] }; (q(i, j) * (1 - fx) + q(i + 1, j) * fx) * (1 - fy) + (q(i, j + 1) * (1 - fx) + q(i + 1, j + 1) * fx) * fy }
            lum[v] = 0.299f * c3[0] + 0.587f * c3[1] + 0.114f * c3[2]; val s0 = c3.sum() + 0.03f; chr[v * 2] = c3[0] / s0; chr[v * 2 + 1] = c3[1] / s0 }
        return ShadeSample(lum, vis, chr)
    }
    fun build(name: String, relief: Boolean, save: Boolean = true, fit: PhotoAlign.Cand? = null): Mesh {
        val cell = 2f * r / (n - 1); var cur = fit
        val res = Printable.build(g, n, thr, r, PrintParams(null, "max", false, 0f, Up.PZ), colorFn = null, progress = { _, _ -> },
            densityFn = if ('R' in name || 'C' in name || 'D' in name) dens else null, sculpt = 'C' in name || 'D' in name,
            shadeFn = if ('D' in name && fit != null) { w -> shade(w, fit.view) } else null,
            surfaceFn = if (relief && fit != null && nm != null) { w, nor ->
                val st = maxOf(1, w.size / 3 / 60_000); fun thin(x: FloatArray) = FloatArray(((x.size / 3 + st - 1) / st) * 3) { x[(it / 3) * st * 3 + it % 3] }
                cur = PhotoAlign.refine(listOf(fit), mask, inPhoto, thin(w), thin(nor), nm, toPhoto) } else null,
            normalFn = if (relief && fit != null && nm != null) { w, nor ->
                val t = Thresholds.reliefTrust(cur!!.iou)
                if (t <= 0.05f) null else NormalAlign.targets(w, nor, cur!!.view, mask, 2.5f * cell, toPhoto, nm, grazing = 0.25f).also { if (t < 1f) for (v in it.vis.indices) it.vis[v] *= t }
            } else null)
        val m = Mesh(res.world, res.mesh.idx); if (save) put(File(d, "mesh_$name.bin"), m)
        println("$name: ${m.tCount} triangoli, pieno ${g.count { it > thr }} celle ${res.warnings}"); return m
    }
    val m0 = build("motore", false, "motore" in recipes)
    val sp = m0.pos.let { p -> val st = maxOf(1, p.size / 3 / 60_000); FloatArray(((p.size / 3 + st - 1) / st) * 3) { p[(it / 3) * st * 3 + it % 3] } }
    val cands = PhotoAlign.candidates(size, mask, inPhoto, sp, listOf(0, 4), tilt = true)
    val best = cands.maxOf { it.iou }
    val f = cands.filter { it.iou >= best - 0.04f }.maxBy { it.view.dx }
    println("allineamento: IoU %.3f (dritta %.3f), giro %.1f°, inclinazione %.1f°, vicinanza %.2f".format(f.iou, f.flatIou, Math.toDegrees(Math.atan2(f.view.dy.toDouble(), f.view.dx.toDouble())), Math.toDegrees(f.view.pitch.toDouble()), f.view.persp))
    val view = f.flat
    fun all(kind: String) = (0..5).map { File(d, "${kind}_$it.f32") }.filter { it.exists() }.map { fl(it) }
    val faces = all("viso"); val hands = all("mano")
    for (rec in recipes) if (rec != "motore") {
        g = raw.copyOf()
        println("frammenti tolti: ${Printable.dropSpecks(g, n, thr)}")
        if ('S' in rec) println("sagoma: tolte ${PhotoAlign.carve(g, n, thr, r, 6, listOf(PhotoAlign.Shot(f.view, mask, inPhoto)))} su ${raw.count { it > thr }}")
        if ('G' in rec || 'Z' in rec || 'L' in rec) {
            val sub = maxOf(1, 1024 / size); val ras = ShapeGuide.Raster(size, sub); val N = ras.n
            val pr = fl(File(d, "prof.f32")); val s = 518
            fun at(m: FloatArray, off: Int, fx: Float, fy: Float): Float {
                if (fx < 0f || fy < 0f || fx > 1f || fy > 1f) return Float.NaN
                val x = (fx * s - 0.5f).coerceIn(0f, s - 1.001f); val y = (fy * s - 0.5f).coerceIn(0f, s - 1.001f); val i = x.toInt(); val j = y.toInt(); val ax = x - i; val ay = y - j
                return (m[off + j * s + i] * (1 - ax) + m[off + j * s + i + 1] * ax) * (1 - ay) + (m[off + (j + 1) * s + i] * (1 - ax) + m[off + (j + 1) * s + i + 1] * ax) * ay
            }
            val est = FloatArray(N * N) { q -> at(pr, 0, ras.u(q % N) / size, ras.v(q / N) / size) }
            val regs = ArrayList<ShapeGuide.Region>()
            if ('Z' in rec) for ((kind, list) in listOf("viso" to faces, "mano" to hands)) list.forEachIndexed { q0, p ->
                val z = fl(File(d, "zona_${kind}_$q0.f32"))
                val e = FloatArray(N * N) { q -> at(z, 3, (px(ras.u(q % N)) - z[0]) / z[2], (py(ras.v(q / N)) - z[1]) / z[2]) }
                regs.add(ShapeGuide.Region("$kind $q0", box(p, if (kind == "viso") 1.2f else 1.3f), e, if (kind == "viso") 0.9f else 0.75f,
                    FloatArray(p.size) { i -> if (i % 3 == 2) -p[i] * view.unit else p[i] }))
            }
            val lib = if ('L' in rec) ShapeGuide.LibGuide(File(d, "lib.bin").readBytes().let { b0 -> val b = ByteBuffer.wrap(b0).order(ByteOrder.LITTLE_ENDIAN); val nv = b.getInt(); val nt = b.getInt()
                Mesh(FloatArray(nv * 3) { b.getFloat() }, IntArray(nt * 3) { b.getInt() }) }, if ('P' in rec) 0.6f else 0.35f, false, "prova") else null
            val res = ShapeGuide.build(g, n, thr, r, view, mask, ras, if ('G' in rec || 'Z' in rec) est else null, if ('G' in rec) 0.6f else 0.001f, regs, lib)
            println("guida: ${res.notes} ${res.stats}"); res.warp?.applyInPlace(g, n, r)
        }
        // K = il motore ha fatto la testa sottile come una maschera (si toglie tutto quello che sta dietro il viso)
        if ('K' in rec) faces.forEach { p ->
            val t = HeadFit.place(p, view, g, n, thr, r)!!; val z0 = t[152]!![2]; val dn = t.values.minOf { it[0] * view.dx + it[1] * view.dy }; val cell = 2f * r / (n - 1)
            for (kk in 0 until n) if (-r + kk * cell > z0 - 0.05f) for (j in 0 until n) for (i in 0 until n) if ((-r + i * cell) * view.dx + (-r + j * cell) * view.dy < dn) g[i + n * (j + n * kk)] = 0f
        }
        if ('T' in rec) {
            val tpl = HeadFit.load(File(a[1]))!!; val sl = HandParts.slope(g, n, thr, r)
            faces.forEachIndexed { h, p ->
                val target = HeadFit.place(p, view, g, n, thr, r)
                val fit0 = target?.let { HeadFit.fit(tpl, it) }; val fit = fit0?.let { HeadFit.refineDense(tpl, it, target) ?: it }
                if (fit == null) { println("testa $h: non adattata"); return@forEachIndexed }
                val ag = HeadFit.agreement(fit, view, mask)
                println("testa $h: errore %.3f, sagoma %.2f, altezza %.3f".format(fit.err, ag, fit.height))
                if (fit.err > Thresholds.HEAD_FIT_MAX_ERROR || ag < Thresholds.HEAD_MIN_INSIDE) return@forEachIndexed
                val eyes = (target[33]!![2] + target[263]!![2]) / 2; val hd = HeadFit.inside(fit, view, mask, inPhoto, eyes)
                put(File(d, "mesh_stampo$h.bin"), Mesh(hd.v, hd.tri))
                val gd = HeadFit.guide(hd, view, g, n, r, sl, thr, mask, inPhoto = inPhoto)
                println("testa $h: profonda %.2f, manca %.2f, aggiunte %d".format(gd.deep, HeadFit.missing(g, n, r, thr, gd), HeadFit.apply(g, n, r, gd, thr)))
                HeadFit.crown(hd, gd, view, g, n, r, sl, thr, mask, inPhoto, eyes)?.let { println("testa $h: calotta da z %.3f, aggiunte %d".format(it.zCut, HeadFit.apply(g, n, r, it, thr))) }
            }
        }
        if ('M' in rec) hands.forEachIndexed { h, p ->
            val sl = HandParts.slope(g, n, thr, r); val hd = HandParts.place(p, view, g, n, thr, r); val ag = hd?.let { HandParts.agreement(it, view, mask) } ?: 0f
            println("mano $h: ${hd != null}, sagoma %.2f".format(ag)); if (hd != null && ag >= Thresholds.HAND_MIN_INSIDE) println("  celle ${HandParts.apply(g, n, thr, r, hd, sl)}")
        }
        build(rec, 'N' in rec, true, f)
    }
}
