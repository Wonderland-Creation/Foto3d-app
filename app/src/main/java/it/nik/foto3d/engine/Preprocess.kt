package it.nik.foto3d.engine

import android.graphics.Bitmap

/**
 * Pre-elaborazione del soggetto prima del motore 3D (solo l'immagine che entra nel motore: i colori del
 * modello si leggono sempre dalla foto originale).
 *
 * I motori (TripoSR, TripoSG) sono addestrati su rendering puliti: soggetto ben illuminato, bordi netti, niente
 * aloni dello sfondo. Una foto vera ha invece buchi nella maschera e frange colorate ai bordi.
 * Qui si avvicina la foto a quello che il motore si aspetta, senza inventare niente:
 *  1. buchi piccoli della maschera chiusi con i pixel veri della foto (lo scontorno perde spesso zone scure);
 *  2. bordi «decontaminati»: nei pixel semitrasparenti il colore dello sfondo è sostituito da quello del soggetto
 *     vicino (altrimenti un alone chiaro su grigio diventa volume in più);
 *  3. riduzione a 256/512 per media d'area (a passi di metà) invece del bilineare diretto, che da una foto
 *     di 1500 px produce scalini e sfarfallii sui dettagli fini.
 * Colori ed esposizione non si toccano: la correzione che c'era (bianco e ombre) al banco peggiorava la forma di TripoSR sia con le
 * foto giuste sia con quelle buie.
 * Lavora su pixel ARGB non premoltiplicati (come li dà Bitmap.getPixels).
 */
object Preprocess {
    /** Acceso/spento dalle Opzioni. */
    @Volatile var enabled = true

    /**
     * Chiude i buchi interni della maschera più piccoli di maxFrac dell'area del soggetto, riprendendo i pixel
     * dalla foto (photo, stesse dimensioni). I buchi grandi (manico di una tazza, spazio fra le gambe) restano.
     * Ritorna quanti pixel ha riempito.
     */
    fun fillHoles(px: IntArray, w: Int, h: Int, photo: IntArray?, maxFrac: Float = 0.004f): Int {
        val n = w * h
        var area = 0
        for (i in 0 until n) if ((px[i] ushr 24) >= 128) area++
        if (area == 0) return 0
        // zone «fuori» collegate al bordo dell'immagine: tutto il resto che è fuori dalla maschera è un buco
        val outside = BooleanArray(n)
        val stack = IntArray(n)
        var sp = 0
        fun push(i: Int) { if (!outside[i] && (px[i] ushr 24) < 128) { outside[i] = true; stack[sp++] = i } }
        for (x in 0 until w) { push(x); push((h - 1) * w + x) }
        for (y in 0 until h) { push(y * w); push(y * w + w - 1) }
        while (sp > 0) {
            val q = stack[--sp]; val x = q % w; val y = q / w
            if (x > 0) push(q - 1); if (x < w - 1) push(q + 1); if (y > 0) push(q - w); if (y < h - 1) push(q + w)
        }
        // ogni buco: componente connessa dei pixel non-soggetto e non-fuori
        val seen = BooleanArray(n)
        val comp = IntArray(n)
        var filled = 0
        val limit = (area * maxFrac).toInt().coerceAtLeast(16)
        for (st in 0 until n) {
            if (seen[st] || outside[st] || (px[st] ushr 24) >= 128) continue
            var cn = 0; sp = 0; stack[sp++] = st; seen[st] = true
            while (sp > 0) {
                val q = stack[--sp]; comp[cn++] = q
                val x = q % w; val y = q / w
                for (r in intArrayOf(if (x > 0) q - 1 else -1, if (x < w - 1) q + 1 else -1, if (y > 0) q - w else -1, if (y < h - 1) q + w else -1)) {
                    if (r < 0 || seen[r] || outside[r] || (px[r] ushr 24) >= 128) continue
                    seen[r] = true; stack[sp++] = r
                }
            }
            if (cn > limit) continue
            for (k in 0 until cn) {
                val q = comp[k]
                val rgb = (photo?.get(q) ?: px[q]) and 0xFFFFFF
                px[q] = (0xFF shl 24) or rgb
            }
            filled += cn
        }
        return filled
    }

    /**
     * Nei pixel di bordo (alpha fra 0 e ~0,9) il colore è un misto di soggetto e sfondo: si sostituisce con la
     * media dei pixel pieni vicini (raggio crescente fino a 6 px), lasciando l'alpha com'è.
     * Ritorna quanti pixel ha corretto.
     */
    fun decontaminate(px: IntArray, w: Int, h: Int): Int {
        val n = w * h
        // colori del soggetto «pieno», diffusi verso l'esterno un anello alla volta
        val r = IntArray(n); val g = IntArray(n); val b = IntArray(n); val known = BooleanArray(n)
        for (i in 0 until n) if ((px[i] ushr 24) >= 230) {
            known[i] = true; r[i] = (px[i] shr 16) and 255; g[i] = (px[i] shr 8) and 255; b[i] = px[i] and 255
        }
        var fixed = 0
        val edge = IntArray(n); var ne = 0
        for (i in 0 until n) { val a = px[i] ushr 24; if (a in 1..229) edge[ne++] = i }
        if (ne == 0) return 0
        var pending = ne
        for (ring in 0 until 6) {
            if (pending == 0) break
            val newly = ArrayList<Int>()
            for (k in 0 until ne) {
                val q = edge[k]; if (q < 0 || known[q]) continue
                val x = q % w; val y = q / w
                var sr = 0; var sg = 0; var sb = 0; var c = 0
                for (dy in -1..1) for (dx in -1..1) {
                    val nx = x + dx; val ny = y + dy
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue
                    val o = ny * w + nx
                    if (known[o]) { sr += r[o]; sg += g[o]; sb += b[o]; c++ }
                }
                if (c > 0) { r[q] = sr / c; g[q] = sg / c; b[q] = sb / c; newly.add(q); edge[k] = -1 }
            }
            for (q in newly) {
                known[q] = true
                px[q] = (px[q] and (0xFF shl 24)) or (r[q] shl 16) or (g[q] shl 8) or b[q]
                fixed++; pending--
            }
        }
        return fixed
    }

    /**
     * Riduzione di qualità: dimezza con media 2×2 finché è oltre il doppio della misura finale, poi l'ultimo passo
     * bilineare. Così ogni pixel finale è la media dell'area che copre (niente scalini né dettagli che sfarfallano).
     */
    fun downscale(src: Bitmap, size: Int): Bitmap {
        var b = src
        while (b.width >= size * 2 && b.height >= size * 2) {
            val w = b.width / 2; val h = b.height / 2
            val sp = IntArray(b.width * b.height); b.getPixels(sp, 0, b.width, 0, 0, b.width, b.height)
            val sw = b.width
            val out = IntArray(w * h)
            for (y in 0 until h) for (x in 0 until w) {
                val i0 = (2 * y) * sw + 2 * x; val i1 = i0 + 1; val i2 = i0 + sw; val i3 = i2 + 1
                var a = 0; var r = 0; var g = 0; var bl = 0
                for (q in intArrayOf(sp[i0], sp[i1], sp[i2], sp[i3])) {
                    val qa = q ushr 24
                    // media pesata dall'alpha: i pixel trasparenti non scuriscono il bordo
                    a += qa; r += ((q shr 16) and 255) * qa; g += ((q shr 8) and 255) * qa; bl += (q and 255) * qa
                }
                out[y * w + x] = if (a == 0) 0 else ((a / 4) shl 24) or ((r / a) shl 16) or ((g / a) shl 8) or (bl / a)
            }
            val next = Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
            if (b !== src) b.recycle()
            b = next
        }
        if (b.width == size && b.height == size) return b
        val fin = Bitmap.createScaledBitmap(b, size, size, true)
        if (b !== src && b !== fin) b.recycle()
        return fin
    }
}
