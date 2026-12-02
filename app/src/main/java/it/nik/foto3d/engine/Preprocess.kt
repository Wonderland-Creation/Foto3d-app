package it.nik.foto3d.engine

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.pow

/**
 * Pre-elaborazione del soggetto prima del motore 3D (solo l'immagine che entra nel motore: i colori del
 * modello si leggono sempre dalla foto originale).
 *
 * I motori (TripoSR, TripoSG) sono addestrati su rendering puliti: soggetto ben illuminato, bordi netti, niente
 * aloni dello sfondo. Una foto vera ha invece buchi nella maschera, frange colorate ai bordi, dominanti di colore
 * ed esposizione sbagliata. Qui si avvicina la foto a quello che il motore si aspetta, senza inventare niente:
 *  1. buchi piccoli della maschera chiusi con i pixel veri della foto (lo scontorno perde spesso zone scure);
 *  2. bordi «decontaminati»: nei pixel semitrasparenti il colore dello sfondo è sostituito da quello del soggetto
 *     vicino (altrimenti un alone chiaro su grigio diventa volume in più);
 *  3. bilanciamento del bianco (luce misurata sullo sfondo) ed esposizione sulle ombre, con limiti;
 *  4. riduzione a 256/512 per media d'area (a passi di metà) invece del bilineare diretto, che da una foto
 *     di 1500 px produce scalini e sfarfallii sui dettagli fini.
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
     * Bilanciamento del bianco ed esposizione, con limiti: corregge dominanti e foto scure, non cambia i colori veri.
     *
     * Luce: se c'è la foto intera (photo, stesse dimensioni di px) la dominante si misura sullo SFONDO, sui pixel
     * più chiari e poco saturi (muri, tessuti, carta: quasi sempre bianchi o grigi). Il «mondo grigio» sul solo
     * soggetto sbaglia quando il soggetto ha un colore suo: su una persona (pelle, capelli) toglie il rosso e
     * aggiunge verde e blu, e la pelle diventa grigio-verde. Senza sfondo utile resta il mondo grigio, ma stretto (±6%).
     * Esposizione: curva che schiarisce le ombre e lascia quasi intatti toni medi e alti (il viso non si slava).
     * Ritorna una descrizione per la diagnosi, vuota se non ha toccato niente.
     */
    fun balance(px: IntArray, w: Int, h: Int, photo: IntArray? = null): String {
        val n = w * h
        val hist = IntArray(256)
        var sr = 0.0; var sg = 0.0; var sb = 0.0; var c = 0
        for (i in 0 until n) {
            if ((px[i] ushr 24) < 200) continue
            val rr = (px[i] shr 16) and 255; val gg = (px[i] shr 8) and 255; val bb = px[i] and 255
            // pixel bruciati o neri non dicono niente della luce: fuori dal conto
            val l = (0.299 * rr + 0.587 * gg + 0.114 * bb).toInt()
            hist[l]++
            if (l < 12 || l > 245) continue
            sr += rr; sg += gg; sb += bb; c++
        }
        if (c < 500) return ""
        var kr = 1f; var kg = 1f; var kb = 1f
        var how = ""
        // 1) luce dallo sfondo: 10% più chiaro dei pixel di sfondo non bruciati e poco saturi
        if (photo != null && photo.size == n) {
            val bh = IntArray(256); var nb = 0
            for (i in 0 until n) {
                if ((px[i] ushr 24) >= 10) continue
                val q = photo[i]; val rr = (q shr 16) and 255; val gg = (q shr 8) and 255; val bb = q and 255
                val mx = max(rr, max(gg, bb)); val mn = kotlin.math.min(rr, kotlin.math.min(gg, bb))
                if (mx > 245 || mx < 20 || (mx - mn) > 0.35f * mx) continue
                bh[(0.299 * rr + 0.587 * gg + 0.114 * bb).toInt()]++; nb++
            }
            if (nb >= 2000) {
                var acc = 0; var thr = 255
                for (l in 255 downTo 0) { acc += bh[l]; if (acc >= nb / 10) { thr = l; break } }
                var br = 0.0; var bgc = 0.0; var bbl = 0.0; var k = 0
                for (i in 0 until n) {
                    if ((px[i] ushr 24) >= 10) continue
                    val q = photo[i]; val rr = (q shr 16) and 255; val gg = (q shr 8) and 255; val bb = q and 255
                    val mx = max(rr, max(gg, bb)); val mn = kotlin.math.min(rr, kotlin.math.min(gg, bb))
                    if (mx > 245 || mx < 20 || (mx - mn) > 0.35f * mx) continue
                    if ((0.299 * rr + 0.587 * gg + 0.114 * bb).toInt() < thr) continue
                    br += rr; bgc += gg; bbl += bb; k++
                }
                if (k >= 500) {
                    val gr = (br + bgc + bbl) / (3 * k)
                    kr = (gr * k / br).coerceIn(0.82, 1.20).toFloat()
                    kg = (gr * k / bgc).coerceIn(0.82, 1.20).toFloat()
                    kb = (gr * k / bbl).coerceIn(0.82, 1.20).toFloat()
                    how = "luce dallo sfondo"
                }
            }
        }
        // 2) altrimenti mondo grigio sul soggetto, stretto: un oggetto rosso deve restare rosso
        if (how.isEmpty()) {
            val mr = sr / c; val mg = sg / c; val mb = sb / c; val gray = (mr + mg + mb) / 3
            kr = (gray / mr).coerceIn(0.94, 1.06).toFloat()
            kg = (gray / mg).coerceIn(0.94, 1.06).toFloat()
            kb = (gray / mb).coerceIn(0.94, 1.06).toFloat()
            how = "mondo grigio"
        }
        var acc = 0; var med = 128
        val tot = hist.sum()
        for (l in 0 until 256) { acc += hist[l]; if (acc >= tot / 2) { med = l; break } }
        // esposizione: gamma che porta la mediana verso 0,45 (al massimo mezzo stop circa), applicata pesando
        // (1 − v): le ombre si schiariscono quasi del tutto, i toni medi poco, le luci per niente
        val m = (med / 255f).coerceIn(0.05f, 0.95f)
        val gamma = (kotlin.math.ln(0.45) / kotlin.math.ln(m.toDouble())).coerceIn(0.7, 1.4).toFloat()
        val castChange = max(max(kotlin.math.abs(kr - 1f), kotlin.math.abs(kg - 1f)), kotlin.math.abs(kb - 1f))
        if (castChange < 0.02f && kotlin.math.abs(gamma - 1f) < 0.05f) return ""
        val lut = IntArray(256) { v -> val x = v / 255f
            (255f * (x + (x.pow(gamma) - x) * (1f - x))).toInt().coerceIn(0, 255) }
        for (i in 0 until n) {
            val a = px[i] ushr 24; if (a == 0) continue
            val rr = lut[(((px[i] shr 16) and 255) * kr).toInt().coerceIn(0, 255)]
            val gg = lut[(((px[i] shr 8) and 255) * kg).toInt().coerceIn(0, 255)]
            val bb = lut[((px[i] and 255) * kb).toInt().coerceIn(0, 255)]
            px[i] = (a shl 24) or (rr shl 16) or (gg shl 8) or bb
        }
        return "bianco ($how) R×%.2f G×%.2f B×%.2f, ombre γ %.2f (mediana %d→%d)".format(
            java.util.Locale.ITALY, kr, kg, kb, gamma, med, lut[med])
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
