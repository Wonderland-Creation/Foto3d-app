package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin

/** I colori del modello del PC sul pezzo da stampare: stesso oggetto, altre unità, girato e tagliato. */
class SkinColorTest {
    /** Figura chiusa senza simmetrie (Z su, unità del motore). */
    private fun figure(nu: Int, nv: Int): Mesh {
        val pos = FloatList(1024); val idx = IntList(1024)
        for (j in 0..nv) for (i in 0 until nu) {
            val a = 2 * PI * i / nu; val b = PI * j / nv
            val x = sin(b) * cos(a); val y = sin(b) * sin(a); val z = -cos(b)
            fun bump(cx: Double, cy: Double, cz: Double, w: Double) = exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz)) * w)
            val r = 1 + 0.4 * bump(0.7, 0.3, 0.6, 6.0) + 0.5 * bump(-0.2, 0.3, 0.9, 9.0) + 0.3 * bump(-0.6, -0.7, -0.3, 7.0)
            pos.add((x * r * 0.32 + 0.03).toFloat()); pos.add((y * r * 0.24 - 0.02).toFloat()); pos.add((z * r * 0.5 + 0.05).toFloat())
        }
        for (j in 0 until nv) for (i in 0 until nu) {
            val a = j * nu + i; val b = j * nu + (i + 1) % nu; val c = a + nu; val d = b + nu
            if (j > 0) { idx.add(a); idx.add(b); idx.add(d) }
            if (j < nv - 1) { idx.add(a); idx.add(d); idx.add(c) }
        }
        return Mesh(pos.toArray(), idx.toArray())
    }

    private fun truth(x: Float, y: Float, z: Float) = floatArrayOf(0.5f + 0.45f * sin(x * 9), 0.5f + 0.45f * sin(y * 9), 0.5f + 0.45f * cos(z * 7 + 1))
    private fun dressed(m: Mesh) = m.also { it.col = FloatArray(it.pos.size) { k -> val v = k / 3; truth(it.pos[v * 3], it.pos[v * 3 + 1], it.pos[v * 3 + 2])[k % 3] } }

    /** Le stesse rotazioni di server/post.py (ROT). */
    private fun rot(k: String, x: Float, y: Float, z: Float) = when (k) {
        "x+90" -> floatArrayOf(x, -z, y); "x-90" -> floatArrayOf(x, z, -y); "x180" -> floatArrayOf(x, -y, -z)
        "y+90" -> floatArrayOf(z, y, -x); "y-90" -> floatArrayOf(-z, y, x); else -> floatArrayOf(x, y, z)
    }

    private fun check(k: String, mm: Float, cut: Float) {
        val raw = figure(120, 90)
        val p = FloatArray(raw.pos.size)
        for (v in 0 until raw.vCount) rot(k, raw.pos[v * 3], raw.pos[v * 3 + 1], raw.pos[v * 3 + 2]).copyInto(p, v * 3)
        val (mn, mx) = Mesh(p, raw.idx).bounds()
        val s = (mm + cut) / (mx[2] - mn[2])
        for (v in 0 until raw.vCount) {
            p[v * 3] = (p[v * 3] - (mn[0] + mx[0]) / 2) * s; p[v * 3 + 1] = (p[v * 3 + 1] - (mn[1] + mx[1]) / 2) * s
            p[v * 3 + 2] = maxOf((p[v * 3 + 2] - mn[2]) * s - cut, 0f)
        }
        val r = SkinColor.paint(Mesh(p, raw.idx), SkinColor.sample(dressed(figure(90, 60)), null, 60_000), k, cut)
        assertNotNull("$k: colori non messi, scarto ${r.off}", r.col)
        var bad = 0; var n = 0
        for (v in 0 until raw.vCount) {
            if (p[v * 3 + 2] < mm * 0.02f) continue
            n++; val t = truth(raw.pos[v * 3], raw.pos[v * 3 + 1], raw.pos[v * 3 + 2])
            if ((0..2).any { abs(t[it] - r.col!![v * 3 + it]) > 0.08f }) bad++
        }
        assertTrue("$k: $bad vertici su $n col colore sbagliato", bad < n / 50)
    }

    @Test fun ogni_rotazione_misura_e_taglio() {
        check("nessuna", 100f, 1f); check("nessuna", 50f, 3f); check("x180", 80f, 0f)
        check("x+90", 120f, 1f); check("x-90", 60f, 2f); check("y+90", 90f, 1f); check("y-90", 100f, 1f)
    }

    @Test fun un_altra_figura_resta_senza_colori() {
        val box = Mesh(floatArrayOf(0f, 0f, 0f, 90f, 0f, 0f, 90f, 20f, 0f, 0f, 20f, 0f, 0f, 0f, 100f, 90f, 0f, 100f, 90f, 20f, 100f, 0f, 20f, 100f),
            intArrayOf(0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3))
        var b = box
        repeat(5) { b = split(b) }
        assertNull(SkinColor.paint(b, SkinColor.sample(dressed(figure(90, 60)), null, 60_000)).col)
    }

    private fun split(m: Mesh): Mesh {
        val pos = FloatList(1024); val idx = IntList(1024)
        for (t in 0 until m.tCount) {
            val c = Array(3) { k -> FloatArray(3) { m.pos[m.idx[t * 3 + k] * 3 + it] } }
            val h = Array(3) { k -> FloatArray(3) { (c[k][it] + c[(k + 1) % 3][it]) / 2 } }
            for (q in listOf(c[0], h[0], h[2], h[0], c[1], h[1], h[2], h[1], c[2], h[0], h[1], h[2])) { idx.add(pos.size / 3); q.forEach { pos.add(it) } }
        }
        return MeshImprove.weld(Mesh(pos.toArray(), idx.toArray()))
    }

    /** La texture si legge dentro i triangoli: i vertici cadono sul bordo fucsia dell'atlante, e non si deve vedere. */
    @Test fun texture_letta_dentro_i_triangoli() {
        val w = 16; val px = IntArray(w * w) { if (it % w in 1..14 && it / w in 1..14) 0xFF00FF00.toInt() else 0xFFFF00FF.toInt() }
        val skin = Skin(); skin.tex.add(Skin.Tex(w, w, px, floatArrayOf(1f, 1f, 1f)))
        val m = Mesh(floatArrayOf(0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f), intArrayOf(0, 1, 2))
        for (u in floatArrayOf(0.01f, 0.01f, 0.99f, 0.01f, 0.01f, 0.99f)) skin.uv.add(u)
        skin.tri.add(0)
        val p = SkinColor.sample(m, skin, 1)
        assertEquals(1, p.n); assertEquals(0x00FF00, p.rgb[0])
    }
}
