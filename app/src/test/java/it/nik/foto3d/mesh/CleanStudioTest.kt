package it.nik.foto3d.mesh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/** Clean Studio: diagnosi, riparazione mirata, mappa delle differenze, confronto con la foto. */
class CleanStudioTest {
    /** Sfera UV chiusa, normali verso fuori. */
    private fun sphere(r: Float = 10f, seg: Int = 48, ring: Int = 32): Mesh {
        val pos = ArrayList<Float>(); val idx = ArrayList<Int>()
        pos.addAll(listOf(0f, 0f, r))
        for (i in 1 until ring) {
            val th = PI * i / ring
            for (j in 0 until seg) {
                val ph = 2 * PI * j / seg
                pos.addAll(listOf((r * sin(th) * cos(ph)).toFloat(), (r * sin(th) * sin(ph)).toFloat(), (r * cos(th)).toFloat()))
            }
        }
        pos.addAll(listOf(0f, 0f, -r))
        val south = 1 + (ring - 1) * seg
        fun v(i: Int, j: Int) = 1 + (i - 1) * seg + (j % seg)
        for (j in 0 until seg) idx.addAll(listOf(0, v(1, j), v(1, j + 1)))
        for (i in 1 until ring - 1) for (j in 0 until seg) {
            idx.addAll(listOf(v(i, j), v(i + 1, j), v(i + 1, j + 1)))
            idx.addAll(listOf(v(i, j), v(i + 1, j + 1), v(i, j + 1)))
        }
        for (j in 0 until seg) idx.addAll(listOf(south, v(ring - 1, j + 1), v(ring - 1, j)))
        return Mesh(pos.toFloatArray(), idx.toIntArray())
    }

    /** Toglie i triangoli col baricentro entro [rad] dal punto: un buco. */
    private fun punch(m: Mesh, x: Float, y: Float, z: Float, rad: Float): Mesh {
        val keep = ArrayList<Int>()
        for (t in 0 until m.tCount) {
            var cx = 0f; var cy = 0f; var cz = 0f
            for (k in 0..2) { val q = m.idx[t * 3 + k] * 3; cx += m.pos[q] / 3; cy += m.pos[q + 1] / 3; cz += m.pos[q + 2] / 3 }
            val d = (cx - x) * (cx - x) + (cy - y) * (cy - y) + (cz - z) * (cz - z)
            if (d > rad * rad) for (k in 0..2) keep.add(m.idx[t * 3 + k])
        }
        return Mesh(m.pos, keep.toIntArray(), m.col)
    }

    private fun box(x0: Float, y0: Float, z0: Float, x1: Float, y1: Float, z1: Float, pos: MutableList<Float>, idx: MutableList<Int>) {
        val b = pos.size / 3
        for (k in 0..7) pos.addAll(listOf(if (k and 1 == 0) x0 else x1, if (k and 2 == 0) y0 else y1, if (k and 4 == 0) z0 else z1))
        val f = intArrayOf(0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5)
        for (q in f) idx.add(b + q)
    }

    @Test fun diagnosiSferaSana() {
        val r = MeshCheck.analyze(sphere())
        assertTrue("chiusa", r.watertight)
        assertEquals(0, r.holes); assertEquals(0, r.nonManifoldEdges); assertEquals(0, r.flippedEdges)
        assertFalse("non rivoltata", r.insideOut)
        assertEquals(0, r.problems)
    }

    @Test fun diagnosiTrovaIDifetti() {
        var m = punch(sphere(), 10f, 0f, 0f, 3f)
        m = punch(m, -10f, 0f, 0f, 2f)
        // un triangolo girato, una briciola, un triangolo doppio
        val idx = m.idx.copyOf(); val x = idx[4]; idx[4] = idx[5]; idx[5] = x
        val pos = m.pos.toMutableList(); val ix = idx.toMutableList()
        val b = pos.size / 3
        pos.addAll(listOf(30f, 30f, 30f, 31f, 30f, 30f, 30f, 31f, 30f)); ix.addAll(listOf(b, b + 1, b + 2))
        ix.addAll(listOf(idx[300], idx[301], idx[302]))
        val r = MeshCheck.analyze(Mesh(pos.toFloatArray(), ix.toIntArray()))
        assertFalse(r.watertight)
        assertEquals("buchi (2 + il bordo della briciola)", 3, r.holes)
        assertTrue("girati ${r.flippedEdges}", r.flippedEdges >= 3)
        assertEquals("doppi", 1, r.duplicateFaces)
        assertEquals("pezzi", 2, r.islands)
        assertEquals("briciole", 1, r.smallIslands)
    }

    @Test fun riparazioneChiudeTiene() {
        val full = sphere()
        var m = punch(full, 10f, 0f, 0f, 3.5f)
        m = punch(m, 0f, 0f, -10f, 2.5f)
        // metà dei triangoli girati: le normali vanno rimesse in ordine
        val idx = m.idx.copyOf()
        for (t in 0 until m.tCount step 2) { val x = idx[t * 3 + 1]; idx[t * 3 + 1] = idx[t * 3 + 2]; idx[t * 3 + 2] = x }
        val broken = Mesh(m.pos, idx)
        val res = MeshRepair.run(broken, MeshRepair.Options(holes = MeshRepair.HOLES_ALL))
        val r = MeshCheck.analyze(res.mesh)
        assertTrue("chiusa dopo: ${r.lines()}", r.watertight)
        assertEquals(0, r.flippedEdges); assertFalse(r.insideOut)
        assertEquals(2, res.holesFilled)
        // la toppa segue la superficie: volume vicino a quello della sfera intera (le toppe sono membrane, un po' piatte)
        val v0 = full.volume(); val v1 = res.mesh.volume()
        assertTrue("volume ${v1} contro ${v0}", abs(v1 - v0) / v0 < 0.02)
        // i triangoli originali restano tutti
        assertTrue(res.mesh.tCount > broken.tCount)
        // toppa senza punte: nessun vertice fuori dalla sfera
        val dev = MeshDeviation.compare(full, res.mesh)
        assertTrue("max ${dev.added.max}", dev.added.max < 1.2f)
    }

    @Test fun buchiPiccoliTengonoIlBordoEsterno() {
        // calotta: mezza sfera aperta (bordo grande) con un buchino in cima
        val half = punch(sphere(), 0f, 0f, -10f, 14f)
        val m = punch(half, 0f, 0f, 10f, 2f)
        assertEquals(2, MeshCheck.analyze(m).holes)
        val res = MeshRepair.run(m, MeshRepair.Options(holes = MeshRepair.HOLES_SMALL))
        assertEquals(1, res.holesFilled); assertEquals(1, res.holesLeft)
        assertEquals(1, MeshCheck.analyze(res.mesh).holes)
    }

    @Test fun nonManifoldSistemato() {
        val s = sphere()
        // una «pinna» attaccata a uno spigolo della sfera: 3 triangoli su quello spigolo
        val a = s.idx[0]; val b = s.idx[1]
        val pos = s.pos.toMutableList(); val n = pos.size / 3
        pos.addAll(listOf(0f, 0f, 30f))
        val m = Mesh(pos.toFloatArray(), s.idx + intArrayOf(a, b, n))
        assertTrue(MeshCheck.analyze(m).nonManifoldEdges > 0)
        val res = MeshRepair.run(m, MeshRepair.Options(holes = MeshRepair.HOLES_NONE))
        val r = MeshCheck.analyze(res.mesh)
        assertEquals(0, r.nonManifoldEdges)
        assertTrue(r.watertight)
    }

    @Test fun differenzeMisurate() {
        val s = sphere()
        val same = MeshDeviation.compare(s, s)
        assertTrue(same.added.max < 1e-3f)
        // sfera più grande di 0,3: ogni punto è a 0,3 dalla prima (a meno della sfaccettatura)
        val big = Mesh(FloatArray(s.pos.size) { s.pos[it] * 1.03f }, s.idx)
        val d = MeshDeviation.compare(s, big)
        assertEquals(0.3f, d.added.mean, 0.05f)
        assertEquals(0.3f, d.removed.p95, 0.08f)
        assertEquals(s.vCount * 3, MeshDeviation.heat(d.perVertex, d.scale).size)
    }

    @Test fun confrontoFotoRitrovaLaPosa() {
        // statuina a L asimmetrica (Z in alto): base, colonna, braccio verso +X, sporgenza verso −Y (il davanti)
        val pos = ArrayList<Float>(); val idx = ArrayList<Int>()
        box(0f, 0f, 0f, 10f, 6f, 2f, pos, idx)
        box(1f, 1f, 2f, 4f, 4f, 16f, pos, idx)
        box(4f, 1.5f, 11f, 12f, 3.5f, 13f, pos, idx)
        box(1.5f, -3f, 8f, 3.5f, 1f, 10f, pos, idx)
        val m = Mesh(pos.toFloatArray(), idx.toIntArray())
        val truth = PhotoMatch.Pose(0, 40f, 15f)
        // «foto»: la sagoma vista da quella posa, in un riquadro qualsiasi (300×220, spostata, più piccola)
        val v = PhotoMatch.project(m, PhotoMatch.rotation(truth))
        val nf = PhotoMatch.normFrame(v, 1000)
        val fr = PhotoMatch.Frame(nf.cx, nf.cy, nf.s * 0.17f, 120f, 100f)
        val photo = PhotoMatch.render(m, v, fr, 300, 220, false).mask
        val fit = PhotoMatch.fit(m, photo)
        assertTrue("IoU ${fit.iou} posa ${fit.pose}", fit.iou > 0.93f)
        // immagini del confronto nel riquadro della foto
        val argb = IntArray(300 * 220) { if (photo.on[it]) 0xFF808080.toInt() else 0 }
        val c = PhotoMatch.compare(m, fit.pose, argb, 300, 220)
        assertTrue("IoU confronto ${c.iou}", c.iou > 0.9f)
        assertTrue(c.missing < 0.08f && c.extra < 0.08f)
        // un modello sbagliato (solo la colonna) combacia molto peggio
        val wrong = ArrayList<Float>(); val wi = ArrayList<Int>()
        box(1f, 1f, 0f, 4f, 4f, 16f, wrong, wi)
        val w = PhotoMatch.fit(Mesh(wrong.toFloatArray(), wi.toIntArray()), photo)
        assertTrue("sbagliato ${w.iou} contro ${fit.iou}", w.iou < fit.iou - 0.15f)
    }
}
