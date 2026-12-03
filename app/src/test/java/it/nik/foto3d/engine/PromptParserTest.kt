package it.nik.foto3d.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PromptParserTest {
    @Test fun nave_senza_vele() {
        val s = PromptParser.split("a ship without sails")
        assertEquals(listOf("sails"), s.negatives)
        assertFalse(PromptParser.plain(s.positive).contains("sail"))
        assertTrue(s.positive.contains("motor ship"))
    }

    @Test fun veliero_senza_vele_diventa_nave() {
        val s = PromptParser.split("a sailing ship without sails and without masts")
        assertEquals(listOf("sails", "masts"), s.negatives)
        assertFalse(PromptParser.plain(s.positive).contains("sailing"))
    }

    @Test fun negazione_nel_mezzo() {
        val s = PromptParser.split("an old man with no beard, smiling, in a park")
        assertEquals(listOf("beard"), s.negatives)
        val p = PromptParser.plain(s.positive)
        assertTrue(p.startsWith("an old man"))
        assertTrue(p.contains("smiling"))
        assertTrue(p.contains("clean-shaven"))
    }

    @Test fun senza_negazioni_resta_uguale() {
        val s = PromptParser.split("a red car on a road")
        assertTrue(s.negatives.isEmpty())
        assertEquals("a red car on a road", s.positive)
    }

    @Test fun pesi() {
        val p = PromptParser.weights("a ship, (red sails:1.4), ((sea)), [clouds]")
        assertEquals(1f, p.first { it.text.contains("ship") }.weight, 1e-4f)
        assertEquals(1.4f, p.first { it.text.contains("red sails") }.weight, 1e-4f)
        assertEquals(1.21f, p.first { it.text.contains("sea") }.weight, 1e-3f)
        assertEquals(0.9f, p.first { it.text.contains("clouds") }.weight, 1e-4f)
        assertFalse(p.any { it.text.contains("(") || it.text.contains(":1.4") })
    }

    @Test fun parentesi_non_chiuse_non_rompono() {
        val p = PromptParser.weights("a cat (with a hat")
        assertTrue(p.joinToString("") { it.text }.contains("with a hat"))
    }
}
