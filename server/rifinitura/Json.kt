package org.json

/** Il poco di org.json (che su Android c'è già) che serve all'app sul PC: HeadFit.kt ci legge l'intestazione della testa deformabile, MoldFile quella degli stampi di naso e bocca. */
class JSONObject internal constructor(private val m: Map<String, Any?>) {
    @Suppress("UNCHECKED_CAST") constructor(s: String) : this(Lettore(s).valore() as Map<String, Any?>)
    fun getInt(k: String): Int = (m.getValue(k) as Number).toInt()
    fun getDouble(k: String): Double = (m.getValue(k) as Number).toDouble()
    fun getString(k: String): String = m.getValue(k).toString()
    fun getJSONArray(k: String): JSONArray = JSONArray(m.getValue(k) as List<*>)
    @Suppress("UNCHECKED_CAST") fun getJSONObject(k: String): JSONObject = JSONObject(m.getValue(k) as Map<String, Any?>)
}

class JSONArray internal constructor(private val l: List<*>) {
    fun length(): Int = l.size
    fun getString(i: Int): String = l[i].toString()
    fun getInt(i: Int): Int = (l[i] as Number).toInt()
    fun getDouble(i: Int): Double = (l[i] as Number).toDouble()
    fun getJSONArray(i: Int): JSONArray = JSONArray(l[i] as List<*>)
}

private class Lettore(private val s: String) {
    private var i = 0
    private fun salta() { while (i < s.length && s[i].isWhitespace()) i++ }
    fun valore(): Any? {
        salta()
        return when (s[i]) {
            '{' -> { i++; val m = LinkedHashMap<String, Any?>(); salta(); while (s[i] != '}') { val k = testo(); salta(); i++; m[k] = valore(); salta(); if (s[i] == ',') { i++; salta() } }; i++; m }
            '[' -> { i++; val l = ArrayList<Any?>(); salta(); while (s[i] != ']') { l.add(valore()); salta(); if (s[i] == ',') { i++; salta() } }; i++; l }
            '"' -> testo()
            't' -> { i += 4; true }; 'f' -> { i += 5; false }; 'n' -> { i += 4; null }
            else -> { val a = i; while (i < s.length && s[i] in "+-0123456789.eE") i++; s.substring(a, i).toDouble() }
        }
    }
    private fun testo(): String {
        val b = StringBuilder(); i++
        while (s[i] != '"') { if (s[i] == '\\') { i++; when (val c = s[i]) { 'n' -> b.append('\n'); 't' -> b.append('\t'); 'u' -> { b.append(s.substring(i + 1, i + 5).toInt(16).toChar()); i += 4 }; else -> b.append(c) } } else b.append(s[i]); i++ }
        i++; return b.toString()
    }
}
