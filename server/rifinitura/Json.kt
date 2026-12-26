package org.json

/** Solo per compilare: HeadFit.kt legge un modello di testa che sul PC non si usa. */
class JSONObject(@Suppress("UNUSED_PARAMETER") s: String) {
    fun getJSONArray(@Suppress("UNUSED_PARAMETER") k: String): JSONArray = TODO("non usato sul PC")
    fun getJSONObject(@Suppress("UNUSED_PARAMETER") k: String): JSONObject = TODO("non usato sul PC")
    fun getInt(@Suppress("UNUSED_PARAMETER") k: String): Int = TODO("non usato sul PC")
}
class JSONArray { fun length(): Int = 0
    fun getString(@Suppress("UNUSED_PARAMETER") i: Int): String = ""
    fun getInt(@Suppress("UNUSED_PARAMETER") i: Int): Int = 0
    fun getJSONArray(@Suppress("UNUSED_PARAMETER") i: Int): JSONArray = this }
