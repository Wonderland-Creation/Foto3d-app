package it.nik.foto3d.data

import android.content.SharedPreferences
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Chiavi a pagamento (fal.ai) salvate cifrate: la chiave AES vive nel Keystore di Android e non esce mai dal
 * telefono, nelle preferenze resta solo il testo cifrato. Un backup o un'altra app non la leggono in chiaro.
 */
class Secret(private val prefs: SharedPreferences, private val name: String) {
    private val alias = "foto3d_secret_$name"

    private fun key(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (ks.getKey(alias, null) as? SecretKey)?.let { return it }
        val g = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        g.init(KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM).setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256).build())
        return g.generateKey()
    }

    fun get(): String {
        val s = prefs.getString("sec_$name", null) ?: return ""
        return runCatching {
            val all = Base64.decode(s, Base64.NO_WRAP)
            val c = Cipher.getInstance("AES/GCM/NoPadding")
            c.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(128, all, 0, 12))
            String(c.doFinal(all, 12, all.size - 12), Charsets.UTF_8)
        }.getOrDefault("")  // chiave del Keystore persa (ripristino su altro telefono): va reinserita
    }

    fun set(value: String) {
        val v = value.trim()
        if (v.isEmpty()) { prefs.edit().remove("sec_$name").apply(); return }
        val c = Cipher.getInstance("AES/GCM/NoPadding")
        c.init(Cipher.ENCRYPT_MODE, key())
        val out = c.iv + c.doFinal(v.toByteArray(Charsets.UTF_8))
        prefs.edit().putString("sec_$name", Base64.encodeToString(out, Base64.NO_WRAP)).apply()
    }
}
