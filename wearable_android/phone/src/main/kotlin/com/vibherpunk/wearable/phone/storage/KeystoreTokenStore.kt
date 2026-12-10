package com.vibherpunk.wearable.phone.storage

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import com.vibherpunk.wearable.protocol.OpusPacketCodec
import java.nio.charset.StandardCharsets
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

@Serializable
data class RelayConfig(
    val wssUrl: String = DEFAULT_WSS_URL,
    val token: String = "",
    val deviceId: String = "graphene-phone-1",
    val userId: String = "default",
    val frameMs: Int = OpusPacketCodec.DEFAULT_FRAME_MS,
) {
    val isPaired: Boolean
        get() = wssUrl.isNotBlank() && token.isNotBlank() && deviceId.isNotBlank()

    companion object {
        const val DEFAULT_WSS_URL = ""
    }
}

interface RelayConfigStore {
    fun load(): RelayConfig
    fun save(config: RelayConfig)
    fun clear()
}

/**
 * Stores relay credentials (bearer token, device_id, WSS URL) encrypted at rest
 * with an Android Keystore AES-256/GCM key — zero Play Services dependency on GrapheneOS.
 */
class KeystoreTokenStore(
    context: Context,
    private val keyAlias: String = DEFAULT_KEY_ALIAS,
    private val prefsName: String = DEFAULT_PREFS_NAME,
) : RelayConfigStore {
    private val prefs = context.applicationContext.getSharedPreferences(prefsName, Context.MODE_PRIVATE)
    private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }

    override fun load(): RelayConfig {
        val encoded = prefs.getString(KEY_ENCRYPTED_CONFIG, null) ?: return RelayConfig()
        return runCatching {
            val raw = Base64.decode(encoded, Base64.NO_WRAP)
            if (raw.size <= GCM_IV_BYTES) return RelayConfig()
            val iv = raw.copyOfRange(0, GCM_IV_BYTES)
            val ciphertext = raw.copyOfRange(GCM_IV_BYTES, raw.size)
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.DECRYPT_MODE, getOrCreateKey(), GCMParameterSpec(GCM_TAG_BITS, iv))
            val plaintext = String(cipher.doFinal(ciphertext), StandardCharsets.UTF_8)
            json.decodeFromString(RelayConfig.serializer(), plaintext)
        }.getOrElse {
            RelayConfig()
        }
    }

    override fun save(config: RelayConfig) {
        val plaintext = json.encodeToString(RelayConfig.serializer(), config)
            .toByteArray(StandardCharsets.UTF_8)
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, getOrCreateKey())
        val iv = cipher.iv
        val ciphertext = cipher.doFinal(plaintext)
        val combined = ByteArray(iv.size + ciphertext.size)
        System.arraycopy(iv, 0, combined, 0, iv.size)
        System.arraycopy(ciphertext, 0, combined, iv.size, ciphertext.size)
        prefs.edit()
            .putString(KEY_ENCRYPTED_CONFIG, Base64.encodeToString(combined, Base64.NO_WRAP))
            .apply()
    }

    override fun clear() {
        prefs.edit().remove(KEY_ENCRYPTED_CONFIG).apply()
    }

    private fun getOrCreateKey(): SecretKey {
        val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
        val existing = ks.getKey(keyAlias, null) as? SecretKey
        if (existing != null) return existing

        val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE)
        val spec = KeyGenParameterSpec.Builder(
            keyAlias,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
        )
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build()
        generator.init(spec)
        return generator.generateKey()
    }

    companion object {
        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private const val TRANSFORMATION = "AES/GCM/NoPadding"
        private const val GCM_IV_BYTES = 12
        private const val GCM_TAG_BITS = 128
        private const val DEFAULT_KEY_ALIAS = "vibherpunk_relay_aes_key"
        private const val DEFAULT_PREFS_NAME = "vibherpunk_relay_secure_prefs"
        private const val KEY_ENCRYPTED_CONFIG = "encrypted_relay_config"
    }
}
