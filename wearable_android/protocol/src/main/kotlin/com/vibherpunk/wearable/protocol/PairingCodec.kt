package com.vibherpunk.wearable.protocol

import java.net.URI
import java.net.URLDecoder
import java.nio.charset.StandardCharsets
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * Parses pairing URIs (vibherpunk://pair?url=...&token=...&device_id=...),
 * JSON pairing payloads, or 6-digit one-time pairing codes.
 */
object PairingCodec {
    private val json = Json { ignoreUnknownKeys = true }
    private val sixDigitRegex = Regex("^\\s*(\\d{3})[-\\s]?(\\d{3})\\s*$")

    @Serializable
    data class PairingPayload(
        val wssUrl: String,
        val token: String,
        val deviceId: String,
        val userId: String = "default",
    )

    sealed interface ParsedInput {
        data class Direct(val payload: PairingPayload) : ParsedInput
        data class OneTimeCode(val sixDigits: String) : ParsedInput
    }

    fun parse(rawInput: String): ParsedInput {
        val trimmed = rawInput.trim()
        require(trimmed.isNotEmpty()) { "Pairing input is empty" }

        val codeMatch = sixDigitRegex.matchEntire(trimmed)
        if (codeMatch != null) {
            return ParsedInput.OneTimeCode(codeMatch.groupValues[1] + codeMatch.groupValues[2])
        }

        if (trimmed.startsWith("{")) {
            val parsed = json.decodeFromString(PairingPayload.serializer(), trimmed)
            require(parsed.wssUrl.startsWith("wss://") || parsed.wssUrl.startsWith("ws://")) {
                "Invalid WSS URL in pairing JSON"
            }
            require(parsed.token.isNotBlank() && parsed.deviceId.isNotBlank()) {
                "Token and deviceId must be non-empty"
            }
            return ParsedInput.Direct(parsed)
        }

        if (trimmed.startsWith("vibherpunk://")) {
            val uri = URI(trimmed)
            val params = parseQuery(uri.rawQuery.orEmpty())
            val url = params["url"]?.trim().orEmpty()
            val token = params["token"]?.trim().orEmpty()
            val deviceId = params["device_id"]?.trim().orEmpty()
            val userId = params["user_id"]?.trim().orEmpty().ifEmpty { "default" }
            require(url.startsWith("wss://") || url.startsWith("ws://")) {
                "Pairing URI missing valid ws:// or wss:// url"
            }
            require(token.isNotBlank() && deviceId.isNotBlank()) {
                "Pairing URI missing token or device_id"
            }
            return ParsedInput.Direct(
                PairingPayload(
                    wssUrl = url,
                    token = token,
                    deviceId = deviceId,
                    userId = userId,
                ),
            )
        }

        throw IllegalArgumentException("Unrecognized pairing URI, JSON, or 6-digit code")
    }

    private fun parseQuery(rawQuery: String): Map<String, String> {
        if (rawQuery.isBlank()) return emptyMap()
        val out = linkedMapOf<String, String>()
        for (pair in rawQuery.split('&')) {
            if (pair.isEmpty()) continue
            val idx = pair.indexOf('=')
            val key = if (idx >= 0) pair.substring(0, idx) else pair
            val value = if (idx >= 0) pair.substring(idx + 1) else ""
            out[URLDecoder.decode(key, StandardCharsets.UTF_8)] =
                URLDecoder.decode(value, StandardCharsets.UTF_8)
        }
        return out
    }
}
