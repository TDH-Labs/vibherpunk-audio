package com.vibherpunk.wearable.protocol

import kotlinx.serialization.EncodeDefault
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull

/**
 * JSON control plane messages matching wearable_bridge/protocol.py and server.py.
 */
object ControlPlaneCodec {
    @OptIn(ExperimentalSerializationApi::class)
    val json: Json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = false
        explicitNulls = false
    }

    sealed interface ControlMessage {
        val type: String
    }

    @OptIn(ExperimentalSerializationApi::class)
    @Serializable
    data class SessionStart(
        @EncodeDefault override val type: String = "session.start",
        @SerialName("frame_ms") val frameMs: Int = OpusPacketCodec.DEFAULT_FRAME_MS,
        @SerialName("resume_session_id") val resumeSessionId: String? = null,
    ) : ControlMessage

    @Serializable
    data class SessionReady(
        override val type: String = "session.ready",
        @SerialName("session_id") val sessionId: String,
        @SerialName("user_id") val userId: String = "",
        @SerialName("device_id") val deviceId: String = "",
        @SerialName("frame_ms") val frameMs: Int = OpusPacketCodec.DEFAULT_FRAME_MS,
        @SerialName("sample_rate_in") val sampleRateIn: Int = OpusPacketCodec.UPLINK_SAMPLE_RATE,
        @SerialName("sample_rate_out") val sampleRateOut: Int = OpusPacketCodec.DOWNLINK_SAMPLE_RATE,
        @SerialName("utterance_id") val utteranceId: Int = 1,
        @SerialName("perf_bar") val perfBar: String? = null,
    ) : ControlMessage

    @OptIn(ExperimentalSerializationApi::class)
    @Serializable
    data class BridgeState(
        @EncodeDefault override val type: String = "state",
        val state: String,
        val reason: String? = null,
        @SerialName("ts_ms") val tsMs: Long? = null,
    ) : ControlMessage

    @Serializable
    data class Transcript(
        override val type: String = "transcript",
        val text: String,
        val role: String? = null,
        @SerialName("is_final") val isFinal: Boolean? = null,
        @SerialName("ts_ms") val tsMs: Long? = null,
    ) : ControlMessage

    @Serializable
    data class TtsStart(
        override val type: String = "tts.start",
        @SerialName("utterance_id") val utteranceId: Int,
        @SerialName("frame_ms") val frameMs: Int = OpusPacketCodec.DEFAULT_FRAME_MS,
        @SerialName("sample_rate") val sampleRate: Int = OpusPacketCodec.DOWNLINK_SAMPLE_RATE,
        @SerialName("ts_ms") val tsMs: Long? = null,
    ) : ControlMessage

    @Serializable
    data class TtsStop(
        override val type: String = "tts.stop",
        @SerialName("utterance_id") val utteranceId: Int,
        @SerialName("ts_ms") val tsMs: Long? = null,
    ) : ControlMessage

    @Serializable
    data class TtsClear(
        override val type: String = "tts.clear",
        @SerialName("utterance_id") val utteranceId: Int,
        val reason: String? = null,
        @SerialName("ts_ms") val tsMs: Long? = null,
    ) : ControlMessage

    @OptIn(ExperimentalSerializationApi::class)
    @Serializable
    data class BargeIn(
        @EncodeDefault override val type: String = "barge_in",
        @SerialName("ts_ms") val tsMs: Long? = null,
    ) : ControlMessage

    @OptIn(ExperimentalSerializationApi::class)
    @Serializable
    data class PttStart(
        @EncodeDefault override val type: String = "ptt.start",
        val active: Boolean = true,
    ) : ControlMessage

    @OptIn(ExperimentalSerializationApi::class)
    @Serializable
    data class PttEnd(
        @EncodeDefault override val type: String = "ptt.end",
        val active: Boolean = false,
    ) : ControlMessage

    @OptIn(ExperimentalSerializationApi::class)
    @Serializable
    data class Ping(
        @EncodeDefault override val type: String = "ping",
        @SerialName("ts_ms") val tsMs: Long? = null,
    ) : ControlMessage

    @OptIn(ExperimentalSerializationApi::class)
    @Serializable
    data class Pong(
        @EncodeDefault override val type: String = "pong",
        @SerialName("ts_ms") val tsMs: Long? = null,
    ) : ControlMessage

    data class CallEvent(
        override val type: String,
        val raw: JsonObject,
    ) : ControlMessage

    data class Unknown(
        override val type: String,
        val raw: JsonObject,
    ) : ControlMessage

    fun encode(message: ControlMessage): String {
        return when (message) {
            is SessionStart -> json.encodeToString(SessionStart.serializer(), message)
            is SessionReady -> json.encodeToString(SessionReady.serializer(), message)
            is BridgeState -> json.encodeToString(BridgeState.serializer(), message)
            is Transcript -> json.encodeToString(Transcript.serializer(), message)
            is TtsStart -> json.encodeToString(TtsStart.serializer(), message)
            is TtsStop -> json.encodeToString(TtsStop.serializer(), message)
            is TtsClear -> json.encodeToString(TtsClear.serializer(), message)
            is BargeIn -> json.encodeToString(BargeIn.serializer(), message)
            is PttStart -> json.encodeToString(PttStart.serializer(), message)
            is PttEnd -> json.encodeToString(PttEnd.serializer(), message)
            is Ping -> json.encodeToString(Ping.serializer(), message)
            is Pong -> json.encodeToString(Pong.serializer(), message)
            is CallEvent -> buildJsonObject {
                put("type", JsonPrimitive(message.type))
                message.raw.forEach { (k, v) -> if (k != "type") put(k, v) }
            }.toString()
            is Unknown -> message.raw.toString()
        }
    }

    fun decode(rawText: String): ControlMessage {
        val obj = json.parseToJsonElement(rawText).jsonObject
        val type = obj["type"]?.jsonPrimitive?.contentOrNull?.trim().orEmpty()
        return when (type) {
            "session.start" -> json.decodeFromJsonElement(SessionStart.serializer(), obj)
            "session.ready" -> json.decodeFromJsonElement(SessionReady.serializer(), obj)
            "state" -> json.decodeFromJsonElement(BridgeState.serializer(), obj)
            "transcript" -> json.decodeFromJsonElement(Transcript.serializer(), obj)
            "tts.start" -> json.decodeFromJsonElement(TtsStart.serializer(), obj)
            "tts.stop" -> json.decodeFromJsonElement(TtsStop.serializer(), obj)
            "tts.clear" -> json.decodeFromJsonElement(TtsClear.serializer(), obj)
            "barge_in" -> json.decodeFromJsonElement(BargeIn.serializer(), obj)
            "ptt.start" -> json.decodeFromJsonElement(PttStart.serializer(), obj)
            "ptt.end" -> json.decodeFromJsonElement(PttEnd.serializer(), obj)
            "ping" -> json.decodeFromJsonElement(Ping.serializer(), obj)
            "pong" -> json.decodeFromJsonElement(Pong.serializer(), obj)
            else -> if (type.startsWith("call.")) {
                CallEvent(type = type, raw = obj)
            } else {
                Unknown(type = type, raw = obj)
            }
        }
    }

    fun JsonObject.intField(key: String): Int? = this[key]?.jsonPrimitive?.intOrNull
    fun JsonObject.longField(key: String): Long? = this[key]?.jsonPrimitive?.longOrNull
    fun JsonObject.stringField(key: String): String? = this[key]?.jsonPrimitive?.contentOrNull
    fun JsonObject.element(key: String): JsonElement? = this[key]
}
