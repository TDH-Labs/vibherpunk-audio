package com.vibherpunk.wearable.wear.state

import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.protocol.ControlPlaneCodec.stringField
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull

/**
 * Conversation + Call Approval state machine for the Pixel Watch client.
 *
 * Defaults to continuous_barge_in per captain selection, with one-tap half-duplex fallback.
 */
object WatchConversationStateMachine {
    enum class WatchMicMode {
        CONTINUOUS_BARGE_IN,
        HALF_DUPLEX,
    }

    enum class SessionPhase {
        IDLE,
        CONNECTING,
        LISTENING,
        THINKING,
        SPEAKING,
    }

    data class CallApprovalPrompt(
        val requestId: String,
        val nonce: String,
        val to: String,
        val recipientLabel: String,
        val purpose: String,
        val isExternal: Boolean,
        val expiresAtMs: Long,
    )

    data class UiState(
        val sessionRunning: Boolean = false,
        val micMode: WatchMicMode = WatchMicMode.CONTINUOUS_BARGE_IN,
        val phase: SessionPhase = SessionPhase.IDLE,
        val pttActive: Boolean = false,
        val transportStatus: String = "Idle",
        val transcript: String = "",
        val activeUtteranceId: Int = 0,
        val pendingCallPrompt: CallApprovalPrompt? = null,
        val isAmbient: Boolean = false,
    )

    sealed interface Action {
        data object StartSession : Action
        data object StopSession : Action
        data object TapInterrupt : Action
        data object ToggleMicMode : Action
        data class PttPress(val active: Boolean) : Action
        data class ApproveCall(val requestId: String, val nonce: String) : Action
        data class RejectCall(val requestId: String, val nonce: String) : Action
    }

    fun parseCallApprovalPrompt(obj: JsonObject): CallApprovalPrompt? {
        val requestId = obj.stringField("request_id") ?: return null
        val nonce = obj.stringField("nonce") ?: ""
        val to = obj.stringField("to") ?: ""
        val recipientLabel = obj.stringField("recipient_label") ?: to
        val purpose = obj.stringField("purpose") ?: "Outbound call"
        val isExternal = obj["is_external"]?.jsonPrimitive?.booleanOrNull ?: true
        val expiresAtMs = obj["expires_at_ms"]?.jsonPrimitive?.longOrNull ?: 0L
        return CallApprovalPrompt(
            requestId = requestId,
            nonce = nonce,
            to = to,
            recipientLabel = recipientLabel,
            purpose = purpose,
            isExternal = isExternal,
            expiresAtMs = expiresAtMs,
        )
    }

    fun buildCallDecisionJson(approve: Boolean, requestId: String, nonce: String): String {
        val type = if (approve) "call.approve" else "call.reject"
        val obj = buildJsonObject {
            put("type", JsonPrimitive(type))
            put("request_id", JsonPrimitive(requestId))
            put("nonce", JsonPrimitive(nonce))
        }
        return obj.toString()
    }

    fun applyControlMessage(
        state: UiState,
        msg: ControlPlaneCodec.ControlMessage,
    ): UiState {
        return when (msg) {
            is ControlPlaneCodec.SessionReady -> {
                val reconnectingOrIdle =
                    state.phase == SessionPhase.IDLE || state.phase == SessionPhase.CONNECTING
                state.copy(
                    phase = if (reconnectingOrIdle) SessionPhase.LISTENING else state.phase,
                    activeUtteranceId = if (reconnectingOrIdle) {
                        msg.utteranceId
                    } else {
                        maxOf(state.activeUtteranceId, msg.utteranceId)
                    },
                    transportStatus = "Connected",
                )
            }
            is ControlPlaneCodec.BridgeState -> {
                when (msg.state.lowercase()) {
                    "listening" -> state.copy(phase = SessionPhase.LISTENING)
                    "thinking" -> state.copy(phase = SessionPhase.THINKING)
                    "speaking" -> state.copy(phase = SessionPhase.SPEAKING)
                    "reconnecting" -> state.copy(
                        phase = if (state.sessionRunning) SessionPhase.CONNECTING else SessionPhase.IDLE,
                        transportStatus = formatBridgeDownStatus("Bridge reconnecting", msg.reason),
                    )
                    "failed" -> state.copy(
                        phase = if (state.sessionRunning) SessionPhase.CONNECTING else SessionPhase.IDLE,
                        transportStatus = formatBridgeDownStatus("Bridge failed", msg.reason),
                    )
                    "disconnected" -> state.copy(
                        phase = if (state.sessionRunning) SessionPhase.CONNECTING else SessionPhase.IDLE,
                        transportStatus = formatBridgeDownStatus("Bridge disconnected", msg.reason),
                    )
                    else -> state
                }
            }
            is ControlPlaneCodec.Transcript -> state.copy(transcript = msg.text)
            is ControlPlaneCodec.TtsStart -> state.copy(
                phase = SessionPhase.SPEAKING,
                activeUtteranceId = maxOf(state.activeUtteranceId, msg.utteranceId),
            )
            is ControlPlaneCodec.TtsStop -> state.copy(
                phase = if (state.sessionRunning) SessionPhase.LISTENING else SessionPhase.IDLE,
            )
            is ControlPlaneCodec.TtsClear -> state.copy(
                phase = if (state.sessionRunning) SessionPhase.LISTENING else SessionPhase.IDLE,
                activeUtteranceId = maxOf(state.activeUtteranceId, msg.utteranceId + 1),
            )
            is ControlPlaneCodec.CallEvent -> when (msg.type) {
                "call.approval_prompt" -> state.copy(
                    pendingCallPrompt = parseCallApprovalPrompt(msg.raw),
                )
                "call.approval_cleared", "call.dismissed", "call.dialing", "call.completed" -> state.copy(
                    pendingCallPrompt = null,
                )
                else -> state
            }
            else -> state
        }
    }

    private fun formatBridgeDownStatus(prefix: String, reason: String?): String {
        val trimmed = reason?.trim().orEmpty()
        return if (trimmed.isEmpty() || trimmed.equals(prefix, ignoreCase = true)) {
            prefix
        } else {
            "$prefix: $trimmed"
        }
    }
}
