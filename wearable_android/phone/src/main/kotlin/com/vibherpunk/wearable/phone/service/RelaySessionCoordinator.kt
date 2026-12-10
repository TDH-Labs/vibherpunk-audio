package com.vibherpunk.wearable.phone.service

import com.vibherpunk.wearable.phone.net.BridgeWebSocketClient
import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.protocol.OpusPacketCodec

/**
 * Coordinates control-plane handshakes between the persistent bridge WebSocket
 * and transient Wear OS watch channels so late-joining or reconnecting watches
 * receive session.ready immediately instead of stalling in CONNECTING.
 */
class RelaySessionCoordinator(
    private val defaultFrameMs: Int = OpusPacketCodec.DEFAULT_FRAME_MS,
    private val sendToWatchControl: (String) -> Unit,
    private val sendToBridgeControl: (String) -> Boolean,
) {
    private val lock = Any()
    private var bridgeConnected: Boolean = false
    private var watchConnected: Boolean = false
    private var cachedSessionReadyJson: String? = null

    fun onBridgeStateChanged(state: BridgeWebSocketClient.ConnectionState) {
        val watchNotification: String? = synchronized(lock) {
            when (state) {
                is BridgeWebSocketClient.ConnectionState.Connected -> {
                    bridgeConnected = true
                    null
                }
                BridgeWebSocketClient.ConnectionState.Connecting -> {
                    bridgeConnected = false
                    cachedSessionReadyJson = null
                    null
                }
                BridgeWebSocketClient.ConnectionState.Disconnected -> {
                    bridgeConnected = false
                    cachedSessionReadyJson = null
                    bridgeDownWatchMessage("disconnected", reason = null)
                }
                is BridgeWebSocketClient.ConnectionState.Reconnecting -> {
                    bridgeConnected = false
                    cachedSessionReadyJson = null
                    bridgeDownWatchMessage("reconnecting", reason = state.reason)
                }
                is BridgeWebSocketClient.ConnectionState.Failed -> {
                    bridgeConnected = false
                    cachedSessionReadyJson = null
                    bridgeDownWatchMessage("failed", reason = state.reason)
                }
            }
        }
        if (watchNotification != null) {
            sendToWatchControl(watchNotification)
        }
    }

    private fun bridgeDownWatchMessage(state: String, reason: String?): String? {
        if (!watchConnected) return null
        return ControlPlaneCodec.encode(
            ControlPlaneCodec.BridgeState(
                state = state,
                reason = reason,
            ),
        )
    }

    fun onBridgeControlMessage(rawText: String, decoded: ControlPlaneCodec.ControlMessage) {
        val shouldForward = synchronized(lock) {
            if (decoded is ControlPlaneCodec.SessionReady) {
                bridgeConnected = true
                cachedSessionReadyJson = rawText
            }
            watchConnected
        }
        if (shouldForward) {
            sendToWatchControl(rawText)
        }
    }

    fun onWatchChannelConnected() {
        var replayReady: String? = null
        var probeBridge = false
        synchronized(lock) {
            watchConnected = true
            if (cachedSessionReadyJson != null) {
                replayReady = cachedSessionReadyJson
            } else if (bridgeConnected) {
                probeBridge = true
            }
        }
        replayReady?.let {
            sendToWatchControl(it)
            return
        }
        if (probeBridge) {
            sendToBridgeControl(
                ControlPlaneCodec.encode(ControlPlaneCodec.SessionStart(frameMs = defaultFrameMs)),
            )
        }
    }

    fun onWatchChannelDisconnected() {
        synchronized(lock) {
            watchConnected = false
        }
    }

    fun onWatchControlMessage(jsonText: String) {
        val decoded = runCatching { ControlPlaneCodec.decode(jsonText) }.getOrNull()
        if (decoded is ControlPlaneCodec.SessionStart) {
            val replay = synchronized(lock) { cachedSessionReadyJson }
            if (replay != null) {
                sendToWatchControl(replay)
                return
            }
        }
        sendToBridgeControl(jsonText)
    }

    fun reset() {
        synchronized(lock) {
            bridgeConnected = false
            watchConnected = false
            cachedSessionReadyJson = null
        }
    }
}
