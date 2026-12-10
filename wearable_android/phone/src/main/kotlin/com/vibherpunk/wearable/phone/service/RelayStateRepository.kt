package com.vibherpunk.wearable.phone.service

import com.vibherpunk.wearable.phone.net.BridgeWebSocketClient
import com.vibherpunk.wearable.phone.transport.EndpointTransport
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

data class RelayUiState(
    val relayRunning: Boolean = false,
    val wakeLockHeld: Boolean = false,
    val bridgeState: BridgeWebSocketClient.ConnectionState = BridgeWebSocketClient.ConnectionState.Disconnected,
    val transportState: EndpointTransport.TransportState = EndpointTransport.TransportState.Idle,
    val sessionId: String? = null,
    val uplinkPackets: Long = 0L,
    val downlinkPackets: Long = 0L,
    val lastTranscript: String = "",
    val lastError: String? = null,
)

object RelayStateRepository {
    private val _state = MutableStateFlow(RelayUiState())
    val state: StateFlow<RelayUiState> = _state.asStateFlow()

    fun update(transform: (RelayUiState) -> RelayUiState) {
        _state.update(transform)
    }

    fun resetStopped() {
        _state.value = RelayUiState(relayRunning = false, wakeLockHeld = false)
    }
}
