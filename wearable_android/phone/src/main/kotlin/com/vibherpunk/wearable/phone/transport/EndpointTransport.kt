package com.vibherpunk.wearable.phone.transport

import kotlinx.coroutines.flow.StateFlow

/**
 * Abstraction over wearable endpoint links (Wear OS ChannelClient, future Puck BLE GATT).
 */
interface EndpointTransport {
    sealed interface TransportState {
        data object Idle : TransportState
        data class Connecting(val detail: String) : TransportState
        data class Connected(val endpointName: String) : TransportState
        data class Blocked(val reason: String) : TransportState
        data class Error(val message: String) : TransportState
    }

    val name: String
    val state: StateFlow<TransportState>

    suspend fun start(
        onUplinkAudio: suspend (ByteArray) -> Unit,
        onControlMessage: suspend (String) -> Unit,
        onChannelConnected: suspend () -> Unit = {},
        onChannelDisconnected: suspend () -> Unit = {},
    )

    suspend fun sendDownlinkAudio(packet: ByteArray)

    suspend fun sendControlMessage(jsonText: String)

    suspend fun stop()
}
