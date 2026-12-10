package com.vibherpunk.wearable.phone.transport

import android.content.Context
import com.google.android.gms.tasks.Tasks
import com.google.android.gms.wearable.ChannelClient
import com.google.android.gms.wearable.Node
import com.google.android.gms.wearable.Wearable
import com.vibherpunk.wearable.protocol.BoundedDropOldestQueue
import com.vibherpunk.wearable.protocol.ChannelFrameCodec
import java.io.InputStream
import java.io.OutputStream
import java.nio.charset.StandardCharsets
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Wear OS Data Layer transport using ChannelClient.
 * Strictly requires Node.isNearby == true to block Google cloud fallback.
 */
class WatchDataLayerTransport(
    private val context: Context,
    private val scope: CoroutineScope,
    private val audioQueueCapacity: Int = 64,
) : EndpointTransport {
    override val name: String = "WearOS DataLayer (ChannelClient)"

    private val _state = MutableStateFlow<EndpointTransport.TransportState>(
        EndpointTransport.TransportState.Idle,
    )
    override val state: StateFlow<EndpointTransport.TransportState> = _state.asStateFlow()

    private val downlinkQueue = BoundedDropOldestQueue<ByteArray>(audioQueueCapacity)
    private val channelLock = Any()
    private var channelClient: ChannelClient? = null
    private var activeChannel: ChannelClient.Channel? = null
    private var outputStream: OutputStream? = null
    private var readerJob: Job? = null
    private var writerJob: Job? = null
    private var channelCallback: ChannelClient.ChannelCallback? = null

    override suspend fun start(
        onUplinkAudio: suspend (ByteArray) -> Unit,
        onControlMessage: suspend (String) -> Unit,
        onChannelConnected: suspend () -> Unit,
        onChannelDisconnected: suspend () -> Unit,
    ) {
        _state.value = EndpointTransport.TransportState.Connecting("Checking nearby Wear OS nodes")
        try {
            // Register incoming-channel listener before probing connectedNodes so a watch
            // connecting after relay startup or Bluetooth recovery is never ignored.
            val client = Wearable.getChannelClient(context)
            channelClient = client
            registerChannelCallback(
                client = client,
                onUplinkAudio = onUplinkAudio,
                onControlMessage = onControlMessage,
                onChannelConnected = onChannelConnected,
                onChannelDisconnected = onChannelDisconnected,
            )

            val nodeClient = Wearable.getNodeClient(context)
            val nodes = Tasks.await(nodeClient.connectedNodes, 5, TimeUnit.SECONDS)
            val decision = selectNearbyWatchNode(
                nodes.map { NodeSnapshot(id = it.id, displayName = it.displayName, isNearby = it.isNearby) },
            )
            when (decision) {
                is NodeSelection.Blocked -> {
                    _state.value = EndpointTransport.TransportState.Blocked(decision.reason)
                }
                is NodeSelection.Selected -> {
                    runCatching {
                        val channel = Tasks.await(
                            client.openChannel(decision.node.id, CHANNEL_PATH),
                            5,
                            TimeUnit.SECONDS,
                        )
                        attachChannel(
                            client = client,
                            channel = channel,
                            displayName = decision.node.displayName,
                            onUplinkAudio = onUplinkAudio,
                            onControlMessage = onControlMessage,
                            onChannelConnected = onChannelConnected,
                            onChannelDisconnected = onChannelDisconnected,
                        )
                    }.onFailure { err ->
                        _state.value = EndpointTransport.TransportState.Connecting(
                            "Waiting for watch channel (${err.javaClass.simpleName})",
                        )
                    }
                }
            }
        } catch (t: Throwable) {
            _state.value = EndpointTransport.TransportState.Blocked(
                "Wear OS DataLayer unavailable (${t.javaClass.simpleName}: ${t.message ?: "not installed"})",
            )
        }
    }

    private fun registerChannelCallback(
        client: ChannelClient,
        onUplinkAudio: suspend (ByteArray) -> Unit,
        onControlMessage: suspend (String) -> Unit,
        onChannelConnected: suspend () -> Unit,
        onChannelDisconnected: suspend () -> Unit,
    ) {
        channelCallback?.let { prev ->
            runCatching { client.unregisterChannelCallback(prev) }
        }
        val cb = object : ChannelClient.ChannelCallback() {
            override fun onChannelOpened(channel: ChannelClient.Channel) {
                if (channel.path != CHANNEL_PATH) return
                scope.launch(Dispatchers.IO) {
                    runCatching {
                        val nodes = runCatching {
                            Tasks.await(Wearable.getNodeClient(context).connectedNodes, 3, TimeUnit.SECONDS)
                        }.getOrDefault(emptyList())
                        val peer = nodes.firstOrNull { it.id == channel.nodeId }
                        if (peer == null || !peer.isNearby) {
                            _state.value = EndpointTransport.TransportState.Blocked(
                                "Blocked non-nearby watch channel (isNearby=${peer?.isNearby})",
                            )
                            runCatching { client.close(channel) }
                            return@launch
                        }
                        attachChannel(
                            client = client,
                            channel = channel,
                            displayName = peer.displayName,
                            onUplinkAudio = onUplinkAudio,
                            onControlMessage = onControlMessage,
                            onChannelConnected = onChannelConnected,
                            onChannelDisconnected = onChannelDisconnected,
                        )
                    }.onFailure { err ->
                        _state.value = EndpointTransport.TransportState.Error(
                            "Watch channel attach failed: ${err.message ?: err.javaClass.simpleName}",
                        )
                    }
                }
            }

            override fun onChannelClosed(
                channel: ChannelClient.Channel,
                closeReason: Int,
                appSpecificErrorCode: Int,
            ) {
                val cleared = detachIfCurrent(
                    channel = channel,
                    nextState = EndpointTransport.TransportState.Connecting(
                        "Watch channel closed (reason=$closeReason); waiting for watch",
                    ),
                )
                if (cleared) {
                    scope.launch(Dispatchers.IO) { onChannelDisconnected() }
                }
            }
        }
        channelCallback = cb
        client.registerChannelCallback(cb)
    }

    private fun detachIfCurrent(
        channel: ChannelClient.Channel,
        nextState: EndpointTransport.TransportState,
    ): Boolean {
        val oldReader: Job?
        val oldWriter: Job?
        synchronized(channelLock) {
            if (activeChannel != channel) return false
            activeChannel = null
            outputStream = null
            oldReader = readerJob
            oldWriter = writerJob
            readerJob = null
            writerJob = null
            _state.value = nextState
        }
        oldReader?.cancel()
        oldWriter?.cancel()
        downlinkQueue.clear()
        return true
    }

    private suspend fun attachChannel(
        client: ChannelClient,
        channel: ChannelClient.Channel,
        displayName: String,
        onUplinkAudio: suspend (ByteArray) -> Unit,
        onControlMessage: suspend (String) -> Unit,
        onChannelConnected: suspend () -> Unit,
        onChannelDisconnected: suspend () -> Unit,
    ) {
        val input: InputStream = Tasks.await(client.getInputStream(channel), 5, TimeUnit.SECONDS)
        val output: OutputStream = Tasks.await(client.getOutputStream(channel), 5, TimeUnit.SECONDS)

        val previousChannel: ChannelClient.Channel?
        val previousReader: Job?
        val previousWriter: Job?
        synchronized(channelLock) {
            previousChannel = activeChannel?.takeIf { it != channel }
            previousReader = readerJob
            previousWriter = writerJob
            activeChannel = channel
            outputStream = output
            downlinkQueue.clear()
            _state.value = EndpointTransport.TransportState.Connected(displayName)
        }
        previousReader?.cancel()
        previousWriter?.cancel()
        previousChannel?.let { prev ->
            runCatching { client.close(prev) }
        }

        val newReader = scope.launch(Dispatchers.IO) {
            var disconnectReason: String? = null
            try {
                while (isActive) {
                    val frame = ChannelFrameCodec.readNext(input) ?: break
                    when (frame.kind) {
                        ChannelFrameCodec.KIND_AUDIO_UP -> onUplinkAudio(frame.payload)
                        ChannelFrameCodec.KIND_CONTROL_JSON ->
                            onControlMessage(String(frame.payload, StandardCharsets.UTF_8))
                    }
                }
                disconnectReason = "Watch channel ended; waiting for watch"
            } catch (t: Throwable) {
                disconnectReason = "Channel read error: ${t.message ?: t.javaClass.simpleName}"
            } finally {
                val cleared = detachIfCurrent(
                    channel = channel,
                    nextState = EndpointTransport.TransportState.Connecting(
                        disconnectReason ?: "Waiting for watch",
                    ),
                )
                if (cleared) {
                    onChannelDisconnected()
                }
            }
        }

        val newWriter = scope.launch(Dispatchers.IO) {
            try {
                while (isActive) {
                    val next = downlinkQueue.poll()
                    if (next == null) {
                        kotlinx.coroutines.delay(5)
                        continue
                    }
                    // Synchronize on output to avoid interleaving downlink audio with sendControlMessage().
                    synchronized(output) {
                        output.write(next)
                        output.flush()
                    }
                }
            } catch (t: Throwable) {
                val cleared = detachIfCurrent(
                    channel = channel,
                    nextState = EndpointTransport.TransportState.Connecting(
                        "Channel write ended (${t.message ?: t.javaClass.simpleName}); waiting for watch",
                    ),
                )
                if (cleared) {
                    onChannelDisconnected()
                }
            }
        }

        synchronized(channelLock) {
            if (activeChannel == channel) {
                readerJob = newReader
                writerJob = newWriter
            } else {
                newReader.cancel()
                newWriter.cancel()
                return
            }
        }

        onChannelConnected()
    }

    override suspend fun sendDownlinkAudio(packet: ByteArray) {
        val framed = ChannelFrameCodec.encode(ChannelFrameCodec.KIND_AUDIO_DOWN, packet)
        downlinkQueue.offer(framed)
    }

    override suspend fun sendControlMessage(jsonText: String) {
        val out = synchronized(channelLock) { outputStream } ?: return
        val framed = ChannelFrameCodec.encode(
            ChannelFrameCodec.KIND_CONTROL_JSON,
            jsonText.toByteArray(StandardCharsets.UTF_8),
        )
        runCatching {
            synchronized(out) {
                out.write(framed)
                out.flush()
            }
        }
    }

    override suspend fun stop() {
        val client: ChannelClient?
        val cb: ChannelClient.ChannelCallback?
        val ch: ChannelClient.Channel?
        val oldReader: Job?
        val oldWriter: Job?
        synchronized(channelLock) {
            oldReader = readerJob
            oldWriter = writerJob
            readerJob = null
            writerJob = null
            ch = activeChannel
            activeChannel = null
            outputStream = null
            client = channelClient
            cb = channelCallback
            channelCallback = null
            _state.value = EndpointTransport.TransportState.Idle
        }
        oldReader?.cancel()
        oldWriter?.cancel()
        downlinkQueue.clear()
        if (client != null && cb != null) {
            runCatching { client.unregisterChannelCallback(cb) }
        }
        ch?.let {
            runCatching { client?.close(it) }
        }
    }

    data class NodeSnapshot(
        val id: String,
        val displayName: String,
        val isNearby: Boolean,
    )

    sealed interface NodeSelection {
        data class Selected(val node: NodeSnapshot) : NodeSelection
        data class Blocked(val reason: String) : NodeSelection
    }

    companion object {
        const val CHANNEL_PATH = "/vibherpunk/audio/v1"

        fun selectNearbyWatchNode(nodes: List<NodeSnapshot>): NodeSelection {
            if (nodes.isEmpty()) {
                return NodeSelection.Blocked("No paired Wear OS watch connected")
            }
            val nearby = nodes.firstOrNull { it.isNearby }
                ?: return NodeSelection.Blocked(
                    "Watch connected only via cloud (isNearby=false); Google cloud fallback blocked",
                )
            return NodeSelection.Selected(nearby)
        }
    }
}
