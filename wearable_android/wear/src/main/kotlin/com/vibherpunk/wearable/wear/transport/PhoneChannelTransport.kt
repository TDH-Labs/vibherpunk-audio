package com.vibherpunk.wearable.wear.transport

import android.content.Context
import com.google.android.gms.tasks.Tasks
import com.google.android.gms.wearable.ChannelClient
import com.google.android.gms.wearable.Wearable
import com.vibherpunk.wearable.protocol.BoundedDropOldestQueue
import com.vibherpunk.wearable.protocol.ChannelFrameCodec
import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.protocol.OpusPacketCodec
import java.io.InputStream
import java.io.OutputStream
import java.nio.charset.StandardCharsets
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Wear OS ChannelClient transport to the paired phone relay.
 * Strictly requires Node.isNearby == true to block Google cloud fallback.
 */
class PhoneChannelTransport(
    private val context: Context,
    private val scope: CoroutineScope,
    private val uplinkQueueCapacity: Int = 64,
) {
    interface Listener {
        fun onStatus(status: String)
        fun onDownlinkAudio(packetBytes: ByteArray)
        fun onControlMessage(jsonText: String)
        fun onBlocked(reason: String)
        fun onChannelReady(displayName: String) {}
        fun onDisconnected(reason: String) {}
    }

    private val uplinkQueue = BoundedDropOldestQueue<ByteArray>(uplinkQueueCapacity)
    private val channelLock = Any()
    @Volatile
    private var running = false
    private var activeListener: Listener? = null
    private var channelClient: ChannelClient? = null
    private var activeChannel: ChannelClient.Channel? = null
    private var outputStream: OutputStream? = null
    private var readerJob: Job? = null
    private var writerJob: Job? = null
    private var reconnectJob: Job? = null
    private var channelCallback: ChannelClient.ChannelCallback? = null

    fun start(listener: Listener) {
        stop()
        running = true
        activeListener = listener
        scope.launch(Dispatchers.IO) {
            listener.onStatus("Checking nearby phone")
            try {
                // Register incoming-channel listener up front so a phone-initiated
                // channel succeeds even if the first connectedNodes probe is empty.
                val client = Wearable.getChannelClient(context)
                synchronized(channelLock) {
                    channelClient = client
                }
                registerCallback(client, listener)
                attemptOpenLoop(client, listener)
            } catch (t: Throwable) {
                listener.onBlocked("DataLayer unavailable (${t.javaClass.simpleName})")
            }
        }
    }

    private fun scheduleReconnect(listener: Listener) {
        if (!running) return
        val client = synchronized(channelLock) { channelClient } ?: return
        synchronized(channelLock) {
            if (activeChannel != null || reconnectJob?.isActive == true) return
            reconnectJob = scope.launch(Dispatchers.IO) {
                attemptOpenLoop(client, listener)
            }
        }
    }

    private suspend fun attemptOpenLoop(client: ChannelClient, listener: Listener) {
        var attempt = 0
        while (running && scope.isActive) {
            if (synchronized(channelLock) { activeChannel != null }) {
                return
            }
            if (attempt > 0) {
                val waitMs = nextReconnectDelayMs(attempt)
                delay(waitMs)
                if (!running || synchronized(channelLock) { activeChannel != null }) {
                    return
                }
            }
            attempt += 1
            try {
                val nodes = Tasks.await(
                    Wearable.getNodeClient(context).connectedNodes,
                    5,
                    TimeUnit.SECONDS,
                )
                val decision = selectNearbyPhoneNode(
                    nodes.map { NodeSnapshot(id = it.id, displayName = it.displayName, isNearby = it.isNearby) },
                )
                when (decision) {
                    is NodeSelection.Blocked -> {
                        listener.onBlocked(decision.reason)
                    }
                    is NodeSelection.Selected -> {
                        val channel = Tasks.await(
                            client.openChannel(decision.node.id, CHANNEL_PATH),
                            5,
                            TimeUnit.SECONDS,
                        )
                        attachChannel(client, channel, decision.node.displayName, listener)
                        return
                    }
                }
            } catch (t: Throwable) {
                listener.onStatus("Retrying phone link (${t.javaClass.simpleName})")
            }
        }
    }

    private fun registerCallback(client: ChannelClient, listener: Listener) {
        val cb = object : ChannelClient.ChannelCallback() {
            override fun onChannelOpened(channel: ChannelClient.Channel) {
                if (channel.path != CHANNEL_PATH || !running) return
                scope.launch(Dispatchers.IO) {
                    runCatching {
                        val nodes = runCatching {
                            Tasks.await(Wearable.getNodeClient(context).connectedNodes, 3, TimeUnit.SECONDS)
                        }.getOrDefault(emptyList())
                        val peer = nodes.firstOrNull { it.id == channel.nodeId }
                        if (peer == null || !peer.isNearby) {
                            listener.onBlocked("Blocked non-nearby phone channel (isNearby=${peer?.isNearby})")
                            runCatching { client.close(channel) }
                            return@launch
                        }
                        attachChannel(client, channel, peer.displayName, listener)
                    }.onFailure { err ->
                        listener.onStatus("Phone channel attach failed: ${err.message ?: err.javaClass.simpleName}")
                        scheduleReconnect(listener)
                    }
                }
            }

            override fun onChannelClosed(
                channel: ChannelClient.Channel,
                closeReason: Int,
                appSpecificErrorCode: Int,
            ) {
                if (detachIfCurrent(channel)) {
                    val reason = "Channel closed ($closeReason)"
                    listener.onDisconnected(reason)
                    scheduleReconnect(listener)
                }
            }
        }
        synchronized(channelLock) {
            channelCallback = cb
        }
        client.registerChannelCallback(cb)
    }

    private fun detachIfCurrent(channel: ChannelClient.Channel): Boolean {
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
        }
        oldReader?.cancel()
        oldWriter?.cancel()
        uplinkQueue.clear()
        return true
    }

    private fun attachChannel(
        client: ChannelClient,
        channel: ChannelClient.Channel,
        displayName: String,
        listener: Listener,
    ) {
        val input: InputStream = Tasks.await(client.getInputStream(channel), 5, TimeUnit.SECONDS)
        val output: OutputStream = Tasks.await(client.getOutputStream(channel), 5, TimeUnit.SECONDS)

        val previousChannel: ChannelClient.Channel?
        val previousReader: Job?
        val previousWriter: Job?
        synchronized(channelLock) {
            if (!running) {
                runCatching { client.close(channel) }
                return
            }
            previousChannel = activeChannel?.takeIf { it != channel }
            previousReader = readerJob
            previousWriter = writerJob
            activeChannel = channel
            outputStream = output
            uplinkQueue.clear()
        }
        previousReader?.cancel()
        previousWriter?.cancel()
        previousChannel?.let { prev ->
            runCatching { client.close(prev) }
        }

        listener.onStatus("Linked: $displayName")
        listener.onChannelReady(displayName)

        // Prompt phone/bridge for session.ready immediately so the watch leaves CONNECTING
        // even when joining an already-running phone relay session.
        val handshakeFrame = ChannelFrameCodec.encode(
            ChannelFrameCodec.KIND_CONTROL_JSON,
            buildInitialHandshakeJson().toByteArray(StandardCharsets.UTF_8),
        )
        runCatching {
            synchronized(output) {
                output.write(handshakeFrame)
                output.flush()
            }
        }

        val newReader = scope.launch(Dispatchers.IO) {
            var reason = "Phone link closed"
            try {
                while (isActive) {
                    val frame = ChannelFrameCodec.readNext(input) ?: break
                    when (frame.kind) {
                        ChannelFrameCodec.KIND_AUDIO_DOWN -> listener.onDownlinkAudio(frame.payload)
                        ChannelFrameCodec.KIND_CONTROL_JSON ->
                            listener.onControlMessage(String(frame.payload, StandardCharsets.UTF_8))
                    }
                }
            } catch (t: Throwable) {
                reason = "Channel read ended: ${t.message ?: t.javaClass.simpleName}"
            } finally {
                if (detachIfCurrent(channel)) {
                    listener.onDisconnected(reason)
                    scheduleReconnect(listener)
                }
            }
        }

        val newWriter = scope.launch(Dispatchers.IO) {
            try {
                while (isActive) {
                    val next = uplinkQueue.poll()
                    if (next == null) {
                        delay(5)
                        continue
                    }
                    synchronized(output) {
                        output.write(next)
                        output.flush()
                    }
                }
            } catch (t: Throwable) {
                if (detachIfCurrent(channel)) {
                    listener.onDisconnected("Channel write ended: ${t.message ?: t.javaClass.simpleName}")
                    scheduleReconnect(listener)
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
            }
        }
    }

    fun sendUplinkAudio(packet: ByteArray) {
        val framed = ChannelFrameCodec.encode(ChannelFrameCodec.KIND_AUDIO_UP, packet)
        uplinkQueue.offer(framed)
    }

    fun sendControlMessage(jsonText: String) {
        val out = synchronized(channelLock) { outputStream } ?: return
        val framed = ChannelFrameCodec.encode(
            ChannelFrameCodec.KIND_CONTROL_JSON,
            jsonText.toByteArray(StandardCharsets.UTF_8),
        )
        scope.launch(Dispatchers.IO) {
            runCatching {
                synchronized(out) {
                    out.write(framed)
                    out.flush()
                }
            }
        }
    }

    fun stop() {
        running = false
        val client: ChannelClient?
        val cb: ChannelClient.ChannelCallback?
        val ch: ChannelClient.Channel?
        val oldReader: Job?
        val oldWriter: Job?
        val oldReconnect: Job?
        synchronized(channelLock) {
            oldReader = readerJob
            oldWriter = writerJob
            oldReconnect = reconnectJob
            readerJob = null
            writerJob = null
            reconnectJob = null
            ch = activeChannel
            activeChannel = null
            outputStream = null
            client = channelClient
            cb = channelCallback
            channelCallback = null
            activeListener = null
        }
        oldReconnect?.cancel()
        oldReader?.cancel()
        oldWriter?.cancel()
        uplinkQueue.clear()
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
        private const val RECONNECT_BASE_DELAY_MS = 1_000L
        private const val RECONNECT_MAX_DELAY_MS = 5_000L

        fun nextReconnectDelayMs(attempt: Int): Long {
            val clamped = maxOf(1, attempt)
            val exp = 1L shl minOf(clamped - 1, 3)
            return minOf(RECONNECT_MAX_DELAY_MS, RECONNECT_BASE_DELAY_MS * exp)
        }

        fun buildInitialHandshakeJson(frameMs: Int = OpusPacketCodec.DEFAULT_FRAME_MS): String {
            return ControlPlaneCodec.encode(ControlPlaneCodec.SessionStart(frameMs = frameMs))
        }

        fun selectNearbyPhoneNode(nodes: List<NodeSnapshot>): NodeSelection {
            if (nodes.isEmpty()) {
                return NodeSelection.Blocked("No paired phone connected")
            }
            val nearby = nodes.firstOrNull { it.isNearby }
                ?: return NodeSelection.Blocked(
                    "Phone connected only via cloud (isNearby=false); Google cloud fallback blocked",
                )
            return NodeSelection.Selected(nearby)
        }
    }
}
