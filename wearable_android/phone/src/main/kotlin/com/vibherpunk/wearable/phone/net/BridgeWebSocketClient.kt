package com.vibherpunk.wearable.phone.net

import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.protocol.OpusPacketCodec
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString

/**
 * OkHttp WSS client for wearable_bridge with 15s WebSocket ping keepalive
 * and automatic exponential-backoff reconnect using resume_session_id.
 */
class BridgeWebSocketClient(
    private val scope: CoroutineScope,
    private val okHttpClient: OkHttpClient = defaultOkHttpClient(),
) {
    sealed interface ConnectionState {
        data object Disconnected : ConnectionState
        data object Connecting : ConnectionState
        data class Connected(val sessionId: String?, val resumed: Boolean) : ConnectionState
        data class Reconnecting(val attempt: Int, val nextDelayMs: Long, val reason: String) : ConnectionState
        data class Failed(val reason: String) : ConnectionState
    }

    interface Listener {
        fun onSessionReady(msg: ControlPlaneCodec.SessionReady) {}
        fun onControlMessage(rawText: String, decoded: ControlPlaneCodec.ControlMessage) {}
        fun onDownlinkAudio(packet: OpusPacketCodec.Packet, rawBytes: ByteArray) {}
        fun onError(message: String) {}
    }

    private val _state = MutableStateFlow<ConnectionState>(ConnectionState.Disconnected)
    val state: StateFlow<ConnectionState> = _state.asStateFlow()

    private val activeWs = AtomicReference<WebSocket?>(null)
    private val shouldReconnect = AtomicBoolean(false)
    private val reconnectAttempt = AtomicInteger(0)
    private val lastSessionId = AtomicReference<String?>(null)
    private var reconnectJob: Job? = null

    private var currentUrl: String = ""
    private var currentToken: String = ""
    private var currentDeviceId: String = ""
    private var currentFrameMs: Int = OpusPacketCodec.DEFAULT_FRAME_MS
    private var listener: Listener? = null

    fun currentSessionId(): String? = lastSessionId.get()

    fun connect(
        wssUrl: String,
        token: String,
        deviceId: String,
        frameMs: Int = OpusPacketCodec.DEFAULT_FRAME_MS,
        initialResumeSessionId: String? = null,
        listener: Listener,
    ) {
        disconnect()
        this.currentUrl = wssUrl.trim()
        this.currentToken = token.trim()
        this.currentDeviceId = deviceId.trim()
        this.currentFrameMs = OpusPacketCodec.negotiateFrameMs(frameMs)
        this.listener = listener
        if (initialResumeSessionId != null) {
            lastSessionId.set(initialResumeSessionId)
        }
        shouldReconnect.set(true)
        reconnectAttempt.set(0)
        openSocket()
    }

    fun sendBinary(bytes: ByteArray): Boolean {
        val ws = activeWs.get() ?: return false
        return ws.send(bytes.toByteString())
    }

    fun sendControl(message: ControlPlaneCodec.ControlMessage): Boolean {
        return sendRawText(ControlPlaneCodec.encode(message))
    }

    fun sendRawText(jsonText: String): Boolean {
        val ws = activeWs.get() ?: return false
        return ws.send(jsonText)
    }

    fun disconnect() {
        shouldReconnect.set(false)
        reconnectJob?.cancel()
        reconnectJob = null
        activeWs.getAndSet(null)?.close(1000, "client_stop")
        _state.value = ConnectionState.Disconnected
    }

    private fun openSocket() {
        if (!shouldReconnect.get()) return
        _state.value = ConnectionState.Connecting

        val request = Request.Builder()
            .url(currentUrl)
            .header("Authorization", "Bearer $currentToken")
            .header("X-Device-Id", currentDeviceId)
            .build()

        val wsListener = object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                activeWs.set(webSocket)
                reconnectAttempt.set(0)
                val resumeId = lastSessionId.get()
                val startMsg = ControlPlaneCodec.SessionStart(
                    frameMs = currentFrameMs,
                    resumeSessionId = resumeId,
                )
                webSocket.send(ControlPlaneCodec.encode(startMsg))
                _state.value = ConnectionState.Connected(
                    sessionId = resumeId,
                    resumed = resumeId != null,
                )
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                runCatching { ControlPlaneCodec.decode(text) }
                    .onSuccess { decoded ->
                        if (decoded is ControlPlaneCodec.SessionReady) {
                            val wasResumed = lastSessionId.get() == decoded.sessionId
                            lastSessionId.set(decoded.sessionId)
                            _state.value = ConnectionState.Connected(
                                sessionId = decoded.sessionId,
                                resumed = wasResumed,
                            )
                            listener?.onSessionReady(decoded)
                        }
                        listener?.onControlMessage(text, decoded)
                    }
                    .onFailure { err ->
                        listener?.onError("Control JSON parse error: ${err.message}")
                    }
            }

            override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                val raw = bytes.toByteArray()
                runCatching { OpusPacketCodec.unpack(raw) }
                    .onSuccess { pkt ->
                        listener?.onDownlinkAudio(pkt, raw)
                    }
                    .onFailure { err ->
                        listener?.onError("Binary packet unpack error: ${err.message}")
                    }
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                webSocket.close(1000, null)
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                activeWs.compareAndSet(webSocket, null)
                scheduleReconnectIfNeeded("Closed ($code): $reason")
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                activeWs.compareAndSet(webSocket, null)
                val httpCode = response?.code
                if (httpCode == 401 || httpCode == 403) {
                    shouldReconnect.set(false)
                    val msg = "Auth rejected (HTTP $httpCode)"
                    _state.value = ConnectionState.Failed(msg)
                    listener?.onError(msg)
                    return
                }
                scheduleReconnectIfNeeded(t.message ?: "WebSocket failure")
            }
        }

        okHttpClient.newWebSocket(request, wsListener)
    }

    private fun scheduleReconnectIfNeeded(reason: String) {
        if (!shouldReconnect.get()) {
            _state.value = ConnectionState.Disconnected
            return
        }
        val attempt = reconnectAttempt.incrementAndGet()
        val delayMs = minOf(15_000L, 1_000L * (1L shl minOf(attempt - 1, 4)))
        _state.value = ConnectionState.Reconnecting(attempt, delayMs, reason)
        reconnectJob?.cancel()
        reconnectJob = scope.launch(Dispatchers.IO) {
            delay(delayMs)
            if (shouldReconnect.get()) {
                openSocket()
            }
        }
    }

    companion object {
        const val PING_INTERVAL_SECONDS = 15L

        fun defaultOkHttpClient(): OkHttpClient {
            return OkHttpClient.Builder()
                .pingInterval(PING_INTERVAL_SECONDS, TimeUnit.SECONDS)
                .connectTimeout(10, TimeUnit.SECONDS)
                .readTimeout(0, TimeUnit.MILLISECONDS)
                .build()
        }
    }
}
