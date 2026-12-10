package com.vibherpunk.wearable.phone.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.vibherpunk.wearable.phone.MainActivity
import com.vibherpunk.wearable.phone.R
import com.vibherpunk.wearable.phone.net.BridgeWebSocketClient
import com.vibherpunk.wearable.phone.storage.KeystoreTokenStore
import com.vibherpunk.wearable.phone.transport.EndpointTransport
import com.vibherpunk.wearable.phone.transport.WatchDataLayerTransport
import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.protocol.OpusPacketCodec
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch

/**
 * Manual-toggle connectedDevice Foreground Service (phone_relay_lifecycle = manual_toggle).
 * Never auto-starts at boot and holds zero background state when toggled off.
 */
class RelayForegroundService : Service() {
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var wakeLock: PowerManager.WakeLock? = null
    private var bridgeClient: BridgeWebSocketClient? = null
    private var endpointTransport: EndpointTransport? = null
    private var sessionCoordinator: RelaySessionCoordinator? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopRelayAndSelf()
                return START_NOT_STICKY
            }
            ACTION_START, null -> {
                startRelay()
                return START_STICKY
            }
            else -> return START_NOT_STICKY
        }
    }

    private fun startRelay() {
        if (bridgeClient != null && RelayStateRepository.state.value.relayRunning) {
            return
        }
        val notification = buildNotification("Relay active — bridging wearable to tailnet")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        acquireWakeLock()

        val config = KeystoreTokenStore(this).load()
        if (!config.isPaired) {
            RelayStateRepository.update {
                it.copy(
                    relayRunning = false,
                    lastError = "Missing pairing token or device_id",
                )
            }
            stopRelayAndSelf()
            return
        }

        RelayStateRepository.update {
            it.copy(relayRunning = true, wakeLockHeld = wakeLock?.isHeld == true, lastError = null)
        }

        val wsClient = BridgeWebSocketClient(serviceScope)
        val transport = WatchDataLayerTransport(this, serviceScope)
        val coordinator = RelaySessionCoordinator(
            defaultFrameMs = config.frameMs,
            sendToWatchControl = { rawText ->
                serviceScope.launch {
                    transport.sendControlMessage(rawText)
                }
            },
            sendToBridgeControl = { jsonText ->
                wsClient.sendRawText(jsonText)
            },
        )
        bridgeClient = wsClient
        endpointTransport = transport
        sessionCoordinator = coordinator

        serviceScope.launch {
            wsClient.state.collectLatest { st ->
                coordinator.onBridgeStateChanged(st)
                RelayStateRepository.update { it.copy(bridgeState = st) }
            }
        }
        serviceScope.launch {
            transport.state.collectLatest { st ->
                RelayStateRepository.update { it.copy(transportState = st) }
            }
        }

        wsClient.connect(
            wssUrl = config.wssUrl,
            token = config.token,
            deviceId = config.deviceId,
            frameMs = config.frameMs,
            listener = object : BridgeWebSocketClient.Listener {
                override fun onSessionReady(msg: ControlPlaneCodec.SessionReady) {
                    RelayStateRepository.update { it.copy(sessionId = msg.sessionId, lastError = null) }
                }

                override fun onControlMessage(rawText: String, decoded: ControlPlaneCodec.ControlMessage) {
                    if (decoded is ControlPlaneCodec.Transcript) {
                        RelayStateRepository.update { it.copy(lastTranscript = decoded.text) }
                    }
                    coordinator.onBridgeControlMessage(rawText, decoded)
                }

                override fun onDownlinkAudio(packet: OpusPacketCodec.Packet, rawBytes: ByteArray) {
                    RelayStateRepository.update { it.copy(downlinkPackets = it.downlinkPackets + 1L) }
                    serviceScope.launch {
                        transport.sendDownlinkAudio(rawBytes)
                    }
                }

                override fun onError(message: String) {
                    RelayStateRepository.update { it.copy(lastError = message) }
                }
            },
        )

        serviceScope.launch {
            transport.start(
                onUplinkAudio = { packet ->
                    if (wsClient.sendBinary(packet)) {
                        RelayStateRepository.update { it.copy(uplinkPackets = it.uplinkPackets + 1L) }
                    }
                },
                onControlMessage = { jsonText ->
                    coordinator.onWatchControlMessage(jsonText)
                },
                onChannelConnected = {
                    coordinator.onWatchChannelConnected()
                },
                onChannelDisconnected = {
                    coordinator.onWatchChannelDisconnected()
                },
            )
        }
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val lock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG).apply {
            setReferenceCounted(false)
            acquire()
        }
        wakeLock = lock
    }

    private fun releaseWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) {
                wakeLock?.release()
            }
        }
        wakeLock = null
    }

    private fun stopRelayAndSelf() {
        sessionCoordinator?.reset()
        sessionCoordinator = null
        bridgeClient?.disconnect()
        bridgeClient = null
        val transport = endpointTransport
        endpointTransport = null
        serviceScope.launch {
            runCatching { transport?.stop() }
        }
        releaseWakeLock()
        RelayStateRepository.resetStopped()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        bridgeClient?.disconnect()
        releaseWakeLock()
        serviceScope.cancel()
        RelayStateRepository.resetStopped()
        super.onDestroy()
    }

    private fun ensureNotificationChannel() {
        val mgr = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Vibherpunk Relay",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Active while manual relay toggle is enabled"
        }
        mgr.createNotificationChannel(channel)
    }

    private fun buildNotification(statusText: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, RelayForegroundService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("Vibherpunk Phone Relay")
            .setContentText(statusText)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .addAction(0, "Stop Relay", stopIntent)
            .build()
    }

    companion object {
        const val ACTION_START = "com.vibherpunk.wearable.phone.ACTION_START_RELAY"
        const val ACTION_STOP = "com.vibherpunk.wearable.phone.ACTION_STOP_RELAY"
        private const val CHANNEL_ID = "vibherpunk_relay_channel"
        private const val NOTIFICATION_ID = 8449
        private const val WAKE_LOCK_TAG = "vibherpunk:RelayWakeLock"

        fun start(context: Context) {
            val intent = Intent(context, RelayForegroundService::class.java).setAction(ACTION_START)
            ContextCompat.startForegroundService(context, intent)
        }

        fun stop(context: Context) {
            val intent = Intent(context, RelayForegroundService::class.java).setAction(ACTION_STOP)
            context.startService(intent)
        }
    }
}
