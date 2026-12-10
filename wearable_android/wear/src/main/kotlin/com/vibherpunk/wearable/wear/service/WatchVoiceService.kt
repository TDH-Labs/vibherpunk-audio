package com.vibherpunk.wearable.wear.service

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
import androidx.wear.ongoing.OngoingActivity
import androidx.wear.ongoing.Status
import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.wear.MainActivity
import com.vibherpunk.wearable.wear.R
import com.vibherpunk.wearable.wear.audio.MicReactiveEngine
import com.vibherpunk.wearable.wear.audio.PlaybackLipSyncEngine
import com.vibherpunk.wearable.wear.audio.WatchAudioEngine
import com.vibherpunk.wearable.wear.state.AvatarVisualState
import com.vibherpunk.wearable.wear.state.WatchConversationStateMachine
import com.vibherpunk.wearable.wear.state.WatchConversationStateMachine.SessionPhase
import com.vibherpunk.wearable.wear.state.WatchConversationStateMachine.WatchMicMode
import com.vibherpunk.wearable.wear.state.WatchSessionRepository
import com.vibherpunk.wearable.wear.transport.PhoneChannelTransport
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Wear OS Foreground Service (microphone|mediaPlayback) + OngoingActivity + PARTIAL_WAKE_LOCK
 * keeping voice sessions alive >= 15 min wrist-down.
 */
class WatchVoiceService : Service() {
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var wakeLock: PowerManager.WakeLock? = null
    private var audioEngine: WatchAudioEngine? = null
    private var transport: PhoneChannelTransport? = null
    private var spriteTickerJob: Job? = null

    @Volatile
    private var latestMicReaction = MicReactiveEngine.MicReaction(
        earPerk = false,
        haloIntensity = 0f,
        micDbfs = -120f,
        noiseFloorDbfs = MicReactiveEngine.INITIAL_NOISE_FLOOR_DBFS,
        voiceBargeInTriggered = false,
    )

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> stopSessionAndSelf()
            ACTION_TAP_INTERRUPT -> handleTapInterrupt()
            ACTION_TOGGLE_MIC_MODE -> handleToggleMicMode()
            ACTION_PTT_START -> handlePtt(active = true)
            ACTION_PTT_END -> handlePtt(active = false)
            ACTION_CALL_APPROVE -> handleCallDecision(
                approve = true,
                requestId = intent.getStringExtra(EXTRA_REQUEST_ID).orEmpty(),
                nonce = intent.getStringExtra(EXTRA_NONCE).orEmpty(),
            )
            ACTION_CALL_REJECT -> handleCallDecision(
                approve = false,
                requestId = intent.getStringExtra(EXTRA_REQUEST_ID).orEmpty(),
                nonce = intent.getStringExtra(EXTRA_NONCE).orEmpty(),
            )
            ACTION_START, null -> startSession()
        }
        return START_NOT_STICKY
    }

    private fun startSession() {
        if (WatchSessionRepository.uiState.value.sessionRunning) return

        val notification = buildOngoingNotification("Listening — Vibherpunk")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE or
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        acquireWakeLock()
        WatchSessionRepository.updateUi {
            it.copy(
                sessionRunning = true,
                phase = SessionPhase.CONNECTING,
                transportStatus = "Connecting",
            )
        }

        val chTransport = PhoneChannelTransport(this, serviceScope)
        val engine = WatchAudioEngine(this, serviceScope)
        transport = chTransport
        audioEngine = engine

        val currentMode = WatchSessionRepository.uiState.value.micMode
        engine.setContinuousBargeIn(currentMode == WatchMicMode.CONTINUOUS_BARGE_IN)
        engine.setMicTransmissionEnabled(currentMode == WatchMicMode.CONTINUOUS_BARGE_IN)

        chTransport.start(object : PhoneChannelTransport.Listener {
            override fun onStatus(status: String) {
                WatchSessionRepository.updateUi { it.copy(transportStatus = status) }
            }

            override fun onDownlinkAudio(packetBytes: ByteArray) {
                engine.writeDownlinkPacket(packetBytes)
            }

            override fun onControlMessage(jsonText: String) {
                val decoded = runCatching { ControlPlaneCodec.decode(jsonText) }.getOrNull() ?: return
                if (decoded is ControlPlaneCodec.SessionReady) {
                    engine.resetSession(decoded.utteranceId)
                } else if (decoded is ControlPlaneCodec.TtsClear) {
                    engine.flushPlayback(nextMinUtteranceId = decoded.utteranceId + 1)
                    engine.setSpeaking(false)
                } else if (decoded is ControlPlaneCodec.TtsStart) {
                    engine.setSpeaking(true)
                } else if (decoded is ControlPlaneCodec.TtsStop) {
                    engine.setSpeaking(false)
                } else if (decoded is ControlPlaneCodec.BridgeState) {
                    engine.setSpeaking(decoded.state.equals("speaking", ignoreCase = true))
                }
                WatchSessionRepository.updateUi { prev ->
                    WatchConversationStateMachine.applyControlMessage(prev, decoded)
                }
            }

            override fun onBlocked(reason: String) {
                WatchSessionRepository.updateUi { it.copy(transportStatus = reason) }
            }

            override fun onChannelReady(displayName: String) {
                WatchSessionRepository.updateUi { prev ->
                    if (prev.phase == SessionPhase.CONNECTING) {
                        prev.copy(transportStatus = "Linked: $displayName · awaiting bridge")
                    } else {
                        prev
                    }
                }
            }

            override fun onDisconnected(reason: String) {
                engine.setSpeaking(false)
                WatchSessionRepository.updateUi { prev ->
                    if (prev.sessionRunning) {
                        prev.copy(phase = SessionPhase.CONNECTING, transportStatus = reason)
                    } else {
                        prev
                    }
                }
            }
        })

        engine.start(object : WatchAudioEngine.Listener {
            override fun onEncodedUplinkPacket(packetBytes: ByteArray) {
                chTransport.sendUplinkAudio(packetBytes)
            }

            override fun onMicReaction(reaction: MicReactiveEngine.MicReaction) {
                latestMicReaction = reaction
            }

            override fun onVoiceBargeIn() {
                handleTapInterrupt()
            }

            override fun onAudioError(message: String) {
                WatchSessionRepository.updateUi { it.copy(transportStatus = message) }
            }
        })

        startSpriteTicker(engine)
    }

    private fun startSpriteTicker(engine: WatchAudioEngine) {
        spriteTickerJob?.cancel()
        spriteTickerJob = serviceScope.launch {
            val tickMs = SPRITE_TICK_MS
            while (isActive) {
                val ui = WatchSessionRepository.uiState.value
                val speaking = ui.phase == SessionPhase.SPEAKING
                if (speaking) {
                    val out = engine.lipSyncEngine.sampleAtPlaybackHead(
                        playbackHeadSample = engine.getPlaybackHeadSample(),
                        dtMs = tickMs.toFloat(),
                    )
                    WatchSessionRepository.updateAvatar(
                        AvatarVisualState(
                            mouthFrame = out.frame,
                            earPerk = false,
                            haloIntensity = 0f,
                            isSpeaking = true,
                        ),
                    )
                } else {
                    val react = latestMicReaction
                    WatchSessionRepository.updateAvatar(
                        AvatarVisualState(
                            mouthFrame = PlaybackLipSyncEngine.MouthFrame.CLOSED,
                            earPerk = react.earPerk,
                            haloIntensity = react.haloIntensity,
                            isSpeaking = false,
                        ),
                    )
                }
                delay(tickMs)
            }
        }
    }

    private fun handleTapInterrupt() {
        val engine = audioEngine ?: return
        val nextUtterance = engine.lipSyncEngine.activeUtteranceId + 1
        engine.flushPlayback(nextMinUtteranceId = nextUtterance)
        engine.setSpeaking(false)
        WatchSessionRepository.updateUi {
            it.copy(
                phase = SessionPhase.LISTENING,
                activeUtteranceId = nextUtterance,
            )
        }
        WatchSessionRepository.updateAvatar(
            AvatarVisualState(
                mouthFrame = PlaybackLipSyncEngine.MouthFrame.CLOSED,
                earPerk = true,
                haloIntensity = 0.4f,
                isSpeaking = false,
            ),
        )
        transport?.sendControlMessage(
            ControlPlaneCodec.encode(ControlPlaneCodec.BargeIn(tsMs = System.currentTimeMillis())),
        )
    }

    private fun handleToggleMicMode() {
        val nextMode = if (WatchSessionRepository.uiState.value.micMode == WatchMicMode.CONTINUOUS_BARGE_IN) {
            WatchMicMode.HALF_DUPLEX
        } else {
            WatchMicMode.CONTINUOUS_BARGE_IN
        }
        val continuous = nextMode == WatchMicMode.CONTINUOUS_BARGE_IN
        audioEngine?.setContinuousBargeIn(continuous)
        audioEngine?.setMicTransmissionEnabled(continuous)
        WatchSessionRepository.updateUi {
            it.copy(micMode = nextMode, pttActive = false)
        }
    }

    private fun handlePtt(active: Boolean) {
        if (WatchSessionRepository.uiState.value.micMode != WatchMicMode.HALF_DUPLEX) return
        if (active) {
            handleTapInterrupt()
        }
        audioEngine?.setMicTransmissionEnabled(active)
        WatchSessionRepository.updateUi { it.copy(pttActive = active) }
        val msg = if (active) ControlPlaneCodec.PttStart(active = true) else ControlPlaneCodec.PttEnd(active = false)
        transport?.sendControlMessage(ControlPlaneCodec.encode(msg))
    }

    private fun handleCallDecision(approve: Boolean, requestId: String, nonce: String) {
        if (requestId.isBlank()) return
        val json = WatchConversationStateMachine.buildCallDecisionJson(approve, requestId, nonce)
        transport?.sendControlMessage(json)
        WatchSessionRepository.updateUi { it.copy(pendingCallPrompt = null) }
    }

    private fun stopSessionAndSelf() {
        spriteTickerJob?.cancel()
        spriteTickerJob = null
        audioEngine?.stop()
        audioEngine = null
        transport?.stop()
        transport = null
        releaseWakeLock()
        WatchSessionRepository.reset()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        spriteTickerJob?.cancel()
        audioEngine?.stop()
        transport?.stop()
        releaseWakeLock()
        serviceScope.cancel()
        super.onDestroy()
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Vibherpunk:WatchVoiceWakeLock").apply {
            setReferenceCounted(false)
            // 20-minute safety cap covering >= 15 min wrist-down survival.
            acquire(20 * 60 * 1000L)
        }
    }

    private fun releaseWakeLock() {
        wakeLock?.let { wl ->
            if (wl.isHeld) {
                runCatching { wl.release() }
            }
        }
        wakeLock = null
    }

    private fun ensureNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Vibherpunk Voice Session",
            NotificationManager.IMPORTANCE_LOW,
        )
        nm.createNotificationChannel(channel)
    }

    private fun buildOngoingNotification(statusText: String): Notification {
        val touchIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Vibherpunk")
            .setContentText(statusText)
            .setSmallIcon(R.drawable.vibherpunk_ambient)
            .setOngoing(true)
            .setCategory(NotificationCompat.CATEGORY_CALL)
            .setContentIntent(touchIntent)

        val ongoingStatus = Status.Builder()
            .addTemplate(statusText)
            .build()
        val ongoing = OngoingActivity.Builder(this, NOTIFICATION_ID, builder)
            .setStaticIcon(R.drawable.vibherpunk_ambient)
            .setTouchIntent(touchIntent)
            .setStatus(ongoingStatus)
            .build()
        ongoing.apply(this)
        return builder.build()
    }

    companion object {
        private const val CHANNEL_ID = "vibherpunk_watch_voice"
        private const val NOTIFICATION_ID = 4102
        private const val SPRITE_TICK_MS = 42L // ~23.8 Hz (within 20-25 Hz target)

        const val ACTION_START = "com.vibherpunk.wearable.wear.START"
        const val ACTION_STOP = "com.vibherpunk.wearable.wear.STOP"
        const val ACTION_TAP_INTERRUPT = "com.vibherpunk.wearable.wear.TAP_INTERRUPT"
        const val ACTION_TOGGLE_MIC_MODE = "com.vibherpunk.wearable.wear.TOGGLE_MIC_MODE"
        const val ACTION_PTT_START = "com.vibherpunk.wearable.wear.PTT_START"
        const val ACTION_PTT_END = "com.vibherpunk.wearable.wear.PTT_END"
        const val ACTION_CALL_APPROVE = "com.vibherpunk.wearable.wear.CALL_APPROVE"
        const val ACTION_CALL_REJECT = "com.vibherpunk.wearable.wear.CALL_REJECT"

        const val EXTRA_REQUEST_ID = "extra_request_id"
        const val EXTRA_NONCE = "extra_nonce"

        fun sendAction(context: Context, action: String) {
            val intent = Intent(context, WatchVoiceService::class.java).apply {
                this.action = action
            }
            if (action == ACTION_START) {
                ContextCompat.startForegroundService(context, intent)
            } else {
                context.startService(intent)
            }
        }

        fun sendCallDecision(context: Context, approve: Boolean, requestId: String, nonce: String) {
            val intent = Intent(context, WatchVoiceService::class.java).apply {
                action = if (approve) ACTION_CALL_APPROVE else ACTION_CALL_REJECT
                putExtra(EXTRA_REQUEST_ID, requestId)
                putExtra(EXTRA_NONCE, nonce)
            }
            context.startService(intent)
        }
    }
}
